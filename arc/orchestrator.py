"""The orchestrator: one launcher run, start to finish, with the lead's whole job inside it.

    python3 -m arc.orchestrator <run id>        (the launcher starts it detached)

Phases (arc.spec.PHASES), each recorded in the run's ledger (stream `phases`) and skipped on resume once done:
  feasibility  weights + KV against the hardware; refuses clearly when it can't fit
  weights      snapshot into arc-hf-cache (CPU)
  hardware     bring-up: HBM bandwidth, GEMM per dtype and collectives measured on the run's GPUs (infra/hwprobe.py),
               stored in the KB as measured findings, reused while fresh; the floors cite them (arc/hwprofile.py)
  reference    the reference engine: oracle (fixed prompts, greedy ids, logprobs) + the accuracy eval
  calibration  the reference on the official harness: the bar this run is measured against
  engine       Resin's runner for the model on this hardware (or a port lane until one passes the gate), measured:
               fidelity, accuracy, the workload's points, step profile, and a diagnostic pass with the
               inference-observe tap and expert counting on (scored numbers are never instrumented)
  accounting   time per phase per load regime against its floor (arc.accounting); instrument signals
  winner       the config search (arc/config_search.py): the engine's existing settings tuned on short points of the
               workload, the best one adopted as the baseline every lever must beat; then an unanchored winner pass
               (a lane agent that sees measurements, not our plan) -> the lever catalog
  loop         rounds of: rank open levers by gap (x instrument signals) -> staff lane agents (headless Claude Code,
               templated briefs, own worktrees) -> gate every change (parity + KL k3 + accuracy + measurement) ->
               integrate the confirmed ones -> re-gate the integration with the diagnostic pass -> re-account;
               a big integration (config_search settings, retune_gain_pct) runs the config search again.
               A fresh winner pass runs when gaps remain and no lever is open.
  release      the gated engine as a versioned artifact (arc/release.py), deployed behind auth and checked ready
               (docs/deploy.md); rollback by id: python -m arc.release rollback <run> <release id> --reason ...
  report       the stopping rule's verdict (arc.spec.STOP_RULE) and the open gaps

GPU jobs run through infra/launcher/job.py under arc.lease_low (the live lanes keep priority) and the run's budget:
each job's Modal timeout comes from the remaining budget, and a watchdog kills a job whose running estimate would
cross it. Dry runs (spec.dry_run) run every phase through arc.mocks and arc/mock_agent.py: no GPU, no Modal, no API.
"""
from __future__ import annotations

import contextlib
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

from arc import (accounting, agents, caps, config_search, failures, feasibility, gpu_jobs, hwprofile, kb, ledger,
                 mocks, model_proxy, numerics, reference_engine, release, remote_end, reuse, review, signing, slo, spend,
                 steering)
from arc.accuracy import accuracy_check, broken_output, eval_sizes
from arc.anchor import Anchor, Tampered
from arc import gpu_lease, runs
from arc.gpu_lease import CANONICAL, ROOT, adopted_lease

def _custom_job_module() -> str | None:
    mod = os.environ.get("ARC_JOB_MODULE", "").strip()
    return mod or None


def _custom_kar_driver_module() -> str | None:
    mod = os.environ.get("ARC_KAR_DRIVER_MODULE", "").strip()
    return mod or None


def _offline_mode() -> bool:
    return os.environ.get("ARC_OFFLINE", "").strip() == "1"


CODE = Path(__file__).resolve().parents[1]  # the checkout this orchestrator runs from: its jobs run the same code
from arc import kernel_loop, overhead_loop
from arc.decider import Decider
from arc.lease_low import LEASE_SLACK_S, low_priority_lease, should_yield
from arc.live import holder
from arc.runs import all_limits, interventions, reload_pending  # the report's shared sections, from the run's records
from arc.spec import GPUS, PHASES, STAGE_PHASES, STOP_RULE, RunSpec, app_job, app_name, v0_engine
from infra.launcher import detached

from arc import env as arc_env
PY = arc_env.python_bin()
REATTACH = 3  # times a job's process may die with its detached call open before the job is given up
CONFIG_RETRY_S = (0, 5, 20, 60)  # seconds before each try to read the model config
# Profilers the profile phase does not start yet, each with the measurement that holds it back. A job that is known to
# fail would spend its GPU for nothing; the phase's result and the report name each one with its reason.
PROFILE_TOOLS_HELD: dict[str, str] = {}
# (was "ncu": it failed inside a running engine, 'Failed to save memory for replay', job D-ncu-2 of run
# profile-dsv41-h200x4-1203; the probe, infra/launcher/ncu_probe_app.py, found one-pass metric sets that back up nothing:
# ncu-metrics. ncu-tensor needs the backup; on one GPU it also tests whether peer-mapped memory caused that failure.)
PP_COVERAGE = 0.98  # a ranking counts as valid when this share of kernel time has a kind (arc/profile_phase.py COVERAGE)
FOLLOW_HOST_SHARE = 0.15  # a decode window whose host time is above this share of its step gets the drill-down follow-ups
FOLLOW_MAX = 2  # scenarios followed up per profile phase (one engine start each, at three shapes)
JOB_MIN = {"hwprobe": 10, "fetch": 60, "reference": 25, "agentx": 20, "resin": 45, "kar": 60, "servable": 20, "fetch_files": 30,
           "inspect": 15, "release": 30, "profile": 60, "profile_prompts": 30}  # profile: ncu over every kernel node of one step took over 20 min  # wall-minute caps per job (also the cost estimate); a job with loads also gets LOAD_MIN and the load's own time, per load
LOAD_MIN = 15  # assumed minutes per load beyond its length, until one as long is timed (load_allowance)
OFFICIAL_WARMUP_MIN = 15  # assumed more for an official-mode load: AgentX runs 10 warmups per lane before its timed
# window there, 1 in fast mode; the window (workload.duration) covers neither warmups nor in-flight requests
FRESH_START_MIN = 20  # assumed minutes per fresh engine start (one per fixed-benchmark load) until this run's engine is
#                       timed; then 1.5 times its ready time. Measured once: DeepSeek on 4x H200 ready in 706.6 s (proof B)
LOAD_LIMITS = (5, 30)  # the least and most a timed load may make of it
WARMUP_CAP_MIN = 180  # the most an official-mode load's warm-up may be allowed (warmup_minutes): 3 h; beyond that the
# load is cut and says so, rather than holding a GPU for an unbounded warm-up
# The scored part of a job has started: a GPU engine's measured passes (fidelity, accuracy, the step profile, serving its
# loads) or the reference's. From then on no other caller preempts the job (the lead, 2026-12-03 14:46); only the run's
# own stop (asked through the launcher), its budget and its timeline end it.
SCORED_STARTED = re.compile(r"\[resin\] (?:worker|copy \d+): (?:fidelity|accuracy|profiling|serving)\b|"
                            r"\[agentx\] vllm ready|\[reference\] vllm ready")
WARMUP_PROGRESS = re.compile(r"Phase warmup progress \| returned=(\d+)/(\d+) .*?elapsed=([\d.]+)s")
ALERT_AFTER_S = 30  # a stopped job not confirmed ended after this long is an alert, not only a note
LANE_OF_NOTE = {"prefix_cache": ("sched", "prefill"), "queue_bound": ("sched", "prefill"),
                "prefill_interference": ("sched", "prefill"), "expert_imbalance": ("step", "weights (GEMM + MoE)"),
                "spec_acceptance": ("specdec", "weights (GEMM + MoE)"), "frontend_bound": ("runtime", "host gap"),
                "light_load": ("step", "host gap")}
PROPOSED_GAIN_PCT = 25.0  # a proposed lever's gain before any measurement (advisor notes, engine stand-ins)
CLOSED = ("confirmed", "merged", "rejected", "neutral", "failed", "parked", "vetoed")


class Refused(Exception):
    pass


class Yielded(Exception):
    """A higher-priority caller (lane loop, lane A gate) is waiting for GPUs: the job stopped and released its lease."""


class SpoolRefused(Exception):
    pass


class Halt(Exception):
    """Budget, timeline or a stop request: the loop ends and the report lists what is open."""

    def __init__(self, kind: str, reason: str):
        super().__init__(reason)
        self.kind = kind


def _findings_at(home: Path) -> list:
    """The knowledge base's store of another checkout (its valid chain), as findings."""
    from arc.kb import store
    path = home / "state" / "kb.jsonl"
    try:
        return [store._from_dict(r) for r in store.chain(path)["records"]] if path.exists() else []
    except (OSError, ValueError, KeyError, TypeError):
        return []


def _ledger_rows(run_dir: Path, stream: str) -> list[dict]:
    """A run's ledger stream from any checkout (arc.ledger reads only this one's): its records, unwrapped."""
    f = run_dir / "ledger" / f"{stream}.jsonl"
    if not f.exists():
        return []
    out = []
    for line in f.read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        out.append(row.get("rec", row) if isinstance(row, dict) else row)
    return out


def cache_of(params: dict | None) -> bool:
    """Whether a job's engine runs with the prefix cache: its engine_config's setting, else the engine's own (on)."""
    cache = ((params or {}).get("engine_config") or {}).get("prefix_cache")
    return cache if isinstance(cache, bool) else True


def point_cache(run_dir: Path, rec: dict) -> bool | None:
    """The prefix-cache setting a recorded load ran with: the point's own field, else the engine_config of the job that
    measured it (runs/<run>/jobs/<job tag>/params.json, the point's tag without its -c<users>), else None (unknown)."""
    if isinstance(rec.get("prefix_cache"), bool):
        return rec["prefix_cache"]
    job_tag = re.sub(r"-c\d+$", "", str(rec.get("tag") or ""))
    try:
        cache = (json.loads((run_dir / "jobs" / job_tag / "params.json").read_text()).get("engine_config") or {}).get("prefix_cache")
    except (OSError, ValueError, AttributeError):
        return None
    return cache if isinstance(cache, bool) else None


def passing_verdict(verdicts: list[dict]) -> list[dict]:
    """The latest confirmed or neutral gate verdict of a batch, as a one-item list, or []. An agent's first gate may fail
    and its second pass: the batch is judged by the pass (2026-12-03: Qwen3's port, gate 1 failed, gate 2 neutral)."""
    return [g for g in verdicts if g.get("verdict") in ("confirmed", "neutral")][-1:]


class Orchestrator:
    STOP = Halt  # what must end the run: steering (arc/steering.py) never swallows it
    # a record and its anchor note, and the anchor's check, are one step each: lane jobs' threads write records too
    # (a lease's lane-priority decision); a check between another thread's append and its note read as tampering
    # (run 143750, 2026-12-03 22:32:30). One orchestrator per process, so one lock for the class.
    _ledger_lock = threading.RLock()

    def __init__(self, rid: str):
        self.rid = rid
        self.dir = ROOT / "runs" / rid
        # spec.json as launched, with the owner's accepted plan edits (arc/steering.py); the file never changes
        self.spec = steering.effective_spec(rid, RunSpec.model_validate_json((self.dir / "spec.json").read_text()))
        self.dry = self.spec.dry_run
        created = [r for r in ledger.read(rid, "control") if r.get("kind") == "run_created"]
        # A hand-built run may predate launcher creation records. Do not give it a new
        # timeline on every restart. Persist the recovered epoch after the anchor check.
        self.created = created[0]["created"] if created else self._first_record_time()
        self.price_h = self.spec.usd_per_hour()
        mode = self.spec.lanes.agents
        self.mock_agents = (mode == "mock") or (mode == "auto" and self.dry)
        self.sparse = self.dry and self.mock_agents  # real agents get a full checkout to read and edit
        # how often waits look again; ARC_DRY_POLL: a test of a mock run that only reads its record may look more often
        self.poll = float(os.environ.get("ARC_DRY_POLL", "0.4")) if self.mock_agents else 10.0
        self._lock = None  # the run's lock file, held while this process runs it (run())
        self._tls = threading.local()
        self._job_lock = threading.Lock()
        self._git_lock = threading.Lock()
        self._serve_jobs_lock = threading.Lock()
        self._active_procs: set[subprocess.Popen] = set()
        self._holding_jobs = 0
        self._confirming_jobs = 0
        self.job_proc: subprocess.Popen | None = None
        self.confirming = False  # waiting for Modal to say a job ended: the GPU lease must stay held
        self.term_pending = False  # a stop signal came while a job was held; it is obeyed after the job's check
        self.holding_job = False  # from before a GPU job's process starts until its end is confirmed
        self.round_no = 0
        self.current: str | None = None
        self.anchor = Anchor(rid)
        self._proxies: dict[str, model_proxy.ModelProxy] = {}
        self.meter = caps.ApiMeter(self.dir / "proxy" / "spend.jsonl", self.spec.lanes.max_agent_usd,
                                   self.spec.api_cap())
        self.lane_jobs: dict[str, gpu_jobs.JobRun] = {}  # running lane GPU jobs, by request
        self.kar_runs: dict[str, dict] = {}  # running kar drivers, by request
        self.gate_threads: dict[str, threading.Thread] = {}  # concurrent H200 gate threads, by request
        self._gate_halt: Halt | None = None
        gpu_jobs.publish_key(self.dir)  # runs/<rid>/keys/job_verdict.pub: lanes check job verdicts with it
        self.steer = steering.Steering(self)
        self.kloop = kernel_loop.KernelLoop(self)  # kernel tasks the stack writes by itself; off unless the spec says so
        self.oloop = overhead_loop.OverheadLoop(self)  # stage v3: overhead sites as levers; off unless the spec says so
        self.decider = Decider(self)  # what to try and what to skip; off unless the spec says so

    def _first_record_time(self) -> float:
        epochs = []
        for stream, check in ledger.verify(self.rid).items():
            if not check["ok"]:
                continue  # run() will fail its integrity check before writing anything
            for row in self.read(stream):
                try:
                    epochs.append(datetime.fromisoformat(row["t"]).timestamp())
                except (KeyError, TypeError, ValueError):
                    continue
                break
        return min(epochs, default=time.time())

    def proxy_socket(self, agent: str) -> Path:
        """The agent's own model-API proxy (started on first use), so its requests are charged to it and capped; a dry
        run's never contacts the model API."""
        if agent not in self._proxies:
            self._proxies[agent] = model_proxy.start(self.dir, dry=self.dry, agent=agent, meter=self.meter)
        return self._proxies[agent].socket_path

    # ---- ledger helpers ---------------------------------------------------------------------------------------
    def rec(self, stream: str, kind: str, **kw) -> str:
        """Append a ledger record and note the stream's new head (arc/anchor.py); returns its sha. The records a merge
        depends on (gate and negative-control verdicts) carry the orchestrator's signature."""
        body = {"kind": kind, **kw}
        if kind in SIGNED:
            body = signing.sign(body)
        with self._ledger_lock:
            sha = ledger.append(self.rid, stream, body)
            self.anchor.note(stream)
        return sha

    def signed_record(self, stream: str, kind: str, **kw) -> tuple[str, dict]:
        """Write a signed record and return it as stored (minus the ledger's timestamp)."""
        body = signing.sign({"kind": kind, **kw})
        with self._ledger_lock:
            sha = ledger.append(self.rid, stream, body)
            self.anchor.note(stream)
        return sha, body

    def rebase_after_clear(self) -> None:
        """At start, once per operator's tamper_cleared record (arc/runs.py clear_tamper) not yet acted on: re-anchor to
        the ledger as it is, so the records the halted orchestrator wrote after its anchor froze (its loop's verdict, the
        report) are not read as tampering again. Only when every chain verifies, and, when the clear names the heads it
        vouched for, only if no stream but the shared ones (control, acceptance) changed since. Recorded as
        anchor_rebased with the heads before and after. An edit made after the rebase is checked as always."""
        from arc.anchor import FOREIGN
        ctl = self.read("control")
        clears = [i for i, r in enumerate(ctl) if r.get("kind") == "tamper_cleared"]
        if not clears or any(r.get("kind") == "anchor_rebased" for r in ctl[clears[-1] + 1:]):
            return
        clear = ctl[clears[-1]]
        now = self.anchor.current()  # Tampered when a chain breaks: refused like any other start
        moved = [k for k, h in (clear.get("heads") or {}).items()
                 if k not in FOREIGN and (now.get(k, {}).get("n"), now.get(k, {}).get("head")) != (h["n"], h["head"])]
        if moved:
            raise Tampered(f"changed after the operator cleared the halt: {', '.join(sorted(moved))}")
        before = self.anchor.rebase(now)
        ledger.append(self.rid, "control", {
            "kind": "anchor_rebased", "cleared_at": clear.get("t"), "cleared_by": clear.get("by"),
            "old": {k: {"n": h.get("n"), "head": h.get("head")} for k, h in (before or {}).items()},
            "new": {k: {"n": h["n"], "head": h["head"]} for k, h in now.items()},
            "summary": (f"re-anchored to the ledger as verified after {clear.get('by')}'s tamper_cleared at "
                        f"{str(clear.get('t'))[:19]}: " + ", ".join(
                            f"{k} {(before or {}).get(k, {}).get('n')}->{h['n']}" for k, h in sorted(now.items())
                            if (before or {}).get(k, {}).get("n") != h["n"]))[:600]})

    def tamper_cleared(self) -> bool:
        """A loop that halted as ledger_tampered reopens only after an operator's tamper_cleared record (arc/runs.py
        clear_tamper: who looked, why it was not tampering, every stream's chain verified) made after that halt."""
        if (self.result("loop") or {}).get("verdict") != "ledger_tampered":
            return False
        halted = max((r.get("t", "") for r in self.read("phases") if r.get("kind") == "phase_done" and r.get("phase") == "loop"),
                     default="")
        return any(r.get("kind") == "tamper_cleared" and r.get("t", "") >= halted for r in self.read("control"))

    def guard(self) -> None:
        """The ledger must be exactly what this orchestrator wrote (plus the launcher's control and acceptance
        records): anything else halts the run."""
        try:
            with self._ledger_lock:
                self.anchor.check()
        except Tampered as e:
            self.anchor.frozen = True  # keep the last good heads: nothing written from here on becomes the baseline
            raise Halt("ledger_tampered", f"the ledger changed outside the orchestrator: {e}") from e

    def read(self, stream: str) -> list[dict]:
        return ledger.read(self.rid, stream)

    def gsm8k_n(self) -> int:
        """The GSM8K questions this run is gated on: the reference's own count once it has measured (a resumed run
        keeps it, whatever the spec's default became since), else the spec's (Fidelity.gsm8k_n)."""
        return ((self.result("reference") or {}).get("accuracy") or {}).get("n") or self.spec.fidelity.gsm8k_n()

    def result(self, phase: str) -> dict | None:
        done = [r for r in self.read("phases") if r.get("kind") == "phase_done" and r.get("phase") == phase]
        return done[-1].get("result") if done else None

    def log(self, msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    # ---- clock, budget, stop ----------------------------------------------------------------------------------
    def sim_minutes(self) -> float:
        return sum(float(r.get("sim_minutes") or 0) for r in self.read("jobs") if r.get("kind") == "job_done")

    def spent(self) -> float:
        if self.dry:
            return mocks.sim_usd(self.spec, self.sim_minutes())
        return spend.run_spend(self.rid, self.spec.hardware.gpu, self.spec.budget_usd)["total_usd"]

    def timeline_h(self) -> float:
        """The spec's timeline plus every operator extension (arc/runs.extend_timeline), read now."""
        return runs.timeline_h(self.rid, self.spec.timeline_h)

    def paused_s(self) -> float:
        """Seconds the run sat stopped/failed between a terminal control record and the next orchestrator_start."""
        from datetime import datetime
        paused = 0.0
        ended_ts: float | None = None
        stop_kinds = {"run_failed", "run_stopped", "run_timeline", "run_budget", "run_review_blocked"}
        for r in self.read("control"):
            k = r.get("kind")
            ts_str = r.get("t")
            if not ts_str:
                continue
            try:
                ts = datetime.fromisoformat(ts_str).timestamp()
            except ValueError:
                continue
            if k in stop_kinds and ended_ts is None:
                ended_ts = ts
            elif k == "orchestrator_start" and ended_ts is not None:
                if ts > ended_ts:
                    paused += ts - ended_ts
                ended_ts = None
        return paused

    @property
    def deadline(self) -> float:
        """When the timeline ends, extensions and paused intervals included (a fixed one when set: stand-ins in tests)."""
        fixed = self.__dict__.get("_deadline")
        return fixed if fixed is not None else self.created + self.paused_s() + self.timeline_h() * 3600

    @deadline.setter
    def deadline(self, when: float) -> None:
        self._deadline = when

    def elapsed_h(self) -> float:
        if self.dry:  # simulated: GPU job minutes plus agent working time
            agents_min = 20 * sum(1 for r in self.read("agents") if r.get("kind") == "agent_start")
            return (self.sim_minutes() + agents_min) / 60
        return max(0.0, time.time() - self.created - self.paused_s()) / 3600

    def reload_now(self, lease: str, gpus: int, label: str, name: str, tag: str) -> None:
        """An operator's reload request (arc/runs.py request_reload), carried out at a job boundary: this job's GPU lease
        is held, the job is recorded as never started, the successor orchestrator is started from the checkout as it is
        now with the lease handed to it (ARC_RELOAD_LEASE; gpu_lease.hand_over makes it the lease's owner), and this
        process ends without releasing the lease. The successor runs the same job under it, so no other job can take its
        GPUs in between and nothing running is cut off. Recorded as the app's own action (reload_started)."""
        req = reload_pending(self.read("control")) or {}
        self.rec("jobs", "job_done", job=name, tag=tag, rc=None, minutes=0, never_started=True,
                 error="the orchestrator reloads its code before this job: its successor runs it under the same lease")
        # the successor waits for the run's lock (run()), which this process holds until it ends: its records and the
        # anchor's commit come first
        pid = runs.start(self.rid, env={"ARC_RELOAD_LEASE": json.dumps({"id": lease, "gpus": gpus, "label": label})})
        gpu_lease.hand_over(lease, gpus, label, pid)
        self.rec("control", "reload_started", lease=lease, gpus=gpus, label=label, successor_pid=pid,
                 requested_by=req.get("by"), commit=req.get("commit"),
                 summary=(f"reloading at {name} job {tag}: its {gpus}-GPU lease {lease} handed to the successor "
                          f"orchestrator (pid {pid}), which runs the job; requested by {req.get('by')}: {req.get('why')}")[:600])
        self.anchor.commit()
        sys.stdout.flush()
        os._exit(0)  # not through the lease's context: the lease is the successor's now

    def adopt_reload_lease(self, gpus: int) -> str | None:
        """A lease handed over by a reloading predecessor (ARC_RELOAD_LEASE), once: used for this process's first GPU job
        when it is active, this process owns it and it has the GPUs the job needs; a lease of another size is
        released. None: the job asks for its own."""
        raw = os.environ.pop("ARC_RELOAD_LEASE", None)
        if not raw:
            return None
        try:
            h = json.loads(raw)
        except ValueError:
            return None
        deadline = time.time() + 30  # the predecessor writes the hand-over right after starting this process
        while True:
            with open(gpu_lease.LOG, "a+") as fh:
                fcntl.flock(fh, fcntl.LOCK_SH)
                rec = gpu_lease._active(gpu_lease._read(fh)).get(h.get("id"))
            if rec and rec.get("pid") == os.getpid():
                break
            if time.time() > deadline:
                self.rec("control", "reload_lease_lost", lease=h.get("id"), summary=(
                    f"the lease {h.get('id')} a reloading orchestrator handed over is not this process's: the job asks for "
                    "its own"))
                return None
            time.sleep(0.5)
        if int(rec.get("gpus") or 0) != gpus:
            gpu_lease.release(h["id"])
            return None
        self.rec("control", "reload_lease_adopted", lease=h["id"], gpus=gpus,
                 summary=f"runs its first GPU job under the {gpus}-GPU lease {h['id']} its predecessor handed over")
        return h["id"]

    def wait_while_held(self, name: str, tag: str) -> None:
        """While an operator's hold is in force, wait before this GPU job without asking for a lease (so no GPU want is
        posted and nobody yields to this run). A stop ends the wait (Halt stopped). The job running when the hold came
        finished first: the hold is read only here, between jobs."""
        from arc.runs import hold_in_force
        h, told = hold_in_force(self.read("control")), False
        while h:
            if not told:
                self.rec("phases", "phase_waiting", phase=self.current, held=True,
                         summary=f"held by {h.get('by')} before {name} job {tag}: {h.get('why')}; no GPU asked for until released")
                told = True
            if self.stop_requested():
                raise Halt("stopped", f"stopped while held before {name} job {tag}")
            time.sleep(self.poll)
            h = hold_in_force(self.read("control"))
        if told:
            self.rec("phases", "phase_waiting", phase=self.current, held=False, summary=f"hold released; {name} job {tag} goes on")

    def stop_requested(self) -> bool:
        ctl = self.read("control")
        last_go = max([i for i, r in enumerate(ctl) if r.get("kind") in ("orchestrator_start",)] or [-1])
        return any(r.get("kind") == "stop_requested" for r in ctl[last_go + 1:])

    def run_class(self) -> str | None:
        """"launch" when the latest priority_set says so (its GPU jobs queue in the launch class), else None (the class
        comes from lane_priority or the run- label)."""
        sets = [r for r in self.read("control") if r.get("kind") == "priority_set"]
        return "launch" if sets and sets[-1].get("priority") == "launch" else None

    def lane_priority(self) -> bool:
        """This run waits for GPUs at lane priority (the default for runs created through /v1/runs, or set by
        POST /v1/runs/{id}/priority; the latest `priority_set` record in the control stream wins). Read at every lease poll, so it takes effect without a restart: the
        run's GPU jobs post a plain gpu_lease want and stop yielding to lanes (arc.lease_low.lane_priority_lease)."""
        sets = [r for r in self.read("control") if r.get("kind") == "priority_set"]
        on = bool(sets) and sets[-1].get("priority") == "lane"
        if on and not getattr(self, "_priority_noted", False):
            self._priority_noted = True
            self.rec("decisions", "decision", summary=f"GPU priority: lane priority from {sets[-1].get('t', '')[:19]} "
                     f"({sets[-1].get('summary') or 'the operator'}): this run's GPU jobs wait as a lane's do, held "
                     "back only by an open lane_a-* want, and no longer yield to lanes")
        return on

    def api_spent(self, agent: str | None = None) -> float:
        """Model-API spend: per agent, the proxy's ground-truth meter (falling back to latest reported cost in dry/mock runs)."""
        per: dict[str, float] = {}
        for r in self.read("agents"):
            if r.get("kind") == "agent_done":
                per[r["agent"]] = max(per.get(r["agent"], 0.0), float(r.get("cost_usd") or 0))
        for a in set(per) | set(self.meter.by_agent):
            metered = self.meter.spent(a)
            per[a] = metered if metered > 0 else per.get(a, 0.0)
        return per.get(agent, 0.0) if agent else sum(per.values())

    def _run_api_cap(self) -> float:
        names = {r["agent"] for r in self.read("agents") if r.get("kind") == "agent_start"} | set(self.meter.by_agent)
        return max(self.spec.api_cap(), max((self.meter.run_cap_for(a) for a in names), default=0.0))

    def spend_scopes(self) -> list[tuple[str, float, float]]:
        """(scope, spent, cap) for every cap the owner is alerted on (arc/caps.py, docs/gpu_jobs.md)."""
        names = sorted({r["agent"] for r in self.read("agents") if r.get("kind") == "agent_start"}
                       | set(self.meter.by_agent))
        lanes = self.spec.lanes
        jobs = sorted({r["agent"] for r in self.read("jobs") if r.get("kind") == "job_requested"})
        return ([(f"agent:{a}:api", self.api_spent(a), self.meter.cap_for(a)) for a in names]
                + [(f"agent:{a}:jobs", self.job_spend(a)[0], lanes.max_job_usd) for a in jobs]
                + [("run:api", self.api_spent(), self._run_api_cap()),
                   ("run:budget", self.spent(), self.spec.budget_usd)])

    def alert_spend(self) -> None:
        """Record an owner alert the first time a scope reaches 80% and 100% of its cap."""
        recorded = {(r.get("scope"), r.get("level")) for r in self.read("alerts") if r.get("kind") == "spend_alert"}
        for a in caps.alerts_due(self.spend_scopes(), recorded, self.meter.refused):
            self.rec("alerts", "spend_alert", **a)
            self.log(f"spend alert ({a['level']}): {a['summary']}")

    def check(self, need_usd: float = 0.0) -> None:
        if threading.current_thread() is threading.main_thread():
            self.steer.checkpoint()
            self.serve_rollbacks()
        self.alert_spend()
        if self.stop_requested():
            raise Halt("stopped", "stop requested from the launcher")
        if self.elapsed_h() >= (tl := self.timeline_h()):
            raise Halt("timeline", f"timeline of {tl:g} h reached")
        api = self.api_spent()
        api_cap = self._run_api_cap()
        if api >= api_cap:
            raise Halt("budget", f"lane agents' API spend ${api:.2f} reached the run's cap of "
                                 f"${api_cap:.0f}")
        spent = self.spent()
        left = self.spec.budget_usd - spent
        if left < need_usd or left <= 0:
            raise Halt("budget", f"${spent:.2f} of ${self.spec.budget_usd:.0f} spent; " +
                       (f"the next GPU job needs up to ${need_usd:.2f}; a budget of ${math.ceil(spent + need_usd)} or more would fit it"
                        if need_usd else "the budget is used up"))

    # ---- what steering (arc/steering.py) needs from the run ------------------------------------------------------
    def hold_tick(self) -> None:
        """One poll while the owner holds the run (a pause, or a proposal's review window): a stop and the timeline
        still apply, and lane GPU jobs already running are seen through to their verdicts (none start)."""
        if self.stop_requested():
            raise Halt("stopped", "stop requested while the run was held")
        if self.elapsed_h() >= (tl := self.timeline_h()):
            raise Halt("timeline", f"timeline of {tl:g} h reached while the run was held")
        self.serve_jobs(start=False)

    def live_agent_records(self) -> list[dict]:
        """The agent_start records of lane agents still running. Reviewers are left out: the owner steers the work,
        never the independent review of it."""
        done = {r["agent"] for r in self.read("agents") if r.get("kind") == "agent_done"}
        return [r for r in self.read("agents") if r.get("kind") == "agent_start" and r["agent"] not in done
                and r.get("lane") != "review" and agents.alive(r["pid"])]

    def live_agents(self) -> list[str]:
        return [r["agent"] for r in self.live_agent_records()]

    def stop_agent(self, agent: str) -> bool:
        """Stop one running agent (SIGTERM to its sandbox); its clone and branch stay. True if it was running."""
        recs = [r for r in self.live_agent_records() if r["agent"] == agent]
        for r in recs:
            agents.stop(r["pid"])
        return bool(recs)

    def veto_grace_s(self) -> float:
        """How long a vetoed agent has to commit and finish before it is stopped."""
        return 5.0 if self.mock_agents else 300.0

    def where(self) -> str:
        return f"phase {self.current}" + (f", round {self.round_no}" if self.current == "loop" else "")

    def replan(self) -> None:
        """A redirect: recompute the plan (with the owner's edits), propose it again, and run a fresh winner pass that
        sees the owner's direction, before the round ranks levers. Once the engine is deployed the layout stays: the
        re-plan moves the plan's numbers, not what the run measures (plan_once)."""
        res, summary = self.plan_once()
        self.rec("phases", "phase_done", phase="plan",
                 result={**res, "replanned_by": "redirect", "redirects": self.steer.redirects()},
                 summary=f"re-planned on the owner's redirect: {summary}"[:600])
        self.steer.propose_plan(res, summary)
        n = self.winner_pass(self.round_no, tag=f"-redirect{self.steer.redirects()}")
        self.rec("decisions", "decision", summary=f"Redirected by the owner: re-planned, and a fresh winner pass with "
                                                  f"their direction proposed {n} lever(s) before round "
                                                  f"{self.round_no}. The plan: {summary[:300]}")

    def job_minutes(self, job: str, params: dict | None = None) -> float:
        """The wall-minute cap of a job: its fixed part, and for jobs that run loads (one after another) each load."""
        extra = self.spec.reliability.start_extra_min if job in ("reference", "resin") else 0.0
        if job not in ("agentx", "resin"):
            return JOB_MIN[job] + extra
        p, w = params or {}, self.spec.workload
        no_load = job == "resin" and self.spec.stage == "v2"  # stage v2's engine jobs are kernel tests (engine_job)
        conc = ([] if no_load else w.conc) if p.get("conc") is None else p["conc"]
        secs = int(p.get("duration_s") or w.duration)
        each, _ = self.fresh_start(job, {**p, "conc": conc})  # the loads it runs (none for a stage v2 kernel test)
        return JOB_MIN[job] + extra + len(conc) * (each + secs / 60 + self.load_limit_min(job, secs, cache_of(p), conc))

    def load_limit_min(self, job: str, secs: int, prefix_cache: bool = True, conc: list[int] | None = None) -> float:
        """The most minutes a load may take beyond its length: its allowance, or the spec's hard ceiling when one is set
        (reliability.load_ceiling_s: a load still completing requests past its allowance runs on up to it,
        infra/launcher/loadgen.py), so the job's time limit and its budget cover it."""
        allowance = self.load_allowance(job, secs, prefix_cache, conc)[0]
        ceiling = getattr(self.spec.reliability, "load_ceiling_s", None)
        return max(allowance, ceiling / 60) if ceiling else allowance

    def fresh_start(self, job: str, params: dict) -> tuple[float, str]:
        """Minutes per load for its own engine start, and where the number comes from: the fixed benchmark's engine job
        starts a fresh engine for each load (job.py _resin_locked); 1.5 times this run's measured engine start, else
        FRESH_START_MIN, an assumption. 0 for every other job."""
        p, w = params or {}, self.spec.workload
        conc = w.conc if p.get("conc") is None else p["conc"]
        if not (job == "resin" and conc and not p.get("search") and (
                p.get("benchmark") or (getattr(w, "kind", None) == "agentx" and getattr(w, "mode", None) == "official"))):
            return 0.0, ""  # (getattr: a workload without a kind, as test stand-ins have, is not the standard AgentX one)
        ready = float((self.result("engine") or {}).get("ready_s") or 0)  # this run's engine, timed
        if ready:
            return 1.5 * ready / 60, f"1.5 times this run's engine start of {ready:.0f} s"
        return float(FRESH_START_MIN), "an assumption until this run's engine start is timed"

    def load_allowance(self, job: str, secs: int, prefix_cache: bool = True,
                       conc: list[int] | None = None) -> tuple[float, str]:
        """Minutes a load may take beyond its length, and where the number comes from: 1.5 times the most any load at
        least this long took (the ledgers of earlier real runs of this model, GPU, job and mode), else LOAD_MIN, an
        assumption. Official mode allows OFFICIAL_WARMUP_MIN more for its warmups, and counts only official loads (a
        record without a mode is a fast one)."""
        mode = self.spec.workload.mode
        warm, warm_why = self.warmup_minutes(prefix_cache, conc) if mode == "official" else (0, "")
        seen = []
        for f in sorted((ROOT / "runs").glob("*/spec.json")):
            try:
                sp = json.loads(f.read_text())
                if (sp["model"], sp["hardware"]["gpu"]) != (self.spec.model, self.spec.hardware.gpu) or sp.get("dry_run"):
                    continue
                for r in ledger.read(f.parent.name, "jobs"):
                    if (r.get("kind") == "job_done" and r.get("job") == job and int(r.get("duration_s") or 0) >= secs
                            and (r.get("mode") or "fast") == mode):
                        seen += [x for x in (float(m) - int(r["duration_s"]) / 60 for m in r.get("load_minutes") or []) if x > 0]
            except (OSError, ValueError, KeyError, TypeError):
                continue
        if seen:
            lo, hi = LOAD_LIMITS[0], LOAD_LIMITS[1] + warm
            return (min(hi, max(lo + warm, 1.5 * max(seen))), f"measured: up to {max(seen):.1f} minutes on {len(seen)} load(s), "
                    f"times 1.5, kept between {lo + warm:.0f} and {hi:.0f}" + (f"; the warm-up: {warm_why}" if warm else ""))
        return LOAD_MIN + warm, ("an assumption: no load this long has been timed for this model, GPU and engine"
                                 + (f" in {mode} mode; {warm:.0f} of it for the warm-up: {warm_why}" if warm else ""))

    def run_dirs(self) -> list[Path]:
        """Every real run of this model and GPU, in this checkout and in the main checkout (where the shared runs, as
        the fixed benchmark's, are kept), each once."""
        out, seen = [], set()
        for home in dict.fromkeys((ROOT, CANONICAL)):
            for f in sorted((home / "runs").glob("*/spec.json")):
                try:
                    sp = json.loads(f.read_text())
                except (OSError, ValueError):
                    continue
                if f.parent.name in seen or sp.get("dry_run") or (sp.get("model"), (sp.get("hardware") or {}).get("gpu")) != (
                        self.spec.model, self.spec.hardware.gpu):
                    continue
                seen.add(f.parent.name)
                out.append(f.parent)
        return out

    def warmup_minutes(self, prefix_cache: bool = True, conc: list[int] | None = None) -> tuple[float, str]:
        """Minutes an official-mode load's warm-up may take, and where the number comes from, from the best evidence
        there is, times 1.5, at most WARMUP_CAP_MIN:
          1. this engine's own official warm-up with the same prefix-cache setting (the harness's warm-up count times
             the rate it measured: its finished warm-up, or the progress line of one cut off);
          2. else the reference engine's on the same model, GPU and load (`conc`) under the fixed benchmark: the job's
             minutes less its window and its engine start (an upper bound: the drain after the window is in it);
          3. else OFFICIAL_WARMUP_MIN, an assumption, said as one.
        Each warm-up request replays a long conversation, so a warm-up with the cache off (every prompt read whole) says
        nothing about one with it on, and is not used for it."""
        best: tuple[str, float, str] | None = None
        for d in self.run_dirs():
            try:
                for r in _ledger_rows(d, "points"):
                    if r.get("mode") != "official" or r.get("role") not in ("ours", None):
                        continue
                    if point_cache(d, r) not in (None, prefix_cache):
                        continue
                    est = None
                    if r.get("warmup_s") and r.get("warmup_records"):  # a warm-up that finished
                        est = (float(r["warmup_s"]), f"{r['warmup_records']} warm-ups took {float(r['warmup_s']) / 60:.0f} "
                                                     f"minutes in run {d.name}")
                    else:  # a load cut off in its warm-up: the harness's last progress line
                        hits = WARMUP_PROGRESS.findall(str(r.get("harness_tail") or ""))
                        if hits:
                            done, total, el = int(hits[-1][0]), int(hits[-1][1]), float(hits[-1][2])
                            if done:
                                est = (total * el / done, f"{done} of {total} warm-ups back after {el / 60:.0f} minutes in "
                                                          f"run {d.name}, so {total} take about "
                                                          f"{total * el / done / 60:.0f}")
                    if est and (best is None or str(r.get("t", "")) > best[0]):
                        best = (str(r.get("t", "")), est[0], est[1])
            except (OSError, ValueError, KeyError, TypeError):
                continue
        if best is None:
            best = self.reference_warmup(conc)
        if best is None:
            return OFFICIAL_WARMUP_MIN, f"an assumption ({OFFICIAL_WARMUP_MIN} minutes): no official warm-up was measured"
        minutes = min(WARMUP_CAP_MIN, 1.5 * best[1] / 60)
        return minutes, f"measured: {best[2]}; times 1.5, at most {WARMUP_CAP_MIN}: {minutes:.0f} minutes"

    def reference_warmup(self, conc: list[int] | None) -> tuple[str, float, str] | None:
        """The reference engine's latest fixed-benchmark load of this model and GPU at one of `conc` (any load when None):
        (time, warm-up seconds, how), the warm-up taken as the job's minutes less the load's window and engine start."""
        best = None
        for d in self.run_dirs():
            for r in _ledger_rows(d, "benchmark"):
                if r.get("kind") != "load_done" or r.get("engine") == "resin" or r.get("error") or not r.get("minutes"):
                    continue
                if conc and int(r.get("conc") or 0) not in {int(c) for c in conc}:
                    continue
                window = float(r.get("duration_s") or 3600)
                warm = float(r["minutes"]) * 60 - window - float(r.get("ready_s") or 0)
                if warm > 0 and (best is None or str(r.get("t", "")) > best[0]):
                    best = (str(r.get("t", "")), warm, f"the reference ({r.get('engine')}) at {r.get('conc')} users in run "
                            f"{d.name}: its job took {float(r['minutes']):.0f} minutes, less the {window / 60:.0f}-minute window "
                            f"and its {float(r.get('ready_s') or 0) / 60:.0f}-minute start: about {warm / 60:.0f} minutes of "
                            f"warm-up (an upper bound: the drain after the window is in it)")
        return best

    def job_cost(self, job: str, params: dict | None = None) -> float:
        return self.job_minutes(job, params) / 60 * self.price_h

    def must_fit(self, job: str, params: dict) -> None:
        """Refuse a job with loads that the budget or the timeline would cut off: its numbers come back only at the end.
        The refusal says how the time was worked out and what would fit."""
        need, spent, p, w = self.job_minutes(job, params), self.spent(), params, self.spec.workload
        conc, secs = w.conc if p.get("conc") is None else p["conc"], int(p.get("duration_s") or w.duration)
        extra, basis = self.load_allowance(job, secs, cache_of(p), conc)
        limit = self.load_limit_min(job, secs, cache_of(p), conc)
        if limit > extra:
            basis += (f"; a load still completing requests past it may run to the spec's ceiling of {limit:.0f} minutes "
                      "(reliability.load_ceiling_s), so that is reserved")
            extra = limit
        start, start_basis = self.fresh_start(job, params)
        how = (f"{job} needs up to {need:.0f} minutes: {JOB_MIN[job]} for start-up and checks, and {len(conc)} load(s) of "
               f"{secs / 60:.0f} minutes plus {extra:.0f} each ({basis})"
               + (f", plus {start:.0f} each for its own engine start ({start_basis})" if start else ""))
        have = (self.spec.budget_usd - spent) / self.price_h * 60 * 0.95
        if have < need:
            fit = math.ceil(spent + need / 60 * self.price_h / 0.95)
            raise Halt("budget", f"not started: {how}. ${spent:.2f} of the ${self.spec.budget_usd:.0f} budget is spent and the "
                                 f"rest pays for {max(0, have):.0f} minutes. A budget of ${fit} or more would fit this job; "
                                 "later jobs need more")
        have = (self.deadline - time.time()) / 60
        if have < need:
            raise Halt("timeline", f"not started: {how}. The timeline leaves {max(0, have):.0f} minutes. A timeline at least "
                                   f"{math.ceil((need - have) / 60)} h longer would fit this job")

    def waiting(self, st: dict) -> None:
        if st.get("exceeds_operator"):
            why = (f"queued: needs {st['want']} GPUs at once and this launcher's operator runs at most {st['cap']} "
                   f"(state/operator.json gpu_cap)")
        elif st.get("priority") == "lane":
            why = (f"waiting for {st['want']} GPU(s) at lane priority: {st['in_use']}/{st['cap']} leased; a want is "
                   f"posted and the lanes yield the next free GPU to it")
        else:
            why = f"waiting for {st['want']} GPU(s): {st['in_use']}/{st['cap']} leased; the live lanes have priority"
        self.rec("phases", "phase_waiting", phase=self.current, lease=st, summary=why)

    # ---- jobs -------------------------------------------------------------------------------------------------
    def job(self, name: str, params: dict, tag: str, gpu: bool = True) -> dict:
        """Run one Modal job (or its mock). A job that failed outside the engine (arc/failures.py: Modal or the network,
        never the engine, never a fidelity result) runs again, at most spec.reliability.infra_retries times, each
        attempt only after Modal lists the last one as stopped (_run); the retry is recorded and every attempt's files
        are kept."""
        if name == "profile" and gpu and params.get("prompts") == "agentx" and not params.get("prompt_build"):
            # the benchmark's own requests are built on CPU before the GPU lease (cached on the volume by their inputs):
            # Inkling run 3's jobs held their GPUs 268-548 s each while the CPU step ran inside the lease
            pre = self.job("profile_prompts", params, f"{tag}-prompts", gpu=False)
            if pre.get("error") or not pre.get("prompt_build"):
                return {**pre, "error": f"the benchmark-prompt step (before the GPU lease) failed: {pre.get('error')}"}
            params = {**params, "prompt_build": pre["prompt_build"]}
        retries, attempt = self.spec.reliability.infra_retries, 1
        while True:
            res = self._job_once(name, params, tag, gpu)
            kind, why = failures.classify(res)
            # a GPU job runs again only when Modal itself lists the last attempt as stopped: on a person's word alone it
            # may still be running, and a second one would run beside it
            if kind != "infra" or attempt > retries or getattr(self._tls, "end_by_modal", getattr(self, "end_by_modal", None)) is False:
                if attempt > 1:
                    res["attempts"] = attempt
                return res
            kept = self._keep_attempt(self.dir / "jobs" / tag / "result.json")
            self.rec("jobs", "job_retry", job=name, tag=tag, attempt=attempt + 1, of=retries + 1, failure_class=kind,
                     why=why, error=str(res.get("error"))[:600], kept=kept,
                     summary=f"{name} job {tag} failed outside the engine ({why}); running it again, attempt "
                             f"{attempt + 1} of {retries + 1}")
            attempt += 1

    @staticmethod
    def _keep_attempt(result: Path) -> str | None:
        """A failed attempt's result is renamed result.json.attempt-N before the next attempt writes its own."""
        if not result.exists():
            return None
        n = 1
        while result.with_name(f"{result.name}.attempt-{n}").exists():
            n += 1
        to = result.with_name(f"{result.name}.attempt-{n}")
        result.rename(to)
        return to.name

    def _job_once(self, name: str, params: dict, tag: str, gpu: bool = True) -> dict:
        """One attempt of a job. GPU jobs: budget check, low-priority lease, budget watchdog."""
        if self.dry:
            if gpu:
                self.check(self.job_cost(name, params))
            res = self._mock(name, params)
            res = self.decider.mocked(name, params, self.kloop.mocked(name, params, res))
            self.rec("jobs", "job_done", job=name, tag=tag, sim_minutes=res.get("sim_minutes", 0), mock=True,
                     error=res.get("error"))
            return res
        if gpu:
            self.check(0 if name in ("agentx", "resin") else self.job_cost(name, params))
            if name in ("agentx", "resin"):
                self.must_fit(name, params)
            if not GPUS[self.spec.hardware.gpu]["modal"] and not _custom_job_module():
                why = (f"{self.spec.hardware.gpu} has no execution backend on this launcher yet; the plan and the CPU "
                       f"phases are done, and resume continues once a backend offers it")
                self.rec("phases", "phase_waiting", phase=self.current, summary=why)
                raise Halt("no_backend", why)
        params = self.ref_params(name, params)
        d = self.dir / "jobs" / tag
        d.mkdir(parents=True, exist_ok=True)
        left = self.spec.budget_usd - self.spent()
        timeout = int(min(self.job_minutes(name, params) * 60, max(600, left / self.price_h * 3600 * 0.95)))
        params = {**params, "spec": self.spec.model_dump(), "timeout_s": timeout}
        if name in ("agentx", "resin"):  # infra/launcher/loadgen.py: health checks, deadlines, server restarts
            secs = int(params.get("duration_s") or self.spec.workload.duration)
            params["reliability"] = {**self.spec.reliability.model_dump(), "allowance_s": round(self.load_allowance(
                name, secs, cache_of(params), params.get("conc") or self.spec.workload.conc)[0] * 60)}
        # a call an earlier orchestrator left running (its app is detached: infra/launcher/detached.py) is collected,
        # not started again; it keeps the params it was started with
        attach = detached.attachable(remote_end.record_of(d / "result.json"), app_name(self.rid, app_job(name, params)))
        if not attach:
            (d / "params.json").write_text(json.dumps(params, indent=1, default=str))
        job_module = _custom_job_module() or "infra.launcher.job"
        argv = [PY, "-m", job_module, name, "--run", self.rid, "--params", str(d / "params.json"),
                "--out", str(d / "result.json"), *(["--attach"] if attach else [])]
        # an earlier attempt's result (a yielded try, or a job whose orchestrator died before reading it, as when a run is
        # resumed) is set aside, so it is never read as this attempt's
        kept = self._keep_attempt(d / "result.json")
        self.rec("jobs", "job_start", job=name, tag=tag, gpu=gpu, timeout_s=timeout,
                 app=app_name(self.rid, app_job(name, params)), **({"kept_earlier": kept} if kept else {}),
                 **({"attached": {"app_id": attach.get("app_id"), "call_id": attach.get("call_id")}} if attach else {}))
        t0 = time.time()
        if gpu:
            self.wait_while_held(name, tag)  # a hold: no lease, no GPU want, until released (arc/runs.py request_hold)
            while True:
                try:
                    handed = self.adopt_reload_lease(self.spec.hardware.count)  # a reloading predecessor's lease
                    overran_flag = [False]

                    def _mark_overrun() -> None:
                        overran_flag[0] = True
                        self.overran = True

                    self.overran = False
                    with (adopted_lease(handed) if handed else
                          low_priority_lease(self.spec.hardware.count, f"run-{self.rid}-{tag}", on_wait=self.waiting,
                                             place=self.rid, should_stop=self.stop_requested,
                                             promoted=self.lane_priority, priority=self.run_class(),
                                             # its Modal timeout bounds the job: it may backfill behind a reserving
                                             # want, and if it did it is stopped at max_s and rerun like a yield
                                             max_s=timeout + LEASE_SLACK_S, on_overrun=_mark_overrun)) as lease:
                        if reload_pending(self.read("control")):  # new code for this job: the successor runs it
                            self.reload_now(lease, self.spec.hardware.count, f"run-{self.rid}-{tag}", name, tag)
                        self.rec("phases", "phase_running", phase=self.current, summary=f"{name} job running ({tag})")
                        self._keep_attempt(d / "result.json")  # the yielded try's, when this is its rerun
                        t0 = time.time()
                        rc = self._run(argv, d, t0, watch=True, app=app_name(self.rid, app_job(name, params)), lease=lease,
                                       attach=bool(attach), overran_flag=overran_flag)
                    break
                except InterruptedError as e:  # stopped while waiting for its lease: nothing was launched
                    self.rec("jobs", "job_done", job=name, tag=tag, rc=None, minutes=0, never_started=True,
                             error=f"stopped while waiting for its GPU lease, before anything was launched: {e}"[:400])
                    raise Halt("stopped", str(e))
                except Yielded as y:  # released the GPUs to a higher-priority caller; wait for the next window
                    self.rec("jobs", "job_yielded", job=name, tag=tag, summary=str(y)[:300])
                    self.rec("phases", "phase_waiting", phase=self.current,
                             summary=f"yielded the GPU to {y} (GPU scheduling policy); the job reruns when it frees")
                    time.sleep(self.poll)
        else:
            rc = self._run(argv, d, t0, watch=False)
        try:
            res = json.loads((d / "result.json").read_text())
        except (OSError, json.JSONDecodeError):
            res = {"error": f"job {name} wrote no result (rc {rc}); see runs/{self.rid}/jobs/{tag}/job.log"}
        self.rec("jobs", "job_done", job=name, tag=tag, rc=rc, minutes=round((time.time() - t0) / 60, 1),
                 app_id=res.get("app_id"), error=res.get("error"), duration_s=params.get("duration_s"),
                 mode=self.spec.workload.mode, server_restarts=res.get("server_restarts"),
                 server_failures=[{k: f.get(k) for k in ("class", "at", "conc", "restarted", "detail")}
                                  for f in res.get("server_failures") or []],
                 load_minutes=[x for x in (p.get("harness_minutes") for p in res.get("points") or [] if isinstance(p, dict))
                               if isinstance(x, (int, float))])
        return res

    def _overrun(self) -> None:
        """A backfilled lease past its max_s (arc.gpu_lease's overrun watch): the watch loop stops the job (its safe
        point), and it reruns when the window frees, like a yield."""
        self.overran = True

    def _run(self, argv: list[str], d: Path, t0: float, watch: bool, app: str | None = None,
             lease: str | None = None, attach: bool = False, overran_flag: list[bool] | None = None) -> int:
        """Run a job's local process. With `app`, the caller holds a GPU lease: this returns or raises only
        after the job has ended on Modal, however the process ended (arc/remote_end.py). `lease` is that lease's id:
        a keeper process owns it meanwhile, so it outlives an orchestrator that is killed outright. `attach`: the
        process collects the call in the job's record, which is therefore kept as it is."""
        record, ended = remote_end.record_of(d / "result.json"), False
        self._tls.end_by_modal = None
        self.end_by_modal = None  # how this attempt's end was confirmed (None: no GPU job, nothing to confirm)
        if app:
            with self._job_lock:
                self._holding_jobs += 1
                self.holding_job = True
        if app:
            if not attach:
                self._set_aside(record)
            if lease:
                remote_end.keep(lease, self.spec.hardware.count, f"run-{self.rid}-{d.name}", app, record, self.rid)
        try:
            rc, killed = self._run_local(argv, d, t0, watch, record if app else None, overran_flag=overran_flag)
            for _ in range(REATTACH):  # the job process died with its detached call open: another collects it
                if not app or killed or not (call := detached.attachable(record, app)):
                    break
                self.rec("jobs", "job_reattach", app=app, app_id=call.get("app_id"), call_id=call.get("call_id"),
                         summary=f"{app}: its job process ended with the call still open; collecting it (--attach)")
                rc, killed = self._run_local([*argv, *([] if "--attach" in argv else ["--attach"])], d, t0, watch,
                                             record, overran_flag=overran_flag)
            if app:  # every way out, a normal end too: the process ending does not show that its app has
                self._confirm_ended(app, record)
            ended = True
        finally:
            if not ended and app:  # an exception, e.g. a failure in the watch loop
                self._confirm_ended(app, record)
            if app:
                with self._job_lock:
                    self._holding_jobs = max(0, self._holding_jobs - 1)
                    self.holding_job = self._holding_jobs > 0
                    self.confirming = self._confirming_jobs > 0
        if self.term_pending:
            if threading.current_thread() is threading.main_thread():
                sys.exit(143)
            raise Halt("stopped", "run stopped while concurrent gate was active")
        if killed in ("yield", "overrun"):
            raise Yielded(getattr(self._tls, "yield_to", getattr(self, "yield_to", "a higher-priority job")))
        if killed:
            raise Halt({"stop": "stopped", "budget": "budget", "timeline": "timeline"}[killed],
                       f"a running job was stopped: {killed}")
        return rc

    @staticmethod
    def _set_aside(record: Path) -> None:
        """An earlier attempt's record is renamed, never overwritten: this attempt's must hold only its own app."""
        n = 1
        while record.exists():
            to = record.with_name(f"{record.name}.attempt-{n}")
            if not to.exists():
                record.rename(to)
            n += 1

    def _confirm_ended(self, app: str, record: Path | None, unknown: bool = False) -> None:
        """Wait until a job has ended on Modal, and tell people: the phase says so at once, an alert follows."""
        with self._job_lock:
            self._confirming_jobs += 1
            self.confirming = True
        told = {"phase": False, "alert": False, "unconfirmed": False}

        def note(what: str, waited: float) -> None:
            for step in (lambda: self.log(what),
                         lambda: self.rec("jobs", "job_end_waiting", app=app, summary=what),
                         lambda: told["phase"] or (self.rec("phases", "phase_waiting", phase=self.current,
                                                            summary=f"stopping, job not confirmed ended: {what}"),
                                                   told.update(phase=True)),
                         lambda: told["alert"] or waited < ALERT_AFTER_S or (
                             self.rec("alerts", "job_alert", **remote_end.alert(
                                 app, f"stopping, job not confirmed ended: {what}", record=record)),
                             told.update(alert=True)),
                         lambda: told["unconfirmed"] or waited < remote_end.UNCONFIRMED_AFTER_S or (
                             self.rec("alerts", "job_not_confirmed", **remote_end.alert(
                                 app, f"not confirmed after {waited:.0f} s: {what}", remote_end.UNCONFIRMED_TITLE, record)),
                             told.update(unconfirmed=True))):
                try:
                    step()
                except Exception as e:  # noqa: BLE001 - one record that can't be written must not silence the others
                    print(f"[job end] {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        got = None
        try:
            got = remote_end.confirm(app, record, note=note, tick=self.serve_jobs, unknown=unknown)
        except BaseException as e:
            got = getattr(e, "job_end", None)
            raise
        finally:
            with self._job_lock:
                self._confirming_jobs = max(0, self._confirming_jobs - 1)
                self.confirming = self._confirming_jobs > 0
            self._tls.end_by_modal = bool(got and got["modal_gone"])
            self.end_by_modal = bool(got and got["modal_gone"])
            try:
                if got:
                    seen = {"job_id": remote_end.job_id(record), **got, **remote_end.person_seen(sys.argv)}
                    if got["modal_gone"]:
                        self.rec("jobs", "job_end_confirmed", summary=f"{app}: Modal lists the job as stopped", **seen)
                    else:
                        self.rec("jobs", "job_end_not_confirmed", summary=f"{app}: not confirmed: Modal does not list the "
                                 f"job; {remote_end.CONFIRMED_HOW} to have ended", **seen)
                if got and got["modal_gone"] and told["alert"]:
                    self.rec("alerts", **remote_end.resolved(app, record, got))
            except Exception as e:  # noqa: BLE001
                print(f"[job end] {type(e).__name__}: {e}", file=sys.stderr, flush=True)

    @staticmethod
    def lease_granted(label: str, since: str) -> bool:
        """Whether the GPU lease ledger shows a lease granted to `label` (acquired, or handed over by a reloading
        orchestrator) at or after `since` (a ledger time). Unreadable times count as granted: only a clear absence
        says that nothing was launched."""
        try:
            lines = gpu_lease.parse(Path(gpu_lease.LOG).read_text())
        except OSError:
            return True
        t0 = gpu_lease._epoch({"t": since})
        if t0 is None:
            return True
        for r in lines:
            if r.get("op") == "acquire" and r.get("label") == label:
                t = gpu_lease._epoch(r)
                if t is None or t >= t0 - 1:
                    return True
        return False

    def serve_operator_jobs(self) -> None:
        """Jobs an operator asked this run for (POST /v1/runs/{id}/jobs, runs.request_job), at a phase or kernel-loop
        round boundary: each runs once as the run's own job (its lease, budget, engine tree and setting), and its
        outcome is recorded (jobs/operator_job_done) with the measured value against the prediction written before
        it: held when inside the band, killed outside."""
        done = {r.get("tag") for r in self.read("jobs") if r.get("kind") == "operator_job_done"}
        ctl = self.read("control")
        withdrawn = {r.get("tag") for r in ctl if r.get("kind") == "job_cancelled_operator"}
        for req in [r for r in ctl if r.get("kind") == "job_requested_operator"]:
            if req["tag"] in done or req["tag"] in withdrawn:
                continue
            asked = dict(req.get("params") or {})
            if asked.pop("engine", "run") == "main":  # an engine change on main, measured in this run's context
                src = CODE
                commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(CODE), capture_output=True,
                                        text=True).stdout.strip()
            else:
                src, _ = self.integration()
                commit = None
            params = {"resin_src": str(src), **({"setting": self.spec.setting} if self.spec.setting else {}),
                      "tag": req["tag"], "job_suffix": req["tag"], **asked}
            self.log(f"operator job {req['tag']} ({req['job']}), asked by {req.get('by')}: {req.get('why')}"[:300])
            res = self.job(req["job"], params, req["tag"])
            pred = req.get("prediction") or {}
            measured = runs.operator_measure(self.dir, req["tag"], pred["scenario"]) if pred else None
            verdict = None
            if pred and measured is not None:
                lo, hi = pred["band"][:2]
                verdict = "held" if lo <= measured <= hi else "killed"
            sha = self.rec("jobs", "operator_job_done", tag=req["tag"], job=req["job"], by=req.get("by"),
                           engine_tree=str(src), engine_commit=commit, error=res.get("error"), measured=measured, prediction=pred or None, verdict=verdict,
                           summary=(f"operator job {req['tag']}: " + (f"error {str(res.get('error'))[:200]}" if res.get("error")
                                    else f"{pred.get('scenario')} step p50 {measured} ms against the predicted "
                                         f"{pred.get('predicted')} ({pred['band'][0]}..{pred['band'][1]}): {verdict}" if pred
                                    else "done"))[:600])
            done.add(req["tag"])
            if measured is not None and str(pred.get("id") or "").startswith("layout/"):
                self.layout_findings(sha)

    def layout_findings(self, sha: str) -> None:
        """Operator jobs that measured a layout prediction (agreed with the DeepSeek lane, 2026-12-04): each measured
        step goes to the KB under its prediction's id (comm_model.layout_finding, the same builder the plan phase's own
        A/B uses), with its setting and, once the run has measured the candidate's current layout too, the ratio of the
        pair; so the next plan ranks with it and no loop tests it again. A later finding of the same id replaces the
        earlier one (the candidate's is written again when its pair completes)."""
        from arc.planner import comm_model as cm
        found = cm.from_operator_jobs(self.read("jobs"), self.read("control"))
        hw = getattr(self.spec, "hardware", None)
        gpu, count = (getattr(hw, "gpu", None) or "H200"), (getattr(hw, "count", None) or 4)
        verdicts = {(r.get("prediction") or {}).get("id"): r.get("verdict") for r in self.read("jobs")
                    if r.get("kind") == "operator_job_done"}
        preds = {(r.get("prediction") or {}).get("id"): (r.get("prediction") or {}) for r in self.read("jobs")
                 if r.get("kind") == "operator_job_done"}
        for pid, m in found.items():
            pred = cm.prediction_from_id(pid, preds.get(pid, {}).get("predicted"))
            if pred is None:
                continue
            self.kb_write(cm.layout_finding(
                pred, m["step_ms"], verdicts.get(pid) or "measured", self.rid, m.get("tag") or "",
                "current" if pred["current"] else "candidate", sha, gpu, count, setting=m.get("setting"),
                ratio=m.get("ratio_to_current"), current_step_ms=m.get("current_step_ms"), stream="jobs"))

    def look_for_jobs(self) -> None:
        """At every start, before any GPU is taken: an earlier orchestrator of this run may have died with a job
        running. Every job that was started and has no recorded end is confirmed ended."""
        if self.dry:
            return
        left: dict[str, tuple[str, str, str]] = {}
        for r in self.read("jobs"):
            if r.get("kind") == "job_start" and r.get("gpu"):
                left[r["tag"]] = (r.get("app") or "", r.get("job") or "", str(r.get("t") or ""))
            elif r.get("kind") == "job_done":
                left.pop(r.get("tag"), None)
            elif r.get("kind") == "job_end_confirmed":
                left = {t: v for t, v in left.items() if v[0] != r.get("app")}
        said = [str(r.get("summary") or "") for r in self.read("control") if r.get("kind") == "run_stopped"]
        for tag, (app, job, started) in left.items():
            if app:
                record = remote_end.record_of(self.dir / "jobs" / tag / "result.json")
                if not record.exists() and not self.lease_granted(f"run-{self.rid}-{tag}", started):
                    # a job's process is spawned only under its GPU lease (job()): with no lease granted to its label
                    # since its job_start and no launch record, nothing of it was launched (2026-12-04 06:16: an
                    # orchestrator killed with its launcher's service while waiting for the reference job's lease left
                    # its resumed successor waiting for a person to confirm an app that never existed)
                    self.rec("jobs", "job_done", job=job, tag=tag, rc=None, minutes=0, never_started=True,
                             error="its GPU lease was never granted (state/gpu_leases.jsonl: no acquire for "
                                   f"run-{self.rid}-{tag} since its job_start at {started}) and it has no launch record: "
                                   "nothing of it was launched")
                    continue
                if not record.exists() and any(f"run-{self.rid}-{tag}: stopped while waiting for a GPU lease" in x for x in said):
                    # an orchestrator before the job_done above: it recorded, when it stopped, that this job was still
                    # waiting for its lease, and no launch record was ever written, so nothing of it can be running
                    self.rec("jobs", "job_done", job=job, tag=tag, rc=None, minutes=0, never_started=True,
                             error="stopped while waiting for its GPU lease (the run's own run_stopped record); no launch record")
                    continue
                record.parent.mkdir(parents=True, exist_ok=True)
                if call := detached.attachable(record, app):  # its app runs detached: the job's next start collects it
                    self.rec("jobs", "job_left_running", tag=tag, app=app, app_id=call.get("app_id"),
                             call_id=call.get("call_id"), summary=f"{app}: an earlier orchestrator left this job "
                             f"running; it is collected when its phase runs it again, not started anew")
                    continue
                self._confirm_ended(app, record, unknown=not record.exists())

    def _run_local(self, argv: list[str], d: Path, t0: float, watch: bool,
                   record: Path | None = None, overran_flag: list[bool] | None = None) -> tuple[int, str | None]:
        spent0 = self.spent()
        if record:
            remote_end.note_event(record, "spawning")
        with open(d / "job.log", "ab") as log:
            try:
                proc = subprocess.Popen(argv, cwd=str(CODE), stdout=log, stderr=subprocess.STDOUT,
                                        start_new_session=True)
            except Exception:
                if record:  # no process was made, so it can have started nothing
                    remote_end.note_event(record, "spawn_failed")
                raise
        with self._job_lock:
            self._active_procs.add(proc)
            self.job_proc = proc
        if record:
            remote_end.note_event(record, "spawned", pid=proc.pid, born=remote_end.born(proc.pid))
        killed = None
        try:
            while proc.poll() is None:
                time.sleep(15)
                if threading.current_thread() is threading.main_thread():
                    self.serve_jobs()  # lane GPU jobs keep starting and finishing while this job runs
                if not watch:
                    continue
                running = (time.time() - t0) / 3600 * self.price_h
                hw = None if self.lane_priority() or self.scored_started(d / "job.log") else should_yield(self.run_class() or "run")
                # (a launch-class run yields to nothing above its class: run 1204-013634's traced re-measure yielded at once to
                # a launch-class fixed benchmark that queued after it)
                if spent0 + running > self.spec.budget_usd:
                    killed = "budget"
                elif hw:
                    killed = "yield"
                    self._tls.yield_to = f"{hw['label']} ({hw['gpus']} GPU)"
                    self.yield_to = self._tls.yield_to
                elif (overran_flag and overran_flag[0]) or (overran_flag is None and getattr(self, "overran", False)):
                    killed = "overrun"
                    self._tls.yield_to = "the want it backfilled behind (its max_s ran out)"
                    self.yield_to = self._tls.yield_to
                elif self.stop_requested() or self.term_pending:
                    killed = "stop"
                elif time.time() > self.deadline:
                    killed = "timeline"
                if killed:
                    if record is not None:
                        self.confirming = True  # from here a second stop must not free the GPU
                    self.log(f"stopping the job: {killed}")
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(120)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                    break
            rc = proc.wait()
        finally:
            with self._job_lock:
                self._active_procs.discard(proc)
                if self.job_proc is proc:
                    self.job_proc = next(iter(self._active_procs), None)
        return rc, killed

    @staticmethod
    def scored_started(log: Path) -> bool:
        """Whether the job's scored part has started (SCORED_STARTED in its own log): it is then never preempted."""
        try:
            with open(log, "rb") as fh:
                return bool(SCORED_STARTED.search(fh.read().decode(errors="replace")))
        except OSError:
            return False

    def _mock(self, name: str, p: dict) -> dict:
        feas = self.result("feasibility") or {}
        if name == "fetch":
            return mocks.fetch(self.spec, feas)
        if name == "reference":
            return mocks.reference(self.spec, self.rid, self.dir / "artifacts" / "reference")
        if name == "agentx":
            return mocks.agentx(self.spec, p["conc"])
        if name == "resin":
            ref = (self.result("reference") or {}).get("accuracy") or {}
            return mocks.resin(self.spec, feas, p.get("resin_src"), p.get("conc") or [], ref.get("acc"),
                               diagnostic=bool(p.get("diagnostic")), engine_config=p.get("engine_config"),
                               engine_env=p.get("engine_env"), search=p.get("search"), duration_s=p.get("duration_s"))
        if name == "kar":
            return mocks.kar(p.get("task", "task"))
        if name == "profile_prompts":  # the benchmark's own requests (dry runs: none built)
            return {"prompt_build": {"file": "mock", "sha256": None, "cache": "mock", "key": None}, "mock": True}
        if name == "profile":  # stage v3's drill-downs and site gates (arc/overhead_mocks.py)
            from arc import overhead_mocks
            return overhead_mocks.profile(self, p)
        if name == "inspect":
            cfg, meta = mocks.checkpoint_config(self.spec.model)
            return {"config": cfg, "meta": {**meta, "gated": False}}
        if name == "hwprobe":
            return mocks.hwprobe(self.spec, self.dir / "artifacts" / "hwprobe")
        raise ValueError(name)

    # ---- knowledge base (arc/kb) -------------------------------------------------------------------------------
    def kb_scope(self) -> dict:
        """This run's scope in the knowledge base: model family, GPU type and architecture, engine, workload."""
        from arc.planner import hardware
        fam = str(self._cfg_cached().get("model_type") or "").removesuffix("_text") or None
        try:
            arch = hardware.get(self.spec.hardware.gpu).arch
        except KeyError:
            arch = None
        wr = self.workload_regime()
        return {"family": fam, "hardware": self.spec.hardware.gpu, "arch": arch, "engine": "resin",
                "workload": self.spec.workload.kind, "regime": wr["bound"] if wr else None,
                "conc": sorted(self.spec.workload.conc)}

    def capabilities(self) -> set[str]:
        """Capabilities this run has merged (a lever may declare `provides`, e.g. mixed_prefill_decode_step): a KB
        finding conditioned on one stops applying once it lands."""
        return {c for v in self.lever_states().values() if v.get("status") == "merged" for c in v.get("provides") or []}

    def kb_check_chain(self) -> None:
        """Re-walk the shared KB's hash chain before trusting it for ranking; record a break once (only the valid
        prefix is read)."""
        st = kb.chain()
        if not st["ok"] and not getattr(self, "_kb_chain_noted", False):
            self._kb_chain_noted = True
            self.rec("decisions", "decision", summary=(
                f"The shared KB's hash chain breaks at record {st['bad_at']} of {st['lines']} ({st['why']}): ranking "
                f"uses the seed and the {len(st['records'])} records before the break."))

    def kb_features(self) -> list[str] | None:
        """The model's and the deployment's features, as KB findings are matched on them (arc/kb/registry.py:
        feature_tags), read from the checkpoint's config like kb_scope's family. None when the config names no model
        type: then no finding is filtered on features."""
        from arc.kb import registry
        return registry.feature_tags(registry.model_features(self._cfg_cached()), gpus=self.spec.hardware.count)

    def kb_brief(self, lane: str) -> tuple[str, list[str]]:
        """The knowledge base's section of a lane's brief (arc/kb/brief.py): the findings whose scope and features fit
        this run, in sections, the lane's topics first; and the ids shown, which agent_start records."""
        from arc.kb import brief
        blind = self.spec.kernel_loop.blind if lane in BLIND_LANES else None
        return brief.text(lane, gpus=self.spec.hardware.count, **self.kb_scope(), features=self.kb_features(),
                          exclude=brief.blind_filter(blind) if blind else None)

    def kb_text(self, lane: str = "winner") -> str:
        """The findings relevant to this run, as a lane's brief shows them."""
        return self.kb_brief(lane)[0]

    def kb_write(self, f: kb.Finding) -> bool:
        """Record what this run measured. Real runs add it to the shared KB; dry runs and runs with mock agents keep it
        in their own ledger (sample data never enters the KB). A finding the KB refuses is recorded with the reason,
        never raised. True when the KB stored it."""
        from dataclasses import asdict
        if self.dry or self.mock_agents:
            f.sample = True
            self.rec("kb", "finding", finding=asdict(f), stored=False, summary=f"(sample) {f.claim}"[:300])
            return False
        try:
            sha = kb.add(f)
            self.rec("kb", "finding", finding=asdict(f), stored=True, kb_sha=sha, summary=f.claim[:300])
            return True
        except ValueError as e:
            self.rec("kb", "finding_refused", id=f.id, reason=str(e)[:400], summary=f"KB refused {f.id}: {e}"[:300])
            return False

    def kb_from_accounting(self, rows: list[dict], sha: str, tag: str) -> None:
        """A measurement finding: where this run's time goes, per regime (the largest gaps)."""
        gaps = sorted(accounting.open_gaps(rows), key=lambda r: -(r.get("gap_ms") or 0))[:3]
        if not gaps:
            return
        sc = self.kb_scope()
        what = "; ".join(f"{r['phase']} in {r['regime']}: {r['measured_ms']} ms against a {r['floor_ms']} ms floor"
                         for r in gaps)
        self.kb_write(kb.Finding(
            id=f"{self.rid}/accounting/{tag}", kind="measurement", scope={k: v for k, v in sc.items() if v},
            claim=f"{self.spec.model} on {self.spec.hardware.count}x {self.spec.hardware.gpu} ({self._workload_text()})"
                  f", largest time-accounting gaps: {what}.",
            evidence=[{"kind": "ledger", "run": self.rid, "stream": "accounting", "sha": sha}],
            date=time.strftime("%Y-%m-%d"), confidence="medium", measured_by=f"run {self.rid}",
            topics=["regime"] + sorted({r["phase"] for r in gaps})))

    def kb_from_gate(self, req: dict, v: dict, sha: str) -> None:
        """Keep blocked/ambiguous losses local; a review repair must not supersede its confirmed parent."""
        from arc.meta_learner import speed_regression
        if v.get("verdict") not in ("confirmed", "neutral") and not speed_regression(v):
            return
        if req.get("review_fix") or v.get("review_fix") or self.lever_states().get(req["lever"], {}).get("review_fix"):
            return
        perf = v.get("perf") or {}
        sc = {k: v2 for k, v2 in self.kb_scope().items() if v2}
        older, _ = kb.applicable(req["lever"], **sc)  # a newer measurement in the same scope supersedes older ones
        self.kb_write(kb.Finding(
            id=f"{self.rid}/gate/{req['request']}", kind="lever_result", scope=sc,
            supersedes=[f.id for f in older if all(f.scope.get(k) == sc.get(k) for k in sc)],
            claim=f"{req['lever']}: {v['verdict']} on {self.spec.model}, {self.spec.hardware.count}x "
                  f"{self.spec.hardware.gpu} ({self._workload_text()}): {v.get('reason')}"[:600],
            effect={"verdict": v["verdict"], "metric": perf.get("metric"), "delta_pct": perf.get("delta_pct")},
            levers=[kb.lever_id(req["lever"])],
            evidence=[{"kind": "ledger", "run": self.rid, "stream": "gate", "sha": sha},
                      {"kind": "commit", "commit": req["commit"]}],
            date=time.strftime("%Y-%m-%d"), confidence="medium", measured_by=f"run {self.rid}, agent {req['agent']}",
            topics=[t for t in [req.get("lane")] if t]))

    # ---- phase order: measure the real workload before any lever lane (docs/lessons.md #4) ----------------------
    def workload_key(self) -> dict:
        w = self.spec.workload
        return {"kind": w.kind, "mode": w.mode, "conc": sorted(w.conc), "isl": w.isl, "osl": w.osl,
                "trace_name": w.trace_name}

    def workload_regime(self) -> dict | None:
        """The latest time accounting of the served workload (kind, mode, every concurrency point), or None."""
        recs = [r for r in self.read("accounting") if r.get("kind") == "workload_regime"
                and accounting.regime_matches(r, self.workload_key())]
        return recs[-1] if recs else None

    def ensure_workload_regime(self) -> dict:
        """Lever lanes need the workload's time accounting. If it is missing (the engine pass had no step tap, or
        an old run is resumed), measure it with a diagnostic pass of the workload; if that can't produce it either,
        halt with phase_order rather than optimize blind."""
        wr = self.workload_regime()
        if wr:
            return wr
        self.rec("decisions", "decision", summary=(
            f"No time accounting exists for the served workload ({self._workload_text()}). Measuring it with a "
            f"diagnostic pass before any lever lane starts (lessons #4: decode was optimized first on a workload that "
            f"turned out prefill-bound)."))
        self.check(self.job_cost("resin"))
        integ, _ = self.integration()
        tag = f"regime-r{self.round_no}"
        res = self.engine_job(integ, tag=tag, diagnostic=True)
        if not res.get("error"):
            self.record_points(res, role="ours", round_no=self.round_no, tag=tag)
            self.account(res, round_no=self.round_no, tag=tag)
        wr = self.workload_regime()
        if not wr:
            raise Halt("phase_order", "no time accounting for the served workload: the diagnostic pass "
                                      + (f"failed ({res['error'][:200]})" if res.get("error") else
                                         "recorded no step mix") + "; lever lanes stay refused (lessons #4)")
        return wr

    def require_workload_regime(self, picks: list[dict]) -> None:
        """The invariant behind the phase order: no lever lane starts without the workload's time accounting.
        Only the bring-up port that p_engine itself stages is exempt (no engine to measure yet): the exemption is a
        flag set here, never a lane name a proposal could carry."""
        levers = [p for p in picks if p.get("bringup") is not True]
        if levers and not self.workload_regime():
            why = (f"refused {len(levers)} lever lane(s) ({', '.join(p['lane'] for p in levers)}): no time accounting "
                   f"for the served workload ({self._workload_text()}) yet (lessons #4)")
            self.rec("loop", "lanes_refused", round=self.round_no, levers=[p["lever"] for p in levers], summary=why)
            raise Halt("phase_order", why)

    # ---- phases -----------------------------------------------------------------------------------------------
    def parallelism(self) -> tuple[dict, str]:
        """Stage v0.5 (docs/researcher_spec.md): every split of this model over the spec's GPUs, with its bounds, measured
        message times, memory fit and whether the engine runs it (arc/planner/parallelism.py). Written to
        artifacts/parallelism.json and .md, and its best rows to the ledger as predictions, before anything is measured.
        A model the analysis can't read is said, never a reason to stop the run."""
        from arc.planner import parallelism as par
        hw = self.spec.hardware
        try:
            mach = par.machine_for(hw.gpu, hw.count)
            a = par.analyse(self.spec.model, mach)
            d = {"schema": par.SCHEMA, "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "assumptions": [], "analyses": [a],
                 "nccl_check": par.nccl_check(par.hardware(par.MACHINES["h200x4"])),
                 "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=CODE, capture_output=True, text=True).stdout.strip() or None}
        except Exception as e:  # noqa: BLE001 - recorded in the plan phase's own result, which the caller writes
            return {"error": f"{type(e).__name__}: {e}"[:400]}, f"the parallelism analysis could not run ({type(e).__name__})"
        art = self.dir / "artifacts"
        art.mkdir(parents=True, exist_ok=True)
        comm = None
        if "DeepSeek-V4.1" in self.spec.model and hw.gpu == "H200" and hw.count == 4:
            # the layouts ranked by the calibrated comm model, with predictions the profile phase can test
            # (arc/planner/comm_model.py); a failure is said in the table, never a reason to stop
            try:
                from arc.planner import comm_model as cm
                comm = cm.report()
                d["comm_model"] = comm
                (art / "comm_model.md").write_text(cm.markdown(comm))
            except Exception as e:  # noqa: BLE001
                d["comm_model"] = {"error": f"{type(e).__name__}: {e}"[:400]}
        (art / "parallelism.json").write_text(json.dumps(d, indent=1))
        (art / "parallelism.md").write_text(par.markdown(d, data="artifacts/parallelism.json"))
        if comm:
            top = {t["load"]: t["rows"][0]["name"] for t in comm["ranking"]}
            self.rec("plan", "layouts_ranked", file="artifacts/parallelism.json", page="artifacts/comm_model.md",
                     predictions=comm["predictions"], best_by_load=top,
                     summary=f"layouts ranked by predicted decode step at the sweep's loads (comm model calibrated on "
                             f"profile B-1): best at 1 user {top.get(1)}, at 32 users {top.get(32)}; "
                             f"{len(comm['predictions'])} predictions with kill conditions")
        rows = {r["id"]: r for r in a["rows"]}
        best = {k: v for k, v in a["best"].items()}
        pred = []
        for key in ("decode_short/1", "decode/16", "decode/64", "prefill/100000"):
            phase, size = key.split("/")
            for rid in dict.fromkeys(filter(None, [(best[key]["by_bound"] or [None])[0], best[key]["engine_best"]])):
                x = rows[rid][phase][size]
                pred.append({"split": rid, "phase": phase, "size": int(size), "bound_ms": x["bound_ms"], "binds": x["binds"],
                             "projected_ms": x["projected_ms"], "messages_measured": x["messages_measured"],
                             "engine_runs_it": rows[rid]["runs_today"]["can"]})
        self.rec("plan", "parallelism_predicted", file="artifacts/parallelism.json", splits=len(a["rows"]), predictions=pred,
                 summary=f"{len(a['rows'])} splits of {a['model']} on {mach.label}; best one-user step by bound "
                         f"{(best['decode_short/1']['by_bound'] or ['none'])[0]}, best the engine runs {best['decode_short/1']['engine_best']}")
        eb = best["decode_short/1"]["engine_best"]
        text = (f"{len(a['rows'])} splits analysed (artifacts/parallelism.md); the best the engine runs for one user: {eb} "
                f"(bound {rows[eb]['decode_short']['1']['bound_ms']:.2f} ms, projected {rows[eb]['decode_short']['1']['projected_ms']:.2f} ms)"
                if eb else f"{len(a['rows'])} splits analysed (artifacts/parallelism.md); the engine runs none of them on this hardware")
        return {"file": "artifacts/parallelism.json", "page": "artifacts/parallelism.md", "splits": len(a["rows"]), "best": best,
                "predictions": pred}, text

    def stage_skips(self, name: str, unsupported: bool = False) -> str | None:
        """Why the run's stage leaves phase `name` out (None: it runs). v0, v0.5 and v1 run their own phases
        (arc.spec.STAGE_PHASES); a full run leaves out the profile phase, which only stage v1 runs so far."""
        stage = self.spec.stage
        allowed = STAGE_PHASES.get(stage)
        if allowed is not None:
            # stage v0: a model Resin can't run gets the reference too: the port's gate judges it against the reference
            if name in allowed or (stage == "v0" and name == "reference" and unsupported):
                return None
            if stage == "v2":
                return ("not part of stage v2: the engine is known, the kernel loop optimizes it (docs/researcher_spec.md, "
                        "docs/v2_deepseek.md)")
            if stage == "v3":
                return ("not part of stage v3: v1 measured the engine, the overhead loop removes what is not GPU work "
                        "(docs/researcher_spec.md, docs/v3_overheads.md)")
            return f"not part of stage {stage} (docs/researcher_spec.md)"
        if name == "profile":
            return "the profile phase runs in stage v1 (docs/inkling_v05_v1.md); a full run does not run it yet"
        return None

    def profile_plan(self) -> dict:
        """What stage v1 profiles: the engine's own setting for this model, GPU and count (the named setting the product
        starts, else the registry preset), the owner's situations (arc.profile_phase.scenarios) plus a decode scenario at
        each workload load between one user and the setting's max batch, and the jobs of the profile phase's plan."""
        from arc import profile_phase as PP
        from infra.launcher import named_settings
        from infra.launcher.registry import resin_runner
        sp, hw = self.spec, self.spec.hardware
        found = named_settings.find(sp.model, hw.gpu, hw.count)
        rr = resin_runner(sp.model, hw.gpu, hw.count)
        if found:
            name = getattr(sp, "setting", None) or found["default"]  # the run's named setting (stage v2's field), else the default
            eng = dict(found["settings"][name]["engine"])
            topo = {**(rr.get("topology") or {}), **((found["settings"][name].get("layout") or (found.get("layouts") or [{}])[0]) or {})}
            source = f"named setting {name!r} ({named_settings.__name__}, gate {found['settings'][name].get('gate')})"
        else:
            name, eng, topo = None, dict(rr.get("engine") or {}), dict(rr.get("topology") or {})
            source = f"registry preset {rr.get('name')}"
        context = int(eng.get("context") or rr.get("context_length") or 0)
        max_batch, chunk = int(eng.get("max_batch") or 1), int(eng.get("chunk") or 4096)
        # the workload's own loads too (the benchmark's users per step), not only one user and the max batch: D3-<n>
        loads = sorted({int(c) for c in sp.workload.conc if 1 < int(c) < max_batch})
        scens = PP.scenarios(context, max_batch, loads=loads)
        PP.check_plan(scens)
        jobs = [{"job": j, "tag": j, "tool": None} for j, _, tools in PP.JOB_PLAN if j != "D"]
        # nsys: the timeline; ncu-metrics: every kernel node's time, DRAM bytes and tensor instructions in one pass (nothing
        # backed up for replay); ncu-tensor: tensor ops and FFMA, three passes (backs up what a kernel can reach)
        jobs += [{"job": "D", "tag": "D-nsys", "tool": "nsys", "steps": 20},
                 {"job": "D", "tag": "D-ncu-metrics", "tool": "ncu-metrics", "steps": 1},
                 # the prompt-reading kernels the decode window never runs: one P2 step (the read's middle) under ncu,
                 # filtered to the kernels this run's records hold that no ncu job has measured yet (filled in when the job
                 # is reached; skipped if none). One step: every depth runs the same kernel functions, and ncu replays
                 # each launch (run 2's 3-step ncu window ran past 30 min)
                 {"job": "B", "tag": "P-ncu-metrics", "tool": "ncu-metrics", "only": ["P2"], "windows": {"P2": 1},
                  "ncu_unmeasured": True},
                 {"job": "D", "tag": "D-ncu-tensor", "tool": "ncu-tensor", "steps": 1}]
        for other in sp.profile_compare:  # another named setting against the run's own, on one engine (env variants)
            if not found or other not in found["settings"]:
                raise Refused(f"profile_compare: {other!r} is not a named setting of {sp.model} on {hw.count}x {hw.gpu}")
            mine, theirs = found["settings"][name], found["settings"][other]
            if (mine.get("engine") or {}) != (theirs.get("engine") or {}) or set(mine.get("env") or {}) - set(theirs.get("env") or {}):
                raise Refused(f"profile_compare: {other!r} differs from {name!r} in more than environment switches it adds; "
                              f"two engine configurations can't share one engine")
            env = {k: v for k, v in (theirs.get("env") or {}).items() if (mine.get("env") or {}).get(k) != v}
            jobs.append({"job": "B", "tag": f"B-{other}", "tool": None, "only": ["P2"], "compare": other,
                         "variants": [{"suffix": other, "env": env}]})
        held = [dict(j, why=PROFILE_TOOLS_HELD[j["tool"]]) for j in jobs if j.get("tool") in PROFILE_TOOLS_HELD]
        jobs = [j for j in jobs if j.get("tool") not in PROFILE_TOOLS_HELD]
        return {"setting": name, "engine": eng, "topology": topo, "source": source, "context": context, "max_batch": max_batch,
                "chunk": chunk, "loads": loads, "scenarios": scens, "jobs": jobs, "held": held,
                "job_scenarios": {j: list(ids) for j, ids, _ in PP.JOB_PLAN}}

    def scenario_bounds(self) -> tuple[dict, str]:
        """v0.5's bound for each situation v1 profiles, for the engine's own layout (arc/planner/scenario_bounds.py):
        written to artifacts/scenario_bounds.json and to the ledger as predictions before anything is measured."""
        from arc.planner import scenario_bounds as SB
        try:
            plan = self.profile_plan()
            rows = SB.table(self.spec.model, self.spec.hardware.gpu, self.spec.hardware.count, plan["topology"],
                            plan["scenarios"], plan["chunk"])
        except Exception as e:  # noqa: BLE001 - recorded in the plan phase's result, never a reason to stop it
            return {"error": f"{type(e).__name__}: {e}"[:400]}, f"the per-scenario bounds could not be calculated ({type(e).__name__})"
        d = {"model": self.spec.model, "hardware": self.spec.hardware.model_dump(), "setting": plan["setting"],
             "source": plan["source"], "topology": plan["topology"], "chunk": plan["chunk"], "context": plan["context"],
             "max_batch": plan["max_batch"], "rows": rows,
             "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=CODE, capture_output=True, text=True).stdout.strip() or None}
        art = self.dir / "artifacts"
        art.mkdir(parents=True, exist_ok=True)
        (art / "scenario_bounds.json").write_text(json.dumps(d, indent=1))
        pred = [{"scenario": r["id"], "bound_ms": (r["bound"] or {}).get("bound_ms"), "binds": (r["bound"] or {}).get("binds")}
                for r in rows]
        self.rec("plan", "scenario_bounds_predicted", file="artifacts/scenario_bounds.json", predictions=pred,
                 summary="v0.5's bound per v1 scenario: " + "; ".join(f"{x['scenario']} {x['bound_ms']} ms" for x in pred if x["bound_ms"]))
        return ({"file": "artifacts/scenario_bounds.json", "predictions": pred},
                f"bounds for {sum(1 for x in pred if x['bound_ms'])} of {len(pred)} v1 scenarios (artifacts/scenario_bounds.json)")

    def p_plan(self) -> tuple[dict, str]:
        """Phase 0: the deployment plan, proposed to the owner (`plan-1`, arc/steering.py): accepted as it is unless
        they edit it inside the run's review window (and still editable afterwards while the run can honour it)."""
        res, summary = self.plan_once()
        res["parallelism"], ptext = self.parallelism()
        summary += f"; {ptext}"
        if self.spec.stage in ("v0.5", "v1"):  # the bound of each situation v1 profiles, before any measurement
            res["scenario_bounds"], stext = self.scenario_bounds()
            summary += f"; {stext}"
        sizes = eval_sizes(self.spec, ROOT, gsm8k_measured=((self.result("reference") or {}).get("accuracy") or {}).get("n"))
        if sizes:  # each eval's size against the user's tolerance, before any data; the rule is never loosened
            res["evals"] = sizes
            summary += "".join(f"; {s['text']}" for s in sizes if s["too_small"])
        return self.steer.propose_plan(res, summary)

    def plan_once(self) -> tuple[dict, str]:
        """The plan as it is now. Once the engine phase has started, the recorded deployment stays the one that phase
        started with, whatever the planner picks or leaves off its list for a new SLO; what it would pick now is
        recorded as `suggested`, never as the deployment."""
        res, summary = self.compute_plan()
        kept, deployed = steering.deployed_plan(self.rid), True
        try:
            cands = json.loads((self.dir / "artifacts" / "plan.json").read_text()).get("candidates") or []
        except (OSError, ValueError):
            cands = []
        if kept is None:  # before the engine phase: the owner's pick stands even when the plan leaves it off its list
            pick, deployed = steering.layout_in_force(None, self.spec), False
            if not pick["chosen"] or not res.get("chosen") or pick["chosen"] in {c.get("id") for c in cands}:
                return res, summary
            kept = pick
        out = steering.keep_deployed(res, kept, cands)
        if not out.get("kept_deployed"):
            return out, summary
        out["kept_deployed"] = deployed
        name = f"the {kept.get('chosen_by')}'s pick" if not deployed else "its deployed layout" if kept["chosen"] else \
            "no planned layout (it entered the engine phase without one)"
        name += f", {steering.layout_name(kept)}" if kept["chosen"] else ""
        off = ", which the plan leaves off its list (so it has no prediction there)" \
            if out["on_new_list"] is False else ""
        return out, f"the run keeps {name}{off}; the planner's pick is only a suggestion: {summary}"

    def compute_plan(self) -> tuple[dict, str]:
        """The deployment plan (arc.planner) for this model, GPU type and count, workload and SLO. The user's or
        owner's chosen deployment (spec.deployment) is recorded as the choice; otherwise the planner's pick for the
        SLO."""
        from arc.planner import api as plan_api
        sp, dep = self.spec, self.spec.deployment
        req = plan_api.PlanRequest(model=sp.model, revision=sp.revision,
                                   hardware={"gpu": sp.hardware.gpu, "count": dep.gpus if dep and dep.gpus else
                                             sp.hardware.count},
                                   workload=sp.workload.model_dump(exclude={"trace_jsonl"}), slo=sp.slo.model_dump())
        try:
            plan = plan_api.plan(req)
        except Exception as e:  # noqa: BLE001 - the plan informs the run; a model it can't parse doesn't stop it
            return ({"error": f"{type(e).__name__}: {e}"[:400], "deployment": dep.model_dump() if dep else None},
                    f"the planner could not model this checkpoint ({type(e).__name__}: {str(e)[:160]}); the run "
                    f"continues on the spec's hardware")
        out = self.dir / "artifacts" / "plan.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        gpu_jobs.keep_aside(out)  # a re-plan's predecessor is renamed, never overwritten
        out.write_text(json.dumps(plan, indent=1))
        if not plan["candidates"]:  # nothing fits this count; feasibility refuses next, and the note says what would fit
            note = "; ".join(plan.get("notes") or ["no layout fits"])
            return ({"plan": "artifacts/plan.json", "chosen": None, "notes": plan.get("notes"),
                     "deployment": dep.model_dump() if dep else None, "searched": plan["searched"]}, note)
        cands = {c["id"]: c for c in plan["candidates"]}
        pick = dep.candidate if dep and dep.candidate in cands else plan["picks"].get("slo") or plan["picks"]["throughput"]
        c = cands.get(pick) or plan["candidates"][0]
        cal = plan.get("calibration") or {}
        at = c.get("at_slo") or {}
        res = {"plan": "artifacts/plan.json", "picks": plan["picks"], "chosen": c["id"], "label": c["label"],
               "knowledge": [k["id"] for k in plan.get("knowledge") or []],
               "engine": c.get("engine"), "gpus": c["gpus"], "pools": c["pools"], "at_slo": c.get("at_slo"),
               "extrapolated": c.get("extrapolated"),
               "chosen_by": ((getattr(dep, "chosen_by", None) or "user") if pick == (dep and dep.candidate)
                             else "planner"),
               "deployment": dep.model_dump() if dep else None, "slo": plan["slo"], "searched": plan["searched"],
               "calibration": {k: cal.get(k) for k in ("points", "collapsed", "mape_tput_pct", "mape_intvty_pct",
                                                        "mape_ttft_pct")},
               "best_overall": plan.get("best_overall")}
        who = "the pick for the SLO is" if res["chosen_by"] == "planner" else f"the {res['chosen_by']} chose"
        summary = (f"{plan['searched']} layouts searched on {sp.hardware.gpu}; "
                   f"{who} {c['gpus']}x {c['label']} ({c.get('engine')})"
                   + (f": predicted {at.get('tput_per_gpu'):,} tok/s/GPU at {at.get('p90_intvty')} tok/s/user p90"
                      if at else ": no point meets the SLO")
                   + (f"; calibration on this hardware: mean error {cal.get('mape_tput_pct')}% tok/s/GPU, "
                      f"{cal.get('mape_intvty_pct')}% tok/s/user over {cal.get('points')} published points"
                      if cal.get("points") else "; no measured point calibrates this hardware")
                   + ("; extrapolated: " + c["extrapolated"] if c.get("extrapolated") else "")
                   + (_best_overall_text(plan["best_overall"]) if plan.get("best_overall") else ""))
        return res, summary

    def checkpoint_config(self) -> tuple[dict | None, dict | None]:
        """(config, meta) of a checkpoint Hugging Face can't give anonymously (docs/bringup_g1.md): a folder on this
        machine is read here; a folder on the volume, or a gated or private repo through the run's token secret, by
        the CPU inspect job. (None, None): feasibility reads Hugging Face itself."""
        w = self.spec.weights
        if w.local:
            return feasibility.local_checkpoint(w.path)
        if not w.path:
            return None, None
        return self.inspect_checkpoint()

    def inspect_checkpoint(self) -> tuple[dict, dict]:
        res = self.job("inspect", {}, "inspect", gpu=False)
        if res.get("error"):
            raise RuntimeError(f"could not read the checkpoint's config: {res['error']}"[:600])
        return res["config"], res["meta"]

    def p_feasibility(self) -> tuple[dict, str]:
        cfg, meta = self.checkpoint_config()
        res = feasibility.assess(self.spec, cfg, meta)
        if (res.get("gated") or res.get("error")) and cfg is None and self.spec.weights.hf_token_secret:
            cfg, meta = self.inspect_checkpoint()  # gated or private: read with the run's token, in Modal
            res = feasibility.assess(self.spec, cfg, meta)
        if cfg is not None:  # later phases read the model's config from this record, not anonymously from the Hub
            res["config"] = cfg
        if res.get("error") and self.dry:  # offline CI: a bundled config fixture, when one exists for this model
            fx = mocks.config_fixture(self.spec.model)
            if fx:
                res = feasibility.assess(self.spec, *fx)
                res["notes"].append("Hugging Face unreachable: used the bundled config fixture (dry run).")
        if not res.get("fits"):
            raise Refused(res.get("verdict") or "does not fit")
        try:
            from infra.launcher.registry import _specs, resin_runner
            res["resin"] = resin_runner(self.spec.model, self.spec.hardware.gpu, self.spec.hardware.count)
        except Exception as e:  # noqa: BLE001
            res["resin"] = {"supported": False, "reason": f"registry unavailable: {e}"[:200]}
        if not res["resin"].get("supported"):  # say exactly what is missing; the port lane gets it as its brief
            try:
                from arc import support
                fx = mocks.config_fixture(self.spec.model) if self.dry else None
                full = cfg or res.get("config") or (fx[0] if fx else None) or \
                    feasibility._fetch(self.spec.model, self.spec.revision)[0]
                gap = support.gaps(full, self.spec.hardware.gpu, qualified={s["name"]: s["supported_gpus"] for s in _specs()})
                res["resin"]["missing"] = gap["parts"]
                res["resin"]["missing_summary"] = gap["summary"]
            except Exception as e:  # noqa: BLE001 - the verdict still says Resin has no runner
                res["resin"]["missing_summary"] = f"could not compare the model's parts with Resin's: {type(e).__name__}: {e}"[:300]
            return res, (f"{res['verdict']} Resin can't run it yet ({res['resin'].get('reason')}). Missing: "
                         f"{res['resin'].get('missing_summary')}")
        return res, res["verdict"]

    def p_hardware(self) -> tuple[dict, str]:
        """Bring-up: measure what these GPUs deliver (infra/hwprobe.py) unless the KB holds a fresh measurement of
        this GPU type and count; store each number as a KB finding with its evidence. Floors read the profile."""
        hw = self.spec.hardware
        gpu, n = hw.gpu, hw.count
        if hw.probe == "never":
            return ({"profile": hwprofile.resolve(gpu, n, None), "source": "datasheet"},
                    f"probe off (hardware.probe = never): floors use {gpu}'s datasheet numbers, labelled as such")
        if hw.probe == "auto":
            m = hwprofile.measured(gpu, n, hw.probe_max_age_days)
            if hwprofile.complete(m, n):
                prof = hwprofile.resolve(gpu, n, m)
                return ({"profile": prof, "source": "kb", "findings": sorted(v["ref"] for v in m.values())},
                        f"reused the KB's measurements of {n}x {gpu} (newest {max(v['date'] for v in m.values())}): "
                        + self._hw_text(prof))
        res = self.job("hwprobe", {}, "hwprobe")
        if res.get("error"):  # the run goes on: its floors say they are the datasheet's
            self.rec("hardware", "probe_failed", error=str(res["error"])[:2000], summary=str(res["error"])[:300])
            return ({"profile": hwprofile.resolve(gpu, n, None), "source": "datasheet", "error": res["error"]},
                    f"probe failed ({str(res['error'])[:200]}): floors use {gpu}'s datasheet numbers, labelled")
        p = res["probe"]
        dev = p.get("device") or {}
        sha = self.rec("hardware", "probe", probe=p, artifact=res.get("artifact"), mock=bool(res.get("mock")),
                       summary=f"probe on {p.get('count')}x {dev.get('name')} (CC {dev.get('cc')})")
        ev = [{"kind": "artifact", "path": res["artifact"]},
              {"kind": "ledger", "run": self.rid, "stream": "hardware", "sha": sha}]
        fs = hwprofile.findings(p, gpu, n, self.kb_scope().get("arch"), ev, f"run {self.rid}, bring-up probe")
        stored = {f.structured["hw"]["quantity"] for f in fs if self.kb_write(f)}
        if res.get("mock") or not stored:
            # a sample (dry run, mock agents) or numbers the KB refused: recorded, never cited as a measurement
            prof = hwprofile.resolve(gpu, n, None)
            why = "sample probe (dry run)" if res.get("mock") else "probe recorded, but the KB stored none of it"
            return ({"profile": prof, "source": "datasheet", "artifact": res.get("artifact")},
                    f"{why}: floors use {gpu}'s datasheet numbers, labelled")
        day = str(p.get("t") or "")[:10] or time.strftime("%Y-%m-%d")
        meas = {q: {**v, "ref": hwprofile.finding_id(gpu, n, q), "date": day}
                for q, v in hwprofile.from_probe(p).items() if q in stored}  # a refused number is not cited
        prof = hwprofile.resolve(gpu, n, meas)
        named = "" if gpu.split("-")[0] in str(dev.get("name") or "") else f" (the device reports {dev.get('name')!r})"
        return ({"profile": prof, "source": "probe", "artifact": res.get("artifact")},
                f"measured {n}x {gpu}{named}: " + self._hw_text(prof))

    @staticmethod
    def _hw_text(prof: dict) -> str:
        return "; ".join(hwprofile.cite(prof[q], q) for q in ("hbm_tbs", "bf16_tflops", "allreduce_gbs")
                         if prof.get(q) and prof[q].get("value") is not None)

    def hw_profile(self) -> dict:
        """The hardware numbers the floors use: the bring-up phase's profile, else the KB's fresh measurements, else
        the datasheet (each labelled by source)."""
        prof = (self.result("hardware") or {}).get("profile")
        if prof:
            return prof
        hw = self.spec.hardware
        return hwprofile.resolve(hw.gpu, hw.count, hwprofile.measured(hw.gpu, hw.count, hw.probe_max_age_days))

    def p_weights(self) -> tuple[dict, str]:
        res = self.job("fetch", {"model": self.spec.model, "revision": self.spec.revision}, "fetch", gpu=False)
        if res.get("gated"):
            raise Refused(res.get("error"))
        if res.get("error"):
            raise RuntimeError(res["error"])
        return res, f"{res.get('gb')} GB at {str(res.get('revision'))[:8]} " + \
            ("(already cached)" if res.get("cached") else f"fetched in {res.get('minutes')} min")

    def p_reference(self) -> tuple[dict, str]:
        if self.spec.stage == "v2":
            self.kloop.prepare()  # before any GPU: v1's ranking and the site map, so the engine phase's job traces
        eng = self.resolve_reference()  # CPU only: which reference image loads this model, before any GPU
        params = self.reference_params()
        res = self.reused("reference", params) or self.job("reference", params, "reference")
        if res.get("error"):
            raise RuntimeError(res["error"])
        res["reference_engine"] = eng
        acc = res.get("accuracy") or {}
        label = f"{res.get('engine')}" + (" (nightly)" if eng.get("nightly") else "") + (
            f", reused from run {res['reused_from']}" if res.get("reused_from") else "")
        return res, (f"{label} [{eng.get('source')}; {str(eng.get('image', '')).split('@')[-1][:19]}]: oracle on "
                     f"{res.get('prompts')} prompts; {acc.get('eval')} {acc.get('acc')} (n={acc.get('n')})")

    def ref_params(self, name: str, params: dict) -> dict:
        """Reference-engine jobs run on the resolved image; the performance bar (agentx) also serves the model's
        published config from its recipe (bar_serve_args), the fidelity oracle (reference) the target alone."""
        if name not in ("reference", "agentx"):
            return params
        eng = [r for r in self.read("reference") if r.get("kind") == "reference_engine"]
        if eng and "ref_image" not in params:
            params = {**params, "ref_image": eng[-1]["image"]}
        if name == "reference" and eng and "ref_engine" not in params:
            params = {**params, "ref_engine": eng[-1].get("engine") or "vllm"}
        if name == "agentx" and eng and eng[-1].get("bar_serve_args") and "ref_serve_args" not in params:
            params = {**params, "ref_serve_args": eng[-1]["bar_serve_args"]}
        return params

    def _revision(self) -> str | None:
        try:
            f = json.loads((self.dir / "artifacts" / "fetch" / "fetch.json").read_text())
            return f.get("revision") or self.spec.revision
        except (OSError, ValueError):
            return self.spec.revision

    def reference_limit(self, res: dict | None) -> int | None:
        """The GSM8K answer-length limit a reference measurement answered under (its gsm8k.json), None when unknown."""
        f = (res or {}).get("gsm8k_file") or (str(Path((res or {}).get("oracle_file") or "").with_name("gsm8k.json"))
                                              if (res or {}).get("oracle_file") else None)
        try:
            return int(json.loads((ROOT / f).read_text())["max_tokens"]) if f else None
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def reference_at_own_settings(self) -> None:
        """A run whose reference was answered under another GSM8K answer-length limit than its reference settings now
        name (reference_params: the model's own limit) measures it again, as its own job, before anything is judged
        against it: e.g. DeepSeek-V4.1-Flash at 2,048 tokens cut 29 of 1,319 reasoning answers off. The new result is the
        run's reference from here on (a phase_done of `reference`) and a KB measurement under its own key; the first one
        stays on the record. Nothing when the limit is unknown or already the run's own."""
        from infra.launcher import gsm8k
        ref = self.result("reference") or {}
        want = self.reference_params()
        n = int(want.get("gsm_max_tokens", gsm8k.MAX_TOKENS))
        have = self.reference_limit(ref)
        if not ref or ref.get("error") or have is None or have == n:
            return
        self.rec("decisions", "decision", summary=(
            f"The run's reference answered GSM8K under {have} tokens and its reference settings name {n} (the model's own "
            f"limit): the reference is measured again at {n} before the engine's own job, and that one is the reference "
            f"from here on"))
        res = self.reused("reference", want) or self.job("reference", {**want, "job_suffix": f"limit{n}"}, f"reference-limit{n}")
        if res.get("error"):
            raise RuntimeError(f"the reference at {n} tokens: {res['error']}")
        res["reference_engine"] = ref.get("reference_engine")
        acc = res.get("accuracy") or {}
        sha = self.rec("phases", "phase_done", phase="reference", result=res, measured_again=True, replaces_limit=have,
                       summary=f"the reference again at a {n}-token GSM8K limit (was {have}): {acc.get('eval')} "
                               f"{acc.get('acc')} (n={acc.get('n')}, {acc.get('truncated')} stopped by length)")
        self.after_phase("reference", res, sha)

    def reference_params(self) -> dict:
        """The reference job's own settings: GSM8K's answer-length limit (Fidelity.gsm8k_limit), which is part of the
        reuse key, so a reference answered under another limit is never reused as if it were the same measurement.
        The default limit adds nothing, so keys of references made before it existed still match."""
        from infra.launcher import gsm8k
        n = self.spec.fidelity.gsm8k_limit(self.spec.model)
        return {} if n == gsm8k.MAX_TOKENS else {"gsm_max_tokens": n}

    def reuse_key(self, kind: str, params: dict, res: dict | None = None) -> dict:
        """The exact key; the served context is the measurement's own (its serve arguments) once it exists, else
        what the job will serve (infra.launcher.job._model_meta)."""
        eng = [r for r in self.read("reference") if r.get("kind") == "reference_engine"]
        ctx = reuse.served_context(res)
        if ctx is None:
            try:
                from infra.launcher.job import _model_meta
                ctx = _model_meta(self.spec, self.rid).get("context")
            except Exception:  # noqa: BLE001
                ctx = None
        return reuse.key(kind, self.spec, self._revision(), self.reference_image(), ROOT, params,
                         eng[-1].get("bar_serve_args") if eng else None, ctx)

    def reused(self, kind: str, params: dict) -> dict | None:
        """A recorded measurement of exactly this key (arc/reuse.py), its source run's record verified: its artifacts
        copied into this run and its result returned, marked reused_from. None: measure it."""
        if self.dry:
            return None
        k = self.reuse_key(kind, params)
        ks = reuse.key_sha(k)
        # this checkout's knowledge base, then the main checkout's (where the shared runs record theirs): a measurement
        # recorded only there is the same measurement
        mine = kb.load()
        homes = [(f, ROOT) for f in mine]
        if CANONICAL != ROOT:
            ids = {f.id for f in mine}
            homes += [(f, CANONICAL) for f in _findings_at(CANONICAL) if f.id not in ids]
        where = {id(f): h for f, h in homes}
        for f in reuse.find([f for f, _ in homes], kind, ks):
            home = where[id(f)]
            ev = next((e for e in f.evidence if e.get("kind") == "ledger"), None)
            ok, why = kb.verify_link(ev, root=home) if ev else (False, "no ledger link")
            if not ok:
                self.rec("reference", "reuse_skipped", what=kind, key_sha=ks, finding=f.id, why=why,
                         summary=f"{kind}: recorded measurement {f.id} not reused ({why})")
                continue
            src = ev["run"]
            rec = _ledger_rows(home / "runs" / src, "phases")[ev["index"]]
            res = json.loads(json.dumps(rec.get("result") or {}).replace(f"runs/{src}/", f"runs/{self.rid}/"))
            job_dir = "reference" if kind == "reference" else "agentx"
            sd, dd = home / "runs" / src / "artifacts" / job_dir, self.dir / "artifacts" / job_dir
            for p in sorted(sd.rglob("*")) if sd.is_dir() else []:
                if p.is_file() and not p.is_symlink():
                    q = dd / p.relative_to(sd)
                    q.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(p, q)
            res.update(reused_from=src, reuse_key_sha=ks)
            self.rec("reference", "reuse", what=kind, key=k, key_sha=ks, run=src, finding=f.id,
                     summary=f"{kind} reused from run {src} (exact key {ks[:12]}; its phase record verified)")
            self.rec("decisions", "decision", summary=f"The {kind} measurement is reused from run {src}: the same "
                     f"model, revision, reference image, hardware and " + ("oracle prompt set" if kind == "reference"
                                                                           else "workload, harness and bar config"))
            return res
        near = reuse.nearest([f for f, _ in homes], kind, k)
        self.rec("reference", "reuse_miss", what=kind, key_sha=ks, nearest=near,
                 summary=f"{kind}: no recorded measurement with this exact key; measuring"
                         + (f" (the nearest, {near['finding']}, differs in {', '.join(near['differs'])})" if near else ""))
        return None

    def after_phase(self, name: str, res: dict, sha: str) -> None:
        """A reference or calibration this run measured becomes reusable: a KB measurement keyed exactly
        (arc/reuse.py), citing this phase's record."""
        if name not in ("reference", "calibration") or self.dry or not isinstance(res, dict) or res.get("reused_from") \
                or res.get("error"):
            return
        params = self.reference_params() if name == "reference" else {"conc": self.spec.workload.conc,
                                                                       "duration_s": self.spec.workload.duration}
        k = self.reuse_key(name, params, res)
        self.kb_write(reuse.finding(name, k, self.rid, len(self.read("phases")) - 1, sha))

    def reference_image(self) -> str | None:
        recs = [r for r in self.read("reference") if r.get("kind") == "reference_engine"]
        return recs[-1].get("image") if recs else None

    def _model_type(self) -> str:
        rec = (self.result("feasibility") or {}).get("config")
        if rec:
            return str(rec.get("model_type") or (rec.get("text_config") or {}).get("model_type") or "?")
        try:
            cfg, _ = feasibility._fetch(self.spec.model, self.spec.revision)
            return str(cfg.get("model_type") or (cfg.get("text_config") or {}).get("model_type") or "?")
        except Exception:  # noqa: BLE001
            return str(self._cfg_cached().get("model_type") or "?")

    def resolve_reference(self) -> dict:
        """The reference engine for this model, resolved by the run itself (arc/reference_engine.py): each candidate
        image of the ladder is pinned by digest and checked on CPU (vLLM's own config loader and model registry);
        the first that loads the model is the run's reference for every reference job, with its exact version and
        commit recorded, and a development build labelled nightly. Every candidate and the choice are on the record;
        what a run learns (a newer image than the pinned release) goes to the knowledge base. Once per run."""
        done = [r for r in self.read("reference") if r.get("kind") == "reference_engine"]
        if done:
            return done[-1]
        if self.spec.reference != "vllm" and not (self.spec.reference == "calibration" and _custom_job_module()):
            raise Refused(f"reference engine {self.spec.reference!r} is not implemented in the launcher (vLLM is)")
        if self.dry:
            sel = {"image": reference_engine.PINNED, "source": "the launcher's pinned release (dry run: not checked)",
                   "engine": "vllm", "version": "0.33.0", "commit": None, "nightly": False, "model_type": None}
            self.rec("reference", "reference_engine", **sel, summary="reference engine: vLLM 0.33.0 (dry run)")
            return sel
        mt = self._model_type()
        recipe = reference_engine.recipe_images(self.spec.model)
        cands = reference_engine.ladder(self.spec.model, mt, kb.load(), recipe)
        bar = reference_engine.bar_serve_args(recipe, self.spec.model)
        need = reference_engine.checkpoint_weight_files(self.spec.model, self._revision()) if bar else []
        self.log(f"  reference engine: {len(cands)} candidates for {mt}")
        tried = []
        for i, c in enumerate(cands):
            if c["engine"] not in REF_ENGINES:
                why = "the reference jobs serve vLLM and Transformers only so far: not tried"
                self.rec("reference", "reference_candidate", slot=i, source=c["source"], image=c["image"],
                         engine=c["engine"], ok=False, cause=why, summary=f"{c['image']}: {why}")
                tried.append(f"{c['image']}: {why}")
                continue
            try:
                image = reference_engine.digest(c["image"])
            except Exception as e:  # noqa: BLE001
                why = f"no digest from the registry: {type(e).__name__}: {e}"[:300]
                self.rec("reference", "reference_candidate", slot=i, source=c["source"], image=c["image"],
                         engine=c["engine"], ok=False, cause=why, summary=f"{c['image']}: {why}")
                tried.append(f"{c['image']}: {why}")
                continue
            hf = c["engine"] == "transformers"
            res = self.job("servable", {"image": image, "slot": i, "need_files": [] if hf else need,
                                        "engine": c["engine"]}, f"servable-{i}", gpu=False)
            ok = bool(res.get("ok"))
            cause = res.get("cause") or res.get("error")
            label = f"{REF_ENGINES[c['engine']]} {res.get('version')}"
            where = image.split("@")[0] + (" (Transformers)" if hf else "")
            self.rec("reference", "reference_candidate", slot=i, source=c["source"], image=image, engine=c["engine"],
                     ok=ok, version=res.get("version"), commit=res.get("commit"), model_type=res.get("model_type"),
                     architectures=res.get("architectures"), cause=cause,
                     summary=f"{where} ({label}): " + ("loads the model" if ok else f"cannot: {cause}")[:300])
            if not ok:
                tried.append(f"{where}: {cause}")
                continue
            if hf:  # not a server: the oracle and its own band, and no bar (p_calibration says so)
                bar = []
            if res.get("missing_files"):  # the bar's drafter (or another weight file) is not in the cache: fetch it
                got = self.job("fetch_files", {"files": res["missing_files"]}, "fetch-files", gpu=False)
                have = set((got or {}).get("files") or {})
                still = [f for f in res["missing_files"] if f not in have]
                self.rec("reference", "reference_fetch", files=res["missing_files"], missing_after=still,
                         error=got.get("error"), summary=f"fetched {', '.join(res['missing_files'])} for the bar"
                         + (f"; still missing {', '.join(still)}" if still else ""))
                self.rec("decisions", "decision", summary=(
                    f"The bar's drafter needs {', '.join(res['missing_files'])}, which the weights phase did not fetch "
                    f"(its patterns are the engine's): fetched now on CPU" + (f"; still missing: {still}" if still
                                                                                 else "")))
                if still:
                    bar = []  # the bar can't load its drafter: it serves the checkpoint alone, and says so
            sel = {"image": image, "source": c["source"], "engine": c["engine"], "version": res.get("version"),
                   "commit": res.get("commit"), "nightly": reference_engine.is_nightly(image, res.get("version")),
                   "model_type": mt, "bar_serve_args": bar, "bar_config_source": recipe.get("url") if bar else None,
                   "bar_note": None if hf else reference_engine.bar_note(recipe, self.spec.model)}
            sha = self.rec("reference", "reference_engine", **sel,
                           summary=f"reference engine: {label}" + (" (nightly image)" if sel["nightly"] else "")
                                   + f" from {c['source']}, {image}")
            self.rec("decisions", "decision", summary=(
                f"Reference engine for {mt}: {label}" + (" nightly" if sel["nightly"] else "")
                + f" ({image}), from {c['source']}" + (f"; before it: {'; '.join(tried)}" if tried else "")))
            if tried and not c.get("finding"):
                self.learn_reference(mt, sel, tried, sha, len(self.read("reference")) - 1)
            return sel
        raise Refused(f"no reference engine loads {self.spec.model} (model type {mt}): " + "; ".join(tried)[:1500])

    def learn_reference(self, mt: str, sel: dict, tried: list[str], sha: str, index: int) -> None:
        """What resolution learned, for the next run of this model type: start at the image that loaded it."""
        ev = [{"kind": "ledger", "run": self.rid, "stream": "reference", "index": index, "sha": sha[:16]}]
        if "recipes.vllm.ai" in sel["source"]:
            ev.append({"kind": "public", "url": sel["source"].split("(", 1)[-1].rstrip(")")})
        self.kb_write(kb.Finding(
            id=f"reference-{mt}-{time.strftime('%Y%m%d')}",
            claim=(f"Model type {mt} needs {REF_ENGINES[sel['engine']]} {sel['version']}"
                   + (" (nightly)" if sel["nightly"] else "") + f": {'; '.join(tried)[:300]}"),
            kind="fact", scope={"family": mt}, evidence=ev, date=time.strftime("%Y-%m-%d"), confidence="high",
            measured_by=f"run {self.rid} (reference resolution)",
            structured={"reference": {"model_type": mt, "image": sel["image"], "engine": sel["engine"],
                                      "version": sel["version"], "commit": sel["commit"], "nightly": sel["nightly"]}}))

    def p_calibration(self) -> tuple[dict, str]:
        imported = os.environ.get("ARC_IMPORT_CALIBRATION_BAR", "").strip()
        if imported and Path(imported).is_file():
            data = json.loads(Path(imported).read_text())
            pts = data.get("points") if isinstance(data, dict) else data
            pts = pts if isinstance(pts, list) else []
            summary = f"imported published calibration bar ({len(pts)} point(s)) from {Path(imported).name}; 0 GPU min"
            self.rec("decisions", "decision", summary=summary)
            return {"points": pts, "imported_from": imported, "reused": True}, summary
        if os.environ.get("ARC_SKIP_CALIBRATION_RERUN", "").strip().lower() in ("1", "true", "yes"):
            why = "skipped duplicate calibration rerun (ARC_SKIP_CALIBRATION_RERUN=1); using single adopted baseline"
            self.rec("decisions", "decision", summary=why)
            return {"points": [], "skipped": True, "no_bar": why}, why
        eng = [r for r in self.read("reference") if r.get("kind") == "reference_engine"]
        if eng and eng[-1].get("engine") == "transformers":
            why = ("the reference is Hugging Face Transformers (no vLLM build serves this model), which is not a "
                   "serving engine, so there is no performance bar; the report compares our engine with its own first "
                   "measurement")
            self.rec("decisions", "decision", summary=f"Calibration: no performance bar. {why}.")
            return {"points": [], "no_bar": why}, f"no performance bar: {why}"
        w = self.spec.workload
        if w.kind == "agentx" and w.mode == "official":
            res = self.fixed_calibration()
        else:
            params = {"conc": w.conc, "duration_s": w.duration}
            res = self.reused("calibration", params) or self.job("agentx", params, "calibration")
        if res.get("error"):
            raise RuntimeError(res["error"])
        raw_pts = res.get("points") or []
        valid_pts = [p for p in raw_pts if isinstance(p, dict) and p.get("tput_per_gpu") is not None]
        if raw_pts and not valid_pts:
            errs = "; ".join(f"c{p.get('conc')}: {p.get('error') or 'invalid point'}" for p in raw_pts[:3])
            tail = next((p.get("harness_tail") for p in raw_pts if p.get("harness_tail")), "")
            raise RuntimeError(f"calibration harness produced no valid points ({errs})" + (f"\n{tail[-600:]}" if tail else ""))
        self.record_points(res, role="bar", round_no=0, tag="calibration")
        pub = self._published(valid_pts)
        if pub:
            res["published"] = pub
        pts = ", ".join(
            f"c{p['conc']}: {p['tput_per_gpu']:.0f} tok/s/GPU at {(p.get('p90_intvty') or 0):.0f} tok/s/user"
            for p in valid_pts
        )
        return res, (f"{self.spec.reference} on the harness: {pts}" + (f"; published bar {pub['note']}" if pub else "")
                     + (f"; reused from run {res['reused_from']}" if res.get("reused_from") else ""))

    def fixed_calibration(self) -> dict:
        """The reference on the fixed benchmark (docs/benchmark_fixed.md): one job per load, so every load has a fresh
        server (InferenceX run.py:79-87), in the file's order, with the recipe's limits for each load
        (arc/fixed_bench_run.py). The lock refuses the run before any GPU if its settings differ from the file."""
        from arc import fixed_bench_run, fixed_benchmark

        results: dict[int, dict] = {}

        def job_fn(_rid, j):
            got = fixed_bench_run.reusable(self.spec.model_dump(), j, [ROOT, CANONICAL],
                                           revision=fixed_bench_run.run_revision(self.dir, self.spec.model_dump()))
            if got:  # the same measurement exists: exact key, valid, records on disk (the lead, 2026-12-03 ~21:00)
                r, src = got["record"], got["source"]
                self.rec("benchmark", "load_reused", conc=j["params"]["conc"][0], source=src, key=got["key"],
                         matched=got["matched"], summary=(
                             f"reference at c{j['params']['conc'][0]}: reused run {src['run']}'s load_done "
                             f"(benchmark #{src['index']}, {src['sha'][:12]}), measured {r.get('t')}: the same "
                             f"{', '.join(got['matched'])}; not measured again"))
                res = {"points": r.get("points") or [], "image": r.get("image"), "serve_args": r.get("serve_args"),
                       "gpus": r.get("gpus"), "ready_s": r.get("ready_s"), "minutes": 0.0, "app_id": r.get("app_id"),
                       "artifacts_dir": r.get("artifacts_dir"), "reused_from": src}
            else:
                params = {k: v for k, v in j["params"].items() if k not in ("spec", "timeout_s")}
                res = self.job(j["job"], params, f"calibration-{j['tag']}")
            results[j["params"]["conc"][0]] = res
            return res

        try:
            recs = fixed_bench_run.run(self.rid, self.spec.model_dump(), "vllm", "fixed", list(self.spec.workload.conc),
                                       job_fn=job_fn, log=self.log, read=self.read,
                                       job_dir=lambda j: self.dir / "jobs" / f"calibration-{j['tag']}",
                                       record=lambda stream, r: self.rec(stream, r["kind"], **{k: v for k, v in r.items()
                                                                                         if k != "kind"}))
        except fixed_benchmark.FixedBenchmarkError as e:
            raise Refused(f"calibration: {e}") from e
        points, errors = [], []
        for r in recs:
            points += results.get(r["conc"], {}).get("points") or []
            if r.get("error"):
                errors.append(f"c{r['conc']}: {r['error']}")
        out = {"points": points, "benchmark": "fixed", "per_load_jobs": [r["conc"] for r in recs]}
        if errors:
            out["error"] = " | ".join(errors)[:3000]
        return out

    def _published(self, measured: list[dict]) -> dict | None:
        """The published InferenceX bar for this model + hardware + reference engine, when one exists, and the
        harness's error against it at each measured concurrency (lessons #3). InferenceX publishes official-mode
        runs (3,600 s, 10 warmups per lane); a fast-mode point is flagged as not like for like (lessons #6)."""
        if "DeepSeek-V4.1-Flash" not in self.spec.model:
            return None
        try:
            rows = json.loads((ROOT / "data/infx/dsv41flash_benchmarks.json").read_text())
        except OSError:
            return None
        hw = self.spec.hardware.gpu.lower()
        pts = [r for r in rows if r.get("hardware") == hw and str(r.get("benchmark_type", "")).startswith("agentic")
               and r.get("framework") == self.spec.reference and r.get("num_decode_gpu") == self.spec.hardware.count]
        if not pts:
            return None
        by_conc: dict[int, dict] = {}
        for r in sorted(pts, key=lambda r: r.get("spec_method") == "mtp"):  # the recipe's own drafter wins a tie
            by_conc[int(r["conc"])] = r
        err = lambda a, b: round(100 * (a / b - 1), 1) if a is not None and b else None  # noqa: E731
        comp = []
        for p in measured:
            r = by_conc.get(int(p.get("conc") or 0))
            if not r:
                continue
            m = r["metrics"]
            comp.append({"conc": p["conc"], "mode": p.get("mode"), "published_mode": "official",
                         "same_mode": p.get("mode") == "official",
                         "measured": {k: p.get(k) for k in ("tput_per_gpu", "p90_intvty", "p90_ttft")},
                         "published": {k: m.get(k) for k in ("tput_per_gpu", "p90_intvty", "p90_ttft")},
                         "err_tput_pct": err(p.get("tput_per_gpu"), m.get("tput_per_gpu")),
                         "err_intvty_pct": err(p.get("p90_intvty"), m.get("p90_intvty")),
                         "err_ttft_pct": err(p.get("p90_ttft"), m.get("p90_ttft"))})
        worst = max((abs(c["err_tput_pct"]) for c in comp if c["err_tput_pct"] is not None), default=None)
        note = f"{len(pts)} published {self.spec.reference} points on {self.spec.hardware.count}x {self.spec.hardware.gpu}"
        if comp:
            note += (f"; harness vs published at c{', c'.join(str(c['conc']) for c in comp)}: tok/s/GPU "
                     + ", ".join(f"{c['err_tput_pct']:+.1f}%" for c in comp)
                     + ("" if all(c["same_mode"] for c in comp) else
                        " (not like for like: fast mode against official published runs)"))
        if comp and not all(c["same_mode"] for c in comp):
            self.rec("decisions", "decision", summary=(
                f"Calibration: the harness reads {worst:.0f}% off the published bar at the largest gap, measured in "
                f"{comp[0]['mode']} mode against official published runs. Comparisons against the published bar use "
                f"official mode; fast mode is compared only with fast mode (lessons #3, #6)."))
        return {"points": len(pts), "comparison": comp, "note": note}

    def integration(self) -> tuple[Path, str]:
        """The run's own branch. A re-run starts from the engine that is deployed now (spec.origin.parent_commit), so
        its first measurement is that engine on the new traffic and every change is judged against it."""
        origin = self.spec.origin
        base = (origin.parent_commit if origin else None) or agents.head(ROOT)
        return agents.worktree(self.rid, "integration", base, sparse=self.sparse)

    def _stage_checkpoint_meta(self) -> str | None:
        """Stage read-only HF checkpoint metadata/code (config, modeling_*.py, chat template, index) for port lanes."""
        if self.dry:
            return None
        meta_dir = self.dir / "checkpoint_meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        existing = sorted(p.name for p in meta_dir.iterdir() if p.is_file() and not p.name.startswith("."))
        if "config.json" not in existing:
            try:
                from huggingface_hub import snapshot_download
                rev = (self.result("weights") or {}).get("revision") or self.spec.revision
                snapshot_download(
                    self.spec.model,
                    revision=rev,
                    local_dir=str(meta_dir),
                    allow_patterns=[
                        "config.json", "generation_config.json", "tokenizer_config.json",
                        "special_tokens_map.json", "added_tokens.json", "chat_template*",
                        "*.py", "*.jinja", "*safetensors.index.json", "README.md",
                    ],
                )
            except Exception as e:  # noqa: BLE001
                self.log(f"checkpoint metadata staging warning: {type(e).__name__}: {str(e)[:200]}")
        files = sorted(p.name for p in meta_dir.iterdir() if p.is_file() and not p.name.startswith("."))
        ref_code_dir = meta_dir / "reference_code"
        has_modeling = any(f.startswith("modeling_") and f.endswith(".py") for f in files)
        ref_files = sorted(str(p.relative_to(ref_code_dir)) for p in ref_code_dir.rglob("*.py")) if ref_code_dir.is_dir() else []
        has_vllm_ref = any(f.startswith(("vllm/", "vllm_plugin/")) for f in ref_files)
        if not has_modeling and not has_vllm_ref and (meta_dir / "config.json").is_file():
            engs = [r for r in self.read("reference") if r.get("kind") == "reference_engine" and r.get("image")]
            img = engs[-1]["image"] if engs else None
            if img:
                try:
                    self.log(f"extracting reference modeling source from {img} (0 GPUs)...")
                    env = {**os.environ, "ARC_REF_IMAGE": img, "ARC_JOB_APP": f"neon-arc-refcode-{self.rid[:24]}"}
                    p = subprocess.run(
                        [PY, "-m", "infra.launcher.extract_ref_code",
                         "--config", str(meta_dir / "config.json"),
                         "--out", str(ref_code_dir)],
                        cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=360,
                    )
                    if p.returncode != 0:
                        self.log(f"reference code extraction warning (rc={p.returncode}): {(p.stderr or p.stdout)[-300:]}")
                except Exception as e:  # noqa: BLE001
                    self.log(f"reference code extraction warning: {type(e).__name__}: {str(e)[:200]}")
            ref_files = sorted(str(p.relative_to(ref_code_dir)) for p in ref_code_dir.rglob("*.py")) if ref_code_dir.is_dir() else []
        if not files and not ref_files:
            return None
        shown = ", ".join(files[:20]) + (f", +{len(files) - 20} more" if len(files) > 20 else "")
        note = f"checkpoint metadata staged read-only at {meta_dir} ({shown})"
        if ref_files:
            rshown = ", ".join(ref_files[:15]) + (f", +{len(ref_files) - 15} more" if len(ref_files) > 15 else "")
            note += f"; reference engine modeling source extracted read-only at {ref_code_dir} ({rshown})"
        return note

    def p_engine(self) -> tuple[dict, str]:
        if self.spec.stage == "v2":
            self.kloop.prepare()  # (a resumed run whose reference was done before the site map existed)
        integ, branch = self.integration()
        feas = self.result("feasibility") or {}
        reg = feas.get("resin") or {}
        if not reg.get("supported"):
            self.round_no = 0
            prior = [g for g in self.read("gate") if g.get("kind") == "gate_verdict" and g.get("lane") == "port"
                     and g.get("verdict") in ("confirmed", "neutral")]
            inherited = None if prior else self.inherited_port()
            if prior:  # a resumed run: the port passed its gate earlier (its review may have been accepted since)
                v = prior[-1:]
            elif inherited:  # a re-run of a run whose port passed its gate: that port is merged here first
                v = self.take_inherited_port(integ, inherited)
            else:
                self.log(f"no Resin runner: {reg.get('reason')}; staffing a port lane")
                meta_note = self._stage_checkpoint_meta()
                reason = "; ".join(x for x in (
                    reg.get("reason"),
                    reg.get("missing_summary") and f"missing: {reg['missing_summary']}",
                    meta_note,
                ) if x)
                pick = {"lever": f"Port {self.spec.model} to Resin on {self.spec.hardware.gpu}",
                        "lane": "port", "phase": None, "regime": None, "bringup": True}
                prior_wip = [g for g in self.read("gate") if g.get("kind") in ("gate_verdict", "gate_requested")
                             and g.get("lane") == "port" and g.get("commit")]
                if prior_wip:
                    last = prior_wip[-1]
                    chk = subprocess.run(["git", "rev-parse", "--verify", "--quiet", last["commit"]],
                                         cwd=str(ROOT), capture_output=True)
                    if chk.returncode == 0:
                        pick["base_commit"] = last["commit"]
                        last_reason = (str(last.get("reason") or "")[:400]
                                       or "previous gate request was halted before starting (timeline extended)")
                        pick["port_fix"] = (
                            f"**CONTINUING PRIOR PORT WIP:** Your clone already starts from the latest port "
                            f"commit `{last['commit'][:8]}` (from `{last.get('agent')}`). Do NOT rewrite from scratch — "
                            f"inspect what is already built in your worktree. Status of its last gate: "
                            f"`{last_reason}`. Note: the GPU job launcher (`infra/launcher/`) "
                            f"always runs from the main repo (not your clone), so keep your edits in `engine/resin/` "
                            f"and `docs/ports/`, verify `negctl` if you change tested code, and submit `gate` to "
                            f"continue bring-up."
                        )
                        self.log(f"continuing port lane from prior port commit {last['commit'][:8]} ({last.get('agent')})")
                v = self.staff_and_gate([pick], port_reason=reason)
            if v is not None:  # None: the inherited port was reviewed clear and is merged already
                v = passing_verdict(v)
                if not v:
                    raise RuntimeError("the port lane did not produce an engine that passes the gate")
                st = review.status(self.rid, v[0])
                if not st["clear"] and not st["blocking"] and st["negative_control"] == "failed":
                    # Re-verify latest negctl on this port commit against integration base (handles WIP continuation base fix)
                    ncs = [r for r in self.read("negctl") if r.get("kind") == "negctl_requested"
                           and r.get("commit") == v[0]["commit"]]
                    if ncs:
                        last_nc = ncs[-1]
                        self.run_negctl({**last_nc, "request": f"{last_nc['request']}-recheck", "lane": "port"})
                        st = review.status(self.rid, v[0])
                if not st["clear"]:
                    raise Halt("review_blocked", f"the port passed its gate, but {self._blocked_text(st)}; accept the "
                                                 f"findings (python -m arc.review accept) or fix them, then resume")
                m = agents.merge(integ, v[0]["branch"])
                if not m["ok"]:
                    raise RuntimeError(f"port branch did not merge: {m}")
        v0 = self.spec.stage == "v0"
        if self.spec.stage == "v2" and self.spec.v0_loads:
            self.v0_metrics(integ)  # stage v0's numbers first, on the engine as it is (the owner's stage order)
        if v0:  # the engine as it is, with its model's own settings; capabilities are a later stage's work
            self.rec("decisions", "decision", summary=(
                f"Stage v0: the engine is measured with {v0_engine(self.spec.v0_on)} (v0 metrics, docs/benchmark_fixed.md: "
                f"speculative decoding off unless the spec turns it on, prefix caching on; the spec names: "
                f"{self.spec.v0_on or 'none'}), "
                "no instrumented pass, and no capability switched on by the registry."))
        elif self.spec.stage == "v2":  # the engine as its named setting freezes it; only the kernel loop changes it
            self.rec("decisions", "decision", summary=(
                "Stage v2: the engine is measured as its named setting runs it, with no capability switched on by the "
                "registry and no benchmark load (a kernel test: start, fidelity, GSM8K, the step profile); the kernel loop "
                "is the only thing that changes it"))
        else:
            self.apply_capabilities(integ)
        self.reference_at_own_settings()  # before the engine's own job: it is judged against the reference
        if not v0 and self.spec.stage != "v2" and os.environ.get("ARC_STAGE_A_LEAN", "").strip().lower() in ("1", "true", "yes"):
            # Zero-waste Stage A: tune config_search BEFORE the single full adopted baseline run.
            self.tune("initial", "budget_frac", pre_baseline=True)
        commit = agents.head(integ)
        # only v0 passes engine_config, so an engine_job without it (the kernel loop's) keeps working
        res = self.engine_job(integ, tag="engine", diagnostic=not v0, **({"engine_config": v0_engine(self.spec.v0_on), "benchmark": "v0"} if v0 else {}))
        if res.get("error"):
            raise RuntimeError(res["error"])
        res["engine_commit"] = commit  # what the release phase releases when no lever merges (arc/release.py)
        ref = self.result("reference") or {}
        broken = broken_output(res, ref)
        if broken:
            transport = any(int(e.get("errors") or 0) > 0 for e in [res.get("accuracy") or {}, *(res.get("evals") or [])])
            res["accuracy"] = {**(res.get("accuracy") or {}), "valid": False, "acc": None, "broken": broken,
                               "error": "transport_errors" if transport else "broken_output"}
            self.rec("decisions", "decision", summary="Template accuracy invalid: " + "; ".join(broken))
        self.record_points(res, role="ours", round_no=0, tag="engine")
        fid = res.get("fidelity") or {}
        acc = res.get("accuracy") or {}
        ref_acc = (ref.get("accuracy") or {}).get("acc")
        band = band_of(self.result("reference"))
        far = None
        if band and fid.get("by_class"):
            ok, why = band_check(fid["by_class"], band)
            self.rec("decisions", "decision", summary=(
                f"Template engine's numbers against the reference's own A/B band: {why}. Reported, not a gate: the "
                "benchmark scores decide."))
            far = None if ok else why
        elif fid.get("kl_k3_mean") is not None and fid["kl_k3_mean"] > self.spec.fidelity.threshold:
            far = f"KL k3 {fid['kl_k3_mean']:.2e} is above {self.spec.fidelity.threshold:g}"
            self.rec("decisions", "decision", summary=(
                f"The template engine's own {far}. Reported, not a gate: the benchmark scores decide; see "
                f"docs/fidelity_gate.md on the reference's own noise floor."))
        self.quality_alert("template engine", [far] if far else [])
        tol = self.spec.fidelity.accuracy_tol
        if acc.get("acc") is not None and ref_acc is not None and acc["acc"] < ref_acc - tol - 1e-9:
            self.rec("decisions", "decision", summary=(
                f"The template engine's {self.spec.fidelity.accuracy_eval} score {acc['acc']} is more than {100 * tol:g} "
                f"points below the reference's {ref_acc}. The gate judges every candidate against the reference, so none "
                f"passes until a lever closes this gap; the gap is open and reported."))
        score = f"invalid ({acc['error']})" if broken else acc.get("acc")
        return res, (f"{res.get('runner')} ready in {res.get('ready_s')} s; KL k3 {fid.get('kl_k3_mean')}, "
                     f"top-1 {fid.get('top1_agree')}; accuracy {score} vs reference {ref_acc}")

    def inherited_port(self) -> dict | None:
        """A re-run (spec.origin) of a run whose port passed its gate: the parent's latest passing port verdict and its
        review status there, or None. The re-run takes that port instead of porting again."""
        o = self.spec.origin
        if not o or not (ROOT / "runs" / o.parent / "ledger").exists():
            return None
        v = passing_verdict([g for g in ledger.read(o.parent, "gate") if g.get("kind") == "gate_verdict"
                             and g.get("lane") == "port"])
        return {"parent": o.parent, "verdict": v[0], "status": review.status(o.parent, v[0])} if v else None

    def take_inherited_port(self, integ: Path, inh: dict) -> list[dict] | None:
        """Merge the parent run's passing port into this run's branch. Reviewed clear: None (measure it as it is).
        Review-blocked: a port round in a clone of that merge, whose brief is the blocking findings, and its verdicts;
        no person accepts a finding for the product (the lead, 2026-12-03)."""
        v, st = inh["verdict"], inh["status"]
        m = agents.merge(integ, v["commit"])
        if not m["ok"]:
            raise RuntimeError(f"the port from run {inh['parent']} ({v['commit'][:10]}) did not merge: {m}")
        acc = (v.get("accuracy") or {}).get("why") or "its gate passed"
        self.rec("decisions", "decision", summary=(
            f"The port from run {inh['parent']} (gate {v.get('request')}, verdict {v.get('verdict')}: {acc}) is merged into "
            f"this run's branch at {v['commit'][:10]}; its review there was "
            + ("clear." if st["clear"] else f"blocked: {self._blocked_text(st)}. A port round fixes the findings first.")))
        if st["clear"]:
            return None
        findings = "; ".join(f"{f.get('id')} (rule {f.get('rule')}, {f.get('file')}): {f.get('issue')} Fix: {f.get('fix')}"
                             for f in st.get("blocking") or [])
        fix = (f"**This round fixes a review, it is not a new port.** The port of {self.spec.model} is already on your branch "
               f"(run {inh['parent']}'s, commit {v['commit'][:10]}); it passed its gate there ({acc}). Its independent "
               f"review blocked the merge with these findings: {findings}. Your job: fix exactly these findings, each with "
               f"a test that shows it fixed, commit, then gate again. Do not rewrite the port; keep every other file as it is.")
        self.round_no = 0
        return self.staff_and_gate([{"lever": f"Fix the review's blocking findings on the port of {self.spec.model}",
                                     "lane": "port", "phase": None, "regime": None, "bringup": True, "port_fix": fix}],
                                   port_reason=f"run {inh['parent']}'s port passed its gate; its review blocked the merge")

    def capability_match(self, engine_commit: str | None = None) -> dict:
        """The registry's match for this run's model and machine (arc/kb/registry.py): what is on (a proof holds for
        this model, GPU and count), what is off and why, and the switches that turn the enabled ones on. After the
        plan, the engine commit is the one the plan matched against."""
        from arc.kb import registry
        if engine_commit is None:
            engine_commit = next((r.get("engine_commit") for r in reversed(self.read("capabilities"))
                                  if r.get("kind") == "capability_plan"), None)
        feats = registry.model_features(self._cfg_cached())
        m = registry.match(feats, arch=self.kb_scope().get("arch"), hardware=self.spec.hardware.gpu,
                           findings=kb.load(), model=self.spec.model, gpus=self.spec.hardware.count,
                           engine_commit=engine_commit)
        return {**m, "features": feats}

    def proof_fields(self) -> dict:
        """Where a gate verdict was measured, signed with it, for the registry's proof rule (arc/kb/proof.py)."""
        from arc.kb import registry
        return {"rid": self.rid, "model": self.spec.model, "family": registry.model_features(self._cfg_cached())["family"],
                "gpu": self.spec.hardware.gpu, "gpus": self.spec.hardware.count, "engine": "resin"}

    def apply_capabilities(self, integ: Path) -> dict:
        """Plan: turn on every capability the template engine already has for this model and machine, by writing
        their switches into the integration checkout's arc_engine.json (committed, so every lane starts from it),
        and record each decision, on and off, with its reason and evidence. Once per run."""
        done = [r for r in self.read("capabilities") if r.get("kind") == "capability_plan"]
        if done:
            return done[-1]
        head = agents.head(integ)
        m = self.capability_match(head)
        for c in m["enabled"]:
            self.rec("capabilities", "capability_enabled", capability=c["capability"], id=c["id"], origin=c["origin"],
                     claim=c["claim"][:400], switch=c["switch"], ran=c["ran"], proof=c["proof"],
                     measured=c["measured"], evidence=c["evidence"][:3],
                     summary=f"on: {c['capability']} ({c['origin']}): {c['claim'][:200]}")
        for c in m["skipped"]:
            self.rec("capabilities", "capability_skipped", capability=c["capability"], id=c["id"],
                     origin=c["origin"], why=c["why"], proof=c["proof"], summary=f"off: {c['capability']}: {c['why']}")
        f = integ / "arc_engine.json"
        cfg = json.loads(f.read_text()) if f.is_file() else {}
        cfg.update(m["switch"]["config"])
        env = {**(cfg.get("env") or {}), **m["switch"]["env"]}
        if env:
            cfg["env"] = env
        f.write_text(json.dumps(cfg, indent=1, sort_keys=True) + "\n")
        if agents.dirty(integ) or subprocess.run(["git", "ls-files", "--error-unmatch", "arc_engine.json"], cwd=str(integ),
                                                 capture_output=True).returncode != 0:
            subprocess.run(["git", "add", "--sparse", "arc_engine.json"], cwd=str(integ), check=True,
                           capture_output=True)  # --sparse: dry runs check out a sparse integration tree
            subprocess.run(["git", "-c", "user.name=arc", "-c", "user.email=arc@localhost", "commit", "-q", "-m",
                            f"plan: {len(m['enabled'])} capabilities on from the registry"], cwd=str(integ),
                           capture_output=True)
        on = ", ".join(c["capability"] for c in m["enabled"]) or "none"
        off = "; ".join(f"{c['capability']} ({c['why']})" for c in m["skipped"][:8]) or "none"
        again = (f" Proven for another model or GPU, priors to re-verify here: {', '.join(m['reverify'])}."
                 if m["reverify"] else "")
        self.rec("decisions", "decision", summary=(
            f"Capabilities for {m['features'].get('family')} on {self.spec.hardware.gpu}: the registry turns on {on}. "
            f"Off: {off}.{again} Time accounting finds the gaps left, and lanes start only for those."))
        self.rec("capabilities", "capability_plan", features=m["features"], engine_config=cfg, engine_commit=head,
                 enabled=[c["capability"] for c in m["enabled"]], skipped=[c["capability"] for c in m["skipped"]],
                 reverify=m["reverify"], summary=f"{len(m['enabled'])} on, {len(m['skipped'])} off")
        return self.read("capabilities")[-1]

    def engine_job(self, src: Path, tag: str, diagnostic: bool, engine_config: dict | None = None,
                   benchmark: str = "fixed") -> dict:
        """benchmark: under the standard workload, which named benchmark the loads are ("fixed", or "v0" for v0 metrics,
        speculative decoding off; stage v0 passes it with its engine_config); the lock in job.py holds the job to it.
        engine_config: the engine settings to run, when the caller names them."""
        from arc import fixed_benchmark
        w = self.spec.workload
        ref = self.result("reference") or {}
        v2 = self.spec.stage == "v2"  # a kernel test: no benchmark load, no diagnostic load (docs/v2_deepseek.md)
        # the fixed benchmark forces the acceptance its per-model row names (DeepSeek 3.51; None: real), for the loads only
        # (a v2 kernel test has none, and a forced length with the gate's checks and no lock is refused by job.py)
        forced = {"benchmark": benchmark, "synthetic_al": fixed_benchmark.forced_al(self.spec.model, benchmark)} if (
            w.kind == "agentx" and w.mode == "official" and not v2) else {}
        # the layout saved when the engine phase started (never the latest plan): the engine job runs it or refuses
        return self.job("resin", {"oracle_file": ref.get("oracle_file"), "ref_accuracy": ref.get("accuracy"),
                                  "conc": [] if v2 else w.conc, "duration_s": w.duration, "resin_src": str(src),
                                  "diagnostic": diagnostic and not v2, "job_suffix": None if tag == "engine" else tag,
                                  "layout": steering.deployed_plan(self.rid), **forced,
                                  **({"engine_config": engine_config} if engine_config else {}),
                                  **({"step_prompt_tokens": self.spec.kernel_loop.step_prompt_tokens,
                                      "step_batches": list(self.spec.kernel_loop.step_batches),
                                      "step_prefill_depths": list(self.spec.kernel_loop.step_prefill_depths),
                                      **({"step_decode": [list(x) for x in self.spec.kernel_loop.step_decode]}
                                         if self.spec.kernel_loop.step_decode else {}),
                                      # every GPU recorded in each regime's comm window (arc/comm_accounting.py)
                                      **({"comm_windows": True} if self.spec.hardware.count > 1 else {}),
                                      # routed-expert counts per regime (infra/launcher/route_counts.py): MoE models
                                      "route_counts": True} if v2 else {}),
                                  **({"setting": self.spec.setting} if self.spec.setting else {})}, tag)

    def record_points(self, res: dict, role: str, round_no: int, tag: str) -> None:
        for p in res.get("points") or []:
            rec = {k: v for k, v in p.items() if k != "kind"}
            if isinstance(rec.get("gpus"), list):
                rec["gpu_names"] = rec["gpus"]
            rec.update(role=role, round=round_no, gpus=self.spec.hardware.count, tag=f"{tag}-c{p.get('conc')}")
            cache = (res.get("engine_config") or {}).get("prefix_cache")  # what the engine ran with (warmup_minutes)
            if rec.get("prefix_cache") is None and isinstance(cache, bool):
                rec["prefix_cache"] = cache
            self.rec("points", "agentx_point", **rec)

    def p_profile(self) -> tuple[dict, str]:
        """Stage v1 (docs/researcher_spec.md; docs/profile_phase.md, docs/inkling_v05_v1.md): the profile jobs of the plan,
        one engine start each, from params saved under jobs/<tag>/ before each runs. Each job writes a record per scenario
        (runs/<rid>/profile/<tag>/<scenario>.json, ledger stream `profile`); this phase then sets each measured scenario
        beside v0.5's bound for the shape it actually ran (artifacts/profile_summary.json). A job that leaves no record
        stops the phase: the next would start the same engine the same way.

        Then the phase follows up what it found, by itself (profile_followups): a decode window whose GPU sits idle for a
        large share of the step gets the same scenario again with the host sampled (the recorder's in-process sampler: the
        Python frames running while the GPU waits; nsys cannot sample hosts on Modal, perf_event_open fails under gVisor,
        runs/profile-dsv41-h200x4-1203/nsys_host_sampling_check.json) and at half its batch (does the idle grow with the requests?), each with its prediction written to the
        ledger before the job runs, and its verdict after."""
        plan = self.profile_plan()
        done, failed = [], []
        source = self._followup_source()  # spec followup_of: a previous run's summary, whose drill-downs this run runs
        if not source:
            try:  # stage v0.5's loop: a layout predicted to beat this one by more than its band is measured first
                self.layout_ab(plan)
            except Exception as e:  # noqa: BLE001 - said, never a reason to stop the profile phase
                self.rec("plan", "layout_ab_failed", error=f"{type(e).__name__}: {e}"[:400],
                         summary=f"the layout A/B could not run: {type(e).__name__}")
        for j in ([] if source else plan["jobs"]):
            if j.get("ncu_unmeasured"):
                names = self._unmeasured_kernels()
                if not names:
                    self.rec("profile", "profile_job_skipped", tag=j["tag"], summary=f"{j['tag']}: every recorded kernel already has a measured kind")
                    continue
                j = {**j, "ncu_kernels": "regex:" + "|".join(sorted(names))}
            row = self._kept_profile_job(j) or self._profile_job(plan, j)
            (done if row["records"] else failed).append(row)
            if not row["records"]:
                break
        summary = self.profile_summary(plan)
        follow = []
        if (done and not failed) or source:
            checks = (self.profile_followups(plan, source["summary"], source["planned"], source["run"]) if source
                      else self.profile_followups(plan, summary))
            for tag in dict.fromkeys(c["tag"] for c in checks):  # one engine start per followed-up scenario
                group = [c for c in checks if c["tag"] == tag]
                for c in group:
                    self.rec("profile", "profile_followup_planned", **c, summary=f"follow-up {c['scenario']} ({tag}): {c['why']}; "
                                                                              f"predicted: {c['prediction']}; wrong if: {c['wrong_if']}")
                row = self._kept_profile_job(group[0]) or self._profile_job(plan, group[0])
                follow += [{**c, **row} for c in group]
                if source:
                    (done if row["records"] else failed).append(row)
            if follow:
                summary = self.profile_summary(plan)
                for f in follow:
                    v = self.followup_verdict(f, summary)
                    f["verdict"] = v
                    self.rec("profile", "profile_followup_result", tag=f["tag"], scenario=f["scenario"], **v,
                             summary=f"follow-up {f['scenario']} ({f['tag']}): {v['verdict']}: {v['measured']}")
        if source and not follow:
            text = f"followed up {source['run']}: none of its decode windows calls for a drill-down"
            return {"jobs": [], "followups": [], "held": [], "summary": "artifacts/profile_summary.json", "scenarios": 0}, text
        text = (f"{len(done)} of {len(done + failed) if source else len(plan['jobs'])} profile jobs left records; "
                f"{len(summary['scenarios'])} scenario(s) measured (artifacts/profile_summary.json)"
                + (f"; the drill-downs of run {source['run']}" if source else ""))
        if failed:
            text += f"; {failed[0]['tag']} left none: {str(failed[0]['error'])[:300]}"
        if follow:
            text += "; follow-ups: " + "; ".join(f"{f['scenario']} {f['verdict']['verdict']}" for f in follow)
        for h in ([] if source else plan["held"]):
            self.rec("profile", "profile_job_held", tag=h["tag"], tool=h["tool"], why=h["why"], summary=f"{h['tag']} not run: {h['why']}")
            text += f"; {h['tag']} not run ({h['tool']}): see the profile stream"
        if not done:
            raise RuntimeError(f"no profile job left a record: {str(failed[0]['error'])[:500] if failed else 'none ran'}")
        return {"jobs": done + failed, "followups": follow, "held": plan["held"], "summary": "artifacts/profile_summary.json",
                "scenarios": len(summary["scenarios"])}, text

    def _followup_source(self) -> dict | None:
        """spec.followup_of: the run whose profile this run follows up (a run id under this app's runs/, or a run folder).
        Its artifacts/profile_summary.json gives the windows; its planned jobs are the tags its records came from."""
        ref = self.spec.followup_of
        if not ref:
            return None
        folder = Path(ref) if Path(ref).is_absolute() else self.dir.parent / ref
        f = folder / "artifacts" / "profile_summary.json"
        if not f.exists():
            raise RuntimeError(f"followup_of {ref}: no {f}; that run's profile phase must have finished")
        summary = json.loads(f.read_text())
        return {"run": folder.name, "summary": summary, "planned": {s.get("job") for s in summary.get("scenarios") or []}}

    def _kept_profile_job(self, j: dict) -> dict | None:
        """A job this run already finished, with its records on disk: a resumed profile phase keeps it, never runs it
        again (a stop between jobs, e.g. to give the GPU to a launch-critical run, costs no measurement)."""
        last = [r for r in self.read("profile") if r.get("kind") == "profile_job_done" and r.get("tag") == j["tag"]]
        if not last or not last[-1].get("records"):
            return None
        folder = self.dir / "profile" / j["tag"]
        if not all((folder / f).exists() for f in last[-1]["records"]):
            return None
        row = {k: last[-1].get(k) for k in ("tag", "job", "tool", "app_id", "error", "records", "analysis_error")}
        self.rec("profile", "profile_job_kept", tag=j["tag"], app_id=row["app_id"], records=row["records"],
                 summary=f"{j['tag']}: kept from before the resume ({len(row['records'])} record(s), app {row['app_id']})")
        return row

    def layout_ab(self, plan: dict) -> list[dict]:
        """Stage v0.5's loop, closed (the lead, 2026-12-04 07:5x): when the plan phase's ranking (parallelism.json
        `comm_model`, arc/planner/comm_model.py) has a layout the engine runs that beats the best known step at the same
        users by more than its band (comm_model.decisive), this run measures it: that prediction's decode scenario on the
        candidate layout, then on the current layout on the same engine (two profile jobs, comm_model.ab_jobs). The
        verdict is recorded (`plan` stream: layout_verdict), and each measured step goes to the KB under its
        prediction's id (comm_model.layout_finding), so the next plan ranks with the measured number. A prediction this
        run already measured (its own verdict, or an operator job with that prediction id: POST /v1/runs/{id}/jobs) is
        not tested again.

        The setting is checked first (infra/launcher/named_settings.refusal): a setting gated on one split refuses the
        candidate. Then both arms run under the model's default setting, on the same tree, and the ratio decides
        (comm_model.ab_verdict); if that refuses too, the verdict is `not measured` with the refusal, and a split-specific
        setting with its own gate is proposed (layout_setting_proposed). Never a silent refusal."""
        from arc import profile_phase as PP
        from arc.planner import comm_model as cm
        from infra.launcher import named_settings as NS
        try:
            comm = json.loads((self.dir / "artifacts" / "parallelism.json").read_text()).get("comm_model") or {}
        except (OSError, ValueError):
            return []
        if not comm.get("predictions"):
            return []
        verdicts = [r for r in self.read("plan") if r.get("kind") == "layout_verdict"]
        done = {r.get("id") for r in verdicts}
        mine = cm.from_operator_jobs(self.read("jobs"), self.read("control"))  # the run's operator jobs' layout steps
        done |= set(mine)
        for r in verdicts:  # this run's own A/Bs count as tested, like the KB's (which the plan phase read before them)
            if r.get("measured") is not None:
                mine[r["id"]] = {"step_ms": r["measured"], "setting": r.get("setting")}
            if r.get("current_measured") is not None and r.get("current_id"):
                mine[r["current_id"]] = {"step_ms": r["current_measured"], "setting": r.get("setting")}
        cm.pair_ratios(mine)
        for pr in comm["predictions"]:
            if pr["id"] in mine and not pr.get("tested"):
                pr["tested"] = {**mine[pr["id"]], "run": self.rid}
        pick = cm.decisive(comm, done)
        if not pick:
            return []
        hw = self.spec.hardware
        setting = plan.get("setting")
        topo = lambda pr: {**pr["engine_layout"], "attn_tp": 1}  # noqa: E731
        why = {role: NS.refusal(self.spec.model, hw.gpu, hw.count, hw.count, topo(pick[k]), setting)
               for role, k in (("candidate", "prediction"), ("current", "current"))}
        use = setting
        if why["candidate"] or why["current"]:
            found = NS.find(self.spec.model, hw.gpu, hw.count) or {}
            alt = found.get("default")
            alt_why = {role: NS.refusal(self.spec.model, hw.gpu, hw.count, hw.count, topo(pick[k]), alt)
                       for role, k in (("candidate", "prediction"), ("current", "current"))} if alt else None
            if alt and alt != setting and not any(alt_why.values()):
                use = alt
                self.rec("plan", "layout_ab_setting", id=pick["prediction"]["id"], setting=alt, run_setting=setting,
                         refusal=why, summary=(f"layout A/B under setting {alt!r}: the run's {setting!r} refuses "
                                               f"({why['candidate'] or why['current']}); both arms on the same tree, "
                                               f"the ratio decides")[:600])
            else:
                lay = next(x for x in cm.LAYOUTS if x.engine_layout() == pick["prediction"]["engine_layout"])
                proposal = {"name": f"{setting or 'default'}-{lay.key}", "from": setting, "layout": topo(pick["prediction"]),
                            "gate": "waiting", "why": (f"{pick['why']}; no setting the engine job accepts runs it "
                                                       f"(run setting: {why['candidate'] or why['current']}; default "
                                                       f"{alt!r}: {(alt_why or {}).get('candidate') or 'the same'})")}
                v = {"id": pick["prediction"]["id"], "verdict": "not measured", "predicted": pick["prediction"]["predicted"],
                     "measured": None, "setting": setting, "refusal": why, "default_refusal": alt_why,
                     "summary": f"layout A/B not run: {why['candidate'] or why['current']}"[:600]}
                self.rec("plan", "layout_verdict", **v)
                self.rec("plan", "layout_setting_proposed", **proposal,
                         summary=(f"proposed setting {proposal['name']!r} for {lay.name}: its own gate before an A/B "
                                  f"can measure it")[:600])
                return [v]
        scens = PP.scenarios(int(plan["context"]), int(plan["max_batch"]), loads=plan.get("loads"))
        try:
            jobs = cm.ab_jobs(pick, scens)
        except ValueError as e:
            self.rec("plan", "layout_ab_skipped", id=pick["prediction"]["id"], why=str(e)[:300],
                     summary=f"layout A/B not run: {e}"[:300])
            return []
        if use != setting:
            jobs = [{**j, "setting": use} for j in jobs]
        self.rec("plan", "layout_ab_planned", id=pick["prediction"]["id"], prediction=pick["prediction"],
                 current=pick["current"], gain=pick["gain"], jobs=[j["tag"] for j in jobs], setting=use,
                 summary=f"layout A/B before profiling: {pick['why']}"[:600])
        steps: dict = {}
        for j in jobs:
            row = self._profile_job(plan, j)
            try:
                rec = json.loads((self.dir / "profile" / j["tag"] / f"{j['scenario_id']}.json").read_text())
                steps[j["role"]] = cm.window_step_ms(rec)
            except (OSError, ValueError):
                steps[j["role"]] = None
            steps[j["role"] + "_error"] = row.get("error")
            if j["role"] == "candidate" and steps["candidate"] is None:
                break  # the candidate measured nothing (refused, or failed): the current layout's run decides nothing
        v = cm.ab_verdict(pick, steps.get("candidate"), steps.get("current"), use)
        sha = self.rec("plan", "layout_verdict", **v, jobs=[j["tag"] for j in jobs],
                       errors={k: e for k, e in steps.items() if k.endswith("_error") and e})
        ratio = (v.get("ratio") or {}).get("measured")
        for j in jobs:
            ms = steps.get(j["role"])
            if ms is None:
                continue
            pred = pick["prediction"] if j["role"] == "candidate" else pick["current"]
            own = cm.check_prediction(pred, ms)["verdict"] if use == cm.SETTING else v["verdict"]
            self.kb_write(cm.layout_finding(
                pred, ms, own, self.rid, j["tag"], j["role"], sha, hw.gpu, hw.count, setting=use,
                ratio=ratio if j["role"] == "candidate" else None,
                current_step_ms=steps.get("current") if j["role"] == "candidate" else None))
        return [v]

    def _profile_job(self, plan: dict, j: dict) -> dict:
        """One profile job from params saved before it runs; its ledger lines; what it left."""
        params = {"job": j["job"], "tag": j["tag"], "context": plan["context"], "max_batch": plan["max_batch"],
                  "steps": int(j.get("steps") or 40), "limit_s": 600, "setting": j.get("setting") or plan["setting"],
                  # no v0.5 file for the job's own limits: they look up whole-prompt rows for one prompt step (the
                  # profile job's open gap 6), and a wrong bound must not be written into a record. This phase holds
                  # each window to one_step for the shape it ran instead (profile_summary).
                  "roofline": None, "loads": plan["loads"],
                  # its own app name and artifacts folder (resin-<tag>): jobs never share one or overwrite resin.json
                  "job_suffix": j["tag"], **({"tool": j["tool"]} if j.get("tool") else {}),
                  **({"only": j["only"]} if j.get("only") else {}), **({"batch": j["batch"]} if j.get("batch") else {}),
                  **({"host_sampling": True} if j.get("host_sampling") else {}),
                  **({"variants": j["variants"]} if j.get("variants") else {}),
                  **({"ncu_kernels": j["ncu_kernels"]} if j.get("ncu_kernels") else {}),
                  **({"shapes": j["shapes"]} if j.get("shapes") else {}),
                  **({"windows": j["windows"]} if j.get("windows") else {}),
                  # a layout A/B's own layout (comm_model.plan_layout); otherwise the run's
                  **({"layout": j["layout"]} if j.get("layout") else {}),
                  # the fixed benchmark's own requests when the run's workload is AgentX (built on CPU by the installed
                  # harness; each record names its prompt source), so acceptance and expert routing see real traffic; a
                  # follow-up keeps the prompts of the window it follows up, like for like
                  **({"prompts": "agentx"} if (j.get("prompts") or ("agentx" if self.spec.workload.kind == "agentx"
                                                                     else "plain text")) == "agentx" else {})}
        ids = j.get("only") or plan["job_scenarios"].get(j["job"]) or []
        self.rec("profile", "profile_job_planned", tag=j["tag"], job=j["job"], tool=j.get("tool"), scenarios=ids,
                 params={k: v for k, v in params.items() if k != "roofline"},
                 summary=f"profile job {j['tag']}: scenarios {', '.join(ids)}" + (f" under {j['tool']}" if j.get("tool") else "")
                         + (", host sampled" if j.get("host_sampling") else "")
                         + (f", against setting {j['compare']} on the same engine" if j.get("compare") else "")
                         + (f", batch {j['batch']}" if j.get("batch") else "")
                         + (f", shapes {j['shapes']}" if j.get("shapes") else "")
                         + (f", windows {j['windows']}" if j.get("windows") else ""))
        res = self.job("profile", params, j["tag"])
        # Workers return scenario metadata, not ledger writes. Only this process advances the profile anchor.
        for scenario in res.get("scenario_records") or []:
            self.rec("profile", "profile_scenario", tag=j["tag"], scenario=scenario["scenario"],
                     app_id=res.get("app_id"), file=scenario["file"],
                     error=scenario.get("error"), measured=scenario.get("measured"))
        recs = [r for r in (res.get("records") or []) if r not in ("job_result.json", "tool_outputs.json")]
        kernels = self.dir / "profile" / j["tag"] / "kernels.json"
        if not recs and (j.get("tool") or "").startswith("ncu") and kernels.exists():
            try:  # an ncu job's measurement is its kernels.json; it has no scenario record when ncu ends the window early
                if json.loads(kernels.read_text()).get("kernels"):
                    recs = ["kernels.json"]
            except (OSError, ValueError):
                pass
        row = {"tag": j["tag"], "job": j["job"], "tool": j.get("tool"), "app_id": res.get("app_id"), "error": res.get("error"),
               "records": recs, "analysis_error": res.get("analysis_error"), "partial": res.get("partial")}
        if res.get("error") and (j.get("tool") or "").startswith("ncu"):
            row["records"] = recs = []  # a tool that measured nothing left no measurement, whatever files it wrote
        if res.get("partial"):  # some of the tool's kernels have no numbers: on the record as partial, never as done
            self.rec("profile", "profile_job_partial", **row,
                     summary=f"{j['tag']}: partial, {res['partial']['measured']} kernel(s) measured; {res['partial']['why']}"[:600])
            return row
        self.rec("profile", "profile_job_done", **row,
                 summary=f"{j['tag']}: {len(recs)} record(s)" + (f"; error: {str(res.get('error'))[:300]}" if res.get("error") else ""))
        return row

    def profile_followups(self, plan: dict, summary: dict, planned: set | None = None, source: str | None = None) -> list[dict]:
        """The drill-down the measurements call for, at most FOLLOW_MAX scenarios: each decode window of a planned job
        whose host time (driver's step minus GPU busy) is above FOLLOW_HOST_SHARE of its step. For each, one engine start
        (tag <S>-drill) with the host sampled, at three shapes (the profile job's shapes, ids S@b<n>[p<tokens>]): the
        batch that ran, half of it, and the batch that ran holding half the prompt tokens. One check per shape, each
        predicted before the job runs. The phase's hypothesis: the host's work per step grows with the requests in the step,
        not with the tokens they hold. `summary`/`planned`/`source`: a previous run's (spec followup_of)."""
        planned = planned if planned is not None else {j["tag"] for j in plan["jobs"]}
        hits = []
        for s in summary.get("scenarios") or []:
            if s.get("kind") != "decode" or s.get("job") not in planned or "@" in str(s.get("scenario")):
                continue
            for w in (s.get("windows") or [])[:1]:
                step, busy = w.get("driver_step_ms_median"), w.get("gpu_busy_ms")
                if step and busy is not None and (step - busy) / step > FOLLOW_HOST_SHARE:
                    hits.append((round((step - busy) / step, 3), s, w))
        out = []
        for share, s, w in sorted(hits, key=lambda h: -h[0])[:FOLLOW_MAX]:
            sid, ran, tokens = s["scenario"], int(s.get("batch_run") or s.get("batch") or 1), int(s.get("prompt_tokens") or 0)
            job = next((j for j, ids in plan["job_scenarios"].items() if sid in ids or sid.split("-")[0] in ids), None)
            if job is None:
                continue
            planned_tokens = next((int(x.get("prompt_tokens") or 0) for x in plan.get("scenarios") or [] if x.get("id") == sid), tokens)
            idle = round(w["driver_step_ms_median"] - w["gpu_busy_ms"], 3)
            where = f"{sid} ({s['job']}{', run ' + source if source else ''})"
            why = (f"{where}: the GPU is idle {idle} ms of a {w['driver_step_ms_median']} ms step ({100 * share:.0f}%, "
                   f"above {100 * FOLLOW_HOST_SHARE:.0f}%) at {ran} request(s)")
            half, few = (ran + 1) // 2, tokens // 2
            shapes = [{"batch": ran}] + ([{"batch": half}] if ran >= 2 else []) + ([{"batch": ran, "prompt_tokens": few}] if few >= 1024 else [])

            def sid_of(sh: dict) -> str:  # the profile job's id for a shape (infra/launcher/job.py job_profile)
                t = int(sh.get("prompt_tokens", planned_tokens))
                return f"{sid}@b{int(sh['batch'])}" + (f"p{t}" if t != planned_tokens else "")

            base = {"job": job, "tag": f"{sid}-drill", "only": [sid], "from_tag": s["job"], "from_run": source, "idle_ms": idle,
                    "batch_ran": ran, "tool": None, "host_sampling": True, "steps": 10, "shapes": {sid: shapes},
                    "prompts": s.get("prompts") or "plain text", "why": why}
            first = sid_of(shapes[0])
            out.append({**base, "scenario": first,
                        "prediction": f"at {ran} request(s), host sampled, the GPU-idle time per step is {idle} ms +/- 25%, "
                                      f"and the samples in it name the work (the Python frames with the most samples)",
                        "wrong_if": f"idle per step below {round(0.75 * idle, 1)} or above {round(1.25 * idle, 1)} ms (the "
                                    f"sampler, or anything else that differs from the window followed up, changed it)",
                        "expect": {"idle_ms": [round(0.75 * idle, 3), round(1.25 * idle, 3)]}})
            if ran >= 2:
                r = round(half / ran, 3)
                out.append({**base, "scenario": sid_of({"batch": half}),
                            "prediction": f"at {half} request(s) the idle per step is {r} of {first}'s (it grows with the "
                                          f"requests; +/- 30%)",
                            "wrong_if": f"above 0.75 of {first}'s (then it does not grow with the requests)",
                            "expect": {"relative_to": first, "ratio": [round(0.7 * r, 3), round(1.3 * r, 3)], "wrong_above_ratio": 0.75}})
            if few >= 1024:
                out.append({**base, "scenario": sid_of({"batch": ran, "prompt_tokens": few}),
                            "prediction": f"at {ran} request(s) holding {few:,} prompt tokens each (half), the idle per step is "
                                          f"that of {first} (it does not grow with the tokens held; 0.75-1.25 of it)",
                            "wrong_if": f"below 0.65 of {first}'s (then it grows with the tokens held)",
                            "expect": {"relative_to": first, "ratio": [0.75, 1.25], "wrong_below_ratio": 0.65}})
        return out

    @staticmethod
    def _idle_of(s: dict | None) -> float | None:
        """A measured window's GPU-idle per step: the driver's step minus GPU busy (under a tool, the timeline's span)."""
        w = ((s or {}).get("windows") or [None])[0]
        if not w:
            return None
        step, busy = w.get("driver_step_ms_median"), w.get("gpu_busy_ms")
        if busy is None:
            return None
        if step is None:  # under a tool the driver's step times are not in the record: the span of the GPU timeline is
            span = w.get("span_ms")
            return None if span is None else round(span - busy, 3)
        return round(step - busy, 3)

    def followup_verdict(self, f: dict, summary: dict) -> dict:
        """A follow-up's measured idle per step against what was predicted before it ran: in ms, or as a ratio of another
        shape of the same engine start (`relative_to`)."""
        find = lambda sid: next((x for x in summary.get("scenarios") or [] if x.get("job") == f["tag"] and x.get("scenario") == sid), None)
        s = find(f["scenario"])
        if not ((s or {}).get("windows") or []):
            why = next((x.get("why") for x in summary.get("not_measured") or [] if x.get("job") == f["tag"]
                        and x.get("scenario") in (f["scenario"], None)), None)
            return {"verdict": "not measured", "measured": why or "no record", "idle_ms": None}
        idle = self._idle_of(s)
        if idle is None:
            return {"verdict": "not measured", "measured": "no step time in the record", "idle_ms": None}
        e = f["expect"]
        if e.get("relative_to"):
            ref = self._idle_of(find(e["relative_to"]))
            if not ref:
                return {"verdict": "not measured", "measured": f"idle {idle} ms; {e['relative_to']} not measured", "idle_ms": idle}
            ratio = round(idle / ref, 3)
            lo, hi = e["ratio"]
            wrong = (e.get("wrong_above_ratio") is not None and ratio > e["wrong_above_ratio"]) or \
                    (e.get("wrong_below_ratio") is not None and ratio < e["wrong_below_ratio"])
            verdict = "wrong" if wrong else "inside" if lo <= ratio <= hi else "outside the range, not wrong"
            return {"verdict": verdict, "idle_ms": idle, "ratio": ratio, "batch_ran": s.get("batch_run"),
                    "measured": f"idle {idle} ms per step at {s.get('batch_run')} request(s), {ratio} of {e['relative_to']}'s "
                                f"{ref} ms (predicted {lo}-{hi})"}
        lo, hi = e["idle_ms"]
        wrong_above = e.get("wrong_above_ms")
        verdict = ("wrong" if (wrong_above is not None and idle > wrong_above) or (wrong_above is None and not lo <= idle <= hi)
                   else "inside" if lo <= idle <= hi else "outside the range, not wrong")
        return {"verdict": verdict, "idle_ms": idle, "batch_ran": s.get("batch_run"),
                "measured": f"idle {idle} ms per step at {s.get('batch_run')} request(s) (predicted {lo}-{hi} ms)"}

    def profile_summary(self, plan: dict | None = None, out_name: str = "profile_summary.json") -> dict:
        """Every saved scenario record of this run, beside v0.5's bound for the shape it ran (calculated with the same
        function as the plan phase's table, arc/planner/scenario_bounds.py): the driver's step (median of the window's
        engine.step() wall times), the slowest GPU's busy time, gaps between kernels, kernel time by group with each
        group's kind of work, coverage, and the ranking: real work against the step's bound, messages against the network
        bound, zero-bound work (glue, gaps) against zero. Measured numbers are copied from the records, never estimated."""
        from arc.planner import scenario_bounds as SB
        plan = plan or self.profile_plan()
        out = {"model": self.spec.model, "setting": plan["setting"], "topology": plan["topology"], "chunk": plan["chunk"],
               "scenarios": [], "not_measured": []}
        root = self.dir / "profile"
        kinds = self._measured_kinds()  # kernel name -> kind, from every ncu job of this run ({} when none)
        from arc import kernel_kinds as KK
        look = KK.kinds_by_name(kinds)
        out["kinds_from"] = sorted(str(f.relative_to(self.dir)) for f in root.glob("*/kernels.json")) if root.exists() else []
        for f in sorted(root.glob("*/*.json")) if root.exists() else []:
            if f.name in ("job_result.json", "tool_outputs.json", "kernels.json"):
                continue
            try:
                rec = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            sc = rec.get("scenario") or {}
            if not sc:
                continue
            base = {"scenario": sc.get("id"), "job": f.parent.name, "file": str(f.relative_to(self.dir.parent.parent)),
                    "kind": sc.get("kind"),
                    "batch": sc.get("batch"), "prompt_tokens": sc.get("prompt_tokens"),
                    "prompts": "agentx" if rec.get("prompt_source") else "plain text"}
            why = rec.get("error") or rec.get("not_finished") or rec.get("not_run")
            if rec.get("same_as"):
                why = f"the same situation as {rec['same_as']} in this job: not run twice"
            if sc.get("kind") == "queue":
                out["scenarios"].append({**base, "time_to_first_token_s": rec.get("time_to_first_token_s"),
                                         "steps_taken": rec.get("steps_taken")})
                continue
            wins = [w for w in rec.get("windows") or [] if w and w.get("recorded")]
            if not wins:
                out["not_measured"].append({**base, "why": why or "no recorded window"})
                continue
            fitted = rec.get("batch_on_this_replica") or {}  # the job ran fewer when the free cache held fewer
            # a mixed scenario submits twice (its replies, then the long prompt) and the record keeps the last fit (the one
            # long prompt): its replies are the scenario's batch unless that fit says otherwise
            # (records with `fits` keep each submission by role, and batch_on_this_replica is the replies': c173a53)
            batch = int(sc.get("batch") or 1) if sc.get("kind") == "mixed" and "fits" not in rec else \
                int(fitted.get("ran") if fitted.get("ran") is not None else sc.get("batch") or 1)
            per = []
            for w in wins:
                ranks = [r for r in (w["recorded"].get("ranks") or []) if r.get("kernels")]
                if not ranks:
                    continue
                slow = max(ranks, key=lambda r: r["busy_ms"])
                shape = self._window_shape(sc, w, plan["chunk"], batch)
                b = SB.bound(self.spec.model, self.spec.hardware.gpu, self.spec.hardware.count, plan["topology"], shape)
                walls = sorted(float(x) for x in (w.get("step_ms") or []))
                step = walls[len(walls) // 2] if walls else None
                fam = slow.get("family_of") or {}
                groups = slow.get("ms_per_step") or {}
                gaps = float(slow.get("gap_ms") or 0)
                names = {n: (v.get("ms") if isinstance(v, dict) else v) or 0.0 for n, v in (slow.get("names_ms_per_step") or {}).items()}
                unmeasured = 0.0
                if kinds and names:  # each kernel by what ncu measured it doing (arc/kernel_kinds.py); names are labels
                    basis = ("measured kinds (ncu kernels.json of this run, joined by canonical kernel name; an instantiation "
                             "ncu did not run takes its function's kind when every measured one agrees)")
                    kind = {n: look(n)[0] for n in names}
                    work = sum(v for n, v in names.items() if kind[n] in ("tensor", "streaming", "operand prep"))
                    net = sum(v for n, v in names.items() if kind[n] == "communication")
                    zero = sum(v for n, v in names.items() if kind[n] == "glue") + gaps
                    unmeasured = sum(v for n, v in names.items() if kind[n] is None)
                    kernel_total = sum(names.values())
                    valid = kernel_total > 0 and unmeasured / kernel_total < 1 - PP_COVERAGE
                    why_invalid = None if valid else (f"{100 * unmeasured / kernel_total:.1f}% of kernel time is in kernels ncu did "
                                                       f"not measure (not ranked)" if kernel_total else "no per-name times")
                else:
                    basis = "name groups (arc/profile_groups.json)"
                    work = sum(v for g, v in groups.items() if fam.get(g) == "memory")
                    net = sum(v for g, v in groups.items() if fam.get(g) == "network")
                    zero = sum(v for g, v in groups.items() if fam.get(g) not in ("memory", "network")) + gaps
                    valid = (slow.get("coverage") or 0) >= PP_COVERAGE
                    why_invalid = None if valid else (f"name groups cover {100 * (slow.get('coverage') or 0):.1f}% of kernel time "
                                                       f"(under {100 * PP_COVERAGE:.0f}%): unnamed kernels count as zero-bound")
                ranked = []
                if b:
                    ranked = sorted([{"row": "real work (weights, experts, cache, matmuls)", "measured_ms": round(work, 4),
                                      "bound_ms": b["bound_ms"], "lost_ms": round(max(0.0, work - b["bound_ms"]), 4)},
                                     {"row": "messages between GPUs", "measured_ms": round(net, 4),
                                      "bound_ms": b["bounds_ms"]["network"] or 0.0,
                                      "lost_ms": round(max(0.0, net - (b["bounds_ms"]["network"] or 0.0)), 4)},
                                     {"row": "zero-bound work (glue, norms, routing, sampling, copies) and gaps", "measured_ms": round(zero, 4),
                                      "bound_ms": 0.0, "lost_ms": round(zero, 4)}], key=lambda r: -r["lost_ms"])
                per.append({"k": w.get("k"), "what": w.get("what"), "steps": w.get("steps"), "step_index": w.get("step_index"),
                            "driver_step_ms_median": step, "gpu_busy_ms": round(slow["busy_ms"], 4),
                            "kernel_sum_ms": round(slow["kernel_sum_ms"], 4), "gap_ms": round(slow["gap_ms"], 4),
                            "span_ms": None if slow.get("span_ms") is None else round(slow["span_ms"], 4),
                            "largest_gaps_ms": slow.get("largest_gaps_ms"), "idle_split": slow.get("idle_split"),
                            "host_during_idle": self._host_top(slow.get("host_during_idle")),
                            "names_ms_per_step": slow.get("names_ms_per_step"),
                            "kernels_per_step": round(slow.get("kernels_per_step") or 0, 1), "coverage": slow.get("coverage"),
                            "coverage_failures": slow.get("coverage_failures"), "rank": slow.get("rank"),
                            "groups_ms": {g: round(v, 4) for g, v in sorted(groups.items(), key=lambda x: -x[1])},
                            "family_of": fam, "counters": w.get("counters"), "acceptance_length": w.get("acceptance_length"),
                            "bound": None if not b else {k: b[k] for k in ("bound_ms", "binds", "bounds_ms", "parts_ms", "shapes")},
                            "ranking_basis": basis, "ranking_valid": valid, "ranking_invalid_why": why_invalid,
                            "not_measured_by_ncu_ms": round(unmeasured, 4) if kinds and names else None,
                            "busy_over_bound": None if not (b and b["bound_ms"]) else round(slow["busy_ms"] / b["bound_ms"], 2),
                            "ranking": ranked})
            if per:
                out["scenarios"].append({**base, "batch_run": batch, "batch_fit": fitted or None, "windows": per})
            else:
                out["not_measured"].append({**base, "why": why or "no GPU recorded kernels"})
        out["kinds"] = self._kernel_kinds(out)
        art = self.dir / "artifacts"
        art.mkdir(parents=True, exist_ok=True)
        (art / out_name).write_text(json.dumps(out, indent=1, default=str))
        return out

    def _unmeasured_kernels(self) -> list[str]:
        """The functions (names up to their template arguments) of recorded kernels no ncu job of this run has measured,
        from every window's per-name times: what the next ncu job should measure."""
        from arc import kernel_kinds as KK
        look = KK.kinds_by_name(self._measured_kinds())
        out = set()
        for f in sorted((self.dir / "profile").glob("*/*.json")):
            try:
                rec = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            for w in rec.get("windows") or []:
                for r in ((w or {}).get("recorded") or {}).get("ranks") or []:
                    for n in r.get("names_ms_per_step") or {}:
                        if n != "(rest)" and look(n)[0] is None:
                            fn = KK.function_of(n).split("::")[-1]
                            if fn and all(c.isalnum() or c == "_" for c in fn):
                                out.add(fn)
        return sorted(out)

    def _measured_kinds(self) -> dict[str, str]:
        """Each kernel name ncu measured in this run (every profile/*/kernels.json), with its kind of work
        (arc/kernel_kinds.py), sites from the records where they exist. Empty when no ncu job left kernels."""
        from arc import kernel_kinds as KK
        root = self.dir / "profile"
        ks, sites = [], {}
        for f in sorted(root.glob("*/kernels.json")) if root.exists() else []:
            try:  # a row the tool left without numbers (NaN; files written before the job dropped them) is no measurement
                from arc.profile_phase import tool_problems
                ks += tool_problems(json.loads(f.read_text()).get("kernels") or [], {})["good"]
            except (OSError, ValueError):
                continue
        if not ks:
            return {}
        for f in sorted(root.glob("*/*.json")):
            try:
                rec = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            for r in ((rec.get("sites") or {}).get("ranks") or []) if isinstance(rec.get("sites"), dict) else (rec.get("sites") or []):
                for k in r.get("kernels") or []:
                    sites.setdefault(k["name"], sorted({x["site"] for x in k.get("sites") or []}))
        return {r["name"]: r["kind"] for r in KK.classify(ks, 0.0, sites=sites)["kernels"]}

    @staticmethod
    def _host_top(h: dict | None, n: int = 5) -> dict | None:
        """The host sampler's result, cut to what a reader needs: idle per step, samples, and the top stacks."""
        if not h:
            return None
        return {**{k: h.get(k) for k in ("idle_ms_per_step", "largest_ms", "samples", "samples_in_idle", "hz", "file")},
                "stacks": (h.get("stacks") or [])[:n]}

    def _kernel_kinds(self, summary: dict) -> dict:
        """Each ncu job's kernels.json classified by what each kernel measurably does (arc/kernel_kinds.py), at the GPU's
        measured read bandwidth (v0.5's hardware numbers), with the sites the decode records carry and, when a record of
        the same scenario has per-name times, the recorder's time by kind."""
        from arc import kernel_kinds as KK
        from arc.planner import parallelism as par
        out = {}
        root = self.dir / "profile"
        files = sorted(root.glob("*/kernels.json")) if root.exists() else []
        if not files:
            return out
        try:
            bw = (par.hardware(par.machine_for(self.spec.hardware.gpu, self.spec.hardware.count))["hbm_read_tbs"]["value"] or 0) * 1e12
        except Exception:  # noqa: BLE001 - without a bandwidth the floors are not calculated; kinds still are
            bw = 0.0
        sites: dict = {}
        for f in sorted(root.glob("*/*.json")):
            try:
                rec = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            for r in ((rec.get("sites") or {}).get("ranks") or []) if isinstance(rec.get("sites"), dict) else (rec.get("sites") or []):
                for k in r.get("kernels") or []:
                    sites.setdefault(k["name"], sorted({s["site"] for s in k.get("sites") or []}))
        for f in files:
            d = json.loads(f.read_text())
            if d.get("error") or not d.get("kernels"):
                out[f.parent.name] = {"error": d.get("error") or "no kernel measured"}
                continue
            steps = next((float(x) for x in d.get("window_steps") or [] if x), None)
            sid = (d.get("scenarios") or [None])[0]
            names_ms = next((w.get("names_ms_per_step") for s in summary.get("scenarios") or [] if s.get("scenario") == sid
                             and s.get("job") in ("A", "C") for w in s.get("windows") or [] if w.get("names_ms_per_step")), None)
            if names_ms:  # the recorder's {name: {ms, launches}} per step (top 200, the rest under "(rest)")
                names_ms = {n: (v.get("ms") if isinstance(v, dict) else v) or 0.0 for n, v in names_ms.items()}
            out[f.parent.name] = {"tool": d.get("tool"), "scenario": sid, "window_steps": steps,
                                  "hbm_read_tbs": bw / 1e12 if bw else None,
                                  **KK.classify(d["kernels"], bw, sites=sites, names_ms=names_ms, steps=steps)}
        return out

    @staticmethod
    def _window_shape(sc: dict, w: dict, chunk: int, batch: int) -> list[dict]:
        """The step shapes a saved window covered: decode at the batch that ran; one prompt step at its own index; a
        mixed window's prompt steps from the first."""
        from arc.planner import scenario_bounds as SB
        kind, prompt = sc.get("kind"), int(sc.get("prompt_tokens") or 0)
        if kind == "decode":
            return [{"users": batch, "ctx": prompt}]
        if kind == "prefill":
            k = w.get("step_index")
            if k is None:
                return SB.window_shapes(sc, chunk)[:1]
            depth = (int(k) * chunk) % prompt
            rows = min(chunk, prompt - depth)
            return [{"rows": rows, "depth": depth, "last": depth + rows >= prompt}]
        if kind == "mixed":
            return [{k: v for k, v in x.items() if k != "step_index"}
                    for x in SB.window_shapes({**sc, "batch": batch}, chunk, int(w.get("steps") or 40))]
        return []

    def p_accounting(self) -> tuple[dict, str]:
        res = self.result("engine") or {}
        out = self.account(res, round_no=0, tag="engine")
        self.standin_levers()
        return out, out["summary"]

    def account(self, res: dict, round_no: int, tag: str) -> dict:
        feas = self.result("feasibility") or {}
        cfg = self._cfg()
        rows = accounting.account(res.get("step") or {}, feas, cfg, self.spec.hardware.gpu, step_gpus(res, self.spec.hardware.count),
                                  hw=self.hw_profile())
        summ = accounting.summary(rows)
        sha = self.rec("accounting", "accounting", round=round_no, tag=tag, rows=rows, summary=summ)
        if round_no == 0:
            self.kb_from_accounting(rows, sha, tag)
        wr = accounting.workload_regime(self.workload_key(), res.get("points") or [], res.get("signals"))
        if wr:
            self.rec("accounting", "workload_regime", round=round_no, tag=tag, **wr,
                     summary=f"{self._workload_text()}: {wr['bound']}-bound, prefill {100 * wr['prefill_share']:.0f}% "
                             f"of step time ({wr['basis']})")
        if res.get("signals") is not None:
            self.rec("accounting", "signals", round=round_no, tag=tag, signals=res["signals"],
                     notes=res.get("advisor_notes") or [])
            self.advisor_levers(res.get("advisor_notes") or [], tag)
        if os.environ.get("ARC_PURE_PHYSICS_RANK", "").strip().lower() in ("1", "true", "yes"):
            from arc import ncu_probe, rank_physics
            ncu_env, ncu_why = ncu_probe.probe_ncu()
            self.log(f"physics probe: {'Option-3 ncu ready (' + ncu_env.version + ')' if ncu_env else 'Option-2 fallback (' + ncu_why + ')'}")
            # Infer empirical AL ceiling from any draft_tokens>0 measurements or baseline acceptance_length
            pts_now = [p for p in (res.get("points") or []) if p.get("valid") is not False]
            cur_al = float((pts_now[0].get("acceptance_length") if pts_now else None) or 1.0)
            prev_al = float(getattr(self, "_al_ceiling", 1.0) or 1.0)
            if cur_al > prev_al:
                self._al_ceiling = cur_al
            elif prev_al <= 1.0 and self.spec.lane_enabled("specdec"):
                # Default empirical ceiling from checkpoint drafter until config_search or probe measures higher
                self._al_ceiling = max(cur_al, 2.0)
            sd_now = ((res.get("signals") or {}).get("server_stats_delta")) or {}
            slabs_now = int(((sd_now.get("kv_slabs") or {}).get("capacity")) or 0)
            cur_tel = rank_physics.Telemetry(
                prefill_share=float((wr or {}).get("prefill_share", 0.5)),
                decode_share=float((wr or {}).get("decode_share", 0.5)),
                p50_intvty=float((pts_now[0].get("p50_intvty") if pts_now else None) or 0.0),
                p90_intvty=float((pts_now[0].get("p90_intvty") if pts_now else None) or 0.0),
                cache_hit_rate=float(((res.get("signals") or {}).get("prefix_hit_rate")) or 0.0),
                kv_slabs=slabs_now,
            )
            prev_tel = getattr(self, "_last_physics_telemetry", None)
            if prev_tel is not None and rank_physics.regime_shifted(prev_tel, cur_tel):
                self._attempted_in_regime = set()
                self.log("regime shift detected: cleared attempted_in_regime for pure-physics re-ranking")
            self._last_physics_telemetry = cur_tel
        return {"rows": rows, "summary": summ, "open": len(accounting.open_gaps(rows))}

    def _cfg(self) -> dict:
        """The model's text config. A download that fails is tried again, then the run's own saved copy is used; with
        neither, a real run stops with a message. An empty config is never used in silence: its floors would be 0."""
        rec = (self.result("feasibility") or {}).get("config")
        if rec:  # a checkpoint Hugging Face can't give anonymously (checkpoint_config)
            return accounting._cfg(rec)
        fx = mocks.config_fixture(self.spec.model) if self.dry else None
        saved, err = self.dir / "artifacts" / "model_config.json", None
        for wait in (0,) if self.dry else CONFIG_RETRY_S:
            time.sleep(wait)
            try:
                cfg, _ = feasibility._fetch(self.spec.model, self.spec.revision)
            except Exception as e:  # noqa: BLE001 - network, rate limit (429), a missing file: all end the same way below
                err = e
                continue
            text = accounting._cfg(cfg)
            if text:
                saved.parent.mkdir(parents=True, exist_ok=True)
                saved.write_text(json.dumps(text))
                return text
            break  # gated: no config to read, and trying again won't change that
        if saved.is_file():
            return json.loads(saved.read_text())
        if fx:
            return accounting._cfg(fx[0])
        if self.dry:
            return {}
        raise RuntimeError(f"could not read the config of {self.spec.model} from Hugging Face "
                           f"({type(err).__name__ if err else 'it is empty'}: {str(err)[:160] if err else 'gated or private'}); "
                           "its floors can't be known, so the run stops here and can be resumed")

    def advisor_levers(self, notes: list[dict], tag: str) -> None:
        """inference-observe's detectors and advisor notes become proposed levers."""
        known = {r["lever"] for r in self.read("levers")}
        for n in notes:
            if not _actionable(n):  # an observation ("harmless", "load too light"): a signal, not a lever
                continue
            lane, phase = LANE_OF_NOTE.get(str(n.get("detector", "")).replace("-", "_"), ("sched", "prefill"))
            name = _note_lever(n)
            if name in known:
                continue
            self.rec("levers", "lever_proposed", lever=name, lane=lane, phase=phase, regime=None,
                     est_gain_pct=PROPOSED_GAIN_PCT,
                     evidence=f"{n.get('title')}: {n.get('evidence') or n.get('body')}; predicted {n.get('predicted')}",
                     status="proposed", source=f"inference-observe advisor ({tag})")

    def standin_levers(self) -> None:
        """Each labelled stand-in the engine runs on this GPU (a fast kernel its arch lacks: the engine's kernel plan,
        via infra/launcher/registry.py) is an open kernels-lane lever; time accounting measures its gap."""
        rr = (self.result("feasibility") or {}).get("resin") or {}
        known = {r["lever"] for r in self.read("levers")}
        gpu = self.spec.hardware.gpu
        for s in rr.get("standins") or []:
            op = str(s.get("op") or "kernel")
            name = s.get("lever") or f"Native {s.get('native') or op} on {gpu} (today: {s.get('standin')})"
            if name in known:
                continue
            known.add(name)
            phase = ("attention" if re.search(r"attn|attention", op) else
                     "elementwise + norms" if re.search(r"norm|rope|rotary", op) else "weights (GEMM + MoE)")
            self.rec("levers", "lever_proposed", lever=name, lane="kernels", phase=phase, regime=None,
                     est_gain_pct=PROPOSED_GAIN_PCT,
                     evidence=f"the engine runs a labelled stand-in for {op} on {gpu}: {s.get('standin')} "
                              f"(native {s.get('native')} has no build for this arch)",
                     status="proposed", source="engine kernel plan (stand-in)")

    def p_winner(self) -> tuple[dict, str]:
        # Skip redundant initial config sweep when continuing from a previously tuned parent commit;
        # retuning still triggers automatically after any >=10% merge in p_loop().
        tuned = None if (self.spec.origin and self.spec.origin.parent_commit) else self.tune("initial")
        self.architect_turn()
        n = self.winner_pass(0)
        return {"levers": n, "tuned": (tuned or {}).get("summary")}, f"{n} levers proposed for the open gaps"

    def winner_pass(self, round_no: int, tag: str = "") -> int:
        rows = self.latest_rows()
        before = len(self.read("levers"))
        name = f"winner-r{round_no}{tag}"
        integ, _ = self.integration()
        wt, branch = agents.lane_clone(self.rid, name, agents.head(integ), sparse=self.sparse)
        closed = sorted(self.lever_states().keys())
        rec = self.start_agent(name, "winner", wt, branch, {"lever": "winner pass"},
                               extra={"rows": rows, "round": round_no, "closed": closed})
        self.wait_agents([rec["agent"]], limit_s=45 * 60)
        added = len(self.read("levers")) - before
        if added == 0:  # the agent proposed nothing: seed from the time accounting so the loop is never empty-handed
            for lv in mocks.winner_catalog(rows, round_no, set(closed)):
                self.rec("levers", "lever_proposed", **lv, status="proposed", source=f"seed catalog (round {round_no})")
                added += 1
        return added

    # ---- config search (arc/config_search.py, docs/config_search.md) -----------------------------------------
    def tune(self, key: str, share: str = "budget_frac", *, pre_baseline: bool = False) -> dict | None:
        """Search the settings the engine already exposes, around the ones it runs now, on short points of the run's
        workload, within `share` of what is left of the budget and the timeline; adopt the confirmed best as the
        baseline every lever must beat (adopt_config). Once per key: its `config_search` record says what was
        searched, refused, measured and decided."""
        done = [r for r in self.read("tune") if r.get("kind") == "config_search" and r.get("key") == key]
        if done:
            return done[-1]
        s = config_search.settings()
        if not s["enabled"]:
            return None
        has_gate = bool((self.result("reference") or {}).get("oracle_file"))  # the fidelity gate's oracle
        knobs, refused = config_search.space(config_search.KNOBS, self.spec.lanes.enabled, has_gate, s)
        integ, _ = self.integration()
        f = integ / "arc_engine.json"
        # what the engine runs now: the settings its last accepted measurement recorded (the model's preset fills the
        # ones arc_engine.json does not set), then arc_engine.json
        ran, own = self.baseline().get("engine_config") or {}, json.loads(f.read_text()) if f.is_file() else {}
        inc = config_search.incumbent(knobs, ran, own)
        left_h = max(0.0, self.timeline_h() - self.elapsed_h())
        budget = float(s[share]) * max(0.0, min(self.spec.budget_usd - self.spent(), left_h * self.price_h))
        conc, n = list(self.spec.workload.conc), [0]

        session_fn = None if self.dry else config_search.job_hook("tune_session")

        def cost(prev, cfg, dur):  # in-place tune_session skips restart when prev == cfg (uses /arc/clear_cache)
            return config_search.point_seconds(knobs, prev if session_fn else None, cfg, dur, len(conc),
                                               s["restart_s"]) / 3600 * self.price_h
        session_tag = f"tune-{key}-session"
        max_s = max(1, math.ceil(3600 * budget / self.price_h)) if self.price_h else 0
        session_params = {
            "key": key,
            "conc": conc,
            "job_suffix": f"tune-{key}",
            "layout": steering.deployed_plan(self.rid),
            "run_dir": str(self.dir / "jobs" / session_tag),
            "restart_s": s["restart_s"],
            "budget_usd": budget,
            "max_s": max_s,
            "incumbent": inc,
        }
        reported_minutes = 0.0
        expired = threading.Event()

        @contextlib.contextmanager
        def tracked_session():
            # One lease, one jobs entry. Include setup and teardown, but not the wait for a GPU.
            self.rec("jobs", "job_start", job="tune_session", tag=session_tag, gpu=True, timeout_s=max_s, max_s=max_s)
            start = time.monotonic()
            error = None
            try:
                with session_fn(self.rid, self.spec.model_dump(), integ, session_params) as session:
                    yield session
            except BaseException as exc:
                error = f"{type(exc).__name__}: {exc}"[:400]
                raise
            finally:
                minutes = max(reported_minutes, (time.monotonic() - start) / 60)
                self.rec("jobs", "job_done", job="tune_session", tag=session_tag, gpu=True, max_s=max_s,
                         rc=1 if error else 0, error=error, minutes=minutes, cost_usd=minutes * self.price_h / 60)

        with contextlib.ExitStack() as stack:
            active_session = None

            def measure(cfg, dur, rep, *, discard_initial_s=0):
                nonlocal active_session, reported_minutes
                conf, env = config_search.overrides(knobs, cfg)
                n[0] += 1
                if session_fn is not None:
                    self.check()
                    if active_session is None:
                        self.wait_while_held("resin", f"tune-{key}")
                        try:
                            stack.enter_context(low_priority_lease(
                                self.spec.hardware.count, f"run-{self.rid}-tune-{key}", on_wait=self.waiting,
                                place=self.rid, should_stop=self.stop_requested, max_s=max_s, on_overrun=expired.set,
                                promoted=self.lane_priority, priority=self.run_class()))
                        except InterruptedError as e:
                            raise Halt("stopped", str(e)) from e
                        active_session = stack.enter_context(tracked_session())
                    if expired.is_set():
                        raise Halt("stopped", "config search exceeded its GPU lease")
                    sess = active_session
                    fn = sess.measure if hasattr(sess, "measure") else sess
                    try:
                        res = fn(conf, env, conc, int(dur), rep, discard_initial_s=int(discard_initial_s))
                    except TypeError:
                        res = fn(conf, env, conc, int(dur), rep)
                    reported_minutes += float(res.get("minutes") or 0)
                    if expired.is_set():
                        raise Halt("stopped", "config search exceeded its GPU lease")
                else:
                    res = self.job("resin", {"oracle_file": None, "conc": conc, "duration_s": int(dur), "resin_src": str(integ),
                                             "diagnostic": False, "profile": False, "skip_accuracy": True,
                                             "engine_config": conf, "engine_env": env, "job_suffix": f"tune-{key}",
                                             "layout": steering.deployed_plan(self.rid),  # the run's own, as engine_job's
                                             "search": {"rep": rep, "restart_s": s["restart_s"],
                                                        "discard_initial_s": int(discard_initial_s)}}, f"tune-{key}-{n[0]}")
                if res.get("error"):
                    return {"error": str(res["error"])[:300]}
                rel = failures.reliability(res)
                bad = [p for p in res.get("points") or [] if p.get("valid") is False]
                if not rel["pass"] or bad:  # a setting that crashes the engine or fails its requests is no gain
                    why = rel["reason"] if not rel["pass"] else f"c{bad[0].get('conc')}: {bad[0].get('invalid_reason') or 'not a valid measurement'}"
                    return {"error": why[:300]}
                score, ttft = config_search.score_points(res.get("points") or [], metric=s.get("score_metric", "tput_p50"))
                mins = res.get("sim_minutes") if self.dry else res.get("minutes")
                return {"score": score, "ttft": ttft, "cost_usd": float(mins) / 60 * self.price_h if mins else None}

            self.rec("phases", "phase_running", phase=self.current, summary=(
                f"config search ({key}): {len(knobs)} settings, up to ${budget:.2f}; refused: "
                + (", ".join(r["knob"] for r in refused) or "none")))
            out = config_search.Search(knobs, inc, measure, cost, budget, s,
                                       log=lambda p: self.rec("tune", "config_point", key=key, **p)).run()
        adopted = None
        for tag, pick in ((f"tuned-{key}", out["winner"]), (f"tuned-{key}-speed-only", out["speed_only"])):
            if pick and adopted is None:
                adopted = self.adopt_config(key, knobs, inc, pick, tag, pre_baseline=pre_baseline)
        won = config_search.changed((adopted or {}).get("cfg") or inc, inc)
        # what adopt_config refused (a winner can be confirmed by the search and still fail the gate)
        gate = "; ".join(f"the gate refused {r['settings']}: {r['reason']}"[:200] for r in self.read("tune")
                         if r.get("kind") == "config_rejected" and r.get("key") == key)
        if adopted:
            did = (f"adopted {won} (+{adopted['gain_pct']}% on short points; full measurement "
                   f"{adopted['delta_pct']:+.1f}%)" + (f"; {gate}" if gate else ""))
        else:
            did = f"kept the current settings ({gate or out['stop']})"
        summ = (f"config search ({key}): {did}; {len(out['points'])} points, ${out['spent_usd']:.2f} of "
                f"${out['budget_usd']:.2f}, noise {out['noise_pct']}%")
        sha = self.rec("tune", "config_search", key=key, knobs=[k.name for k in knobs], refused=refused,
                       incumbent=inc, winner=out["winner"], speed_only=out["speed_only"], stop=out["stop"],
                       noise_pct=out["noise_pct"], spent_usd=out["spent_usd"], budget_usd=out["budget_usd"],
                       points=len(out["points"]), dropped=out["dropped"], adopted=adopted, summary=summ)
        self.rec("decisions", "decision", summary=summ + (". Every lever is judged against this measurement."
                                                          if adopted else "."))
        self.kb_from_tune(key, out, adopted, refused, gate, sha)
        return self.read("tune")[-1]

    def adopt_config(self, key: str, knobs: list, inc: dict, pick: dict, tag: str, *, pre_baseline: bool = False) -> dict | None:
        """Commit the picked settings to the integration branch's arc_engine.json (lanes branch from it), measure them
        with the normal engine job and judge that against the current baseline: fidelity and accuracy (the gate a
        numerics setting needs; for the others a check of their declaration), the SLO, reliability and speed. Kept only
        when all pass and it is faster; otherwise the commit is reverted (history kept) and the baseline stays."""
        integ, _ = self.integration()
        f = integ / "arc_engine.json"
        cfg = json.loads(f.read_text()) if f.is_file() else {}
        diff = config_search.changed(pick["cfg"], inc)
        conf, env = config_search.overrides(knobs, diff)
        canonicalize = config_search.job_hook("canonicalize_engine_config")
        if canonicalize and conf:
            conf = canonicalize(conf)
        updated = {**cfg, **conf}
        if env:
            updated["env"] = {**(cfg.get("env") or {}), **env}
        if updated == cfg:
            return None
        f.write_text(json.dumps(updated, indent=1, sort_keys=True) + "\n")
        git = ["git", "-c", "user.name=arc", "-c", "user.email=arc@localhost"]
        # a revert leaves the file marked skip-worktree in a sparse checkout, and git then ignores our new content
        subprocess.run(["git", "update-index", "--no-skip-worktree", "arc_engine.json"], cwd=str(integ),
                       capture_output=True)  # no effect (an error) while the file is untracked
        subprocess.run(["git", "add", "--sparse", "arc_engine.json"], cwd=str(integ), check=True, capture_output=True)
        subprocess.run(git + ["commit", "-q", "-m", f"config search ({key}): {json.dumps(diff, sort_keys=True)}"],
                       cwd=str(integ), check=True, capture_output=True)
        if pre_baseline:
            commit = agents.head(integ)
            self.log(f"Stage A lean: committed tuned config {diff} ({commit[:8]}); single baseline engine_job will verify it")
            return {"cfg": pick["cfg"], "settings": diff, "gain_pct": pick["gain_pct"],
                    "delta_pct": pick["gain_pct"], "commit": commit, "tag": "engine"}
        commit = agents.head(integ)
        num = config_search.numerics_changed(knobs, pick["cfg"], inc)
        try:
            res = self.engine_job(integ, tag=tag, diagnostic=True)
            v = self.judge(res) if not res.get("error") else {"verdict": "failed", "reason": str(res["error"])[:400]}
            self.quality_alert(tag, v.get("alerts") or [], v["verdict"])
        except BaseException:  # never leave an unjudged setting in the integration branch
            subprocess.run(git + ["revert", "--no-edit", commit], cwd=str(integ), capture_output=True)
            raise
        perf = v.get("perf") or {}
        # the judge's own rejections all hold here: fidelity, accuracy, the SLO, reliability and speed
        ok = v["verdict"] == "confirmed" and (perf.get("delta_pct") or 0) > 0
        if not ok:
            subprocess.run(git + ["revert", "--no-edit", commit], cwd=str(integ), check=True, capture_output=True)
            self.rec("tune", "config_rejected", key=key, settings=diff, numerics=num, commit=commit,
                     verdict=v["verdict"], reason=v["reason"], summary=f"config search ({key}): {diff} not adopted: "
                                                                       f"{v['reason']}"[:300])
            return None
        self.rec("loop", "config_baseline", round=self.round_no, key=key, tag=tag, settings=diff, numerics=num, commit=commit,
                 verdict=v["verdict"], reason=v["reason"], result=res,
                 summary=f"tuned baseline ({key}): {diff}: {v['reason']}"[:300])
        self.record_points(res, role="ours", round_no=self.round_no, tag=tag)
        self.account(res, round_no=self.round_no, tag=tag)
        return {"cfg": pick["cfg"], "settings": diff, "numerics": num, "commit": commit,
                "gain_pct": pick["gain_pct"], "delta_pct": perf.get("delta_pct")}

    def kb_from_tune(self, key: str, out: dict, adopted: dict | None, refused: list[dict], gate: str,
                     sha: str) -> None:
        """A measurement finding per search: what each setting measured against the incumbent, the noise, the pick."""
        inc = [p["score"] for p in out["points"] if not p["changed"] and p["rung"] == 0 and p["score"]]
        base = sum(inc) / len(inc) if inc else None
        first = [{"settings": p["changed"], "gain_pct": round(100 * (p["score"] / base - 1), 2)}
                 for p in out["points"] if p["rung"] == 0 and p["changed"] and p["score"] and base]
        if not first:
            return
        sc = {k: v for k, v in self.kb_scope().items() if v}
        self.kb_write(kb.Finding(
            id=f"{self.rid}/config_search/{key}", kind="measurement", scope=sc,
            claim=(f"{self.spec.model} on {self.spec.hardware.count}x {self.spec.hardware.gpu} "
                   f"({self._workload_text()}): engine settings searched around {out['incumbent']}; "
                   + (f"adopted {adopted['settings']} (+{adopted['gain_pct']}% on short points, "
                      f"{adopted['delta_pct']:+.1f}% measured in full)" if adopted
                      else f"none adopted ({gate or out['stop']})")
                   + (f"; {gate}" if adopted and gate else "") + f"; noise {out['noise_pct']}%.")[:600],
            evidence=[{"kind": "ledger", "run": self.rid, "stream": "tune", "sha": sha}],
            date=time.strftime("%Y-%m-%d"), confidence="medium", measured_by=f"run {self.rid}, config search",
            topics=["config", "scheduling"],
            structured={"config_search": {"incumbent": out["incumbent"], "adopted": (adopted or {}).get("settings"),
                                          "noise_pct": out["noise_pct"], "screen": first, "refused": refused}}))

    # ---- the loop ---------------------------------------------------------------------------------------------
    def latest_rows(self) -> list[dict]:
        acc = [r for r in self.read("accounting") if r.get("kind") == "accounting"]
        return acc[-1]["rows"] if acc else []

    def latest_signals(self) -> dict:
        s = [r for r in self.read("accounting") if r.get("kind") == "signals"]
        return s[-1]["signals"] if s else {}

    def lever_states(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for r in self.read("levers"):
            name = r.get("lever") or r.get("id")   # older records name the lever "id"; a record with neither names no lever
            if name:
                out.setdefault(name, {}).update({k: v for k, v in r.items() if k not in ("t", "kind")})
        return out

    def set_lever(self, lever: str, status: str, **kw) -> None:
        """A lever's new status. Once the owner vetoes a lever only their steering (`request`) changes it again: a gate
        that finishes after the veto stays on the record in the gate stream and never reopens it, and integrate()
        never merges it. A merge is always recorded as it happened (the owner can't veto a lever being merged)."""
        if "request" not in kw and status != "merged" \
                and (self.lever_states().get(lever) or {}).get("status") in ("merged", "vetoed"):
            return
        self.rec("levers", "lever_status", lever=lever, status=status, **kw)
        self.write_levers()

    def write_levers(self) -> None:
        """runs/<id>/levers.json, in the same shape as the live run's (the board's Fig. 8 reads it)."""
        words = {"proposed": "hypothesis", "staffed": "in progress", "testing": "in progress", "confirmed": "confirmed",
                 "merged": "merged",
                 "rejected": "rejected", "neutral": "neutral", "failed": "failed", "parked": "parked",
                 "review_blocked": "confirmed; review blocks the merge", "vetoed": "vetoed by the owner"}
        out = [{"lever": k, "status": words.get(v.get("status"), v.get("status")), "owner": v.get("owner") or v.get("lane"),
                "evidence": v.get("evidence")} for k, v in self.lever_states().items()]
        (self.dir / "levers.json").write_text(json.dumps(out, indent=1))

    def rank_pure_physics(self, rows: list[dict], *, k: int = 3) -> list[dict]:
        """Pure-physics `rank()` (zero magic multipliers, dual p50/p90 headroom, orthogonal k=3 portfolio)."""
        from arc import rank_physics

        wr = self.workload_regime() or {}
        prefill_share = float(wr.get("prefill_share", 1.0 - wr.get("decode_share", 0.8)))
        decode_share = float(wr.get("decode_share", 1.0 - prefill_share))
        base = self.baseline() if hasattr(self, "baseline") else {}
        pts = [p for p in (base.get("points") or []) if p.get("valid") is not False]
        p50i = float(pts[0].get("p50_intvty") or 0.0) if pts else 0.0
        p90i = float(pts[0].get("p90_intvty") or 0.0) if pts else 0.0
        sig = self.latest_signals() or {}
        hit = float(sig.get("prefix_hit_rate") if sig.get("prefix_hit_rate") is not None else (
            (pts[0].get("cache_hit_rate") if pts else None) or 0.0
        ))
        sd = sig.get("server_stats_delta") or {}
        evict = int(sd.get("evictions") or 0)
        slabs = int(((sd.get("kv_slabs") or {}).get("capacity")) or 0)
        pref = (base.get("step") or {}).get("prefill") or {}
        pref_ms = float(pref.get("wall_ms") or 200.0)
        pref_tok = float(pref.get("tokens") or 3900.0)
        al_cur = float((pts[0].get("acceptance_length") if pts else None) or 1.0)
        al_ceil = float(getattr(self, "_al_ceiling", al_cur) or al_cur)
        ncu_sub = getattr(self, "_ncu_subphases", None) or {}
        tel = rank_physics.Telemetry(
            prefill_share=prefill_share,
            decode_share=decode_share,
            p50_intvty=p50i,
            p90_intvty=p90i,
            cache_hit_rate=hit,
            evictions=evict,
            kv_slabs=slabs,
            prefill_tok_per_ms=pref_tok / max(1e-6, pref_ms),
            prefill_chunk_ms=pref_ms,
            al_current=al_cur,
            al_ceiling=al_ceil,
            model_family=str((self.kb_scope() or {}).get("family") or "*"),
            ncu_subphases=ncu_sub,
            accounting_rows=rows,
        )
        states = self.lever_states()
        levers = [{"lever": name, **st} for name, st in states.items()]
        attempted = getattr(self, "_attempted_in_regime", set())
        scored = rank_physics.rank_levers(levers, tel, attempted_in_regime=attempted)
        return rank_physics.select_orthogonal_portfolio(scored, k=k)

    def rank(self, rows: list[dict]) -> list[dict]:
        """Estimate recoverable workload time, then apply scheduling preferences only to priority.

        A regime-independent lever addresses the mean *fraction* of its phase's step time above
        floor across decode regimes, not just the largest absolute gap in the slowest regime.
        """
        if os.environ.get("ARC_PURE_PHYSICS_RANK", "").strip().lower() in ("1", "true", "yes"):
            return self.rank_pure_physics(rows, k=max(1, int(getattr(self.spec.lanes, "max_concurrent", 3))))
        self.kb_check_chain()
        scope, have = self.kb_scope(), self.capabilities()
        sig = self.latest_signals()
        boost = {}
        hit_rate = sig.get("prefix_hit_rate")
        if (sig.get("kv") or {}).get("thrash_onset") is not None or (hit_rate is not None and hit_rate < 0.7):
            boost["sched"] = boost.get("sched", 1) * 1.5
        if ((sig.get("step_mix") or {}).get("mixed_steps_frac") or 0) > 0.3:
            boost["sched"] = boost.get("sched", 1) * 1.3
        imb = (sig.get("expert_imbalance") or {}).get("max_over_mean_per_layer") or []
        moe_boost = 1.3 if imb and max(imb) > 2.0 else 1.0
        tops = {r["regime"]: r for r in rows if r.get("total")}
        decode_tops = [r for name, r in tops.items() if name.startswith("decode")]
        wr = self.workload_regime() or {}
        shares = {int(c): v for c, v in (wr.get("shares") or {}).items()}
        prefill_share = wr.get("prefill_share", 1.0 - wr.get("decode_share", 0.8))
        decode_share = wr.get("decode_share", 1.0 - prefill_share)

        def fraction(row: dict) -> float:
            wall = (tops.get(row["regime"]) or row)["measured_ms"]
            return min(1.0, max(0.0, row["gap_ms"] / wall)) if wall > 0 else 0.0

        def opportunity(phase: str | None, regime: str | None) -> tuple[float, float | None]:
            if phase in ("decode", "step", "specdec"):
                candidates = [r for r in decode_tops if r.get("gap_ms") is not None]
            else:
                candidates = [r for r in rows if not r.get("total") and r.get("phase") == phase and phase]
            if regime:
                candidates = [r for r in candidates if r["regime"] == regime]
            if not candidates:
                return 0.08, None  # unmeasured opportunity, not a measured step gap
            if candidates[0]["regime"].startswith("prefill"):
                share = prefill_share
            elif not regime:
                share = decode_share
            else:
                # A lever targeting only one batch gets that point's share, split across regimes.
                match = re.match(r"decode b(\d+)", regime)
                near = min(shares, key=lambda c: abs(c - int(match.group(1)))) if shares and match else None
                share = (1.0 - shares[near] if near is not None else decode_share) / max(1, len(decode_tops))
            n = len(candidates)
            return (share * sum(map(fraction, candidates)) / n, sum(r["gap_ms"] for r in candidates) / n)

        out = []
        from arc.kb import registry
        enabled = [c for c in (self.capability_match()["enabled"] if self.read("capabilities") else [])]
        states = self.lever_states()
        for lever, st in states.items():
            if st.get("status") != "proposed":
                continue
            cov = registry.covered(lever, enabled)
            if cov:
                self.set_lever(lever, "parked", evidence=f"covered: the template engine already has "
                                                          f"{cov['capability']} on ({cov['origin']})")
                continue
            lane = st.get("lane") or "step"
            if not self.spec.lane_enabled(lane):
                self.set_lever(lever, "parked", evidence=f"lane {lane} is disabled in this run's spec" +
                               (" (quantization needs the owner's fidelity.lossy)" if lane == "quant" else ""))
                continue
            est = st.get("est_gain_pct")
            if isinstance(est, (int, float)) and est <= 0:
                self.set_lever(lever, "parked", evidence=f"zero estimated gain ({est}%): not staffed")
                continue
            regime = st.get("regime")
            available, gap_ms = opportunity(st.get("phase"), regime)
            if est is None:
                est = 20 if gap_ms is not None else 10
            raw_gain_pct = min(100.0, max(0.0, est)) * min(1.0, max(0.0, available))
            score = raw_gain_pct / 100
            score *= boost.get(lane, 1.0) * (moe_boost if "moe" in lever.lower() or "expert" in lever.lower() else 1.0)
            arch_weights = getattr(self, "_architect_lane_weights", None) or {}
            score *= float(arch_weights.get(lane, 1.0))
            prior, why = kb.lever_prior(lever, have, **scope)
            if not why and str(st.get("source") or "").startswith("invention:"):
                from arc import invent  # an invented lever the KB never measured: the inventions' track record
                prior, why = invent.track_prior()
            score *= prior
            if st.get("valley_followup") and st.get("base_commit"):
                score *= 4.0
            elif str(st.get("source") or "").startswith("architect"):
                score *= 2.0
            elif str(st.get("source") or "").startswith("seed catalog"):
                score *= 0.55
            if st.get("review_fix") and st.get("base_commit"):
                score *= 3.0
            item = {"lever": lever, "lane": lane, "phase": st.get("phase"), "regime": regime, "gap_ms": gap_ms,
                    "est_gain_pct": st.get("est_gain_pct"), "score": round(score, 5), "priority_score": round(score, 5),
                    "raw_gain_pct": raw_gain_pct, "expected_gain_pct": round(raw_gain_pct, 2),
                    "source": st.get("source"), "status": "proposed",
                    "kb_prior": prior, "kb": [{k: w.get(k) for k in ("id", "verdict", "condition", "date",
                                                                      "older", "skipped")} for w in why]}
            for opt_k in ("base_commit", "brief_note", "resume_agent", "review_fix", "playbook_id",
                          "allow_valley_dip", "valley_counter", "followup_lever", "followup_lane", "valley_followup"):
                if st.get(opt_k):
                    item[opt_k] = st[opt_k]
            out.append(item)
        return steering.distinct_levers(sorted(out, key=lambda x: -x["priority_score"]), states)

    def quant_text(self) -> str:
        """What the owner's fidelity.lossy means for an agent's brief (docs/quantization.md)."""
        if self.spec.fidelity.lossy:
            return ("The owner allows lossy numerics (fidelity.lossy): quantization levers go to lane quant and are "
                    "judged on the benchmark scores. Their KL is reported"
                    + (f", with an alert above the starting engine's + {self.spec.fidelity.lossy_kl_budget:g} for all of "
                       "them together" if self.spec.fidelity.lossy_kl_budget is not None else "")
                    + ". Every other lane stays lossless.")
        return "Lossy numerics are not allowed by the owner: a change that narrows weights or the KV cache is rejected."

    def start_agent(self, name: str, lane: str, wt: Path, branch: str, lever: dict, extra: dict | None = None,
                    port_reason: str | None = None) -> dict:
        rows = self.latest_rows()
        feas = self.result("feasibility") or {}
        ref = self.result("reference") or {}
        row = next((r for r in rows if r["phase"] == lever.get("phase") and (not lever.get("regime") or
                                                                           r["regime"] == lever.get("regime"))), {})
        kb_txt, kb_ids = self.kb_brief(lane)
        ctx = {"RID": self.rid, "MODEL": self.spec.model, "HW": f"{self.spec.hardware.count}x {self.spec.hardware.gpu}",
               "WORKLOAD": self._workload_text(), "REF": self.spec.reference, "KL": f"{self.spec.fidelity.threshold:g}",
               "ACC_EVAL": self.spec.fidelity.accuracy_eval, "ACC_N": self.gsm8k_n(),
               "ACC_TOL": self.spec.fidelity.accuracy_tol, "ACC_REF": (ref.get("accuracy") or {}).get("acc"),
               "RUNNER": (feas.get("resin") or {}).get("name") or "none yet (port lane)", "AGENT": name, "LANE": lane,
               "WT": str(wt), "BRANCH": branch, "LT": agents.LANE_TOOLS,
               "ITERS": self.spec.lanes.max_iterations,
               "LEVER": lever.get("lever"), "PHASE": lever.get("phase"), "REGIME": row.get("regime") or lever.get("regime"),
               "GAP": row.get("gap_ms"), "FLOOR": row.get("floor_ms"), "MEASURED": row.get("measured_ms"),
               "ACCOUNTING": self._table(rows), "CC": GPUS[self.spec.hardware.gpu]["cc"],
               "PORT_REASON": port_reason or "", "PORT_FIX": lever.get("port_fix") or "", "TASK": f"{name}",
               "CONFLICTS": (extra or {}).get("conflicts", ""),
               "KB": kb_txt, "WORKLOAD_REGIME": self._regime_text(), "CAPABILITIES": self._capability_text(),
               "QUANT": self.quant_text()}
        note_parts = [x for x in (lever.get("brief_note"),) if x]
        ref_dir = self.dir / "checkpoint_meta" / "reference_code"
        if ref_dir.is_dir():
            rfiles = sorted(str(p.relative_to(ref_dir)) for p in ref_dir.rglob("*.py"))
            if rfiles:
                shown = ", ".join(rfiles[:12]) + (f", +{len(rfiles) - 12} more" if len(rfiles) > 12 else "")
                note_parts.append(f"Authoritative reference engine source is staged read-only at `{ref_dir}` ({shown}).")
        brief = agents.render(lane, ctx) + self.steer.brief_section(  # the owner's direction so far, and how
            {"agent": name, "lane": lane, "lever": lever.get("lever"),  # more arrives while it works
             "round": getattr(self, "round_no", 0), "brief_note": "\n\n".join(note_parts) or None}, agents.LANE_TOOLS)
        # Read the base before the process can make its first commit.
        base_commit = lever.get("review_base") or agents.head(wt)
        from arc import rank_physics
        lane_budget = int(lever.get("budget_min") or rank_physics.lane_budget_minutes(
            lane, bundled_prereq=bool(lever.get("bundled_prereq"))
        ))
        try:
            rec = agents.start(self.rid, name, lane, brief, wt, mock=self.mock_agents,
                               budget_usd=lever.get("budget_usd") or self.meter.cap_for(name),
                               extra={**(extra or {}), **lever, "budget_min": lane_budget},
                               model=self.spec.lanes.agent_model,
                               model_socket=None if agents.active_backend() == "agy" else self.proxy_socket(name))
        except agents.SandboxUnavailable as e:  # fail closed: no lane runs unsandboxed
            raise Halt("sandbox", f"lanes refused: no working sandbox ({e})") from e
        self.rec("agents", "agent_start", **rec, branch=branch, base_commit=base_commit,
                 lever=lever.get("lever"), phase=lever.get("phase"),
                 regime=lever.get("regime"), round=getattr(self, "round_no", 0), kb=kb_ids)
        return rec

    def _capability_text(self) -> str:
        from arc.kb import registry
        return registry.text(self.capability_match()) if self.read("capabilities") else "(not matched yet)"

    def _regime_text(self) -> str:
        wr = self.workload_regime()
        if not wr:
            return "not measured yet"
        return (f"{wr['bound']}-bound: prefill is {100 * wr['prefill_share']:.0f}% of step time, decode "
                f"{100 * wr['decode_share']:.0f}% ({wr['basis']}; concurrency {wr['measured_conc']})")

    def _workload_text(self) -> str:
        return self.spec.workload.describe()

    @staticmethod
    def _table(rows: list[dict]) -> str:
        if not rows:
            return "(not measured yet)"
        out = ["| regime | phase | measured ms | floor ms | gap ms | at floor |", "|---|---|---|---|---|---|"]
        for r in rows:
            out.append(f"| {r['regime']} | {r['phase']} | {r['measured_ms']} | {r['floor_ms']} | {r['gap_ms']} | "
                       f"{'yes' if r['at_floor'] else 'no'} |")
        return "\n".join(out)

    def staff_and_gate(self, picks: list[dict], port_reason: str | None = None) -> list[dict]:
        """Start one agent per pick (own worktree off the integration head), serve their gate/kar requests until
        every agent has exited, and return the gate verdicts of this batch."""
        self.require_workload_regime(picks)
        self.guard()
        integ, _ = self.integration()
        base = agents.head(integ)
        started = []
        wave_start = len(self.read("gate"))
        history = self.read("agents")
        existing_agents = {r["agent"] for r in history if r.get("kind") in ("agent_start", "agent_done")}
        starts = {r["agent"]: r for r in history if r.get("kind") == "agent_start"}
        reserved = set()
        named = []
        for i, pk in enumerate(picks, 1):
            def resumable(name):
                start = starts.get(name)
                return (name not in reserved and start and start.get("lever") == pk.get("lever")
                        and start.get("lane") == pk["lane"] and start.get("base_commit") == base
                        and self.was_cut_off(name))

            name = pk.get("resume_agent")
            if not resumable(name):
                name = f"{pk['lane']}-r{self.round_no}-{i}"
                while name in reserved or (name in existing_agents and not resumable(name)):
                    i += 1
                    name = f"{pk['lane']}-r{self.round_no}-{i}"
            reserved.add(name)
            named.append((name, pk))
        for name, pk in self.steer.propose_lanes(self.round_no, named):  # `lane-<agent>`: the owner may veto or edit
            if pk.get("base_commit") and not pk.get("review_base"):
                pk = {**pk, "review_base": base}
            wt, branch = agents.lane_clone(self.rid, name, pk.get("base_commit") or base, sparse=self.sparse)
            if pk.get("base_commit") and not self._is_ancestor(base, pk["base_commit"]):
                m = agents.merge(wt, base)
                if m["ok"]:
                    self.log(f"{name}: merged integration {base[:10]} into continuation commit {pk['base_commit'][:10]}")
                else:
                    note = (f"Note: integration advanced to {base[:10]} after your starting commit "
                            f"{pk['base_commit'][:10]} (conflicts in {m.get('conflicts')}); merge/rebase onto "
                            f"{base[:10]} before gating so you do not regress merged wins.")
                    pk = {**pk, "brief_note": (str(pk.get("brief_note") or "") + " " + note).strip()}
            if name in existing_agents:
                if not self.resume_cut_off(name):
                    raise Halt("resume", f"{name} no longer qualifies for continuation")
                self.steer.acted(f"lane-{name}", f"{name} resumed")
                if pk["lane"] != "port":
                    self.set_lever(pk["lever"], "staffed", owner=name,
                                   evidence=f"round {self.round_no}: agent {name} resumed", resume_agent=None)
                started.append(name)
                continue
            rec = self.start_agent(name, pk["lane"], wt, branch, pk, port_reason=port_reason)
            self.steer.acted(f"lane-{name}", f"{name} started")
            if pk["lane"] != "port":
                self.set_lever(pk["lever"], "staffed", owner=name, evidence=f"round {self.round_no}: agent {name}")
            started.append(name)
        self.wait_agents(started, limit_s=(10 * 60 if self.mock_agents else 6 * 3600))
        self.guard()
        wave = self.read("gate")[wave_start:]
        requested = {(r["agent"], r["request"]) for r in wave
                     if r.get("kind") == "gate_requested" and r.get("agent") in started}
        return [r for r in wave if r.get("kind") == "gate_verdict" and (r.get("agent"), r.get("request")) in requested]

    def _api_cut_off(self, n: str, out: dict, budget_usd) -> tuple[int, float] | None:
        """(resumes so far, budget left) when the model API cut agent `n` off and it may resume; else None."""
        is_budget = "budget_exhausted" in str(out.get("result") or "")
        if not agents.api_limited(out) and not is_budget:
            return None
        tries = sum(1 for r in self.read("agents") if r.get("kind") == "agent_resumed" and r.get("agent") == n)
        cap = max(float(budget_usd or self.spec.lanes.max_agent_usd), self.meter.cap_for(n))
        spent = max(float(out.get("cost_usd") or 0), self.meter.spent(n))
        left = cap - spent
        min_left = 8.0 if is_budget else 0.5
        return (tries, left) if tries < agents.API_RESUMES and left > min_left else None

    def _resume_agent(self, n: str, r: dict, out: dict, tries: int, left: float) -> int:
        """Continue agent `n`'s session in its own clone, with a note and what is left of its budget. Its pid."""
        verdicts = [g for g in self.read("gate") if g.get("kind") == "gate_verdict" and g.get("agent") == n]
        last = (f"Your last gate's verdict: {verdicts[-1].get('verdict')}: {verdicts[-1].get('reason')}. "
                if verdicts else "")
        note = (f"The model API cut your session off ({str(out.get('result'))[:200]}). Nothing else changed: continue the "
                f"same task in the same clone, from where you stopped. {last}You have ${left:.2f} left of your budget.")
        rec = agents.start(self.rid, n, r["lane"], note, Path(r["worktree"]), mock=self.mock_agents, budget_usd=left,
                           extra={"lever": r.get("lever"), "resumed": tries + 1}, model=self.spec.lanes.agent_model,
                           model_socket=None if agents.active_backend() == "agy" else self.proxy_socket(n),
                           resume_session=agents.session_id(self.rid, n) or r.get("session"))
        self.rec("agents", "agent_resumed", agent=n, lane=r["lane"], attempt=tries + 1, pid=rec["pid"],
                 session=rec["session"], budget_usd=left, summary=f"{n} resumed (attempt {tries + 1}), ${left:.2f} left")
        return rec["pid"]

    def _api_pause(self, n: str, recs: dict, out: dict, paused: dict[str, float]) -> bool:
        """An agent the model API cut off (rate limit, overload) is not done: it waits (agents.API_BACKOFF_S), then the
        same session resumes in the same clone with what is left of its budget, at most agents.API_RESUMES times.
        True while it is paused or was just resumed."""
        may = self._api_cut_off(n, out, recs[n].get("budget_usd"))
        if may is None:
            return False
        tries, left = may
        if n not in paused:
            wait = 1.0 if self.mock_agents else agents.API_BACKOFF_S[tries]
            paused[n] = time.time() + wait
            self.rec("agents", "agent_paused", agent=n, lane=recs[n]["lane"], attempt=tries + 1, resume_in_s=wait,
                     cost_usd=out.get("cost_usd"), reason=str(out.get("result"))[:300],
                     summary=f"{n}: the model API cut it off ({str(out.get('result'))[:120]}); it resumes in {wait:.0f} s")
            return True
        if time.time() < paused[n]:
            return True
        del paused[n]
        recs[n] = {**recs[n], "pid": self._resume_agent(n, recs[n], out, tries, left)}
        return True

    def was_cut_off(self, name: str) -> bool:
        """Pure check: whether agent `name`'s last session ended due to an API cutoff and may still be resumed."""
        rows = [r for r in self.read("agents") if r.get("agent") == name]
        start = next((r for r in reversed(rows) if r.get("kind") == "agent_start"), None)
        if not rows or not start or rows[-1].get("kind") != "agent_done":
            return False
        return self._api_cut_off(name, rows[-1], start.get("budget_usd")) is not None

    def resume_cut_off(self, name: str) -> bool:
        """At a run's resume: an agent of this name whose last session the model API cut off continues that session
        (not a new agent under its name). True when it did."""
        rows = [r for r in self.read("agents") if r.get("agent") == name]
        start = next((r for r in reversed(rows) if r.get("kind") == "agent_start"), None)
        if not rows or not start or rows[-1].get("kind") != "agent_done":
            return False
        may = self._api_cut_off(name, rows[-1], start.get("budget_usd"))
        if may is None:
            return False
        self._resume_agent(name, start, rows[-1], *may)
        return True

    def wait_agents(self, names: list[str], limit_s: float) -> None:
        t0 = time.time()
        recs, done = {}, set()
        for r in self.read("agents"):  # its latest start; a resume moves its pid; done only after its last (re)start
            if r.get("agent") not in names:
                continue
            if r.get("kind") == "agent_start":
                recs[r["agent"]] = dict(r)
                done.discard(r["agent"])
            elif r.get("kind") == "agent_resumed" and r["agent"] in recs:
                recs[r["agent"]]["pid"] = r["pid"]
                done.discard(r["agent"])
            elif r.get("kind") == "agent_done":
                done.add(r["agent"])
        try:
            self._wait(names, recs, done, t0, limit_s)
        except Halt:
            for n in names:
                if n not in done and agents.alive(recs[n]["pid"]):
                    agents.stop(recs[n]["pid"])
            raise

    def _wait(self, names: list[str], recs: dict, done: set, t0: float, limit_s: float) -> None:
        held0 = self.steer.paused_s  # time the owner holds the run paused does not count against the agents
        paused: dict[str, float] = {}  # agent -> when it resumes (the model API cut it off)
        while True:
            self.serve_requests()
            live = [n for n in names if n not in done and agents.alive(recs[n]["pid"])]
            over = time.time() - t0 - (self.steer.paused_s - held0) > limit_s  # past its time: never resumed
            for n in names:
                if n not in done and n not in live:
                    out = agents.outcome(self.rid, n)
                    if not over and self._api_pause(n, recs, out, paused):
                        live.append(n)  # paused, or resumed just now: not done
                        continue
                    self.rec("agents", "agent_done", agent=n, lane=recs[n]["lane"], **out)
                    done.add(n)
                    self._close_unjudged(n, recs[n], out)
            if not live:
                self.serve_requests()
                while self.gate_threads or self.lane_jobs:  # drain concurrent gates & cancelled GPU jobs cleanly
                    time.sleep(self.poll)
                    self.serve_requests()
                if self._gate_halt is not None:
                    h, self._gate_halt = self._gate_halt, None
                    raise h
                return
            self.check()
            if time.time() - t0 - (self.steer.paused_s - held0) > limit_s:
                for n in live:
                    agents.stop(recs[n]["pid"])
                self.log(f"agents over their time limit, stopped: {live}")
            time.sleep(self.poll)

    @staticmethod
    def _quota_reset_seconds(text: str) -> int | None:
        """Detect 429 / RESOURCE_EXHAUSTED / Gemini API quota exhaustion and parse reset wait seconds."""
        low = (text or "").lower()
        if not any(k in low for k in (
            "resource_exhausted", "individual quota reached", "code 429", "error 429",
            "exceeded your current quota", "quota exceeded", "billing details",
        )):
            return None
        m = re.search(r"(?:resets?|retry)\s+in\s+(?:(\d+)\s*h)?\s*(?:(\d+)\s*m)?\s*(?:(\d+(?:\.\d+)?)\s*s)?", low)
        if m and any(m.groups()):
            secs = int(m.group(1) or 0) * 3600 + int(m.group(2) or 0) * 60 + int(float(m.group(3) or 0))
            if secs > 0:
                return max(60, min(5400, secs + 30))
        return 900

    def _record_quota_alert(self, wait_s: int, why: str, detail: str = "") -> None:
        """Persist a visible quota alert sentinel + ledger alert so operators know immediately when credits finish."""
        info = {
            "t": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "rid": self.rid,
            "wait_s": int(wait_s),
            "why": why,
            "detail": (detail or "")[:600],
        }
        try:
            (self.dir / "QUOTA_ALERT.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        except OSError:
            pass
        self.rec("alerts", "quota_exhausted", scope="quota", level="critical", app=None,
                 title="Model API quota / credits exhausted",
                 summary=f"Quota exhausted ({why}, backoff {wait_s}s): {(detail or '')[:240]}")

    def _sleep_quota_backoff(self, wait_s: int, why: str) -> None:
        """Sleep through a transient API/CLI quota window while honoring stop/pause checks."""
        until = max(getattr(self, "_quota_backoff_until", 0.0), time.time() + wait_s)
        self._quota_backoff_until = until
        rem = int(max(0.0, until - time.time()))
        if rem <= 0:
            return
        self._record_quota_alert(rem, why)
        self.log(f"quota backoff ({why}): sleeping {rem}s until quota reset")
        while time.time() < until:
            self.check()
            time.sleep(min(10.0, max(1.0, until - time.time())))

    def _has_quota_failed_levers(self) -> bool:
        return any(
            st.get("status") == "failed"
            and self._quota_reset_seconds(str(st.get("evidence") or "")) is not None
            for st in self.lever_states().values()
        )

    def _close_unjudged(self, agent: str, rec: dict, out: dict) -> None:
        lever = rec.get("lever")
        st = self.lever_states().get(lever or "", {})
        if rec["lane"] in ("winner", "port") or not lever:
            return
        g_recs = self.read("gate")
        judged_g = {r["request"] for r in g_recs if r.get("kind") == "gate_verdict"}
        pending_levers = {r.get("lever") for r in g_recs if r.get("kind") == "gate_requested" and r["request"] not in judged_g}
        if lever in pending_levers:
            return  # gate is still running asynchronously; its verdict will close the lever
        if st.get("status") in ("staffed", "testing"):
            err_txt = str(out.get("result") or "")
            stderr_p = self.dir / "agents" / agent / "stderr.log"
            if not err_txt and stderr_p.is_file():
                err_txt = stderr_p.read_text(errors="replace")[-500:]
            wait_s = self._quota_reset_seconds(err_txt) if out.get("subtype") == "error" else None
            if wait_s is not None:
                self._quota_backoff_until = max(getattr(self, "_quota_backoff_until", 0.0), time.time() + wait_s)
                self._record_quota_alert(wait_s, f"agent {agent}", err_txt)
                self.set_lever(lever, "proposed", owner=agent,
                               evidence=f"transient 429 quota exhaustion ({wait_s}s backoff); returned to proposed")
                return
            self.set_lever(lever, "failed", owner=agent,
                           evidence=f"agent ended without a gated change ({out.get('subtype')}): "
                                    f"{(out.get('result') or '')[:300]}")

    def _max_parallel_gates(self) -> int:
        """Up to min(max_concurrent, operator_gpu_cap // run_gpus) concurrent gates on live runs."""
        if self.dry or self.mock_agents:
            return 1
        cap = max(1, int(gpu_lease.cap()))
        per = max(1, int(self.spec.hardware.count))
        mc_env = os.environ.get("ARC_MAX_CONCURRENT", "").strip()
        mc = max(1, int(mc_env)) if mc_env.isdigit() else int(self.spec.lanes.max_concurrent)
        return max(1, min(mc, cap // per))

    def _reap_gates(self) -> None:
        for rq, th in list(self.gate_threads.items()):
            if not th.is_alive():
                del self.gate_threads[rq]
        if self._gate_halt is not None and not self.gate_threads:
            h, self._gate_halt = self._gate_halt, None
            raise h

    def _drain_gates(self) -> None:
        while self.gate_threads:
            time.sleep(self.poll)
            self.serve_requests()
        if self._gate_halt is not None:
            h, self._gate_halt = self._gate_halt, None
            raise h

    def _run_gate_bg(self, req: dict) -> None:
        try:
            self.run_gate(req)
        except Halt as h:
            if self._gate_halt is None:
                self._gate_halt = h
        except Exception as e:  # noqa: BLE001
            why = f"concurrent gate {req['request']} failed unexpectedly: {type(e).__name__}: {e}"[:500]
            self.log(why)
            # A failure after publication must not replace a completed, signed verdict.
            if not any(r.get("kind") == "gate_verdict" and r.get("request") == req["request"] for r in self.read("gate")):
                self._fail_request(req, why)

    def _fail_request(self, req: dict, reason: str) -> None:
        fields = {k: req.get(k) for k in ("request", "agent", "lane", "lever", "branch", "commit")}
        self.rec("gate", "gate_verdict", **fields, verdict="failed", reason=reason, blocked=[reason])
        lever = req.get("lever")
        if lever and req.get("lane") != "port" and self.lever_states().get(lever, {}).get("status") not in ("merged", "vetoed"):
            self.set_lever(lever, "failed", owner=req.get("agent"), evidence=reason)

    def serve_requests(self) -> None:
        """Check the ledger, read the agents' spools, record operator acceptances, then run queued negative-control,
        kar, and gate requests — executing independent GPU gates concurrently up to operator GPU capacity."""
        self.guard()
        self.alert_spend()
        self.ingest_spools()
        recorded = review.record_acceptances(self.rid)  # only the orchestrator records an operator's acceptance
        if recorded:
            with self._ledger_lock:
                self.anchor.note("acceptance")
        for a in recorded:
            self.log(f"acceptance {'recorded' if a['ok'] else 'refused'}: {a.get('request')}/{a.get('finding')}")
        self.serve_jobs()
        self.serve_kar()
        self._reap_gates()
        for stream, run in (("negctl", self.run_negctl), ("kar", self.run_kar)):
            recs = self.read(stream)
            judged = {r["request"] for r in recs if r.get("kind") == f"{stream}_verdict"}
            for r in recs:
                if r.get("kind") == f"{stream}_requested" and r["request"] not in judged \
                        and r["request"] not in self.kar_runs:
                    run(r)
                    judged.add(r["request"])
        from arc import lean_gates
        g_recs = self.read("gate")
        verdicts_by_req = {r["request"]: r for r in g_recs if r.get("kind") == "gate_verdict" and r.get("request")}
        judged_g = set(verdicts_by_req)
        max_par = self._max_parallel_gates()
        free_limit = lean_gates.tier0_free_retries_limit()
        attempts: dict[str, set[str]] = {}
        free_tier0: dict[str, int] = {}
        for r in g_recs:
            if r.get("kind") != "gate_requested":
                continue
            rq = r["request"]
            ag = r["agent"]
            prior_v = verdicts_by_req.get(rq)
            if prior_v is not None and lean_gates.is_tier0_local_failure(prior_v) and free_tier0.get(ag, 0) < free_limit:
                free_tier0[ag] = free_tier0.get(ag, 0) + 1
                continue
            seen = attempts.setdefault(ag, set())
            seen.add(rq)  # include completed and running charged attempts, even after a restart
            if rq in judged_g or rq in self.gate_threads:
                continue
            if len(seen) > self.spec.lanes.max_iterations:
                self._fail_request(r, "max_iterations reached")
                judged_g.add(rq)
                continue
            if (self.lever_states().get(r.get("lever")) or {}).get("status") == "vetoed":
                self.rec("gate", "gate_verdict", request=rq, agent=r["agent"], lane=r.get("lane"),
                         lever=r.get("lever"), branch=r.get("branch"), commit=r.get("commit"),
                         verdict="vetoed", reason="the owner vetoed this lever before its gate ran; the "
                                                  "commit stays on its branch")
                judged_g.add(rq)
                continue
            if max_par <= 1:
                stored = self.run_gate(r)
                judged_g.add(rq)
                if stored and lean_gates.is_tier0_local_failure(stored) and free_tier0.get(ag, 0) < free_limit:
                    seen.discard(rq)
                    free_tier0[ag] = free_tier0.get(ag, 0) + 1
            elif len(self.gate_threads) < max_par and self._gate_halt is None:
                th = threading.Thread(target=self._run_gate_bg, args=(r,), name=f"gate-{rq}", daemon=True)
                self.gate_threads[rq] = th
                th.start()
                self.log(f"launched concurrent gate {rq} ({len(self.gate_threads)}/{max_par} parallel H200 gate slots)")
            else:
                break

    # ---- the agents' spools: the only way an agent's request reaches the ledger ---------------------------------
    def ingest_spools(self) -> None:
        """Validate every agent's new spool lines into the ledger. An agent can write only its own spool (the sandbox),
        so the spool's directory names the agent; every field is checked, a gate or control names a commit that must be
        on the agent's branch (fetched into the main repository), and a bad line is refused on the record."""
        root = self.dir / "spool"
        if not root.is_dir():
            return
        starts = {r["agent"]: r for r in self.read("agents") if r.get("kind") == "agent_start"}
        done: dict[str, int] = {}
        for r in self.read("spool"):
            if r.get("kind") in ("spool_ingested", "spool_refused"):
                done[r["agent"]] = max(done.get(r["agent"], 0), int(r["seq"]))
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            f = d / "requests.jsonl"
            if not f.is_file():
                continue
            parts = f.read_text(errors="replace").split("\n")
            lines = [ln for ln in parts[:-1] if ln.strip()]  # the last part is "" or a line still being written
            for seq in range(done.get(d.name, 0) + 1, len(lines) + 1):
                self._ingest(d.name, starts.get(d.name), seq, lines[seq - 1])

    def _ingest(self, agent: str, start: dict | None, seq: int, line: str) -> None:
        try:
            item = json.loads(line)
        except ValueError:
            item = None
        cmd = item.get("cmd") if isinstance(item, dict) else None
        request = f"{SPOOL_PREFIX[cmd]}-{agent}-{seq}" if cmd in SPOOL_PREFIX else None
        try:
            recs = self._validate(agent, start, seq, item, request)
        except SpoolRefused as e:
            self.rec("spool", "spool_refused", agent=agent, seq=seq, request=request, why=str(e)[:400],
                     summary=f"refused {agent}'s request #{seq}: {e}"[:300])
            return
        for stream, kind, kw in recs:
            self.rec(stream, kind, **kw, via="spool")
        self.rec("spool", "spool_ingested", agent=agent, seq=seq, cmd=cmd, request=request)

    def _validate(self, agent: str, start: dict | None, seq: int, item, request: str | None) -> list[tuple]:
        def need(ok: bool, why: str) -> None:
            if not ok:
                raise SpoolRefused(why)

        def text(v, n: int, optional: bool = False) -> bool:
            return (optional and v is None) or (isinstance(v, str) and len(v) <= n)

        need(start is not None and start.get("lane") not in ("review",), "not an agent of this run with a lane")
        need(isinstance(item, dict) and isinstance(item.get("args"), dict), "not a request object")
        need(item.get("seq") == seq, f"sequence number {item.get('seq')!r} is not this line's ({seq})")
        cmd, args = item.get("cmd"), item["args"]
        need(cmd in ("gate", "kar", "negctl", "propose", "done", "job", "cancel", "seen"), f"unknown request {cmd!r}")
        clone, branch = Path(start["worktree"]), start.get("branch")

        def commit_on_branch() -> str:
            c = args.get("commit")
            need(isinstance(c, str) and re.fullmatch(r"[0-9a-f]{40}", c or "") is not None, "commit must be a full sha")
            need(start.get("git_config_sha") and agents.git_config_sha(clone) == start["git_config_sha"],
                 "the clone's .git/config is not the one the orchestrator wrote")
            with self._git_lock:
                fetched = agents.fetch(clone, branch, c)
            need(fetched, f"{c[:12]} is not on {branch}")
            return c

        if cmd == "gate":
            from arc import lean_gates
            g_recs = self.read("gate")
            attempts = {r["request"] for r in g_recs if r.get("kind") == "gate_requested" and r.get("agent") == agent}
            if request in attempts:
                return []  # crash after the append but before spool_ingested
            charged, _ = lean_gates.charged_gate_attempts(g_recs, agent)
            need(charged < self.spec.lanes.max_iterations, "max_iterations reached")
            need(text(args.get("lever"), 600) and text(args.get("note"), 2000, optional=True), "lever or note invalid")
            c = commit_on_branch()
            lever = start.get("lever") if start.get("lane") not in ("port", "winner") and start.get("lever") \
                else args["lever"]
            return [("gate", "gate_requested", dict(request=request, agent=agent, lane=start["lane"], lever=lever,
                                                    change=args["lever"], worktree=str(clone), branch=branch,
                                                    commit=c, note=args.get("note")))]
        if cmd == "negctl":
            need(text(args.get("test"), 300) and text(args.get("plant"), 300), "test or plant invalid")
            need(not str(args["plant"]).startswith("/") and ".." not in Path(args["plant"]).parts, "plant path")
            c = commit_on_branch()
            return [("negctl", "negctl_requested", dict(request=request, agent=agent, commit=c, test=args["test"],
                                                        plant=args["plant"]))]
        if cmd == "kar":
            need(text(args.get("task"), 300) and args.get("cmd") in ("init", "run", "gap", "profile", "eval"),
                 "task or kar command invalid")
            task = (clone / args["task"]).resolve()
            need(clone.resolve() in task.parents and (task / "task.toml").is_file(), "no task.toml inside the clone")
            minutes = args.get("minutes")
            need(isinstance(minutes, int) and 1 <= minutes <= JOB_MIN["kar"], "minutes out of range")
            c = commit_on_branch()
            return [("kar", "kar_requested", dict(request=request, agent=agent, task=str(task), cmd=args["cmd"],
                                                  minutes=minutes, commit=c))]
        if cmd == "job":
            return self._validate_job(agent, request, args, need, commit_on_branch)
        if cmd == "seen":  # the lane tool showed the agent the owner's direction (arc/steering.py): proof of delivery
            ids = args.get("nudges")
            given = {n["id"] for n in steering.nudges(self.rid)}
            need(isinstance(ids, list) and 0 < len(ids) <= 50 and all(i in given for i in ids),
                 "seen: a list of direction ids the owner gave")
            return [("agents", "nudge_seen", dict(agent=agent, nudges=ids,
                                                  summary=f"{agent} was shown the owner's direction {', '.join(ids)}"))]
        if cmd == "cancel":
            r = args.get("request")
            need(isinstance(r, str) and r.startswith(f"j-{agent}-"),
                 "cancel: an agent can cancel only its own job requests (j-<agent>-<n>)")
            need(any(x.get("kind") == "job_requested" and x.get("request") == r for x in self.read("jobs")),
                 f"cancel: no job {str(r)[:80]}")
            return [("jobs", "job_cancel_requested", dict(request=r, agent=agent))]
        if cmd == "propose":
            items = args.get("items")
            need(isinstance(items, list) and len(items) <= 50, "items must be a list of at most 50 levers")
            states = self.lever_states()
            known, out = set(states), []
            for it in items:
                need(isinstance(it, dict) and isinstance(it.get("lever"), str) and it.get("lane") in LEVER_LANES
                     and (it.get("phase") is None or isinstance(it.get("phase"), str))
                     and text(it.get("playbook_id"), 200, optional=True)
                     and (it.get("regime") is None or isinstance(it.get("regime"), str))
                     and (it.get("evidence") is None or isinstance(it.get("evidence"), str))
                     and (it.get("est_gain_pct") is None or isinstance(it.get("est_gain_pct"), (int, float)))
                     and isinstance(it.get("provides") or [], list)
                     and all(isinstance(x, str) for x in it.get("provides") or []), f"lever {str(it)[:80]} invalid")
                lv = it["lever"].strip()[:600]
                if lv and lv not in known:
                    known.add(lv)
                    ph = it["phase"].strip()[:100] if isinstance(it.get("phase"), str) else None
                    rg = it["regime"].strip()[:100] if isinstance(it.get("regime"), str) else None
                    ev = it["evidence"].strip()[:4000] if isinstance(it.get("evidence"), str) else None
                    out.append(("levers", "lever_proposed", dict(
                        lever=lv, lane=it["lane"], phase=ph, regime=rg, playbook_id=it.get("playbook_id"),
                        est_gain_pct=it.get("est_gain_pct"), evidence=ev,
                        provides=[x.strip()[:80] for x in (it.get("provides") or [])[:5]],
                        status="proposed", source=agent)))
            unique = steering.distinct_levers([kw for _, _, kw in out], states, incoming=True)
            return [("levers", "lever_proposed", kw) for kw in unique]
        need(text(args.get("summary"), 4000), "summary invalid")
        return [("agents", "agent_report", dict(agent=agent, lane=start["lane"], summary=args["summary"]))]

    def _validate_job(self, agent: str, request: str, args: dict, need, commit_on_branch) -> list[tuple]:
        """A GPU job request (docs/gpu_jobs.md): its fields, the agent's GPU-job money (max_usd is reserved from
        here to the verdict), and a snapshot of its inputs into a folder of the orchestrator's own."""
        try:
            job = gpu_jobs.validate(args, gpu_type=self.spec.hardware.gpu, gpu_count=self.spec.hardware.count,
                                    max_job_usd=self.spec.lanes.max_job_usd)
        except gpu_jobs.Invalid as e:
            raise SpoolRefused(str(e)) from e
        spent, held = self.job_spend(agent)
        cap = self.spec.lanes.max_job_usd
        need(spent + held + job["max_usd"] <= cap + 1e-9,
             f"over_budget: ${spent:.2f} spent and ${held:.2f} reserved of this agent's ${cap:g} GPU-job budget; "
             f"${job['max_usd']:g} more does not fit")
        commit = commit_on_branch() if job["inputs_from"] == "commit" else None
        d = self.dir / "jobs" / request
        gpu_jobs.keep_aside(d)
        try:
            man = (gpu_jobs.snapshot_commit(ROOT, commit, job["inputs"], d / "inputs") if commit else
                   gpu_jobs.snapshot_spool(agents.spool_dir(self.rid, agent) / "inputs", job["inputs"], d / "inputs"))
        except gpu_jobs.Invalid as e:
            raise SpoolRefused(str(e)) from e
        (d / "manifest.json").write_text(json.dumps(man))
        return [("jobs", "job_requested", dict(
            request=request, agent=agent, job=job, commit=commit, request_sha256=gpu_jobs.request_sha256(args),
            inputs_sha256=gpu_jobs.inputs_sha256(man), inputs={"files": len(man), "bytes": sum(m["bytes"] for m in man)}))]

    # ---- lane GPU jobs (docs/gpu_jobs.md) -------------------------------------------------------------------------
    def usd_per_s(self, gpus: int) -> float:
        return GPUS[self.spec.hardware.gpu]["usd_per_h"] * gpus / 3600

    @staticmethod
    def _yielded_usd(recs: list[dict], request: str, interrupted: bool = True) -> float:
        """What a job's earlier attempts cost (yielded, or cut off by an orchestrator restart). interrupted=False: the
        yielded ones only, what the job's own max_usd pays for; a restart's cut-off attempt is charged to the run (at
        its whole box lifetime, reconcile_jobs), not to the job that runs again."""
        kinds = ("job_yielded", "job_interrupted") if interrupted else ("job_yielded",)
        return sum(float(r.get("usd") or 0) for r in recs if r.get("kind") in kinds and r.get("request") == request)

    @staticmethod
    def _attempts_done(recs: list[dict], request: str) -> set[int]:
        return {int(r.get("attempt") or 0) for r in recs
                if r.get("kind") in ("job_yielded", "job_interrupted") and r.get("request") == request}

    def reconcile_jobs(self) -> None:
        """Once per orchestrator process, before any job starts: an attempt that was launched (its params.json exists)
        by an earlier process and never judged or accounted is charged its whole box lifetime (an upper bound of
        what it can have cost), and the run's orphaned Modal sandboxes are stopped. The job is then queued again with
        what is left of its max_usd."""
        recs = self.read("jobs")
        final = {r["request"] for r in recs if r.get("kind") == "job_verdict"}
        cut = 0
        for r in recs:
            if r.get("kind") != "job_requested" or r["request"] in final:
                continue
            try:
                prm = json.loads((self.dir / "jobs" / r["request"] / "params.json").read_text())
            except (OSError, ValueError):
                continue
            a = int(prm.get("attempt") or 1)
            if a in self._attempts_done(recs, r["request"]):
                continue
            n = r["job"]["gpu"]["count"]
            d = self.dir / "jobs" / r["request"]
            leased = (d / "driver.log").exists() or (d / "started").exists()  # its driver ran: a box may have run
            secs = float(prm.get("lifetime_s") or 0) if leased else 0.0
            self.rec("jobs", "job_interrupted", request=r["request"], agent=r["agent"], attempt=a,
                     seconds=round(secs, 1), usd=round(secs * self.usd_per_s(n), 4), simulated=self.dry, leased=leased,
                     summary=f"{r['request']} attempt {a} was cut off by an orchestrator restart; " + (
                         f"charged its whole box lifetime ({secs:.0f} s), an upper bound, and queued again" if leased else
                         "it was still waiting for GPUs (no driver ran), so nothing is charged; queued again"))
            if self.dry:
                self.rec("jobs", "job_done", job="lane", tag=r["request"], mock=True,
                         sim_minutes=round(secs / 60 * n / self.spec.hardware.count, 4))
            cut += 1
        if cut and not self.dry:
            subprocess.run([PY, "-m", "infra.launcher.gpu_job", "--stop-orphans", self.rid], cwd=str(CODE),
                           capture_output=True, text=True, timeout=300)

    def job_spend(self, agent: str) -> tuple[float, float]:
        """(spent, reserved) on GPU jobs by one agent: what its jobs cost, and what is held for its unjudged jobs
        (their max_usd, less what yielded attempts already spent)."""
        recs = self.read("jobs")
        done = {r["request"]: float(r.get("usd") or 0) for r in recs
                if r.get("kind") == "job_verdict" and r.get("agent") == agent}
        open_ = [r for r in recs if r.get("kind") == "job_requested" and r.get("agent") == agent
                 and r["request"] not in done]
        used = sum(self._yielded_usd(recs, r["request"]) for r in open_)
        return sum(done.values()) + used, sum(float(r["job"]["max_usd"]) for r in open_) - used

    def serve_jobs(self, start: bool = True) -> None:
        """Record starts, judge finished jobs, cancel what was cancelled or whose agent has ended, and start queued
        jobs (first come, first served) while the parallel limit, the run's GPUs and its money allow. start=False
        (the run is paused): only the jobs already running are seen through."""
        if not self._serve_jobs_lock.acquire(blocking=threading.current_thread() is threading.main_thread()):
            return
        try:
            self._serve_jobs_inner(start=start)
        finally:
            self._serve_jobs_lock.release()

    def _serve_jobs_inner(self, start: bool = True) -> None:
        if not self.lane_jobs and not any(r.get("kind") == "job_requested" for r in self.read("jobs")):
            return
        if not getattr(self, "_jobs_reconciled", False):
            self._jobs_reconciled = True
            self.reconcile_jobs()
        recs = self.read("jobs")
        cancels = {r["request"] for r in recs if r.get("kind") == "job_cancel_requested"}
        ended = {r["agent"] for r in self.read("agents") if r.get("kind") == "agent_done"}
        for rq, run in list(self.lane_jobs.items()):
            if rq in cancels:
                run.cancel("cancelled")
            elif run.req["agent"] in ended:
                run.cancel("its agent ended")
            if run.up and not run.start_recorded:  # one per attempt: a run again after a yield writes its own
                self.rec("jobs", "job_started", request=rq, agent=run.req["agent"], attempt=run.attempt)
                run.start_recorded = True
            if not run.is_alive():
                del self.lane_jobs[rq]
                self.finish_job(run)
        if not start:
            return
        recs = self.read("jobs")
        final = {r["request"] for r in recs if r.get("kind") == "job_verdict"}
        st = gpu_jobs.settings()
        busy = sum(j.req["job"]["gpu"]["count"] for j in self.lane_jobs.values())
        for r in recs:
            rq = r.get("request")
            if r.get("kind") != "job_requested" or rq in final or rq in self.lane_jobs:
                continue
            if rq in cancels or r["agent"] in ended:
                self.job_verdict(r, "cancelled", reason="cancelled before it ran" if rq in cancels
                                 else "its agent ended before it ran")
                continue
            n = r["job"]["gpu"]["count"]
            if len(self.lane_jobs) >= int(st["job_parallel"]) or busy + n > self.spec.hardware.count:
                break
            if not self.dry and not GPUS[self.spec.hardware.gpu]["modal"] and not gpu_jobs.custom_gpu_job_module():
                self.job_verdict(r, "failed", reason=f"{self.spec.hardware.gpu} has no execution backend here")
                continue
            # its own max_usd less its yielded tries; run 143750's reference check was charged two restarts' cut-off
            # attempts at their whole box lifetimes ($1.46 + $0.29 of its $1.75) and refused with $0 left (2026-12-04)
            have = r["job"]["max_usd"] - self._yielded_usd(recs, rq, interrupted=False)
            left = self.spec.budget_usd - self.spent() - sum(j.req["job"]["max_usd"] for j in self.lane_jobs.values())
            if have > left and self.lane_jobs:
                break  # the running jobs' reservations come back when they end
            try:
                life, cmd_s = gpu_jobs.limits({**r["job"], "max_usd": have}, self.usd_per_s(n), left)
            except gpu_jobs.OverBudget as e:
                self.job_verdict(r, "over_budget", reason=str(e))
                continue
            self.start_job(r, life, cmd_s, st)
            busy += n

    def start_job(self, r: dict, life: int, cmd_s: int, st: dict) -> None:
        rq, agent, job = r["request"], r["agent"], r["job"]
        n = job["gpu"]["count"]
        d = self.dir / "jobs" / rq
        res_dir = self.dir / "results" / agent / rq
        gpu_jobs.keep_aside(res_dir)  # an earlier attempt's (a yielded run)
        (res_dir / "live").mkdir(parents=True)
        for f in ("cancel", "started", "result.json", "result.apps.jsonl", "outputs.tar", "stdout.txt", "stderr.txt", "box"):
            gpu_jobs.keep_aside(d / f)
        if not (d / "inputs.tar").exists():
            gpu_jobs.pack(d / "inputs", d / "inputs.tar")
        attempt = 1 + len(self._attempts_done(self.read("jobs"), rq))
        gpu_jobs.keep_aside(d / "params.json")
        custom_gpu = None if self.dry else gpu_jobs.custom_gpu_job_module()
        params = {"backend": "custom" if custom_gpu else ("local" if self.dry else "modal"), "app": app_name(self.rid, "job"),
                  "tags": {"arc_run": self.rid, "arc_request": rq, "arc_attempt": str(attempt)}, "attempt": attempt,
                  "image": st["images"][job["image"]],
                  "gpu": f"{GPUS[self.spec.hardware.gpu].get('modal') or self.spec.hardware.gpu}:{n}",
                  "gpus": n, "lifetime_s": life, "command_s": cmd_s, "grace_s": gpu_jobs.GRACE_S,
                  "inputs_tar": str(d / "inputs.tar"), "workdir": job["workdir"], "command": job["command"],
                  "env": job["env"], "outputs": job["outputs"], "progress": job["progress"],
                  "cache_volume": gpu_jobs.cache_volume(self.rid, agent) if job["cache"] and not self.dry and not custom_gpu else None,
                  "store_volume": gpu_jobs.STORE_VOLUME if job.get("store") and not self.dry and not custom_gpu else None,
                  "store_dir": str(self.dir / "kloop" / "store") if job.get("store") else None,
                  "live_dir": str(res_dir / "live"), "job_dir": str(d),
                  "max_output_bytes": int(st["job_output_mb"]) << 20, "max_output_files": int(st["job_output_files"])}
        (d / "params.json").write_text(json.dumps(params, indent=1))
        argv = [PY, "-m", "infra.launcher.gpu_job", "--params", str(d / "params.json"), "--out", str(d / "result.json")]
        run = gpu_jobs.JobRun(r, argv, d, lease=not self.dry, label=f"run-{self.rid}-{rq}",
                              should_stop=self.stop_requested,
                              should_yield=lambda: not self.lane_priority() and self.run_class() != "launch"
                              and bool(should_yield()),
                              promoted=self.lane_priority, poll_s=0.05 if self.dry else 1.0,
                              priority=self.run_class())  # a launch-class run's agent jobs queue at launch class too
        run.limits = (life, cmd_s)
        run.params = params
        run.attempt = attempt
        run.start_recorded = False
        self.lane_jobs[rq] = run
        run.start()
        self.log(f"GPU job {rq} ({agent}) started: {job['name']}, {n}x {job['gpu']['type']}, command limit {cmd_s} s")

    def finish_job(self, run: gpu_jobs.JobRun) -> None:
        r, d = run.req, run.dir
        rq, agent, job = r["request"], r["agent"], r["job"]
        n = job["gpu"]["count"]
        try:
            res = json.loads((d / "result.json").read_text())
        except (OSError, ValueError):
            res = {"error": run.error or f"the driver wrote no result (exit {run.rc}); see "
                                         f"runs/{self.rid}/jobs/{rq}/driver.log"}
        if run.error and not res.get("error"):
            res["error"] = run.error
        seconds = float(res.get("box_seconds") or ((run.t_end or time.time()) - run.t_lease if run.t_lease else 0))
        usd = seconds * self.usd_per_s(n)
        if self.dry:
            self.rec("jobs", "job_done", job="lane", tag=rq, mock=True,
                     sim_minutes=round(seconds / 60 * n / self.spec.hardware.count, 4))
        if run.cancel_why == "yield":
            self.rec("jobs", "job_yielded", request=rq, agent=agent, attempt=run.attempt, seconds=round(seconds, 1),
                     usd=round(usd, 4),
                     summary=f"{rq} yielded its GPUs to a higher-priority caller; it runs again from the start")
            return
        why, rc = res.get("why"), res.get("rc")
        if run.cancel_why or why == "cancelled":
            status, reason = "cancelled", run.cancel_why or "cancelled"
        elif str(run.error or "").startswith("stopped while waiting for GPUs"):  # it never ran: not a failure of its code
            status, reason = "cancelled", run.error  # (run 1204-013634: counted as a refused reference after a stop)
        elif res.get("error"):
            status, reason = "failed", str(res["error"])[:500]
        elif why == "timeout":
            status, reason = "timeout", f"the command passed its limit of {run.limits[1]} s"
        else:
            status, reason = ("ok", None) if rc == 0 else ("failed", f"exit {rc}")
        res_dir = self.dir / "results" / agent / rq
        gpu_jobs.keep_aside(res_dir / "outputs")
        st = gpu_jobs.settings()
        outs, notes = gpu_jobs.unpack_outputs(d / "outputs.tar", res_dir / "outputs", int(st["job_output_mb"]) << 20,
                                              int(st["job_output_files"]))
        (res_dir / "outputs.json").write_text(json.dumps(outs))
        tails = {}
        for name in ("stdout.txt", "stderr.txt"):
            data = gpu_jobs.tail_bytes(d / name)
            (res_dir / name).write_bytes(data)
            tails[name] = hashlib.sha256(data).hexdigest()
        self.job_verdict(r, status, reason=reason, rc=rc, seconds=seconds,
                         usd=usd + self._yielded_usd(self.read("jobs"), rq), gpu=res.get("gpu") or [], outputs=outs,
                         outputs_note=notes, stdout_sha256=tails["stdout.txt"], stderr_sha256=tails["stderr.txt"],
                         cache_volume=run.params.get("cache_volume"))

    def job_verdict(self, r: dict, status: str, reason: str | None = None, **kw) -> dict:
        """The signed verdict (HMAC and Ed25519; docs/gpu_jobs.md "The result"), also written as result.json."""
        rq, agent = r["request"], r["agent"]
        res_dir = self.dir / "results" / agent / rq
        res_dir.mkdir(parents=True, exist_ok=True)
        outs = kw.get("outputs") or []
        fields = dict(request=rq, agent=agent, status=status, reason=reason, rc=kw.get("rc"),
                      seconds=round(float(kw.get("seconds") or 0), 3), usd=round(float(kw.get("usd") or 0), 4),
                      simulated=self.dry, gpu=kw.get("gpu") or [], outputs=outs[:200], outputs_count=len(outs),
                      outputs_bytes=sum(o["bytes"] for o in outs), outputs_sha256=gpu_jobs.inputs_sha256(outs),
                      outputs_note=kw.get("outputs_note") or [], stdout_sha256=kw.get("stdout_sha256"),
                      stderr_sha256=kw.get("stderr_sha256"), request_sha256=r.get("request_sha256"),
                      inputs_sha256=r.get("inputs_sha256"), results=str(res_dir.relative_to(ROOT)),
                      app=app_name(self.rid, "job"), cache_volume=kw.get("cache_volume"))
        fields["sig"] = gpu_jobs.sign({"kind": "job_verdict", **fields})
        _, body = self.signed_record("jobs", "job_verdict", **fields)
        (res_dir / "result.json").write_text(json.dumps(body, indent=1))
        if fields["gpu"] and not any(x.get("kind") == "gpu_info" for x in self.read("jobs")):
            info = {"gpu": fields["gpu"], "request": rq}
            self.signed_record("jobs", "gpu_info", **info, sig=gpu_jobs.sign({"kind": "gpu_info", **info}))
        self.log(f"GPU job {rq} ({agent}): {status}" + (f" ({reason})" if reason else "") +
                 f", {fields['seconds']:.0f} s, ${fields['usd']:.2f}")
        return body

    def _judge_gate_accuracy(self, req: dict, wt: Path, res: dict, phase: str | None) -> tuple[dict, dict]:
        """Only an otherwise clean, borderline GSM8K failure can buy a second measurement."""
        from copy import copy

        from arc.accuracy import needs_escalation

        f = getattr(self.spec, "fidelity", None)
        target = getattr(f, "accuracy_escalate_n", None)
        lane = req.get("lane")
        if not target or f.accuracy_eval != "gsm8k":
            return self.judge(res, phase, lane), res

        ref = self.result("reference") or {}
        primary = ref.get("accuracy") or {}

        def judge_with(candidate: dict, score: dict) -> dict:
            # Gates run concurrently: scope the reference to this call, never patch
            # the run's phase record or the shared orchestrator's result method.
            view = copy(self)
            view.result = lambda name: {**ref, "accuracy": score} if name == "reference" else self.result(name)
            return view.judge(candidate, phase, lane)

        first = primary
        n = (res.get("accuracy") or {}).get("n")
        if (n and n == f.gsm8k_n() and n < target == primary.get("n")
                and len(primary.get("correct") or []) == target):
            # GSM8K subsets are deterministic prefixes, never extrapolate a score.
            rows = primary["correct"][:n]
            first = {**primary, "n": n, "correct": rows, "acc": sum(rows) / n}
        v = judge_with(res, first)
        acc = v.get("accuracy") or {}
        checks = acc.get("checks") or {}
        perf = v.get("perf") or {}
        if (v["verdict"] != "rejected" or not needs_escalation(checks.get("gsm8k") or {}, target,
                                                              f.accuracy_escalate_min_p)
                or any(not check["pass"] for check in checks.get("evals", []))
                or v.get("blocked") != [acc.get("why")] or v.get("broken") or (v.get("slo") or {}).get("broken")
                or not (v.get("reliability") or {}).get("pass") or perf.get("ttft_regression")
                or perf.get("delta_pct", 0) <= -3):
            return v, res

        full = next((score for score in (primary, ref.get("accuracy_full"), ref.get("full_accuracy"))
                     if score and score.get("n") == target), None)
        if not full or full.get("acc") is None or broken_output({"accuracy": full}, None):
            self.log(f"{req['request']}: no valid GSM8K reference at n={target}; keeping the first rejection")
            return v, res

        tag = f"{req['request']}-accuracy-{target}"
        params = {"accuracy_only": True, "accuracy_n": target, "ref_accuracy": full,
                  "oracle_file": ref.get("oracle_file"), "resin_src": str(wt), "job_suffix": tag,
                  "conc": [], "profile": False, "diagnostic": False, "layout": steering.deployed_plan(self.rid)}
        if self.spec.setting:
            params["setting"] = self.spec.setting
        second = self.job("resin", params, tag)
        score = second.get("accuracy") or {}
        problems = broken_output(second, {**ref, "accuracy": full})
        reliability = failures.reliability(second)
        if not reliability["pass"]:
            problems.append(reliability["reason"])
        if second.get("error") or score.get("n") != target or problems:
            why = second.get("error") or "; ".join(problems) or f"expected {target} answers, got {score.get('n')}"
            v = {**v, "reason": f"GSM8K stage 2 invalid: {why}"}
            stage2 = {**score, "pass": False, "why": v["reason"]}
        else:
            # Keep the first job's performance, fidelity, and every other eval.
            res = {**res, "accuracy": score}
            v = judge_with(res, full)
            stage2 = v["accuracy"]
        v.update(escalated=True, accuracy_stage1={k: x for k, x in acc.items() if k != "correct"},
                 accuracy_stage2={k: x for k, x in stage2.items() if k != "correct"})
        return v, res

    def run_gate(self, req: dict) -> dict:
        def baseline_id() -> tuple[str | None, str | None]:
            base = self.baseline()
            commit = (base.get("engine_commit") or base.get("commit")
                      or ((base.get("code") or {}).get("engine") or {}).get("commit"))
            tag = base.get("tag") or base.get("job_tag")
            if not commit or not tag:
                # Integration and tuning records can carry identity outside the result.
                last = next((r for r in reversed(self.read("loop"))
                             if r.get("kind") in ("integration", "config_baseline", "layout_baseline")
                             and r.get("result")), {})
                if last.get("result") == base:
                    commit, tag = last.get("commit") or commit, last.get("tag") or tag
            return commit, tag

        base_commit, base_tag = baseline_id()
        st = self.lever_states().get(req["lever"], {})
        playbook_id = req.get("playbook_id") or st.get("playbook_id")
        prev = next((g for g in reversed(self.read("gate")) if g.get("kind") == "gate_verdict"
                     and g.get("lane") == req.get("lane") and g.get("commit") == req["commit"]
                     and (base_commit or base_tag)
                     and (g.get("baseline_commit"), g.get("baseline_tag")) == (base_commit, base_tag)), None)
        # A newer rejection, invalid signature or incomplete load supersedes any earlier pass.
        if prev and (prev.get("verdict") not in ("confirmed", "neutral") or prev.get("blocked")
                     or not signing.verify(prev) or not self._complete_load(prev)):
            prev = None
        self.rec("gate", "gate_started", request=req["request"], agent=req["agent"])
        if req.get("lane") != "port":
            self.set_lever(req["lever"], "testing", owner=req["agent"], evidence=f"gate {req['request']}")
        ran, switch = "not recorded", None  # what the engine reports it ran, and the settings it ran with
        if prev:
            self.log(f"reusing already-passing gate verdict {prev['request']} for commit {req['commit'][:8]}")
            wt, ran, switch = None, prev.get("ran", ran), prev.get("switch")
            v = {k: prev[k] for k in ("verdict", "rule", "fidelity", "accuracy", "points", "step_c1_ms", "review",
                                      "perf", "slo", "reliability", "alerts", "broken", "blocked", "band_info",
                                      "escalated", "accuracy_stage1", "accuracy_stage2") if k in prev}
            v["reason"] = f"reused {prev['request']}: {prev.get('reason', '')}"
        else:
            try:  # measure the exact commit; the lane's clone may move on
                with self._git_lock:
                    wt, _ = agents.worktree(self.rid, f"gate-{req['request']}", req["commit"], sparse=self.sparse)
            except Exception as e:  # noqa: BLE001
                wt, v = None, {"verdict": "failed", "reason": f"no checkout of {req['commit'][:12]}: {e}"[:400]}
        if wt is not None:
            try:
                switch = engine_settings(wt)
                res = None
                if (
                    not self.dry
                    and req.get("lane") != "port"
                    and base_commit
                    and os.environ.get("ARC_TIER0_NEGCTL", "1").strip().lower() in ("1", "true", "yes")
                ):
                    from arc import lean_gates
                    diff_out = subprocess.run(
                        ["git", "-C", str(wt), "diff", "--name-only", f"{base_commit}..{req['commit']}"],
                        capture_output=True, text=True, check=False,
                    )
                    if diff_out.returncode == 0:
                        changed = [ln.strip() for ln in diff_out.stdout.splitlines() if ln.strip()]
                        req_nc, ok_nc, why_nc = lean_gates.preflight_negctl_patch(changed)
                        if req_nc and not ok_nc:
                            self.log(f"Tier-0 negctl preflight blocked {req['request']}: {why_nc}")
                            res = {"error": why_nc, "tier0_local_failure": True}
                saved_p = self.dir / "jobs" / req["request"] / "result.json"
                if res is None and not self.dry and saved_p.is_file():
                    try:
                        cand_res = json.loads(saved_p.read_text())
                        eng_commit = ((cand_res.get("code") or {}).get("engine") or {}).get("commit")
                        if eng_commit == req["commit"] and self._complete_load(cand_res):
                            res = cand_res
                            self.log(f"reusing completed gate result for {req['request']} ({req['commit'][:10]})")
                    except (OSError, ValueError, TypeError, AttributeError):
                        res = None
                if res is None:
                    res = self.engine_job(wt, tag=req["request"], diagnostic=False)
                ran = res.get("attention_used") or "not recorded"  # the engine's own report, copied as it is
                if res.get("error"):
                    v = {"verdict": "failed", "reason": str(res["error"])[:500]}
                    if res.get("tier0_local_failure") or res.get("failure_kind") == "tier0_failed":
                        v["tier0_local_failure"] = True
                else:
                    base_commit, base_tag = baseline_id()
                    v, res = self._judge_gate_accuracy(req, wt, res, st.get("phase"))
                self.quality_alert(req["request"], v.get("alerts") or [], v["verdict"])
                if not res.get("error"):
                    self.record_points(res, role="candidate", round_no=getattr(self, "round_no", 0),
                                       tag=req["request"])
                    v = self.kloop.judge(req, res, v)  # a kernel-loop task: held to its own measured gain as well
                    # Non-monotonic valley-crossing: stage major structural unlocks instead of greedy rejection
                    if v.get("verdict") == "rejected" and req.get("lane") != "port":
                        from arc import architect
                        vu = architect.evaluate_valley_unlock(
                            baseline_result=self.baseline(),
                            candidate_result=res,
                            judge_verdict=v,
                            lever_meta=st,
                        )
                        if vu and vu.get("valley_unlock"):
                            raw_why = v.get("reason") or ""
                            v["verdict"] = "valley_staged"
                            v["valley"] = vu
                            v["reason"] = f"VALLEY_STAGED ({vu['unlock_kind']}): {vu['unlock_summary']} [raw: {raw_why}]"[:600]
                            fu = vu["followup"]
                            uk = str(vu["unlock_kind"])
                            prev_depth = int(st.get("valley_depth") or 0)
                            # Deduplicate: park any older open valley_followup levers for the same unlock_kind
                            # so only the latest best commit stays queued and doesn't crowd out other triggers.
                            for old_lv, old_st in self.lever_states().items():
                                if (old_st.get("status") == "proposed"
                                        and old_st.get("source") == f"architect:valley:{uk}"):
                                    self.set_lever(
                                        old_lv, "parked",
                                        evidence=f"superseded by newer staged commit {req['commit'][:10]} ({uk})",
                                    )
                            if prev_depth < 2:
                                known_lvs = {r.get("lever") for r in self.read("levers")}
                                fu_name = fu["lever"]
                                if fu_name in known_lvs:
                                    fu_name = f"{fu_name} (off {req['commit'][:8]})"
                                self.rec(
                                    "levers",
                                    "lever_proposed",
                                    lever=fu_name,
                                    lane=fu["lane"],
                                    phase=fu["phase"],
                                    regime=None,
                                    est_gain_pct=fu["est_gain_pct"],
                                    base_commit=req["commit"],
                                    valley_followup=True,
                                    valley_depth=prev_depth + 1,
                                    brief_note=fu["brief_note"],
                                    evidence=vu["unlock_summary"],
                                    status="proposed",
                                    source=f"architect:valley:{uk}",
                                )
                                self.rec(
                                    "decisions",
                                    "decision",
                                    summary=f"Valley-crossing staged {req['commit'][:10]} ({uk}, depth={prev_depth + 1}/2) and queued paired Step B '{fu_name[:80]}' on top of it.",
                                )
                                self.log(f"valley_staged: {req['request']} ({uk}, depth={prev_depth + 1}/2) -> queued {fu['lane']} follow-up off {req['commit'][:10]}")
                            else:
                                self.rec(
                                    "decisions",
                                    "decision",
                                    summary=f"Valley-crossing depth cap (2/2) reached for {uk} at {req['commit'][:10]}: escalating back to Chief Architect for deeper root-cause redesign instead of repeating Step B.",
                                )
                                self.log(f"valley_staged: {req['request']} ({uk}) hit depth cap 2/2 -> escalating to Chief Architect")
            except Halt:
                raise
            except Exception as e:  # noqa: BLE001
                v = {"verdict": "failed", "reason": f"{type(e).__name__}: {e}"[:500]}
            finally:
                with self._git_lock:
                    agents.remove_worktree(wt)
        if not v.get("review") and (v["verdict"] == "confirmed" or (req.get("lane") == "port" and v["verdict"] == "neutral")):
            v["review"] = self.review_candidate(req)  # only a change that would merge costs a review
        self.guard()
        from arc import lean_gates
        if v.get("verdict") == "failed" and lean_gates.is_tier0_local_failure(v):
            _, prior_free = lean_gates.charged_gate_attempts(
                self.read("gate"), req["agent"], exclude_request=req["request"]
            )
            v = lean_gates.annotate_tier0_retry(
                v, prior_free_used=prior_free, max_iterations=self.spec.lanes.max_iterations
            )
        # pass, the run, model and GPU, the engine's report of what ran and the settings: what a capability proof reads
        sha, stored = self.signed_record("gate", "gate_verdict", request=req["request"], agent=req["agent"],
                                         lane=req.get("lane"), lever=req["lever"], change=req.get("change"),
                                         playbook_id=playbook_id, baseline_commit=base_commit, baseline_tag=base_tag,
                                         branch=req.get("branch"), commit=req["commit"], **v,
                                         **{"pass": v["verdict"] == "confirmed"}, **self.proof_fields(), ran=ran,
                                         switch=switch)
        with self._ledger_lock:
            self.anchor.commit()
        if req.get("lane") != "port":
            self.kb_from_gate(req, v, sha)
            st = review.status(self.rid, stored)
            blocked = v["verdict"] == "confirmed" and not st["clear"]
            self.set_lever(req["lever"], "review_blocked" if blocked else v["verdict"], owner=req["agent"],
                           evidence=self._blocked_text(st) if blocked else v.get("reason"),
                           branch=req.get("branch"), commit=req["commit"])
        return stored

    # ---- independent review (lessons #9, rubric #17) --------------------------------------------------------------
    def candidate_base(self, req: dict) -> str:
        """The commit the candidate's lane branched from (its diff is base..commit).
        Port lanes always diff against integration so WIP continuations include every new port file."""
        if req.get("lane") == "port" or str(req.get("agent") or "").startswith("port-"):
            return agents.head(self.integration()[0])
        start = next((r for r in reversed(self.read("agents")) if r.get("kind") == "agent_start"
                      and r.get("agent") == req["agent"]), {})
        return start.get("base_commit") or agents.head(self.integration()[0])

    def review_candidate(self, req: dict) -> dict:
        """A fresh reviewer reads the candidate's diff against its base with the rubric, and nothing else the author
        wrote (no lever text, gate note or messages). Read-only tools, started from an empty directory with user
        settings only; the checkout is reached through --add-dir, so nothing committed loads as instructions. Any
        failure records a failed (blocking) review instead of stopping the run."""
        try:
            return self._review(req)
        except Halt:
            raise
        except Exception as e:  # noqa: BLE001 - fail closed: a review that could not run blocks the merge
            return {"reviewer": None, **review.failed(f"the review could not run: {type(e).__name__}: {e}"[:400])}

    def _review(self, req: dict) -> dict:
        base = self.candidate_base(req)
        text, files = review.diff(ROOT, base, req["commit"])
        hits = review.touches_kv_or_graphs(text, files)
        name = f"review-{req['request']}"
        # Crash-resume: reuse a finished review on the exact same base & request if orchestrator died right after it
        prior_start = next((r for r in reversed(self.read("agents"))
                            if r.get("kind") == "agent_start" and r.get("agent") == name), None)
        if not self.mock_agents and prior_start and prior_start.get("base_commit") == base:
            prev_out = agents.outcome(self.rid, name)
            prev_txt = agents.result_text(self.rid, name)
            if prev_out.get("subtype") == "success" and prev_txt:
                verdict = review.parse(prev_txt)
                if verdict.get("ok"):
                    self.log(f"reusing completed review {name} (findings={len(verdict.get('findings') or [])})")
                    return {"reviewer": name, "base": base, "files": len(files), "kv_graph_hits": hits,
                            "cost_usd": prev_out.get("cost_usd"), **verdict,
                            "touches_kv_or_graphs": verdict["touches_kv_or_graphs"] or bool(hits)}
        with self._git_lock:
            wt, _ = agents.worktree(self.rid, name, req["commit"], sparse=self.sparse)
        try:
            cwd = self.dir / "agents" / name / "cwd"  # empty: no CLAUDE.md, no .claude/ from the candidate
            cwd.mkdir(parents=True, exist_ok=True)
            cut = len(text) > review.DIFF_LIMIT
            brief = agents.render("review", {
                "RID": self.rid, "WT": str(wt), "BASE": base[:12], "COMMIT": req["commit"][:12], "NFILES": len(files),
                "TRUNCATED": "; truncated here, read the rest in the checkout" if cut else "",
                "DIFF": text[:review.DIFF_LIMIT], "RUBRIC": review.RUBRIC.read_text()}, common=False)
            for attempt in range(2):
                rname = name if attempt == 0 else f"{name}-retry{attempt}"
                rcwd = cwd if attempt == 0 else (self.dir / "agents" / rname / "cwd")
                rcwd.mkdir(parents=True, exist_ok=True)
                rec = agents.start(self.rid, rname, "review", brief, rcwd, mock=self.mock_agents,
                                   budget_usd=self.spec.lanes.max_agent_usd, extra={"diff": text[:20_000]},
                                   model=self.spec.lanes.agent_model, read_only=True, add_dir=wt,
                                   model_socket=None if agents.active_backend() == "agy" else self.proxy_socket(rname))
                self.rec("agents", "agent_start", **rec, branch=None, base_commit=base, lever=None, reviews=req["request"],
                         round=getattr(self, "round_no", 0))
                t0, limit = time.time(), (5 * 60 if self.mock_agents else 45 * 60)
                try:
                    while agents.alive(rec["pid"]) and time.time() - t0 < limit:
                        self.check()
                        time.sleep(self.poll)
                finally:
                    if agents.alive(rec["pid"]):
                        agents.stop(rec["pid"])
                out = agents.outcome(self.rid, rname)
                self.rec("agents", "agent_done", agent=rname, lane="review", **out)
                err_txt = str(out.get("result") or "")
                stderr_p = self.dir / "agents" / rname / "stderr.log"
                if not err_txt and stderr_p.is_file():
                    err_txt = stderr_p.read_text(errors="replace")[-500:]
                wait_s = self._quota_reset_seconds(err_txt) if out.get("subtype") == "error" else None
                if wait_s is not None and attempt == 0:
                    self._sleep_quota_backoff(wait_s, f"review {rname}")
                    continue
                verdict = review.parse(agents.result_text(self.rid, rname))
                return {"reviewer": rname, "base": base, "files": len(files), "kv_graph_hits": hits,
                        "cost_usd": out.get("cost_usd"), **verdict,
                        "touches_kv_or_graphs": verdict["touches_kv_or_graphs"] or bool(hits)}
            return {"reviewer": name, **review.failed("review failed after quota retry")}
        finally:
            with self._git_lock:
                agents.remove_worktree(wt)

    def run_negctl(self, req: dict) -> dict:
        """A negative control on the candidate's commit, sandboxed: the test passes as committed and fails with the
        plant, which must change non-test code of the change."""
        self.rec("negctl", "negctl_started", request=req["request"], agent=req["agent"])
        try:
            _, files = review.diff(ROOT, self.candidate_base(req), req["commit"])
            res = review.run_negative_control(self.rid, req["request"], req["commit"], req["test"], req["plant"],
                                              files, sparse=self.sparse, git_lock=self._git_lock)
        except Exception as e:  # noqa: BLE001 - a broken control is a failed control, recorded
            res = {"commit": req["commit"], "passed": False, "why": f"{type(e).__name__}: {e}"[:400]}
        self.rec("negctl", "negctl_verdict", request=req["request"], agent=req["agent"], **res,
                 summary=f"negative control {req['request']}: {'passed' if res.get('passed') else 'failed'}: "
                         f"{res.get('why')}")
        return res

    @staticmethod
    def _blocked_text(st: dict) -> str:
        parts = [f"{f['id']} (rule {f.get('rule')}): {f.get('issue')}" for f in st["blocking"]]
        if st["negative_control"] in ("missing", "failed"):
            parts.append(f"negative control {st['negative_control']} (the change touches the KV cache or graphs)")
        return ("review blocks the merge: " + "; ".join(parts))[:600]

    def cleared(self) -> list[dict]:
        """Gate verdicts of confirmed or review-blocked levers that may merge now (an owner accepted the findings, a
        negative control passed after the gate, or a prior integration was aborted/refused before finishing)."""
        states = self.lever_states()
        latest = {}
        for g in self.read("gate"):
            lever = g.get("lever")
            if (g.get("kind") == "gate_verdict" and states.get(lever, {}).get("status") in ("review_blocked", "confirmed")
                    and self._on_integration(g.get("commit"))):
                latest[lever] = g
        # Never cherry-pick an earlier, faster gate over a superseding review fix.
        return [g for g in latest.values() if g.get("verdict") == "confirmed" and review.status(self.rid, g)["clear"]]

    def accepted_practical(self) -> dict | None:
        """The last accepted engine's practical fidelity against the reference: its own measurement, else the
        `fidelity_accepted` record measured for it on the same oracle."""
        p = ((self.baseline().get("fidelity") or {}).get("practical"))
        if p:
            return p
        recs = [r for r in self.read("loop") if r.get("kind") == "fidelity_accepted"]
        return recs[-1]["practical"] if recs else None

    def ensure_accepted_fidelity(self) -> None:
        """Measure (once) the accepted engine's fidelity on the current estimator, and report it: the honest 'how close
        to the reference' number. Uses saved per-row scores when they exist for this oracle, else a fidelity-only job."""
        if self.dry or self.accepted_practical():
            return
        import sys as _s
        _s.path.insert(0, str(ROOT / "infra" / "launcher"))
        import fidelity
        oracle_dir = str(ROOT / Path((self.result("reference") or {}).get("oracle_file", "x/oracle.json")).parent)
        rows = self.dir / "jobs" / "accepted-fidelity" / "fidelity_rows"
        src = "saved per-row scores of the accepted engine on this oracle"
        if not rows.exists():
            integ, _ = self.integration()
            res = self.job("resin", {"oracle_file": (self.result("reference") or {}).get("oracle_file"),
                                     "conc": [], "profile": False, "diagnostic": False, "skip_accuracy": True,
                                     "resin_src": str(integ), "job_suffix": "accepted"}, "accepted-fidelity")
            prac = (res.get("fidelity") or {}).get("practical")
            src = "a fidelity-only job on the integration head"
        else:
            prac = fidelity.practical_from_dirs(oracle_dir, str(rows))
            note = rows.parent / "SOURCE"
            if note.exists():
                src = note.read_text().strip()
        if prac:
            self.rec("loop", "fidelity_accepted", practical=prac, source=src,
                     summary=f"accepted engine vs the reference: top-K KL {((prac.get('short') or {}).get('kl_topk_mean'))}"
                             f" on short rows, top-1 {((prac.get('short') or {}).get('top1_agree'))}; "
                             f"{len(prac.get('excluded') or [])} rows the model fails on in both engines excluded")
            self.rec("decisions", "decision", summary=(
                "Baseline fidelity against the reference (top-K KL, the primary estimator): "
                f"{prac.get('short')}; long rows {prac.get('long')}; excluded (model fails on them in both engines): "
                f"{[e['row'] for e in prac.get('excluded') or []]}. Information, with an alert when a candidate "
                "regresses against the last accepted engine; the benchmark scores decide (docs/fidelity_gate.md)."))

    def _is_ancestor(self, ancestor: str | None, descendant: str | None) -> bool:
        if not ancestor or not descendant:
            return False
        return subprocess.run(
            ["git", "merge-base", "--is-ancestor", str(ancestor), str(descendant)],
            cwd=str(ROOT), capture_output=True,
        ).returncode == 0

    def _on_integration(self, commit: str | None) -> bool:
        if not commit:
            return False
        try:
            integ, _ = self.integration()
            head = agents.head(integ)
        except Exception:  # noqa: BLE001
            return False
        if self._is_ancestor(head, commit):
            return True
        # A verified abort restores the base tree by adding revert commits. Such a head is
        # not an ancestor of the original candidate, but its exact base is still current.
        abort = next((r for r in reversed(self.read("loop")) if r.get("kind") == "integration_aborted"
                      and r.get("head") == head and r.get("restored_tree")), None)
        return bool(abort and self._is_ancestor(abort.get("base"), commit)
                    and agents.tree(integ) == abort["restored_tree"])

    def _review_findings_text(self, lever: str) -> str:
        gates = [r for r in self.read("gate")
                 if r.get("kind") == "gate_verdict" and r.get("lever") == lever and r.get("review")]
        if not gates:
            return ""
        findings = [f for f in (gates[-1].get("review") or {}).get("findings") or []
                    if f.get("severity") == "blocking"]
        if not findings:
            return ""
        parts = [f"{f.get('id')} ({f.get('file')}:{f.get('line')}): {f.get('issue')} Fix: {f.get('fix')}"
                 for f in findings]
        return " | ".join(parts)[:1200]

    def rejudge(self) -> None:
        """Gates judged under an older rule (or prior to the TTFT noise floor) are judged again from their stored
        measurement (no GPU). Never overwrites already-merged or vetoed levers."""
        import sys as _s
        _s.path.insert(0, str(ROOT / "infra" / "launcher"))
        import fidelity
        oracle_dir = str(ROOT / Path((self.result("reference") or {}).get("oracle_file", "x/oracle.json")).parent)
        g = self.read("gate")
        latest: dict[str, dict] = {}
        latest_by_lever: dict[str, str] = {}
        for r in g:
            if r.get("kind") == "gate_verdict":
                latest[r["request"]] = r
                if r.get("lever") and r.get("lane") != "integration":
                    latest_by_lever[r["lever"]] = r["request"]
        states = self.lever_states()
        for req, v in latest.items():
            if v.get("lane") == "integration":
                continue
            cur_st = states.get(v.get("lever") or "", {})
            if cur_st.get("status") in ("merged", "vetoed"):
                continue
            old_rule = v.get("rule") != RULE
            perf = v.get("perf") or {}
            base_has_invalid = any(
                isinstance(p, dict) and p.get("valid") is False
                for p in (self.baseline().get("points") or [])
            )
            ttft_retry = (
                not old_rule
                and latest_by_lever.get(v.get("lever") or "") == req
                and v.get("verdict") == "rejected"
                and perf.get("ttft_regression") is True
                and (perf.get("ttft_noise_floor_s") is None or base_has_invalid)
                and not v.get("broken")
                and not v.get("blocked")
                and ((perf.get("delta_pct") or 0) >= 3.0 or (perf.get("ttft_gain_pct") or 0) >= 5.0)
                and self._on_integration(v.get("commit"))
            )
            if not old_rule and not ttft_retry:
                continue
            d = self.dir / "jobs" / req
            if not (d / "result.json").exists():
                continue
            res = json.loads((d / "result.json").read_text())
            if (d / "fidelity_rows").exists():
                res.setdefault("fidelity", {})["practical"] = fidelity.practical_from_dirs(oracle_dir, str(d / "fidelity_rows"))
            elif not (res.get("fidelity") or {}).get("practical"):
                continue
            st = self.lever_states().get(v["lever"], {})
            nv = self.judge(res, st.get("phase"), v.get("lane"))
            if ttft_retry and nv["verdict"] != "confirmed":
                continue
            self.quality_alert(req, nv.get("alerts") or [], nv["verdict"])
            if nv["verdict"] == "confirmed":  # no confirmation merges without a recorded (and signed) review
                prior = v.get("review") if signing.verify(v) else None
                nv["review"] = prior or self.review_candidate({**v, "request": req})
            sup = (v.get("rule") or "band (superseded)") if old_rule else "ttft-no-floor (superseded)"
            _, stored = self.signed_record("gate", "gate_verdict", request=req, agent=v.get("agent"),
                                           lane=v.get("lane"), lever=v["lever"], change=v.get("change"),
                                           branch=v.get("branch"), commit=v.get("commit"),
                                           supersedes=sup, **nv)
            rst = review.status(self.rid, stored)
            blocked = nv["verdict"] == "confirmed" and not rst["clear"]
            self.set_lever(v["lever"], "review_blocked" if blocked else nv["verdict"], owner=v.get("agent"),
                           evidence=(self._blocked_text(rst) if blocked else
                                     f"re-judged under {RULE}: {nv['reason']}")[:400], branch=v.get("branch"),
                           commit=v.get("commit"))
            self.log(f"re-judged {req}: {nv['verdict']} ({nv['reason'][:160]})")

    def baseline(self) -> dict:
        """The current integration measurement: the last integration gate or adopted config search (the tuned
        settings, so a lever is credited only for what it adds over them), else the engine phase."""
        integ = [r for r in self.read("loop")
                 if r.get("kind") in ("integration", "config_baseline", "layout_baseline") and r.get("result")]
        return integ[-1]["result"] if integ else (self.result("engine") or {})

    def judge(self, res: dict, phase: str | None = None, lane: str | None = None) -> dict:
        base = self.baseline()
        thr = self.spec.fidelity.threshold
        fid, bfid = res.get("fidelity") or {}, base.get("fidelity") or {}
        kl, bkl = fid.get("kl_k3_mean"), bfid.get("kl_k3_mean")
        band = band_of(self.result("reference"))
        band_info = band_check(fid["by_class"], band)[1] if band and fid.get("by_class") else None
        # How close the numbers are to the reference's (KL, top-1): reported, and an alert when it fails, but it rejects
        # nothing (the owner's rule, docs/fidelity_gate.md): the benchmark scores decide
        acc_prac = self.accepted_practical()
        if fid.get("practical") and acc_prac:
            fid_ok, why_f = practical_check(fid["practical"], acc_prac)
        elif kl is None:
            fid_ok, why_f = False, "no KL measurement"
        elif kl <= thr:
            fid_ok, why_f = True, f"KL k3 {kl:.2e} < {thr:g}"
        elif bkl is not None and bkl > thr and kl <= bkl * 1.10:
            fid_ok, why_f = True, f"KL k3 {kl:.2e}: no regression vs the baseline {bkl:.2e} (both above {thr:g})"
        else:
            fid_ok, why_f = False, f"KL k3 {kl:.2e} is above {thr:g}" + (f" (baseline {bkl:.2e})" if bkl else "")
        acc_ok, why_a, acc_checks = accuracy_check(res, base, self.result("reference") or {}, self.spec)
        lossy = numerics.lossy_changes(res, base, lane)  # docs/quantization.md: the owner decides
        lossy_ok, why_l = True, ""
        if lossy:
            compared = numerics.accuracy_compared(res, self.result("reference") or {})
            start = ((self.result("engine") or {}).get("fidelity") or {}).get("kl_k3_mean", bkl)  # one total budget
            lossy_ok, why_l = numerics.lossy_rule(lossy, self.spec.fidelity.lossy, compared)
            if self.spec.fidelity.lossy_kl_budget is not None:  # the owner's budget replaces the threshold above
                over = numerics.over_kl_budget(kl, start, self.spec.fidelity.lossy_kl_budget)
                fid_ok, why_f = over is None, over or f"KL k3 {kl:.3g} is inside the owner's KL budget"
        broken = broken_output(res, self.result("reference"))  # NaN, empty or missing answers, the leak probe
        bpts = {p["conc"]: p for p in base.get("points") or [] if p.get("valid") is not False}
        points = res.get("points") or []
        invalid = [f"c{p.get('conc')}: invalid load point" for p in points if p.get("valid") is False]
        observed = {p.get("conc") for p in points}
        invalid.extend(f"c{c}: missing load point" for c in self.spec.workload.conc if c not in observed)
        ratios, throughput, ttft_bad = [], [], False
        for p in points:
            b = bpts.get(p.get("conc"))
            if not b or p.get("valid") is False:
                continue
            if (b.get("tput_per_gpu") or 0) > 0 and (p.get("tput_per_gpu") or 0) > 0:
                throughput.append(p["tput_per_gpu"] / b["tput_per_gpu"])
            if b.get("p90_intvty") and p.get("p90_intvty"):
                ratios.append(p["p90_intvty"] / b["p90_intvty"])
                if (b.get("p90_ttft") and p.get("p90_ttft")
                        and p["p90_ttft"] > max(TTFT_FACTOR * b["p90_ttft"], b["p90_ttft"] + TTFT_NOISE_FLOOR_S)):
                    ttft_bad = True
        if ratios:
            delta = (_geomean(ratios) - 1) * 100
            metric = "p90 interactivity (geomean over concurrency points)"
        else:
            bw = ((base.get("step") or {}).get("c1_itl_p50_ms"))
            cw = ((res.get("step") or {}).get("c1_itl_p50_ms"))
            delta = (bw / cw - 1) * 100 if bw and cw else 0.0
            metric = "c1 decode step time"
        tt = [b["p90_ttft"] / p["p90_ttft"] for p in res.get("points") or [] for b in [bpts.get(p.get("conc"))]
              if b and b.get("p90_ttft") and p.get("p90_ttft") and p.get("valid") is not False]
        tput_gain = (_geomean(throughput) - 1) * 100 if throughput else 0.0
        ttft_gain = (_geomean(tt) - 1) * 100 if tt else 0.0
        if tt and ttft_gain < -TTFT_GEOMEAN_MAX_DROP_PCT:
            ttft_bad = True
        ph_gain = self._phase_gain(base, res, phase)
        perf = {"metric": metric, "delta_pct": round(delta, 2), "ttft_gain_pct": round(ttft_gain, 2),
                "tput_gain_pct": round(tput_gain, 2),
                "phase": phase, "phase_gain_pct": ph_gain, "ttft_regression": ttft_bad,
                "ttft_noise_floor_s": TTFT_NOISE_FLOOR_S}
        # the user's SLO at every load point (arc/slo.py): breaking it where the baseline met it rejects, whatever the
        # speed; a point brought inside it counts as a gain
        sl = slo.gate(res.get("points") or [], base.get("points") or [], self.spec.slo.model_dump(),
                      self.spec.gpu()["usd_per_h"])
        why_s = f"breaks the SLO at {'; '.join(sl['broken'])}" if sl["broken"] else None
        still = (f"; still misses the SLO at {'; '.join(sl['still_missed'])} (as the baseline does)"
                 if sl["still_missed"] else "")
        still += (f"; misses the SLO at {'; '.join(sl['no_baseline'])} (the baseline has no point there)"
                  if sl["no_baseline"] else "")
        why_p = None
        if delta >= 3.0:
            why_p = f"{metric} {delta:+.1f}%"
        elif tput_gain >= 5.0 and delta > -2.0:
            why_p = f"throughput per GPU {tput_gain:+.1f}% ({metric} {delta:+.1f}%)"
        elif ttft_gain >= 10.0 and delta > -2.0:
            why_p = f"p90 TTFT {ttft_gain:+.1f}% faster ({metric} {delta:+.1f}%)"
        elif ph_gain is not None and ph_gain >= 20.0 and delta > -1.0:
            why_p = f"{phase} time -{ph_gain:.0f}% in the time accounting ({metric} {delta:+.1f}%)"
        elif sl["now_met"] and delta > -1.0:
            why_p = f"now meets the SLO at {', '.join(f'c{c}' for c in sl['now_met'])} ({metric} {delta:+.1f}%)"
        rel = failures.reliability(res)  # an engine failure during a measured point: a restart saved data, not this
        if os.environ.get("ARC_PARETO_JUDGE", "").strip().lower() in ("1", "true", "yes"):
            from arc import lean_gates
            tune_done = [r for r in self.read("tune") if r.get("kind") == "config_search" and r.get("noise_pct")]
            noise_pct = float(tune_done[-1]["noise_pct"]) if tune_done else 3.0
            pj = lean_gates.pareto_judge(
                res.get("points") or [], base.get("points") or [],
                baseline_noise_pct=noise_pct, kl_k3=kl,
            )
            blocked = [*invalid, *broken, *pj.get("blocked", []), *(x for x, ok in (
                (why_l, lossy_ok), (why_a, acc_ok), (why_s, not why_s), (rel["reason"], rel["pass"])
            ) if not ok)]
            if blocked:
                verdict, reason = "rejected", "; ".join(blocked)
            elif pj["verdict"] == "rejected":
                verdict, reason = "rejected", pj["reason"]
            elif pj["verdict"] == "confirmed":
                verdict, reason = "confirmed", f"{pj['reason']}; {why_a}" + (f"; {why_l}" if why_l else "")
            else:
                verdict, reason = "neutral", pj["reason"]
            return {"verdict": verdict, "reason": reason, "rule": "arc_lean_pareto_v1", "band_info": band_info,
                    "fidelity": {**fid, "pass": fid_ok, "why": why_f, "rejects": False}, "alerts": [], "broken": broken,
                    "blocked": blocked,
                    "accuracy": {**(res.get("accuracy") or {}), "pass": acc_ok, "why": why_a, "checks": acc_checks},
                    "perf": {**perf, "delta_pct": pj.get("delta_pct", delta), "pareto": pj}, "slo": sl, "reliability": rel,
                    "points": res.get("points"), "step_c1_ms": (res.get("step") or {}).get("c1_itl_p50_ms")}
        slow = (f"{metric} {delta:+.1f}%" + ("; p90 TTFT regressed >10%" if ttft_bad else "")
                if delta <= -3.0 or ttft_bad else None)
        # each rule rejects on its own, and the reason lists every check that failed; `blocked` is all but the speed
        blocked = [*invalid, *broken, *(x for x, ok in ((why_l, lossy_ok), (why_a, acc_ok), (why_s, not why_s),
                                              (rel["reason"], rel["pass"])) if not ok)]
        failed = [*blocked, *([slow] if slow else [])]
        alerts = [] if fid_ok else [f"not a rejection: {why_f}"]
        told = f"; ALERT, {alerts[0]}" if alerts else f"; {why_f}"
        if failed:
            verdict, reason = "rejected", "; ".join(failed)
            if not broken and lossy_ok and acc_ok and not slow:  # rejected by the SLO or the engine's reliability
                reason += f" ({metric} {delta:+.1f}%)"
        elif why_p:
            verdict, reason = "confirmed", f"{why_p}{still}; {why_a}" + (f"; {why_l}" if why_l else "") + told
        else:
            verdict, reason = "neutral", f"{metric} {delta:+.1f}% (inside +/-3%)"
        return {"verdict": verdict, "reason": reason, "rule": RULE, "band_info": band_info,
                "fidelity": {**fid, "pass": fid_ok, "why": why_f, "rejects": False}, "alerts": alerts, "broken": broken,
                "blocked": blocked,
                "accuracy": {**(res.get("accuracy") or {}), "pass": acc_ok, "why": why_a, "checks": acc_checks},
                "perf": perf, "slo": sl, "reliability": rel,
                "points": res.get("points"), "step_c1_ms": (res.get("step") or {}).get("c1_itl_p50_ms")}

    def quality_alert(self, tag: str, what: list[str], verdict: str | None = None) -> None:
        """Tell the owner that an engine's numbers moved away from the reference's (KL, top-1, parity). It is reported
        and rejects nothing: the benchmark scores decide (docs/fidelity_gate.md)."""
        if what:
            said = "; ".join(what)[:600]
            self.rec("alerts", "quality_alert", scope="quality", level="warning", app=None,
                     title="An engine's numbers moved away from the reference's",
                     summary=f"{tag}: {said}" + (f" (verdict: {verdict}, by its benchmark scores)" if verdict else ""))
            self.log(f"quality alert: {tag}: {said}")

    def _phase_gain(self, base: dict, res: dict, phase: str | None) -> float | None:
        """How much the targeted phase's measured time fell, worst regime (time accounting of both measurements)."""
        if not phase:
            return None
        feas, cfg = self.result("feasibility") or {}, self._cfg_cached()
        g, n = self.spec.hardware.gpu, self.spec.hardware.count
        hw = self.hw_profile()
        a = {(r["regime"], r["phase"]): r for r in accounting.account(base.get("step") or {}, feas, cfg, g, n, hw=hw)}
        b = {(r["regime"], r["phase"]): r for r in accounting.account(res.get("step") or {}, feas, cfg, g, n, hw=hw)}
        gains = [100 * (1 - b[k]["measured_ms"] / a[k]["measured_ms"]) for k in a
                 if k[1] == phase and k in b and a[k]["measured_ms"] > 0]
        return round(min(gains), 1) if gains else None

    def _cfg_cached(self) -> dict:
        if not hasattr(self, "_cfg_v"):
            self._cfg_v = self._cfg()
        return self._cfg_v

    def run_kar(self, req: dict) -> dict | None:
        """A lane's kar request. Dry runs: the mock. Real runs: kar's driver through lane K's launcher
        (arc/kar_spool/launch.py) in its own sandbox (agents.kar_driver_argv), with author code kept out of it
        (arc/kar_guard.py), started here and judged by serve_kar when it ends; its GPU work comes back as job
        requests on the lane's spool. Without the launcher installed, the request is refused."""
        self.rec("kar", "kar_started", request=req["request"], agent=req["agent"])
        launch = KAR_LAUNCH
        kar_mod = None if self.dry else _custom_kar_driver_module()
        if self.dry:
            res = self.job("kar", {"task": Path(req["task"]).name, "path": req["task"]}, req["request"])
        elif kar_mod:
            try:
                return self._start_custom_kar(req, kar_mod)
            except Exception as e:  # noqa: BLE001
                res = {"rc": None, "minutes": 0, "status": "failed", "log_tail": f"{type(e).__name__}: {e}"[:400]}
        elif not launch.is_file():
            res = {"rc": None, "minutes": 0, "status": "refused", "log_tail": KAR_REFUSED}
        else:
            try:
                return self._start_kar(req, launch)
            except Exception as e:  # noqa: BLE001
                res = {"rc": None, "minutes": 0, "status": "failed", "log_tail": f"{type(e).__name__}: {e}"[:400]}
        lever = next((r.get("lever") for r in reversed(self.read("agents")) if r.get("kind") == "agent_start"
                      and r.get("agent") == req["agent"]), None)
        self.rec("kar", "kar_verdict", request=req["request"], agent=req["agent"],
                 **{k: v for k, v in res.items() if k not in ("kind", "task")}, task=Path(req["task"]).name,
                 op=lever or Path(req["task"]).name)
        return res

    def _start_custom_kar(self, req: dict, mod_name: str) -> None:
        import importlib
        mod = importlib.import_module(mod_name)
        fn = getattr(mod, "run_kar_task")
        run_dir = self.dir / "kar" / req["agent"]
        run_dir.mkdir(parents=True, exist_ok=True)
        cancel_ev = threading.Event()
        holder: dict = {"result": None, "error": None}
        spec_dict = self.spec.model_dump(mode="json")

        def _worker() -> None:
            try:
                holder["result"] = fn(req, run_dir, rid=self.rid, root=ROOT, spec=spec_dict, cancel=cancel_ev)
            except Exception as e:  # noqa: BLE001
                holder["error"] = f"{type(e).__name__}: {e}"[:1000]

        th = threading.Thread(target=_worker, daemon=True, name=f"kar-{req['request']}")
        self.kar_runs[req["request"]] = {
            "thread": th,
            "cancel": cancel_ev,
            "holder": holder,
            "req": req,
            "run_dir": run_dir,
            "t0": time.time(),
        }
        th.start()
        self.log(f"kar {req['request']} ({req['agent']}): custom driver {mod_name}.run_kar_task started")

    def _start_kar(self, req: dict, launch: Path) -> None:
        start = next(r for r in reversed(self.read("agents")) if r.get("kind") == "agent_start" and r["agent"] == req["agent"])
        clone = Path(start["worktree"]).resolve()
        rel = os.path.relpath(req["task"], clone)
        run_dir = self.dir / "kar" / req["agent"] / f"{Path(req['task']).name}-{req['request']}"
        gpu_jobs.snapshot_commit(ROOT, req["commit"], [rel], run_dir / "task")  # the task as committed: data
        task = run_dir / "task" / rel
        self._sign_kar_task(req, task)
        # --data-only: kar's driver is served the task's data from a sandboxed job and imports none of its code
        # (lane K's arc/kar_spool/data_only.py); kar_guard refuses it anyway if anything tries
        agent_args = (
            ["--agent-cmd", (f"{agents.agy_binary()} --dangerously-skip-permissions "
                             f"--effort {os.environ.get('ARC_AGY_EFFORT', 'high')} "
                             f"--disable-slash-commands --output-format stream-json "
                             "--print='Read and execute the complete task instructions at {prompt_file} immediately.'")]
            if agents.active_backend() == "agy" else ["--agent", "claude"]
        )
        cmd = [PY, "-I", str(ROOT / "arc" / "kar_guard.py"), "--forbid", str(run_dir), "--forbid", str(clone), "--",
               str(launch), "orchestrate", "--task", str(task), "--run", str(run_dir / "run"),
               "--cmd", req["cmd"], "--minutes", str(req["minutes"]), *agent_args, "--lanes", str(req.get("lanes") or 1),
               "--data-only"]
        argv = agents.kar_driver_argv(self.rid, req["agent"], run_dir, cmd,
                                      None if agents.active_backend() == "agy" else self.proxy_socket(req["agent"]))
        with open(run_dir / "driver.log", "ab") as log:
            p = subprocess.Popen(argv, cwd=str(run_dir), stdout=log, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, env={"PATH": "/usr/bin:/bin"}, start_new_session=True)
        self.kar_runs[req["request"]] = {"proc": p, "req": req, "run_dir": run_dir, "t0": time.time()}
        self.log(f"kar {req['request']} ({req['agent']}): driver started on {rel}")

    def _sign_kar_task(self, req: dict, task: Path) -> None:
        """The provenance record of a kar task snapshot (lane K's format): what was snapshotted, from which lane and
        commit, not a statement that it is safe. task.manifest.json lists every regular file (path, bytes, sha256,
        sorted by path; no links), task.sig is the job-verdict key's Ed25519 signature over its canonical JSON, and
        a signed `kar_task` record in the kar stream binds the folder and the manifest's hash to the request. kar's
        launcher checks all three and re-hashes the files before kar reads them."""
        files = []
        for p in sorted(task.rglob("*"), key=lambda q: q.relative_to(task).as_posix()):
            if p.is_symlink():
                raise ValueError(f"{p.relative_to(task)}: a link in the task snapshot")
            if p.is_file() and p.parent == task and p.name in ("task.manifest.json", "task.sig"):
                continue
            if p.is_file():
                b = p.read_bytes()
                files.append({"path": p.relative_to(task).as_posix(), "bytes": len(b),
                              "sha256": hashlib.sha256(b).hexdigest()})
        canon = ledger._canon({"files": files})
        (task / "task.manifest.json").write_text(canon)
        (task / "task.sig").write_text(gpu_jobs._private().sign(canon.encode()).hex() + "\n")
        fields = dict(request=req["request"], agent=req["agent"], commit=req.get("commit"),
                      task_dir=str(task.relative_to(ROOT)), manifest_sha256=hashlib.sha256(canon.encode()).hexdigest(),
                      files=len(files))
        fields["sig"] = gpu_jobs.sign({"kind": "kar_task", **fields})
        self.signed_record("kar", "kar_task", **fields)

    def serve_kar(self) -> None:
        """Judge kar drivers that have ended, and stop those over their minutes or whose agent has ended."""
        ended = {r["agent"] for r in self.read("agents") if r.get("kind") == "agent_done"}
        for rq, k in list(self.kar_runs.items()):
            req = k["req"]
            over = time.time() - k["t0"] > 60 * req["minutes"] + 300
            if "thread" in k:
                th = k["thread"]
                if th.is_alive():
                    if over or req["agent"] in ended or self.stop_requested():
                        k["cancel"].set()
                    continue
                del self.kar_runs[rq]
                elapsed_m = round((time.time() - k["t0"]) / 60, 1)
                holder = k["holder"]
                try:
                    rel_dir = str(k["run_dir"].relative_to(ROOT))
                except ValueError:
                    rel_dir = str(k["run_dir"])
                if holder.get("error"):
                    res = {"rc": 1, "minutes": elapsed_m, "status": "failed",
                           "log_tail": str(holder["error"])[-2000:], "run_dir": rel_dir}
                else:
                    got = holder.get("result") if isinstance(holder.get("result"), dict) else {}
                    rc = got.get("rc", 0 if got.get("status") == "ok" else 1)
                    status = got.get("status") or ("ok" if rc == 0 else "failed")
                    res = {"rc": rc, "minutes": got.get("minutes", elapsed_m), "status": status,
                           "log_tail": str(got.get("log_tail") or "")[-2000:], "run_dir": rel_dir}
                    for k2 in ("ref_us", "best_us", "floor_us", "speedup", "candidate"):
                        if k2 in got and got[k2] is not None:
                            res[k2] = got[k2]
                lever = next((r.get("lever") for r in self.read("agents") if r.get("kind") == "agent_start"
                              and r.get("agent") == req["agent"]), None)
                self.rec("kar", "kar_verdict", request=rq, agent=req["agent"], **res, task=Path(req["task"]).name,
                         op=lever or Path(req["task"]).name)
                continue
            p = k["proc"]
            if p.poll() is None and (over or req["agent"] in ended or self.stop_requested()):
                agents.stop(p.pid)
                continue
            if p.poll() is None:
                continue
            del self.kar_runs[rq]
            res = {"rc": p.returncode, "minutes": round((time.time() - k["t0"]) / 60, 1),
                   "status": "ok" if p.returncode == 0 else "failed",
                   "log_tail": gpu_jobs.tail_bytes(k["run_dir"] / "driver.log", 2000).decode(errors="replace"),
                   "run_dir": str(k["run_dir"].relative_to(ROOT))}
            try:
                res.update({k2: v for k2, v in json.loads((k["run_dir"] / "run" / "result.json").read_text()).items()
                            if k2 in ("ref_us", "best_us", "floor_us", "speedup", "candidate")})
            except (OSError, ValueError, AttributeError):
                pass
            lever = next((r.get("lever") for r in self.read("agents") if r.get("kind") == "agent_start"
                          and r.get("agent") == req["agent"]), None)
            self.rec("kar", "kar_verdict", request=rq, agent=req["agent"], **res, task=Path(req["task"]).name,
                     op=lever or Path(req["task"]).name)

    def reconcile(self) -> None:
        """On (re)entering the loop: park advisor observations that were proposed as levers, recover any winner-pass
        proposals previously refused on strict field-length caps, and requeue levers whose agent is gone without a
        verdict (an interrupted run), so every lever can still be closed."""
        if not self.dry:
            self._stage_checkpoint_meta()
        ref_dir = self.dir / "checkpoint_meta" / "reference_code"
        has_vllm_ref = ref_dir.is_dir() and any(
            str(p.relative_to(ref_dir)).startswith(("vllm/", "vllm_plugin/")) for p in ref_dir.rglob("*.py")
        )
        last_agent_ev: dict[str, dict] = {}
        for r in self.read("agents"):
            if r.get("agent"):
                last_agent_ev[r["agent"]] = r
        budget_cut_agents = {
            ag for ag, ev in last_agent_ev.items()
            if (ev.get("kind") == "agent_paused" and "budget_exhausted" in str(ev.get("reason") or ""))
            or (ev.get("kind") == "agent_done" and "budget_exhausted" in str(ev.get("result") or ""))
        }
        starts = {r["agent"]: r for r in self.read("agents") if r.get("kind") == "agent_start"}
        existing_sources = {r.get("source") for r in self.read("levers") if r.get("kind") == "lever_proposed"}
        recovered = False
        for r in self.read("spool"):
            if r.get("kind") != "spool_refused" or not str(r.get("request") or "").startswith("p-"):
                continue
            ag, seq = r.get("agent"), int(r.get("seq") or 0)
            if not ag or ag in existing_sources or seq <= 0:
                continue
            f = self.dir / "spool" / ag / "requests.jsonl"
            if not f.is_file():
                continue
            lines = [ln for ln in f.read_text(errors="replace").splitlines() if ln.strip()]
            if seq > len(lines):
                continue
            try:
                item = json.loads(lines[seq - 1])
                recs = self._validate(ag, starts.get(ag), seq, item, r.get("request"))
            except (ValueError, SpoolRefused):
                continue
            for stream, kind, kw in recs:
                self.rec(stream, kind, **kw, via="spool")
            self.rec("spool", "spool_ingested", agent=ag, seq=seq, cmd="propose", request=r.get("request"))
            existing_sources.add(ag)
            recovered = True
        if recovered:
            self.log("recovered real winner-pass levers from spool; parking fallback seed-catalog levers")
        has_real_winner = any(isinstance(s, str) and s.startswith("winner-") for s in existing_sources)
        info = set()
        for r in self.read("accounting"):
            if r.get("kind") == "signals":
                info |= {_note_lever(n) for n in r.get("notes") or [] if not _actionable(n)}
        live = {r["agent"] for r in self.read("agents") if r.get("kind") == "agent_start" and agents.alive(r["pid"])}
        g = self.read("gate")
        judged = {r["request"] for r in g if r.get("kind") == "gate_verdict"}
        pending = {r["lever"] for r in g if r.get("kind") == "gate_requested" and r["request"] not in judged}
        for lever, st in self.lever_states().items():
            if has_real_winner and str(st.get("source") or "").startswith("seed catalog") and st.get("status") not in CLOSED:
                self.set_lever(lever, "parked", evidence="superseded by real winner-pass levers recovered from spool")
            elif (st.get("status") == "parked" and "is disabled in this run's spec" in str(st.get("evidence") or "")
                  and self.spec.lane_enabled(st.get("lane") or "step")):
                self.set_lever(lever, "proposed", evidence=f"requeued: lane {st.get('lane')} is now enabled in spec")
            elif lever in info and st.get("status") not in CLOSED:
                self.set_lever(lever, "parked", evidence="an inference-observe observation (status info), not a lever")
            elif st.get("status") in ("staffed", "testing") and st.get("owner") not in live and lever not in pending:
                owner = str(st.get("owner") or "")
                res_ag = None
                if owner and owner in starts:
                    if last_agent_ev.get(owner, {}).get("kind") != "agent_done":
                        out = agents.outcome(self.rid, owner)
                        if "budget_exhausted" in str(out.get("result") or ""):
                            self.rec("agents", "agent_done", agent=owner, lane=starts[owner]["lane"], **out)
                            if self.was_cut_off(owner):
                                res_ag = owner
                    elif self.was_cut_off(owner):
                        res_ag = owner
                self.set_lever(
                    lever, "proposed",
                    evidence=(f"requeued: agent {owner} hit API budget cap; resuming its session & worktree"
                              if res_ag else f"requeued: agent {owner} ended without a verdict"),
                    **({"resume_agent": res_ag} if res_ag else {}),
                )
            elif (st.get("status") == "failed" and st.get("owner") in budget_cut_agents
                  and self.was_cut_off(str(st.get("owner") or ""))):
                ag = str(st["owner"])
                self.set_lever(
                    lever, "proposed",
                    evidence=f"requeued: {ag} hit API budget cap; resuming its session & worktree with raised cap",
                    resume_agent=ag,
                )
            elif (st.get("status") == "failed"
                  and "has uncommitted changes in what a job runs" in str(st.get("evidence") or "")):
                ev_txt = str(st.get("evidence") or "")
                passed_gates = [gr for gr in g if gr.get("kind") == "gate_verdict" and gr.get("lever") == lever
                                and gr.get("verdict") == "confirmed"]
                if "passed alone, failed integrated" in ev_txt and passed_gates and review.status(self.rid, passed_gates[-1])["clear"]:
                    pg = passed_gates[-1]
                    self.set_lever(
                        lever, "confirmed",
                        owner=pg.get("agent"),
                        branch=pg.get("branch"),
                        commit=pg.get("commit"),
                        evidence="restored for integration: prior integration gate was refused only due to uncommitted host files",
                    )
                elif st.get("commit"):
                    chk = subprocess.run(["git", "rev-parse", "--verify", "--quiet", str(st["commit"])],
                                         cwd=str(ROOT), capture_output=True)
                    if chk.returncode == 0:
                        self.set_lever(
                            lever, "proposed",
                            evidence="requeued: prior gate was refused only due to uncommitted host files (now clean)",
                            base_commit=str(st["commit"]),
                            brief_note=(
                                f"Continuing commit `{str(st['commit'])[:10]}` from `{st.get('owner')}`, whose gate "
                                f"was refused only because the host repo had uncommitted files (now clean). Your clone "
                                f"starts at that commit; verify tests/negctl if needed and submit to gate."
                            ),
                        )
            elif (has_vllm_ref and st.get("status") == "failed"
                  and "no reference" in str(st.get("evidence") or "").lower()):
                self.set_lever(
                    lever, "proposed",
                    evidence="requeued: authoritative vLLM reference source is now staged in checkpoint_meta/reference_code",
                )
            elif (st.get("status") == "failed"
                  and self._quota_reset_seconds(str(st.get("evidence") or "")) is not None):
                passed_gates = [gr for gr in g if gr.get("kind") == "gate_verdict" and gr.get("lever") == lever
                                and gr.get("verdict") == "confirmed" and self._on_integration(gr.get("commit"))]
                if passed_gates:
                    pg = passed_gates[-1]
                    rst = review.status(self.rid, pg)
                    self.set_lever(
                        lever, "confirmed" if rst["clear"] else "review_blocked",
                        owner=pg.get("agent"), branch=pg.get("branch"), commit=pg.get("commit"),
                        evidence=("restored confirmed commit after transient 429 quota interruption"
                                  if rst["clear"] else self._blocked_text(rst)),
                    )
                else:
                    self.set_lever(
                        lever, "proposed",
                        evidence="requeued: prior attempt hit transient 429 quota exhaustion",
                    )
            elif (st.get("status") == "failed"
                  and any(m in str(st.get("evidence") or "").lower()
                          for m in ("denied by your permission settings", "refused every file write",
                                    "refuses every file write", "every write to my clone is being refused",
                                    "every file write is denied"))):
                self.set_lever(
                    lever, "proposed",
                    evidence="requeued: prior lane was blocked by host worktree write-permission path (now fixed)",
                )
            elif (st.get("status") == "review_blocked" and st.get("owner") in budget_cut_agents
                  and st.get("commit")):
                chk = subprocess.run(["git", "rev-parse", "--verify", "--quiet", str(st["commit"])],
                                     cwd=str(ROOT), capture_output=True)
                if chk.returncode == 0:
                    prev_ev = str(st.get("evidence") or "")
                    self.set_lever(
                        lever, "proposed",
                        evidence=f"requeued: {st.get('owner')} hit API budget cap while addressing review findings",
                        base_commit=str(st["commit"]),
                        review_fix=True,
                        brief_note=(
                            f"Continuing prior confirmed commit `{str(st['commit'])[:10]}` from `{st.get('owner')}`, "
                            f"which hit the run's API budget cap while addressing a review finding (the cap has since "
                            f"been raised). Your clone starts at that commit; the full diff against integration will be "
                            f"reviewed. Blocking review finding to fix: {prev_ev}"
                        ),
                    )
        self._requeue_abandoned_review_blocked(live=live, pending=pending)
        # Deduplicate any stacked open valley_followup levers per unlock_kind (keep only newest staged commit)
        by_uk: dict[str, list[tuple[str, str]]] = {}
        for lv, st in self.lever_states().items():
            src = str(st.get("source") or "")
            if st.get("status") == "proposed" and src.startswith("architect:valley:"):
                by_uk.setdefault(src, []).append((str(st.get("t") or ""), lv))
        for src, items in by_uk.items():
            if len(items) > 1:
                items.sort()
                for _, old_lv in items[:-1]:
                    self.set_lever(old_lv, "parked", evidence=f"deduplicated: superseded by newer {src} follow-up")

    def _requeue_abandoned_review_blocked(self, live: set[str] | None = None, pending: set[str] | None = None) -> None:
        """Auto-requeue confirmed review_blocked levers whose owner exited without clearing review (bounded to 2
        attempts, and only for commits built on current integration so obsolete branches aren't resurrected)."""
        if self.mock_agents:
            return
        if live is None:
            live = {r["agent"] for r in self.read("agents") if r.get("kind") == "agent_start" and agents.alive(r["pid"])}
        if pending is None:
            g = self.read("gate")
            judged = {r["request"] for r in g if r.get("kind") == "gate_verdict"}
            pending = {r["lever"] for r in g if r.get("kind") == "gate_requested" and r["request"] not in judged}
        hist = self.read("levers")
        for lever, st in self.lever_states().items():
            if st.get("owner") in live or lever in pending:
                continue
            commit = st.get("commit")
            if st.get("status") == "confirmed" and "merge conflict on" in str(st.get("evidence") or "") and commit:
                chk = subprocess.run(["git", "rev-parse", "--verify", "--quiet", str(commit)],
                                     cwd=str(ROOT), capture_output=True)
                if chk.returncode != 0:
                    continue
                attempts = sum(1 for r in hist if r.get("lever") == lever
                               and "staffing fresh lane to resolve merge conflict" in str(r.get("evidence") or ""))
                if attempts >= 2:
                    continue
                self.set_lever(
                    lever, "proposed",
                    evidence=f"requeued: confirmed commit had merge conflict; staffing fresh lane to resolve merge conflict (attempt {attempts + 1}/2)",
                    base_commit=str(commit),
                    review_fix=True,
                    brief_note=(
                        f"Continuing confirmed commit `{str(commit)[:10]}` from `{st.get('owner')}`, which passed gate "
                        f"and review alone but hit a merge conflict against integration ({st.get('evidence')}). Merge "
                        f"or rebase onto the latest integration head preserving BOTH integration's merged optimizations "
                        f"and your confirmed optimization, verify tests/negctl on your final HEAD, and submit to gate."
                    ),
                )
                self.log(f"requeued merge-conflicted confirmed lever ({attempts + 1}/2): {lever[:80]}")
                continue
            if st.get("status") != "review_blocked":
                continue
            if not commit or not self._on_integration(commit):
                continue
            attempts = sum(1 for r in hist if r.get("lever") == lever
                           and "staffing fresh lane to fix review findings" in str(r.get("evidence") or ""))
            if attempts >= 2:
                continue
            findings = self._review_findings_text(lever) or str(st.get("evidence") or "")
            self.set_lever(
                lever, "proposed",
                evidence=f"requeued: {st.get('owner')} ended while review-blocked; staffing fresh lane to fix review findings (attempt {attempts + 1}/2)",
                base_commit=str(commit),
                review_fix=True,
                brief_note=(
                    f"Continuing confirmed commit `{str(commit)[:10]}` from `{st.get('owner')}`, which already passed "
                    f"performance, accuracy, and fidelity gates, but exited before clearing independent code review. "
                    f"Fix ONLY the blocking review finding(s) below (including any required GPU test / negative control "
                    f"on your final HEAD), verify tests pass, and submit to gate. Blocking findings: {findings}"
                ),
            )
            self.log(f"requeued abandoned review_blocked lever ({attempts + 1}/2): {lever[:80]}")

    def upgrade_reference(self) -> None:
        """A reference recorded before the A/B pass existed has no band to gate against: score it again (A/B) once."""
        ref = self.result("reference") or {}
        if self.dry or ref.get("ab_band", {}) and not (ref.get("ab_band") or {}).get("error"):
            return
        self.log("the reference has no A/B band: re-running it with the A/B pass")
        res = self.job("reference", {"ab": True}, "reference-ab")
        if res.get("error") or not (res.get("ab_band") or {}).get("by_class"):
            self.rec("decisions", "decision", summary=f"Reference A/B pass failed ({res.get('error')}); the fidelity "
                                                      f"gate cannot run, so no candidate can be confirmed.")
            return
        self.rec("phases", "phase_done", phase="reference", result=res,
                 summary=f"re-scored with the A/B pass: {res.get('engine')}, {res.get('prompts')} prompts; band "
                         f"overall KL k3 {(res['ab_band'].get('overall') or {}).get('kl_k3_mean')}")
        self.rec("decisions", "decision", summary="The reference was re-run with its A/B pass so gates use the band "
                                                  "(the user's gate: inside the reference's own A/B band).")

    def forge_turn(self) -> None:
        """Synthesize model- & hardware-specific M1..M10 ForgeMegakernel milestones + tractable verification tier.

        Reads the run's model HF config (if cached) to auto-register into arc.roofline, persists
        artifacts/forge_milestones.json, and proposes cross-op megakernel levers when rule_engine allows.
        """
        try:
            from arc import forge_megakernel, roofline, rule_engine, verification_ladder

            if not rule_engine.get_rule("allow_cross_op_megakernel_tasks", True):
                return
            model_id = self.spec.model
            hw = self.spec.hardware.gpu
            gpus = int(self.spec.hardware.count)
            # Auto-register arbitrary new HF models from cached config.json if not already in MODEL_SPECS
            if model_id not in roofline.MODEL_SPECS:
                for cand in (
                    self.dir / "artifacts" / "model_config.json",
                    self.dir / "artifacts" / "config.json",
                ):
                    if cand.exists():
                        roofline.register_model_from_hf(model_id, cand)
                        break
            if model_id not in roofline.MODEL_SPECS or hw not in roofline.HARDWARE_PROFILES:
                return
            fg = forge_megakernel.build_fusion_graph(
                model_id=model_id,
                hw_name=hw,
                max_gpus=gpus,
                interconnect="nvlink72" if gpus >= 16 else "nvlink",
            )
            art = self.dir / "artifacts" / "forge_milestones.json"
            art.parent.mkdir(parents=True, exist_ok=True)
            art.write_text(json.dumps({
                "model": model_id,
                "hardware": hw,
                "gpus": gpus,
                "milestones": fg["milestones"],
                "proposals": fg["proposals"],
                "verification_ladder": verification_ladder.ladder_summary(),
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }, indent=2) + "\n")
            if getattr(self, "round_no", 0) == 1:
                self.rec(
                    "decisions",
                    "decision",
                    summary=(
                        f"ForgeMegakernel synthesized {len(fg['milestones'])} progressive milestones for {model_id} "
                        f"on {gpus}x {hw} ({fg['milestones_done']}/{fg['milestones_total']} done, "
                        f"{len(fg['proposals'])} open fusion proposals; 4-tier tractable ladder active)."
                    ),
                )
        except Exception as exc:  # noqa: BLE001 - never stall orchestrator loop on optional Forge telemetry
            self.log(f"forge_turn skipped: {type(exc).__name__}: {exc}")

    def _latest_live_metrics(self) -> dict | None:
        """Load the freshest live Prometheus metrics snapshot from the run's artifacts, if any."""
        best_p, best_m = None, 0.0
        for pat in ("*live*.json", "artifacts/**/live/latest.json"):
            for p in self.dir.glob(pat):
                if p.is_file():
                    mt = p.stat().st_mtime
                    if mt > best_m:
                        best_m, best_p = mt, p
        if best_p is None:
            return (self.baseline().get("signals") or {}).get("server_stats_delta")
        try:
            return json.loads(best_p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def architect_turn(self) -> dict | None:
        """Run Arc's holistic Chief Architect + ResearchAgent over full-stack SoL & structural telemetry."""
        try:
            from arc import architect

            rows = self.latest_rows()
            gate_vs = [r for r in self.read("gate") if r.get("kind") == "gate_verdict"]
            loop_done = [r for r in self.read("loop") if r.get("kind") == "round_done"]
            cal = self.result("calibration") or {}
            ref = self.result("reference") or {}
            ref_with_pts = cal if (cal.get("points") or []) else ref
            diag = architect.diagnose_full_stack(
                model_id=self.spec.model,
                hw_name=self.spec.hardware.gpu,
                gpus=int(self.spec.hardware.count),
                model_features=self.kb_features() or [],
                baseline_result=self.baseline(),
                reference_result=ref_with_pts,
                live_metrics=self._latest_live_metrics(),
                accounting_rows=rows,
                workload_regime=self.workload_regime(),
                recent_rounds=loop_done,
                gate_verdicts=gate_vs,
            )
            self._last_diagnosis = diag
            self._architect_lane_weights = dict(diag.get("lane_weights") or {})
            if not diag.get("needs_architect_intervention"):
                return diag

            # Run Chief Architect + Web Research when structural blockers fire, uncovered triggers exist, or loop plateaus
            integ, _ = self.integration()
            states = self.lever_states()
            open_states = [
                (k, st) for k, st in states.items()
                if st.get("status") in ("proposed", "staffed", "testing")
            ]
            open_arch = [
                k for k, st in open_states
                if str(st.get("source") or "").startswith("architect")
            ]
            # Check whether any active structural trigger has ZERO open levers targeting it
            _TRIG_KWS = {
                "CACHE_REGIME_MISMATCH": ("prefix", "prefix_cache", "checkpoint", "state_block", "snapshot", "radix", "host_tier", "evict"),
                "GRAPH_COVERAGE_COLLAPSE": ("graph", "piecewise", "breakable", "cudagraph", "capture"),
                "SPECDEC_BATCH_COLLAPSE": ("spec", "draft", "verify", "mtp"),
                "CONTEXT_ENVELOPE_OVERFLOW": ("context", "overflow", "window", "max_model_len", "envelope"),
            }
            uncovered_triggers = []
            for tc in diag.get("trigger_codes") or []:
                kws = _TRIG_KWS.get(tc)
                if not kws:
                    continue
                if not any(any(kw in k.lower() for kw in kws) for k, _ in open_states):
                    uncovered_triggers.append(tc)
            # Crunch fast-path: if plenty of open levers already exist and no structural trigger is uncovered,
            # skip redundant serial LLM architect passes before staffing.
            if (os.environ.get("ARC_SKIP_ARCHITECT_IF_OPEN", "").strip().lower() in ("1", "true", "yes")
                    and not uncovered_triggers and len(open_states) >= 6):
                return diag
            # Only skip when every structural trigger already has an open lever AND >=2 architect levers are queued
            if not uncovered_triggers and len(open_arch) >= 2 and diag.get("plateau_rounds", 0) < 2:
                return diag

            rejected = [
                f"{v.get('lever')} ({v.get('lane')}): {v.get('reason')}"
                for v in gate_vs[-8:]
                if v.get("verdict") in ("rejected", "failed")
            ]
            # Feed recent lane diagnostic reports so Chief Architect learns exact root causes from prior misses
            for rep in [r for r in self.read("agents") if r.get("kind") == "agent_report"][-4:]:
                rejected.append(f"Lane report ({rep.get('agent')}): {str(rep.get('summary') or '')[:320]}")
            plan = architect.plan_round(
                rid=self.rid,
                checkout=integ,
                diagnosis=diag,
                existing_levers={
                    "merged": [k for k, st in states.items() if st.get("status") == "merged"],
                    "open": [k for k, st in states.items() if st.get("status") in steering.OPEN_LEVER_STATES],
                    "rejected": [k for k, st in states.items() if st.get("status") in ("rejected", "failed", "vetoed")],
                },
                rejected_summary=rejected,
                use_web_research=(not self.dry) and (not _offline_mode()),
                use_llm_architect=not self.dry,
                mock=bool(self.mock_agents or self.dry),
            )
            added = 0
            proposals = [{**p, "lever": " ".join(str(p.get("lever") or "").split())}
                         for p in plan.get("proposals") or []]
            for prop in steering.distinct_levers([p for p in proposals if p["lever"] not in states], states, incoming=True):
                lv = prop["lever"]
                self.rec(
                    "levers",
                    "lever_proposed",
                    lever=lv,
                    lane=prop.get("lane") or "step",
                    phase=architect.accounting_phase(prop.get("phase"), prop.get("lane") or "step"),
                    regime=None,
                    est_gain_pct=float(prop["est_gain_pct"] if prop.get("est_gain_pct") is not None else 25.0),
                    playbook_id=prop.get("playbook_id"),
                    allow_valley_dip=bool(prop.get("allow_valley_dip")),
                    valley_counter=prop.get("valley_counter"),
                    followup_lever=prop.get("followup_lever"),
                    followup_lane=prop.get("followup_lane"),
                    brief_note=prop.get("brief_note"),
                    evidence=plan.get("macro_diagnosis") or "; ".join(diag.get("macro_blockers") or []),
                    status="proposed",
                    source=f"architect:{plan.get('mode')}",
                )
                added += 1
            self.rec(
                "decisions",
                "decision",
                architect_mode=plan.get("mode"),
                triggers=diag.get("trigger_codes"),
                research_ids=plan.get("research_ids"),
                lane_weights=self._architect_lane_weights,
                proposals_added=added,
                summary=(
                    f"Chief Architect ({plan.get('mode')}) diagnosed triggers {diag.get('trigger_codes')}; "
                    f"research={len(plan.get('research_ids') or [])}, added {added} strategic lever(s). "
                    f"{str(plan.get('macro_diagnosis') or '')[:260]}"
                ),
            )
            self.log(f"round {getattr(self, 'round_no', 0)}: Chief Architect ({plan.get('mode')}) triggers={diag.get('trigger_codes')} added={added}")
            return diag
        except Exception as exc:  # noqa: BLE001 - never crash orchestrator on optional architect turn
            self.log(f"architect_turn skipped: {type(exc).__name__}: {exc}")
            return None

    def meta_turn(self, verdicts: list[dict], integ: dict | None = None) -> dict | None:
        """Audit all attempts, but credit only winners of the accepted integration gate."""
        if getattr(self, "dry", False) or getattr(self, "mock_agents", False):
            return None  # sample results must not update shared playbooks or rules
        try:
            from arc import meta_learner

            diag = getattr(self, "_last_diagnosis", None) or {}
            all_vs = [r for r in self.read("gate") if r.get("kind") == "gate_verdict"]
            integ = integ or {}
            accepted = (integ.get("verdict") in (None, "confirmed", "neutral")
                        and not integ.get("blocked") and integ.get("accepted") is not False)
            merged = set(integ.get("merged") or []) if accepted else set()
            states = self.lever_states()
            outcomes = []
            # A repaired lever may have several gate records; integrate() takes the last confirmation.
            winners = {v["lever"]: v for v in verdicts if v.get("verdict") == "confirmed" and v.get("lever") in merged}
            for v in verdicts:
                name = v.get("lever")
                if v.get("verdict") == "valley_staged":
                    outcomes.append({**v, "playbook_id": None})  # still in progress, not a loss
                elif (name not in winners and meta_learner.speed_regression(v)
                      and not states.get(name, {}).get("review_fix")):
                    outcomes.append(v)
            outcomes.extend(winners.values())
            rep = meta_learner.retrospect_round(
                rid=self.rid,
                round_no=getattr(self, "round_no", 0),
                diagnosis=diag,
                verdicts=outcomes,
                all_gate_verdicts=all_vs,
            )
            if rep.get("actions"):
                self.rec(
                    "decisions",
                    "decision",
                    meta_retrospective=rep,
                    summary=(
                        f"Meta-Learner (r{rep['round']}): "
                        + "; ".join(a.get("summary", "") for a in rep["actions"][:3])
                    )[:500],
                )
                self.log(f"meta_learner r{rep['round']}: {len(rep['actions'])} strategy update(s)")
            return rep
        except Exception as exc:  # noqa: BLE001
            self.log(f"meta_turn skipped: {type(exc).__name__}: {exc}")
            return None

    def p_loop(self) -> tuple[dict, str]:
        if self.spec.stage == "v2":
            return self.p_loop_v2()
        self.recover_integration()
        self.decider.settle()  # a layout switch that was never confirmed is switched back
        self.upgrade_reference()
        self.ensure_accepted_fidelity()
        self.rejudge()
        self.reconcile()
        rounds = [r for r in self.read("loop") if r.get("kind") == "round_done"]
        self.round_no = (rounds[-1]["round"] if rounds else 0)
        try:
            if not (self.spec.origin and self.spec.origin.parent_commit):
                self.tune("initial")  # a run whose winner phase predates the config search tunes before any lane starts
        except Halt as h:
            if h.kind in ("stopped", "rollback_failed"):
                raise
            return self.finish(self.stop_verdict(accounting.open_gaps(self.latest_rows()), [], [], halt=h))
        fresh_passes = 0
        while True:
            self.round_no += 1
            if self.spec.max_rounds is not None and self.round_no > self.spec.max_rounds:
                rows = self.latest_rows()
                return self.finish(self.stop_verdict(accounting.open_gaps(rows), self.rank(rows), self.live_agents(),
                    halt=Halt("max_rounds", f"the run's max_rounds setting ({self.spec.max_rounds}) was reached")))
            try:
                self.guard()
                rem_backoff = int(getattr(self, "_quota_backoff_until", 0.0) - time.time())
                if rem_backoff > 0:
                    self._sleep_quota_backoff(rem_backoff, f"round {self.round_no}")
            except Halt as h:
                return self.finish(self.stop_verdict([], [], [], halt=h))
            if self.steer.redirect:  # the owner redirected the run: re-plan before ranking
                self.replan()
            try:
                self.kloop.turn()  # one round of kernel tasks from the profile; nobody asks for them
                self.oloop.turn()  # overhead sites from the profile phase's records, proposed as levers
                self.forge_turn()  # synthesize model/hw M1..M10 milestones & tractable cross-op fusion backlog
                self.serve_requests()  # finish any gate/negctl already queued before a timeline/stop halt
                self._drain_gates()
                cleared = self.oloop.gate(self.cleared())
                if cleared:
                    self.log(f"round {self.round_no}: integrating {len(cleared)} newly cleared lever(s) before staffing")
                    accepted = self.integrate(cleared, tag=f"cleared-r{self.round_no}")
                    if accepted.get("merged"):
                        self.meta_turn(cleared, accepted)
                self.architect_turn()  # diagnose the baseline after any pending integrations
                self._requeue_abandoned_review_blocked()
            except Halt as h:
                if h.kind in ("stopped", "rollback_failed"):
                    raise
                return self.finish(self.stop_verdict(accounting.open_gaps(self.latest_rows()), [], [], halt=h))
            rows = self.latest_rows()
            gaps = accounting.open_gaps(rows)
            ranked = self.steer.order(self.decider.turn(self.round_no, self.rank(rows)))  # the owner's lever order first, if they set one
            inflight = [k for k, v in self.lever_states().items() if v.get("status") in ("staffed", "testing")]
            stop = self.target_checkpoint(gaps, ranked, inflight) or self.stop_verdict(gaps, ranked, inflight)
            if stop:
                if stop["verdict"] in ("no_open_levers", "review_blocked") and gaps and fresh_passes < 2:
                    fresh_passes += 1
                    self.log(f"round {self.round_no}: gaps remain and no lever is open ({stop['verdict']}): fresh winner pass")
                    # its own agent each time: a round can take two fresh passes (their levers may all be in lanes
                    # the spec turned off, which leaves the round where it was)
                    if self.winner_pass(self.round_no, tag=f"-fresh{fresh_passes}"):
                        self.round_no -= 1
                        continue
                return self.finish(stop)
            try:
                self.check(self.job_cost("resin"))
                if not self.workload_regime():
                    self.ensure_workload_regime()
                    self.round_no -= 1
                    continue  # re-rank with the regime's weights
            except Halt as h:
                if h.kind in ("stopped", "rollback_failed"):
                    raise  # a user stop leaves the loop open: resume continues it
                return self.finish(self.stop_verdict(gaps, ranked, inflight, halt=h))
            mc_env = os.environ.get("ARC_MAX_CONCURRENT", "").strip()
            k = max(1, int(mc_env)) if mc_env.isdigit() else max(1, self.spec.lanes.max_concurrent)
            if not self.dry:  # never staff more gates than the budget can pay for
                k = max(1, min(k, int((self.spec.budget_usd - self.spent()) / max(0.01, self.job_cost("resin")))))
            # `levers-r<n>`: the owner may reorder or veto; with every pick vetoed the round only integrates what
            # review has cleared, and the next one ranks what is left
            picks = self.steer.propose_levers(self.round_no, ranked, k)
            self.rec("loop", "round_start", round=self.round_no, ranked=ranked[:12], gaps=gaps[:8],
                     staffed=[{"lever": p["lever"], "lane": p["lane"]} for p in picks],
                     summary=f"round {self.round_no}: {len(gaps)} open gaps, {len(ranked)} open levers; staffing "
                             f"{', '.join(p['lane'] for p in picks) or 'nothing (the owner vetoed the picks)'}")
            self.rec("phases", "phase_running", phase="loop", summary=f"round {self.round_no}: staffing "
                     f"{len(picks)} lane(s) for: " + "; ".join(p["lever"][:60] for p in picks))
            try:
                verdicts = self.staff_and_gate(picks)
                # an overhead lever also passes its site's own profile, flag off and on (stage v3) before it integrates
                latest = {v["lever"]: v for v in [*self.cleared(), *verdicts]}
                winners = [v for v in latest.values() if v.get("verdict") == "confirmed"]
                integ = self.integrate(self.oloop.gate(winners))
                if integ.get("merged") and (integ.get("delta_pct") or 0) >= config_search.settings()["retune_gain_pct"]:
                    self.tune(f"r{self.round_no}", "retune_budget_frac")  # a big merge moves the settings' optimum
            except Halt as h:
                self.rec("loop", "round_done", round=self.round_no, halted=h.kind)
                if h.kind in ("stopped", "rollback_failed"):
                    raise
                return self.finish(self.stop_verdict(accounting.open_gaps(self.latest_rows()), self.rank(
                    self.latest_rows()), [], halt=h))
            if integ.get("merged"):
                fresh_passes = 0
            self.meta_turn(list(latest.values()), integ)
            self.rec("loop", "round_done", round=self.round_no,
                     verdicts=[{k: v.get(k) for k in ("lever", "lane", "agent", "verdict", "reason", "fidelity",
                                                     "accuracy", "perf")} for v in verdicts],
                     integration={k: v for k, v in integ.items() if k != "result"},
                     stop={"verdict": "continue", "open_gaps": len(accounting.open_gaps(self.latest_rows()))})
            self.anchor.commit()

    def integrate(self, confirmed: list[dict], tag: str | None = None) -> dict:
        """Gate a transaction on the integration branch. Only accepted trees become baselines."""
        states = self.lever_states()
        ready = []
        for lever, v in {v["lever"]: v for v in confirmed}.items():
            if v.get("verdict") != "confirmed" or states.get(lever, {}).get("status") in ("merged", "vetoed"):
                continue
            st = review.status(self.rid, v)
            if st["clear"]:
                ready.append(v)
            else:
                self.set_lever(lever, "review_blocked", owner=v.get("agent"), evidence=self._blocked_text(st),
                               branch=v.get("branch"), commit=v.get("commit"))
        ready.sort(key=lambda v: (v.get("perf") or {}).get("delta_pct") or 0, reverse=True)
        if ready:
            ready = self.steer.propose_merge(self.round_no, ready, **({"pid": f"merge-{tag}"} if tag else {}))
        if not ready:
            return {"merged": [], "conflicts": [], "verdict": "nothing to integrate"}
        self.guard()
        integ, branch = self.integration()
        base_head = agents.head(integ)
        base_tree = agents.tree(integ, base_head)
        self.rec("loop", "integration_started", round=self.round_no, base=base_head, base_tree=base_tree,
                 levers=[v["lever"] for v in ready])
        merged, merges, conflicts = [], [], []
        proposal = f"merge-{tag}" if tag else f"merge-r{self.round_no}"
        tag = tag or f"integration-r{self.round_no}"
        try:
            for candidate in ready:
                before = agents.head(integ)
                m = agents.merge(integ, candidate["commit"])
                lever = candidate["lever"]
                if not m["ok"]:
                    conflicts.append({"lever": lever, "files": m.get("conflicts")})
                    self.set_lever(lever, "confirmed", evidence=f"confirmed alone; merge conflict on {m.get('conflicts')}")
                elif m["commit"] != before:
                    merged.append(lever)
                    merges.append(m["commit"])
                    self.rec("loop", "integration_merge", round=self.round_no, lever=lever, commit=m["commit"])
            self.steer.acted(proposal, f"merged {len(merged)} lever(s), {len(conflicts)} conflict(s)")
            if not merged:
                self.rec("loop", "integration_empty", round=self.round_no, conflicts=conflicts)
                return {"branch": branch, "merged": [], "conflicts": conflicts,
                        "verdict": "conflicts only" if conflicts else "nothing to integrate"}
            commit = agents.head(integ)
            res = self._integration_measurement(integ, tag, base_head, ready)
            v, res = self._integration_judge(res, tag, integ)
            delta = (v.get("perf") or {}).get("delta_pct") or 0
            accept = not v.get("blocked") and (v["verdict"] == "confirmed" or (v["verdict"] == "neutral" and delta > 0))
            if accept and self.spec.integration_confirm_repeats > 1:
                from arc import lean_gates
                cond = os.environ.get("ARC_CONDITIONAL_CONFIRM", "1").strip().lower() in ("1", "true", "yes")
                if not cond or lean_gates.needs_paired_confirmation(delta):
                    accept = delta > 0 and self._confirm_integration(integ, base_head, tag, res, v)
                else:
                    self.log(f"skipping paired A/B repeats for decisive integration gain {delta:+.1f}% (>= +15%)")
            if not accept and v["verdict"] in ("neutral", "confirmed"):
                reason = v.get("confirmation_error") or f"no positive integration gain ({delta:+.2f}%)"
                v.update(verdict="rejected", reason=reason)
            self.rec("gate", "gate_verdict", request=tag, agent="orchestrator", lane="integration",
                     lever=f"integration of round {self.round_no}: " + "; ".join(merged)[:300], branch=branch,
                     commit=commit, merged=merged if accept else [], reverted=[] if accept else merged, **v)
            if accept:
                # This record commits the transaction. A subsequent accounting failure must not undo it.
                self.rec("loop", "integration", round=self.round_no, branch=branch, merged=merged,
                         commit=commit, verdict=v["verdict"], reason=v["reason"], result=res, tag=tag)
        except BaseException as e:
            self.abort_integration(integ, merges, merged, f"{type(e).__name__}: {e}"[:300], base_head)
            raise
        result = {"branch": branch, "merged": merged if accept else [], "conflicts": conflicts,
                  "verdict": v["verdict"], "reason": v["reason"]}
        if accept:
            for lever in merged:
                self.set_lever(lever, "merged", evidence=f"merged into {branch} in round {self.round_no} "
                               f"({commit[:8]}): {v['reason'][:200]}", merged_round=self.round_no, merged_commit=commit)
            self.record_points(res, role="ours", round_no=self.round_no, tag=tag)
            self.account(res, round_no=self.round_no, tag=tag)
            return {**result, "commit": commit, "delta_pct": v.get("paired_delta_pct", delta)}

        restored = self._rollback_integration(integ, merges, base_head)
        self.rec("loop", "integration", round=self.round_no, reverted=merged, **restored, **result)
        if len(merged) > 1:
            # Only retry the best successfully merged change. A conflict is not a winner.
            best = next(c for c in ready if c["lever"] == merged[0])
            for lever in merged[1:]:
                self.set_lever(lever, "proposed", evidence="combination failed; retest on the next baseline")
            retried = self.integrate([best], tag=f"{tag}-single")
            return {**retried, "conflicts": conflicts + retried["conflicts"], "combination_reverted": merged}
        self.set_lever(merged[0], "failed", evidence=f"passed alone, failed integrated: {v['reason']}")
        return {**result, "reverted": merged}

    def _integration_judge(self, res: dict, tag: str, src: Path) -> tuple[dict, dict]:
        if res.get("error"):
            return {"verdict": "failed", "reason": str(res["error"])[:400]}, res
        if self.spec.fidelity.accuracy_escalate_n:
            v, res = self._judge_gate_accuracy({"request": tag, "lane": "integration"}, src, res, None)
        else:
            v = self.judge(res)
        self.quality_alert(tag, v.get("alerts") or [], v["verdict"])
        return v, res

    def _complete_load(self, res: dict) -> bool:
        pts = res.get("points") or []
        conc = self.spec.workload.conc
        return (not res.get("error") and bool(pts) and len(pts) == len(conc)
                and all(isinstance(p, dict) and p.get("valid") is True and p.get("conc") in conc for p in pts)
                and sorted(p["conc"] for p in pts) == sorted(conc))

    def _integration_measurement(self, integ: Path, tag: str, base: str, ready: list[dict]) -> dict:
        saved = self._reuse_integration_result(integ, tag)
        if saved is not None:
            return saved
        first = ready[0]
        if (os.environ.get("ARC_SKIP_SINGLE_MERGE_REEVAL", "").strip() == "1" and len(ready) == 1
                and first.get("request") and self._is_ancestor(base, first["commit"])
                and agents.tree(integ) == agents.tree(integ, first["commit"])):
            path = self.dir / "jobs" / first["request"] / "result.json"
            try:
                saved = json.loads(path.read_text())
            except (OSError, ValueError):
                saved = None
            if (isinstance(saved, dict) and self._complete_load(saved)
                    and ((saved.get("code") or {}).get("engine") or {}).get("commit") in (None, first["commit"])):
                self.log(f"reusing single-winner gate {first['request']} for {tag}")
                return saved
        return self.engine_job(integ, tag=tag, diagnostic=True)

    def _confirm_integration(self, integ: Path, base: str, tag: str, first: dict, verdict: dict) -> bool:
        """Pair the original baseline and candidate with fresh, interleaved controls and candidates."""
        def score(result):
            pts = {p["conc"]: p.get("p90_intvty") for p in result.get("points") or [] if p.get("valid") is not False}
            values = [pts.get(c) for c in self.spec.workload.conc]
            if not values or not all(x and x > 0 and math.isfinite(x) for x in values):
                return None
            return _geomean(values)

        def summary(name, measurement, check):
            return {"tag": name, "score": score(measurement), **{k: check.get(k) for k in
                    ("verdict", "blocked", "reason", "accuracy", "slo", "reliability", "perf",
                     "escalated", "accuracy_stage1", "accuracy_stage2")}}

        cand = [summary(tag, first, verdict)]
        controls = []
        old = score(self.baseline())
        verdict.update(confirm_runs=cand, base_confirm=controls, baseline_score=old, paired_delta_pct=None)
        if not old or not cand[0]["score"]:
            verdict["confirmation_error"] = "incomplete initial pair"
            return False
        with self._git_lock:
            wt, _ = agents.worktree(self.rid, f"confirm-base-{base[:16]}", base, sparse=self.sparse)
        try:
            if agents.head(wt) != base:
                raise RuntimeError("confirmation baseline worktree is stale")
            for i in range(1, self.spec.integration_confirm_repeats):
                for src, name, runs in ((wt, f"{tag}-base-c{i}", controls), (integ, f"{tag}-confirm-c{i + 1}", cand)):
                    measured = self.engine_job(src, tag=name, diagnostic=True)
                    check, measured = self._integration_judge(measured, name, src)
                    runs.append(summary(name, measured, check))
                    is_cand = runs is cand
                    if (not runs[-1]["score"] or check["verdict"] == "failed"
                            or (is_cand and (check.get("blocked") or (check.get("perf") or {}).get("ttft_regression")))):
                        verdict["confirmation_error"] = f"{name} failed confirmation: {check['reason']}"
                        return False
        finally:
            with self._git_lock:
                agents.remove_worktree(wt)
        gain = (_geomean([r["score"] for r in cand]) / _geomean([old, *(r["score"] for r in controls)]) - 1) * 100
        verdict["paired_delta_pct"] = gain
        if gain <= 0:
            verdict["confirmation_error"] = f"paired integration gain {gain:+.2f}% is not positive"
            return False
        return True

    def _reuse_integration_result(self, integ: Path, tag: str) -> dict | None:
        """Crash-resume zero-waste reuse: if a detached integration job for `tag` already wrote a clean,
        complete H200 `result.json` whose engine tree SHA matches `integ` HEAD^{tree}, reuse it instead of
        burning another 30-minute H200 integration run."""
        if self.dry:
            return None
        saved_p = self.dir / "jobs" / tag / "result.json"
        if not saved_p.is_file():
            return None
        try:
            cand_res = json.loads(saved_p.read_text())
            if not isinstance(cand_res, dict) or not self._complete_load(cand_res):
                return None
            eng_commit = (((cand_res.get("code") or {}).get("engine") or {}).get("commit"))
            head_commit = agents.head(integ)
            if not eng_commit or not head_commit:
                return None
            matched = eng_commit == head_commit
            if not matched:
                t1 = subprocess.run(["git", "rev-parse", f"{eng_commit}^{{tree}}"], cwd=str(integ),
                                    capture_output=True, text=True)
                t2 = subprocess.run(["git", "rev-parse", f"{head_commit}^{{tree}}"], cwd=str(integ),
                                    capture_output=True, text=True)
                matched = (t1.returncode == 0 and t2.returncode == 0
                           and bool(t1.stdout.strip()) and t1.stdout.strip() == t2.stdout.strip())
            if matched:
                self.log(f"reusing completed H200 integration result for {tag} "
                         f"(head={head_commit[:10]}, measured={eng_commit[:10]})")
                return cand_res
        except (OSError, ValueError, subprocess.SubprocessError):
            return None
        return None

    def _rollback_integration(self, integ: Path, merges: list[str], base: str) -> dict:
        """Prefer history-preserving reverts; never close an unverified rollback."""
        reverted, failed = [], []
        try:
            expected = agents.tree(integ, base)
            for commit in reversed(merges):
                r = agents.revert_merge(integ, commit)
                if not r["ok"]:
                    failed.append(f"{commit}: {r.get('error')}")
                    break
                reverted.append(commit)
            reset = bool(failed) or agents.tree(integ) != expected
            if reset:
                agents._git("reset", "--hard", base, cwd=integ)
            if agents.tree(integ) != expected:
                raise RuntimeError(f"HEAD does not match base tree {expected}")
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            why = f"integration rollback could not restore {base}: {exc}"
            self.rec("alerts", "rollback_failed", level="critical", summary=why, base=base)
            raise Halt("rollback_failed", why) from exc
        return {"revert_commits": reverted, "revert_failed": failed, "hard_reset": reset, "restored_tree": expected}

    def abort_integration(self, integ: Path, merges: list[str], merged: list[str], why: str, base: str) -> None:
        restored = self._rollback_integration(integ, merges, base)
        states = self.lever_states()
        for lv in merged:
            if states.get(lv, {}).get("status") not in ("merged", "vetoed"):
                self.set_lever(lv, "confirmed", evidence=f"its merge in round {self.round_no} was reverted: {why}")
        self.rec("loop", "integration_aborted", round=self.round_no, base=base, reverted=merged, **restored,
                 head=agents.head(integ), why=why,
                 summary=f"round {self.round_no}: {len(merged)} merge(s) reverted before their gate finished ({why})")

    def recover_integration(self) -> None:
        """On resume: a round whose integration started but never closed (the orchestrator was killed mid-gate) has
        its recorded merges reverted, exactly as a halt would have."""
        loop = self.read("loop")
        starts = [i for i, r in enumerate(loop) if r.get("kind") == "integration_started"]
        if not starts:
            return
        i = starts[-1]
        rnd = loop[i].get("round")
        after = loop[i + 1:]
        closed = next((r for r in after if r.get("kind") in ("integration", "integration_aborted", "integration_empty")
                       and r.get("round") == rnd), None)
        if closed:
            # The loop row commits the transaction before lever-status projections are written.
            if closed.get("merged"):
                states = self.lever_states()
                for lever in closed["merged"]:
                    if states.get(lever, {}).get("status") not in ("merged", "vetoed"):
                        self.set_lever(lever, "merged", merged_round=rnd, merged_commit=closed["commit"],
                                       evidence="restored from accepted integration on resume")
            return
        merges = [r for r in after if r.get("kind") == "integration_merge" and r.get("round") == rnd]
        integ, _ = self.integration()
        keep, self.round_no = getattr(self, "round_no", 0), rnd
        try:
            self.abort_integration(integ, [m["commit"] for m in merges], [m["lever"] for m in merges],
                                   "the orchestrator stopped during the round's integration gate (found on resume)", loop[i]["base"])
        finally:
            self.round_no = keep

    def target_checkpoint(self, gaps: list[dict], ranked: list[dict], inflight: list[str]) -> dict | None:
        """A target goal the current baseline meets is recorded once, as a checkpoint, and the loop continues (the
        owner's rule: a target is never a finish line). With goal.stop_at_target the run stops there instead."""
        g = self.spec.goal
        if g.kind != "target" or g.target is None:
            return None
        t = slo.target(self.baseline().get("points") or [], g.target.model_dump(), self.spec.gpu()["usd_per_h"])
        if not t["met"]:
            return None
        what, at = slo.describe(g.target.model_dump()), ", ".join(f"c{c}" for c in t["at"])
        if not any(r.get("kind") == "target_met" for r in self.read("loop")):
            self.rec("loop", "target_met", round=self.round_no, at=t["at"], target=g.target.model_dump(),
                     summary=f"round {self.round_no}: the target ({what}) is met at {at}; "
                             + ("the run stops there (stop_at_target)" if g.stop_at_target else
                                "a checkpoint: the run continues until no scope remains, or the budget or the "
                                "timeline ends it"))
        if not g.stop_at_target:
            return None
        return {"verdict": "target_met", "reason": f"the target ({what}) is met at {at}; the owner set stop_at_target",
                "open_gaps": gaps, "open_levers": len(ranked) + len(inflight)}

    def stop_verdict(self, gaps: list[dict], ranked: list[dict], inflight: list[str], halt: Halt | None = None) -> dict | None:
        if halt is None and self.kloop.more():  # kernel gaps are still open: the run does not end
            return None
        open_levers = len(ranked) + len(inflight)
        if halt is not None:
            return {"verdict": halt.kind, "reason": str(halt), "open_gaps": gaps, "open_levers": open_levers}
        blocked = [k for k, v in self.lever_states().items() if v.get("status") == "review_blocked"]
        if blocked and not open_levers:
            return {"verdict": "review_blocked", "reason": f"{len(blocked)} confirmed lever(s) wait on review findings "
                                                           f"that an owner must accept or a lane must fix: "
                                                           + "; ".join(blocked)[:400],
                    "open_gaps": gaps, "open_levers": len(blocked), "blocked": blocked}
        if not gaps and not open_levers:
            return {"verdict": "at_floor", "reason": "every phase in every measured regime is at its floor and every "
                                                     "lever is closed", "open_gaps": [], "open_levers": 0}
        if gaps and not open_levers:
            return {"verdict": "no_open_levers", "reason": "gaps remain but no lever proposed for them is open",
                    "open_gaps": gaps, "open_levers": 0}
        return None

    def v2_kernel_loop_more(self) -> bool:
        """A stage-v2 loop that ended while its kernel loop still has rounds to run reopens on resume: run 143750's
        ended on max_rounds when rounds that measured nothing still counted (KernelLoop.rounds_measured)."""
        return self.spec.stage == "v2" and self.kloop.more()

    def p_loop_v2(self) -> tuple[dict, str]:
        """Stage v2: kernel rounds only (arc/kernel_loop.py), until the kernel loop stops on the engine as it is, or the
        budget or the timeline ends it. No lane, layout search or config search changes the engine beside it."""
        self.recover_integration()
        rounds = [r for r in self.read("loop") if r.get("kind") == "round_done"]
        self.round_no = rounds[-1]["round"] if rounds else 0
        self.kloop.record_conditions()  # a blind test's conditions and criterion, before any author round
        self.v2_traffic()
        while self.kloop.more():
            if self.spec.max_rounds is not None and self.round_no >= self.spec.max_rounds:
                return self.finish({"verdict": "max_rounds", "reason": f"max_rounds ({self.spec.max_rounds}) reached",
                                    "open_gaps": [], "open_levers": 0})
            self.round_no += 1
            try:
                self.guard()
                self.check()
                self.kloop.turn()
            except Halt as h:
                if h.kind == "stopped":
                    raise
                return self.finish({"verdict": h.kind, "reason": str(h), "open_gaps": [], "open_levers": 0})
            self.rec("loop", "round_done", round=self.round_no, summary=f"stage v2: kernel round {self.round_no} done")
            self.v2_benchmark()
        self.v2_benchmark(final=True)
        stop = self.kloop.last("stop") or {}
        return self.finish({"verdict": stop.get("verdict") or "kernel_loop_stopped",
                            "reason": stop.get("reason") or "the kernel loop has nothing more to do on this engine",
                            "open_gaps": [], "open_levers": 0, "kernel_open": stop.get("open") or [],
                            "kernel_closed": stop.get("closed") or []})

    def v2_traffic(self) -> None:
        """Before the first kernel round: how the served traffic splits the GPUs' time between prompt reading and
        decoding, from the v0 point (input and output tokens per second, prefix-cache hit rate) and the engine phase's
        prompt chunks (shallow and at depth: their times), so prompt-reading and decode kernels rank in seconds lost per
        hour of that traffic (KernelLoop.share_from). Once; recorded with its inputs, or with why it was not computed."""
        if self.kloop.last("traffic_share"):
            return
        src = self.spec.kernel_loop.traffic_from
        if src:  # the fixed benchmark's own measured traffic: decode and prompt time by users and context
            why = f"{src} has no traffic cells"
            try:
                traffic = json.loads(Path(src).read_text())
                cells = kernel_loop.accounting_cells(traffic)
            except (OSError, ValueError, KeyError, IndexError) as e:
                cells, why = [], f"{src} could not be read: {type(e).__name__}: {e}"[:300]
            if cells:
                dec = sum(c["share"] for c in cells if c["kind"] == "decode")
                pre = sum(c["share"] for c in cells if c["kind"] == "prompt")
                self.kloop.rec("traffic_share", source=src, cells=cells, prefill_share=round(pre, 4), shares={},
                               idle_share=traffic.get("idle_share"), basis=traffic.get("basis"), summary=(
                                   f"traffic split from the fixed benchmark's measured traffic ({Path(src).name}): decode "
                                   f"{100 * dec:.1f}%, prompt reading {100 * pre:.1f}% of busy time, in {len(cells)} cells "
                                   "by users and context; each regime of the step profile takes its nearest cells"))
                return
            self.kloop.rec("traffic_share", prefill_share=None, shares={}, why=why, summary=f"traffic split: {why}; "
                           "the v0 point and the prompt chunks instead")
        v0 = [r for r in self.read("benchmark") if r.get("kind") == "v0_point" and r.get("point")]
        step = (self.result("engine") or {}).get("step") or {}
        pf = step.get("prefill") or {}
        chunks = ([{"name": f"prefill {int(pf['tokens'])} tok", "tokens": pf["tokens"], "depth": 0, "wall_ms": pf["wall_ms"]}]
                  if pf.get("wall_ms") and pf.get("tokens") else []) + [p for p in step.get("prefills") or [] if p.get("wall_ms")]
        if not v0 or not chunks:
            self.kloop.rec("traffic_share", prefill_share=None, shares={}, why="no v0 point" if not v0 else
                           "no prompt chunk in the engine phase's measurement",
                           summary="traffic split not computed: the loop's default weights (prompt reading 0.2)")
            return
        got = self.kloop.share_from(v0[-1]["point"], int(v0[-1]["conc"]), chunks, self.spec.hardware.count)
        self.kloop.rec("traffic_share", **{**got, "shares": got.get("shares") or {}}, summary=(
            f"traffic split at {got['conc']} users: prompt reading {100 * got['prefill_share']:.1f}% of the GPUs' time "
            f"(uncached {got['uncached_tok_s']:,.0f} prompt tokens/s; chunks " + ", ".join(
                f"{c['name']} {c['wall_ms']} ms" for c in got["chunks"]) + ")" if got.get("prefill_share") is not None else
            f"traffic split not computed: {got.get('why')}; the loop's default weights"))

    def v0_metrics(self, integ: Path) -> None:
        """Stage v0's metrics (docs/benchmark_fixed.md, "v0 metrics"): the fixed benchmark's harness, trace and time, at
        spec.v0_loads in the file's order, one load per job (a fresh server), the engine as its named setting runs it with
        speculative decoding off and prefix caching on (the lead's decision, 2026-12-03: with it off the harness's warm-up
        could not finish). Each point goes to the `benchmark` stream as `v0_point`; never shown next to the fixed
        benchmark. No profiler and no tracer in these jobs (profile off): they are benchmarks, not kernel tests. Once per
        load; a failed load is recorded and the stage goes on."""
        from arc import fixed_benchmark as fb
        commit = agents.head(integ)
        done = {r.get("conc") for r in self.read("benchmark") if r.get("kind") == "v0_point" and not r.get("error")}
        secs = int(fb.settings()["seconds"])
        for c in fb.order(list(self.spec.v0_loads)):
            if c in done:
                continue
            self.check()
            tag = f"v0-c{c}"
            res = self.job("resin", {"conc": [c], "duration_s": secs, "resin_src": str(integ), "diagnostic": False,
                                     "skip_accuracy": True, "benchmark": "v0", "job_suffix": tag, "profile": False,
                                     "engine_config": {"draft_tokens": 0, "prefix_cache": True},
                                     "layout": steering.deployed_plan(self.rid),
                                     **({"setting": self.spec.setting} if self.spec.setting else {})}, tag)
            pt = (res.get("points") or [None])[0]
            ec = res.get("engine_config") or {}
            self.rec("benchmark", "v0_point", tag=tag, conc=c, commit=commit, point=pt, error=res.get("error"),
                     draft_tokens=ec.get("draft_tokens"), prefix_cache=ec.get("prefix_cache"),
                     named_setting=res.get("named_setting"),
                     summary=(f"v0 metrics, {c} users (speculative decoding {'off' if not ec.get('draft_tokens') else 'ON'}, "
                              f"prefix caching {'on' if ec.get('prefix_cache') else 'off'}): " + (
                                  f"error: {str(res.get('error'))[:200]}" if res.get("error") or not pt else
                                  f"{pt.get('tput_per_gpu')} tok/s per GPU, TTFT p50/p90 {pt.get('p50_ttft')}/"
                                  f"{pt.get('p90_ttft')} s, ITL p50/p90 {pt.get('p50_itl')}/{pt.get('p90_itl')}, "
                                  f"valid {pt.get('valid')}"))[:600])

    def v2_benchmark(self, final: bool = False) -> None:
        """Stage v2's end-to-end check (docs/v2_deepseek.md): after the kernel loop's first kept kernel, and at the stage's
        end, the fixed benchmark's loads in spec.kernel_loop.benchmark_loads, in the file's order, on stock (the engine
        phase's commit) and on the integration head: the product's engine job on the run's standard workload, one load per job (a fresh server),
        the golden acceptance length forced on both, back to back. Each point goes to the `benchmark` stream; a kernel
        test is never shown next to it. Once per commit and load."""
        from arc import fixed_benchmark as fb
        loads = self.spec.kernel_loop.benchmark_loads
        if not loads or not any(r["verdict"] == "merged" for r in self.kloop.recs("task_done")):
            return
        if not final and any(r.get("kind") == "fixedbench_point" and r.get("role") == "kept" for r in self.read("benchmark")):
            return  # once after the first kept kernel, then at the stage's end
        integ, _ = self.integration()
        pair = (("stock", (self.result("engine") or {}).get("engine_commit")), ("kept", agents.head(integ)))
        secs = int(fb.settings()["seconds"])
        done = {r.get("tag") for r in self.read("benchmark") if r.get("kind") == "fixedbench_point"}
        for c in fb.order(list(loads)):
            for role, commit in pair:
                tag = f"fixedbench-c{c}-{role}-{str(commit)[:10]}"
                if not commit or tag in done:
                    continue
                self.check()
                wt, _ = agents.worktree(self.rid, f"bench-{str(commit)[:10]}", commit, sparse=self.sparse)
                res = self.job("resin", {**fb.resin_load(self.spec.model, c, secs), "resin_src": str(wt), "job_suffix": tag,
                                         "layout": steering.deployed_plan(self.rid),
                                         **({"setting": self.spec.setting} if self.spec.setting else {})}, tag)
                pt = (res.get("points") or [None])[0]
                self.rec("benchmark", "fixedbench_point", tag=tag, role=role, commit=commit, conc=c, point=pt,
                         acceptance_forced=fb.forced_al(self.spec.model, "fixed"), error=res.get("error"),
                         named_setting=res.get("named_setting"),
                         summary=(f"fixed benchmark, {c} users, {role} {str(commit)[:10]}: " + (
                             f"error: {str(res['error'])[:200]}" if res.get("error") or not pt else
                             f"{pt.get('tput_per_gpu')} tok/s per GPU, p90 interactivity {pt.get('p90_intvty')}, "
                             f"p90 TTFT {pt.get('p90_ttft')} s, valid {pt.get('valid')}"))[:600])

    def finish(self, stop: dict) -> tuple[dict, str]:
        self.rec("loop", "stop", round=self.round_no, **stop)
        n = len(stop.get("open_gaps") or [])
        return stop, f"{stop['verdict']}: {stop['reason']}" + (f"; {n} open gaps" if n else "")

    def _report_result(self, bar: list[dict], first: dict, last: dict, stop: dict) -> list[str]:
        """The headline: measured points only, each load against the reference's own point at that load, and the
        goal stated as the run's spec states it."""
        g = self.spec.goal
        if g.kind == "pareto":
            goal = f"at least {g.factor:g}x the reference's throughput per GPU at the same interactivity"
        else:
            hit = [r for r in self.read("loop") if r.get("kind") == "target_met"]
            goal = f"the target: {slo.describe(g.target.model_dump())}; " + (
                f"met in round {hit[0]['round']} at {', '.join(f'c{c}' for c in hit[0]['at'])} (a checkpoint; "
                + ("the run stopped there, as the owner set" if g.stop_at_target else "the run continued") + ")"
                if hit else "not met")
        out = ["## Result (measured)", "", f"**{stop.get('verdict')}**: {stop.get('reason')}.", "",
               f"Goal: {goal}. Stopping rule: {STOP_RULE}", "",
               "Every number below was measured on the run's GPUs under the load harness; none is predicted. The "
               "template column is round 0: Resin main with every capability the registry turned on (credited to "
               "the template, below); the gain from it to the last column is this run's merged changes.", "",
               "| users | reference | template engine (round 0) | after the run's changes | throughput x | "
               "interactivity x | goal |", "|---|---|---|---|---|---|---|"]
        f = lambda p: f"{p['tput_per_gpu']:,.0f} tok/s/GPU at {p['p90_intvty']:.0f} tok/s/user" if (p and p.get("tput_per_gpu") is not None and p.get("p90_intvty") is not None) else "-"  # noqa: E731
        eng = [r for r in self.read("reference") if r.get("kind") == "reference_engine"]
        bar_draft = bool(eng and eng[-1].get("bar_serve_args"))
        ours_draft = int(((self.result("engine") or {}).get("engine_config") or {}).get("draft_tokens") or 0)
        ctx_bar, ctx_ours = self._served_contexts()
        same_ctx = not (ctx_bar and ctx_ours and ctx_bar != ctx_ours)
        if not same_ctx:  # a different context replays a different set of traces: not the same workload
            out[-2:-2] = [f"Not like for like: the reference's bar served a {ctx_bar:,}-token context and our engine "
                          f"{ctx_ours:,}; the goal column is withheld.", ""]
        like = not (ours_draft and not bar_draft) and same_ctx
        if not like:  # never a drafter-on engine against a drafter-off bar as the headline (the lead, 2026-12-02)
            out[-2:-2] = [f"Not like for like: our engine decodes with a drafter ({ours_draft} draft tokens), the "
                          "reference's bar without one. The goal column is withheld until our engine is measured "
                          "without its drafter at the same loads.", ""]
        elif bar_draft and not ours_draft:
            out[-2:-2] = ["The reference's bar decodes with the model's published drafter and our engine does not: "
                          "the comparison is conservative for us.", ""]
        for b in bar:
            c, o = b["conc"], last.get(b["conc"])
            if o and b.get("tput_per_gpu") and b.get("p90_intvty"):
                tx, ix = o["tput_per_gpu"] / b["tput_per_gpu"], o["p90_intvty"] / b["p90_intvty"]
                met = (_goal_label(tx, ix, g.factor) if like else "withheld (not like for like)") \
                    if g.kind == "pareto" else self._target_cell(o, c)
                row = f"| {c} | {f(b)} | {f(first.get(c))} | {f(o)} | {tx:.2f}x | {ix:.2f}x | {met} |"
            else:
                row = f"| {c} | {f(b)} | {f(first.get(c))} | {f(o)} | - | - | not measured |"
            out.append(row)
        no_bar = (self.result("calibration") or {}).get("no_bar")
        if not bar and no_bar:
            out += [f"| {c} | - | {f(first.get(c))} | {f(last.get(c))} | - | - | no bar |" for c in sorted(last)]
            out += ["", f"No performance bar: {no_bar}."]
        return out

    def _target_cell(self, p: dict, conc: int) -> str:
        """The goal column of a target goal: met or what it misses, at the target's load point (any, if unset)."""
        t = self.spec.goal.target
        if t.conc is not None and t.conc != conc:
            return "-"
        m = slo.misses(p, t.limits(), self.spec.gpu()["usd_per_h"])
        return "met" if not m else "missed: " + "; ".join(m)

    def _report_slo(self, last: dict) -> list[str]:
        """The user's SLO at each load point of the last measurement (nothing when no SLO limit is set)."""
        lim = self.spec.slo.limits()
        if not lim or not last:
            return []
        out = ["", "## SLO at each load point (measured)", "", f"SLO: {slo.describe(lim, where=False)}.", "",
               "| users | SLO |", "|---|---|"]
        for c in sorted(last):
            m = slo.misses(last[c], lim, self.spec.gpu()["usd_per_h"])
            out.append(f"| {c} | {'met' if not m else 'missed: ' + '; '.join(m)} |")
        return out

    def _served_contexts(self) -> tuple[int | None, int | None]:
        """The context each engine served: the bar's --max-model-len, our engine's configured context."""
        bar = reuse.served_context(self.result("calibration")) or reuse.served_context(self.result("reference"))
        ours = ((self.result("engine") or {}).get("engine_config") or {}).get("context")
        return bar, (int(ours) if ours else None)

    def _report_context(self, bar: list[dict], last: dict) -> list[str]:
        """The served context of both engines and how many traces each skipped as longer than it, per load
        (the lead: always stated, whatever the setting)."""
        ctx_bar, ctx_ours = self._served_contexts()
        if not bar and not last:
            return []
        n = lambda v: f"{v:,}" if isinstance(v, int) else "not recorded"  # noqa: E731
        out = ["", "## Served context and skipped traces (measured)", "",
               f"- Reference bar: {n(ctx_bar)} tokens; our engine: {n(ctx_ours)} tokens"
               + (" (the same)." if ctx_bar and ctx_bar == ctx_ours else "."),
               "- A trace longer than the served context is skipped by the harness (context_overflow) and not "
               "measured.", "", "| users | reference: requests, skipped | ours: requests, skipped |", "|---|---|---|"]
        cell = lambda p: (f"{p.get('requests', '-')}, {p.get('context_overflow', 0) or 0}" if p else "-")  # noqa: E731
        for b in bar:
            out.append(f"| {b['conc']} | {cell(b)} | {cell(last.get(b['conc']))} |")
        return out

    def _report_deployment(self) -> list[str]:
        """What was deployed, and what the planner predicted for it, labelled as a prediction."""
        from arc import runs as views
        plan = self.result("plan") or {}
        if not plan:
            return []
        out = ["", "## Deployment", "",
               f"- {plan.get('label') or plan.get('chosen')} on {plan.get('gpus') or self.spec.hardware.count} GPU(s), "
               f"chosen by the {plan.get('chosen_by') or 'planner'}."]
        p = plan.get("at_slo") or {}
        if p.get("tput_per_gpu"):
            out.append(f"- Planner's prediction (not a measurement): {p['tput_per_gpu']:,.0f} tok/s/GPU at "
                       f"{p.get('p90_intvty', 0):.0f} tok/s/user p90, first token {p.get('p90_ttft', 0):.2f} s, at "
                       f"{p.get('conc')} users" + ("; extrapolated past measured hardware" if plan.get("extrapolated")
                                                    else "") + ".")
        try:
            pj = json.loads((self.dir / "artifacts" / "plan.json").read_text())
        except (OSError, ValueError):
            pj = {}
        out += [f"- Plan erratum: {e}" for e in views.plan_errata(self.rid, pj, self.result("feasibility"))]
        return out

    def _report_fidelity(self, states: dict) -> list[str]:
        """Accuracy and numerics as measured, the reference's next to ours."""
        ref, eng = self.result("reference") or {}, self.result("engine") or {}
        ra, ea = ref.get("accuracy") or {}, eng.get("accuracy") or {}
        out = ["", "## Fidelity (measured)", ""]
        if ra.get("acc") is not None:
            out.append(f"- {str(ra.get('eval', 'accuracy')).upper()} (n={ra.get('n')}): reference {ra['acc']:.3f}"
                       + (f", template engine {ea['acc']:.3f}" if ea.get("acc") is not None else "")
                       + (f" (stderr {ra.get('stderr'):.3f})" if ra.get("stderr") else "") + ".")
        fid = eng.get("fidelity") or {}
        if fid:
            out.append(fidelity_line(fid, self.spec.fidelity.threshold))
        merged = sum(1 for v in states.values() if v.get("status") == "merged")
        lost = sum(1 for v in states.values() if v.get("status") == "rejected"
                   and "fidelity" in str(v.get("evidence") or ""))
        out.append((f"- {merged} change(s) merged, each judged against the engine as it was before that change. That does "
                    "not show the engine matches the reference." if merged else "- No change was merged.")
                   + f" {lost} change(s) were rejected for fidelity.")
        return out

    # ---- release: docs/deploy.md ------------------------------------------------------------------------------
    def p_release(self) -> tuple[dict, str]:
        """The gated engine as a versioned release (arc/release.py), deployed behind auth and checked ready. Nothing
        gated, or release.deploy off: the record says why and nothing is deployed."""
        rel = release.build(self.rid, self.spec, self.read)
        if not rel["deployable"]:
            self.rec(release.STREAM, "release_built", **rel, summary=f"nothing to release: {rel['why']}"[:600])
            return {"version": None, "deployed": False, "why": rel["why"]}, f"nothing released: {rel['why']}"
        v = rel["version"]
        d = self.dir / "releases" / v
        d.mkdir(parents=True, exist_ok=True)
        (d / "release.json").write_text(json.dumps(rel, indent=1, sort_keys=True, default=str) + "\n")
        if v not in release.state(self.read)["built"]:
            self.rec(release.STREAM, "release_built", **rel, summary=(
                f"release {v}: engine {rel['engine_commit'][:12]} from the {rel['source']}, {len(rel['gates'])} gate(s) "
                f"passed, checkpoint {str(rel['checkpoint_revision'])[:12]}"))
        if not self.spec.release.deploy:
            return ({"version": v, "deployed": False, "why": "release.deploy is off"},
                    f"release {v} recorded; not deployed (release.deploy is off)")
        try:
            out = self.deploy(v)
        except Halt as h:  # the budget, the timeline or a stop: the release is recorded, not deployed
            if h.kind == "ledger_tampered":
                raise
            self.rec("decisions", "decision", summary=f"Release {v} was not deployed: {h.kind}: {h}"[:600])
            out = {"deployed": False, "why": f"{h.kind}: {h}"}
        return ({"version": v, **{k: out.get(k) for k in ("deployed", "mode", "url", "why", "simulated")}},
                f"release {v}: " + (f"{out['mode']} deploy ready at {out.get('url')}" if out.get("deployed")
                                     else f"not deployed: {out.get('why')}"))

    def _serving(self, rel: dict, src: Path, interruptible: bool = True) -> dict:
        """Deploy one release's app (dry runs: simulated) and probe it: liveness, auth and readiness. Interruptible:
        an operator's rollback arriving during the probes ends it (release.RollbackWins)."""
        app = release.app_for(rel["version"])
        if self.dry:
            return {"url": f"https://{app}.dry.invalid", "simulated": True,
                    "checks": {"ok": True, "simulated": True, "liveness": {"ok": True}, "auth": {"ok": True},
                               "ready": {"ok": True}}}
        try:
            auth = release.serving_auth(ROOT / "state" / "serve_auth.json")
            tree = release.launcher_tree(rel)  # the launcher the release was made with, a rollback's included
        except (OSError, ValueError, KeyError) as e:
            return {"error": f"not deployed: {e}"[:500]}
        rel_file = self.dir / "releases" / rel["version"] / "release.json"
        g, fp = GPUS[self.spec.hardware.gpu], auth.how
        held = self.dir / "releases" / rel["version"] / "lease.json"  # a process of its own holds the GPU lease
        try:
            holder.acquire(app, f"run-{self.rid}-serve-{rel['version']}", self.spec.hardware.count, held, 3600,
                           stop=self.stop_requested)
        except (TimeoutError, InterruptedError) as e:
            return {"error": f"not deployed: {e}"[:500], "token": fp}
        try:
            dep = release.modal_deploy(rel_file, src, f"{g['modal']}:{self.spec.hardware.count}", tree,
                                       env={"ARC_SERVE_MIN": "1"})  # up until it is stopped: the lease is held either way
        finally:
            holder.deployed(held)
        if dep["rc"] != 0 or not dep["url"]:
            return {"error": f"modal deploy failed (rc {dep['rc']}): {dep['tail'][-400:]}", "token": fp}
        r = self.spec.release
        checks = release.wait_ready(dep["url"], auth, self.spec.model, r.ready_timeout_s, r.probe_interval_s,
                                    sleep=self._probe_sleep if interruptible else time.sleep)
        return {"url": dep["url"], "checks": checks, "token": fp}

    def _probe_sleep(self, s: float) -> None:
        """A wait between readiness probes: a stop and an operator's rollback still apply (a rollback always wins)."""
        deadline = time.time() + s
        while time.time() < deadline:
            if self.stop_requested():
                raise Halt("stopped", "stop requested while a release was being checked")
            if self.pending_rollbacks():
                raise release.RollbackWins()
            time.sleep(min(2.0, max(0.0, deadline - time.time())))

    def deploy(self, version: str) -> dict:
        """Deploy a built release on its engine line: the line's first deploy is a full deploy behind the readiness
        check; every later one starts as a canary (docs/live_loop.md section 5). One at a time per line; an
        operator's rollback that arrives meanwhile ends it and runs next."""
        self.check(self.job_cost("release"))  # before the line's lock: check() serves rollbacks, which take it
        rel = release.state(self.read)["built"][version]
        with release.line_lock(rel["line"]):
            out = self._deploy_locked(version, rel)
        if out.get("superseded"):
            self.serve_rollbacks()
        return out

    def _deploy_locked(self, version: str, rel: dict) -> dict:
        st = release.state(self.read)
        if st["in_progress"]:  # we hold the run and the line: a deploy left open was cut off by a restart
            self.rec(release.STREAM, "deploy_superseded", deploy=st["in_progress"]["deploy"],
                     version=st["in_progress"].get("version"), reason="the orchestrator restarted during it")
        if st["current"] == version:
            return {"deployed": True, "mode": "current", "url": (st["ready"].get(version) or {}).get("url"),
                    "why": "already the line's current release"}
        mode = "full" if not st["current"] else "canary"
        dep = f"d{sum(1 for r in self.read(release.STREAM) if r.get('kind') == 'deploy_started') + 1}"
        self.rec(release.STREAM, "deploy_started", deploy=dep, version=version, line=rel["line"], mode=mode,
                 app=release.app_for(version), summary=f"{mode} deploy of {version} started")
        src, _ = agents.worktree(self.rid, f"release-{version}", rel["engine_commit"], sparse=self.sparse)
        try:
            out = self._serving(rel, src)
        except release.RollbackWins:
            self.rec(release.STREAM, "deploy_superseded", deploy=dep, version=version,
                     reason="an operator's rollback arrived during the deploy (a rollback always wins)")
            if not self.dry:
                release.modal_stop(release.app_for(version))
            return {"deployed": False, "mode": mode, "why": "superseded by a rollback", "superseded": True}
        except Halt as h:  # a stop during the checks: end the deploy and stop its app, which was never shown ready
            self.rec(release.STREAM, "deploy_superseded", deploy=dep, version=version,
                     reason=f"the run halted during the deploy ({h.kind}: {h})"[:600])
            if not self.dry:
                release.modal_stop(release.app_for(version))
            raise
        ok = bool((out.get("checks") or {}).get("ok"))
        if not ok:
            checks = out.get("checks") or {}
            why = out.get("error") or "; ".join(f"{k} failed ({c.get('why') or c.get('status')})"
                                                for k in ("liveness", "auth", "ready")
                                                for c in [checks.get(k) or {}] if not c.get("ok"))
            stopped = release.modal_stop(release.app_for(version)) if out.get("url") and not self.dry else None
            self.rec(release.STREAM, "deploy_failed", deploy=dep, version=version, url=out.get("url"),
                     checks=out.get("checks"), reason=why[:600], stopped=stopped, summary=f"deploy of {version} "
                     f"failed: {why}"[:600])
            self.rec("alerts", "deploy", **release.alert(
                "deploy", "critical", version, f"Deploy of {version} failed", why[:600], url=out.get("url"),
                checks=out.get("checks"), mode=mode, outcome="failed", alert_id=self._alert_id("deploy")))
            return {"deployed": False, "mode": mode, "why": why}
        self.rec(release.STREAM, "deploy_ready", deploy=dep, version=version, url=out["url"], checks=out["checks"],
                 mode=mode, token=out.get("token"), simulated=bool(out.get("simulated")),
                 summary=f"{version} ready at {out['url']}" + (" (simulated)" if out.get("simulated") else ""))
        if mode == "full":
            self.rec(release.STREAM, "current", line=rel["line"], version=version, previous=None,
                     reason="the line's first deploy", summary=f"{version} is the line's current release")
        else:  # the router applies the share; promotion waits for lane L2's windows (release.canary_step)
            self.rec(release.STREAM, "canary_started", line=rel["line"], version=version, against=st["current"],
                     share=None, cap=self.spec.release.canary_max_share, k=self.spec.release.windows_k,
                     state="collecting", summary=f"{version} is a canary against {st['current']}: collecting "
                                                 "live windows before it can be promoted")
        self.rec("alerts", "deploy", **release.alert(
            "deploy", "info", version, f"{version} deployed ({mode})" + (" (simulated)" if out.get("simulated")
                                                                          else ""),
            f"{mode} deploy of engine {rel['engine_commit'][:12]} is ready at {out['url']}", url=out["url"],
            checks=out["checks"], mode=mode, outcome="ready", alert_id=self._alert_id("deploy")))
        return {"deployed": True, "mode": mode, "url": out["url"], "simulated": bool(out.get("simulated"))}

    def end_canary(self, version: str, promote: bool, why: str, by: str = "the live loop", windows: list | None = None,
                   flip=None) -> dict:
        """End a canary: promote it (the line's pointer moves to it) or take it out (the pointer stays, and it is a
        rollback on the record). `flip(current)` moves the traffic, before any app is stopped. The side that lost is
        stopped and stays redeployable from its artifact."""
        st = release.state(self.read)
        rel, cur = st["built"][version], st["current"]
        with release.line_lock(rel["line"]):
            now = release.state(self.read)
            if not now["canary"] or now["canary"]["version"] != version:
                return {"ok": False, "why": f"{version} is not the line's canary"}
            if self.pending_rollbacks() and promote:  # an operator's rollback always wins over a promotion
                promote, why = False, "an operator's rollback arrived before the promotion (a rollback always wins)"
            keep, lose = (version, cur) if promote else (cur, version)
            if flip:
                flip(keep)
            self.rec(release.STREAM, "canary_ended", line=rel["line"], version=version, against=cur,
                     result="promoted" if promote else "rolled_back", why=why[:600], by=by,
                     windows=len(windows or []),
                     summary=f"canary {version} {'promoted' if promote else 'rolled back'}: {why}"[:600])
            if promote:
                self.rec(release.STREAM, "current", line=rel["line"], version=version, previous=cur,
                         reason=f"canary promoted: {why}"[:600], summary=f"{version} is the line's current release")
                self.rec("alerts", "deploy", **release.alert(
                    "deploy", "info", version, f"{version} promoted", why[:600], from_version=cur, to_version=version,
                    url=(st["ready"].get(version) or {}).get("url"), mode="promote", outcome="ready",
                    alert_id=self._alert_id("deploy")))
            else:
                checks = {"ok": True, "simulated": True} if self.dry else self._look(cur)
                self.rec(release.STREAM, "rollback_done", request=None, from_version=version, to_version=cur,
                         reason=why[:600], by=by, url=(st["ready"].get(cur) or {}).get("url"), checks=checks)
                aid = self._alert_id("rollback")
                self.rec("alerts", "rollback", **release.alert(
                    "rollback", "critical", cur, f"Canary {version} rolled back", why[:600], from_version=version,
                    to_version=cur, reason=why[:600], by=by, outcome="done", alert_id=aid))
                if checks.get("ok"):
                    self.rec("alerts", "rollback_serving", alert=aid, version=cur, checks=checks)
            stopped = None if self.dry else release.modal_stop(release.app_for(lose))
            self.rec(release.STREAM, "release_stopped", version=lose, stopped=stopped,
                     summary=f"{lose}'s app is stopped; its artifact stays, so a rollback to it redeploys it")
        return {"ok": True, "result": "promoted" if promote else "rolled_back", "current": keep, "stopped": lose}

    def _look(self, version: str) -> dict:
        """One look at a deployed release: alive, refusing anonymous requests, answering."""
        url = (release.state(self.read)["ready"].get(version) or {}).get("url")
        if not url:
            return {"ok": False, "error": "it was never ready"}
        try:
            return release.check(url, release.serving_auth(ROOT / "state" / "serve_auth.json"), self.spec.model)
        except Exception as e:  # noqa: BLE001 - a look that failed is not an answer
            return {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}

    def _alert_id(self, kind: str) -> str:
        """`<kind>-<n>`, n counting this run's alerts of that kind: what a later record names to resolve one."""
        return f"{kind}-{1 + sum(1 for r in self.read('alerts') if r.get('kind') == kind)}"

    def pending_rollbacks(self) -> list[tuple[int, dict]]:
        """Operators' rollback requests (control stream) not acted on yet, by their position in the stream."""
        done = {r.get("request") for r in self.read(release.STREAM) if r.get("kind") in ("rollback_done",
                                                                                          "rollback_failed")}
        return [(i, r) for i, r in enumerate(self.read("control"))
                if r.get("kind") == "rollback_requested" and i not in done]

    def serve_rollbacks(self) -> None:
        for i, r in self.pending_rollbacks():
            self.rollback(str(r.get("version")), str(r.get("reason") or ""), str(r.get("by") or "operator"),
                          request=i)

    def rollback(self, version: str, reason: str, by: str, request: int | None = None) -> dict:
        """Make a release the line's current one again, by id: it is checked ready first (and redeployed from its
        artifact if its app no longer answers). Ends a deploy in progress: a rollback always wins."""
        st = release.state(self.read)
        if version not in st["built"]:
            self.rec(release.STREAM, "rollback_failed", request=request, to_version=version, reason=reason, by=by,
                     why=f"no release {version} in this run")
            return {"ok": False, "why": f"no release {version} in this run"}
        rel = st["built"][version]
        with release.line_lock(rel["line"]):
            st = release.state(self.read)
            frm = st["current"]
            if st["in_progress"]:
                ip = st["in_progress"]
                self.rec(release.STREAM, "deploy_superseded", deploy=ip["deploy"], version=ip.get("version"),
                         reason=f"rollback to {version} requested by {by} (a rollback always wins)")
            url = (st["ready"].get(version) or {}).get("url")
            if self.dry:
                checks = {"ok": True, "simulated": True}
            else:
                checks = {"ok": False}
                try:
                    auth = release.serving_auth(ROOT / "state" / "serve_auth.json")
                    if url:
                        checks = release.check(url, auth, self.spec.model)
                        # A stopped app and one that is starting both answer 503 (seen live on 2026-12-03), so Modal is
                        # asked which it is: a starting one is waited for, a stopped one is deployed again at once.
                        if not checks.get("ok") and release.app_running(release.app_for(version)):
                            r = self.spec.release
                            checks = release.wait_ready(url, auth, self.spec.model, r.ready_timeout_s,
                                                        r.probe_interval_s)
                    if not checks.get("ok"):  # its app was stopped (404) or never answered: deploy it from its artifact
                        src, _ = agents.worktree(self.rid, f"release-{version}", rel["engine_commit"], sparse=self.sparse)
                        out = self._serving(rel, src, interruptible=False)
                        url, checks = out.get("url"), out.get("checks") or {"ok": False, "error": out.get("error")}
                except (OSError, ValueError, KeyError) as e:
                    checks = {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
            if not checks.get("ok"):
                why = f"{version} did not pass its readiness check: {json.dumps(checks, default=str)[:300]}"
                self.rec(release.STREAM, "rollback_failed", request=request, from_version=frm, to_version=version,
                         reason=reason, by=by, why=why)
                self.rec("alerts", "rollback", **release.alert(
                    "rollback", "critical", version, f"Rollback to {version} failed", why, from_version=frm,
                    to_version=version, reason=reason, by=by, outcome="failed", alert_id=self._alert_id("rollback")))
                return {"ok": False, "why": why}
            self.rec(release.STREAM, "current", line=rel["line"], version=version, previous=frm,
                     reason=f"rollback: {reason}", summary=f"rolled back from {frm} to {version}: {reason}"[:600])
            self.rec(release.STREAM, "rollback_done", request=request, from_version=frm, to_version=version,
                     reason=reason, by=by, url=url, checks=checks)
            aid = self._alert_id("rollback")
            self.rec("alerts", "rollback", **release.alert(
                "rollback", "critical", version, f"Rolled back to {version}",
                f"from {frm or 'nothing deployed'} to {version}, by {by}: {reason}"[:600], from_version=frm,
                to_version=version, reason=reason, by=by, url=url, outcome="done", alert_id=aid))
            # lane P: only this record, the restored engine seen serving, resolves the rollback alert
            self.rec("alerts", "rollback_serving", alert=aid, version=version, checks=checks)
            return {"ok": True, "from_version": frm, "to_version": version, "url": url}

    def _report_release(self) -> list[str]:
        """The release this run produced: its id, what it is, where it serves, and every deploy and rollback."""
        recs = self.read(release.STREAM)
        if not recs:
            return []
        st = release.state(self.read)
        out = ["", "## Release", ""]
        for v, r in st["built"].items():
            out.append(f"- `{v}`: engine commit {r['engine_commit'][:12]} ({r.get('source')}), checkpoint "
                       f"{str(r.get('checkpoint_revision'))[:12]}, settings `{json.dumps(r.get('engine_settings'), sort_keys=True)[:200]}`; "
                       f"{len(r.get('gates') or [])} gate(s) passed. {release.SERVE_NOTE}")
        none = [r for r in recs if r.get("kind") == "release_built" and not r.get("version")]
        if none and not st["built"]:
            out.append(f"- Nothing was released: {none[-1].get('why')}")
        if st["current"]:
            url = (st["ready"].get(st["current"]) or {}).get("url")
            out.append(f"- Serving: `{st['current']}` at {url}, behind Modal proxy auth (requests need the Modal-Key "
                       "and Modal-Secret headers); scales to zero, so the first request after 15 idle minutes waits "
                       "for a cold start" + (" (simulated: a dry run deploys nothing)" if self.dry else "") + ".")
        for h in st["history"]:
            if h["kind"] == "deploy_failed":
                out.append(f"- {str(h.get('t'))[:19]} deploy of `{h.get('version')}` failed: {h.get('reason')}")
            elif h["kind"] == "rollback_done":
                out.append(f"- {str(h.get('t'))[:19]} rolled back from `{h.get('from_version')}` to "
                           f"`{h.get('to_version')}`: {h.get('reason')}")
        return out

    def _report_targets(self, ours: list[dict]) -> list[str]:
        """Every target of the spec (arc/targets.py) with its matching measurement and percent of target, or why none."""
        from arc import targets
        if not self.spec.targets:
            return []
        rows = targets.evaluate([t.model_dump() for t in self.spec.targets], ours, model=self.spec.model,
                                gpu=self.spec.hardware.gpu, count=self.spec.hardware.count,
                                workload=self.spec.workload.model_dump(exclude={"trace_jsonl"}))
        out = ["## Targets (published numbers this run is measured against)", "",
               f"Percent of target: measured / target when higher is better, target / measured when lower is better; "
               f"met at {targets.PASS_PCT:g}%.", "",
               "| Metric | Users | Target | Measured | Percent | Met | Source |", "|---|---|---|---|---|---|---|"]
        for r in rows:
            t = r["target"]
            got = "no measurement matches: " + r["no_match"] if r["no_match"] else f"{r['measured']:g} {t['unit']}"
            out.append(f"| {t['metric']} | {t['users']} | {t['value']:g} {t['unit']} | {got} | "
                       f"{'' if r['percent'] is None else str(r['percent']) + '%'} | {'yes' if r['met'] else 'no'} | "
                       f"{t['source']} ({t['date']}) |")
        return out + [""]

    def _report_v0(self, ours: list[dict], bar: list[dict] | None = None) -> list[str]:
        """Stage v0's numbers (docs/benchmark_fixed.md's list), each from the engine job's saved point."""
        eng = self.result("engine") or {}
        ec = eng.get("engine_config") or {}
        out = ["## Stage v0: measured", "",
               f"- Engine commit {eng.get('engine_commit')}, settings asked for: `{json.dumps(ec, sort_keys=True)[:400]}`",
               f"- Prefix caching {'on' if ec.get('prefix_cache') else 'off'}, speculative decoding "
               f"{'on (' + str(ec.get('draft_tokens')) + ' tokens)' if ec.get('draft_tokens') else 'off'}; written before the "
               f"run in the run's spec (stage v0, kept on: {', '.join(self.spec.v0_on) or 'none'})"
               + (f"; {self.spec.note}" if self.spec.note else ""), ""]
        if not ours and not bar:
            return out + ["No load was measured.", ""]
        out += ["| Engine | Users | TTFT p50 / p90 (s) | ITL p50 / p90 (ms) | Interactivity p50 / p90 (tok/s) | Total tok/s/GPU | "
                "Output tok/s/GPU | Prefix cache hit rate | Acceptance length | Finished | Failed | Valid |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        acc = "off" if not ec.get("draft_tokens") else "not measured"
        for who, p in [("ours", p) for p in ours] + [(f"{self.spec.reference} (reference)", p) for p in bar or []]:
            hit = p.get("prefix_cache_hit_rate")
            out.append(f"| {who} | {p.get('conc')} | {p.get('p50_ttft')} / {p.get('p90_ttft')} | {p.get('p50_itl_ms')} / "
                       f"{p.get('p90_itl_ms')} | {p.get('p50_intvty')} / {p.get('p90_intvty')} | {p.get('tput_per_gpu')} | "
                       f"{p.get('output_tput_per_gpu')} | {'not reported' if hit is None else hit} | {acc} | "
                       f"{p.get('requests')} | {p.get('errors')} | {p.get('valid')} |")
        notes = "; ".join(sorted({str(p[k]) for p in ours + (bar or []) for k in ("invalid_reason", "note") if p.get(k)}))
        return out + ["", f"Notes from the harness: {notes or 'none'}", ""]

    def _report_v05(self) -> list[str]:
        """Stage v0.5's table (the plan phase's artifacts/parallelism.json) and its bound for each v1 scenario
        (artifacts/scenario_bounds.json). Every number calculated, from the hardware numbers each row names."""
        out = ["## Stage v0.5: roofline and parallelism (calculated)", ""]
        try:
            d = json.loads((self.dir / "artifacts" / "parallelism.json").read_text())
        except (OSError, ValueError):
            d = {}
            out += ["No parallelism table was written (the plan phase's result says why).", ""]
        for a in d.get("analyses") or []:
            hwq = "; ".join(f"{k} {v.get('value')} ({v.get('label')}{', ' + v['finding_id'] if v.get('finding_id') else ''})"
                            for k, v in (a.get("hardware") or {}).items() if isinstance(v, dict))
            out += [f"{a['model']} on {a['machine']['label']}. Hardware: {hwq}. Table: artifacts/parallelism.json (commit "
                    f"{d.get('commit')}); page artifacts/parallelism.md.", "",
                    "| Split | Weights per GPU | Users at 100k | Engine runs it | 1 user, short: bound | 16 users, short | "
                    "1 user, 100k | 100k prompt |", "|---|---|---|---|---|---|---|---|"]
            for r in sorted(a["rows"], key=lambda r: (not r["runs_today"]["can"], r["decode_short"]["1"]["bound_ms"]))[:8]:
                ds, dl = r["decode_short"], r["decode"]
                out.append(f"| {r['name']} | {r['fit']['weights_gb']} GB | {r['fit']['users_at_context']} | "
                           f"{'yes' if r['runs_today']['can'] else 'no: ' + r['runs_today']['why']} | "
                           f"{ds['1']['bound_ms']:.2f} ms ({ds['1']['binds']}) | {ds['16']['bound_ms']:.2f} ms | "
                           f"{dl['1']['bound_ms']:.2f} ms | {r['prefill']['100000']['bound_ms'] / 1e3:.2f} s |")
            out.append("")
        try:
            sb = json.loads((self.dir / "artifacts" / "scenario_bounds.json").read_text())
        except (OSError, ValueError):
            return out
        out += [f"v0.5's bound for each v1 scenario: engine setting {sb.get('setting')} ({sb.get('source')}), layout "
                f"{json.dumps(sb.get('topology'), sort_keys=True)}, prompt chunk {sb.get('chunk')}; one step each "
                "(arc/planner/scenario_bounds.py, calculated).", "",
                "| Scenario | What | Bound per step | Binds | Memory parts (ms) | Compute parts (ms) |", "|---|---|---|---|---|---|"]
        for r in sb.get("rows") or []:
            b = r.get("bound")
            what = f"{r['kind']}, {r['batch']} x {r['prompt_tokens']:,} tokens"
            if not b:
                out.append(f"| {r['id']} | {what} | not calculated: {r.get('why_none')} | | | |")
                continue
            parts = lambda q: ", ".join(f"{k} {v:.2f}" for k, v in ((b.get("parts_ms") or {}).get(q) or {}).items() if v)  # noqa: E731
            out.append(f"| {r['id']} | {what} | {b['bound_ms']:.3f} ms | {b['binds']} | {parts('memory')} | {parts('compute')} |")
        return out + [""]

    def _report_v1(self) -> list[str]:
        """Stage v1: each measured scenario (artifacts/profile_summary.json, made from the saved records) beside v0.5's
        bound for the shape it ran, and what lost the most time. Measured numbers only; a scenario that left no window
        says why."""
        out = ["## Stage v1: profile (measured) against v0.5's bound (calculated)", ""] + self._report_basis()
        try:
            d = json.loads((self.dir / "artifacts" / "profile_summary.json").read_text())
        except (OSError, ValueError):
            return out + ["No profile was summarized (the profile phase's result says why).", ""]
        jobs = [r for r in self.read("profile") if r.get("kind") in ("profile_job_done", "profile_job_held")]
        for j in jobs:
            if j.get("kind") == "profile_job_held":
                out.append(f"- Job {j.get('tag')} ({j.get('tool')}): not run: {j.get('why')}")
                continue
            out.append(f"- Job {j.get('tag')} (app {j.get('app_id')}){' under ' + j['tool'] if j.get('tool') else ''}: "
                       f"{len(j.get('records') or [])} record(s)" + (f"; error: {str(j.get('error'))[:200]}" if j.get("error") else ""))
        out += ["", "| Scenario | Job | Batch run | Window | Driver step (median) | GPU busy | Gaps | Kernel time | Coverage | "
                "Bound (binds) | Of speed of light (bound / step) | Busy / bound | Most lost | Acceptance length |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        sources = []
        for s in d.get("scenarios") or []:
            if s.get("kind") == "queue":
                t = s.get("time_to_first_token_s") or {}
                out.append(f"| {s['scenario']} | {s['job']} | {s.get('batch')} | none: times to first token p50 {t.get('p50')}, "
                           f"p90 {t.get('p90')}, max {t.get('max')} s over {t.get('n')} requests | | | | | | | | | | |")
                continue
            for w in s.get("windows") or []:
                b, top = w.get("bound") or {}, (w.get("ranking") or [{}])[0]
                step = w.get("driver_step_ms_median")
                out.append(f"| {s['scenario']} | {s['job']} | {s.get('batch_run')} | {w.get('what')} (k {w.get('k')}"
                           f"{', step ' + str(w['step_index']) if w.get('step_index') is not None else ''}) | "
                           f"{'not measured' if step is None else f'{step:.2f} ms'} | {w['gpu_busy_ms']:.2f} ms | {w['gap_ms']:.2f} ms | "
                           f"{w['kernel_sum_ms']:.2f} ms | {100 * (w.get('coverage') or 0):.1f}% | "
                           f"{(str(b.get('bound_ms')) + ' ms (' + b.get('binds', '') + ')') if b else 'not calculated'} | "
                           f"{sol_pct(b.get('bound_ms'), step) if b and step else 'not measured' if b else 'no bound'} | "
                           f"{w.get('busy_over_bound') or ''} | "
                           f"{(top.get('row', '') + ': ' + str(top.get('lost_ms', '')) + ' ms') if w.get('ranking_valid') else 'not valid: ' + str(w.get('ranking_invalid_why'))} | "
                           f"{'not measured' if w.get('acceptance_length') is None else round(w['acceptance_length'], 2)} |")
                if b:
                    sources.append(f"- {s['scenario']} (window k {w.get('k')}): measured {s.get('file')} (the driver's median "
                                   f"engine.step() wall time); bound arc/planner/scenario_bounds.py bound() for layout "
                                   f"{json.dumps(d.get('topology'), sort_keys=True)} at the shape that ran, the plan phase's "
                                   f"prediction in artifacts/scenario_bounds.json row {s['scenario'].split('@')[0]}")
        for s in d.get("not_measured") or []:
            out.append(f"| {s['scenario']} | {s['job']} | | not measured: {str(s.get('why'))[:200]} | | | | | | | | | | |")
        if sources:
            out += ["", "Sources of each speed of light (bound / measured step):", *sources]
        key = lambda r: (r.get("tag"), r.get("scenario"))
        plans = {key(r): r for r in self.read("profile") if r.get("kind") == "profile_followup_planned"}
        results = {key(r): r for r in self.read("profile") if r.get("kind") == "profile_followup_result"}
        if plans:
            out += ["", "### Follow-ups the phase scheduled itself (prediction written before each job)", "",
                    "| Follow-up | Job | Why | Predicted | Wrong if | Measured | Verdict |", "|---|---|---|---|---|---|---|"]
            for (tag, sid), f in plans.items():
                r = results.get((tag, sid)) or {}
                out.append(f"| {sid} | {tag} | {f.get('why')} | {f.get('prediction')} | {f.get('wrong_if')} | "
                           f"{r.get('measured', 'not measured')} | {r.get('verdict', 'not run')} |")
        out += ["", "Kernel groups of each window (ms per step, slowest GPU): artifacts/profile_summary.json; raw recordings on the "
                "arc-results volume under profile/<run>/<job>/.", ""]
        return out


    def close_gaps(self) -> list[dict]:
        """Close this run's blocking gaps that a record in any home now satisfies (arc/gaps.py): the app's own act,
        recorded as builds_on and blocking_gap_closed (automatic), never an intervention. Never stops the run."""
        if self.dry:
            return []
        try:
            from arc import gaps
            return gaps.close(self.dir)
        except Exception as e:  # noqa: BLE001 - recorded once per message, the run goes on
            msg = f"{type(e).__name__}: {e}"[:300]
            if not any(r.get("kind") == "gap_close_error" and r.get("error") == msg for r in self.read("control")):
                self.rec("control", "gap_close_error", error=msg, summary=f"closing blocking gaps failed: {msg}")
            return []

    def _report_basis(self) -> list[str]:
        """What this stage run builds on (spec builds_on, as resolved at launch or by a later intervention) and its open
        blocking gaps (stream control): docs/researcher_spec.md's order, v0 -> v0.5 -> v1 -> v2/v3."""
        ctl = self.read("control")
        last = [r for r in ctl if r.get("kind") == "builds_on"]
        out = []
        if last:
            b = last[-1]
            for name, x in (("v0 result", b.get("v0")), ("v0.5 roofline", b.get("v05"))):
                out.append(f"- Builds on, {name}: " + (f"run {x['run']}, {x['ref']}" + (f" ({x.get('kind')}: {x.get('summary')})"
                           if x.get("kind") else f" (sha256 {str(x.get('sha256'))[:12]})") if x else "none named"))
        else:
            out.append("- Builds on: nothing named (spec builds_on)")
        from arc.runs import gaps_of
        for g in gaps_of(ctl).values():
            out.append(f"- **Blocking gap: {g.get('gap')}** ({g.get('why')})")
        return out + [""]

    def _report_stages(self) -> list[str]:
        """Stage v0's metrics and stage v2's fixed-benchmark pair, as measured (the `benchmark` stream); kernel tests are
        not benchmarks and are reported by the kernel loop's own lines."""
        rows = [r for r in self.read("benchmark") if r.get("kind") in ("v0_point", "fixedbench_point")]
        if not rows:
            return []
        out = ["## Stages v0 and v2 on the fixed benchmark's harness (measured)", ""]
        for kind, title in (("v0_point", "v0 metrics (speculative decoding off, prefix caching on)"),
                            ("fixedbench_point", "the fixed benchmark (golden acceptance length forced), stock and kept")):
            got = [r for r in rows if r["kind"] == kind]
            if got:
                out += [f"- {title}:"] + [f"  - {r['summary']}" for r in got]
        return out + [""]

    def p_report(self) -> tuple[dict, str]:
        stops = [r for r in self.read("loop") if r.get("kind") == "stop"]
        stop = stops[-1] if stops else {"verdict": "incomplete", "reason": "the loop never ran"}
        rows = self.latest_rows()
        states = self.lever_states()
        counts: dict[str, int] = {}
        for v in states.values():
            counts[v.get("status", "?")] = counts.get(v.get("status", "?"), 0) + 1
        bar = [p for p in self.read("points") if p.get("role") == "bar"]
        ours = [p for p in self.read("points") if p.get("role") == "ours"]
        first = {p["conc"]: p for p in ours if p.get("round") == 0}
        last = {}
        for p in ours:
            last[p["conc"]] = p
        lines = [f"# Run {self.rid}: {self.spec.model} on {self.spec.hardware.count}x {self.spec.hardware.gpu}", ""]
        if self.dry:
            lines += ["> **Dry run.** Every number in this report is simulated: nothing ran on a GPU and no agent ran.",
                      ""]
        if self.spec.stage == "v0":
            lines += self._report_v0(ours, bar)
        lines += self._report_targets(ours)
        if self.spec.stage in ("v0.5", "v1"):
            lines += self._report_v05()
        if self.spec.stage == "v1":
            lines += self._report_v1()
        stage_run = self.spec.stage in ("v0.5", "v1")
        if not stage_run:  # a stage run measures its stage; the loop's sections (result, goal, levers) are a full run's
            lines += self._report_result(bar, first, last, stop)
            lines += self._report_stages()
            lines += self._report_slo(last)
            lines += self._report_context(bar, last)
            lines += self._report_deployment()
            lines += self._report_release()
            lines += self._report_fidelity(states)
            lines += ["", "## Time accounting (latest)", "", self._table(rows), "", "## Levers", "",
                      ", ".join(f"{k} {v}" for k, v in sorted(counts.items())), ""]
            for k, v in states.items():
                lines.append(f"- [{v.get('status')}] {k} ({v.get('lane')}): {str(v.get('evidence') or '')[:200]}")
            if stop.get("open_gaps"):
                lines += ["", "## Open gaps", ""]
                for g in stop["open_gaps"]:
                    lines.append(f"- {g['regime']} {g['phase']}: {g['measured_ms']} ms vs floor {g['floor_ms']} ms "
                                 f"(gap {g['gap_ms']} ms) -> lane {g.get('lane')}")
            eng = [r for r in self.read("reference") if r.get("kind") == "reference_engine"]
            if eng:
                e = eng[-1]
                lines += ["", "## The reference", "",
                          f"- Engine: vLLM {e.get('version')}" + (" (a nightly build)" if e.get("nightly") else "")
                          + f", commit {e.get('commit') or 'not recorded'}, image {e.get('image')}, chosen from "
                          f"{e.get('source')} (every candidate tried is in the run's `reference` stream).",
                          "- Fidelity oracle: the reference serving the target model alone (greedy, teacher-forced "
                          "logprobs).",
                          "- Performance bar: " + (f"the model's published serving config from {e.get('bar_config_source')}"
                                                   f": `{' '.join(e['bar_serve_args'])}`." if e.get("bar_serve_args")
                                                   else "vLLM's defaults (" + (e.get("bar_note") or "the model's "
                                                        "recipe names no speculative decoding") + ").")]
            for ph in ("reference", "calibration"):
                src = (self.result(ph) or {}).get("reused_from")
                if src:
                    lines += [f"- The {ph} measurement was reused from run {src} (the same model, revision, reference "
                              f"image and hardware" + (", oracle prompt set" if ph == "reference" else
                                                       ", workload, harness and bar config") + "; key "
                              f"{(self.result(ph) or {}).get('reuse_key_sha', '')[:12]})."]
            ec = (self.result("engine") or {}).get("engine_config")
            if ec:
                lines += ["", "## The engine's configuration", "",
                          f"- `{json.dumps(ec, sort_keys=True)[:600]}` (draft tokens: "
                          f"{ec.get('draft_tokens', 'not set')})"]
            caps = [r for r in self.read("capabilities") if r.get("kind") in ("capability_enabled", "capability_skipped")]
            if caps:
                lines += ["", "## What the template engine already had (the capability registry; credited to the "
                              "template, not to this run)", ""]
                lines += [f"- {'ON ' if r['kind'] == 'capability_enabled' else 'not turned on by the registry'} {r['capability']}"
                          + (f": {r.get('why')}" if r.get("why") else f" ({r.get('origin')})") for r in caps]
        decisions = self.read("decisions")
        if decisions:
            lines += ["", "## Decisions", ""] + [f"- {r.get('t', '')[:19]} {r.get('summary')}" for r in decisions]
        lines += ["", "## Operator interventions", ""] + [f"- {x}" for x in interventions(self.read("control"),
                                                                                         self.read(steering.OUT))]
        lines += ["", "## Limits of this run", ""] + [f"- {x}" for x in all_limits(self.rid)]
        spent = self.spent()
        lines += ["", f"Spend: ${spent:.2f} of ${self.spec.budget_usd:.0f}" + (" (simulated, dry run)" if self.dry else ""),
                  f"Agents' API spend (metered by the proxy): ${self.api_spent():.2f} of ${self.spec.api_cap():.0f}"]
        (self.dir / "report.md").write_text("\n".join(lines) + "\n")
        if stage_run:  # the stage's own verdict: each of its phases before the report has a result, or not
            left = [n for n in STAGE_PHASES[self.spec.stage] if n != "report" and self.result(n) is None]
            stop = {"verdict": f"stage {self.spec.stage} " + ("done" if not left else "incomplete: " + ", ".join(left))}
        return ({"verdict": stop.get("verdict"), "levers": counts, "open_gaps": len(stop.get("open_gaps") or []),
                 "spend_usd": round(spent, 2), "report": f"runs/{self.rid}/report.md"},
                f"{stop.get('verdict')}; levers {counts}; report runs/{self.rid}/report.md")

    # ---- driver -----------------------------------------------------------------------------------------------
    def run(self) -> int:
        lock = open(self.dir / "orchestrator.lock", "a+")
        deadline = time.time() + (30 if os.environ.get("ARC_RELOAD_LEASE") else 0)  # a reloading predecessor is ending
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.time() >= deadline:
                    print("another orchestrator holds this run", file=sys.stderr)
                    return 2
                time.sleep(0.2)
        self._lock = lock
        signing.key(create=True)
        try:
            self.rebase_after_clear()
            how = self.anchor.load()
        except Tampered as e:  # the ledger or state/ disagrees with the anchor repository: refuse to act on it
            self.anchor.frozen = True
            ledger.append(self.rid, "control", {"kind": "run_ledger_tampered", "summary": str(e)[:600]})
            print(f"ledger tampered: {e}", file=sys.stderr)
            return 1
        if not any(r.get("kind") == "run_created" for r in self.read("control")):
            self.rec("control", "run_created", created=self.created, model=self.spec.model)
        self.rec("control", "orchestrator_start", pid=os.getpid(), dry=self.dry, anchor=how, scope=runs.own_scope())
        self.current = None
        self.look_for_jobs()
        for name in PHASES:
            self.close_gaps()  # a checkpoint: a blocking gap whose record has appeared closes itself (arc/gaps.py)
            unsupported = not ((self.result("feasibility") or {}).get("resin") or {}).get("supported", True)
            why_skip = self.stage_skips(name, unsupported)
            if why_skip:
                if not any(r.get("kind") == "phase_skipped" and r.get("phase") == name for r in self.read("phases")):
                    self.rec("phases", "phase_skipped", phase=name, summary=why_skip)
                continue
            if self.result(name) is not None and name != "report":  # the report is rewritten whenever the run ends
                due = name == "loop" and self.kloop.retrace_due()
                retrace = due or (name == "loop" and self.kloop.retrace_open())  # asked, not yet measured: finish it
                void = name == "loop" and self.kloop.void_stop()  # stopped on a measurement that timed nothing
                lv = (self.result("loop") or {}).get("verdict")
                reopen_tl = lv == "timeline" and self.elapsed_h() < self.timeline_h()
                reopen_bg = lv == "budget" and self.spent() < self.spec.budget_usd and self.api_spent() < self._run_api_cap()
                reopen_quota = lv == "no_open_levers" and (
                    self._has_quota_failed_levers()
                    or any(st.get("status") in ("proposed", "staffed", "testing", "confirmed", "review_blocked")
                           for st in self.lever_states().values())
                )
                if not (name == "loop" and (lv in ("stopped", "review_blocked")
                                            or reopen_tl or reopen_bg or reopen_quota
                                            or self.tamper_cleared() or retrace or void
                                            or self.v2_kernel_loop_more())):
                    continue  # a loop the user stopped, one waiting on review acceptances, one whose timeline/budget
                    # was extended, or one that stopped with gaps it could not trace, reopens on resume
                if due:
                    self.kloop.ask_retrace("the run was resumed after its kernel loop stopped with untraced gaps")
                self.rec("loop", "reopened", summary="resumed after a stop" + (
                    ": to trace again what the stop left untraced" if retrace else
                    ": its stop was made on a measurement that timed nothing, so the engine is measured again" if void
                    else ""))
            self.current = name
            try:
                if name not in ("loop", "release", "report"):  # the release builds its record whatever the budget
                    self.check()
                    self.serve_operator_jobs()
                facts = steering.engine_start_facts(self.rid, self.spec) if name == "engine" else {}
                self.rec("phases", "phase_start", phase=name, **facts)
                self.log(f"phase {name}")
                res, summary = getattr(self, f"p_{name}")()
                sha = self.rec("phases", "phase_done", phase=name, result=res, summary=summary[:600])
                self.after_phase(name, res, sha)
                self.anchor.commit()
                self.log(f"  done: {summary[:300]}")
                if self.spec.stop_after == name:  # the spec asked for this much and no more
                    self.rec("control", "run_done", summary=f"stopped after {name}, as the spec asks: {summary[:300]}", verdict=None)
                    self.anchor.commit()
                    return 0
            except Refused as e:
                self.rec("phases", "phase_refused", phase=name, summary=str(e)[:800])
                self.rec("control", "run_refused", summary=str(e)[:800])
                return 0
            except Halt as h:  # before the loop: record the stop verdict and still write the report
                self.rec("phases", "phase_failed", phase=name, summary=f"{h.kind}: {h}", halted=h.kind)
                self.finish(self.stop_verdict(accounting.open_gaps(self.latest_rows()), [], [], halt=h))
                res, summary = self.p_report()
                self.rec("phases", "phase_done", phase="report", result=res, summary=summary[:600])
                self.rec("control", f"run_{h.kind}", summary=str(h))
                return 0
            except Exception as e:  # noqa: BLE001
                tb = traceback.format_exc()
                self.rec("phases", "phase_failed", phase=name, summary=f"{type(e).__name__}: {e}"[:800],
                         error=tb[-3000:])
                self.rec("control", "run_failed", summary=f"{name}: {type(e).__name__}: {e}"[:400])
                self.log(tb)
                return 1
        rep = self.result("report") or {}
        self.rec("control", "run_done", summary=f"stopping rule: {rep.get('verdict')}", verdict=rep.get("verdict"))
        self.anchor.commit()
        return 0


# kar's driver imports a task's own Python and runs its judge commands (author code) in the same process that holds the
# Modal token and starts kar's own Claude agents. Under the sandbox policy no credential enters a sandbox and the
# orchestrator launches all GPU work, so kar runs are refused until kar submits its GPU work through the orchestrator.
def _goal_label(tx: float, ix: float, factor: float) -> str:
    """Whether one load's pair of measured points shows the Pareto goal (factor x throughput at equal interactivity)."""
    if tx >= factor and ix >= 1:
        return "met"
    if tx < factor and ix <= 1:
        return "not met"
    if tx >= factor:
        return "not shown by this pair (ours trades interactivity for throughput)"
    return f"not shown by this pair (ours is ahead on both, by under {factor:g}x on throughput)"


KAR_LAUNCH = ROOT / "arc" / "kar_spool" / "launch.py"  # lane K's launcher for kar's driver
KAR_REFUSED = ("kar is not installed on this launcher yet (lane K's launcher, arc/kar_spool/launch.py): gate the "
               "change directly, or run your own GPU measurements as job requests (lane_tools job, docs/gpu_jobs.md)")
SIGNED = ("gate_verdict", "negctl_verdict", "job_verdict")  # records others rely on carry the orchestrator's signature
SPOOL_PREFIX = {"gate": "g", "kar": "k", "negctl": "n", "propose": "p", "done": "d", "job": "j",
                "cancel": "c"}  # request ids from the spool
LEVER_LANES = ("kernels", "step", "sched", "runtime", "specdec", "arith", "quant")  # lanes a proposal may name
REF_ENGINES = {"vllm": "vLLM", "transformers": "Transformers"}  # reference engines the jobs serve (arc/reference_engine.py)
RULE = "benchmark-v1"  # the owner's quality rule, Dec 3 2026 (docs/fidelity_gate.md): benchmark scores decide; the
# numbers below only decide when the report raises an alert
KL_FACTOR, KL_SLACK = 1.10, 0.002  # short rows: mean top-K KL <= accepted x 1.10 + 0.002 nats
TTFT_FACTOR, TTFT_NOISE_FLOOR_S = 1.10, 0.15  # p90 TTFT regression: >10% AND >150 ms above baseline on any point
TTFT_GEOMEAN_MAX_DROP_PCT = 15.0  # or >15% geomean TTFT regression across concurrency points
TOP1_DROP = 0.005  # long rows: top-1 agreement at most 0.5 points below the accepted engine
BAND_FACTOR = 1.5  # a candidate may sit up to 1.5x the reference's own A/B spread (the band is itself a 20-row sample)
BAND_FLOOR = 1e-5  # absolute slack for classes where the reference reproduces itself almost exactly
TOP1_SLACK = 0.01


def engine_settings(checkout: Path) -> dict:
    """The settings an engine checkout runs with, its arc_engine.json, as a registry switch: {"config", "env"}."""
    try:
        cfg = json.loads((checkout / "arc_engine.json").read_text())
    except (OSError, ValueError):
        cfg = {}
    cfg = cfg if isinstance(cfg, dict) else {}
    env = cfg.get("env") if isinstance(cfg.get("env"), dict) else {}
    return {"config": {k: v for k, v in cfg.items() if k != "env"}, "env": env}


BLIND_LANES = ("ktask", "kernels", "ksites")  # the kernel loop's agents: a blind test hides the known result from them


def band_of(ref: dict | None, home: Path | None = None) -> dict | None:
    """The reference's own A/B band by position class. A band recorded before fidelity.K3_CLIP has no clipped k3 means:
    they are recomputed from its stored rows (oracle/ and oracle_b/ beside the reference's oracle_file) when those are on
    disk; otherwise the band is returned as recorded, and band_check then compares raw k3 against raw."""
    band = ((ref or {}).get("ab_band") or {}).get("by_class")
    if not band or any((v or {}).get("kl_k3_clipped_mean") is not None for v in band.values()):
        return band
    f = (ref or {}).get("oracle_file")
    d = (Path(home or ledger.ROOT) / f).parent if f else None
    if d is not None and (d / "oracle").is_dir() and (d / "oracle_b").is_dir():
        try:
            from infra.launcher import fidelity
            again = fidelity.ab_band(str(d))
        except (OSError, ValueError, KeyError) as e:  # rows unreadable: the band as recorded (raw against raw)
            again = {"error": str(e)}
        if (again or {}).get("by_class"):
            return again["by_class"]
    return band


def band_check(cand: dict, band: dict) -> tuple[bool, str]:
    """Inside the reference engine's own A/B band, per position class: KL (k3 and top-K) and top-1 agreement."""
    bad, ok = [], []
    for c, b in band.items():
        x = cand.get(c) or {}
        if not b.get("n") or not x.get("n"):
            continue
        for key in ("kl_k3_mean", "kl_topk_mean"):
            # k3 like for like: clipped per position (fidelity.K3_CLIP) when both sides have it, else raw against raw (a
            # band recorded before the clip); the clipped figures, p99 and the worst position are reported either way
            both = key == "kl_k3_mean" and x.get("kl_k3_clipped_mean") is not None and b.get("kl_k3_clipped_mean") is not None
            m = "kl_k3_clipped_mean" if both else key
            if b.get(m) is None or x.get(m) is None:
                continue
            lim = max(BAND_FACTOR * b[m], b[m] + BAND_FLOOR)
            text = f"{c} {m.replace('_mean', '')} {x[m]:.2e} vs band {b[m]:.2e}"
            if key == "kl_k3_mean" and x.get("kl_k3_clipped_mean") is not None:
                text += (f" ({'raw mean ' + format(x[key], '.2e') if both else 'clipped mean ' + format(x['kl_k3_clipped_mean'], '.2e') + ', the band has no clipped mean'}"
                         f", p99 {x.get('kl_k3_p99') or 0:.2e}, {x.get('k3_over_clip', 0)} over the clip")
                w = (x.get("worst") or [None])[0]
                text += (f"; worst row {w['row']} pos {w['pos']}: ours {w['ours_lp']:.2f}, reference {w['ref_lp']:.2f})"
                         if w else ")")
            (ok if x[m] <= lim else bad).append(text)
        if b.get("top1_agree") is not None and x.get("top1_agree") is not None:
            lim = b["top1_agree"] - TOP1_SLACK
            (ok if x["top1_agree"] >= lim else bad).append(
                f"{c} top-1 {x['top1_agree']:.3f} vs band {b['top1_agree']:.3f}")
    if not ok and not bad:
        return False, "no comparable position classes"
    return (not bad), ("inside the reference's A/B band: " + "; ".join(ok[:3]) if not bad else
                       "outside the reference's A/B band: " + "; ".join(bad[:4]))


def practical_check(cand: dict, acc: dict) -> tuple[bool, str]:
    """No fidelity regression against the last accepted engine: top-K KL on short rows, top-1 on long rows."""
    bad, ok = [], []
    cs, as_ = cand.get("short") or {}, acc.get("short") or {}
    if cs.get("kl_topk_mean") is not None and as_.get("kl_topk_mean") is not None:
        lim = as_["kl_topk_mean"] * KL_FACTOR + KL_SLACK
        (ok if cs["kl_topk_mean"] <= lim else bad).append(
            f"short-row top-K KL {cs['kl_topk_mean']:.4f} vs accepted {as_['kl_topk_mean']:.4f} (limit {lim:.4f})")
    cl, al = cand.get("long") or {}, acc.get("long") or {}
    if cl.get("top1_agree") is not None and al.get("top1_agree") is not None:
        lim = al["top1_agree"] - TOP1_DROP
        (ok if cl["top1_agree"] >= lim else bad).append(
            f"long-row top-1 {cl['top1_agree']:.4f} vs accepted {al['top1_agree']:.4f}")
    if not ok and not bad:
        return False, "no comparable rows"
    return not bad, ("no fidelity regression: " if not bad else "fidelity regressed: ") + "; ".join(bad or ok)


def sol_pct(bound_ms, step_ms) -> str:
    """A step's speed of light: its lower bound as a share of the measured step (100% = no gap)."""
    return f"{round(100 * float(bound_ms) / float(step_ms))}%" if bound_ms and step_ms else "not measured"


def step_gpus(res: dict, count: int) -> int:
    """GPUs of the engine whose steps were measured: one copy's when the layout runs copies (copy 0 is measured), else
    the run's."""
    return int((res.get("deployment") or {}).get("world_size") or count)


def _best_overall_text(best: dict) -> str:
    """The plan's best layout when the engine can't deploy it yet: the gap stays visible, never a silent downgrade."""
    gain = f", predicted {best['gain_pct']:+.1f}% tok/s/GPU over the pick" if best.get("gain_pct") is not None else ""
    return f"; the best layout overall is {best['gpus']}x {best['label']}{gain}, {best['reason']}"


def _actionable(note: dict) -> bool:
    """An advisor note proposes a change (status proposed / an experiment / a concrete change), or only observes."""
    if str(note.get("status", "")).lower() == "info":
        return False
    return bool(note.get("change") or note.get("experiment") or note.get("status") in ("proposed", "testing"))


def _note_lever(n: dict) -> str:
    return f"{n.get('change') or n.get('title')} [advisor: {n.get('detector')}]"[:200]


def fidelity_line(fid: dict, threshold: float) -> str:
    """The starting engine's comparison with the reference, from its record; a number it lacks is "not measured"."""
    import math

    def num(key: str, form: str) -> str:
        v = fid.get(key)
        ok = isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and fid.get("tokens") != 0
        return format(v, form) if ok else "not measured"
    verdict = {ok: f"; its check recorded a {word} (limit {threshold:g})" for ok, word in ((True, "pass"), (False, "fail"))}
    return (f"- Template engine against the reference's logprobs: top-1 agreement {num('top1_agree', '.4f')}, "
            f"KL(k3) mean {num('kl_k3_mean', '.2e')}" + verdict.get(fid.get("pass"), "; no verdict recorded") + ".")


def _geomean(xs: list[float]) -> float:
    import math
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else 1.0


def install_stop(o: Orchestrator) -> None:
    """The first SIGTERM, SIGINT or SIGHUP ends the run; any later one is ignored (remote_end.on_first_stop). While a
    GPU job is held it raises nothing: it is passed on to the job, and the run ends once the job is confirmed ended
    (_run). Raising there could leave the check before it ends, and so free the GPU early."""
    def first():
        if o.holding_job:
            o.term_pending = True
            procs = list(getattr(o, "_active_procs", ())) or ([o.job_proc] if o.job_proc is not None else [])
            for proc in procs:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(proc.pid, signal.SIGTERM)
            return
        sys.exit(143)
    remote_end.on_first_stop(first)


def main() -> None:
    o = Orchestrator(sys.argv[1])
    install_stop(o)
    sys.exit(o.run())


if __name__ == "__main__":
    main()

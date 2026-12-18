"""Stage v3's overhead sites (docs/v3_overheads.md): from v1's saved records, every place where a step's wall time is not
GPU work, ranked by seconds lost per hour of the fixed benchmark's traffic (the kernel loop's unit, so both share one
queue), each with the levers its evidence makes applicable (arc/overhead_levers.py), and the site's own gate.

The pure part reads records (runs/<rid>/profile/<tag>/<scenario>.json, written by the profile job) and returns plain data.
The loop around it (OverheadLoop) proposes levers through the orchestrator's lever stream, gates each confirmed one on its
site with the profile job (the change on, and off through its flag, in one engine), measures the integrated engine again
after a merge, and keeps its state in the ledger (stream `oloop`).

Kinds (measured by the profile job; docs/v3_overheads.md section 3). Every number is per step, averaged over the window's
counted steps like the recorder's busy and gap, so a window's sites never add up to more than its idle time:
  H1  host before launch          idle split: the host had not issued the work that ends the gap (a launch or a copy)
  H2  launched, not started       idle split: issued, waiting (another GPU, a dependency); the slowest-waiting GPU
  H0  idle, kind not measured     a gap with no idle split (older records) or no matching call (older recorders)
  H3  launch-bound eager steps    no graph launch in the step; the host's kernel launches per step
  H5  one-off long steps          counted steps at least ONE_OFF x the median; their excess is taken out of H1/H0/H2
  H6  gaps under the threshold    the GPU's idle in gaps shorter than the split's (node launch latency inside a graph)
  H7  waiting inside collectives  GPU busy in a collective kernel while the slowest rank arrives (arc/comm_skew.py)
Host syncs are not a site of their own: time inside a sync is the host waiting while the GPU works. What a sync costs is
the host work after it, which is H1; the sync counts per step go into H1's evidence and make L5 applicable.
"""
from __future__ import annotations

import json
import math
import re
import statistics
import time
from pathlib import Path

from arc import overhead_levers as OL

HOUR_S = 3600.0
SYNC_CALLS = re.compile(r"^(cudaStreamSynchronize|cudaDeviceSynchronize|cudaEventSynchronize|cuStreamSynchronize|"
                        r"cuCtxSynchronize|cuEventSynchronize)$")
LAUNCH_CALLS = re.compile(r"LaunchKernel|LaunchCooperativeKernel")
GRAPH_CALLS = re.compile(r"GraphLaunch")
# torch.cuda.synchronize() is a device sync: the profile driver's own at window edges (Inkling D4: 3 per 40-step window;
# 2 per one-step prompt window), so it is evidence, not the step's sync count
WINDOW_SYNC = "cudaDeviceSynchronize"
ONE_OFF = 3.0  # a counted step at least this many times the median is a one-off (H5)
LEVERS = {k: v["text"] for k, v in OL.LEVERS.items()}
LANE_OF = {k: v["lane"] for k, v in OL.LEVERS.items()}
NOT_RECORDS = ("job_result.json", "tool_outputs.json", "kernels.json")


def regime(scenario: dict, batch: int | None = None) -> str:
    """The traffic regime a scenario measures: kind/users/prompt tokens (the users that ran, when fewer fit)."""
    return f"{scenario.get('kind')}/{batch or scenario.get('batch')}/{scenario.get('prompt_tokens')}"


def _driver(ranks: list[dict]) -> dict | None:
    ok = [r for r in ranks if "missing" not in r and r.get("kernels")]
    return next((r for r in ok if r.get("rank") == 0), ok[0] if ok else None)


def ran_batch(rec: dict) -> int:
    b = rec.get("batch_on_this_replica")
    return int((b.get("ran") if isinstance(b, dict) else b) or rec["scenario"].get("batch") or 1)


def window_sites(rec: dict, window: dict) -> list[dict]:
    """The overhead sites of one timed window (the driver's GPU for host kinds; the slowest-waiting GPU for H2)."""
    ranks = (window.get("recorded") or {}).get("ranks") or []
    r0 = _driver(ranks)
    if r0 is None:
        return []
    steps = [s for s in (window.get("step_ms") or []) if s is not None]
    span = float(r0.get("span_ms") or 0.0)
    median = statistics.median(steps) if steps else span
    mean = statistics.fmean(steps) if steps else span
    sc, batch = rec["scenario"], ran_batch(rec)
    base = {"scenario": sc["id"], "regime": regime(sc, batch), "kind_of_step": sc.get("kind"), "batch": batch,
            "prompt_tokens": sc.get("prompt_tokens"), "variant": sc.get("variant"), "window": window.get("k"),
            "what": window.get("what"), "tag": rec.get("_tag"), "step_ms": round(median, 3), "mean_step_ms": round(mean, 3),
            "busy_ms": round(r0.get("busy_ms") or 0.0, 3), "gap_ms": round(r0.get("gap_ms") or 0.0, 3)}
    calls = r0.get("host_calls_per_step") or {}
    syncs = {k: v for k, v in calls.items() if SYNC_CALLS.match(k) and k != WINDOW_SYNC}
    out = []
    excess = 0.0  # H5: the one-off steps' time above the median, per counted step
    if len(steps) >= 3 and median:
        big = [s for s in steps if s >= ONE_OFF * median]
        excess = sum(s - median for s in big) / len(steps)
        if big:
            out.append({**base, "kind": "H5", "lost_ms": round(excess, 3),
                        "evidence": {"one_off_steps_ms": big, "counted_steps": len(steps)}})
    split = r0.get("idle_split")
    host = r0.get("host_during_idle") or {}
    stacks = [{"frames": s["frames"][:6], "share": s["share_of_idle_samples"]} for s in (host.get("stacks") or [])[:3]]
    if split:
        waiting_rank = max((r for r in ranks if "missing" not in r and r.get("idle_split")),
                           key=lambda r: r["idle_split"].get("launched_not_started_ms_per_step") or 0.0, default=r0)
        buckets = {"H1": split.get("before_launch_ms_per_step") or 0.0,
                   "H0": split.get("not_matched_ms_per_step") or 0.0,
                   "H2": waiting_rank["idle_split"].get("launched_not_started_ms_per_step") or 0.0}
        # the one-off steps' idle is H5's, not the typical step's: taken from H1 first (Inkling D1, run 2: the one long
        # gap of the window was before a launch)
        left = excess
        for k in buckets:
            cut = min(buckets[k], left)
            buckets[k], left = buckets[k] - cut, left - cut
        ev = {"H1": {"stacks": stacks, "samples_in_idle": host.get("samples_in_idle"),
                     "ended_by": split.get("before_launch_ended_by"), "largest_gaps_ms": r0.get("largest_gaps_ms"),
                     "syncs_per_step": round(sum(v[0] for v in syncs.values()), 3), "syncs": syncs,
                     "sync_wait_ms": round(sum(v[1] for v in syncs.values()), 3)},
              "H0": {"why": "no call matched the work that ended the gap", "ended_by": split.get("not_matched_ended_by")},
              "H2": {"rank": waiting_rank.get("rank")}}
        for k, lost in buckets.items():
            if lost > 0:
                out.append({**base, "kind": k, "lost_ms": round(lost, 3), "evidence": ev[k]})
        under = (r0.get("gap_ms") or 0.0) - sum((split.get(f) or 0.0) for f in (
            "before_launch_ms_per_step", "not_matched_ms_per_step", "launched_not_started_ms_per_step"))
        if under > 0:
            out.append({**base, "kind": "H6", "lost_ms": round(under, 3),
                        "evidence": {"min_gap_ms": split.get("min_gap_ms"), "kernels_per_step": r0.get("kernels_per_step")}})
    elif r0.get("gap_ms"):
        lost = max(0.0, r0["gap_ms"] - excess)
        if lost > 0:
            out.append({**base, "kind": "H0", "lost_ms": round(lost, 3),
                        "evidence": {"why": "the record has no idle split", "largest_gaps_ms": r0.get("largest_gaps_ms"),
                                     "syncs_per_step": round(sum(v[0] for v in syncs.values()), 3)}})
    comm = (window.get("recorded") or {}).get("comm_split") or {}
    if comm.get("totals"):  # H7: GPU busy inside collectives but waiting for the slowest rank (arc/comm_skew.py)
        tot = comm["totals"]
        wait = statistics.fmean(v["wait_ms"] for v in tot.values())
        xfer = statistics.fmean(v["transfer_ms"] for v in tot.values())
        calls_n = sum(c["instances"] for c in comm.get("collectives", {}).values()) / max(1.0, float(comm.get("steps") or 1))
        if wait > 0:
            top = max(comm.get("collectives", {}).items(), key=lambda kv: max(r["wait_ms"] for r in kv[1]["per_rank"].values()),
                      default=(None, {}))
            out.append({**base, "kind": "H7", "lost_ms": round(wait, 3),
                        "evidence": {"wait_ms_by_rank": {r: v["wait_ms"] for r, v in tot.items()}, "transfer_ms": round(xfer, 3),
                                     "collective": top[0], "arrived_last": (top[1] or {}).get("arrived_last"),
                                     "transfer_us_per_call": round(1e3 * xfer / calls_n, 1) if calls_n else None,
                                     "why": "inside the collective kernels: GPU busy, waiting for the slowest rank"}})
    launches = sum(v[0] for k, v in calls.items() if LAUNCH_CALLS.search(k))
    graphs = sum(v[0] for k, v in calls.items() if GRAPH_CALLS.search(k))
    if launches and not graphs:
        out.append({**base, "kind": "H3", "lost_ms": round(sum(v[1] for k, v in calls.items() if LAUNCH_CALLS.search(k)), 3),
                    "evidence": {"launches_per_step": launches, "graph_launches_per_step": graphs,
                                 "why": "the host's time in launch calls per step (an upper bound on what a graph saves)"}})
    return out


def sites(records: list[dict]) -> list[dict]:
    """Every overhead site of every timed window in these records (sites windows and failed scenarios left aside)."""
    out = []
    for rec in records:
        if rec.get("error") or not rec.get("scenario"):
            continue
        windows = rec.get("windows") or []
        count = sum(1 for w in windows if w and w.get("recorded"))
        for index, w in enumerate(windows):
            if not w or not w.get("recorded"):
                continue
            for s in window_sites(rec, w):
                s["windows_of_scenario"] = count
                # Recorder k is job-global. The ordinal within a scenario survives a new job or variant.
                s["window_index"] = index
                out.append(s)
    return out


def load(folder: str | Path) -> list[dict]:
    """The scenario records of one profile job's folder, each with its tag."""
    folder = Path(folder)
    return [{**json.loads(p.read_text()), "_tag": folder.name} for p in sorted(folder.glob("*.json"))
            if p.name not in NOT_RECORDS]


def records_of(*run_dirs: Path, exclude: tuple[str, ...] = ("oloop-gate-",), tags: set[str] | None = None) -> list[dict]:
    """The newest record of every scenario id across these runs' profile jobs (runs/<rid>/profile/<tag>/): the v1 pass
    and any drill-down after it, each record naming its tag. The site gates' own jobs measure a lane's commit, not the
    engine, and are left out; so are windows recorded under nsys or ncu (the tool's own timing, not the recorder's).
    `tags`: only these jobs (a folder whose jobs ran different settings: the caller picks one setting's)."""
    newest: dict[str, tuple[float, dict]] = {}
    for p in (q for d in run_dirs for q in (Path(d) / "profile").glob("*/*.json")):
        if p.name in NOT_RECORDS or p.parent.name.startswith(exclude) or (tags is not None and p.parent.name not in tags):
            continue
        t = p.stat().st_mtime
        if p.stem in newest and t <= newest[p.stem][0]:
            continue
        rec = json.loads(p.read_text())
        if rec.get("scenario") and not rec.get("tool") and not rec.get("ended_by_tool"):
            newest[p.stem] = (t, {**rec, "_tag": p.parent.name})
    for sid in [k for k in newest if "@" in k]:  # a drill-down at the shape that ran is the newer measurement of it
        t, rec = newest[sid]
        base = newest.get(sid.split("@")[0])
        if base and not rec["scenario"].get("variant") and t >= base[0] and ran_batch(rec) == ran_batch(base[1]) \
                and rec["scenario"].get("prompt_tokens") == base[1]["scenario"].get("prompt_tokens"):
            newest[sid.split("@")[0]] = (t, {**rec, "scenario": {**rec["scenario"], "id": sid.split("@")[0],
                                                                 "measured_as": sid}})
            del newest[sid]
    return [r for _, r in sorted(newest.values(), key=lambda x: x[1]["scenario"]["id"])]


# ---- weights: the fixed benchmark's traffic -------------------------------------------------------------------------
def _parse(regime_key: str) -> tuple[str, float, float] | None:
    m = re.fullmatch(r"(\w+)/(\d+)/(\d+)", regime_key)
    return (m.group(1), float(m.group(2)), float(m.group(3))) if m else None


def _distance(a: tuple, b: tuple) -> float:
    if a[0] != b[0]:
        return math.inf
    return abs(math.log(max(a[1], 1) / max(b[1], 1))) + abs(math.log(max(a[2], 1) / max(b[2], 1)))


def scenario_weights(found: list[dict], shares: dict[str, float]) -> dict[str, dict]:
    """Each scenario's share of the benchmark's wall time: every traffic regime ("kind/users/prompt tokens": share) goes
    to the measured scenario nearest to it (same kind; users and tokens on a log scale), so the shares of the scenarios
    sum to what the measured kinds cover; a scenario nearest to no traffic regime gets 0 (not in the benchmark).
    A shape (S@b<n>p<tokens>) is a measurement of the regime it ran; a variant (a flag set) is not traffic."""
    scen = {}
    for s in found:
        if not s.get("variant"):
            scen.setdefault(s["scenario"], _parse(s["regime"]))
    out = {sid: {"share": 0.0, "from": []} for sid in scen}
    for key, share in shares.items():
        t = _parse(key)
        if t is None:
            continue
        best = min(((d, sid) for sid, r in scen.items() if r and (d := _distance(t, r)) < math.inf), default=None)
        if best:
            out[best[1]]["share"] += float(share)
            out[best[1]]["from"].append(key)
    return out


def shares_from_workload_regime(wr: dict, found: list[dict]) -> dict[str, float]:
    """Fallback when the benchmark lane has not written traffic shares: the run's workload regime (prompt work's share of
    step time at the benchmark's concurrency) as two regimes, decode at that concurrency and prompt reading. Context is
    not in the workload regime, so decode goes to the measured scenario nearest in users (its tokens)."""
    conc = sorted(int(c) for c in (wr.get("shares") or {}))
    if not conc:
        return {}
    c = conc[len(conc) // 2]
    pf = float((wr.get("shares") or {}).get(str(c), wr.get("prefill_share") or 0.0))
    dec = [s for s in found if s["kind_of_step"] == "decode" and "@" not in s["scenario"]]
    pre = [s for s in found if s["kind_of_step"] == "prefill" and "@" not in s["scenario"]]
    out = {}
    if dec:
        tok = min(dec, key=lambda s: (abs(math.log(max(s["batch"], 1) / c)), s["prompt_tokens"]))["prompt_tokens"]
        out[f"decode/{c}/{tok}"] = round(1.0 - pf, 4)
    if pre:
        out[f"prefill/1/{min(s['prompt_tokens'] for s in pre)}"] = round(pf, 4)
    return out


COVER_DIST = math.log(2)  # a regime more than this from every measured one (e.g. twice the users) is not covered
BASE_OF = {"decode": "D4", "mixed": "M1", "prefill": "P2"}  # the plan's scenario a shape of each kind is taken from


def coverage(found: list[dict], record: dict, min_share: float = 0.02) -> list[dict]:
    """The benchmark's traffic regimes (a traffic_shares record) with at least `min_share` of its time that no measured
    scenario is near (users and tokens on a log scale, same kind), largest first: the profile measures where the
    benchmark spends its time, not fixed short shapes (KB method/profile-scenarios-from-traffic-shares)."""
    measured = [_parse(s["regime"]) for s in found if not s.get("variant")]
    ev = record.get("evidence") or {}
    out = []
    for key, share in sorted((record.get("shares") or {}).items(), key=lambda x: -x[1]):
        t = _parse(key)
        if t is None or share < min_share or t[0] not in BASE_OF:
            continue
        d = min((_distance(t, r) for r in measured if r), default=math.inf)
        if d > COVER_DIST:
            out.append({"key": key, "share": share, "kind": t[0], "batch": int(t[1]), "prompt_tokens": int(t[2]),
                        "distance": None if d == math.inf else round(d, 3),
                        "client_step_ms": (ev.get(key) or {}).get("mean_step_ms") if isinstance(ev, dict) else None})
    return out


def cover_plan(gaps: list[dict], planned_tokens: int, max_shapes: int = 5) -> dict:
    """One profile job for the largest uncovered regimes of one kind (one engine start), each shape with its prediction
    written before the job: the driver's step within 25% of the client's step for that regime, the GPU idle under 5%."""
    kind = gaps[0]["kind"]
    base = BASE_OF[kind]
    mine = [g for g in gaps if g["kind"] == kind][:max_shapes]
    shapes, pred = [], []
    for g in mine:
        b, tok = (1 if kind == "prefill" else g["batch"]), g["prompt_tokens"]
        shapes.append({"batch": b, "prompt_tokens": tok})
        c = g.get("client_step_ms")
        pred.append({"shape": f"{base}@b{b}" + (f"p{tok}" if tok != planned_tokens else ""), "key": g["key"],
                     "share": g["share"], "client_step_ms": c,
                     "predicted": (f"step {round(0.75 * c, 1)}-{round(1.25 * c, 1)} ms" if c else "step not predicted "
                                   "(no client step for this regime)") + ", GPU idle under 5% of the step",
                     "wrong_if": "step outside that range, or idle at 5% of the step or more",
                     "expect": {"step_ms": [round(0.75 * c, 3), round(1.25 * c, 3)] if c else None, "idle_share_max": 0.05}})
    return {"step_kind": kind, "scenario": base, "keys": [g["key"] for g in mine],
            "share": round(sum(g["share"] for g in mine), 4),
            "params": {"job": job_of(base), "only": [base], "host_sampling": True, "prompts": "agentx",
                       "shapes": {base: shapes}}, "predictions": pred}


def window_steps(records: list[dict]) -> dict[str, dict]:
    """Each scenario's first timed window: the driver's median step, GPU busy and idle per step (rank 0)."""
    out = {}
    for rec in records:
        for w in rec.get("windows") or []:
            r0 = _driver(((w or {}).get("recorded") or {}).get("ranks") or [])
            steps = [s for s in (w or {}).get("step_ms") or [] if s is not None]
            if r0 is not None and rec["scenario"]["id"] not in out:
                out[rec["scenario"]["id"]] = {"step_ms": round(statistics.median(steps), 3) if steps else None,
                                              "busy_ms": r0.get("busy_ms"), "gap_ms": r0.get("gap_ms")}
    return out


def _site_window(records: list[dict], site: dict) -> list[dict]:
    """Pair the same shape and logical window across jobs, including windows with no residual sites."""
    out = []
    for rec in records:
        sc = rec.get("scenario") or {}
        if rec.get("error") or sc.get("id", "").split("@")[0] != site["scenario"].split("@")[0]:
            continue
        if ran_batch(rec) != site["batch"] or sc.get("prompt_tokens") != site["prompt_tokens"]:
            continue
        for index, w in enumerate(rec.get("windows") or []):
            if not w:
                continue
            if "window_index" in site:
                if index != site["window_index"]:
                    continue
            elif site.get("window") is not None and w.get("k") != site["window"]:
                continue
            out.append({**rec, "windows": [{**w, "k": site.get("window", index)}]})
            break
    return out


def cover_verdict(plan: dict, records: list[dict]) -> list[dict]:
    got = window_steps(records)
    out = []
    for p in plan["predictions"]:
        m = got.get(p["shape"])
        if not m or not m["step_ms"]:
            out.append({**p, "verdict": "not measured", "measured": m})
            continue
        e = p["expect"]
        idle = (m["gap_ms"] or 0.0) / m["step_ms"]
        inside = (e["step_ms"] is None or e["step_ms"][0] <= m["step_ms"] <= e["step_ms"][1]) and idle < e["idle_share_max"]
        out.append({**p, "verdict": "inside" if inside else "wrong", "measured": {**m, "idle_share": round(idle, 4)}})
    return out


def rank(found: list[dict], weights: dict | None = None, basis: str | None = None) -> list[dict]:
    """Seconds lost per hour of traffic: the scenario's share of the benchmark's wall time (weights: {scenario id:
    share} or {regime: share}; a drill-down shape or a variant takes its scenario's; equal shares when none is known,
    and the site says so), split over the scenario's windows, x 3600 x lost / step."""
    weights = weights or {}
    out = []
    for s in found:
        w = weights.get(s["scenario"], weights.get(s["scenario"].split("@")[0], weights.get(s["regime"])))
        share = float(w) if w is not None else None
        step = s.get("mean_step_ms") or s["step_ms"]
        frac = s["lost_ms"] / step if step else 0.0
        per_window = (share if share is not None else 1.0) / max(1, s.get("windows_of_scenario") or 1)
        out.append({**s, "share_of_traffic": share, "lost_fraction_of_step": round(frac, 4),
                    "seconds_lost_per_hour": round(per_window * HOUR_S * frac, 2),
                    "weighted_by": (basis or "the fixed benchmark's traffic") if share is not None else
                    "not weighted: no traffic share for this scenario yet (counted as the whole hour)"})
    return sorted(out, key=lambda s: -s["seconds_lost_per_hour"])


# ---- drill-down, levers, briefs, the site's gate --------------------------------------------------------------------
def scaling(found: list[dict], site: dict) -> dict:
    """The site's lost time at half the users (same tokens) and at half the tokens (same users) over its own, from the
    drill-down shapes of the same scenario in these records (ids S, S@b<n>, S@b<n>p<tokens>). A shape whose window was
    recorded but has no site of this kind lost nothing of it: ratio 0, a measurement (Inkling D4 run 3: the host work
    at 19 users x 100k is gone at 10 x 100k and at 19 x 50k)."""
    base, out = site["scenario"].split("@")[0], {}
    if not site["lost_ms"]:
        return out
    shapes: dict[str, dict] = {}
    for s in found:
        if s["scenario"] == site["scenario"] or s["scenario"].split("@")[0] != base or s.get("variant"):
            continue
        sh = shapes.setdefault(s["scenario"], {"batch": s["batch"], "prompt_tokens": s["prompt_tokens"], "lost_ms": 0.0,
                                               "step_ms": s["step_ms"]})
        if s["kind"] == site["kind"]:
            sh["lost_ms"] += s["lost_ms"]
    for sid, sh in shapes.items():
        rb, rt = sh["batch"] / site["batch"], (sh["prompt_tokens"] or 0) / (site["prompt_tokens"] or 1)
        row = {"ratio": round(sh["lost_ms"] / site["lost_ms"], 3), "scenario": sid, "batch": sh["batch"],
               "prompt_tokens": sh["prompt_tokens"], "lost_ms": round(sh["lost_ms"], 3), "step_ms": sh["step_ms"]}
        if 0.4 <= rb <= 0.6 and abs(rt - 1) < 0.05:
            out["half_users"] = row
        elif abs(rb - 1) < 0.05 and 0.4 <= rt <= 0.6:
            out["half_tokens"] = row
    return out


def job_of(scenario_id: str) -> str | None:
    """The profile plan's job that runs this scenario (arc/profile_phase.JOB_PLAN; D3-16 runs where D3 runs)."""
    from arc.profile_phase import JOB_PLAN
    base = scenario_id.split("@")[0]
    return next((j for j, ids, tools in JOB_PLAN if tools != ("ncu",) and (base in ids or base.split("-")[0] in ids)), None)


def needs_drill(site: dict, found: list[dict]) -> str | None:
    """Why this site must be measured again before a lever is chosen, or None: its kind is not measured (H0), its host
    stacks were not sampled, or (a decode step) it has no drill-down at half the users and half the tokens."""
    if site["kind"] == "H0":
        return "the idle's kind is not measured (no idle split, or no call matched): host sampled again with the copy calls"
    if site["kind"] != "H1":
        return None
    if not (site.get("evidence") or {}).get("stacks"):
        return "host work before the next launch with no sampled stacks: which code it is is not measured"
    if site["kind_of_step"] == "decode" and site["batch"] >= 2 and not scaling(found, site):
        return "host work before the next launch: whether it grows with users or with tokens held is not measured"
    return None


def drill_plan(site: dict, why: str) -> dict:
    """The drill-down for one site, with its predictions written before the job: the scenario host sampled at the shape
    that ran; for a decode step also at half the users and at half the tokens. The predictions are the hypothesis the
    levers rest on (docs/v3_overheads.md section 8): host work before the launch, growing with the tokens held."""
    sid, b, tok, idle = site["scenario"], int(site["batch"]), int(site["prompt_tokens"] or 0), float(site["gap_ms"])
    shapes = [{"batch": b, "prompt_tokens": tok}]
    pred = [{"shape": f"{sid}@b{b}", "measure": "idle per step and its split",
             "predicted": f"idle {round(0.75 * idle, 2)}-{round(1.25 * idle, 2)} ms per step, at least 80% before the launch",
             "wrong_if": "before-launch under 80% of the idle (then it is waiting, not host work)",
             "expect": {"idle_ms": [round(0.75 * idle, 3), round(1.25 * idle, 3)], "before_share_min": 0.8}}]
    if site["kind_of_step"] == "decode" and b >= 2:
        shapes.append({"batch": b // 2, "prompt_tokens": tok})
        pred.append({"shape": f"{sid}@b{b // 2}", "measure": "host idle at half the users over the full shape's",
                     "predicted": f"{OL.HELD[0]}-{OL.HELD[1]} of the full shape's", "wrong_if": f"outside {OL.HELD}",
                     "expect": {"ratio": list(OL.HELD), "of": "half_users"}})
        if tok >= 2048:
            shapes.append({"batch": b, "prompt_tokens": tok // 2})
            pred.append({"shape": f"{sid}@b{b}p{tok // 2}", "measure": "host idle at half the tokens over the full shape's",
                         "predicted": f"{OL.HELD[0]}-{OL.HELD[1]} of the full shape's (it grows with the tokens held)",
                         "wrong_if": f"outside {OL.HELD} (then it grows with users, or is fixed)",
                         "expect": {"ratio": list(OL.HELD), "of": "half_tokens"}})
    base = sid.split("@")[0]
    return {"scenario": base, "site_kind": site["kind"], "why": why, "lost_ms": site["lost_ms"], "gap_ms": idle,
            "params": {"job": job_of(base), "only": [base], "host_sampling": True, "shapes": {base: shapes}},
            "predictions": pred}


def drill_verdict(plan: dict, found: list[dict]) -> dict:
    """Each of the drill-down's predictions against what its records measured: the full shape's idle and split, and the
    host work at half the users and at half the tokens over the full shape's (any shapes at those ratios: scaling())."""
    full_id = plan["predictions"][0]["shape"]
    rows = [s for s in found if s["scenario"] == full_id]
    h1 = next((s for s in rows if s["kind"] == "H1"), None)
    sc = scaling(found, h1) if h1 else {}
    out = []
    for p in plan["predictions"]:
        e = p["expect"]
        if not rows:
            out.append({**p, "verdict": "not measured", "measured": None})
            continue
        if "idle_ms" in e:
            idle, before = rows[0]["gap_ms"], (h1 or {}).get("lost_ms", 0.0)
            share = before / idle if idle else 0.0
            ok, inside = share >= e["before_share_min"], e["idle_ms"][0] <= idle <= e["idle_ms"][1]
            measured = {"idle_ms": idle, "before_ms": before, "before_share": round(share, 3),
                        "kinds": {s["kind"]: s["lost_ms"] for s in rows}}
        else:
            row = sc.get(e["of"])
            if row is None:
                out.append({**p, "verdict": "not measured", "measured": None})
                continue
            ok = inside = e["ratio"][0] <= row["ratio"] <= e["ratio"][1]
            measured = row
        out.append({**p, "verdict": "inside" if ok and inside else "outside the range, not wrong" if ok else "wrong",
                    "measured": measured})
    return {"scenario": plan["scenario"], "results": out,
            "summary": "; ".join(f"{r['shape']}: {r['verdict']}" for r in out)}


def levers(site: dict, sc: dict | None = None) -> list[str]:
    return [lv for lv, _ in OL.applicable(site, sc)]


def flag_of(site: dict, lever: str) -> str:
    return f"ARC_V3_{lever}_{re.sub(r'[^A-Z0-9]', '_', site['scenario'].split('@')[0].upper())}"


def brief(site: dict, lever: str, why: str = "", sc: dict | None = None) -> dict:
    """An agent task for one site and lever: the evidence, the flag to add (read at run time, default off), the gate,
    and the prediction it must write before its first GPU run."""
    keep = ("scenario", "regime", "kind", "lost_ms", "step_ms", "mean_step_ms", "busy_ms", "batch", "prompt_tokens",
            "tag", "window", "window_index", "seconds_lost_per_hour")
    return {"site": {k: site[k] for k in keep if k in site}, "lever": lever, "lever_text": LEVERS[lever], "why": why,
            "evidence": site.get("evidence"), "scaling": sc or {}, "flag": flag_of(site, lever),
            "flag_rule": "the change is on by default; the flag set to 0 turns it off, read at run time (per step), so the "
                         "site gate measures it on and off in one engine and the benchmark gate measures it on",
            "gate": ["quality: benchmark scores within 1.0 point below the reference",
                     "the site's own profile, the change on and off through its flag (variants in one engine)",
                     "the fixed benchmark: no load worse", "independent review"],
            "prediction": OL.prediction_frame(site, lever),
            "prediction_required": "lost ms at this site after the change, and what proves it wrong, before any GPU run"}


def verdict(before: dict, after: dict, others_before: list[dict], others_after: list[dict], spread_ms: float) -> dict:
    """The site's own gate: its lost time down by half or more, the step's median down, and no other site up beyond the
    windows' spread."""
    def key(s):
        return s["kind"], s["scenario"].removesuffix("@off"), s.get("window")

    down = before["lost_ms"] - after["lost_ms"]
    old = {key(s): s["lost_ms"] for s in others_before}
    new = {key(s): s["lost_ms"] for s in others_after}
    # An absent kind costs zero in its own window; moving the loss to a new kind is a regression too.
    worse = [(k[0], k[1], new[k]) for k in sorted(old.keys() | new.keys(), key=str)
             if new.get(k, 0.0) - old.get(k, 0.0) > spread_ms]
    same = key(before) == key(after)
    ok = same and down >= 0.5 * before["lost_ms"] and after["step_ms"] < before["step_ms"] and not worse
    why = ["different site or window" if not same else "",
           f"lost {after['lost_ms']} of {before['lost_ms']} ms (needs at most half)" if down < 0.5 * before["lost_ms"] else "",
           f"step {after['step_ms']} not below {before['step_ms']} ms" if after["step_ms"] >= before["step_ms"] else "",
           f"other sites worse: {[(kind, sid) for kind, sid, _ in worse]}" if worse else ""]
    return {"pass": ok, "lost_before_ms": before["lost_ms"], "lost_after_ms": after["lost_ms"],
            "step_before_ms": before["step_ms"], "step_after_ms": after["step_ms"],
            "others_worse": worse,
            "why": "pass" if ok else "; ".join(x for x in why if x)}


def proposals(ranked: list[dict], min_lost_s_per_h: float, max_sites: int, found: list[dict] | None = None) -> list[dict]:
    """Levers for the largest sites, in the shape the orchestrator's lever stream takes: one per (site, applicable
    lever), each carrying its brief. A shape is a site of the regime it measured; variants are not sites."""
    out, n = [], 0
    for s in ranked:
        if s.get("variant") or s["seconds_lost_per_hour"] < min_lost_s_per_h or n >= max_sites:
            continue
        n += 1
        pool = found or ranked  # how the site's family scales is measured on its full shape (the scenario's own record)
        head = next((x for x in pool if x["scenario"] == s["scenario"].split("@")[0] and x["kind"] == s["kind"]), s)
        sc = scaling(pool, head)
        for lv, why in OL.applicable(s, sc):
            b = brief(s, lv, why, sc)
            out.append({"cause": f"overhead/{s['kind']}", "lever": f"{LEVERS[lv]}: {s['scenario']} {s['kind']} "
                        f"{s['lost_ms']} ms of a {s['step_ms']} ms step", "lane": LANE_OF[lv],
                        # the accounting row the site's time is in (arc/accounting.py: wall - GPU busy is host gap)
                        "phase": "collectives" if s["kind"] == "H7" else (
                            "prefill" if s["kind_of_step"] in ("prefill", "mixed") else "host gap"),
                        "regime": s["regime"], "lost_s_per_h": s["seconds_lost_per_hour"],
                        "est_gain_pct": round(min(95.0, 100 * s["seconds_lost_per_hour"] / HOUR_S), 2),
                        "brief": b, "evidence": json.dumps({k: b[k] for k in ("site", "why", "evidence", "scaling", "flag",
                                                                               "flag_rule", "gate", "prediction",
                                                                               "prediction_required")}, default=str),
                        "numbers": {"lever": lv, "kind": s["kind"]}})
    return out


class OverheadLoop:
    """The orchestrator's loop phase calls turn() once per round (after the kernel loop's): it reads the newest profile
    records, ranks the overhead sites and proposes levers through the same stream and lanes agents' proposals use, once
    per lever text. Between a round's gates and its integration, gate() measures each confirmed overhead lever on its
    site (the profile job, the change on and off through its flag in one engine) and lets through only those that pass.
    After a merge the integrated engine's site is measured again (remeasure), and a site down to half or less is closed.
    Records go to the ledger stream `oloop`: sites, drill_planned, drill_result, task (the brief), gate_started, gate,
    remeasure_planned, remeasure_result, gap_closed."""

    def __init__(self, orch):
        self.o = orch

    @property
    def cfg(self):
        return self.o.spec.overhead_loop

    def recs(self, kind: str | None = None) -> list[dict]:
        return [r for r in self.o.read("oloop") if kind is None or r.get("kind") == kind]

    def turn(self) -> int:
        if not self.cfg.enabled:
            return 0
        recs = records_of(*self.profile_dirs())
        if not recs:
            if not self.recs("no_profile"):
                self.o.rec("oloop", "no_profile", summary="no profile records in this run yet: the profile phase runs first")
            return 0
        found = sites(recs)
        w, basis = self.weights(found)
        ranked = rank(found, w, basis)
        for step in (lambda: self.remeasure(found) + self.cover(found), lambda: self.drill(ranked, found)):
            if step():  # measured again: rank on the new records
                recs = records_of(*self.profile_dirs())
                found = sites(recs)
                w, basis = self.weights(found)
                ranked = rank(found, w, basis)
        self.close(ranked)
        items = proposals(ranked, self.cfg.min_lost_s_per_h, self.cfg.max_sites, found)
        added = self.propose(items)
        tags = sorted({r["_tag"] for r in recs})
        self.o.rec("oloop", "sites", profiles=tags, sites=ranked[:20], proposed=added, weighted_by=basis,
                   summary=f"{len(ranked)} overhead sites in profile(s) {', '.join(tags)}, {added} new lever(s); largest: "
                           + "; ".join(f"{s['scenario']} {s['kind']} {s['lost_ms']} ms ({s['seconds_lost_per_hour']} s/h)"
                                       for s in ranked[:3]))
        return added

    def profile_dirs(self) -> list[Path]:
        """This run, and the run named in overhead_loop.profile_run (its v1 pass), when there is one."""
        from arc.ledger import ROOT
        return [self.o.dir] + ([ROOT / "runs" / self.cfg.profile_run] if self.cfg.profile_run else [])

    def weights(self, found: list[dict]) -> tuple[dict, str | None]:
        """{scenario id: share} of the fixed benchmark's wall time. First choice: the benchmark lane's traffic shares
        (ledger stream `accounting`, kind `traffic_shares`, {"shares": {"<kind>/<users>/<tokens>": share}, "source": file},
        in this run's ledger or overhead_loop.traffic_run's; kind decode/prefill/mixed, users the requests in the step,
        tokens the context each holds for decode, the depth read for prefill, the prompt's length for mixed; the shares
        are of the load's engine wall time and sum to 1); else the run's workload regime (prompt work vs decode at the
        benchmark's concurrency); else none."""
        acc = self.o.read("accounting")
        tr = self.traffic()
        if tr:
            sw = scenario_weights(found, tr.get("shares") or {})
            return {k: v["share"] for k, v in sw.items()}, f"the fixed benchmark's traffic ({tr.get('source')})"
        wr = [r for r in acc if r.get("kind") == "workload_regime"]
        if wr:
            sw = scenario_weights(found, shares_from_workload_regime(wr[-1], found))
            return ({k: v["share"] for k, v in sw.items()},
                    "the run's workload regime (prompt work vs decode at the benchmark's concurrency; context not measured)")
        return {}, None

    def traffic(self) -> dict | None:
        """The newest traffic_shares record: this run's own, else overhead_loop.traffic_run's (the benchmark lane writes
        it in the benchmark run's ledger)."""
        rows = [r for r in self.o.read("accounting") if r.get("kind") == "traffic_shares"]
        if not rows and self.cfg.traffic_run:
            from arc import ledger
            rows = [r for r in ledger.read(self.cfg.traffic_run, "accounting") if r.get("kind") == "traffic_shares"]
        return rows[-1] if rows else None

    def cover(self, found: list[dict]) -> int:
        """Measure the benchmark's traffic regimes no profile scenario is near (coverage()), largest first: one profile
        job per turn for one kind's regimes, its predictions on the ledger before it runs, its verdict after. Each
        regime once; without a traffic record or spec.overhead_loop.profile_job, nothing (recorded once)."""
        tr = self.traffic()
        if not tr:
            return 0
        asked = {k for r in self.recs("cover_planned") if any(x.get("tag") == r["tag"] for x in self.recs("cover_result"))
                 for k in r.get("keys") or []}
        gaps = [g for g in coverage(found, tr, self.cfg.cover_min_share) if g["key"] not in asked]
        if not gaps:
            return 0
        from arc.profile_phase import LONG_TOKENS
        plan = cover_plan(gaps, int((self.cfg.profile_job or {}).get("long_tokens") or LONG_TOKENS))
        if not self.cfg.profile_job or not plan["params"]["job"]:
            if not any(r.get("keys") == plan["keys"] for r in self.recs("cover_needed")):
                self.o.rec("oloop", "cover_needed", **plan, summary=f"{plan['share']:.3f} of the benchmark's time in "
                           f"{len(plan['keys'])} {plan['step_kind']} regime(s) no scenario measures; no profile_job, so recorded")
            return 0
        tag = f"oloop-cover-{len(self.recs('cover_planned')) + 1}"
        params = {**self.cfg.profile_job, **plan["params"], "tag": tag}
        self.o.rec("oloop", "cover_planned", **{**plan, "params": params}, tag=tag, source=tr.get("source"),
                   summary=f"coverage {tag}: {plan['step_kind']} at {', '.join(plan['keys'])} ({plan['share']:.3f} of the "
                           f"benchmark's time, measured by no scenario); predicted: "
                           + "; ".join(f"{p['shape']} {p['predicted']}" for p in plan["predictions"]))
        res = self.o.job("profile", params, tag)
        got = load(self.o.dir / "profile" / tag) if not res.get("error") else []
        v = cover_verdict(plan, got) if got else []
        self.o.rec("oloop", "cover_result", tag=tag, keys=plan["keys"], error=res.get("error"), results=v,
                   summary=f"coverage {tag}: " + ("; ".join(f"{r['shape']} {r['verdict']}" for r in v) if got else
                                                  f"failed: {str(res.get('error'))[:200]}"))
        return 1

    def propose(self, items: list[dict]) -> int:
        """Each (scenario, site kind, lever) once: a new measurement changes the numbers in a lever's text, not the task
        (a lever that failed its gate is not proposed again by the next profile)."""
        from arc.orchestrator import LEVER_LANES
        key = lambda b: (b["site"]["scenario"].split("@")[0], b["site"]["kind"], b["lever"])  # noqa: E731
        known, n = set(self.o.lever_states()), 0
        tasked = {key(r["brief"]) for r in self.recs("task")}
        for it in items:
            if it["lane"] not in LEVER_LANES or not self.o.spec.lanes.enabled(it["lane"]) or it["lever"] in known \
                    or key(it["brief"]) in tasked:
                continue
            known.add(it["lever"])
            tasked.add(key(it["brief"]))
            n += 1
            self.o.rec("levers", "lever_proposed", lever=it["lever"], lane=it["lane"], phase=it["phase"],
                       regime=it["regime"], est_gain_pct=it["est_gain_pct"], evidence=it["evidence"][:4000], provides=[],
                       status="proposed", source="overhead-loop", approach=it["cause"])
            self.o.rec("oloop", "task", lever=it["lever"], lane=it["lane"], brief=it["brief"],
                       summary=f"task {it['brief']['lever']} for {it['brief']['site']['scenario']} "
                               f"{it['brief']['site']['kind']}: {it['brief']['why']}")
        return n

    def drill(self, ranked: list[dict], found: list[dict]) -> int:
        """Measure before choosing a lever (docs/v3_overheads.md section 2): the largest site whose kind, stacks or
        scaling is not measured gets one profile job, its predictions on the ledger before it runs, its verdict after.
        One per turn, once per scenario (a drill-down cut off before its result runs again); without
        spec.overhead_loop.profile_job the drill-down is recorded as needed."""
        asked = {r["scenario"] for r in self.recs("drill_result")} | {r["scenario"] for r in self.recs("drill_needed")}
        for s in ranked:
            base = s["scenario"].split("@")[0]
            if "@" in s["scenario"] or s["seconds_lost_per_hour"] < self.cfg.min_lost_s_per_h or base in asked:
                continue
            why = needs_drill(s, found)
            if not why:
                continue
            plan = drill_plan(s, why)
            if not self.cfg.profile_job or not plan["params"]["job"]:
                self.o.rec("oloop", "drill_needed", **plan, summary=f"{base} {s['kind']} needs a drill-down ({why}); no "
                           "profile_job in spec.overhead_loop, so it is recorded, not run")
                return 0
            n = len(self.recs("drill_planned")) + 1
            tag = f"oloop-drill-{n}"
            params = {**self.cfg.profile_job, **plan["params"], "tag": tag}
            self.o.rec("oloop", "drill_planned", **{**plan, "params": params}, tag=tag,
                       summary=f"drill-down {tag} for {base} {s['kind']} ({why}); predicted: "
                               + "; ".join(f"{p['shape']} {p['predicted']}" for p in plan["predictions"]))
            res = self.o.job("profile", params, tag)
            got = sites(load(self.o.dir / "profile" / tag)) if not res.get("error") else []
            v = drill_verdict(plan, got) if got else {"scenario": base, "results": [], "summary": "not measured"}
            self.o.rec("oloop", "drill_result", tag=tag, error=res.get("error"), scenario=base, results=v["results"],
                       summary=f"drill-down {tag} for {base}: " + (v["summary"] if got else f"failed: {str(res.get('error'))[:200]}"))
            return 1
        return 0

    def task_of(self, lever: str) -> dict | None:
        hits = [r for r in self.recs("task") if r.get("lever") == lever]
        return hits[-1]["brief"] if hits else None

    # ---- the site's own gate (docs/v3_overheads.md section 5, step 2) ------------------------------------------------
    def gate(self, confirmed: list[dict]) -> list[dict]:
        """The confirmed verdicts that may integrate: every overhead lever must also pass its site's own profile (the
        change on, and off through its flag, in one engine at the lever's commit); others pass through untouched. A commit
        is measured once."""
        if not self.cfg.enabled:
            return confirmed
        out = []
        for v in confirmed:
            b = self.task_of(v.get("lever", ""))
            if b is None:
                out.append(v)
                continue
            done = [r for r in self.recs("gate") if r.get("lever") == v["lever"] and r.get("commit") == v.get("commit")]
            g = done[-1] if done else self.measure(v, b)
            if g["pass"]:
                out.append(v)
            elif not done:
                self.o.set_lever(v["lever"], "failed", owner=v.get("agent"), branch=v.get("branch"), commit=v.get("commit"),
                                 evidence=f"the site's own gate ({g['tag']}): {g['why']}"[:600])
        return out

    def measure(self, v: dict, b: dict) -> dict:
        """One profile job on the lever's commit: the site's scenario (at the shape that ran) with the change on (its
        default), and again as a variant with its flag at 0 (off) in the same engine; the verdict on the site's lost time
        and the step, off before and on after."""
        from contextlib import nullcontext
        from arc import agents

        site, n = b["site"], len(self.recs("gate")) + 1
        tag = f"oloop-gate-{n}"
        sid = site["scenario"].split("@")[0]
        params = {**(self.cfg.profile_job or {}), "job": job_of(sid), "tag": tag, "only": [sid], "host_sampling": True,
                  "variants": [{"suffix": "off", "env": {b["flag"]: "0"}}],
                  "shapes": {sid: [{"batch": site["batch"], "prompt_tokens": site["prompt_tokens"]}]}}
        git_lock = getattr(self.o, "_git_lock", nullcontext())
        try:
            with git_lock:
                wt, _ = agents.worktree(self.o.rid, tag, v["commit"], sparse=self.o.sparse)
        except Exception as e:  # noqa: BLE001 - recorded: the gate fails without a checkout
            return self.gate_rec(v, b, tag, {"pass": False, "why": f"no checkout of {str(v.get('commit'))[:12]}: {e}"[:300]})
        try:
            params["resin_src"] = str(wt)
            self.o.rec("oloop", "gate_started", lever=v["lever"], commit=v.get("commit"), tag=tag, params=params,
                       prediction=b.get("prediction"),
                       summary=f"site gate {tag}: {site['scenario']} {site['kind']} with the change on, and off ({b['flag']}=0)")
            res = self.o.job("profile", params, tag)
        finally:
            with git_lock:
                agents.remove_worktree(wt)
        if res.get("error"):
            return self.gate_rec(v, b, tag, {"pass": False, "why": f"the profile job failed: {str(res['error'])[:300]}"})
        records = _site_window(load(self.o.dir / "profile" / tag), site)
        found = sites(records)
        on = [s for s in found if not s.get("variant")]
        off = [s for s in found if s.get("variant") == "off"]
        before = next((s for s in off if s["kind"] == site["kind"]), None)
        if before is None:
            return self.gate_rec(v, b, tag, {"pass": False, "why": f"the window with the change off has no {site['kind']} "
                                                                   "site: the measurement does not show the site it was asked for"})
        on_id = before["scenario"].removesuffix("@off")
        steps = window_steps([r for r in records if not r["scenario"].get("variant")])
        step_on = steps.get(on_id, {}).get("step_ms")
        if not step_on:
            return self.gate_rec(v, b, tag, {"pass": False, "why": "the window with the change on recorded nothing"})
        after = next((s for s in on if s["scenario"] == on_id and s["kind"] == site["kind"]),
                     {**before, "scenario": on_id, "lost_ms": 0.0, "step_ms": step_on})
        g = verdict(before, after, [s for s in off if s["kind"] != site["kind"]],
                    [s for s in on if s["kind"] != site["kind"]], 0.05 * before["step_ms"])
        return self.gate_rec(v, b, tag, g)

    def gate_rec(self, v: dict, b: dict, tag: str, g: dict) -> dict:
        g = {**g, "tag": tag}
        self.o.rec("oloop", "gate", lever=v["lever"], commit=v.get("commit"), site=b["site"], flag=b["flag"],
                   prediction=b.get("prediction"), **g,
                   summary=f"site gate {tag} for {b['site']['scenario']} {b['site']['kind']}: "
                           + ("pass" if g["pass"] else f"fail: {g['why']}"))
        return g

    def remeasure(self, found: list[dict]) -> int:
        """After a merge (docs/v3_overheads.md section 5): the integrated engine's site measured again, once per merged
        lever, at the site's shape, its prediction (the site gate's number) on the ledger first. One scenario per turn."""
        if not self.cfg.profile_job:
            return 0
        merged = {k for k, st in self.o.lever_states().items() if st.get("status") == "merged"}
        done = {lv for r in self.recs("remeasure_result") for lv in r.get("levers") or []}
        todo: dict[str, list[dict]] = {}
        for g in self.recs("gate"):
            if g["pass"] and g["lever"] in merged and g["lever"] not in done:
                todo.setdefault(g["site"]["scenario"].split("@")[0], []).append(g)
        if not todo:
            return 0
        sid, gates = next(iter(todo.items()))
        site = gates[-1]["site"]
        n = len(self.recs("remeasure_planned")) + 1
        tag = f"oloop-after-{n}"
        integ, branch = self.o.integration()
        params = {**self.cfg.profile_job, "job": job_of(sid), "tag": tag, "only": [sid], "host_sampling": True,
                  "shapes": {sid: [{"batch": site["batch"], "prompt_tokens": site["prompt_tokens"]}]},
                  "resin_src": str(integ)}
        want = max(g["lost_after_ms"] for g in gates)
        levers = [g["lever"] for g in gates]
        self.o.rec("oloop", "remeasure_planned", scenario=sid, tag=tag, levers=levers, branch=branch, params=params,
                   predicted=f"{site['kind']} at most {round(1.25 * want + 0.5, 3)} ms per step (the site gate's "
                             f"{want} ms, +25% +0.5 ms)", wrong_if=f"above {round(0.5 * site['lost_ms'], 3)} ms (half of "
                                                                     f"{site['lost_ms']}): the merge did not keep the gain",
                   summary=f"re-measuring {sid} on {branch} after {len(levers)} merged overhead lever(s)")
        res = self.o.job("profile", params, tag)
        records = [] if res.get("error") else load(self.o.dir / "profile" / tag)
        measurements = {}
        for gate in gates:
            target = gate["site"]
            windows = [r for r in _site_window(records, target) if not r["scenario"].get("variant")]
            timed = next(iter(window_steps(windows).values()), None)
            if timed and timed["step_ms"]:
                loss = next((s["lost_ms"] for s in sites(windows) if s["kind"] == target["kind"]), 0.0)
                measurements[gate["lever"]] = {"lost_ms": loss, "step_ms": timed["step_ms"]}
        lost = measurements.get(levers[-1], {}).get("lost_ms")
        verdict_ = ("not measured" if lost is None else "inside" if lost <= 1.25 * want + 0.5
                    else "outside the range, not wrong" if lost <= 0.5 * site["lost_ms"] else "wrong")
        self.o.rec("oloop", "remeasure_result", scenario=sid, tag=tag, levers=levers, lost_ms=lost, verdict=verdict_,
                   measurements=measurements, error=res.get("error"), summary=f"{sid} {site['kind']} on {branch}: "
                   + (f"{lost} ms per step ({verdict_})" if lost is not None else f"failed: {str(res.get('error'))[:200]}"))
        return 1

    def close(self, ranked: list[dict]) -> None:
        """A site whose overhead lever merged and whose newest measurement shows at most half its lost time left ends
        `gap_closed` with both numbers (it stays in the queue, ranked by what is left)."""
        merged = {k for k, st in self.o.lever_states().items() if st.get("status") == "merged"}
        closed = {(r["scenario"], r["site_kind"]) for r in self.recs("gap_closed")}
        rows = self.recs()
        for pos, r in enumerate(rows):
            if r.get("kind") != "gate" or not r["pass"] or r["lever"] not in merged:
                continue
            s = r["site"]
            key = (s["scenario"], s["kind"])
            if key in closed:
                continue
            base = s["scenario"].split("@")[0]
            latest = next((m for m in reversed(rows[pos + 1:]) if m.get("kind") == "remeasure_result"
                           and m.get("scenario", "").split("@")[0] == base
                           and (not m.get("levers") or r["lever"] in m["levers"])), None)
            if latest and (latest.get("error") or latest.get("verdict") == "not measured"):
                continue
            window_key = "window_index" if "window_index" in s else "window"
            peers = [x for x in ranked if not x.get("variant") and x["scenario"].split("@")[0] == base
                     and x.get("tag") != s.get("tag") and (not latest or x.get("tag") == latest.get("tag"))
                     and all(x.get(k, s.get(k)) == s.get(k) for k in (window_key, "batch", "prompt_tokens") if k in s)]
            now = next((x for x in peers if x["kind"] == key[1]), None)
            if latest and "measurements" in latest:
                measured = latest["measurements"].get(r["lever"])
                if not measured:
                    continue
                now = {**measured, "tag": latest["tag"]}
            elif now is None and peers and (latest or str(peers[0].get("tag")).startswith("oloop-after-")):
                # Legacy rows lack per-lever measurements. A timed peer is evidence the window really ran.
                now = {**peers[0], "lost_ms": 0.0}
            elif now is None and latest and latest.get("lost_ms") == 0 and latest.get("step_ms"):
                now = {"lost_ms": 0.0, "step_ms": latest["step_ms"], "tag": latest.get("tag")}
            if now is not None and now["lost_ms"] <= 0.5 * s["lost_ms"]:
                closed.add(key)
                self.o.rec("oloop", "gap_closed", scenario=key[0], site_kind=key[1], lever=r["lever"],
                           lost_before_ms=s["lost_ms"], lost_now_ms=now["lost_ms"], step_before_ms=s["step_ms"],
                           step_now_ms=now["step_ms"], profile=now.get("tag"), at=time.time(),
                           summary=f"{key[0]} {key[1]}: {s['lost_ms']} -> {now['lost_ms']} ms per step after {r['lever'][:60]}")


def main(argv: list[str] | None = None) -> int:
    """Read profile records with the loop's own code, no GPU: the ranked sites, and for one scenario its drill-down's
    scaling, levers and (with --plan-from) the verdict on the predictions a drill-down plan makes for it.

        python -m arc.overhead_loop runs/<v1 run> [runs/<run> ...] [--scenario D4] [--plan-from <full-shape id>]"""
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--scenario")
    ap.add_argument("--plan-from", help="the scenario id of the full shape the drill-down's predictions are made from")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--tags", help="comma-separated job tags to read (one setting's jobs)")
    ap.add_argument("--traffic-run", help="weight by this run's traffic_shares record (ledger stream accounting)")
    a = ap.parse_args(argv)
    found = sites(records_of(*a.runs, tags=set(a.tags.split(",")) if a.tags else None))
    if a.traffic_run:
        from arc import ledger
        rows = [r for r in ledger.read(a.traffic_run, "accounting") if r.get("kind") == "traffic_shares"]
        sw = scenario_weights(found, rows[-1]["shares"]) if rows else {}
        ranked = rank(found, {k: v["share"] for k, v in sw.items()}, f"traffic of {a.traffic_run}") if rows else rank(found)
    else:
        ranked = rank(found)
    out: dict = {"sites": [{k: s.get(k) for k in ("scenario", "kind", "lost_ms", "step_ms", "busy_ms", "gap_ms", "batch",
                                                  "prompt_tokens", "tag", "window", "share_of_traffic",
                                                  "seconds_lost_per_hour")} for s in ranked[:a.top]]}
    if a.scenario:
        mine = [s for s in found if s["scenario"] == a.scenario and s["kind"] in ("H0", "H1")]
        out["scenario"] = [{"kind": s["kind"], "lost_ms": s["lost_ms"], "scaling": scaling(found, s),
                            "levers": OL.applicable(s, scaling(found, s)), "needs_drill": needs_drill(s, found),
                            "stacks": (s.get("evidence") or {}).get("stacks"), "ended_by": (s.get("evidence") or {}).get("ended_by")}
                           for s in mine]
    if a.plan_from:
        base = next((s for s in found if s["scenario"] == a.plan_from), None)
        if base is None:
            out["verdict"] = f"no record of {a.plan_from}"
        else:
            plan = drill_plan({**base, "scenario": a.plan_from.split("@")[0]}, "read from saved records")
            out["verdict"] = drill_verdict(plan, found)
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Run reliability: the load harness watches the engine (alive, healthy, within its deadline), a point re-runs once on a
restarted server, and every engine failure is kept for the verdict."""
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "infra" / "launcher"))

import loadgen  # noqa: E402

PY = sys.executable


class _Health:
    """A stand-in server: /health answers 200 while `ok`, 503 otherwise."""

    def __init__(self):
        self.ok = True
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                self.send_response(200 if outer.ok else 503)
                self.end_headers()

            def log_message(self, *a):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/health"


@pytest.fixture
def health():
    h = _Health()
    yield h
    h.httpd.shutdown()


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr(loadgen, "POLL_S", 0.05)
    monkeypatch.setattr(loadgen, "RESERVE_S", 0)


def _sleeper(s: float) -> list[str]:
    return [PY, "-c", f"import time; time.sleep({s})"]


def _engine():
    return subprocess.Popen(_sleeper(600))


def test_a_load_that_ends_normally_has_no_failure(tmp_path, health):
    r = loadgen.run(_sleeper(0.2), str(tmp_path / "c1"), alive=lambda: True, health_url=health.url,
                    rel={"health_every_s": 0.05})
    assert r["rc"] == 0 and r["failure"] is None


def test_an_engine_that_exits_mid_load_ends_the_load_with_a_classified_failure_not_an_exception(tmp_path):
    eng = _engine()
    threading.Timer(0.3, eng.kill).start()
    t = time.time()
    r = loadgen.run(_sleeper(60), str(tmp_path / "c1"), alive=lambda: eng.poll() is None)
    assert r["failure"]["class"] == "engine_exited" and time.time() - t < 30
    assert r["rc"] != 0 and r["failure"]["at"].endswith("Z") and r["failure"]["after_s"] >= 0.2


def test_a_server_that_stops_answering_is_unresponsive_only_after_the_whole_window(tmp_path, health):
    health.ok = False
    rel = {"health_every_s": 0.05, "unhealthy_after_s": 0.5}
    t = time.time()
    r = loadgen.run(_sleeper(60), str(tmp_path / "c1"), alive=lambda: True, health_url=health.url, rel=rel)
    assert r["failure"]["class"] == "engine_unresponsive" and 0.5 <= time.time() - t < 30
    health.ok = True  # one good answer resets the window: a brief miss is not a failure
    flips = threading.Timer(0.2, lambda: setattr(health, "ok", False))
    flips.start()
    threading.Timer(0.4, lambda: setattr(health, "ok", True)).start()
    r = loadgen.run(_sleeper(1.2), str(tmp_path / "c2"), alive=lambda: True, health_url=health.url,
                    rel={"health_every_s": 0.05, "unhealthy_after_s": 0.6})
    assert r["failure"] is None and r["rc"] == 0


def test_a_load_past_its_deadline_is_stopped_as_overran(tmp_path):
    r = loadgen.run(_sleeper(60), str(tmp_path / "c1"), alive=lambda: True, deadline=time.time() + 0.3)
    assert r["failure"]["class"] == "load_overran" and r["rc"] != 0


def test_readiness_names_an_exited_engine_and_a_server_that_never_answers(health):
    assert loadgen.ready([health.url], lambda: True, timeout_s=1) is None
    assert loadgen.ready([health.url], lambda: False, timeout_s=1)["class"] == "engine_exited"
    health.ok = False
    assert loadgen.ready([health.url], lambda: True, timeout_s=0.3, every_s=0.05)["class"] == "engine_unresponsive"


def _server(health, starts, rel=None):
    def start(n):
        starts.append(n)
        return _engine(), 0.1
    s = loadgen.Server(start, lambda p: (p.kill(), p.wait()), health.url, [health.url],
                       {"health_every_s": 0.05, "unhealthy_after_s": 0.5, "ready_timeout_s": 2, **(rel or {})})
    s.start()
    return s


def _measure(d, r):
    return {"conc": 4, "valid": r["rc"] == 0 and os.path.exists(d), "d": d}


def test_a_server_killed_mid_point_is_restarted_and_the_point_reruns_marked_after_restart(tmp_path, health):
    starts = []
    srv = _server(health, starts)
    first = srv.proc
    threading.Timer(0.3, first.kill).start()
    runs = []

    def argv(d):
        runs.append(d)
        return _sleeper(60 if len(runs) == 1 else 0.2)
    d = str(tmp_path / "c4")
    pt = loadgen.run_point(srv, 4, d, argv, _measure, duration_s=1, container_end=time.time() + 3600)
    assert starts == [0, 1] and srv.restarts == 1 and srv.alive() and srv.proc is not first
    assert pt["valid"] and pt["after_restart"] and pt["failed_attempts"][0]["failure"]["class"] == "engine_exited"
    assert pt["failed_attempts"][0]["dir"] == "c4.attempt-1" and (tmp_path / "c4.attempt-1" / "harness.stdout").exists()
    f, = srv.failures
    assert f["class"] == "engine_exited" and f["conc"] == 4 and f["restarted"] and f["at"].endswith("Z")
    srv.stop()


def test_the_restart_limit_holds_and_a_second_death_fails_the_point(tmp_path, health):
    srv = _server(health, [], {"server_restarts": 1})
    srv.restarts = 1  # the job's one restart is used
    threading.Timer(0.3, srv.proc.kill).start()
    pt = loadgen.run_point(srv, 4, str(tmp_path / "c4"), lambda d: _sleeper(60), _measure, duration_s=1,
                           container_end=time.time() + 3600)
    assert not pt["valid"] and pt["failure"]["class"] == "engine_exited" and "after_restart" not in pt
    f, = srv.failures
    assert not f["restarted"] and "restart limit (1 per job)" in f["not_restarted_because"]


def test_no_restart_when_the_time_left_does_not_fit_one_and_the_load(tmp_path, health):
    srv = _server(health, [], {"allowance_s": 600})
    threading.Timer(0.3, srv.proc.kill).start()
    pt = loadgen.run_point(srv, 4, str(tmp_path / "c4"), lambda d: _sleeper(60), _measure, duration_s=1200,
                           container_end=time.time() + 900)
    assert not pt["valid"] and srv.restarts == 0
    assert "minutes left; a restart and the load need about 30" in srv.failures[0]["not_restarted_because"]


def test_a_load_that_overran_is_not_restarted_and_is_not_an_engine_failure(tmp_path, health):
    srv = _server(health, [], {"allowance_s": 0, "ready_timeout_s": 0.3})
    pt = loadgen.run_point(srv, 4, str(tmp_path / "c4"), lambda d: _sleeper(60), _measure, duration_s=0,
                           container_end=time.time() + 3600)
    assert pt["failure"]["class"] == "load_overran" and not pt["valid"] and srv.failures == [] and srv.restarts == 0
    srv.stop()


# ---- the orchestrator: one retry of infra failures, and the reliability line ---------------------------------------
from arc import failures, ledger  # noqa: E402
from arc import orchestrator as om  # noqa: E402
from arc.spec import RunSpec  # noqa: E402
from test_job_end import _fake_job, _job, _own_ledger, modal, orch  # noqa: E402,F401 - lane P's job fixtures

PREEMPTED = "InternalFailure: Worker was preempted"


@pytest.mark.parametrize("err,kind", [
    (PREEMPTED, "infra"), ("ConnectionError: Deadline exceeded", "infra"),
    ("GRPCError: (<Status.UNAVAILABLE: 14>, 'connection reset')", "infra"),
    ("job agentx wrote no result (rc -9); see runs/r/jobs/t/job.log", "infra"),
    ("RuntimeError: AgentX corpus not loadable even online", "infra"),
    ("RuntimeError: vllm exited rc=1: root cause: torch.OutOfMemoryError", "engine"),
    ("RemoteError: CUDA error: an illegal memory access was encountered", "engine"),  # the engine's, inside Modal's
    ("RuntimeError: worker ended in state 'error' without a result", "engine"),
    ("FunctionTimeoutError: Function timed out", "timeout"), ("ValueError: bad config", "unknown")])
def test_only_failures_outside_the_engine_are_infra(err, kind):
    assert failures.classify({"error": err})[0] == kind


def test_a_fidelity_or_accuracy_failure_is_not_an_error_and_never_classified():
    assert failures.classify({"fidelity": {"pass": False}, "accuracy": {"acc": 0.1}, "points": []}) == (None, "")


def _writes(err_first: str | None, then: dict) -> str:
    """A stand-in job: the first attempt writes an error, the next one `then`."""
    return _fake_job(f"""import json, os
out = sys.argv[1]
first = not os.path.exists(out + '.attempt-1')
open(out, 'w').write(json.dumps({{'error': {err_first!r}}} if first and {err_first!r} else {then!r}))""", "ap-1")


def test_an_infra_failure_runs_the_job_once_more_after_its_end_is_confirmed_and_keeps_both(modal, orch, monkeypatch):
    orch.spec.reliability.infra_retries = 1  # the default
    res = _job(orch, monkeypatch, _writes(PREEMPTED, {"points": [{"conc": 2, "valid": True}]}))
    assert res.get("error") is None and res["attempts"] == 2 and res["points"][0]["valid"]
    jobs = ledger.read("r", "jobs")
    kinds = [r["kind"] for r in jobs]
    retry = next(r for r in jobs if r["kind"] == "job_retry")
    assert retry["failure_class"] == "infra" and retry["attempt"] == 2 and retry["of"] == 2
    assert PREEMPTED in retry["error"] and retry["kept"] == "result.json.attempt-1"
    # the first attempt's end was confirmed before the second one started
    assert kinds.index("job_end_confirmed") < kinds.index("job_retry") < len(kinds) - 1 - kinds[::-1].index("job_start")
    d = orch.dir / "jobs" / "calibration"
    assert PREEMPTED in (d / "result.json.attempt-1").read_text() and (d / "result.apps.jsonl.attempt-1").exists()


def test_a_resumed_job_that_writes_nothing_never_reads_the_earlier_attempts_result(modal, orch, monkeypatch):
    # 2026-12-03: run inkling-2-mini-h200x1-1203-140817 kept a yielded try's result.json (an error) when its orchestrator
    # died; the resumed run's job must not read it as its own
    d = orch.dir / "jobs" / "calibration"
    d.mkdir(parents=True, exist_ok=True)
    (d / "result.json").write_text(json.dumps({"error": "UnboundLocalError: an earlier try's"}))
    res = _job(orch, monkeypatch, _fake_job("pass", "ap-1"))
    assert "wrote no result" in res["error"] and "UnboundLocalError" not in res["error"]
    assert "UnboundLocalError" in (d / "result.json.attempt-1").read_text()
    start = next(r for r in ledger.read("r", "jobs") if r["kind"] == "job_start")
    assert start["kept_earlier"] == "result.json.attempt-1"


def test_a_job_whose_end_only_a_person_confirmed_is_not_run_again(modal, orch, monkeypatch):
    orch.spec.reliability.infra_retries = 1  # the default
    from test_job_end import _row, _say, _when
    from arc import runs
    monkeypatch.setattr(om, "ALERT_AFTER_S", 0)  # the held job is alerted at once: the person answers that alert
    modal.put(apps=[_row("ap-2", "other")])  # Modal does not list the job's app: only a person can say it ended
    rec = orch.dir / "jobs" / "calibration" / "result.apps.jsonl"
    # once the job is held (its process ended, nothing else writes its record): a confirmation made while the job still
    # wrote its record could follow a line it did not hash, and would not count (2 of 30 copies on Modal, 52480a2f)
    _when(lambda: [a for a in runs.alerts("r") if not a["confirmation"]], lambda: _say(rec))
    res = _job(orch, monkeypatch, _writes(PREEMPTED, {"points": []}))
    assert res["error"] == PREEMPTED and "attempts" not in res  # an infra failure, and still no second job
    jobs = [r["kind"] for r in ledger.read("r", "jobs")]
    assert "job_end_not_confirmed" in jobs and "job_retry" not in jobs and jobs.count("job_start") == 1


def test_infra_retries_stop_at_the_setting(modal, orch, monkeypatch):
    orch.spec.reliability.infra_retries = 0
    res = _job(orch, monkeypatch, _writes(PREEMPTED, {"points": []}))
    assert RunSpec(model="m/M").reliability.infra_retries == 1
    assert res["error"] == PREEMPTED and not [r for r in ledger.read("r", "jobs") if r["kind"] == "job_retry"]


@pytest.mark.parametrize("err", ["RuntimeError: vllm exited rc=1: root cause: CUDA error", "ValueError: bad config",
                                 "FunctionTimeoutError: Function timed out"])
def test_an_engine_failure_a_timeout_or_an_unknown_one_is_never_retried(modal, orch, monkeypatch, err):
    orch.spec.reliability.infra_retries = 1  # the default
    res = _job(orch, monkeypatch, _writes(err, {"points": []}))
    assert res["error"] == err and "attempts" not in res
    assert not [r for r in ledger.read("r", "jobs") if r["kind"] == "job_retry"]


def _judge(monkeypatch, res: dict) -> dict:
    o = object.__new__(om.Orchestrator)
    o.spec = RunSpec(model="m/M", workload={"conc": [4]})
    base = {"fidelity": {"kl_k3_mean": 1e-7}, "points": [{"conc": 4, "p90_intvty": 100.0, "p90_ttft": 1.0}]}
    monkeypatch.setattr(o, "baseline", lambda: base, raising=False)
    score = {"accuracy": {"eval": "gsm8k", "acc": 0.95, "n": 1319}}  # the same on both sides: quality is not the subject
    monkeypatch.setattr(o, "result", lambda name: score if name == "reference" else {}, raising=False)
    monkeypatch.setattr(o, "accepted_practical", lambda: None, raising=False)
    return o.judge({"fidelity": {"kl_k3_mean": 1e-7}, **score, **res})


FASTER = {"conc": 4, "p90_intvty": 120.0, "p90_ttft": 1.0, "valid": True}


def test_a_faster_candidate_with_no_engine_failure_passes_its_reliability_line(monkeypatch):
    v = _judge(monkeypatch, {"points": [FASTER]})
    assert v["verdict"] == "confirmed" and v["reliability"]["pass"] and v["reliability"]["events"] == []


@pytest.mark.parametrize("cls", ["engine_exited", "engine_unresponsive"])
def test_an_engine_failure_during_a_measured_point_fails_reliability_even_after_a_good_rerun(monkeypatch, cls):
    fail = {"class": cls, "at": "2026-12-03T05:40:00Z", "t": 1.0, "conc": 4, "restarted": True}
    v = _judge(monkeypatch, {"points": [{**FASTER, "after_restart": True}], "server_failures": [fail]})
    assert v["verdict"] == "rejected" and not v["reliability"]["pass"]
    assert f"reliability FAIL: {cls} at 2026-12-03T05:40:00Z during c4 (the point re-ran after a restart)" in v["reason"]
    assert v["reliability"]["after_restart"] == [4] and v["points"][0]["after_restart"]  # reported, and marked


def test_a_points_own_engine_failure_counts_when_the_job_did_not_list_it(monkeypatch):
    pt = {**FASTER, "valid": False, "failure": {"class": "engine_exited", "at": "2026-12-03T05:41:00Z", "t": 2.0}}
    v = _judge(monkeypatch, {"points": [pt]})
    assert v["verdict"] == "rejected" and "engine_exited at 2026-12-03T05:41:00Z during c4" in v["reason"]


def test_a_load_that_overran_is_not_a_reliability_failure(monkeypatch):
    pt = {**FASTER, "failure": {"class": "load_overran", "at": "x", "t": 3.0}}
    assert _judge(monkeypatch, {"points": [pt]})["reliability"]["pass"]


def test_the_reliability_settings_reach_the_load_jobs_with_the_allowance(modal, orch, monkeypatch):
    orch.spec.reliability.infra_retries = 1  # the default
    _job(orch, monkeypatch, _fake_job("import json; open(sys.argv[1], 'w').write(json.dumps({}))", "ap-1"))
    params = json.loads((orch.dir / "jobs" / "calibration" / "params.json").read_text())
    assert params["reliability"]["server_restarts"] == 1 and params["reliability"]["infra_retries"] == 1
    assert params["reliability"]["allowance_s"] == om.LOAD_MIN * 60


# ---- the engine's HTTP settings (arc_engine.json) ------------------------------------------------------------------
def test_the_worker_passes_the_engines_http_settings_only_when_its_server_takes_them(capsys):
    import resin_worker

    class New:
        def __init__(self, engine, *, recipe, model, request_timeout_s=None, sigterm_drain_s=None):
            self.kw = {"request_timeout_s": request_timeout_s, "sigterm_drain_s": sigterm_drain_s}

    class Old:
        def __init__(self, engine, *, recipe, model):
            self.kw = {}

    e = {"request_timeout_s": 900, "sigterm_drain_s": 30, "max_batch": 64}
    assert resin_worker.http_server(New, None, None, "m", e).kw == {"request_timeout_s": 900, "sigterm_drain_s": 30}
    assert resin_worker.http_server(New, None, None, "m", {"request_timeout_s": None}).kw["request_timeout_s"] is None
    assert resin_worker.http_server(Old, None, None, "m", e).kw == {}
    assert "takes no request_timeout_s, sigterm_drain_s: not set" in capsys.readouterr().out


# ---- the reference's load job, end to end on CPU: the server is killed mid-point and the point re-runs ------------
def test_the_reference_job_keeps_its_points_when_the_server_is_killed_mid_point_and_reruns_it(monkeypatch, health,
                                                                                              tmp_path):
    import signal

    import vllm_app

    agentx = vllm_app.agentx.get_raw_f()
    servers, attempts = [], {}

    def serve(path, served, tp, ctx, k, *, log_path, extra=None, own_group=False, **kw):
        p = subprocess.Popen(_sleeper(600), start_new_session=own_group)
        p.own_group = own_group
        servers.append((p, os.path.basename(log_path)))
        return p, ["vllm", "serve", path]

    def argv(*, conc, out_dir, **kw):
        attempts[conc] = attempts.get(conc, 0) + 1
        if conc == 4 and attempts[conc] == 1:  # kill the server (its whole group) while c4 runs
            threading.Timer(0.4, lambda: os.killpg(servers[-1][0].pid, signal.SIGKILL)).start()
            return _sleeper(60)
        return _sleeper(0.2)

    monkeypatch.setattr(vllm_app, "PORT", int(health.url.split(":")[2].split("/")[0]))
    monkeypatch.setattr(vllm_app, "_serve", serve)
    monkeypatch.setattr(vllm_app, "_wait_ready", lambda proc, log_path, timeout_s=3600: 0.1)
    monkeypatch.setattr(vllm_app, "_snapshot", lambda repo, rev: "/ckpt")
    monkeypatch.setattr(vllm_app, "_gpu_names", lambda: ["cpu"])
    monkeypatch.setattr(vllm_app, "AGENTX_DIR", str(tmp_path / "agentx"))
    monkeypatch.setattr(loadgen, "argv", argv)
    res = agentx("m/M", None, 1, 4096, [2, 4, 8], 1, "fast", {"kind": "fixed", "isl": 8, "osl": 8},
                 reliability={"health_every_s": 0.05, "ready_timeout_s": 5, "allowance_s": 60})
    assert [s[1] for s in servers] == ["server.log", "server.restart-1.log"]
    assert [p["conc"] for p in res["points"]] == [2, 4, 8] and res["server_restarts"] == 1
    assert res["points"][1]["after_restart"] and not res["points"][0].get("after_restart")
    f, = res["server_failures"]
    assert f["class"] == "engine_exited" and f["conc"] == 4 and f["restarted"]
    assert attempts == {2: 1, 4: 2, 8: 1}
    assert servers[-1][0].poll() is not None  # the live server was stopped at the end
    assert (tmp_path / "agentx" / "c4.attempt-1" / "harness.stdout").exists()
    assert {"c4/harness.stdout", "c4.attempt-1/harness.stdout"} <= set(res["files"])


def test_an_engine_that_died_between_loads_is_restarted_and_its_attempt_still_shows(tmp_path, health):
    srv = _server(health, [])
    srv.proc.kill()
    srv.proc.wait()  # dead before the load starts: the load's folder does not exist yet
    pt = loadgen.run_point(srv, 8, str(tmp_path / "c8"), lambda d: _sleeper(0.2), _measure, duration_s=1,
                           container_end=time.time() + 3600)
    assert pt["valid"] and pt["after_restart"] and pt["failed_attempts"][0]["dir"] == "c8.attempt-1"
    assert "had exited before the load" in srv.failures[0]["detail"]
    srv.stop()


def test_a_failed_point_says_why_it_is_not_valid(tmp_path, health):
    srv = _server(health, [], {"server_restarts": 0})
    threading.Timer(0.3, srv.proc.kill).start()
    pt = loadgen.run_point(srv, 4, str(tmp_path / "c4"), lambda d: _sleeper(60), _measure, duration_s=1,
                           container_end=time.time() + 3600)
    assert pt["invalid_reason"].startswith("engine_exited: ")


# ---- a timestamp replay through run_point (arc.spec.Workload.arrival, docs/workload_slo.md) --------------------------
def test_a_timestamp_replay_keeps_its_own_limits_and_its_arrival_check_through_run_point(tmp_path, health):
    trace = tmp_path / "trace.jsonl"
    trace.write_text("")
    wl = {"kind": "trace", "arrival": "timestamps", "conc": [4096], "arrival_tolerance": 0.02}
    cmds, checks = [], []

    def argv(d):
        cmds.append(loadgen.argv(url="u", model="m", tokenizer="t", conc=4096, duration=90, mode="fast", workload=wl,
                                 context=None, out_dir=d, metrics_url=None, trace_file=str(trace)))
        return [PY, "-c", "pass", *cmds[-1]]

    def measure(d, r):
        checks.append(loadgen.schedule(wl, str(trace)))
        return {"valid": True}
    srv = _server(health, [])
    pt = loadgen.run_point(srv, 4096, str(tmp_path / "c4096"), argv, measure, duration_s=90,
                           container_end=time.time() + 3600)
    assert pt["valid"] and "--fixed-schedule" in cmds[0] and not {"--concurrency", "--benchmark-duration"} & set(cmds[0])
    assert checks == [{"schedule": trace, "arrival_tol": 0.02, "arrival_cut_s": None}]
    cut = loadgen.windowed(wl, 120)  # the diagnostic pass's short window still cuts the replay
    a = loadgen.argv(url="u", model="m", tokenizer="t", conc=4096, duration=120, mode="fast", workload=cut, context=None,
                     out_dir="o", metrics_url=None, trace_file=str(trace))
    assert a[a.index("--benchmark-duration") + 1] == "120"
    srv.stop()


# ---- the verdict lists every failing check ---------------------------------------------------------------------------
def test_the_rejection_reason_lists_every_failing_check(monkeypatch):
    o = object.__new__(om.Orchestrator)
    o.spec = RunSpec.model_validate({"model": "m/M", "slo": {"p90_ttft": 1.5}})
    base = {"fidelity": {"kl_k3_mean": 1e-7}, "accuracy": {"acc": 0.95, "n": 550},
            "points": [{"conc": 4, "p90_intvty": 100.0, "p90_ttft": 1.0, "valid": True}]}
    ref = {"accuracy": {"acc": 0.95, "n": 550, "stderr": 0.009}}
    monkeypatch.setattr(o, "baseline", lambda: base, raising=False)
    monkeypatch.setattr(o, "result", lambda name: ref if name == "reference" else {}, raising=False)
    monkeypatch.setattr(o, "accepted_practical", lambda: None, raising=False)
    fail = {"class": "engine_exited", "at": "2026-12-03T05:40:00Z", "t": 1.0, "conc": 4, "restarted": False}
    bad = {"fidelity": {"kl_k3_mean": 1.0}, "accuracy": {"acc": 0.5, "n": 550}, "server_failures": [fail],
           "numerics": {"weights": "fp8"},
           "points": [{"conc": 4, "p90_intvty": 80.0, "p90_ttft": 2.0, "valid": True}]}
    v = o.judge(bad)
    assert v["verdict"] == "rejected"
    assert "KL k3 1.00e+00 is above" in v["alerts"][0] and "KL k3" not in v["reason"]  # told to the owner, not a rejection
    for part in ("accuracy 0.5 is 45.00 points below", "breaks the SLO at c4: p90 TTFT 2 s > 1.5 s",
                 "reliability FAIL: engine_exited", "p90 TTFT regressed >10%"):
        assert part in v["reason"], (part, v["reason"])
    assert {"perf", "slo", "accuracy", "reliability"} <= set(v) and v["accuracy"]["checks"]["gsm8k"]["pass"] is False
    base["numerics"] = {"weights": "bf16"}  # now the candidate narrows them: the lossy rule rejects, with the rest
    v = o.judge(bad)
    assert "lossy numerics (weights bf16 -> fp8) and the owner has not allowed them" in v["reason"]
    assert "reliability FAIL" in v["reason"] and "breaks the SLO" in v["reason"] and "accuracy 0.5 is 45.00 points below" in v["reason"]


@pytest.mark.parametrize("err", ["engine copy 1 ended in state 'error': ConnectionResetError: connection reset by peer",
                                 "rank 1 exited with code -9", "the session router never reported every copy ready",
                                 "DistNetworkError: Connection reset by peer"])
def test_a_copys_or_a_ranks_own_failure_is_the_engines_even_when_it_quotes_the_network(err):
    assert failures.classify({"error": err})[0] == "engine"


# ---- the engine's load job on CPU: stand-in workers behind the real router, killed mid-point ----------------------
WORKER = r"""
import json, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
cfg = json.load(open(sys.argv[2]))
lib = cfg["lib"]
with open(lib + "/starts.jsonl", "a") as fh:
    fh.write(json.dumps({"port": cfg["port"], "gpus": os.environ.get("CUDA_VISIBLE_DEVICES"), "engine": cfg["engine"],
                         "passes": cfg.get("passes", True), "serve_only": cfg.get("serve_only"), "pid": os.getpid(),
                         "config": sys.argv[2]}) + "\n")
t = cfg["engine"]["topology"] or {}
numerics = {"weights": "bf16"}
if os.path.exists(lib + "/other_numerics") and "restart-" in sys.argv[2]:
    numerics = {"weights": "fp8"}
json.dump({"deployment": {"world_size": t.get("world_size", 1), "attn_tp": t.get("attn_tp", 1), "devices": ["cpu"],
                          "settings": {k: cfg["engine"][k] for k in ("max_batch", "chunk", "gmu")}},
           "numerics": numerics, "ready_s": 0.1}, open(cfg["result"], "w"))
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"{}")
    def log_message(self, *a):
        pass
s = ThreadingHTTPServer(("127.0.0.1", cfg["port"]), H)
json.dump({"state": "serving", "ready_s": 0.1}, open(cfg["status"] + ".tmp", "w"))
os.replace(cfg["status"] + ".tmp", cfg["status"])
s.serve_forever()
"""


def _free_block(n: int) -> int:
    """The first of `n` free ports in a row: the job listens on its port and each copy on the next ones. Below the range the
    system hands out for outgoing connections, so another test run's connections can't take one in between."""
    import random
    import socket
    for _ in range(200):
        base = random.randrange(20_000, 32_000)
        held = []
        try:
            for p in range(base, base + n):
                held.append(socket.socket())
                held[-1].bind(("127.0.0.1", p))
            return base
        except OSError:
            continue
        finally:
            for x in held:
                x.close()
    raise RuntimeError(f"no {n} free ports in a row")


def _resin_job(monkeypatch, tmp_path, copies: int, kill: str, other_numerics: bool = False, restarts: int = 1):
    """The resin job with stand-in workers: `kill` ("copy 1", "router" or "worker") dies while c4 first runs. Returns
    (the report, every worker start in order)."""
    import shutil
    import signal
    import types

    from infra.launcher import resin_app
    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / "resin_worker.py").write_text(WORKER)
    shutil.copy(Path(loadgen.__file__).with_name("router.py"), lib / "router.py")
    if other_numerics:
        (lib / "other_numerics").write_text("")
    port = _free_block(copies + 1)
    for name in ("ensure_kernel_cache_dirs", "install_flashinfer_hash_cache", "scope_host_object_caches"):
        fake = sys.modules.setdefault("arc_test_jit_cache", types.ModuleType("arc_test_jit_cache"))
        setattr(fake, name, lambda *a: None)
    monkeypatch.setitem(sys.modules, "deploy", types.ModuleType("deploy"))
    monkeypatch.setitem(sys.modules, "deploy.jit_cache", fake)
    monkeypatch.setattr(sys, "path", list(sys.path))
    for k, v in {"WORK": str(tmp_path / "job"), "LIB": str(lib), "VENV_PY": PY, "PORT": port, "NGPU": copies,
                 "_gpu_names": lambda: ["cpu"] * copies, "_arch_env": lambda names: {}, "_snapshot": lambda repo, rev: "/ckpt",
                 "published_drafter": lambda key: {},
                 "kernel_volume": types.SimpleNamespace(commit=lambda: None)}.items():
        monkeypatch.setattr(resin_app, k, v)
    attempts: dict = {}
    started = []
    real = resin_app.Fleet.route

    def route(self):
        ok = real(self)
        started.append(self)
        return ok
    monkeypatch.setattr(resin_app.Fleet, "route", route)

    def starts():
        return [json.loads(x) for x in (lib / "starts.jsonl").read_text().splitlines()]

    def die():
        if kill == "router":
            pid = started[-1].router.pid
        else:
            pid = sorted(starts(), key=lambda s: s["port"])[1 if kill == "copy 1" else 0]["pid"]  # copy i: port + 1 + i
        os.killpg(pid, signal.SIGKILL)

    def argv(*, conc, **kw):
        attempts[conc] = attempts.get(conc, 0) + 1
        if conc == 4 and attempts[conc] == 1:
            threading.Timer(0.4, die).start()
            return _sleeper(60)
        return _sleeper(0.2)
    monkeypatch.setattr(loadgen, "argv", argv)
    topo = {"world_size": 1, "attn_dp": 1, "attn_tp": 1, "ep": 1, "cp": 1, "copies": copies, "source": "plan",
            "chosen": "x", "label": f"TP1 x{copies}"}
    rep = resin_app.resin.get_raw_f()(
        "m", "org/m", None, 4096, {}, {}, [2, 4, 8], 1, "fast", {"kind": "fixed", "isl": 8, "osl": 8}, None, 1e-5,
        {"chunk": 4096, "weight_quantization": "fp8", "request_timeout_s": 900}, topology=topo,
        preset={"max_batch": 128, "chunk": 8192, "gmu": 0.95},
        reliability={"health_every_s": 0.05, "ready_timeout_s": 5, "allowance_s": 60, "server_restarts": restarts})
    return rep, starts()


def _gone(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] in "ZX"
    except OSError:
        return True


@pytest.mark.parametrize("kill", ["copy 1", "router"])
def test_a_copy_or_the_router_that_dies_fails_its_point_and_every_copy_restarts_as_it_was(monkeypatch, tmp_path, kill):
    rep, starts = _resin_job(monkeypatch, tmp_path, 2, kill)
    assert not rep.get("error"), rep["error"]
    assert [p["conc"] for p in rep["points"]] == [2, 4, 8] and rep["server_restarts"] == 1
    f, = rep["server_failures"]
    assert f["class"] == "engine_exited" and f["conc"] == 4 and f["restarted"]
    assert ("engine copy 1 exited" if kill == "copy 1" else "the session router exited") in f["detail"]
    assert rep["points"][1]["after_restart"] and rep["points"][1]["failed_attempts"][0]["dir"] == "c4.attempt-1"
    rel = failures.reliability(rep)
    assert not rel["pass"] and "engine_exited" in rel["reason"]  # the data is kept; the verdict is not
    first, again = starts[:2], starts[2:]
    assert len(again) == 2 and all("restart-1" in s["config"] for s in again)
    for a, b in zip(sorted(first, key=lambda s: s["port"]), sorted(again, key=lambda s: s["port"])):
        assert (a["port"], a["gpus"], a["engine"]) == (b["port"], b["gpus"], b["engine"])  # copy, GPUs, settings, numerics
        assert b["passes"] is False and not b["serve_only"]  # serves the harness's recipe, not a release's
    assert {s["gpus"] for s in again} == {"0", "1"} and again[0]["engine"]["weight_quantization"] == "fp8"
    assert all(_gone(s["pid"]) for s in starts)  # the first start ended before the second; all ended with the job
    assert rep["restarts"][0]["copies"] == 2
    assert {"router.jsonl", "copy1/worker.log", "restart-1/copy1/worker.log"} <= set(rep["files"])


def test_with_no_restart_allowed_a_dead_copy_fails_its_point_and_every_later_one(monkeypatch, tmp_path):
    rep, starts = _resin_job(monkeypatch, tmp_path, 2, "copy 1", restarts=0)
    assert [p["valid"] for p in rep["points"]][1:] == [False, False] and len(starts) == 2  # never measured on one copy
    assert {p["failure"]["class"] for p in rep["points"][1:]} == {"engine_exited"}
    assert not failures.reliability(rep)["pass"]


def test_one_engine_restarts_on_its_own_port_without_a_router(monkeypatch, tmp_path):
    rep, (first, again) = _resin_job(monkeypatch, tmp_path, 1, "worker")
    assert not rep.get("error") and rep["server_restarts"] == 1 and "router" not in rep
    assert (first["port"], first["engine"], first["passes"]) == (again["port"], again["engine"], True)
    assert again["passes"] is False and rep["points"][1]["after_restart"]


def test_a_restart_that_comes_up_with_other_numerics_is_refused_not_measured(monkeypatch, tmp_path):
    rep, starts = _resin_job(monkeypatch, tmp_path, 2, "copy 1", other_numerics=True)
    pt = rep["points"][1]
    assert not pt["valid"] and pt["failure"]["class"] == "restart_failed"
    assert "its numerics differ from the measured engine's" in pt["failure"]["detail"]
    assert rep["points"][2]["failure"]["class"] == "engine_exited"  # and c8 is not measured on it either
    assert all(_gone(s["pid"]) for s in starts)


def _progress(every: float, n: int, then_sleep: float = 0.0) -> list[str]:
    """A stand-in harness that prints a returned request every `every` seconds, `n` times, then sleeps `then_sleep`."""
    code = (f"import time, sys\nfor i in range({n}):\n    time.sleep({every})\n"
            f"    print(f'Phase warmup progress | returned={{i + 1}}/{n} | sent=1', flush=True)\n"
            f"time.sleep({then_sleep})\n")
    return [PY, "-c", code]


def test_a_load_past_its_allowance_runs_on_while_requests_return_and_ends_on_its_own(tmp_path, monkeypatch):
    monkeypatch.setattr(loadgen, "PROGRESS_EVERY_S", 0.05)
    t = time.time()
    r = loadgen.run(_progress(0.15, 10), str(tmp_path / "c1"), deadline=t + 0.4, hard_deadline=t + 30,
                    rel={"stall_s": 1.0})
    assert r["failure"] is None and r["rc"] == 0 and r["extended_s"] > 0.5  # 1.5 s of progress against a 0.4 s allowance


def test_past_its_allowance_a_load_that_stops_returning_requests_is_cut_as_a_stall(tmp_path, monkeypatch):
    monkeypatch.setattr(loadgen, "PROGRESS_EVERY_S", 0.05)
    t = time.time()
    r = loadgen.run(_progress(0.1, 3, then_sleep=60), str(tmp_path / "c1"), deadline=t + 0.5, hard_deadline=t + 30,
                    rel={"stall_s": 1.0})
    assert r["failure"]["class"] == "load_overran" and "a stall" in r["failure"]["detail"] and time.time() - t < 10


def test_a_load_still_returning_requests_stops_at_its_hard_ceiling(tmp_path, monkeypatch):
    monkeypatch.setattr(loadgen, "PROGRESS_EVERY_S", 0.05)
    t = time.time()
    r = loadgen.run(_progress(0.1, 1000), str(tmp_path / "c1"), deadline=t + 0.3, hard_deadline=t + 1.5,
                    rel={"stall_s": 5.0})
    assert r["failure"]["class"] == "load_overran" and "hard ceiling" in r["failure"]["detail"]
    assert 1.4 < time.time() - t < 10


def test_without_a_ceiling_a_load_stops_at_its_allowance_as_before(tmp_path):
    t = time.time()
    r = loadgen.run(_progress(0.1, 1000), str(tmp_path / "c1"), deadline=t + 0.3)
    assert r["failure"]["class"] == "load_overran" and "at its limit" in r["failure"]["detail"] and r["extended_s"] == 0.0

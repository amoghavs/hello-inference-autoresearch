"""Unit tests for generic pluggable GPU-job (`ARC_GPU_JOB_MODULE`) and kar-driver (`ARC_KAR_DRIVER_MODULE`) hooks."""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from types import ModuleType

from arc import gpu_jobs, orchestrator


def _register_module(monkeypatch, name: str, **attrs) -> ModuleType:
    mod = ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


def test_gpu_job_module_dispatch_and_result(tmp_path, monkeypatch):
    seen = {}

    def run_gpu_job(params, job_dir, live_dir):
        seen["params"] = params
        seen["job_dir"] = job_dir
        seen["live_dir"] = live_dir
        (job_dir / "started").write_text("1.0")
        (job_dir / "stdout.txt").write_bytes(b"ok\n")
        return {"rc": 0, "why": None, "box_seconds": 0.42, "command_seconds": 0.35, "gpu": []}

    _register_module(monkeypatch, "_fake_gpu_driver_ok", run_gpu_job=run_gpu_job)
    monkeypatch.setenv("ARC_GPU_JOB_MODULE", "_fake_gpu_driver_ok")
    assert gpu_jobs.custom_gpu_job_module() == "_fake_gpu_driver_ok"

    job_dir = tmp_path / "job1"
    live_dir = tmp_path / "live1"
    job_dir.mkdir()
    params = {"backend": "custom", "command": ["python", "check.py"], "live_dir": str(live_dir)}
    (job_dir / "params.json").write_text(json.dumps(params))

    req = {"request": "j-test-1", "job": {"gpu": {"count": 1}}}
    run = gpu_jobs.JobRun(req, ["false"], job_dir, lease=False, label="test",
                          should_stop=lambda: False, should_yield=lambda: False, poll_s=0.02)
    run.params = params
    run.start()
    run.join(timeout=5)

    assert not run.is_alive()
    assert run.rc == 0
    assert run.error is None
    assert run.up
    assert seen["job_dir"] == job_dir
    assert seen["live_dir"] == live_dir
    res = json.loads((job_dir / "result.json").read_text())
    assert res["rc"] == 0 and res["box_seconds"] == 0.42
    assert "driver.log" in [p.name for p in job_dir.iterdir()]


def test_gpu_job_module_cancel_and_error(tmp_path, monkeypatch):
    saw_cancel = threading.Event()

    def run_gpu_job(params, job_dir, live_dir):
        deadline = time.time() + 3.0
        while time.time() < deadline:
            if (job_dir / "cancel").exists():
                saw_cancel.set()
                return {"rc": 143, "why": "cancelled", "box_seconds": 0.1, "gpu": []}
            time.sleep(0.02)
        return {"rc": 0, "why": None, "box_seconds": 3.0, "gpu": []}

    _register_module(monkeypatch, "_fake_gpu_driver_cancel", run_gpu_job=run_gpu_job)
    monkeypatch.setenv("ARC_GPU_JOB_MODULE", "_fake_gpu_driver_cancel")

    stop = {"flag": False}
    job_dir = tmp_path / "job_cancel"
    job_dir.mkdir()
    params = {"backend": "custom", "live_dir": str(tmp_path / "live_cancel")}
    run = gpu_jobs.JobRun({"request": "j-cancel", "job": {"gpu": {"count": 1}}}, ["false"], job_dir, lease=False,
                          label="test", should_stop=lambda: stop["flag"], should_yield=lambda: False, poll_s=0.02)
    run.params = params
    run.start()
    time.sleep(0.05)
    stop["flag"] = True
    run.join(timeout=5)

    assert saw_cancel.is_set()
    assert run.cancel_why == "stopped"
    assert json.loads((job_dir / "result.json").read_text())["why"] == "cancelled"

    def run_boom(params, job_dir, live_dir):
        raise RuntimeError("boom-driver")

    _register_module(monkeypatch, "_fake_gpu_driver_boom", run_gpu_job=run_boom)
    monkeypatch.setenv("ARC_GPU_JOB_MODULE", "_fake_gpu_driver_boom")
    job_err = tmp_path / "job_err"
    job_err.mkdir()
    run2 = gpu_jobs.JobRun({"request": "j-err", "job": {"gpu": {"count": 1}}}, ["false"], job_err, lease=False,
                           label="test", should_stop=lambda: False, should_yield=lambda: False, poll_s=0.02)
    run2.params = {"backend": "custom", "live_dir": str(tmp_path / "live_err")}
    run2.start()
    run2.join(timeout=5)
    assert run2.rc == 1
    assert "boom-driver" in json.loads((job_err / "result.json").read_text())["error"]


def test_gpu_job_module_skipped_for_local_dry_backend(tmp_path, monkeypatch):
    called = {"n": 0}

    def run_gpu_job(params, job_dir, live_dir):
        called["n"] += 1
        return {"rc": 0}

    _register_module(monkeypatch, "_fake_gpu_driver_unused", run_gpu_job=run_gpu_job)
    monkeypatch.setenv("ARC_GPU_JOB_MODULE", "_fake_gpu_driver_unused")

    job_dir = tmp_path / "job_local"
    job_dir.mkdir()
    run = gpu_jobs.JobRun({"request": "j-local", "job": {"gpu": {"count": 1}}}, [sys.executable, "-c", "pass"],
                          job_dir, lease=False, label="test", should_stop=lambda: False, should_yield=lambda: False,
                          poll_s=0.02)
    run.params = {"backend": "local"}
    run.start()
    run.join(timeout=5)
    assert run.rc == 0
    assert called["n"] == 0


class _DummySpec:
    def model_dump(self, mode="json"):
        return {"hardware": {"gpu": "H100", "count": 1}}


class _MiniOrch:
    """Minimal harness exercising Orchestrator.run_kar / _start_custom_kar / serve_kar."""

    run_kar = orchestrator.Orchestrator.run_kar
    _start_custom_kar = orchestrator.Orchestrator._start_custom_kar
    serve_kar = orchestrator.Orchestrator.serve_kar

    def __init__(self, run_dir: Path, dry: bool = False):
        self.rid = "test-run"
        self.dir = run_dir
        self.dry = dry
        self.spec = _DummySpec()
        self.kar_runs: dict[str, dict] = {}
        self.streams: dict[str, list[dict]] = {"kar": [], "agents": []}
        self.logs: list[str] = []
        self._stop = False

    def rec(self, stream: str, kind: str, **kw):
        self.streams.setdefault(stream, []).append({"kind": kind, **kw})

    def read(self, stream: str) -> list[dict]:
        return list(self.streams.get(stream) or [])

    def stop_requested(self) -> bool:
        return self._stop

    def log(self, msg: str) -> None:
        self.logs.append(msg)

    def job(self, name: str, params: dict, tag: str) -> dict:
        return {"status": "ok", "rc": 0, "speedup": 1.1, "minutes": 0.1, "log_tail": "dry mock"}


def test_kar_driver_module_async_dispatch_and_verdict(tmp_path, monkeypatch):
    gate = threading.Event()
    seen = {}

    def run_kar_task(req, run_dir, *, rid, root, spec=None, cancel=None):
        seen["req"] = req
        seen["run_dir"] = run_dir
        seen["rid"] = rid
        gate.wait(timeout=3.0)
        cand = run_dir / "best" / "kernel.py"
        cand.parent.mkdir(parents=True, exist_ok=True)
        cand.write_text("def kernel_fn(x):\n    return x\n")
        return {
            "status": "ok",
            "rc": 0,
            "speedup": 1.85,
            "ref_us": 120.0,
            "best_us": 64.8,
            "floor_us": 50.0,
            "candidate": str(cand),
            "log_tail": "best verified 1.85x",
        }

    _register_module(monkeypatch, "_fake_kar_driver_ok", run_kar_task=run_kar_task)
    monkeypatch.setenv("ARC_KAR_DRIVER_MODULE", "_fake_kar_driver_ok")
    assert orchestrator._custom_kar_driver_module() == "_fake_kar_driver_ok"

    orch = _MiniOrch(tmp_path / "runs" / "test-run")
    orch.rec("agents", "agent_start", agent="kt-r1-op", lever="kernel loop round 1: op")
    req = {"request": "k-kt-r1-op-1", "agent": "kt-r1-op", "task": str(tmp_path / "task_dir" / "kt-r1-op"),
           "cmd": "run", "minutes": 10, "commit": "abc123"}

    ret = orch.run_kar(req)
    assert ret is None  # async launch returns immediately
    assert "k-kt-r1-op-1" in orch.kar_runs
    assert [r["kind"] for r in orch.read("kar")] == ["kar_started"]

    # While running, serve_kar keeps it active without recording a verdict
    orch.serve_kar()
    assert "k-kt-r1-op-1" in orch.kar_runs

    # Unblock driver and wait for thread completion
    gate.set()
    orch.kar_runs["k-kt-r1-op-1"]["thread"].join(timeout=5)
    orch.serve_kar()

    assert "k-kt-r1-op-1" not in orch.kar_runs
    verdicts = [r for r in orch.read("kar") if r["kind"] == "kar_verdict"]
    assert len(verdicts) == 1
    v = verdicts[0]
    assert v["status"] == "ok" and v["rc"] == 0
    assert v["speedup"] == 1.85
    assert v["candidate"].endswith("/best/kernel.py")
    assert Path(v["candidate"]).is_file()
    assert v["op"] == "kernel loop round 1: op"


def test_kar_driver_module_cancel_and_error(tmp_path, monkeypatch):
    cancelled = threading.Event()

    def run_slow(req, run_dir, *, rid, root, spec=None, cancel=None):
        if cancel is not None and cancel.wait(timeout=3.0):
            cancelled.set()
            return {"status": "failed", "rc": 143, "log_tail": "cancelled by orchestrator"}
        return {"status": "ok", "rc": 0}

    _register_module(monkeypatch, "_fake_kar_driver_cancel", run_kar_task=run_slow)
    monkeypatch.setenv("ARC_KAR_DRIVER_MODULE", "_fake_kar_driver_cancel")

    orch = _MiniOrch(tmp_path / "runs" / "cancel-run")
    req = {"request": "k-cancel-1", "agent": "kt-r1-slow", "task": str(tmp_path / "kt-r1-slow"),
           "cmd": "run", "minutes": 5}
    orch.run_kar(req)
    orch._stop = True
    orch.serve_kar()
    assert cancelled.wait(timeout=3.0)
    orch.kar_runs["k-cancel-1"]["thread"].join(timeout=5)
    orch.serve_kar()
    v = [r for r in orch.read("kar") if r["kind"] == "kar_verdict"][-1]
    assert v["status"] == "failed" and v["rc"] == 143

    def run_err(req, run_dir, **kwargs):
        raise ValueError("kar-driver-crash")

    _register_module(monkeypatch, "_fake_kar_driver_err", run_kar_task=run_err)
    monkeypatch.setenv("ARC_KAR_DRIVER_MODULE", "_fake_kar_driver_err")
    orch2 = _MiniOrch(tmp_path / "runs" / "err-run")
    orch2.run_kar({"request": "k-err-1", "agent": "kt-r1-err", "task": str(tmp_path / "kt-r1-err"),
                   "cmd": "run", "minutes": 5})
    orch2.kar_runs["k-err-1"]["thread"].join(timeout=5)
    orch2.serve_kar()
    v2 = [r for r in orch2.read("kar") if r["kind"] == "kar_verdict"][-1]
    assert v2["status"] == "failed" and v2["rc"] == 1 and "kar-driver-crash" in v2["log_tail"]

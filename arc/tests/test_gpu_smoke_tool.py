"""The GPU smoke tool (infra/launcher/gpu_smoke.py) on CPU: it refuses a product that can't pass before creating
anything, it selects the engine's CUDA test files, it hands the engine-tests result to the rule with the tested commit
and the lease, and, end to end through a real launcher's POST /v1/runs on a dry run, it waits for max_rounds to end
the run and fails it (a run without a GPU can never pass). No GPU, no Modal.

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_gpu_smoke_tool.py
"""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from arc import gpu_lease, ledger
from infra.launcher import gpu_smoke, resin_gpu_tests

REPO = Path(__file__).resolve().parents[2]
PY = sys.executable
SETTINGS = json.loads((REPO / "infra" / "launcher" / "gpu_smoke.json").read_text())


@contextlib.contextmanager
def fake_launcher(props: dict):
    """An HTTP server that answers /openapi.json with a RunSpec of `props`, and records every request it gets."""
    seen: list[tuple[str, str]] = []

    class H(BaseHTTPRequestHandler):
        def _answer(self):
            seen.append((self.command, self.path))
            body = json.dumps({"components": {"schemas": {"RunSpec": {"properties": props}}}}).encode()
            self.send_response(200 if self.path == "/openapi.json" else 500)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = _answer

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{srv.server_port}", seen
    finally:
        srv.shutdown()


def _guard(home: Path) -> None:
    """Stands in for lane P's arc/remote_end.py in a test checkout: the preflight looks for it, nothing calls it."""
    (home / "arc").mkdir(parents=True, exist_ok=True)
    f = home / "arc" / "remote_end.py"
    if not f.exists():  # the real guard is in the checkout since lane P merged: never overwrite it
        f.write_text("def confirm(app, record=None):\n    raise NotImplementedError\n")


@pytest.mark.parametrize("props, guard, why", [
    ({"model": {}}, True, "no max_rounds"),
    ({"model": {}, "max_rounds": {}}, False, "no GPU guard"),
])
def test_product_refuses_before_creating_anything(tmp_path, monkeypatch, props, guard, why):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    if guard:
        _guard(tmp_path)
    with fake_launcher(props) as (url, seen):
        v = gpu_smoke.product(SETTINGS, "t", url)
    assert not v["pass"] and v["checks"][0]["check"] == "preflight" and why in v["checks"][0]["saw"]
    assert seen == [("GET", "/openapi.json")]  # no POST: nothing created, nothing spent


def test_product_refuses_when_the_launcher_does_not_answer(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    _guard(tmp_path)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    v = gpu_smoke.product(SETTINGS, "t", f"http://127.0.0.1:{port}")
    assert not v["pass"] and "did not answer" in v["checks"][0]["saw"]


def test_select_takes_the_cuda_test_files():
    files = gpu_smoke.select(REPO, SETTINGS["engine_tests"]["globs"])
    assert "tests/test_cuda_slab.py" in files and "tests/test_sampling_fused_cuda.py" in files
    assert "tests/test_expert_parallel_gpu.py" in files and "models/cuda/tests/test_gpt_oss_cuda.py" in files
    assert "tests/test_engine.py" not in files  # CPU runtime tests stay in the engine's own CI
    assert not [f for f in files if Path(f).name.startswith("bench_")]
    assert files == sorted(set(files))


class _FakeApp:
    """The parts of resin_gpu_tests_app that resin_gpu_tests.run uses, with no Modal behind them."""

    def __init__(self, result: dict):
        self.result, self.calls = result, []
        outer = self

        class _App:
            name = "arc-t-engine"

            @contextlib.contextmanager
            def run(self, **kw):
                outer.calls.append(("run", gpu_lease.in_use(), kw))
                yield types.SimpleNamespace(app_id="ap-test")

        class _Fn:
            def remote(self, paths, selector, file_s=0, budget_s=0):
                outer.calls.append(("remote", list(paths), selector, file_s, budget_s))
                return dict(outer.result)

            def spawn(self, *a, **kw):
                from arc.tests.test_detached import Spawned
                return Spawned(self.remote(*a, **kw))

        self.app, self.pytest_gpu = _App(), _Fn()


def test_resin_gpu_tests_run_returns_its_lease_and_releases_it(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_lease, "LOG", tmp_path / "leases.jsonl")
    fake = _FakeApp({"rc": 0, "gpu": "NVIDIA H200", "results": [], "last": []})
    monkeypatch.setattr(resin_gpu_tests.importlib, "import_module", lambda name: fake)
    for k in ("ARC_RESIN_SRC", "ARC_JOB_GPU", "ARC_JOB_TIMEOUT", "ARC_JOB_APP"):
        monkeypatch.setenv(k, os.environ.get(k, ""))  # run() sets these; restore them after the test
    from arc import remote_end
    from arc.tests.test_detached import quiet_apps
    asked, kept = quiet_apps(monkeypatch), []
    monkeypatch.setattr(remote_end, "keep", lambda lease, gpus, label, app, record, run: kept.append((lease, app)))
    res = resin_gpu_tests.run(["tests/test_cuda_slab.py"], "t-engine", "H200", 900, REPO, file_s=300,
                              record=tmp_path / "t.apps.jsonl")
    assert fake.calls[0] == ("run", 1, {"detach": True})  # the app ran detached, under the lease
    assert fake.calls[1] == ("remote", ["tests/test_cuda_slab.py"], "", 300, 720)  # files start only within 900-180 s
    assert res["app"] == "arc-t-engine" and res["app_id"] == "ap-test" and res["src"] == str(REPO)
    assert kept == [(res["lease_id"], "arc-t-engine")] and asked == [("end", "ap-test")]  # a keeper; the app ended
    log = [json.loads(x) for x in (tmp_path / "leases.jsonl").read_text().splitlines()]
    assert [r["op"] for r in log if r["id"] == res["lease_id"]] == ["want", "acquire", "release"]
    assert log[0]["label"] == log[1]["label"] == "t-engine"  # every caller is in the GPU queue first (arc/gpu_lease.py)


def test_a_lane_test_takes_a_free_gpu_while_a_reserving_run_waits(tmp_path, monkeypatch):
    """2026-12-04 00:22: 6 of 8 GPUs held, a 4-GPU run- want reserving (waited > 30 min), a lane-* GPU test waiting with
    nothing of a higher class ahead. The queue granted it; the test's own hold (wait while any run- want is open) kept
    it waiting, and 2 GPUs sat idle. The test now waits only on the queue: it gets a GPU at once."""
    monkeypatch.setattr(gpu_lease, "LOG", tmp_path / "leases.jsonl")
    monkeypatch.setattr(gpu_lease, "OPERATOR", tmp_path / "no-operator.json")
    monkeypatch.setenv("ARC_OPERATOR_GPU_CAP", "8")
    old = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(time.time() - 2200))
    me = os.getpid()
    recs = [{"op": "acquire", "id": f"h{i}", "gpus": 1, "label": f"lane-bench-held-{i}", "pid": me, "t": old}
            for i in range(6)]
    recs += [{"op": "want", "id": "q", "gpus": 4, "label": "run-dsv41-quality", "pid": me, "priority": "run", "t": old},
             {"op": "want", "id": "t1a", "gpus": 4, "label": "saved-profile-T-1A", "pid": me, "priority": "run",
              "t": old},
             {"op": "want", "id": "ab", "gpus": 1, "label": "run-reuse-ab-ours-0", "pid": me, "priority": "run",
              "t": old},
             {"op": "want", "id": "nt", "gpus": 1, "label": "lane-nearties", "pid": me, "priority": "low", "t": old}]
    (tmp_path / "leases.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    real = gpu_lease.gpu_lease
    monkeypatch.setattr(gpu_lease, "gpu_lease", lambda gpus, label, wait_s=0, **kw: real(gpus, label, 5, 0.05, **kw))
    fake = _FakeApp({"rc": 0, "gpu": "NVIDIA H200", "results": [], "last": []})
    monkeypatch.setattr(resin_gpu_tests.importlib, "import_module", lambda name: fake)
    for k in ("ARC_RESIN_SRC", "ARC_JOB_GPU", "ARC_JOB_TIMEOUT", "ARC_JOB_APP"):
        monkeypatch.setenv(k, os.environ.get(k, ""))
    from arc import remote_end
    from arc.tests.test_detached import quiet_apps
    quiet_apps(monkeypatch)
    monkeypatch.setattr(remote_end, "keep", lambda *a: None)
    t0 = time.monotonic()
    res = resin_gpu_tests.run(["tests/test_cuda_slab.py"], "lane-inkling-accept-rs-cuda", "H200", 900, REPO,
                              record=tmp_path / "t.apps.jsonl")  # a hold would wait out the 5 s and raise
    assert time.monotonic() - t0 < 2 and fake.calls[0] == ("run", 7, {"detach": True})  # the 7th GPU, at once
    got = [r for r in gpu_lease.parse((tmp_path / "leases.jsonl").read_text())
           if r["id"] == res["lease_id"] and r["op"] == "acquire"][0]
    assert got["decision"]["class"] == "lane" and got["decision"]["ahead"] == []  # the reserving run is behind it


FAKE_PYTEST = r"""
import sys, time
f = sys.argv[-1].rsplit("/", 1)[-1]
if "hang" in f:
    time.sleep(60)
print(f"PASSED tests/{f}::test_a")
if "skip" in f:
    print(f"SKIPPED [2] tests/{f}:3: needs 2 GPUs")
if "fail" in f:
    print(f"FAILED tests/{f}::test_b - assert 0")
print("summary of " + f)
sys.exit(1 if "fail" in f else 0)
"""


def _files(tmp_path: Path, timeout_s: float, budget_s: float, names: list[str]) -> dict:
    from infra.launcher import resin_gpu_tests_app as app

    fake = tmp_path / "fake_pytest.py"
    fake.write_text(FAKE_PYTEST)
    return app.run_files(lambda i: [PY, str(fake)], [f"tests/{n}" for n in names], str(tmp_path), timeout_s,
                         budget_s)


def test_each_file_runs_in_its_own_process_and_a_hung_one_is_killed(tmp_path):
    t = time.monotonic()
    r = _files(tmp_path, 3, 600, ["test_a_cuda.py", "test_hang_cuda.py", "test_skip_cuda.py"])
    assert time.monotonic() - t < 30  # the hung file cost its own timeout, not the job's
    assert r["timed_out"] == ["tests/test_hang_cuda.py"] and r["not_run"] == [] and r["rc"] == 1
    assert r["results"] == ["PASSED tests/test_a_cuda.py::test_a",
                            "ERROR tests/test_hang_cuda.py - timed out after 3 s: its process group was killed",
                            "PASSED tests/test_skip_cuda.py::test_a",
                            "SKIPPED [2] tests/test_skip_cuda.py:3: needs 2 GPUs"]
    assert r["last"][0].startswith("2 passed, 2 skipped, 1 error; 1 file timed out in ")
    assert "summary of test_skip_cuda.py" in r["tail"]


def test_files_report_failures_and_never_start_past_the_budget(tmp_path):
    r = _files(tmp_path, 3, 600, ["test_a_cuda.py", "test_fail_cuda.py"])
    assert r["rc"] == 1 and r["last"][0].startswith("2 passed, 1 failed in ")
    r = _files(tmp_path, 300, 200, ["test_a_cuda.py", "test_b_cuda.py"])  # not even one file's timeout fits
    assert r["not_run"] == ["tests/test_a_cuda.py", "tests/test_b_cuda.py"] and r["results"] == [] and r["rc"] == 1
    assert r["last"][0].startswith("0 passed; 2 files not run")


def _src(tmp_path: Path, dirty: bool = False) -> Path:
    src = tmp_path / "src"
    t = src / "engine" / "resin" / "tests"
    t.mkdir(parents=True)
    (t / "test_cuda_x.py").write_text("def test_x():\n    pass\n")
    (t / "test_engine.py").write_text("def test_cpu():\n    pass\n")
    git = ["git", "-C", str(src), "-c", "user.name=t", "-c", "user.email=t@localhost"]
    subprocess.run(["git", "init", "-q", str(src)], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", "t"], check=True)
    if dirty:
        (t / "test_cuda_x.py").write_text("def test_x():\n    assert 1\n")
    return src


@pytest.mark.parametrize("dirty", [False, True])
def test_engine_tests_hands_the_rule_the_tested_commit(tmp_path, monkeypatch, dirty):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    src = _src(tmp_path, dirty)
    asked = []

    def fake_run(files, label, gpu, timeout, s, file_s):
        asked.append((files, label, gpu, timeout, s, file_s))
        return {"rc": 0, "gpu": "NVIDIA H200", "results": ["PASSED tests/test_cuda_x.py::test_x"],
                "last": ["1 passed in 0.1s"], "lease_id": "L1"}

    monkeypatch.setattr(resin_gpu_tests, "run", fake_run)
    settings = {"engine_tests": {**SETTINGS["engine_tests"], "baseline": str(tmp_path / "baseline.json")}}
    v = gpu_smoke.engine_tests(settings, "t-engine", src)
    assert asked == [(["tests/test_cuda_x.py"], "t-engine", "H200", 5400, src, 600)]
    failing = [c["check"] for c in v["checks"] if not c["ok"]]
    # E5 fails until lane P's guard is wired into the job; a changed engine/resin fails E0
    assert failing == (["E0", "E5"] if dirty else ["E5"])
    assert v["result"]["src_commit"] and v["result"]["src_clean"] is (not dirty)


def test_a_job_that_raises_still_gets_a_failing_verdict(tmp_path, monkeypatch):
    """E.g. the Modal function's timeout after a hung test: the verdict is written, with the error, and fails."""
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    src = _src(tmp_path)

    def fake_run(*a, **kw):
        raise TimeoutError("Function timed out after 3600 s")

    monkeypatch.setattr(resin_gpu_tests, "run", fake_run)
    settings = {"engine_tests": {**SETTINGS["engine_tests"], "baseline": str(tmp_path / "baseline.json")}}
    v = gpu_smoke.engine_tests(settings, "t-engine", src)
    assert not v["pass"] and "TimeoutError: Function timed out" in v["result"]["error"]
    assert [c["check"] for c in v["checks"] if not c["ok"]] == ["E1", "E2", "E3", "E4", "E5"]


def test_a_baseline_is_written_only_from_held_facts_and_never_overwritten(tmp_path):
    held = {"checks": [{"check": k, "ok": True} for k in ("E0", "E1", "E2", "E3")] + [{"check": "E5", "ok": False}],
            "per_file": {"tests/test_cuda_x.py": {"passed": 2, "skipped": 1, "failed": 0, "error": 0}}}
    path = tmp_path / "baseline.json"
    assert gpu_smoke.save_baseline(path, held, "c" * 40, "t") == str(path)
    assert json.loads(path.read_text())["passed"] == {"tests/test_cuda_x.py": 2}
    assert gpu_smoke.save_baseline(path, held, "d" * 40, "t2") == str(path)
    assert len(list(tmp_path.glob("baseline.*.json"))) == 1  # the first one, renamed
    broken = {**held, "checks": [{"check": "E2", "ok": False}]}
    assert gpu_smoke.save_baseline(path, broken, "e" * 40, "t3").startswith("refused")
    assert json.loads(path.read_text())["commit"] == "d" * 40


# ---- end to end, on CPU: a real launcher, POST /v1/runs, a dry run ended by max_rounds ------------------------------
@pytest.fixture(scope="module")
def clone(tmp_path_factory) -> Path:
    tmp = tmp_path_factory.mktemp("smoke")
    c = tmp / "repo"
    subprocess.run(["git", "clone", "-q", "--shared", str(REPO), str(c)], check=True)
    for rel in ("arc", "app", "infra"):  # the working tree's current code, committed or not
        shutil.copytree(REPO / rel, c / rel, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("logs", "__pycache__", "node_modules"))
    # no _guard(c): the checkout has the real one, and the orchestrator uses it at start
    git = ["git", "-C", str(c), "-c", "user.name=ci", "-c", "user.email=ci@localhost"]
    subprocess.run([*git, "add", "-A", "arc", "app", "infra"], check=True)
    subprocess.run([*git, "commit", "-qm", "ci snapshot", "--allow-empty"], check=True)
    return c


def test_end_to_end_a_dry_run_through_the_launcher_ends_by_max_rounds_and_fails(clone, tmp_path):
    env = {**os.environ, "ARC_HOME": str(clone), "ARC_WT_ROOT": str(clone.parent / "wt"), "PYTHONPATH": str(clone),
           "ARC_ANCHOR_HOME": str(clone.parent / "anchors")}
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    serve = ("import sys, uvicorn; from arc.launcher import app; "
             "uvicorn.run(app, host='127.0.0.1', port=int(sys.argv[1]), log_level='warning')")
    srv = subprocess.Popen([PY, "-c", serve, str(port)], cwd=clone, env=env)
    try:
        url = f"http://127.0.0.1:{port}"
        for _ in range(100):
            with contextlib.suppress(OSError):
                gpu_smoke._http("GET", f"{url}/v1/health")
                break
            time.sleep(0.2)
        cfg = json.loads(json.dumps(SETTINGS))
        cfg["product"].update(poll_s=1, wait_h=0.25)
        # a dry run's simulated hours (job minutes plus 20 min per agent) outrun the real smoke's budget and timeline
        cfg["product"]["spec"].update(dry_run=True, budget_usd=200, timeline_h=72)
        settings = tmp_path / "settings.json"
        settings.write_text(json.dumps(cfg))
        p = subprocess.run([PY, "-m", "infra.launcher.gpu_smoke", "--settings", str(settings), "product", "--label",
                            "t-dry", "--url", url], cwd=clone, env=env, capture_output=True, text=True, timeout=900)
    finally:
        srv.terminate()  # the test's own server process
        srv.wait(30)
    assert p.returncode == 1, p.stdout + p.stderr
    out = sorted((clone / "state" / "gpu_smoke").glob("t-dry-*.json"))
    v = json.loads(out[-1].read_text())
    ok = {c["check"]: c["ok"] for c in v["checks"]}
    assert not v["pass"] and v["status"] == "done"
    assert ok["P0"] and ok["P6"], v["checks"]  # created through POST /v1/runs; one round, ended by max_rounds
    assert not ok["P1"] and not ok["P2"] and not ok["P3"] and not ok["P5"]  # mocks, a dry report, no guard records

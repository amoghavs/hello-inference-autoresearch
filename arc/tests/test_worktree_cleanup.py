"""Automatic cleanup of ephemeral verification worktrees (gate-*, review-*, negctl-*, negctl-*-home).

Verifies that:
- agents.remove_worktree() removes the checkout directory and unregisters it from `git worktree list`,
  tolerates already-removed paths, and preserves all Git branches and commits.
- review.run_negative_control() cleans up both negctl-* and negctl-*-home on pass, failure, early
  return, and exception.
- Orchestrator.run_gate() and Orchestrator.review_candidate() remove gate-* and review-* worktrees in
  finally: blocks under self._git_lock, without touching integration, winner-*, or coding lane worktrees.
"""
from __future__ import annotations

import shutil
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from arc import agents, orchestrator, review
from arc.orchestrator import Halt, Orchestrator

PRESERVED_WORKTREES = (
    "integration",
    "winner-r1",
    "runtime-r1-1",
    "sched-r1-1",
    "step-r1-1",
    "specdec-r1-1",
    "kernels-r1-1",
    "arith-r1-1",
)


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, check=True).stdout.strip()


def _worktree_paths(repo: Path) -> set[Path]:
    out = _git(repo, "worktree", "list", "--porcelain")
    return {Path(ln[len("worktree "):]).resolve() for ln in out.splitlines() if ln.startswith("worktree ")}


def _branch_exists(repo: Path, branch: str) -> bool:
    return subprocess.run(["git", "rev-parse", "--verify", "--quiet", branch], cwd=str(repo),
                          capture_output=True).returncode == 0


def _make_repo(tmp_path: Path) -> tuple[Path, Path, str, str]:
    """Create a scratch git repository with a base commit and a candidate change commit."""
    home = tmp_path / "home"
    wt_root = tmp_path / "wt"
    t = home / "lever" / "tests"
    t.mkdir(parents=True)
    (home / "lever" / "c.json").write_text('{"kl_add": 1.0}\n')
    git_id = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    _git(home, "init", "-q")
    _git(home, "add", "-A")
    _git(home, *git_id, "commit", "-qm", "base")
    base = _git(home, "rev-parse", "HEAD")

    (home / "lever" / "c.json").write_text('{"kl_add": 0.0}\n')
    (t / "test_c.py").write_text("def test_ok():\n    assert True\n")
    (t / "plant.patch").write_text(
        "--- a/lever/c.json\n+++ b/lever/c.json\n@@ -1 +1 @@\n"
        '-{"kl_add": 0.0}\n+{"kl_add": 0.5}\n'
    )
    (t / "harmless.patch").write_text(
        "--- a/lever/c.json\n+++ b/lever/c.json\n@@ -1 +1 @@\n"
        '-{"kl_add": 0.0}\n+{"kl_add": 0.0 }\n'
    )
    _git(home, "add", "-A")
    _git(home, *git_id, "commit", "-qm", "candidate change")
    commit = _git(home, "rev-parse", "HEAD")
    return home, wt_root, base, commit


class _TrackingLock:
    """Lock wrapper that records whether the lock is currently held."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.held = False

    def __enter__(self) -> None:
        self._lock.acquire()
        self.held = True

    def __exit__(self, exc_type, exc, tb) -> None:
        self.held = False
        self._lock.release()


def _stub_orchestrator(home: Path, rid: str, base: str) -> Orchestrator:
    o = object.__new__(Orchestrator)
    o.rid = rid
    o.dir = home / "runs" / rid
    o.dir.mkdir(parents=True, exist_ok=True)
    o.dry = True
    o.sparse = False
    o.mock_agents = True
    o.poll = 0.01
    o.round_no = 1
    o._git_lock = _TrackingLock()
    o._ledger_lock = threading.RLock()
    o.spec = SimpleNamespace(lanes=SimpleNamespace(max_agent_usd=1.0, agent_model=None))
    o.anchor = SimpleNamespace(commit=lambda: None)
    o.kloop = SimpleNamespace(judge=lambda req, res, v: v)
    o.read = lambda stream: []
    o.rec = lambda stream, kind, **kw: "sha"
    o.signed_record = lambda stream, kind, **kw: ("sha", {"kind": kind, **kw})
    o.set_lever = lambda *a, **kw: None
    o.lever_states = lambda: {}
    o.quality_alert = lambda *a, **kw: None
    o.record_points = lambda *a, **kw: None
    o.guard = lambda: None
    o.proof_fields = lambda: {}
    o.kb_from_gate = lambda *a, **kw: None
    o.log = lambda msg: None
    o.check = lambda need_usd=0.0: None
    o.candidate_base = lambda req: base
    o.judge = lambda res, phase=None, lane=None: {"verdict": "rejected", "reason": "no gain"}
    return o


def test_remove_worktree_removes_dir_unregisters_and_preserves_refs(tmp_path, monkeypatch):
    home, wt_root, base, commit = _make_repo(tmp_path)
    monkeypatch.setattr(agents, "ROOT", home)
    monkeypatch.setattr(agents, "WT_ROOT", wt_root)

    preserved = {name: agents.worktree("r1", name, base)[0] for name in PRESERVED_WORKTREES}
    gate_wt, gate_branch = agents.worktree("r1", "gate-g1", commit)
    # Add dirty + untracked files to verify --force cleanup
    (gate_wt / "untracked.tmp").write_text("scratch\n")
    (gate_wt / "lever" / "c.json").write_text('{"kl_add": 9.9}\n')

    assert gate_wt.exists()
    assert gate_wt.resolve() in _worktree_paths(home)

    agents.remove_worktree(gate_wt)

    assert not gate_wt.exists()
    assert gate_wt.resolve() not in _worktree_paths(home)
    assert _branch_exists(home, gate_branch)
    assert _git(home, "rev-parse", gate_branch) == commit
    assert _git(home, "cat-file", "-t", commit) == "commit"

    # Idempotent on already-removed and non-existent paths
    agents.remove_worktree(gate_wt)
    agents.remove_worktree(wt_root / "r1" / "does-not-exist")

    # Stale worktree whose directory was already deleted manually is pruned from git worktree list
    stale_wt, stale_branch = agents.worktree("r1", "gate-stale", commit)
    shutil.rmtree(stale_wt)
    assert stale_wt.resolve() in _worktree_paths(home)
    agents.remove_worktree(stale_wt)
    assert stale_wt.resolve() not in _worktree_paths(home)
    assert _branch_exists(home, stale_branch)
    assert _git(home, "rev-parse", stale_branch) == commit

    # Refuses to remove the main checkout itself
    with pytest.raises(ValueError, match="main repository checkout"):
        agents.remove_worktree(home)
    assert home.exists()

    # All preserved worktrees remain intact on disk and registered in git
    registered = _worktree_paths(home)
    for name, wt in preserved.items():
        assert wt.exists(), f"preserved worktree {name} missing from disk"
        assert wt.resolve() in registered, f"preserved worktree {name} unregistered"


def test_negctl_cleans_up_worktree_and_home_on_pass_fail_and_exception(tmp_path, monkeypatch):
    home, wt_root, base, commit = _make_repo(tmp_path)
    monkeypatch.setattr(agents, "ROOT", home)
    monkeypatch.setattr(agents, "WT_ROOT", wt_root)

    integ_wt, _ = agents.worktree("r1", "integration", base)
    lane_wt, _ = agents.worktree("r1", "runtime-r1-1", base)
    files = _git(home, "diff", "--name-only", f"{base}..{commit}").splitlines()

    # 1. Pass: clean passes (rc=0), planted fails (rc=1)
    calls: list[tuple[Path, Path]] = []

    def fake_pass(wt: Path, nc_home: Path, test: str, timeout_s: int) -> dict:
        calls.append((wt, nc_home))
        assert wt.exists() and nc_home.exists()
        (nc_home / "marker.txt").write_text("temp\n")
        return {"rc": 0 if len(calls) == 1 else 1, "tail": ["1 passed"], "skipped_only": False}

    monkeypatch.setattr(review, "_sandboxed_pytest", fake_pass)
    res_pass = review.run_negative_control("r1", "n-pass", commit, "lever/tests/test_c.py",
                                           "lever/tests/plant.patch", files)
    wt_pass = Path(res_pass["worktree"])
    assert res_pass["passed"] is True
    assert not wt_pass.exists()
    assert not (wt_pass.parent / f"{wt_pass.name}-home").exists()
    assert wt_pass.resolve() not in _worktree_paths(home)
    assert _branch_exists(home, "run/r1/negctl-n-pass")
    assert _git(home, "rev-parse", "run/r1/negctl-n-pass") == commit

    # 2. Failure: test still passes with bug planted (rc=0 both times)
    def fake_fail(wt: Path, nc_home: Path, test: str, timeout_s: int) -> dict:
        assert wt.exists() and nc_home.exists()
        return {"rc": 0, "tail": ["1 passed"], "skipped_only": False}

    monkeypatch.setattr(review, "_sandboxed_pytest", fake_fail)
    res_fail = review.run_negative_control("r1", "n-fail", commit, "lever/tests/test_c.py",
                                           "lever/tests/harmless.patch", files)
    wt_fail = Path(res_fail["worktree"])
    assert res_fail["passed"] is False
    assert not wt_fail.exists()
    assert not (wt_fail.parent / f"{wt_fail.name}-home").exists()
    assert wt_fail.resolve() not in _worktree_paths(home)
    assert _branch_exists(home, "run/r1/negctl-n-fail")

    # 3. Early return: missing patch file still removes worktree
    res_missing = review.run_negative_control("r1", "n-missing", commit, "lever/tests/test_c.py",
                                              "lever/tests/no_such.patch", files)
    wt_missing = Path(res_missing["worktree"])
    assert res_missing["passed"] is False
    assert not wt_missing.exists()
    assert not (wt_missing.parent / f"{wt_missing.name}-home").exists()
    assert wt_missing.resolve() not in _worktree_paths(home)

    # 4. Exception inside _sandboxed_pytest still removes both worktree and -home
    def fake_boom(wt: Path, nc_home: Path, test: str, timeout_s: int) -> dict:
        assert wt.exists() and nc_home.exists()
        (nc_home / "partial.log").write_text("before crash\n")
        raise RuntimeError("pytest timeout")

    monkeypatch.setattr(review, "_sandboxed_pytest", fake_boom)
    with pytest.raises(RuntimeError, match="pytest timeout"):
        review.run_negative_control("r1", "n-exc", commit, "lever/tests/test_c.py",
                                    "lever/tests/plant.patch", files)
    wt_exc = wt_root / "r1" / "negctl-n-exc"
    assert not wt_exc.exists()
    assert not (wt_exc.parent / f"{wt_exc.name}-home").exists()
    assert wt_exc.resolve() not in _worktree_paths(home)
    assert _branch_exists(home, "run/r1/negctl-n-exc")

    # Preserved worktrees untouched
    assert integ_wt.exists() and integ_wt.resolve() in _worktree_paths(home)
    assert lane_wt.exists() and lane_wt.resolve() in _worktree_paths(home)


def test_run_gate_cleans_up_gate_worktree_in_finally_and_preserves_other_worktrees(tmp_path, monkeypatch):
    home, wt_root, base, commit = _make_repo(tmp_path)
    monkeypatch.setattr(agents, "ROOT", home)
    monkeypatch.setattr(agents, "WT_ROOT", wt_root)
    monkeypatch.setattr(orchestrator, "ROOT", home)

    preserved = {name: agents.worktree("r1", name, base)[0] for name in PRESERVED_WORKTREES}
    o = _stub_orchestrator(home, "r1", base)

    lock_states: list[tuple[str, bool]] = []
    real_remove = agents.remove_worktree

    def spy_remove(p: Path) -> None:
        lock_states.append((Path(p).name, o._git_lock.held))
        real_remove(p)

    monkeypatch.setattr(agents, "remove_worktree", spy_remove)

    # Case A: normal gate completion
    seen_during_job: list[bool] = []

    def fake_engine_job(wt: Path, tag: str, diagnostic: bool = False) -> dict:
        seen_during_job.append(wt.exists())
        return {"points": [{"valid": True}], "attention_used": "test"}

    o.engine_job = fake_engine_job
    req_ok = {"request": "g-ok", "agent": "runtime-r1-1", "lane": "runtime", "lever": "L1",
              "change": "c", "branch": "run/r1/runtime-r1-1", "commit": commit}
    v = o.run_gate(req_ok)
    gate_ok = wt_root / "r1" / "gate-g-ok"
    assert seen_during_job == [True]
    assert v["verdict"] == "rejected"
    assert not gate_ok.exists()
    assert gate_ok.resolve() not in _worktree_paths(home)
    assert _branch_exists(home, "run/r1/gate-g-ok")
    assert _git(home, "rev-parse", "run/r1/gate-g-ok") == commit

    # Case B: ordinary exception inside engine_job -> verdict failed AND worktree removed
    def boom_engine_job(wt: Path, tag: str, diagnostic: bool = False) -> dict:
        assert wt.exists()
        raise RuntimeError("engine crashed")

    o.engine_job = boom_engine_job
    req_err = {**req_ok, "request": "g-err"}
    v_err = o.run_gate(req_err)
    gate_err = wt_root / "r1" / "gate-g-err"
    assert v_err["verdict"] == "failed" and "engine crashed" in v_err["reason"]
    assert not gate_err.exists()
    assert gate_err.resolve() not in _worktree_paths(home)
    assert _branch_exists(home, "run/r1/gate-g-err")

    # Case C: Halt propagates AND finally: still removes worktree under self._git_lock
    def halt_engine_job(wt: Path, tag: str, diagnostic: bool = False) -> dict:
        assert wt.exists()
        raise Halt("stopped", "operator stop")

    o.engine_job = halt_engine_job
    req_halt = {**req_ok, "request": "g-halt"}
    with pytest.raises(Halt, match="operator stop"):
        o.run_gate(req_halt)
    gate_halt = wt_root / "r1" / "gate-g-halt"
    assert not gate_halt.exists()
    assert gate_halt.resolve() not in _worktree_paths(home)
    assert _branch_exists(home, "run/r1/gate-g-halt")

    assert lock_states == [("gate-g-ok", True), ("gate-g-err", True), ("gate-g-halt", True)]

    registered = _worktree_paths(home)
    for name, wt in preserved.items():
        assert wt.exists(), f"preserved worktree {name} deleted by run_gate"
        assert wt.resolve() in registered, f"preserved worktree {name} unregistered by run_gate"


def test_review_candidate_cleans_up_review_worktree_in_finally_and_preserves_other_worktrees(tmp_path, monkeypatch):
    home, wt_root, base, commit = _make_repo(tmp_path)
    monkeypatch.setattr(agents, "ROOT", home)
    monkeypatch.setattr(agents, "WT_ROOT", wt_root)
    monkeypatch.setattr(orchestrator, "ROOT", home)

    preserved = {name: agents.worktree("r1", name, base)[0] for name in ("integration", "winner-r1", "runtime-r1-1")}
    o = _stub_orchestrator(home, "r1", base)

    lock_states: list[tuple[str, bool]] = []
    real_remove = agents.remove_worktree

    def spy_remove(p: Path) -> None:
        lock_states.append((Path(p).name, o._git_lock.held))
        real_remove(p)

    monkeypatch.setattr(agents, "remove_worktree", spy_remove)
    monkeypatch.setattr(agents, "render", lambda lane, ctx, common=True: "review brief")
    monkeypatch.setattr(agents, "active_backend", lambda: "agy")
    monkeypatch.setattr(agents, "alive", lambda pid: False)
    monkeypatch.setattr(agents, "outcome", lambda rid, name: {"subtype": "success", "cost_usd": 0.01})
    monkeypatch.setattr(agents, "result_text", lambda rid, name: '```json\n{"findings": [], "touches_kv_or_graphs": false, "summary": "ok"}\n```')

    # Case A: normal review completion
    seen_add_dir: list[bool] = []

    def fake_start(rid, rname, lane, brief, cwd, **kw):
        seen_add_dir.append(Path(kw["add_dir"]).exists())
        return {"agent": rname, "lane": lane, "pid": 999999}

    monkeypatch.setattr(agents, "start", fake_start)
    req_ok = {"request": "g-rev-ok", "agent": "runtime-r1-1", "lane": "runtime", "commit": commit}
    res_ok = o.review_candidate(req_ok)
    rev_ok = wt_root / "r1" / "review-g-rev-ok"
    assert seen_add_dir == [True]
    assert res_ok["ok"] is True and res_ok["findings"] == []
    assert not rev_ok.exists()
    assert rev_ok.resolve() not in _worktree_paths(home)
    assert _branch_exists(home, "run/r1/review-g-rev-ok")
    assert _git(home, "rev-parse", "run/r1/review-g-rev-ok") == commit

    # Case B: RuntimeError during review -> fail-closed verdict AND worktree removed
    def boom_start(*a, **kw):
        assert Path(kw["add_dir"]).exists()
        raise RuntimeError("reviewer launch failed")

    monkeypatch.setattr(agents, "start", boom_start)
    req_err = {**req_ok, "request": "g-rev-err"}
    res_err = o.review_candidate(req_err)
    rev_err = wt_root / "r1" / "review-g-rev-err"
    assert res_err["ok"] is False and "reviewer launch failed" in res_err["summary"]
    assert not rev_err.exists()
    assert rev_err.resolve() not in _worktree_paths(home)
    assert _branch_exists(home, "run/r1/review-g-rev-err")

    # Case C: Halt raised during review poll -> propagates AND worktree removed under self._git_lock
    monkeypatch.setattr(agents, "start", fake_start)
    monkeypatch.setattr(agents, "alive", lambda pid: True)
    monkeypatch.setattr(agents, "stop", lambda pid: None)
    o.check = lambda need_usd=0.0: (_ for _ in ()).throw(Halt("stopped", "stop in review"))

    req_halt = {**req_ok, "request": "g-rev-halt"}
    with pytest.raises(Halt, match="stop in review"):
        o.review_candidate(req_halt)
    rev_halt = wt_root / "r1" / "review-g-rev-halt"
    assert not rev_halt.exists()
    assert rev_halt.resolve() not in _worktree_paths(home)
    assert _branch_exists(home, "run/r1/review-g-rev-halt")

    assert lock_states == [("review-g-rev-ok", True), ("review-g-rev-err", True), ("review-g-rev-halt", True)]

    registered = _worktree_paths(home)
    for name, wt in preserved.items():
        assert wt.exists(), f"preserved worktree {name} deleted by review_candidate"
        assert wt.resolve() in registered, f"preserved worktree {name} unregistered by review_candidate"

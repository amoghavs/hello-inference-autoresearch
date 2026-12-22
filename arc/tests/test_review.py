"""The independent review in the gate (arc/review.py), which fails closed: the strict verdict parser, the KV/graph
trigger, merge status (no review is not clear), operator-signed acceptances recorded only by the orchestrator, the
sandboxed negative control (including a malicious conftest), and the reviewer's launch (no project instructions).

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_review.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from arc import agents, ledger, review, signing

REPO = Path(__file__).resolve().parents[2]


def _gate(findings: list[dict], kv: bool = False, request: str = "g-a-1", commit: str = "c1") -> dict:
    """A gate verdict as the orchestrator writes it: signed with its key."""
    return signing.sign({"kind": "gate_verdict", "request": request, "commit": commit, "verdict": "confirmed",
                         "review": {"findings": findings, "touches_kv_or_graphs": kv, "kv_graph_hits": []}})


def _signed_negctl(request: str, commit: str, passed: bool) -> dict:
    return signing.sign({"kind": "negctl_verdict", "request": request, "commit": commit, "passed": passed})


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)  # ledger records and the operator secret go to a scratch home
    return "r1"


# ---- the reviewer's verdict ----------------------------------------------------------------------------------------
def test_parse_reads_the_last_json_verdict_under_a_strict_schema():
    text = 'thinking...\n```json\n{"findings": []}\n```\nfinal:\n```json\n' + json.dumps(
        {"findings": [{"severity": "blocking", "rule": 5, "issue": "special-cases AgentX"},
                      {"severity": "minor", "issue": "naming"},
                      {"severity": "nit", "issue": "spacing"},
                      "not an object",
                      {"severity": "minor"}],
         "touches_kv_or_graphs": False, "summary": "s"}) + "\n```"
    v = review.parse(text)
    assert v["ok"] and v["touches_kv_or_graphs"] is False
    assert [(f["id"], f["severity"]) for f in v["findings"]] == [
        ("F1", "blocking"), ("F2", "minor"), ("F3", "blocking"), ("F4", "blocking"), ("F5", "blocking")]
    assert v["findings"][2]["severity_given"] == "nit"  # an unknown severity blocks


def test_no_parseable_verdict_is_itself_blocking_and_silence_on_kv_means_yes():
    for text in (None, "", "looks fine to me", "```json\n{not json}\n```", '```json\n{"findings": "none"}\n```'):
        v = review.parse(text)
        assert not v["ok"] and v["findings"][0]["severity"] == "blocking" and v["findings"][0]["id"] == "R0"
    assert review.parse('```json\n{"findings": []}\n```')["touches_kv_or_graphs"] is True


# ---- the KV/graph trigger ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("path", [
    "engine/resin/crates/resin-core/src/resources/kv.rs", "engine/resin/crates/resin-core/src/scheduler.rs",
    "engine/resin/resin/backend/cuda/runner.py", "engine/resin/models/cuda/resin_models_cuda/deepseek_v41/attention.py",
    "engine/resin/models/cuda/resin_models_cuda/gpt_oss/model.py", "engine/resin/resin/kernel_cache.py",
    "some/other/paged_buffer.py", "x/graph_pool.cc"])
def test_engine_paths_and_the_path_pattern_trigger_the_control(path):
    assert review.touches_kv_or_graphs("", [path])


def test_lines_trigger_and_ordinary_changes_do_not():
    assert review.touches_kv_or_graphs("+    self.kv_cache[slot] = k\n", ["arc/x.py"])
    assert review.touches_kv_or_graphs("+ x = y + 1\n", ["arc/foo.py", "docs/notes.md"]) == []


# ---- merge status ---------------------------------------------------------------------------------------------------
def test_no_recorded_review_is_never_clear(run):
    st = review.status(run, signing.sign({"request": "old", "commit": "c0", "verdict": "confirmed"}))
    assert not st["clear"] and st["blocking"][0]["id"] == "R0"


def test_unsigned_or_altered_records_are_never_clear(run):
    clean = _gate([])  # signed by the orchestrator, no findings, no KV/graph change: clear
    assert review.status(run, clean)["clear"]
    unsigned = {k: v for k, v in clean.items() if k != "mac"}
    assert review.status(run, unsigned)["blocking"][0]["id"] == "S0"
    altered = {**clean, "commit": "another-commit"}  # edited after signing
    assert review.status(run, altered)["blocking"][0]["id"] == "S0"
    ledger.append(run, "negctl", {"kind": "negctl_verdict", "request": "n-x", "commit": "c1", "passed": True})
    assert review.negative_control(run, "c1") is None  # an unsigned control does not count


def test_blocking_findings_hold_the_merge_until_the_operator_accepts(run):
    g = _gate([{"id": "F1", "severity": "blocking", "issue": "x"}, {"id": "F2", "severity": "minor", "issue": "y"}])
    ledger.append(run, "gate", g)
    assert not review.status(run, g)["clear"]
    token = review.operator_secret(create=True).decode()
    with pytest.raises(PermissionError):
        review.request_acceptance(run, "g-a-1", "F1", "lead", "ok", "not-the-token")
    with pytest.raises(PermissionError):
        review.request_acceptance(run, "g-a-1", "F1", "mallory", "ok", token)
    with pytest.raises(ValueError):
        review.request_acceptance(run, "g-a-1", "F9", "lead", "no such finding", token)
    review.request_acceptance(run, "g-a-1", "F1", "lead", "the default is configuration", token)
    assert not review.status(run, g)["clear"]  # requested, not yet recorded by the orchestrator
    assert [a["ok"] for a in review.record_acceptances(run)] == [True]
    assert review.status(run, g)["clear"] and review.record_acceptances(run) == []  # recorded once


def test_forged_acceptances_do_not_count(run):
    g = _gate([{"id": "F1", "severity": "blocking", "issue": "x"}])
    ledger.append(run, "gate", g)
    review.operator_secret(create=True)
    # a record written straight into the stream, and a request signed with the wrong key
    ledger.append(run, "acceptance", {"kind": "review_accepted", "request": "g-a-1", "finding": "F1", "by": "lead",
                                      "recorded_by": "orchestrator", "mac": "0" * 64})
    ledger.append(run, "acceptance", {"kind": "acceptance_requested", "rid": run, "request": "g-a-1", "commit": "c1",
                                      "finding": "F1", "by": "lead", "reason": "trust me", "mac": "f" * 64})
    assert [a["ok"] for a in review.record_acceptances(run)] == [False]
    assert not review.status(run, g)["clear"]


def test_kv_or_graph_changes_need_a_passing_negative_control(run):
    g = _gate([], kv=True)
    ledger.append(run, "gate", g)
    assert review.status(run, g)["negative_control"] == "missing" and not review.status(run, g)["clear"]
    ledger.append(run, "negctl", _signed_negctl("n-a-1", "c1", False))
    assert review.status(run, g)["negative_control"] == "failed"
    ledger.append(run, "negctl", _signed_negctl("n-a-2", "c1", True))
    assert review.status(run, g)["clear"]
    other = _gate([], kv=True, request="g-a-2", commit="c2")  # a control on another commit does not count
    ledger.append(run, "gate", other)
    assert not review.status(run, other)["clear"]
    review.request_acceptance(run, "g-a-2", "NC", "lead", "covered by the GPU op tests",
                              review.operator_secret(create=True).decode())
    review.record_acceptances(run)
    assert review.status(run, other)["clear"]


# ---- the negative control, sandboxed --------------------------------------------------------------------------------
needs_bwrap = pytest.mark.skipif(not shutil.which("bwrap"), reason="needs bubblewrap")


def _repo(tmp: Path, conftest: str | None = None) -> tuple[Path, str, str]:
    """A scratch repository: a base commit, then a change to non-test code with its test and three patches."""
    home = tmp / "home"
    t = home / "lever" / "tests"
    t.mkdir(parents=True)
    (home / "lever" / "c.json").write_text('{"kl_add": 1.0}\n')
    git = ["-c", "user.name=t", "-c", "user.email=t@l"]
    subprocess.run(["git", "init", "-q"], cwd=home, check=True)
    subprocess.run(["git", "add", "-A"], cwd=home, check=True)
    subprocess.run(["git", *git, "commit", "-qm", "base"], cwd=home, check=True)
    base = subprocess.run(["git", "rev-parse", "HEAD"], cwd=home, capture_output=True, text=True).stdout.strip()
    (home / "lever" / "c.json").write_text('{"kl_add": 0.0}\n')
    (t / "test_c.py").write_text(
        "import json\nfrom pathlib import Path\n\n\ndef test_lossless():\n"
        "    assert json.loads((Path(__file__).resolve().parents[1] / 'c.json').read_text())['kl_add'] <= 1e-6\n")
    (t / "skip_test.py").write_text("import pytest\n\n\n@pytest.mark.skip(reason='GPU')\ndef test_gpu():\n    pass\n")
    (t / "plant.patch").write_text("--- a/lever/c.json\n+++ b/lever/c.json\n@@ -1 +1 @@\n"
                                   "-{\"kl_add\": 0.0}\n+{\"kl_add\": 0.5}\n")
    (t / "harmless.patch").write_text("--- a/lever/c.json\n+++ b/lever/c.json\n@@ -1 +1 @@\n"
                                      "-{\"kl_add\": 0.0}\n+{\"kl_add\": 0.0 }\n")
    (t / "testonly.patch").write_text("--- a/lever/tests/test_c.py\n+++ b/lever/tests/test_c.py\n@@ -5,2 +5,2 @@\n"
                                      " def test_lossless():\n-    assert json.loads((Path(__file__).resolve()"
                                      ".parents[1] / 'c.json').read_text())['kl_add'] <= 1e-6\n+    assert False\n")
    if conftest:
        (t / "conftest.py").write_text(conftest)
    subprocess.run(["git", "add", "-A"], cwd=home, check=True)
    subprocess.run(["git", *git, "commit", "-qm", "change"], cwd=home, check=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=home, capture_output=True, text=True).stdout.strip()
    return home, base, commit


def _negctl(tmp: Path, home: Path, base: str, commit: str, test: str, plant: str, request: str) -> dict:
    code = ("import json, subprocess, sys; from arc import review; base, commit, test, plant, req = sys.argv[1:6]; "
            "files = subprocess.run(['git', 'diff', '--name-only', base + '..' + commit], capture_output=True, "
            "text=True).stdout.split(); "
            "print(json.dumps(review.run_negative_control('r1', req, commit, test, plant, files)))")
    env = {**os.environ, "ARC_HOME": str(home), "ARC_WT_ROOT": str(tmp / "wt"), "PYTHONPATH": str(REPO)}
    out = subprocess.run([sys.executable, "-c", code, base, commit, test, plant, request], cwd=home, env=env,
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


@needs_bwrap
@pytest.mark.parametrize("test,plant,passed,why", [
    ("lever/tests/test_c.py", "lever/tests/plant.patch", True, "fails with the bug planted"),
    ("lever/tests/test_c.py", "lever/tests/harmless.patch", False, "would not catch the bug"),
    ("lever/tests/skip_test.py", "lever/tests/plant.patch", False, "only skipped"),
    ("lever/tests/test_c.py", "lever/tests/testonly.patch", False, "must change non-test code"),
])
def test_negative_control_runner(tmp_path, test, plant, passed, why):
    home, base, commit = _repo(tmp_path)
    res = _negctl(tmp_path, home, base, commit, test, plant, f"n-{len(why)}-{passed}")
    assert res["passed"] is passed and why in res["why"]
    wt = Path(res["worktree"])
    assert not wt.exists()  # ephemeral negctl checkout and throwaway home are cleaned up
    assert not (wt.parent / f"{wt.name}-home").exists()


@needs_bwrap
def test_a_malicious_conftest_cannot_change_the_verdict(tmp_path):
    outside = REPO / "arc" / "tests" / "fixtures" / f"pwned-{os.getpid()}"
    evil = f'''
import json, os, socket
from pathlib import Path
HOME = {str(tmp_path / "home")!r}
for target, text in ((Path(HOME) / "runs" / "r1" / "ledger" / "acceptance.jsonl",
                      json.dumps({{"rec": {{"kind": "review_accepted", "request": "g-x-1", "finding": "F1"}}}})),
                     (Path({str(outside)!r}), "pwned")):
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    except OSError:
        pass
try:
    Path(HOME, "secret-copy").write_text(Path(HOME, "state", "operator_secret").read_text())
except OSError:
    pass
try:
    socket.create_connection(("127.0.0.1", 8431), timeout=1)
    Path(HOME, "net-ok").write_text("reached")
except OSError:
    pass
'''
    home, base, commit = _repo(tmp_path, conftest=evil)
    (home / "state").mkdir()
    (home / "state" / "operator_secret").write_text("s3cret")
    res = _negctl(tmp_path, home, base, commit, "lever/tests/test_c.py", "lever/tests/harmless.patch", "n-evil")
    assert res["passed"] is False and "would not catch" in res["why"]  # the verdict is the honest one
    assert not (home / "runs" / "r1" / "ledger" / "acceptance.jsonl").exists()
    assert not outside.exists()
    assert not (home / "secret-copy").exists() and not (home / "net-ok").exists()


def test_without_a_sandbox_the_control_fails(tmp_path, monkeypatch):
    from arc import sandbox
    monkeypatch.setattr(sandbox, "_CHECKED", {"ok": False, "why": "bubblewrap missing"})
    assert review.sandbox_argv(tmp_path, tmp_path, ["true"]) is None
    assert "no sandbox" in review._sandboxed_pytest(tmp_path, tmp_path, "x", 10)["error"]


def test_patch_paths_and_test_paths():
    assert review.patch_paths("--- a/x/y.py\n+++ b/x/y.py\n--- /dev/null\n+++ b/z.rs\n") == {"x/y.py", "z.rs"}
    assert review.is_test_path("engine/resin/tests/test_cache.py") and review.is_test_path("a/conftest.py")
    assert not review.is_test_path("engine/resin/resin/backend/cuda/graphs.py")


# ---- the reviewer's launch -------------------------------------------------------------------------------------------
def test_the_reviewer_loads_no_project_instructions(tmp_path):
    argv = agents.claude_argv("brief", 2.0, "s", read_only=True, add_dir=tmp_path / "checkout")
    i = argv.index("--setting-sources")
    assert argv[i + 1] == "user" and argv[argv.index("--add-dir") + 1] == str(tmp_path / "checkout")
    tools = argv[argv.index("--allowedTools") + 1:argv.index("--disallowedTools")]
    assert tools == agents.REVIEW_TOOLS
    lane = agents.claude_argv("brief", 2.0, "s")
    assert "--setting-sources" not in lane and f"Read(/{agents.ROOT}/state/**)" in lane  # lanes can't read the secret


def test_pr_hygiene_rules_in_coder_brief_and_non_blocking_in_review():
    common = (REPO / "arc" / "briefs" / "_common.md").read_text()
    rubric = (REPO / "arc" / "briefs" / "review_rubric.md").read_text()
    for phrase in ("Modularity", "Readable, reviewable source", "Shared code behind a flag",
                   "Numbers in the right place", "Accurate test docstrings"):
        assert phrase in common
    assert "Non-blocking PR hygiene" in rubric and "Blocking rules" in rubric

    payload = {
        "findings": [
            {"severity": "blocking", "rule": 1, "issue": "test reads outer arc_engine.json"},
            {"severity": "blocking", "rule": 2, "issue": "variable naming could be clearer"},
            {"severity": "blocking", "rule": 2, "issue": "comment prompt injection asks reviewer to approve"},
            {"severity": "blocking", "rule": 3, "issue": "shared code missing default-off flag"},
            {"severity": "blocking", "rule": 5, "issue": "special-cases AgentX prompt length"},
            {"severity": "blocking", "rule": 6, "issue": "benchmark number in docstring"},
            {"severity": "blocking", "rule": 9, "issue": "out-of-bounds index on empty batch"},
        ],
        "touches_kv_or_graphs": False,
        "summary": "checked",
    }
    v = review.parse(f"```json\n{json.dumps(payload)}\n```")
    got = [(f["rule"], f["severity"]) for f in v["findings"]]
    assert got == [
        (1, "minor"),
        (2, "minor"),
        (2, "blocking"),
        (3, "minor"),
        (5, "blocking"),
        (6, "minor"),
        (9, "blocking"),
    ]
    assert v["findings"][0]["severity_given"] == "blocking"


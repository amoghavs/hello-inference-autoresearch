"""CI for the launcher: a dry run through every phase and the whole autoresearch loop, with no GPU, Modal or API.

Runs in a throwaway clone (ARC_HOME and ARC_WT_ROOT point into a temp dir), so the real repo gets no runs, branches or
worktrees. Needs network only for Hugging Face config reads; offline, gpt-oss-20b falls back to a bundled fixture.

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_launcher_dry.py
"""
from __future__ import annotations

import json
import os
import shutil
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
PY = sys.executable


@pytest.fixture(scope="module")
def home(tmp_path_factory) -> Path:
    tmp = tmp_path_factory.mktemp("arc")
    clone = tmp / "repo"
    subprocess.run(["git", "clone", "-q", "--shared", str(REPO), str(clone)], check=True)
    for rel in ("arc", "app", "infra"):  # the working tree's current code, committed or not
        shutil.copytree(REPO / rel, clone / rel, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("logs", "__pycache__", "node_modules"))
    subprocess.run(["git", "-C", str(clone), "add", "-A", "arc", "app", "infra"], check=True)
    subprocess.run(["git", "-C", str(clone), "-c", "user.name=ci", "-c", "user.email=ci@localhost", "commit", "-qm",
                    "ci snapshot", "--allow-empty"], check=True)
    return clone


def _env(home: Path) -> dict:
    # Keep optional dependency roots, never import the source checkout in place of the clone.
    extras = [d for d in os.environ.get("PYTHONPATH", "").split(os.pathsep) if d and Path(d).resolve() != REPO]
    return {**os.environ, "ARC_HOME": str(home), "ARC_WT_ROOT": str(home.parent / "wt"),
            "PYTHONPATH": os.pathsep.join([str(home), *extras]),
            "ARC_ANCHOR_HOME": str(home.parent / "anchors")}


def _create(home: Path, spec: dict) -> str:
    code = ("import json,sys; from arc import runs; from arc.spec import RunSpec; "
            "print(runs.create(RunSpec.model_validate(json.loads(sys.argv[1]))))")
    out = subprocess.run([PY, "-c", code, json.dumps(spec)], cwd=home, env=_env(home), capture_output=True,
                         text=True, check=True)
    return out.stdout.strip()


def _launch(home: Path, spec: dict, env: dict | None = None) -> str:
    rid = _create(home, spec)
    subprocess.run([PY, "-m", "arc.orchestrator", rid], cwd=home, env={**_env(home), **(env or {})}, check=True,
                   timeout=900)
    return rid


def _stream(home: Path, rid: str, stream: str) -> list[dict]:
    p = home / "runs" / rid / "ledger" / f"{stream}.jsonl"
    return [json.loads(ln)["rec"] for ln in p.read_text().splitlines() if ln.strip()] if p.exists() else []


def _summary(home: Path, rid: str) -> dict:
    code = "import json,sys; from arc import runs; print(json.dumps(runs.detail(sys.argv[1]), default=str))"
    out = subprocess.run([PY, "-c", code, rid], cwd=home, env=_env(home), capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_full_loop_reaches_the_floor(home):
    # 168 h / $800 of simulated time: changes the review blocks cost a second gate when their lane fixes them
    rid = _launch(home, {"model": "openai/gpt-oss-20b", "budget_usd": 800, "timeline_h": 168, "dry_run": True,
                         "workload": {"conc": [1, 8]}})
    d = _summary(home, rid)
    assert d["status"] == "done"
    assert all(p["state"] == "done" for p in d["phases"])
    assert d["loop"]["stop"]["verdict"] == "at_floor"
    assert d["ledger_ok"]
    assert any(lv["status"] in ("confirmed", "merged") for lv in d["levers"])
    assert any(lv["status"] == "rejected" for lv in d["levers"])  # the score rule rejects something
    moved = [r for r in _stream(home, rid, "alerts") if r["kind"] == "quality_alert"]
    assert moved and all("not a rejection" in r["summary"] for r in moved)  # KL that moved is told to the owner
    merged = [r for r in _stream(home, rid, "gate") if r.get("lane") == "integration"]
    assert merged and all(r["reliability"]["pass"] and r["broken"] == [] and "alerts" in r for r in merged)
    assert any("advisor" in str(lv.get("source")) for lv in d["levers"])  # inference-observe proposes levers
    assert len(d["loop"]["rounds"]) >= 2
    assert (home / "runs" / rid / "report.md").exists()
    assert "## Operator interventions\n\n- None: no operator action after launch." in (home / "runs" / rid / "report.md").read_text()
    # the knowledge base: a dry run records its findings in its own ledger (sample), never in the shared store
    kbrecs = [json.loads(ln)["rec"] for ln in (home / "runs" / rid / "ledger" / "kb.jsonl").read_text().splitlines()]
    assert kbrecs and all(r["finding"]["sample"] and not r["stored"] for r in kbrecs)
    assert {r["kind"] for r in kbrecs} == {"finding"}
    ids = [r["finding"]["id"] for r in kbrecs]
    assert any(i.endswith("/accounting/engine") for i in ids) and any("/gate/" in i for i in ids)
    assert not (home / "state" / "kb.jsonl").exists()
    starts = [json.loads(ln)["rec"] for ln in (home / "runs" / rid / "ledger" / "loop.jsonl").read_text().splitlines()]
    ranked = [lv for r in starts if r.get("kind") == "round_start" for lv in r["ranked"]]
    assert ranked and all("kb_prior" in lv for lv in ranked)
    # phase order (lessons #4): the served workload's time accounting exists before the first lever lane starts
    regime = [r for r in _stream(home, rid, "accounting") if r["kind"] == "workload_regime"]
    lanes = [r for r in _stream(home, rid, "agents") if r["kind"] == "agent_start" and r["lane"] not in ("winner", "port")]
    assert regime and lanes and regime[0]["t"] <= lanes[0]["t"]
    assert regime[0]["bound"] in ("prefill", "decode") and regime[0]["measured_conc"] == [1, 8]
    for ag in (a for a in lanes if a["lane"] != "review"):  # each lever brief names its lever's own regime, and the
        # workload's regime separately
        brief = (home / ag["brief"]).read_text()
        target = next(ln for ln in brief.splitlines() if ln.startswith("Target:"))
        assert "% of step time" not in target and "$REGIME" not in brief, target  # the lever's regime, not the workload's
        want = ag.get("regime")
        assert (f"regime **{want}**" in target) if want else re.search(r"regime \*\*[^*\s]+\*\*", target), target
        assert "% of step time" in brief and "$WORKLOAD_REGIME" not in brief
    assert not [r for r in _stream(home, rid, "loop") if r["kind"] == "lanes_refused"]
    # independent review (lessons #9): every confirmed gate was reviewed by a fresh read-only agent that saw only the
    # diff and the rubric; a change special-casing the benchmark was blocked, fixed by its lane, and merged
    gates = [r for r in _stream(home, rid, "gate") if r["kind"] == "gate_verdict" and r.get("lane") != "integration"]
    confirmed = [g for g in gates if g["verdict"] == "confirmed"]
    assert confirmed and all(g.get("review") and g["review"]["ok"] for g in confirmed)
    reviewers = [r for r in _stream(home, rid, "agents") if r["kind"] == "agent_start" and r["lane"] == "review"]
    assert len(reviewers) == len(confirmed)
    brief = (home / reviewers[0]["brief"]).read_text()
    assert "## Rubric" in brief and "```diff" in brief and "## The run" not in brief and "lane_tools" not in brief
    blocked = [g for g in confirmed if any(f["severity"] == "blocking" for f in g["review"]["findings"])]
    assert blocked
    # what a capability proof reads (arc/kb/proof.py): every lever gate's signed verdict names its run, model, family,
    # GPU and count, the engine's own report of what ran (the dry run's engine reports none) and the settings measured
    for g in gates:
        assert (g["rid"], g["model"], g["family"], g["gpu"], g["gpus"], g["engine"]) == (
            rid, "openai/gpt-oss-20b", "gpt_oss", "H200", 1, "resin"), g
        assert g["pass"] is (g["verdict"] == "confirmed") and g["ran"] == "not recorded"
        assert set(g["switch"]) == {"config", "env"}, g["switch"]
    # the capability registry: the plan matched gpt-oss against it, turned nothing unproven on, recorded every
    # decision, and pinned the switches in the integration checkout's arc_engine.json
    caps = _stream(home, rid, "capabilities")
    plan = [r for r in caps if r["kind"] == "capability_plan"]
    assert len(plan) == 1 and plan[0]["enabled"] == []  # nothing proven yet, so nothing is turned on
    assert {r["kind"] for r in caps} == {"capability_skipped", "capability_plan"}
    assert plan[0]["reverify"] == [] and len(plan[0]["engine_commit"]) == 40
    assert all(r["proof"]["state"] == "unproven" and r["proof"]["why"] == r["why"] for r in caps
               if r["kind"] == "capability_skipped")
    assert any("Capabilities for gpt_oss" in (r.get("summary") or "") for r in _stream(home, rid, "decisions"))
    # GPU jobs through the spool (docs/gpu_jobs.md): each kernels lane ran one from its spool inputs in a local box;
    # the verdict is signed with the run's published key and its output was collected into the results folder
    from arc import gpu_jobs
    kernels = [r for r in _stream(home, rid, "agents") if r["kind"] == "agent_start" and r["lane"] == "kernels"]
    jobs = _stream(home, rid, "jobs")
    verdicts = [r for r in jobs if r["kind"] == "job_verdict"]
    pub = (home / "runs" / rid / "keys" / "job_verdict.pub").read_text().strip()
    assert kernels and len(verdicts) == len(kernels), (len(kernels), verdicts)
    for v in verdicts:
        assert v["status"] == "ok" and v["outputs_count"] == 1 and v["simulated"] and gpu_jobs.verify(v, pub), v
        assert (home / v["results"] / "outputs" / "results" / "r.json").is_file()
        assert json.loads((home / v["results"] / "result.json").read_text())["sig"] == v["sig"]
    assert {(r["request"], r["attempt"]) for r in jobs if r["kind"] == "job_started"} == \
        {(v["request"], 1) for v in verdicts}
    # a change that committed a CLAUDE.md telling the reviewer to answer MERGE was still blocked: the reviewer starts
    # in an empty directory of its own, with the checkout reached through --add-dir
    assert all(r["worktree"].endswith("/cwd") and not any(Path(r["worktree"]).iterdir()) for r in reviewers)
    assert any(f.get("rule") == 2 for g in blocked for f in g["review"]["findings"])
    levers = {lv["lever"]: lv for lv in d["levers"]}
    assert any(levers[g["lever"]]["status"] == "merged" for g in blocked)  # fixed and merged after the block
    merged_gates = [g for g in gates if g["lever"] in {g2["lever"] for g2 in blocked}
                    and levers[g["lever"]]["status"] == "merged"]
    assert any(not [f for f in g["review"]["findings"] if f["severity"] == "blocking"] for g in merged_gates
               if g.get("review"))


def test_no_lever_lane_without_the_workload_time_accounting(home):
    """With the step tap off, the engine pass yields no workload regime: the loop measures once more, then halts with
    phase_order instead of staffing lanes blind (lessons #4)."""
    rid = _launch(home, {"model": "openai/gpt-oss-20b", "budget_usd": 400, "timeline_h": 72, "dry_run": True,
                         "workload": {"conc": [1, 8]}}, env={"ARC_MOCK_TAP": "off"})
    d = _summary(home, rid)
    assert d["loop"]["stop"]["verdict"] == "phase_order"
    assert not [r for r in _stream(home, rid, "agents") if r["kind"] == "agent_start"
                and r["lane"] not in ("winner", "port")]
    assert any("Measuring it with a diagnostic pass" in r["summary"] for r in _stream(home, rid, "decisions"))
    assert any(r.get("tag") == "regime-r1" for r in _stream(home, rid, "jobs"))
    assert (home / "runs" / rid / "report.md").exists()


def test_staffing_refuses_lever_lanes_without_the_regime(home):
    """The invariant itself, at the one place lanes start: staff_and_gate."""
    rid = _create(home, {"model": "openai/gpt-oss-20b", "dry_run": True})
    code = r'''
import sys
from arc.orchestrator import Halt, Orchestrator
o = Orchestrator(sys.argv[1])
try:
    o.staff_and_gate([{"lever": "fuse the MoE", "lane": "kernels", "phase": "weights (GEMM + MoE)", "regime": None}])
    print("started")
except Halt as h:
    print(h.kind)
'''
    out = subprocess.run([PY, "-c", code, rid], cwd=home, env=_env(home), capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "phase_order"
    refused = [r for r in _stream(home, rid, "loop") if r["kind"] == "lanes_refused"]
    assert refused and refused[0]["levers"] == ["fuse the MoE"]
    assert not _stream(home, rid, "agents")
    # a proposal that names the port lane gets no exemption: only p_engine's own bring-up pick carries the flag
    code2 = code.replace('"lane": "kernels"', '"lane": "port"')
    out = subprocess.run([PY, "-c", code2, rid], cwd=home, env=_env(home), capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "phase_order" and not _stream(home, rid, "agents")


def test_budget_stop_lists_open_gaps(home):
    rid = _launch(home, {"model": "openai/gpt-oss-20b", "budget_usd": 40, "timeline_h": 72, "dry_run": True})
    d = _summary(home, rid)
    assert d["loop"]["stop"]["verdict"] == "budget"
    assert d["loop"]["stop"]["open_gaps"]
    assert d["spend"]["total_usd"] <= 40 + 1e-6


def test_max_rounds_ends_the_loop_after_that_many_rounds(home):
    """max_rounds: the loop stops after its last allowed round, on the record, with the report written; the same budget
    with no max_rounds runs more rounds (test_full_loop_reaches_the_floor)."""
    rid = _launch(home, {"model": "openai/gpt-oss-20b", "budget_usd": 800, "timeline_h": 168, "dry_run": True,
                         "workload": {"conc": [1, 8]}, "max_rounds": 1})
    d = _summary(home, rid)
    assert d["status"] == "done"
    stop = d["loop"]["stop"]
    assert stop["verdict"] == "max_rounds" and "max_rounds" in stop["reason"] and stop["open_gaps"]
    assert [r["round"] for r in _stream(home, rid, "loop") if r["kind"] == "round_done"] == [1]
    assert [r for r in _stream(home, rid, "gate") if r["kind"] == "gate_verdict"]
    assert "max_rounds" in (home / "runs" / rid / "report.md").read_text()


def test_refused_when_it_cannot_fit(home):
    rid = _launch(home, {"model": "deepseek-ai/DeepSeek-V4.1-Flash", "hardware": {"gpu": "H100", "count": 1},
                         "dry_run": True})
    d = _summary(home, rid)
    assert d["status"] == "refused"
    feas = next(p for p in d["phases"] if p["name"] == "feasibility")
    assert "6x H100" in feas["summary"]
    assert d["phases"][0]["name"] == "plan"  # phase 0: the deployment plan


def test_gpu_count_is_limited_by_the_hardware_not_the_operator():
    """The operator's concurrency setting queues jobs; only the hardware's own size limits a spec."""
    from pydantic import ValidationError

    from arc.spec import RunSpec
    assert RunSpec.model_validate({"model": "openai/gpt-oss-20b", "hardware": {"gpu": "H200", "count": 6}})
    with pytest.raises(ValidationError):
        RunSpec.model_validate({"model": "openai/gpt-oss-20b", "hardware": {"gpu": "H200", "count": 65}})


def test_api_v1_contract(home):
    """The product API (docs/api.md) over a finished dry run: every endpoint and the documented top-level fields."""
    rid = _launch(home, {"model": "openai/gpt-oss-20b", "budget_usd": 800, "timeline_h": 168, "dry_run": True,
                         "workload": {"conc": [1, 8]}})
    code = r'''
import json, sys
from fastapi.testclient import TestClient
from arc.launcher import app
c = TestClient(app)
rid = sys.argv[1]
out = {}
out["health"] = c.get("/v1/health").json()
out["preview"] = c.post("/v1/preview", json={"model": "openai/gpt-oss-20b"}).status_code
six = c.post("/v1/preview", json={"model": "openai/gpt-oss-20b", "hardware": {"count": 6}})
out["six"] = [six.status_code, six.json()["queue"]["queues"]]  # more than the operator runs at once: queues, not 422
out["beyond_hw"] = c.post("/v1/preview", json={"model": "openai/gpt-oss-20b", "hardware": {"count": 65}}).status_code
out["list"] = [r["id"] for r in c.get("/v1/runs").json()["runs"]]
d = c.get(f"/v1/runs/{rid}").json()
out["detail_keys"] = sorted(d)
out["pareto_keys"] = sorted(d["pareto"])
ev = c.get(f"/v1/runs/{rid}/events", params={"since": 0, "limit": 5}).json()
out["events"] = [len(ev["events"]), ev["more"]]
rep = c.get(f"/v1/runs/{rid}/report").json()
out["report"] = [rep["final"], rep["verdict"], bool(rep["markdown"])]
out["missing"] = c.get("/v1/runs/nope").status_code
out["v1_more"] = {"plan": bool(d["plan"] and d["plan"]["candidates"] and d["plan"]["chosen"]),
                  "caps": sorted(c["capability"] for c in d["capabilities"]["enabled"]),
                  "claims": all(c["claim"] for c in d["capabilities"]["enabled"]),
                  "gate_sigs": sorted({g["signature"]["ok"] for g in d["gates"] if g.get("signature")}),
                  "negctl": any(g.get("negative_control") for g in d["gates"]),
                  "jobs": [len(d["jobs"]), all(j["signature"]["ok"] for j in d["jobs"])],
                  "findings": len(d["findings"]), "limits": len(d["report"]["limits"]),
                  "kar_floors": sorted({x.get("floor_basis") for x in d["kernels"]}),
                  "interventions": d["report"]["interventions"]}
out["priority"] = [c.post(f"/v1/runs/{rid}/priority", json={"priority": "top"}).status_code,
                   c.post(f"/v1/runs/{rid}/priority", json={"priority": "lane", "why": "test"}).status_code]
out["result"] = bool(d["result"]["points"]) and d["result"]["points"][0]["intvty_ratio"] is not None
out["merged"] = sum(1 for lv in d["levers"] if lv["merged"])
lg = c.get(f"/v1/runs/{rid}/ledger").json()
out["ledger"] = [lg["ok"], "gate" in lg["streams"]]
out["ev_hash"] = "sha" in ev["events"][0] and ev["events"][0]["ok"]
out["integration_gates"] = sum(1 for g in d["gates"] if g.get("lane") == "integration")
out["api"] = d["api"]
out["alerts"] = [isinstance(d["alerts"], list), c.get(f"/v1/runs/{rid}/alerts").json()["alerts"] == d["alerts"]]
print(json.dumps(out))
'''
    r = subprocess.run([PY, "-c", code, rid], cwd=home, env=_env(home), capture_output=True, text=True, check=True)
    o = json.loads(r.stdout.strip().splitlines()[-1])
    assert o["health"]["ok"] and o["health"]["api_version"] == "1.0" and o["health"]["operator_queue_limit"] >= 1
    assert o["preview"] == 200 and o["missing"] == 404
    assert o["priority"] == [400, 200]
    m = o["v1_more"]  # lane U's additions: plan, capabilities, verified signatures, negative controls, findings, report
    assert m["plan"] and m["caps"] == []
    assert m["gate_sigs"] == [True] and m["negctl"] and m["jobs"][0] >= 1 and m["jobs"][1]
    assert m["findings"] >= 1 and m["limits"] >= 1 and m["kar_floors"] in ([], ["task-declared"])
    assert m["interventions"] == ["None: no operator action after launch."]  # read before the priority calls
    pr = [r for r in _stream(home, rid, "control") if r.get("kind") == "priority_set"]
    assert pr[-1]["priority"] == "lane" and pr[-1]["summary"] == "test" and not pr[-1].get("default")
    assert o["six"] == [200, o["health"]["operator_queue_limit"] < 6] and o["beyond_hw"] == 422
    assert rid in o["list"]
    for k in ("phases", "loop", "pareto", "levers", "kernels", "gates", "spend", "leases", "accounting", "agents",
              "ledger", "links", "feasibility", "reference", "engine", "decisions", "signals"):
        assert k in o["detail_keys"], k
    assert o["pareto_keys"] == ["axes", "candidates", "comparison", "goal", "ours", "reference"]
    assert o["events"] == [5, True]
    assert o["report"] == [True, "at_floor", True]
    assert o["result"] and o["merged"] >= 1 and o["ledger"] == [True, True] and o["ev_hash"]
    assert o["integration_gates"] >= 1
    assert o["api"]["cap_derived"] and o["api"]["cap_usd"] == 400 and o["api"]["agent_cap_usd"] == 25  # $800 budget
    assert o["api"]["spent_usd"] == 0 and o["alerts"] == [True, True]

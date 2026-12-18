"""Hardening contracts: deterministic ledger replays and transaction tests, no remote jobs."""
from __future__ import annotations

import contextlib
import json
import subprocess
import sys
import threading
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from arc import (accounting, accuracy, agents, architect, config_search as cs, kb, ledger, meta_learner,
                 orchestrator as om, overhead_loop as ol, release, reuse, review, rule_engine, signing, spend, steering)
from arc.decider import Decider
from arc.kb import registry
from arc.live import sol_watch
from arc.orchestrator import Halt, Orchestrator, SpoolRefused
from arc.spec import RunSpec
from infra.launcher import evals, job


def _measurement(speed=100, **point):
    return {"points": [{"conc": 8, "valid": True, "p90_intvty": speed, "p90_ttft": 1,
                        "tput_per_gpu": 100, **point}], "fidelity": {"kl_k3_mean": 1e-7},
            "accuracy": {"eval": "gsm8k", "acc": .95, "n": 1319}}


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    o = object.__new__(Orchestrator)
    o.dir, o.rid, o.round_no = tmp_path, "campaign", 5
    o.spec = RunSpec(model="example/model", workload={"conc": [8]})
    o.dry = o.mock_agents = o.sparse = False
    o._git_lock = threading.Lock()
    o.events, o.states = defaultdict(list), {}
    o.rec = lambda stream, kind, **kw: o.events[stream].append(dict(kind=kind, **kw))
    o.read = lambda stream: list(o.events[stream])
    o.lever_states = lambda: o.states
    o.set_lever = lambda name, status, **kw: o.states.update({name: dict(status=status, **kw)})
    o.result = lambda phase: _measurement() if phase in ("reference", "engine") else None
    o.accepted_practical = lambda: None
    o.steer = SimpleNamespace(propose_merge=lambda rnd, vs, **kw: vs, acted=lambda *a: None,
                              propose_lanes=lambda rnd, picks: picks, redirect=False)
    o.guard = o.alert_spend = lambda: None
    o.log = o.record_points = o.account = o.require_workload_regime = lambda *a, **kw: None
    monkeypatch.setattr(review, "status", lambda rid, v: {"clear": v.get("clear", True)})
    monkeypatch.delenv("ARC_SKIP_SINGLE_MERGE_REEVAL", raising=False)
    return o


def test_load_validity_is_not_an_optional_slo(campaign):
    o = campaign
    assert not any(o.spec.slo.model_dump().values())
    v = o.judge(_measurement(130, valid=False, p90_ttft=.001, tput_per_gpu=500))
    assert v["verdict"] == "rejected" and v["blocked"]
    assert v["perf"]["ttft_gain_pct"] == v["perf"]["tput_gain_pct"] == 0
    o.spec.workload.conc = [8, 16]
    assert "c16: missing load point" in o.judge(_measurement(130))["blocked"]


@pytest.mark.parametrize("metric,value", [("tput_per_gpu", 105), ("p90_ttft", .9)])
def test_secondary_gain_allows_only_small_interactivity_cost(campaign, metric, value):
    assert campaign.judge(_measurement(98.5, **{metric: value}))["verdict"] == "confirmed"
    assert campaign.judge(_measurement(97.5, **{metric: value}))["verdict"] == "neutral"


@pytest.mark.parametrize("cut,lever,base,expected", [(False, "new", "b", 2), (True, "old", "b", 2),
                                                     (True, "new", "a", 2), (True, "new", "b", 1)])
def test_round_five_immutable_attempts(campaign, monkeypatch, cut, lever, base, expected):
    o = campaign
    prior = "runtime-r5-1"
    o.rec("agents", "agent_start", agent=prior, lever="old", lane="runtime", base_commit="a")
    o.rec("agents", "agent_start", agent=prior, lever=lever, lane="runtime", base_commit=base)
    if cut:
        o.rec("agents", "agent_done", agent=prior)
    assert o.candidate_base({"agent": prior}) == base
    o.rec("gate", "gate_requested", agent=prior, request="old")
    o.rec("gate", "gate_verdict", agent=prior, request="old", verdict="confirmed")
    o.integration = lambda: (o.dir, "branch")
    monkeypatch.setattr(agents, "head", lambda wt: "b")
    monkeypatch.setattr(agents, "lane_clone", lambda *a, **k: (o.dir, "branch"))
    o.was_cut_off = o.resume_cut_off = lambda name: cut and name == prior
    o.start_agent = lambda *a, **kw: None

    def finish(names, **kw):
        assert names == [f"runtime-r5-{expected}"]
        o.rec("gate", "gate_verdict", agent=prior, request="old", verdict="confirmed")
        o.rec("gate", "gate_requested", agent=names[0], request="new")
        o.rec("gate", "gate_verdict", agent=names[0], request="new", verdict="rejected")

    o.wait_agents = finish
    verdicts = o.staff_and_gate([{"lane": "runtime", "lever": "new", "resume_agent": prior}])
    assert [v["request"] for v in verdicts] == ["new"]


def test_gate_limit_includes_inflight_and_completed_attempts(campaign, monkeypatch):
    o = campaign
    start = dict(agent="lane", lane="runtime", worktree="wt", lever="L")
    for i in (1, 2, 3):
        o.rec("gate", "gate_requested", request=str(i), **start)
    o.rec("gate", "gate_verdict", request="1", verdict="failed")
    o.gate_threads = {"2": object()}
    o.ingest_spools = o.serve_jobs = o.serve_kar = o._reap_gates = lambda: None
    o._max_parallel_gates = lambda: 3
    monkeypatch.setattr(review, "record_acceptances", lambda rid: [])
    o.serve_requests()
    assert o.read("gate")[-1]["request"] == "3" and o.read("gate")[-1]["reason"] == "max_iterations reached"
    with pytest.raises(SpoolRefused, match="max_iterations"):
        o._validate("lane", start, 4, dict(seq=4, cmd="gate", args={}), "4")


def test_background_gate_exception_is_terminal(campaign):
    o = campaign
    o.run_gate = lambda req: 1 / 0
    o._run_gate_bg(dict(agent="a", request="g", lever="L"))
    v, = o.read("gate")
    assert v["kind"] == "gate_verdict" and v["verdict"] == "failed" and "ZeroDivisionError" in v["reason"]


def test_background_budget_checks_do_not_steer(campaign):
    o = campaign
    actions = []
    o.steer.checkpoint = lambda: actions.append("steer")
    o.serve_rollbacks = lambda: actions.append("rollback")
    o.elapsed_h = o.api_spent = o.spent = o.stop_requested = lambda: 0
    o.timeline_h = o._run_api_cap = lambda: 1
    t = threading.Thread(target=o.check)
    t.start()
    t.join()
    assert not actions
    o.check()
    assert actions == ["steer", "rollback"]


def test_campaign_epoch_uses_earliest_verified_record(campaign, monkeypatch):
    o = campaign
    monkeypatch.setattr(ledger, "verify", lambda rid: {"gate": {"ok": True}, "jobs": {"ok": True}, "bad": {"ok": False}})
    for stream, year in [("gate", 2024), ("jobs", 2023), ("bad", 2021)]:
        o.rec(stream, "event", t=f"{year}-01-01T00:00:00+0000")
    assert o._first_record_time() == 1672531200


def _win(name="fast", gain=12):
    return dict(lever=name, agent="lane", commit=name, request=f"g-{name}", verdict="confirmed", perf={"delta_pct": gain})


def test_cleared_prefers_latest_current_base_not_highest_gain(campaign):
    o = campaign
    o.states["fast"] = {"status": "confirmed"}
    o._on_integration = lambda commit: commit != "stale"
    for commit, gain in [("first", 20), ("latest", 4), ("stale", 30)]:
        o.rec("gate", "gate_verdict", **{**_win(gain=gain), "commit": commit})
    assert [v["commit"] for v in o.cleared()] == ["latest"]
    o.rec("gate", "gate_verdict", **{**_win(), "verdict": "rejected"})
    assert not o.cleared()


@pytest.fixture
def transaction(campaign, monkeypatch):
    """A real disposable git graph. Branches are local to the test, never the source checkout."""
    o = campaign
    repo = o.dir / "repo"
    repo.mkdir()
    monkeypatch.setattr(agents, "ROOT", repo)
    monkeypatch.setattr(agents, "WT_ROOT", o.dir / "wt")
    monkeypatch.setattr("arc.orchestrator.ROOT", repo)

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    git("init", "-q", "-b", "integration")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.org")
    git("commit", "--allow-empty", "-qm", "base")
    o.original = agents.head(repo)
    for name in ("fast", "second"):
        git("checkout", "-qb", name, o.original)
        (repo / name).write_text(name)
        git("add", name)
        git("commit", "-qm", name)
    git("checkout", "-q", "integration")
    o.integration = lambda: (repo, "integration")
    o.calls = []

    def measure(src, tag, diagnostic):
        o.calls.append((tag, agents.head(src)))
        return next(o.measurements)

    o.engine_job = measure
    return o


def test_round_three_superseded_round_five_merged_round_six_noop(transaction):
    o = transaction
    o.round_no = 3
    assert not o.integrate([_win(), {**_win(), "verdict": "rejected"}])["merged"]
    o.round_no = 5
    o.states["fast"] = {"status": "merged"}
    assert not o.integrate([_win()])["merged"] and o.states["fast"]["status"] == "merged"
    o.round_no = 6
    assert not o.integrate([{**_win("second"), "commit": o.original}])["merged"]
    assert not o.calls and agents.head(o.integration()[0]) == o.original


@pytest.mark.parametrize("repeat,reuse,scores,accepted", [(2, False, [110, 101, 111], True),
                                                          (2, False, [110, 120, 101], False),
                                                          (2, True, [101, 112], True),
                                                          (3, False, [110, 101, 111, 100, 113], True)])
def test_interleaved_confirmation(transaction, monkeypatch, repeat, reuse, scores, accepted):
    o = transaction
    o.spec.integration_confirm_repeats = repeat
    if reuse:
        monkeypatch.setenv("ARC_SKIP_SINGLE_MERGE_REEVAL", "1")
        path = o.dir / "jobs" / "g-fast" / "result.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(_measurement(110)))
    o.measurements = iter(map(_measurement, scores))
    result = o.integrate([_win()], tag="trial")
    expected = [] if reuse else ["trial"]
    for i in range(1, repeat):
        expected.extend([f"trial-base-c{i}", f"trial-confirm-c{i + 1}"])
    assert [tag for tag, _ in o.calls] == expected
    assert all((head == o.original) == ("-base-" in tag) for tag, head in o.calls)
    assert bool(result["merged"]) is accepted
    v, = o.read("gate")
    assert len(v["confirm_runs"]) == repeat and len(v["base_confirm"]) == repeat - 1
    assert (v["paired_delta_pct"] > 0) is accepted
    assert (agents.tree(o.integration()[0]) == agents.tree(o.integration()[0], o.original)) is not accepted
    assert not list((o.dir / "wt" / o.rid).glob("confirm-base-*"))


def test_confirmation_rejects_invalid_fast_repeat(transaction):
    o = transaction
    o.spec.integration_confirm_repeats = 2
    o.measurements = iter([_measurement(110), _measurement(), _measurement(130, valid=False)])
    assert not o.integrate([_win()])["merged"]
    assert o.read("gate")[-1]["confirm_runs"][-1]["blocked"]
    assert agents.tree(o.integration()[0]) == agents.tree(o.integration()[0], o.original)


def test_combination_retries_best_alone(transaction):
    o = transaction
    o.measurements = iter([_measurement(98), _measurement(112)])
    result = o.integrate([_win("second", 6), _win()])
    assert result["merged"] == ["fast"] and result["combination_reverted"] == ["fast", "second"]
    assert o.states["second"]["status"] != "failed"
    assert agents.tree(o.integration()[0]) == agents.tree(o.integration()[0], "fast")


def test_failed_revert_aborts_resets_and_verifies(transaction, monkeypatch):
    o = transaction
    o.measurements = iter([_measurement(99)])
    run, commands = subprocess.run, []

    def fail_revert(argv, **kw):
        commands.append(argv)
        if argv[:3] == ["git", "revert", "--no-edit"]:
            return subprocess.CompletedProcess(argv, 1, "", "conflict")
        return run(argv, **kw)

    monkeypatch.setattr(subprocess, "run", fail_revert)
    assert not o.integrate([_win()])["merged"]
    assert commands.index(["git", "revert", "--abort"]) < commands.index(["git", "reset", "--hard", o.original])
    assert agents.head(o.integration()[0]) == o.original
    assert o.read("loop")[-1]["restored_tree"] == agents.tree(o.integration()[0])


def test_failed_reset_halts_without_closing_transaction(transaction, monkeypatch):
    o = transaction
    o.measurements = iter([_measurement(99)])
    monkeypatch.setattr(agents, "revert_merge", lambda *a: {"ok": False})
    git = agents._git
    monkeypatch.setattr(agents, "_git", lambda *a, **kw: "" if a[0] == "reset" else git(*a, **kw))
    with pytest.raises(Halt, match="rollback"):
        o.integrate([_win()])
    assert o.read("alerts")[-1]["kind"] == "rollback_failed"
    assert o.read("loop")[-1]["kind"] == "integration_merge"


@pytest.mark.parametrize("fault", ["invalid", "extra", "missing", "unknown"])
def test_disk_and_single_gate_reuse_require_complete_valid_points(transaction, monkeypatch, fault):
    o = transaction
    repo = o.integration()[0]
    monkeypatch.setenv("ARC_SKIP_SINGLE_MERGE_REEVAL", "1")
    agents.merge(repo, "fast")
    res = {**_measurement(140), "code": {"engine": {"commit": agents.head(repo)}}}
    if fault == "extra":
        res["points"] *= 2
    elif fault == "missing":
        res["points"][0]["conc"] = 2
    else:
        res["points"][0]["valid"] = False if fault == "invalid" else None
    for tag in ("trial", "g-fast"):
        path = o.dir / "jobs" / tag / "result.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(res))
    o.measurements = iter([_measurement(111)])
    assert o._integration_measurement(repo, "trial", o.original, [_win()]) == _measurement(111)


def test_round_cap_and_post_merge_architect_order(campaign):
    o = campaign
    o.spec.max_rounds = 1
    seen = []
    for method in ("recover_integration", "upgrade_reference", "ensure_accepted_fidelity", "rejudge", "reconcile",
                   "tune", "forge_turn", "serve_requests", "_drain_gates", "architect_turn", "_requeue_abandoned_review_blocked"):
        setattr(o, method, lambda *a, method=method: seen.append(method))
    o.kloop = SimpleNamespace(turn=lambda: seen.append("kernel"), more=lambda: True)
    o.oloop = SimpleNamespace(turn=lambda: seen.append("overhead"), gate=lambda vs: seen.append("site gate") or vs)
    o.decider = SimpleNamespace(settle=lambda: None, turn=lambda n, x: x)
    o.steer.order = lambda x: x
    o.steer.propose_levers = lambda *a: []
    o.latest_rows = o.live_agents = lambda: []
    o.rank = lambda rows: []
    o.cleared = lambda: [_win()]
    o.target_checkpoint = lambda *a: None
    o.finish = lambda stop: stop
    o.dry, o.workload_regime, o.check, o.job_cost = True, lambda: True, lambda *a: None, lambda *a: 0
    o.anchor = SimpleNamespace(commit=lambda: None)
    o.meta_turn = lambda *a: None
    o.staff_and_gate = lambda picks: [_win(), {**_win(), "verdict": "rejected"}]
    o.integrate = lambda vs, **kw: seen.append([v["lever"] for v in vs]) or {"merged": []}
    assert o.p_loop()["verdict"] == "max_rounds"
    assert seen.count("kernel") == seen.count("overhead") == seen.count("forge_turn") == seen.count("architect_turn") == 1
    assert seen[seen.index("serve_requests"):seen.index("architect_turn")] == ["serve_requests", "_drain_gates", "site gate", ["fast"]]
    assert seen[-2:] == ["site gate", []]


def test_recover_a_crash_between_git_merge_and_ledger_append(transaction):
    o = transaction
    repo = o.integration()[0]
    o.rec("loop", "integration_started", round=3, base=o.original, levers=["fast"])
    agents.merge(repo, "fast")
    o.recover_integration()
    assert agents.tree(repo) == agents.tree(repo, o.original)
    assert o.read("loop")[-1]["kind"] == "integration_aborted"
    assert o.round_no == 5


def test_recover_a_crash_between_acceptance_and_lever_projection(transaction):
    o = transaction
    o.rec("loop", "integration_started", round=3, base=o.original, levers=["fast"])
    commit = agents.merge(o.integration()[0], "fast")["commit"]
    o.rec("loop", "integration", round=3, commit=commit, merged=["fast"])
    o.recover_integration()
    assert o.states["fast"]["merged_commit"] == commit and o.states["fast"]["status"] == "merged"
    assert not o.integrate([_win()])["merged"]


def test_integration_confirmation_preserves_escalation_evidence(transaction, monkeypatch):
    o = transaction
    o.spec.integration_confirm_repeats = 2
    o.spec.fidelity.accuracy_n = 200
    o.spec.fidelity.accuracy_accept_small = True
    o.spec.fidelity.accuracy_escalate_n = 1319
    ref = {"accuracy": _gate_score(200), "accuracy_full": _gate_score(1319)}
    o.result = lambda phase: ref if phase == "reference" else _measurement()
    monkeypatch.setattr(steering, "deployed_plan", lambda rid: {})
    o.job = Mock(return_value={"accuracy": _gate_score(1319, 13)})
    o.measurements = iter([{**_measurement(speed), "accuracy": _gate_score(200, losses)}
                           for speed, losses in [(110, 3), (100, 0), (112, 3)]])
    assert o.integrate([_win()])["merged"] == ["fast"]
    v, = o.read("gate")
    assert v["escalated"] and v["accuracy_stage2"]["pass"]
    assert v["confirm_runs"][-1]["accuracy_stage2"]["n"] == 1319
    assert o.job.call_count == 2 and o.baseline()["accuracy"]["n"] == 1319


def _gate_score(n, losses=0, **extra):
    return {"eval": "gsm8k", "n": n, "acc": (n - losses) / n,
            "correct": [0] * losses + [1] * (n - losses), **extra}


@pytest.fixture
def gate_case(tmp_path, monkeypatch):
    o = object.__new__(om.Orchestrator)
    o.rid, o.dir, o.sparse, o.dry = "run", tmp_path, False, False
    o.spec = RunSpec(model="org/m", workload={"conc": [8]}, fidelity={
        "accuracy_n": 200, "accuracy_accept_small": True, "accuracy_escalate_n": 1319})
    o._ledger_lock, o._git_lock = threading.Lock(), threading.Lock()
    records = []

    def append(rid, stream, body):
        assert o._ledger_lock.locked()
        records.append(body)
        return "signed-sha"

    def anchor():
        assert o._ledger_lock.locked()

    monkeypatch.setattr(om.ledger, "append", append)
    monkeypatch.setattr(signing, "key", lambda create=False: b"unit-test")
    monkeypatch.setattr(om.agents, "worktree", lambda *a, **kw: (tmp_path, "branch"))
    monkeypatch.setattr(om.agents, "remove_worktree", lambda path: None)
    monkeypatch.setattr(om.steering, "deployed_plan", lambda rid: {"chunk": 32})
    monkeypatch.setattr(review, "accepted", lambda *a: {})
    o.anchor = SimpleNamespace(note=Mock(), commit=Mock(side_effect=anchor))
    o.guard, o.log, o.set_lever, o.kb_from_gate = Mock(), Mock(), Mock(), Mock()
    o.quality_alert, o.record_points, o.proof_fields = Mock(), Mock(), lambda: {}
    o.kloop = SimpleNamespace(judge=lambda req, res, v: v)
    o.read = lambda stream: records if stream == "gate" else []
    o.lever_states = lambda: {"lever": {"playbook_id": "play"}}
    o.review_candidate = Mock(return_value={"findings": [], "touches_kv_or_graphs": False})
    o.accepted_practical = lambda: None
    ref = {"accuracy": _gate_score(200), "accuracy_full": _gate_score(1319), "oracle_file": "oracle.json"}
    base = {"engine_commit": "base", "tag": "baseline", "points": [
        {"conc": 8, "p90_intvty": 100, "p90_ttft": 1, "valid": True}]}
    o.baseline = lambda: base
    o.result = lambda phase: {"reference": ref, "feasibility": {"resin": {"supported": True}}}.get(phase)
    candidate = {"points": [{**base["points"][0], "p90_intvty": 110}], "fidelity": {"tokens": 9, "kl_k3_mean": 0},
                 "accuracy": _gate_score(200, 3), "code": {"engine": {"commit": "candidate"}}}
    o.engine_job = Mock(return_value=candidate)
    o.job = Mock(return_value={"accuracy": _gate_score(1319, 13)})
    req = {"agent": "a", "lane": "runtime", "lever": "lever", "commit": "candidate", "request": "g"}
    return o, req, candidate, ref, base


@pytest.mark.parametrize("losses,expected", [(13, "confirmed"), (14, "rejected")])
@pytest.mark.parametrize("full_only", [True, False])
def test_gate_two_stage_same_tolerance(gate_case, losses, expected, full_only):
    o, req, cand, ref, _ = gate_case
    if full_only:
        ref["accuracy"] = ref.pop("accuracy_full")
    o.job.return_value = {"accuracy": _gate_score(1319, losses), "points": []}
    v = o.run_gate(req)
    assert v["verdict"] == expected, v["reason"]
    assert signing.verify(v) and v["escalated"] is True and v["playbook_id"] == "play"
    assert v["accuracy_stage1"]["n"] == 200 and v["accuracy_stage1"]["pass"] is False
    assert v["accuracy_stage2"]["n"] == v["accuracy"]["n"] == 1319
    assert v["accuracy_stage2"]["pass"] is (losses == 13)
    assert v["accuracy"]["checks"]["gsm8k"]["allowed_drop"] == .01
    assert v["points"] == cand["points"] and v["perf"]["delta_pct"] == 10
    assert o.result("reference")["accuracy"]["n"] == (1319 if full_only else 200)
    o.job.assert_called_once()
    name, params, tag = o.job.call_args.args
    assert name == "resin" and tag != req["request"] and params["accuracy_only"] is True
    assert params["accuracy_n"] == params["ref_accuracy"]["n"] == 1319
    assert not params["conc"] and params["resin_src"] == str(o.dir) and params["layout"] == {"chunk": 32}


@pytest.mark.parametrize("condition", ["significant", "errors", "perf", "slo", "reliability", "broken", "no_ref",
                                       "no_pairs", "disabled", "pass", "other_eval", "invalid"])
def test_gate_does_not_buy_another_attempt(gate_case, condition):
    o, req, cand, ref, _ = gate_case
    pt = cand["points"][0]
    if condition == "significant":
        cand["accuracy"] = _gate_score(200, 7)  # one-sided p = 1/128
    elif condition == "errors":
        cand["accuracy"]["errors"] = 1
    elif condition == "perf":
        pt["p90_intvty"] = 92
    elif condition == "slo":
        o.spec.slo.p90_ttft = 1.01
        pt["p90_ttft"] = 1.02
    elif condition == "reliability":
        cand["server_failures"] = [{"class": "engine_exited"}]
    elif condition == "broken":
        pt["total_output"] = 0
    elif condition == "no_ref":
        ref.pop("accuracy_full")
    elif condition == "no_pairs":
        cand["accuracy"].pop("correct")
    elif condition == "disabled":
        o.spec.fidelity.accuracy_escalate_n = None
    elif condition == "pass":
        cand["accuracy"] = _gate_score(200, 2)
    elif condition == "other_eval":
        cand["evals"] = [{"eval": "other", "errors": 1}]
    elif condition == "invalid":
        pt["valid"] = False
    v = o.run_gate(req)
    assert v["verdict"] == ("confirmed" if condition == "pass" else "rejected"), v["reason"]
    assert not v.get("escalated") and not o.job.called
    if condition == "significant":
        assert v["accuracy"]["checks"]["gsm8k"]["p_value"] <= .01


@pytest.mark.parametrize("p,expected", [(None, False), (.01, False), (.0099, False), ("0.0101", True)])
def test_gate_escalation_threshold(p, expected):
    check = {"n": 200, "pass": False, "p_value": p}
    assert accuracy.needs_escalation(check, 1319) is expected
    assert accuracy.needs_escalation({**check, "n": "200", "errors": "0"}, 1319) is expected
    assert not accuracy.needs_escalation({**check, "n": "1319"}, 1319)
    assert not accuracy.needs_escalation({**check, "errors": "1"}, 1319)
    assert not accuracy.needs_escalation({**check, "errors": 1}, 1319)
    assert not accuracy.needs_escalation(check, 200)
    assert not accuracy.needs_escalation(check, None)
    assert not accuracy.needs_escalation({**check, "pass": True}, 1319)


@pytest.mark.parametrize("bad", [{"accuracy": _gate_score(200)}, {"error": "lost"},
                                  {"accuracy": _gate_score(1319, errors=1)}])
def test_gate_second_stage_fails_closed(gate_case, bad):
    o, req, *_ = gate_case
    o.job.return_value = bad
    v = o.run_gate(req)
    assert signing.verify(v) and v["escalated"] and v["verdict"] == "rejected"
    assert not v["accuracy_stage2"]["pass"] and not o.review_candidate.called


@pytest.mark.parametrize("result", [
    {"fidelity": {"tokens": 0}}, {"fidelity": {"by_class": {"a": [{"k": float("nan")}]}}},
    {"fidelity": {"practical": {"kl": float("inf")}}}, {"fidelity": {"k": -float("inf")}},
    {"accuracy": {"errors": 1}}, {"evals": [{"errors": 3, "eval": "aux"}]},
    {"points": [{"output_tokens": 0}]}, {"points": [{"total_output": 0, "output_tokens": 3}]},
])
def test_gate_broken_outputs(result):
    assert accuracy.broken_output(result, None)
    assert not accuracy.broken_output({"fidelity": {}, "accuracy": {"errors": 0}}, None)


@pytest.mark.parametrize("failure", [{"accuracy": _gate_score(200, 200, errors=200)}, {"fidelity": {"tokens": 0}}])
def test_gate_template_invalid_not_zero(gate_case, monkeypatch, failure):
    o, _, candidate, *_ = gate_case
    candidate.update(failure)
    o.integration = lambda: (o.dir, "branch")
    o.apply_capabilities = o.reference_at_own_settings = Mock()
    monkeypatch.setattr(om.agents, "head", lambda path: "head")
    res, summary = o.p_engine()
    expected = "transport_errors" if "accuracy" in failure else "broken_output"
    assert res["accuracy"]["valid"] is False and res["accuracy"]["error"] == expected
    assert res["accuracy"]["acc"] is None and "invalid" in summary and "accuracy 0" not in summary


def test_gate_reuse_signs_and_tracks_current_lever(gate_case):
    o, req, cand, *_ = gate_case
    cand["accuracy"] = _gate_score(200)
    first = o.run_gate(req)
    v = o.run_gate({**req, "request": "again", "playbook_id": "next"})
    assert signing.verify(v) and "sign" not in v and v["request"] == "again" and v["playbook_id"] == "next"
    assert all(v[k] == first[k] for k in ("perf", "slo", "reliability", "review", "accuracy"))
    assert o.engine_job.call_count == o.review_candidate.call_count == 1
    assert o.anchor.commit.call_count == o.kb_from_gate.call_count == 2
    assert o.set_lever.call_args.args == ("lever", "confirmed")
    assert o.kb_from_gate.call_args.args[2] == "signed-sha"


@pytest.mark.parametrize("change", ["engine_commit", "tag", "signature"])
def test_gate_rejudges_stale_pass(gate_case, change):
    o, req, cand, _, base = gate_case
    cand["accuracy"] = _gate_score(200)
    first = o.run_gate(req)
    assert first["verdict"] == "confirmed"
    if change == "signature":
        first["mac"] = "invalid"
    else:
        base[change] = "new"
    base["points"][0]["p90_intvty"] = 130
    v = o.run_gate({**req, "request": "new"})
    assert o.engine_job.call_count == 2 and v["verdict"] == "rejected"


@pytest.mark.parametrize("points,hit", [([], False), ([{"conc": 8}], False), ([{"conc": 8, "valid": False}], False),
                                       ([{"conc": 8, "valid": True}] * 2, False), ([{"conc": 4, "valid": True}], False),
                                       ([{"conc": 8, "valid": True}], True)])
def test_gate_disk_reuse_is_exact(gate_case, points, hit):
    o, req, cand, *_ = gate_case
    cand["accuracy"] = _gate_score(200)
    path = o.dir / "jobs" / "g" / "result.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({**cand, "points": points}))
    v = o.run_gate(req)
    assert v["verdict"] != "failed", v["reason"]
    assert o.engine_job.called is not hit


@pytest.mark.parametrize("kind", ["reference", "calibration"])
def test_gate_reuse_identity(gate_case, kind, tmp_path, monkeypatch):
    o, *_ = gate_case
    monkeypatch.delenv("ARC_JOB_MODULE", raising=False)

    def key(**params):
        return reuse.key_sha(reuse.key(kind, o.spec, None, "image", tmp_path, params))

    start = key()
    assert start == key() != key(engine_config={"chunk": 32})
    o.spec.reference = "calibration"
    assert key() != start
    o.spec.reference = "vllm"
    o.spec.setting = "new"
    assert key() != start
    o.spec.setting = None
    monkeypatch.setenv("ARC_JOB_MODULE", "custom.runner")
    assert key() != start
    monkeypatch.delenv("ARC_JOB_MODULE")
    (tmp_path / "arc_engine.json").write_text("{}")
    assert key() != start
    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):
        d.mkdir()
        (d / "weights").write_bytes(b"a")
    o.spec.weights.path = str(a)
    before = key()
    o.spec.weights.path = str(b)
    assert key() != before
    o.spec.weights.path = str(a)
    (a / "weights").write_bytes(b"b")
    assert key() != before


def test_gate_review_fences():
    finding = {"severity": "blocking", "issue": "example } ``` with ```json inside"}
    text = '```json\n{"findings": []}\n```\n```json\n' + json.dumps({"findings": [finding]}) + '\n```'
    assert review.parse(text)["findings"][0]["issue"] == finding["issue"]
    assert not review.parse('```json {"findings": []} junk ```')["ok"]
    assert not review.parse('```json {"findings": []}')["ok"]


def test_gate_nc_acceptance_supersedes_failure(gate_case, monkeypatch):
    o, *_ = gate_case
    gate = signing.sign({"request": "g", "commit": "c", "review": {"touches_kv_or_graphs": True}})
    monkeypatch.setattr(review, "negative_control", lambda *a: {"passed": False})
    assert not review.status(o.rid, gate)["clear"]
    monkeypatch.setattr(review, "accepted", lambda *a: {"NC": {}})
    assert review.status(o.rid, gate)["clear"]


@pytest.mark.parametrize("stdout,skip", [("1 skipped in 1s", True), ("0 passed, 1 skipped", True), ("", True),
                                        ("1 passed, 2 skipped in 1s", False), ("1 xpassed in 1s", True)])
def test_gate_review_requires_stdout_pass(tmp_path, monkeypatch, stdout, skip):
    from arc import sandbox
    monkeypatch.setattr(review, "sandbox_argv", lambda *a: ["pytest"])
    monkeypatch.setattr(sandbox, "_worktree_sandbox_mode", lambda: False)
    monkeypatch.setattr(review.subprocess, "run", lambda *a, **kw: SimpleNamespace(
        stdout=stdout, stderr="warning: 5 passed\nwarning: skipped", returncode=0))
    assert review._sandboxed_pytest(tmp_path, tmp_path, "test", 1)["skipped_only"] is skip


def test_gate_control_locks_worktree_lifetime_edges(gate_case, monkeypatch):
    o, req, *_ = gate_case
    held = []
    o.candidate_base = lambda req: "base"
    monkeypatch.setattr(review, "diff", lambda *args: ("", ["file.py"]))
    monkeypatch.setattr(om.agents, "worktree", lambda *a, **kw: (held.append(o._git_lock.locked()) or o.dir, "b"))
    monkeypatch.setattr(om.agents, "remove_worktree", lambda wt: held.append(o._git_lock.locked()))
    v = o.run_negctl({**req, "test": "test", "plant": "absent.patch"})
    assert not v["passed"] and held == [True, True]


@pytest.mark.parametrize("env,value", [("ARC_OFFLINE", "1"), ("ARC_JOB_MODULE", "custom.runner")])
def test_gate_billing_skipped(monkeypatch, tmp_path, env, value):
    monkeypatch.setattr(spend, "CACHE", tmp_path / "cache")
    monkeypatch.setenv(env, value)
    run = Mock()
    monkeypatch.setattr(spend.subprocess, "run", run)
    assert spend.billing(max_age_s=0)["rows"] == []
    run.assert_not_called()


def test_gate_sizing_does_not_skip_a_passing_tooth():
    # The count of tolerated losses jumps from 9 to 10 at 500, then the rate rises again.
    rate = lambda n: evals.harmless_fail_rate(n, .02, 0)
    target = (rate(500) + rate(510)) / 2
    assert rate(500) < target < rate(510)
    assert evals.min_rows(.02, 0, target=target, cap=510) == 500
    assert evals.min_rows(.02, 0, target=target, cap=499) is None
    assert 400 < evals.min_rows(.02, .05) < 700


def test_gate_launcher_uses_matched_prefix_and_full_rows(gate_case):
    o, *_ = gate_case
    data = {k: list(range(1319)) for k in ("prompt_ids", "ref_correct", "golds", "ref_texts")}
    first = job._gate_gsm(data, o.spec, {})
    assert first["paired"] and not first["accuracy_only"] and first["n"] == 200
    assert all(first[k] == data[k][:200] for k in data)
    params = {"accuracy_n": 1319, "accuracy_only": True}
    second = job._gate_gsm(data, o.spec, params)
    assert second["accuracy_only"] and all(second[k] == data[k] for k in data)
    with pytest.raises(ValueError, match="1319 paired rows"):
        job._gate_gsm(first, o.spec, params)


class TestRankingContracts:
    @pytest.fixture
    def ranking_orch(self, tmp_path, monkeypatch):
        monkeypatch.setattr(rule_engine, "RULES_PATH", tmp_path / "rules.json")
        monkeypatch.setattr(meta_learner, "PLAYBOOKS_PATH", tmp_path / "playbooks.json")
        monkeypatch.setattr(kb, "lever_prior", lambda *a, **kw: (1.0, []))
        monkeypatch.setattr(kb, "applicable", lambda *a, **kw: ([], []))
        monkeypatch.setattr(registry, "covered", lambda *a: None)
        o = object.__new__(Orchestrator)
        o.dir, o.rid, o.round_no = tmp_path, "rank", 2
        o.dry = o.mock_agents = False
        o.spec = SimpleNamespace(model="sample", hardware=SimpleNamespace(gpu="H200", count=1),
                                 lane_enabled=lambda lane: True)
        o.kb_check_chain = lambda: None
        o.capabilities = o.kb_features = o.latest_rows = list
        o.latest_signals = o.kb_scope = o.baseline = dict
        o.workload_regime = lambda: {"prefill_share": 0.4, "decode_share": 0.6, "shares": {"1": 0.1, "8": 0.7}}
        o._workload_text = lambda: "sample"
        o.read = lambda stream: []
        o.result = lambda phase: {}
        o.log = lambda msg: None
        o.records = []
        o.rec = lambda stream, kind, **kw: o.records.append((stream, kind, kw))
        o.states = {}
        o.lever_states = lambda: o.states
        return o

    @staticmethod
    def proposal(phase="step", **kw):
        return {"phase": phase, "lane": "step", "est_gain_pct": 50, "status": "proposed", **kw}

    @staticmethod
    def rows():
        return [
            {"regime": "decode b1", "phase": "step", "total": True, "gap_ms": 2, "measured_ms": 10},
            {"regime": "decode b8", "phase": "step", "total": True, "gap_ms": 60, "measured_ms": 100},
            {"regime": "decode b1", "phase": "attention", "gap_ms": 1, "measured_ms": 3},
            {"regime": "decode b8", "phase": "attention", "gap_ms": 30, "measured_ms": 50},
            {"regime": "prefill 128 tok", "phase": "prefill", "gap_ms": 90, "measured_ms": 100},
        ]

    @pytest.mark.parametrize("phase, expected", [("decode", 12), ("step", 12), ("specdec", 12),
                                                  ("attention", 6), ("prefill", 18), ("traffic", 4)])
    def test_fractional_gap_times_full_workload_share(self, ranking_orch, phase, expected):
        o = ranking_orch
        o.states["target"] = self.proposal(phase)
        item, = o.rank(self.rows())
        assert item["regime"] is None
        assert item["expected_gain_pct"] == pytest.approx(expected)
        assert (item["gap_ms"] is None) == (phase == "traffic")

    def test_explicit_batch_keeps_nearest_point_weight(self, ranking_orch):
        o = ranking_orch
        o.states["local"] = self.proposal("decode", regime="decode b8")
        assert o.rank(self.rows())[0]["expected_gain_pct"] == pytest.approx(50 * 0.6 * 0.3 / 2)

    @pytest.mark.parametrize("attrs, multiplier", [({"source": "architect:live"}, 2),
                                                     ({"valley_followup": True, "base_commit": "a"}, 4),
                                                     ({"review_fix": True, "base_commit": "b"}, 3)])
    def test_priority_not_gain_or_floor(self, ranking_orch, monkeypatch, attrs, multiplier):
        o = ranking_orch
        monkeypatch.setattr(kb, "lever_prior", lambda *a, **kw: (0.3, []))
        o._architect_lane_weights = {"sched": 2}
        o.latest_signals = lambda: {"prefix_hit_rate": 0}
        o.states["lever"] = self.proposal(lane="sched", est_gain_pct=1, **attrs)
        x, = o.rank(self.rows())
        assert x["raw_gain_pct"] == pytest.approx(0.24)
        assert x["expected_gain_pct"] == 0.24
        assert x["score"] == x["priority_score"] == pytest.approx(0.0024 * 1.5 * 2 * 0.3 * multiplier)
        candidates = Decider(o).lever_candidates([{**x, "expected_gain_pct": 0.1},
                                                   {"lever": "legacy", "expected_gain_pct": 1, "kb_prior": 0.3}], {}, [])
        assert [c.high_pct for c in candidates] == pytest.approx([0.24, 1.0])
        assert candidates[0].gain_pct == pytest.approx(0.24 * candidates[0].odds)

    def test_saturated_gap_and_priority_order(self, ranking_orch):
        o = ranking_orch
        o.states.update(graph=self.proposal(est_gain_pct=500),
                        prefix=self.proposal("prefill", est_gain_pct=50, source="architect"))
        first, second = o.rank(self.rows())
        assert first["lever"] == "prefix" and first["expected_gain_pct"] == 18
        assert second["expected_gain_pct"] == 24
        assert first["priority_score"] > second["priority_score"]
        assert all(x["priority_score"] == 0 for x in o.rank([{**r, "gap_ms": 0} for r in self.rows()]))

    def test_semantic_duplicates_at_threshold_and_across_states(self, ranking_orch):
        o = ranking_orch
        words = [f"t{i}" for i in range(20)]
        o.states[" ".join(words)] = {"status": "merged"}
        o.states["-".join(words[:13])] = self.proposal()
        o.states["_".join(words[:12])] = self.proposal()
        o.states["old"] = {"status": "testing", "playbook_id": "pb_a"}
        o.states["different"] = self.proposal(playbook_id=" PB_A ")
        o.states["fuse KV reads"] = self.proposal(est_gain_pct=20)
        o.states["READS, fuse_kv!"] = self.proposal(est_gain_pct=60)
        assert {x["lever"] for x in o.rank(self.rows())} == {"_".join(words[:12]), "READS, fuse_kv!"}

    def test_architect_intake_and_status_inventory(self, ranking_orch, monkeypatch):
        o = ranking_orch
        o.dry = True
        o.integration = lambda: (o.dir, "branch")
        o.states = {f"older {i}": {"status": "merged"} for i in range(20)}
        o.states["Queue KV restore"] = self.proposal(playbook_id="pb_restore")
        o.states["prior miss"] = {"status": "rejected", "playbook_id": "pb_retry"}
        monkeypatch.setattr(architect, "diagnose_full_stack", lambda **kw: {"needs_architect_intervention": True})
        seen = {}

        def plan(**kw):
            seen.update(kw)
            return {"proposals": [{"lever": "queue-restore_KV"}, {"lever": "another", "playbook_id": "pb_restore"},
                                  {"lever": "   New   idea", "playbook_id": "pb_retry", "phase": "specdec"},
                                  {"lever": "idea: new"}, {"lever": "alias", "playbook_id": "pb_retry"}]}

        monkeypatch.setattr(architect, "plan_round", plan)
        assert o.architect_turn()
        added, = [kw for stream, _, kw in o.records if stream == "levers"]
        assert (added["lever"], added["phase"]) == ("New idea", "step")
        prompt = architect._build_architect_prompt({}, [], "", seen["existing_levers"], [])
        assert "Merged levers: older 0," in prompt and "older 19" in prompt
        assert "Open levers: Queue KV restore" in prompt and "Rejected levers: prior miss" in prompt
        phases = json.loads(prompt.split("```json\n")[-1].split("```")[0])["proposals"][0]["phase"]
        assert set(phases.split("|")) == set(accounting.LANE_OF) | {"step"}

    def test_playbook_and_valley_target_accounted_step(self, ranking_orch):
        proposals = architect._deterministic_proposals_from_playbooks({"trigger_codes": ["SPECDEC_BATCH_COLLAPSE"]}, [], set())
        assert proposals[0]["phase"] == "step"
        directive = architect.evaluate_valley_unlock(
            baseline_result={"points": [{"conc": 8, "acceptance_length": 1}]},
            candidate_result={"points": [{"conc": 8, "acceptance_length": 1.5}]},
            judge_verdict={"verdict": "rejected"})
        assert directive["followup"]["phase"] == "step"

    def test_steering_diversity_preview_and_operator_changes(self, ranking_orch, monkeypatch):
        o = ranking_orch
        s = steering.Steering(o)
        order, shown = [], []
        monkeypatch.setattr(steering, "pins", lambda rid: list(order))
        s.supersede = lambda *a: None
        o.states = {f"idea{i}": self.proposal() for i in range(14)}
        o.states.update({"IDEA0!": self.proposal(), "replay": self.proposal(playbook_id="used"),
                         "phase": self.proposal("attention"), "lane": self.proposal("attention", lane="kernels"),
                         "novel": self.proposal("attention", lane="kernels", playbook_id="new")})
        ranked = [{"lever": name, **st} for name, st in o.states.items()]
        o.states["already done"] = {"status": "merged", "playbook_id": "used"}

        def propose(items):
            shown.append(items[0]["content"])
            return [{**items[0], "status": "accepted"}]

        s.propose = propose
        assert [x["lever"] for x in s.propose_levers(1, ranked, 2)] == ["idea0", "novel"]
        assert shown[0]["staff"] == [steering.lever_id(n) for n in ("idea0", "novel")]
        assert "novel" in {x["lever"] for x in shown[0]["levers"]}
        order.extend(["idea3", "idea4"])
        assert [x["lever"] for x in s.propose_levers(2, ranked, 2)] == order
        order.clear()

        def edit(items):
            o.states["novel"]["status"] = "vetoed"
            order.append("idea9")
            return [{**items[0], "status": "edited"}]

        s.propose = edit
        assert [x["lever"] for x in s.propose_levers(3, ranked, 2)] == ["idea9", "lane"]
        names = [x["lever"] for x in s.propose_levers(4, ranked, 30)]
        assert not {"IDEA0!", "replay", "novel"}.intersection(names)

    @pytest.mark.parametrize("key", ["text_config", "language_config"])
    def test_outer_quantization_and_host_exclusion(self, key):
        text = {"num_hidden_layers": 1, "hidden_size": 4096, "intermediate_size": 8192}
        cfg = {key: text, "quantization_config": {"quant_method": "fp8"}}
        flat = accounting._cfg(cfg)
        assert flat == {**text, "quantization_config": cfg["quantization_config"]}
        assert "quantization_config" not in text
        feas = {"weights_gb": 5, "host_gb": 2}
        mb = accounting.model_bytes(feas, cfg)
        assert mb["active_params"] and mb["dense"] == 3e9
        assert accounting.model_bytes(feas, {})["dense"] == 3e9
        # Planner already subtracts the 2 GB lookup table. Do not double-subtract it.
        assert accounting.model_bytes(feas, {**flat, "engram_num_embeddings": [10000000],
                                             "engram_head_dim": 192})["dense"] == 3e9
        hw = {"hbm_tbs": {"value": 1}, "bf16_tflops": {"value": 1}, "fp8_tflops": {"value": 2}}
        step = {"prefill": {"tokens": 1024, "wall_ms": 1}}
        fp8, = accounting.account(step, feas, cfg, "gpu", 1, hw)
        bf16, = accounting.account(step, feas, text, "gpu", 1, hw)
        assert fp8["floor_ms"] == pytest.approx(bf16["floor_ms"] / 2, abs=0.001)
        assert "FP8" in fp8["basis"] and fp8["below_floor"] and not fp8["at_floor"]

    def test_subfloor_measurements_are_not_success(self):
        rows = accounting.account({"regimes": [{"batch": 1, "wall_ms": 0.2,
                                                "kernels": [{"name": "gemm", "us_per_step": 200}]},
                                               {"batch": 2, "wall_ms": 0.98,
                                                "kernels": [{"name": "gemm", "us_per_step": 980}]}]},
                                  {"weights_gb": 1}, {}, "gpu", 1, {"hbm_tbs": {"value": 1}})
        flagged = [r for r in rows if r["below_floor"]]
        assert [r["phase"] for r in flagged] == ["weights (GEMM + MoE)", "step"]
        assert all(not r["at_floor"] and r["gap_ms"] == 0 for r in flagged)
        assert rows[-1]["at_floor"]

    @pytest.mark.parametrize("kernel, category", [("token_decode_kernel", "other"), ("sm90_norm", "elementwise"),
                                                   ("sm100_argmax", "sampling"), ("sm100_gemm", "gemm"),
                                                   ("paged_kv_decode_kernel", "attention")])
    def test_kernel_classification(self, kernel, category):
        assert accounting.category(kernel) == category

    def test_live_delta_fallback_and_missing_evictions(self, ranking_orch, monkeypatch):
        o = ranking_orch
        delta = {"forward_passes": {"prefill_none": 3, "prefill_cuda_graph": 1}}
        o.baseline = lambda: {"signals": {"server_stats_delta": delta}}
        sig = sol_watch.extract_engine_signals(live_metrics=o._latest_live_metrics())
        assert sig["prefill_graph_coverage"] == 0.25 and sig["evictions"] is None
        live = {"families": {"resin:prefix_cache_evictions_total": 0}}
        (o.dir / "live.json").write_text(json.dumps(live))
        assert sol_watch.extract_engine_signals(live_metrics=o._latest_live_metrics())["evictions"] == 0
        monkeypatch.setattr(sol_watch, "_compute_roofline_bounds", lambda *a, **kw: {"usd_per_gpu_h": 1})
        for count, triggered in [(None, False), (0, True)]:
            evaluation = sol_watch.evaluate_sol_window({"evictions": count}, model_id="sample",
                                                       thresholds={"max_evictions_per_window": 0})
            assert ("CACHE_REGIME_MISMATCH" in evaluation["trigger_codes"]) is triggered

    @pytest.mark.parametrize("delta, blocked, repair, learned", [(-3, [], False, True), (-2.99, [], False, False),
                                                                 (None, [], False, False), (8, [], False, False),
                                                                 (-9, ["accuracy"], False, False), (-9, [], True, False)])
    def test_gate_and_playbook_share_loss_criteria(self, ranking_orch, monkeypatch, delta, blocked, repair, learned):
        o = ranking_orch
        findings, outcomes = [], []
        o.kb_write = findings.append
        o.states["candidate"] = {"review_fix": repair}
        monkeypatch.setattr(meta_learner, "record_playbook_outcome", lambda pid, **kw: outcomes.append(kw))
        req = {"lever": "candidate", "agent": "a", "commit": "c", "request": "r"}
        v = {**req, "verdict": "rejected", "blocked": blocked, "perf": {"delta_pct": delta}, "playbook_id": "p"}
        o.kb_from_gate(req, v, "sha")
        assert o.meta_turn([v], {"merged": []}) is not None
        assert len(findings) == len(outcomes) == int(learned)
        if learned:
            assert findings[0].effect["delta_pct"] == -3 and not outcomes[0]["confirmed"]

    def test_review_repair_never_supersedes_confirmation(self, ranking_orch):
        o = ranking_orch
        findings = []
        o.kb_write = findings.append
        req = {"lever": "candidate", "agent": "a", "commit": "c", "request": "r"}
        o.kb_from_gate(req, {"verdict": "confirmed", "perf": {"delta_pct": 10}}, "sha")
        o.states["candidate"] = {"review_fix": True}
        o.kb_from_gate({**req, "request": "repair"}, {"verdict": "neutral"}, "sha2")
        assert [f.effect["verdict"] for f in findings] == ["confirmed"]

    def test_playbooks_only_learn_from_accepted_merges(self, ranking_orch):
        o = ranking_orch
        wins = [{"verdict": "confirmed", "lever": name, "perf": {"delta_pct": 7}, "commit": name}
                for name in ("merged", "held")]
        for integ in (None, {"merged": []}, {"merged": ["merged"], "verdict": "rejected"},
                      {"merged": ["merged"], "accepted": False}, {"merged": ["merged"], "blocked": ["quality"]}):
            assert not o.meta_turn(wins, integ)["promoted_playbooks"]
        o.mock_agents = True
        assert o.meta_turn(wins, {"merged": ["merged"]}) is None
        assert not meta_learner.PLAYBOOKS_PATH.exists()
        o.mock_agents = False
        report = o.meta_turn(wins, {"merged": ["merged"], "verdict": "confirmed"})
        assert len(report["promoted_playbooks"]) == 1
        books = meta_learner.load_playbooks()["playbooks"]
        assert [b["pattern"] for b in books if b.get("origin") == "autonomous_discovery"] == ["merged"]

    def test_no_evaluator_fails_closed_and_does_not_claim_success(self, ranking_orch, monkeypatch):
        monkeypatch.setattr(rule_engine.kb_store, "load", lambda **kw: [])
        for key in ("unknown", "architect_plateau_rounds"):
            gate = rule_engine.replay_regression_gate(key, 1)
            assert gate["passed"] is False and gate["reason"] == "no_evaluator"
        assert rule_engine.replay_regression_gate("min_prefill_chunk_floor", 4096)["passed"]
        ranking_orch._last_diagnosis = {"plateau_rounds": 3}
        rep = ranking_orch.meta_turn([])
        assert not rep["rule_updates"][0]["accepted"]
        assert rep["actions"][0]["kind"] != "rule_tightened"
        assert rule_engine.get_rule("architect_plateau_rounds") == 2


def _tuning_search(measure, budget=100, values=(0, 1), repeats=3):
    knob = cs.Knob("x", values, 0, False, "restart", "")
    return cs.Search([knob], {"x": 0}, measure, lambda prev, cfg, dur: dur, budget,
                     {**cs.DEFAULTS, "rung0_s": 1, "repeats": repeats})


@pytest.mark.parametrize("candidate,passes", [(0.44, True), (0.46, False)])
def test_tuning_uses_all_incumbent_repeats_and_absolute_floor(candidate, passes):
    def measure(cfg, dur, rep):
        # At both screening and confirmation the mean is 0.30. Neither the first sample nor 10% suffices.
        if not cfg["x"]:
            return {"score": 100, "ttft": [0.1, 0.3, 0.5][rep % 3]}
        return {"score": 120, "ttft": candidate}

    result = _tuning_search(measure).run()
    assert bool(result["winner"]) is passes
    if passes:
        assert len([p for p in result["points"] if p["rung"] == "confirm"]) == 6


def test_tuning_confirmation_rejects_regression_against_mean_not_first_sample():
    def measure(cfg, dur, rep):
        if not cfg["x"]:
            return {"score": 100, "ttft": [0.4, 0.4, 0.4, 0.6, 0.15, 0.15][rep]}
        return {"score": 110, "ttft": 0.5}

    result = _tuning_search(measure).run()
    assert result["winner"] is None and result["points"][-1]["rung"] == "confirm"


def test_tuning_later_rung_cannot_resurrect_failed_or_slow_candidates():
    def measure(cfg, dur, rep):
        if dur > 1 and cfg["x"]:
            if cfg["x"] == 3:
                return {"error": "failed"}
            return {"score": 200, "ttft": 3}
        return {"score": 100 + cfg["x"] * 10, "ttft": 1}

    result = _tuning_search(measure, values=(0, 1, 2, 3)).run()
    assert result["winner"] is result["speed_only"] is None
    assert [p["cfg"]["x"] for p in result["points"] if p["rung"] == 1] == [0, 3, 2]
    assert not any(p["rung"] == "confirm" for p in result["points"])


def test_tuning_failed_speed_config_cannot_return_via_fallback_or_pruning():
    knobs = [cs.Knob(k, (0, 1), 0, k == "n", "restart", "") for k in ("x", "n")]
    def measure(cfg, dur, rep):
        if cfg == {"x": 1, "n": 0} and dur > 1:
            assert rep == 1, "retried failed configuration"
            return {"error": "failed on rung two"}
        return {"score": 100 + 20 * cfg["x"] + 10 * cfg["n"]}

    result = cs.Search(knobs, {"x": 0, "n": 0}, measure, lambda *args: 1, 100,
                       {**cs.DEFAULTS, "rung0_s": 1}).run()
    assert any(p["error"] for p in result["points"])
    assert result["speed_only"] is None and result["winner"] is None


def test_tuning_reserves_only_affordable_confirmation_without_skipping_repeats():
    def measure(cfg, dur, rep):
        return {"score": 100 + 10 * cfg["x"], "ttft": 1}

    assert _tuning_search(measure, budget=9).run()["points"] == []
    result = _tuning_search(measure, budget=12, values=(0, 1, 2, 3)).run()
    assert result["winner"]["cfg"] == {"x": 3} and result["spent_usd"] == 12
    assert [p["duration_s"] for p in result["points"] if p["rung"] == "confirm"] == [1] * 6
    partial = _tuning_search(lambda c, d, r: {"error": "lost"} if c["x"] and r == 2 else measure(c, d, r))
    assert partial.run()["winner"] is None


def test_tuning_prune_requires_two_samples_and_keeps_last_fully_measured_subset():
    def measure(cfg, dur, rep):
        return {"score": 90 if cfg["a"] == 0 and rep == 0 else 120}

    inc = dict.fromkeys("abc", 0)
    win = dict.fromkeys("abc", 1)
    search = cs.Search([], inc, measure, lambda *args: 1, 4, cs.DEFAULTS)
    kept, samples = search.prune(win, [{"score": 120}] * 3, 1, 1, 3)
    assert kept == {"a": 0, "b": 1, "c": 1}
    assert len(samples) == 3 and len(search.points) == 4 and "budget" in search.stop
    assert all(p["cfg"] == kept for p in samples)


def _tuning_driver(monkeypatch, **attrs):
    def view(cfg):
        mapping = {"max_batch_size": "max_batch", "prefill_chunk_size": "chunk", "gpu_memory_utilization": "gmu",
                   "max_seq_len": "context"}
        return {name: cfg[k] for k, name in mapping.items() if k in cfg}

    module = SimpleNamespace(upstream_knob_view=view, **attrs)
    monkeypatch.setitem(sys.modules, "test_tuning_driver", module)
    monkeypatch.setenv("ARC_JOB_MODULE", "test_tuning_driver")
    return module


def _tuning_orch(tmp_path):
    streams = {}

    def rec(stream, kind, **fields):
        streams.setdefault(stream, []).append({"kind": kind, **fields})
        return "sha"

    return SimpleNamespace(rid="run", dir=tmp_path, rec=rec, read=lambda stream: streams.get(stream, []),
                           integration=lambda: (tmp_path, "branch"), round_no=1, sparse=True, _git_lock=threading.Lock())


@pytest.mark.parametrize("verdict", ["confirmed", "neutral"])
def test_tuning_adopts_only_confirmed_canonical_deltas(tmp_path, monkeypatch, verdict):
    canonicalize = Mock(side_effect=lambda cfg: {"max_batch_size": cfg["max_batch"]})
    _tuning_driver(monkeypatch, canonicalize_engine_config=canonicalize)
    o = _tuning_orch(tmp_path)
    path = tmp_path / "arc_engine.json"
    original = {"max_batch_size": 16, "other": 5, "env": {"KEEP": "yes"}}
    path.write_text(json.dumps(original))
    knobs = [k for k in cs.KNOBS if k.name in ("max_batch", "chunk", "gmu", "ARC_ROUTER_MODE")]
    inc = cs.incumbent(knobs, {"max_batch": 64, "prefill_chunk_size": 1024}, original)
    assert inc["max_batch"] == 16 and inc["chunk"] == 1024
    pick = {"cfg": {**inc, "max_batch": 32, "ARC_ROUTER_MODE": "fp32"}, "gain_pct": 5}
    git = Mock()
    monkeypatch.setattr(om, "subprocess", SimpleNamespace(run=git))
    monkeypatch.setattr(agents, "head", lambda tree: "new")
    o.engine_job = Mock(return_value={"engine_config": {"max_batch_size": 32}})
    o.judge = Mock(return_value={"verdict": verdict, "reason": "tested", "perf": {"delta_pct": 2}})
    o.quality_alert, o.record_points, o.account = Mock(), Mock(), Mock()
    result = om.Orchestrator.adopt_config(o, "first", knobs, inc, pick, "tag")
    assert json.loads(path.read_text()) == {**original, "max_batch_size": 32,
                                            "env": {"KEEP": "yes", "ARC_ROUTER_MODE": "fp32"}}
    canonicalize.assert_called_once_with({"max_batch": 32})
    assert bool(result) == bool(o.read("loop")) == (verdict == "confirmed")
    assert any("revert" in call.args[0] for call in git.call_args_list) == (verdict == "neutral")
    if result:
        assert o.read("loop")[0]["settings"] == {"max_batch": 32, "ARC_ROUTER_MODE": "fp32"}


@pytest.mark.parametrize("crash", [False, True])
def test_tuning_one_bounded_gpu_session_accounted_even_on_failure(tmp_path, monkeypatch, crash):
    o = _tuning_orch(tmp_path)
    o.spec = SimpleNamespace(lanes=SimpleNamespace(enabled=lambda lane: False), budget_usd=20,
                             hardware=SimpleNamespace(count=2), workload=SimpleNamespace(conc=[1]), model_dump=dict)
    o.dry, o.price_h, o.current = False, 60, "loop"
    o.result, o.baseline = lambda phase: {}, lambda: {"engine_config": {"max_batch_size": 16}}
    o.spent, o.elapsed_h, o.timeline_h = lambda: 0, lambda: 0, lambda: 1
    o.check, o.wait_while_held, o.waiting, o.stop_requested, o.lane_priority = (Mock() for _ in range(5))
    o.run_class, o.kb_from_tune = lambda: "run", Mock()
    monkeypatch.setattr(om.steering, "deployed_plan", lambda rid: {})
    monkeypatch.setattr(cs, "settings", lambda: {**cs.DEFAULTS, "budget_frac": 0.5, "rung0_s": 60, "restart_s": 0,
                                                  "off": ["gmu", "enable_overlap"], "values": {"max_batch": [16, 32]}})
    lease = Mock(return_value=contextlib.nullcontext())
    monkeypatch.setattr(om, "low_priority_lease", lease)

    def measure(conf, env, conc, dur, rep):
        if crash and rep == 1:
            raise RuntimeError("session lost")
        return {"minutes": 1, "points": [{"p90_intvty": 100, "p90_ttft": 0.2}]}

    session = Mock(return_value=contextlib.nullcontext(measure))
    _tuning_driver(monkeypatch, tune_session=session)
    if crash:
        with pytest.raises(RuntimeError, match="session lost"):
            om.Orchestrator.tune(o, "first")
    else:
        assert om.Orchestrator.tune(o, "first")["incumbent"] == {"max_batch": 16}
    start, done = o.read("jobs")
    assert [start["kind"], done["kind"]] == ["job_start", "job_done"]
    assert start["job"] == done["job"] == "tune_session" and start["tag"] == done["tag"]
    assert start["gpu"] and start["max_s"] == lease.call_args.kwargs["max_s"] == 600
    assert lease.call_count == session.call_count == 1
    assert session.call_args.args[-1]["max_s"] == 600
    assert done["cost_usd"] == done["minutes"] == (1 if crash else 4)
    assert bool(done["error"]) == crash


def test_tuning_profile_worker_returns_metadata_without_ledger_write(tmp_path, monkeypatch):
    from infra.launcher import job

    monkeypatch.setattr(om.ledger, "ROOT", tmp_path)
    monkeypatch.setattr(om.ledger, "append", lambda *a, **kw: pytest.fail("worker wrote to ledger"))
    scenarios = [{"id": "D4"}, {"id": "D5"}]
    records = [{"scenario": scenarios[0], "windows": []}, {"scenario": scenarios[1], "error": "missing"}]
    monkeypatch.setattr(job, "profile_scenarios", lambda p: (scenarios, ("D4", "D5"), ()))
    monkeypatch.setattr(job, "job_resin", lambda *args: {"app_id": "a", "profile_phase": {"records": records}})
    monkeypatch.setattr(job, "_profile_limits", lambda *args: [])
    result = job.job_profile("run", None, {"tag": "p", "job": "A"})
    assert result["app_id"] == "a"
    assert [(r["scenario"], r["error"]) for r in result["scenario_records"]] == [("D4", None), ("D5", "missing")]
    for r in result["scenario_records"]:
        assert json.loads((tmp_path / r["file"]).read_text())["scenario"]["id"] == r["scenario"]
        assert r["measured"] and r["file"].endswith(f"/{r['scenario']}.json")


def test_tuning_profile_anchors_returned_scenarios_only_once(tmp_path, monkeypatch):
    o = _tuning_orch(tmp_path)
    o._ledger_lock = threading.Lock()
    o.anchor = Mock()
    o.rec = om.Orchestrator.rec.__get__(o)
    o.spec = SimpleNamespace(workload=SimpleNamespace(kind="plain"))
    events = []
    monkeypatch.setattr(om.ledger, "append", lambda rid, stream, row: events.append((stream, row)))
    o.job = Mock(return_value={"app_id": "a", "records": ["job_result.json", "D4.json", "tool_outputs.json"],
                               "scenario_records": [{"kind": "profile_scenario", "scenario": "D4", "tag": "ignored",
                                                     "file": "D4.json", "error": "partial", "measured": "timing"}]})
    plan = {"context": 16, "max_batch": 1, "setting": {}, "loads": [], "job_scenarios": {"A": ["D4"]}}
    row = om.Orchestrator._profile_job(o, plan, {"tag": "p", "job": "A"})
    assert row["records"] == ["D4.json"]
    assert [r["kind"] for _, r in events] == ["profile_job_planned", "profile_scenario", "profile_job_done"]
    assert events[1] == ("profile", {"kind": "profile_scenario", "tag": "p", "scenario": "D4", "file": "D4.json",
                                     "error": "partial", "measured": "timing", "app_id": "a"})
    assert [c.args for c in o.anchor.note.call_args_list] == [("profile",)] * 3


def _tuning_window(k, step, loss):
    return {"k": k, "step_ms": [step], "recorded": {"ranks": [{"rank": 0, "kernels": 2, "gap_ms": loss,
                                                               "idle_split": {"before_launch_ms_per_step": loss}}]}}


def _tuning_profile(off, windows):
    return {"scenario": {"id": "D4@b2@off" if off else "D4@b2", "variant": "off" if off else None,
                         "kind": "decode", "batch": 2, "prompt_tokens": 32}, "windows": windows}


def _tuning_site():
    return {"scenario": "D4", "kind": "H1", "step_ms": 10, "lost_ms": 4, "window": 15, "window_index": 1,
            "batch": 2, "prompt_tokens": 32, "tag": "base"}


@pytest.mark.parametrize("mode", ["gone", "missing", "crash", "error"])
def test_tuning_site_gate_uses_matching_raw_window_and_always_cleans(tmp_path, monkeypatch, mode):
    o = _tuning_orch(tmp_path)
    o.spec = SimpleNamespace(overhead_loop=SimpleNamespace(profile_job={}))
    removed = []

    def checkout(rid, tag, commit, sparse):
        assert o._git_lock.locked()
        return tmp_path / tag, "branch"

    def remove(tree):
        assert o._git_lock.locked()
        removed.append(tree.name)

    def job(*args):
        assert not o._git_lock.locked()
        if mode == "crash":
            raise RuntimeError("profile failed")
        return {"error": "failed"} if mode == "error" else {}

    o.job = job
    monkeypatch.setattr(agents, "worktree", checkout)
    monkeypatch.setattr(agents, "remove_worktree", remove)
    on = [_tuning_window(0, 12, 5)] + ([] if mode == "missing" else [_tuning_window(1, 6, 0)])
    records = [_tuning_profile(False, on), _tuning_profile(True, [_tuning_window(5, 11, 1), _tuning_window(6, 10, 4)])]
    monkeypatch.setattr(ol, "load", lambda path: records)
    loop = ol.OverheadLoop(o)
    args = ({"lever": "L", "commit": "abc"}, {"site": _tuning_site(), "flag": "FLAG"})
    if mode == "crash":
        with pytest.raises(RuntimeError, match="profile failed"):
            loop.measure(*args)
    else:
        gate = loop.measure(*args)
        assert gate["pass"] == (mode == "gone")
        if gate["pass"]:
            assert gate["lost_after_ms"] == 0 and gate["step_after_ms"] == 6 and gate["lost_before_ms"] == 4
    assert removed == ["oloop-gate-1"]


def test_tuning_secondary_kinds_and_windows_are_not_interchangeable():
    before = _tuning_site()
    after = {**before, "step_ms": 6, "lost_ms": 0}
    other = {**before, "kind": "H2", "lost_ms": 2}
    assert not ol.verdict(before, {**after, "window": 9}, [], [], 0.5)["pass"]
    assert not ol.verdict(before, after, [], [other], 0.5)["pass"]
    assert ol.verdict(before, after, [other], [], 0.5)["pass"]
    peers = [other, {**other, "window": 7, "lost_ms": 0.1}]
    assert ol.verdict(before, after, peers, peers[::-1], 0.5)["pass"]
    assert not ol.verdict(before, after, peers, [{**other, "window": 7}], 0.5)["pass"]


@pytest.mark.parametrize("mode", ["gone", "failed", "other", "missing", "residual"])
def test_tuning_close_only_credits_new_matching_remeasurement(tmp_path, monkeypatch, mode):
    o = _tuning_orch(tmp_path)
    o.spec = SimpleNamespace(overhead_loop=SimpleNamespace(profile_job={"steps": 10}))
    o.lever_states = lambda: {"L": {"status": "merged"}}
    o.job = Mock(return_value={"error": "failed"} if mode == "failed" else {})
    o.rec("oloop", "gate", lever="L", site=_tuning_site(), lost_after_ms=0, **{"pass": True})
    loop = ol.OverheadLoop(o)
    loop.close([])
    assert not loop.recs("gap_closed")
    rec = _tuning_profile(False, [_tuning_window(0, 10, 4), _tuning_window(1, 6, 3 if mode == "residual" else 0)])
    if mode == "other":
        rec["scenario"]["id"] = "D3"
    if mode == "missing":
        rec["windows"].pop()
    monkeypatch.setattr(ol, "load", lambda path: [rec])
    assert loop.remeasure([]) == 1
    loop.close([])
    loop.close([])
    closed = loop.recs("gap_closed")
    assert len(closed) == int(mode == "gone")
    if closed:
        assert closed[0]["lost_now_ms"] == 0 and closed[0]["step_now_ms"] == 6


def test_tuning_close_handles_legacy_remeasure_without_matching_site(tmp_path):
    o = _tuning_orch(tmp_path)
    o.lever_states = lambda: {"L": {"status": "merged"}}
    o.rec("oloop", "gate", lever="L", site=_tuning_site(), **{"pass": True})
    loop = ol.OverheadLoop(o)
    other = {**_tuning_site(), "kind": "H2", "tag": "oloop-after-1", "scenario": "D4@b2", "step_ms": 7}
    loop.close([{**other, "scenario": "D3@b2"}, {**other, "window_index": 0}])
    assert not loop.recs("gap_closed")
    o.rec("oloop", "remeasure_result", scenario="D4", tag=other["tag"], levers=["L"], lost_ms=0)
    loop.close([other])
    closed, = loop.recs("gap_closed")
    assert closed["lost_now_ms"] == 0 and closed["step_now_ms"] == 7


def test_tuning_collective_wait_is_not_host_gap():
    site = {**_tuning_site(), "kind": "H7", "kind_of_step": "decode", "regime": "decode/2/32",
            "seconds_lost_per_hour": 300, "evidence": {}}
    tasks = ol.proposals([site], 1, 1)
    assert tasks and {t["phase"] for t in tasks} == {"collectives"}


def test_tuning_release_follows_confirmed_baselines_and_signed_integration_order(monkeypatch):
    monkeypatch.setattr(release.signing, "verify", lambda g: g.get("signed"))
    tune = {"kind": "config_baseline", "commit": "tuned", "verdict": "confirmed", "result": {"engine_config": {"x": 1}}}
    streams = {"loop": [tune]}
    read = lambda stream: streams.get(stream, [])
    assert release.gated_engine(read)["commit"] == "tuned"
    assert release.measured_config(read, "tuned") == {"x": 1}
    streams["gate"] = [{"kind": "gate_verdict", "commit": "integrated", "lane": "integration", "signed": True,
                        "verdict": "confirmed", "merged": ["lever"]}]
    streams["loop"].append({"kind": "integration", "commit": "integrated"})
    assert release.gated_engine(read)["commit"] == "integrated"
    streams["loop"].append({**tune, "commit": "retuned"})
    assert release.gated_engine(read)["commit"] == "retuned"
    streams["loop"][-1]["verdict"] = "neutral"
    assert release.gated_engine(read)["commit"] == "integrated"
    streams["gate"][0]["signed"] = False
    assert release.gated_engine(read)["commit"] == "tuned"


def test_tuning_release_flags_missing_worker_fields_without_hook(monkeypatch):
    monkeypatch.delenv("ARC_JOB_MODULE", raising=False)
    monkeypatch.setattr(release, "_git", lambda *args, **kwargs: "{}" if args[0] == "show" else "tree")
    row = {"kind": "config_baseline", "commit": "tuned", "verdict": "confirmed",
           "result": {"engine_config": {"max_batch_size": 4, "context": 128}}}
    spec = SimpleNamespace(model="m", revision="r", hardware=SimpleNamespace(gpu="g", count=1), dry_run=False)
    result = release.build("r", spec, lambda stream: [row] if stream == "loop" else [], launcher_commit="launcher")
    assert not result["deployable"] and "max_batch" in result["why"] and "serve_app" in result["why"]
    row["result"]["engine_config"].update(max_batch=4, chunk=64, gmu=0.9)
    result = release.build("r", spec, lambda stream: [row] if stream == "loop" else [], launcher_commit="launcher")
    assert result["deployable"] and result["measured_config"] == row["result"]["engine_config"]


@pytest.mark.parametrize("head_tree", ["equal", "different", None])
def test_tuning_release_compares_trees_and_translates_serving_settings(monkeypatch, head_tree):
    _tuning_driver(monkeypatch)
    native = {"max_batch_size": 8, "prefill_chunk_size": 512, "max_seq_len": 1024, "gpu_memory_utilization": 0.9,
              "env": {"X": "1"}}
    tune = {"kind": "config_baseline", "commit": "accepted", "verdict": "confirmed", "result": {"engine_config": native}}
    spec = SimpleNamespace(model="m", revision="r", hardware=SimpleNamespace(gpu="g", count=1), dry_run=False)

    def git(*args, **kwargs):
        if args[0] == "show":
            assert args[1] == "accepted:arc_engine.json"
            return json.dumps(native)
        return {"refs/heads/run/r/integration": "revert" if head_tree else None,
                "accepted^{tree}": "equal", "revert^{tree}": head_tree}.get(args[-1])

    monkeypatch.setattr(release, "_git", git)
    rel = release.build("r", spec, lambda stream: [tune] if stream == "loop" else [], launcher_commit="launcher")
    if head_tree == "different":
        assert not rel["deployable"] and "diverges" in rel["why"] and rel["integration_tree_match"] is False
        return
    assert rel["deployable"] and rel["engine_commit"] == "accepted" and rel["engine_settings"] == native
    assert rel["measured_config"]["max_batch"] == 8 and rel["measured_config"]["context"] == 1024
    assert rel["measured_config"]["env"] == {"X": "1"} and "context" not in native
    assert rel["integration_tree_match"] is (True if head_tree else None)
    assert bool(rel.get("integration_warning")) == (head_tree is None)


def test_verified_abort_keeps_the_original_base_eligible(transaction):
    o = transaction
    repo = o.integration()[0]
    o.rec("gate", "gate_verdict", **_win())
    o.states["fast"] = {"status": "confirmed"}
    o.measurements = iter(())  # interrupt after the merge, before its gate can finish
    with pytest.raises(StopIteration):
        o.integrate([_win()])
    assert agents.head(repo) != o.original and agents.tree(repo) == agents.tree(repo, o.original)
    assert [g["lever"] for g in o.cleared()] == ["fast"]
    agents.merge(repo, "second")
    assert not o.cleared()


def test_same_commit_rejected_after_prior_pass_is_not_reused(gate_case):
    o, req, cand, *_ = gate_case
    cand["accuracy"] = _gate_score(200)
    o.run_gate(req)
    o.signed_record("gate", "gate_verdict", **{**req, "request": "superseded"}, baseline_commit="base",
                    baseline_tag="baseline", verdict="rejected")
    cand["points"][0]["valid"] = False
    assert o.run_gate({**req, "request": "third"})["verdict"] == "rejected"
    assert o.engine_job.call_count == 2

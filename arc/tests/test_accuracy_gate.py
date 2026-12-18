"""The merge gate's accuracy check (arc/accuracy.py, Orchestrator.judge): the user's accuracy_tol is honoured, and every
eval in spec.fidelity.evals is gated against the reference; on CPU, no run needed."""
from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from arc.accuracy import accuracy_check
from arc.orchestrator import Orchestrator
from arc.spec import RunSpec
from infra.launcher import evals as E


def _judge(ref_acc: float, cand_acc: float, n: int = 200, tol: float = 0.02) -> dict:
    """judge() on one candidate against a reference accuracy, with nothing else in the way (fidelity passes, no
    accepted engine yet, no performance points)."""
    o = Orchestrator.__new__(Orchestrator)
    o.spec = RunSpec.model_validate({"model": "org/model", "dry_run": True, "fidelity": {"accuracy_tol": tol}})
    ref = {"accuracy": {"eval": "gsm8k", "acc": ref_acc, "n": n}}
    o.result = lambda phase: ref if phase == "reference" else None
    o.baseline = lambda: {}
    o.accepted_practical = lambda: None
    return o.judge({"fidelity": {"kl_k3_mean": 1e-7}, "accuracy": {"eval": "gsm8k", "acc": cand_acc, "n": n}})


def test_a_drop_past_the_tolerance_is_rejected():
    v = _judge(0.90, 0.87, tol=0.02)
    assert v["accuracy"]["pass"] is False and v["verdict"] == "rejected"
    assert "3.00 points below the reference's 0.9" in v["reason"] and "at most 2 points below passes" in v["reason"]


def test_the_scores_are_compared_as_measured_no_statistical_band_decides():
    # the reference's own 95% CI at 200 questions is +/- 4.2 points: the owner's rule does not use it, either way
    assert _judge(0.90, 0.85, tol=0.10)["accuracy"]["pass"] is True  # a looser tolerance is the user's to set
    assert _judge(0.90, 0.89, tol=0.005)["accuracy"]["pass"] is False  # inside the CI, and still past the tolerance


def test_the_verdict_says_how_far_the_score_is_and_higher_has_no_limit():
    assert "1.00 points below" in _judge(0.90, 0.89, tol=0.02)["accuracy"]["why"]
    v = _judge(0.90, 0.97, tol=0.005)
    assert v["accuracy"]["pass"] is True and "7.00 points above" in v["accuracy"]["why"]


# ---- the owner's quality rule (docs/fidelity_gate.md) ---------------------------------------------------------------
def _quality(cand: dict, ref: dict | None, fidelity: dict | None = None) -> dict:
    """judge() under the default spec: a candidate 10% faster than the baseline, with these results."""
    o = Orchestrator.__new__(Orchestrator)
    o.spec = RunSpec.model_validate({"model": "org/model", "fidelity": fidelity or {}})
    o.result = lambda phase: ref if phase == "reference" else None
    o.baseline = lambda: {"points": [{"conc": 8, "p90_intvty": 100.0, "p90_ttft": 1.0}]}
    o.accepted_practical = lambda: None
    return o.judge({"points": [{"conc": 8, "p90_intvty": 110.0, "p90_ttft": 1.0}], **cand})


REF = {"accuracy": {"eval": "gsm8k", "n": 1319, "acc": round(1253 / 1319, 4)}}


def _cand(correct: int, kl: float = 1e-7, **more) -> dict:
    return {"fidelity": {"kl_k3_mean": kl}, "accuracy": {"eval": "gsm8k", "n": 1319, "acc": round(correct / 1319, 4),
                                                        **more}}


def test_the_default_is_one_point_on_the_full_gsm8k_split():
    """The owner, 2026-12-04 01:54: "let's loosen the error to -1%" (half a point before)."""
    f = RunSpec(model="org/m").fidelity
    assert f.accuracy_tol == 0.01 and f.gsm8k_n() == 1319
    assert RunSpec.model_validate({"model": "org/m", "fidelity": {"accuracy_n": 200}}).fidelity.gsm8k_n() == 1319


def test_kl_over_the_threshold_with_the_score_inside_one_point_passes_with_an_alert():
    v = _quality(_cand(1253 - 6, kl=0.5), REF)  # 6 of 1,319 fewer: 0.45 points
    assert v["verdict"] == "confirmed" and v["accuracy"]["pass"]
    assert v["fidelity"]["pass"] is False and v["fidelity"]["rejects"] is False
    assert v["alerts"] and "KL k3 5.00e-01 is above 1e-05" in v["alerts"][0] and "ALERT" in v["reason"]
    assert _quality(_cand(1253 - 6), REF)["alerts"] == []  # KL inside its threshold: no alert


def test_a_score_more_than_one_point_lower_fails():
    v = _quality(_cand(1253 - 14), REF)  # 1.06 points
    assert v["verdict"] == "rejected" and "1.07 points below" in v["reason"]
    assert _quality(_cand(1253 - 13), REF)["verdict"] == "confirmed"  # 0.99 points
    assert _quality(_cand(1253 - 8), REF)["verdict"] == "confirmed"  # 0.61 points: rejected under the half-point rule


@pytest.mark.parametrize("ref", [None, {}, {"accuracy": {"eval": "gsm8k", "n": 0, "acc": None}},
                                 {"accuracy": {"eval": "gsm8k", "n": 1319, "acc": float("nan")}}])
def test_a_reference_without_a_benchmark_score_cannot_pass_and_says_so(ref):
    v = _quality(_cand(1319), ref)
    assert v["verdict"] == "rejected" and "cannot pass: the reference has no score" in v["reason"]


def test_a_run_that_requires_no_benchmark_cannot_pass():
    v = _quality(_cand(1319), REF, {"accuracy_eval": "none"})
    assert v["verdict"] == "rejected" and "cannot pass: this run requires no benchmark" in v["reason"]


def test_scores_on_different_questions_are_not_compared():
    v = _quality({"fidelity": {"kl_k3_mean": 1e-7}, "accuracy": {"eval": "gsm8k", "n": 200, "acc": 1.0}}, REF)
    assert v["verdict"] == "rejected" and "not the same questions" in v["reason"]


@pytest.mark.parametrize("cand, said", [
    ({**_cand(1253), "fidelity": {"kl_k3_mean": 1e-7, "nan_positions": 3}}, "NaN logprobs at 3 positions"),
    ({**_cand(1253), "fidelity": {"kl_k3_mean": float("nan"), "tokens": 9}}, "NaN in the fidelity numbers (kl_k3_mean)"),
    (_cand(1253, empty=2), "gsm8k: 2 empty answers (the reference has 0)"),
    (_cand(0, no_answer=1319), "the engine answered none of the 1,319 questions"),
    (_cand(0, empty=1319), "the engine answered none of the 1,319 questions"),
    ({**_cand(1253), "leak_probe": {"pass": False, "why": "position 33 saw position 34"}}, "the leak probe failed"),
    ({**_cand(1253), "points": [{"conc": 8, "p90_intvty": 110.0, "p90_ttft": 1.0, "requests": 9, "output_tokens": 0}]},
     "no output tokens under load at c8")])
def test_broken_output_still_rejects_whatever_the_score(cand, said):
    v = _quality(cand, REF)
    assert v["verdict"] == "rejected" and said in v["reason"] and v["broken"]


def test_empty_answers_the_reference_also_gives_do_not_reject():
    ref = {"accuracy": {**REF["accuracy"], "empty": 2}}
    assert _quality(_cand(1253, empty=2), ref)["verdict"] == "confirmed"


def test_an_engine_failure_or_an_slo_break_still_rejects():
    fail = {"class": "engine_exited", "at": "t", "t": 1.0, "conc": 8}
    assert "reliability FAIL" in _quality({**_cand(1253), "server_failures": [fail]}, REF)["reason"]


def test_the_alert_is_recorded_for_the_owner_and_shown(tmp_path, monkeypatch):
    from arc import ledger, runs
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    o = Orchestrator.__new__(Orchestrator)
    o.log = lambda *a: None
    o.rec = lambda stream, kind, **kw: ledger.append("r", stream, {"kind": kind, **kw})
    o.quality_alert("g-1", ["not a rejection: KL k3 5.00e-01 is above 1e-05"], "confirmed")
    o.quality_alert("g-2", [])  # nothing to say: no alert
    a, = runs.alerts("r")
    assert a["type"] == "other" and a["level"] == "warning" and a["summary"].startswith("g-1: not a rejection: KL k3")


def test_nan_logprobs_and_empty_answers_are_counted_where_they_are_measured():
    import numpy as np

    from infra.launcher import fidelity, gsm8k
    n = 4
    ref = {"tokens": np.arange(n), "ids": np.zeros((n, 2), int), "lps": np.full((n, 2), -1.0), "n_prompt": 0,
           "actual": np.array([np.nan, -1.0, -1.0, -1.0])}
    ours = {"actual": np.array([np.nan, -1.0, np.nan, -1.0]), "top_ids": np.zeros((n, 2), int), "tgt_lps": ref["lps"]}
    out = fidelity.summarize([(ref, ours)], 1e-5)
    assert out["nan_positions"] == 1 and out["kl_k3_mean"] == 0.0  # left out of the mean: the count is what shows it
    s = gsm8k.score(["4", "4", "4"], ["#### 4", " ", "<|channel|>final<|message|><|return|>"])
    assert s["empty"] == 1 and s["no_answer"] == 2  # the third has text left ("final") but no number


# ---- evals besides GSM8K (spec.fidelity.evals) ---------------------------------------------------------------------
def test_the_spec_takes_eval_sets_and_refuses_bad_ones():
    spec = RunSpec.model_validate({"model": "org/m", "fidelity": {"evals": [
        {"name": "mine", "jsonl": '{"prompt": "2+2?", "expected": "4", "grader": "numeric"}'},
        {"name": "needle", "kind": "needle", "lengths": [1000]}, {"name": "tools", "kind": "tool_call", "tol": 0.0}]}})
    assert [len(e.rows(None)) for e in spec.fidelity.evals] == [1, 4, 12]
    assert spec.fidelity.evals[0].rows(None)[0]["max_tokens"] == 512
    for bad, msg in (([{"name": "a"}], "needs its rows"), ([{"name": "a", "jsonl": '{"prompt": 1}'}], "line 1"),
                     ([{"name": "t", "kind": "tool_call"}] * 2, "unique"),
                     ([{"name": "../x", "kind": "needle"}], "pattern")):
        with pytest.raises(ValidationError, match=msg):
            RunSpec.model_validate({"model": "org/m", "fidelity": {"evals": bad}})


def _spec(tol=None, alpha=0.05, accuracy_tol=0.02):
    return RunSpec.model_validate({"model": "org/m", "fidelity": {
        "accuracy_eval": "none", "accuracy_tol": accuracy_tol, "eval_alpha": alpha,
        "evals": [{"name": "mine", "kind": "jsonl", "file": "unused.jsonl", "tol": tol}]}})


ROWS = [{"id": f"q{i}", "prompt": f"What is {i} times 37?", "expected": str(37 * i), "grader": "numeric"}
        for i in range(1, 201)]


def _engine(rows, broken=lambda i, s: s):
    """A stand-in for an engine's greedy outputs on the rows: the right product, reworded per row, through `broken`."""
    return [broken(i, f"{37 * (i + 1)}" if i % 3 else
                   f"Let me compute. 37 x {i + 1} = {37 * (i + 1)}.\n#### {37 * (i + 1)}")
            for i in range(len(rows))]


def test_a_planted_regression_on_a_custom_eval_is_rejected():
    ref = E.score("mine", ROWS, _engine(ROWS))
    # the planted bug: answers above 5,000 lose their last digit (an overflow in a numerics change, say): 65 rows
    cand = E.score("mine", ROWS, _engine(ROWS, lambda i, s: s[:-1] if 37 * (i + 1) > 5000 else s))
    ok, why, d = accuracy_check({"evals": [cand]}, {}, {"evals": [ref]}, _spec())
    assert not ok and d["evals"][0]["losses"] == 65
    assert why.startswith("mine 0.675 is 32.50 points below the reference's 1.0 on the same 200 questions (65 lost, 0 gained)")
    # a reformatting-only change (whitespace, a trailing sentence) is harmless and passes
    same = E.score("mine", ROWS, _engine(ROWS, lambda i, s: f"  {s}\n\nHope that helps!"))
    ok, why, _ = accuracy_check({"evals": [same]}, {}, {"evals": [ref]}, _spec())
    assert ok and "equal to the reference's 1.0 on the same 200 questions (0 lost, 0 gained)" in why


def test_an_eval_that_did_not_run_fails_closed():
    ref = E.score("mine", ROWS, _engine(ROWS))
    ok, why, _ = accuracy_check({"evals": []}, {}, {"evals": [ref]}, _spec())
    assert not ok and why == "mine: not measured on the candidate"
    ok, why, _ = accuracy_check({"evals": [ref]}, {}, {}, _spec())
    assert not ok and why == "mine: cannot pass: the reference has no score on it to compare with"
    empty = E.score("mine", [], [])  # every row was over the context: nothing measured, nothing vouched for
    assert accuracy_check({"evals": [empty]}, {}, {"evals": [empty]}, _spec())[:2] == (
        False, "mine: cannot pass: the reference has no score on it to compare with")
    off = RunSpec.model_validate({"model": "org/m", "fidelity": {"accuracy_eval": "none"}})
    ok, why, _ = accuracy_check({}, {}, {}, off)  # nothing measured is never a pass (it was, before the owner's rule)
    assert not ok and why.startswith("cannot pass: this run requires no benchmark")


def test_without_per_row_results_the_scores_alone_are_compared():
    ref, cand = {"eval": "mine", "n": 200, "acc": 0.9}, {"eval": "mine", "n": 200, "acc": 0.87}
    ok, why, d = accuracy_check({"evals": [cand]}, {}, {"evals": [ref]}, _spec())
    assert not ok and "3.00 points below" in why and "losses" not in d["evals"][0]


def test_the_judge_rejects_a_candidate_that_regresses_a_custom_eval():
    o = Orchestrator.__new__(Orchestrator)
    o.spec = _spec()
    ref = {"evals": [E.score("mine", ROWS, _engine(ROWS))]}
    o.result = lambda phase: ref if phase == "reference" else None
    o.baseline = lambda: {}
    o.accepted_practical = lambda: None
    cand = E.score("mine", ROWS, _engine(ROWS, lambda i, s: "I cannot help with that." if i % 10 == 0 else s))
    v = o.judge({"fidelity": {"kl_k3_mean": 1e-7}, "evals": [cand]})
    assert v["verdict"] == "rejected" and "mine 0.9 is 10.00 points below the reference's 1.0 on the same 200 questions (20 lost, 0 gained)" in v["reason"]
    assert v["accuracy"]["checks"]["evals"][0]["p_value"] < 1e-5


def test_the_plan_shows_each_evals_size_and_never_loosens_the_rule():
    from arc.accuracy import eval_sizes
    spec = RunSpec.model_validate({"model": "org/m", "fidelity": {"evals": [
        {"name": "needle", "kind": "needle"}, {"name": "tools", "kind": "tool_call", "accept_small": True}]}})
    sizes = {s["eval"]: s for s in eval_sizes(spec, None)}
    assert list(sizes) == ["gsm8k", "needle", "tools"]
    assert sizes["needle"]["too_small"] and sizes["needle"]["text"].endswith("or accept (accept_small)")
    assert sizes["tools"]["accepted"]

    o = Orchestrator.__new__(Orchestrator)  # the plan phase carries them, and its summary names the small ones
    o.spec, o.result = spec, lambda phase: None
    o.plan_once = lambda: ({"chosen": "x"}, "the plan")
    o.steer = type("S", (), {"propose_plan": staticmethod(lambda res, summary: (res, summary))})()
    res, summary = o.p_plan()
    assert [s["eval"] for s in res["evals"]] == ["gsm8k", "needle", "tools"]
    assert "needle: this eval is too small for your tolerance: expect wrong fails up to 27%" in summary  # 12 rows: one
    # net lost row fails at 0.005 as it did at 0.02

    # accepting a small eval changes what the plan says, not the rule: one net lost row of 12 still fails
    rows = [{"prompt": "q", "expected": "a", "grader": "exact"}] * 12
    ref = E.score("tools", rows, ["a"] * 12)
    cand = E.score("tools", rows, ["b"] + ["a"] * 11)
    ok, why, _ = accuracy_check({"evals": [cand]}, {}, {"evals": [ref]},
                                RunSpec.model_validate({"model": "org/m", "fidelity": {
                                    "accuracy_eval": "none",
                                    "evals": [{"name": "tools", "kind": "tool_call", "accept_small": True}]}}))
    assert not ok and why.endswith("accepted by the owner; the rule is unchanged)")


def test_the_default_runs_gsm8k_size_follows_the_tolerance_and_the_plan_shows_its_rate_and_cost():
    from arc.accuracy import gsm8k_size
    default = RunSpec.model_validate({"model": "org/m", "hardware": {"gpu": "H200", "count": 4}})
    d = gsm8k_size(default)  # one point: the whole split, and the plan says how often a harmless change fails
    assert default.fidelity.gsm8k_n() == d["n"] == 1319 and d["too_small"] and 0.08 < d["wrong_fail"] < 0.11
    assert "expect wrong fails up to 9%" in d["text"] and "the eval has 1,319" in d["text"]
    assert d["cost"]["added_minutes"] > 0 and d["cost"]["added_usd"] > 0 and "per measurement" in d["text"]
    two = RunSpec.model_validate({"model": "org/m", "fidelity": {"accuracy_tol": 0.02}})
    g = gsm8k_size(two)
    assert two.fidelity.gsm8k_n() == g["n"] and 400 < g["n"] < 700  # the size follows the tolerance
    assert g["wrong_fail"] <= 0.05 and not g["too_small"]
    # a smaller size asked without accepting it is raised, and the plan says so; accepting keeps it, rule unchanged
    asked = RunSpec.model_validate({"model": "org/m", "fidelity": {"accuracy_tol": 0.02, "accuracy_n": 200}})
    assert asked.fidelity.gsm8k_n() == g["n"]
    a = gsm8k_size(asked)
    assert (a["asked"], a["measured"], a["wrong_fail"]) == (200, None, g["wrong_fail"])
    assert 0.1 < a["asked_wrong_fail"] < 0.15 and g["asked"] is None and g["asked_wrong_fail"] is None
    assert gsm8k_size(asked)["text"].startswith(f"gsm8k: {g['n']} questions, raised from your 200, which is too small "
                                                "for your tolerance 0.02 (expect wrong fails up to 13%)")
    kept = RunSpec.model_validate({"model": "org/m", "fidelity": {"accuracy_tol": 0.02, "accuracy_n": 200,
                                                                  "accuracy_accept_small": True}})
    k = gsm8k_size(kept)
    assert kept.fidelity.gsm8k_n() == 200 and k["too_small"]
    assert "accepted by the owner; the rule is unchanged" in k["text"]
    # a tolerance the full split cannot serve is capped at the split and said
    tight = RunSpec.model_validate({"model": "org/m", "fidelity": {"accuracy_tol": 0.01}})
    t = gsm8k_size(tight)
    assert tight.fidelity.gsm8k_n() == 1319 and t["too_small"] and "the eval has 1,319" in t["text"]


def test_uploaded_eval_rows_are_stored_as_files_and_key_the_reference(tmp_path, monkeypatch):
    from arc import ledger, reuse, runs
    monkeypatch.setattr(runs, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    rows = '{"prompt": "2+2?", "expected": "4", "grader": "numeric"}\n'
    spec = RunSpec.model_validate({"model": "org/m", "dry_run": True,
                                   "fidelity": {"evals": [{"name": "mine", "jsonl": rows}]}})
    rid = runs.create(spec)
    stored = RunSpec.model_validate_json((tmp_path / "runs" / rid / "spec.json").read_text())
    assert stored.fidelity.evals[0].jsonl is None
    assert stored.fidelity.evals[0].file == f"runs/{rid}/inputs/evals/mine.jsonl"
    assert (tmp_path / stored.fidelity.evals[0].file).read_text() == rows
    assert stored.fidelity.evals[0].rows(tmp_path) == spec.fidelity.evals[0].rows(tmp_path)
    key = reuse.key("reference", stored, "r", "img", tmp_path)
    other = spec.model_copy(deep=True)
    other.fidelity.evals[0].jsonl = rows.replace('"4"', '"5"')
    assert key != reuse.key("reference", other, "r", "img", tmp_path)  # other rows: the reference is not reused
    plain = RunSpec.model_validate({"model": "org/m"})
    assert "evals" not in reuse.key("reference", plain, "r", "img", tmp_path)["settings"]  # older keys still match


def test_a_resumed_run_keeps_the_gsm8k_size_its_reference_measured_in_briefs_and_plan(monkeypatch):
    import arc.orchestrator as om
    o = Orchestrator.__new__(Orchestrator)
    o.spec = RunSpec.model_validate({"model": "org/m", "fidelity": {"accuracy_n": 200}})  # launched before the change
    assert o.spec.fidelity.gsm8k_n() > 200  # today's spec would ask for more
    ref = {"accuracy": {"eval": "gsm8k", "acc": 0.95, "n": 200}}
    o.result = lambda phase: ref if phase == "reference" else None
    assert o.gsm8k_n() == 200

    class Briefed(Exception):
        pass

    def render(lane, ctx):
        raise Briefed(ctx)
    monkeypatch.setattr(om.agents, "render", render)
    o.rid, o.dir, o.latest_rows = "r", Path("/wt"), lambda: []
    for name in ("_workload_text", "_regime_text", "_capability_text"):
        setattr(o, name, lambda: "")
    o.kb_brief = lambda lane: ("", [])
    o._table = lambda rows: ""
    with pytest.raises(Briefed) as e:
        o.start_agent("a1", "kernels", Path("/wt"), "b", {"lever": "x", "phase": "decode"})
    assert e.value.args[0]["ACC_N"] == 200

    o.plan_once = lambda: ({"chosen": "x"}, "the plan")
    o.steer = type("S", (), {"propose_plan": staticmethod(lambda res, summary: (res, summary))})()
    g = o.p_plan()[0]["evals"][0]
    assert g["n"] == 200 and g["text"].startswith("gsm8k: the reference measured 200 questions and the run keeps them")
    o.result = lambda phase: None  # before the reference phase: the spec's size
    assert o.gsm8k_n() == o.spec.fidelity.gsm8k_n()


def test_a_dry_runs_mock_engines_answer_every_eval_alike_so_the_gate_passes():
    from arc import mocks
    spec = RunSpec.model_validate({"model": "org/m", "dry_run": True, "fidelity": {"evals": [
        {"name": "needle", "kind": "needle", "lengths": [500]}, {"name": "tools", "kind": "tool_call"},
        {"name": "mine", "jsonl": '{"prompt": "2+2?", "expected": "4", "grader": "numeric"}'}]}})
    ref = mocks.evals(spec)
    assert [(e["eval"], e["n"]) for e in ref] == [("needle", 4), ("tools", 12), ("mine", 1)]
    assert all(e["acc"] > 0 and len(e["correct"]) == e["n"] for e in ref)  # graded like the jobs grade them
    gsm = {"accuracy": {"eval": "gsm8k", "acc": 0.9, "n": 1319}}  # GSM8K is required too
    ok, why, _ = accuracy_check({"evals": mocks.evals(spec), **gsm}, {}, {"evals": ref, **gsm}, spec)
    assert ok and why.count("0 lost, 0 gained") == 3

"""Quantization is the owner's choice (docs/quantization.md): the spec setting and the gate's verdict on lossy numerics.

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_quantization.py
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from arc.spec import RunSpec

LOSSY = {"lossy": True, "lossy_kl_budget": 0.05}  # the budget is optional: above it an alert, never a rejection


def test_lossy_numerics_are_off_unless_the_owner_turns_them_on():
    assert RunSpec(model="Qwen/Qwen3.8-27B").fidelity.lossy is False


def test_lossy_numerics_need_no_kl_budget():
    assert RunSpec(model="Qwen/Qwen3.8-27B", fidelity={"lossy": True}).fidelity.lossy_kl_budget is None
    with pytest.raises(ValidationError):
        RunSpec(model="Qwen/Qwen3.8-27B", fidelity={**LOSSY, "lossy_kl_budget": 0})


def test_lossy_numerics_need_a_task_eval_as_the_quality_bar():
    with pytest.raises(ValidationError, match="task eval"):
        RunSpec(model="Qwen/Qwen3.8-27B", fidelity={**LOSSY, "accuracy_eval": "none"})
    assert RunSpec(model="Qwen/Qwen3.8-27B", fidelity=LOSSY).fidelity.lossy is True


# ---- the gate: a candidate that narrows numerics (arc/numerics.py, Orchestrator.judge) ----------------------------
from arc.orchestrator import Orchestrator  # noqa: E402

BF16 = {"weights": "bfloat16", "kv_cache": "bfloat16"}
FP8 = {"weights": "fp8-channel-dynamic", "kv_cache": "bfloat16"}


def _judge(cand: dict, *, lossy: bool, lane: str | None = None, ref_acc: float | None = 0.80) -> dict:
    """The orchestrator's judge on a stub run: accepted engine BF16 at 10 ms a step, reference accuracy ref_acc."""
    o = object.__new__(Orchestrator)
    o.spec = RunSpec(model="Qwen/Qwen3.8-27B", fidelity=LOSSY if lossy else {})
    o.spec.workload.conc = []  # this unit fixture measures decode steps only, not load points
    base = {"fidelity": {"kl_k3_mean": 2e-6}, "accuracy": {"acc": 0.80, "n": 200}, "numerics": BF16,
            "step": {"c1_itl_p50_ms": 10.0}}
    ref = {"accuracy": {"acc": ref_acc, "n": 200} if ref_acc is not None else None}
    o.baseline = lambda: base
    o.result = lambda name: {"reference": ref}.get(name)
    o.accepted_practical = lambda: None
    return o.judge(cand, lane=lane)


def _fp8(acc: float | None, kl: float = 3e-3, numerics: dict | None = FP8) -> dict:
    out = {"fidelity": {"kl_k3_mean": kl}, "accuracy": {"acc": acc, "n": 200}, "step": {"c1_itl_p50_ms": 7.0}}
    return {**out, "numerics": numerics} if numerics is not None else out


def test_a_lossy_candidate_is_rejected_when_the_owner_has_not_allowed_lossy_numerics():
    v = _judge(_fp8(0.80, kl=2e-6), lossy=False)  # even with a KL that would pass
    assert v["verdict"] == "rejected"
    assert "weights bfloat16 -> fp8-channel-dynamic" in v["reason"] and "fidelity.lossy" in v["reason"]


def test_with_lossy_allowed_task_accuracy_is_the_bar_and_kl_is_information():
    v = _judge(_fp8(0.80, kl=3e-3), lossy=True)
    assert v["verdict"] == "confirmed", v["reason"]
    assert v["fidelity"]["pass"] is True and "the benchmark scores are the bar" in v["reason"]
    worse = _judge(_fp8(0.60, kl=3e-3), lossy=True)
    assert worse["verdict"] == "rejected" and "accuracy 0.6" in worse["reason"]


def test_kl_over_the_owners_budget_is_an_alert_and_the_score_decides():
    v = _judge(_fp8(0.80, kl=0.2), lossy=True)
    assert v["verdict"] == "confirmed" and "over the owner's KL budget" in v["alerts"][0]
    assert _judge(_fp8(0.80, kl=0.04), lossy=True)["alerts"] == []  # 2e-6 + 0.04 < 0.05
    v = _judge(_fp8(0.80, kl=None), lossy=True)
    assert v["verdict"] == "confirmed" and "no KL measured" in v["alerts"][0]


def test_without_a_kl_budget_a_lossy_candidates_kl_still_raises_an_alert():
    o = object.__new__(Orchestrator)
    o.spec = RunSpec(model="Qwen/Qwen3.8-27B", fidelity={"lossy": True})
    o.spec.workload.conc = []  # step-only measurement
    o.baseline = lambda: {"fidelity": {"kl_k3_mean": 2e-6}, "numerics": BF16, "step": {"c1_itl_p50_ms": 10.0}}
    o.result = lambda name: {"reference": {"accuracy": {"acc": 0.80, "n": 200}}}.get(name)
    o.accepted_practical = lambda: None
    v = o.judge(_fp8(0.80, kl=0.5))
    assert v["verdict"] == "confirmed" and "KL k3 5.00e-01 is above" in v["alerts"][0]


def test_the_kl_budget_is_one_total_over_the_starting_engine_not_a_step_per_change():
    """FP8 weights already merged (KL 0.04), then an FP8 KV cache: the two share one budget."""
    o = object.__new__(Orchestrator)
    o.spec = RunSpec(model="Qwen/Qwen3.8-27B", fidelity=LOSSY)
    o.spec.workload.conc = []  # step-only measurement
    start = {"fidelity": {"kl_k3_mean": 2e-6}, "numerics": BF16}
    accepted = {"fidelity": {"kl_k3_mean": 0.04}, "accuracy": {"acc": 0.80, "n": 200}, "numerics": FP8,
                "step": {"c1_itl_p50_ms": 7.0}}
    o.baseline = lambda: accepted
    o.result = lambda name: {"reference": {"accuracy": {"acc": 0.80, "n": 200}}, "engine": start}.get(name)
    o.accepted_practical = lambda: None
    kv = {"fidelity": {"kl_k3_mean": 0.07}, "accuracy": {"acc": 0.80, "n": 200}, "step": {"c1_itl_p50_ms": 6.0},
          "numerics": {**FP8, "kv_cache": "fp8"}}
    v = o.judge(kv)  # 0.07 is inside the accepted engine's 0.04 + 0.05, outside the starting engine's 2e-6 + 0.05
    assert "KL budget 0.05" in v["alerts"][0] and "starting engine" in v["alerts"][0] and v["verdict"] == "confirmed"


def test_a_lossy_candidate_needs_accuracy_measured_on_both_sides():
    assert _judge(_fp8(None), lossy=True)["verdict"] == "rejected"
    v = _judge(_fp8(0.80), lossy=True, ref_acc=None)  # the reference has no accuracy to compare with
    assert v["verdict"] == "rejected" and "no task accuracy compared" in v["reason"]


def test_the_quant_lane_is_judged_as_lossy_even_without_a_numerics_record():
    assert _judge(_fp8(0.80, kl=2e-6, numerics=None), lossy=False, lane="quant")["verdict"] == "rejected"
    assert _judge(_fp8(0.80, kl=2e-6, numerics=None), lossy=False)["verdict"] == "confirmed"  # unchanged rule


def test_wider_or_equal_numerics_are_judged_by_the_score_with_a_kl_alert():
    same = _judge(_fp8(0.80, kl=3e-3, numerics=BF16), lossy=True)
    assert same["verdict"] == "confirmed" and "KL k3 3.00e-03 is above" in same["alerts"][0]


@pytest.mark.parametrize("label,bits", [("bfloat16", 16), ("fp8", 8), ("fp8-channel-dynamic", 8),
                                        ("modelopt-fp8-nvfp4", 4), ("mxfp4", 4), ("float32", 32), ("mystery", None),
                                        (None, None)])
def test_bits_of_a_numerics_label(label, bits):
    from arc.numerics import bits as bits_of
    assert bits_of(label) == bits


def test_an_unreadable_change_counts_as_narrowing():
    from arc.numerics import narrowed
    assert narrowed({"weights": "mystery"}, {"weights": "bfloat16"}) == ["weights bfloat16 -> mystery"]
    assert narrowed({"weights": "bfloat16"}, {"weights": "bfloat16"}) == []
    assert narrowed({"kv_cache": "bfloat16"}, {"kv_cache": "fp8"}) == []  # wider is not lossy
    assert narrowed(None, None) == []


def test_the_worker_passes_only_the_numerics_a_deployment_set_and_records_the_runners():
    from types import SimpleNamespace

    from infra.launcher import resin_worker as worker
    assert worker.numerics_options({"max_batch": 64}) == {}  # an engine that predates the options still starts
    assert worker.numerics_options({"weight_quantization": "fp8", "kv_cache_dtype": None}) == {
        "weight_quantization": "fp8"}
    runner = SimpleNamespace(weight_quantization="fp8-channel-dynamic", kv_cache_dtype="fp8")
    assert worker.numerics(runner) == {"weights": "fp8-channel-dynamic", "kv_cache": "fp8"}
    assert worker.numerics(SimpleNamespace()) == {"weights": None, "kv_cache": None}


# ---- the quant lane: staffed only when the owner allows lossy numerics -------------------------------------------
def test_the_quant_lane_runs_only_when_the_owner_allows_lossy_numerics():
    assert RunSpec(model="Qwen/Qwen3.8-27B").lane_enabled("quant") is False
    assert RunSpec(model="Qwen/Qwen3.8-27B", fidelity=LOSSY).lane_enabled("quant") is True
    off = RunSpec(model="Qwen/Qwen3.8-27B", fidelity=LOSSY, lanes={"quant": False})
    assert off.lane_enabled("quant") is False
    assert RunSpec(model="Qwen/Qwen3.8-27B").lane_enabled("step") is True  # other lanes as before


def test_a_proposal_may_name_the_quant_lane_and_its_brief_says_how_it_is_judged(monkeypatch):
    from pathlib import Path

    from arc import agents, lane_tools, orchestrator
    monkeypatch.setattr(agents, "BRIEFS", Path(__file__).resolve().parents[1] / "briefs")  # this checkout's
    assert "quant" in orchestrator.LEVER_LANES and orchestrator.LEVER_LANES == lane_tools.LEVER_LANES
    assert "quant" in agents.LANES
    brief = agents.render("quant", {"LEVER": "FP8 weights", "QUANT": "lossy allowed"}, common=False)
    assert "FP8 weights" in brief and "weight_quantization" in brief and "task accuracy" in brief


def test_briefs_tell_agents_whether_lossy_numerics_are_allowed():
    o = object.__new__(Orchestrator)
    o.spec = RunSpec(model="Qwen/Qwen3.8-27B")
    assert "not allowed" in o.quant_text()
    o.spec = RunSpec(model="Qwen/Qwen3.8-27B", fidelity=LOSSY)
    assert "allows lossy numerics" in o.quant_text() and "+ 0.05" in o.quant_text()
    o.spec = RunSpec(model="Qwen/Qwen3.8-27B", fidelity={"lossy": True})  # no budget set
    assert "benchmark scores" in o.quant_text() and "alert" not in o.quant_text()


# ---- end to end on CPU: a small BF16 model, FP8 through the engine's own code, judged by the gate ----------------
def _engine_fp8():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine" / "resin" / "models" / "cuda"))
    from resin_models_cuda import fp8
    return fp8


@pytest.fixture(scope="module")
def task():
    """A small residual BF16 model (RMS-normed blocks, like a transformer's MLPs) trained to imitate a random teacher
    on 16 classes, and 400 held-out rows: the task eval."""
    import torch
    from torch import nn
    torch.manual_seed(0)
    torch.set_num_threads(2)

    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.up_proj, self.down_proj = nn.Linear(128, 256, bias=False), nn.Linear(256, 128, bias=False)

        def forward(self, h):
            normed = (h.float() * torch.rsqrt(h.float().pow(2).mean(-1, keepdim=True) + 1e-6)).to(h.dtype)
            return h + self.down_proj(nn.functional.gelu(self.up_proj(normed)))

    model = nn.Sequential()
    model.add_module("in_proj", nn.Linear(64, 128, bias=False))
    model.add_module("layers", nn.Sequential(Block(), Block()))
    model.add_module("out_proj", nn.Linear(128, 16, bias=False))
    teacher = nn.Sequential(nn.Linear(64, 128), nn.Tanh(), nn.Linear(128, 16))

    def rows(n: int):
        x = torch.randn(n, 64)
        with torch.no_grad():
            return x, teacher(x).argmax(-1)

    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for _ in range(300):
        x, y = rows(256)
        opt.zero_grad()
        nn.functional.cross_entropy(model(x), y).backward()
        opt.step()
    return model.to(torch.bfloat16).eval(), rows(400)


def _measure(model, accepted, rows) -> dict:
    """A gate result the way the worker writes one: task accuracy, KL against the BF16 model, numerics, step time."""
    import torch
    x, y = rows
    with torch.no_grad():
        logits, ref = model(x.to(torch.bfloat16)).float(), accepted(x.to(torch.bfloat16)).float()
    p, logq = ref.log_softmax(-1), logits.log_softmax(-1)
    fp8 = any(hasattr(m, "weight_scale") for m in model.modules())
    return {"accuracy": {"eval": "synthetic", "n": len(y), "acc": float((logits.argmax(-1) == y).float().mean())},
            "fidelity": {"kl_k3_mean": float((p.exp() * (p - logq)).sum(-1).mean())},
            "numerics": {"weights": "fp8-channel-dynamic" if fp8 else "bfloat16", "kv_cache": "bfloat16"},
            "step": {"c1_itl_p50_ms": 7.0 if fp8 else 10.0}}


def _gate(res: dict, accepted: dict, *, lossy: bool) -> dict:
    o = object.__new__(Orchestrator)
    o.spec = RunSpec(model="Qwen/Qwen3.8-27B", fidelity=LOSSY if lossy else {})
    o.spec.workload.conc = []  # this unit fixture measures decode steps only, not load points
    o.baseline = lambda: accepted  # the accepted engine and the reference are the BF16 model itself
    o.result = lambda name: {"reference": {"accuracy": accepted["accuracy"]}}.get(name)
    o.accepted_practical = lambda: None
    return o.judge(res)


def test_fp8_of_a_bf16_model_passes_and_a_wrong_scale_past_the_load_check_is_caught_by_the_score_or_the_alert(task):
    import copy
    model, rows = task
    fp8 = _engine_fp8()
    accepted = _measure(model, model, rows)
    assert accepted["accuracy"]["acc"] > 0.6  # the task is learnable: there is accuracy to lose

    good = copy.deepcopy(model)
    assert fp8.prepare_fp8_modules(good, fp8.Fp8Settings())["layers"] == 6
    res = _measure(good, model, rows)
    assert res["fidelity"]["kl_k3_mean"] > 1e-5  # real quantization: a lossless KL gate would reject it
    v = _gate(res, accepted, lossy=True)
    assert v["verdict"] == "confirmed", v["reason"]
    assert _gate(res, accepted, lossy=False)["verdict"] == "rejected"  # not the owner's choice: rejected

    bad = copy.deepcopy(model)
    fp8.prepare_fp8_modules(bad, fp8.Fp8Settings())
    down = bad.layers[0].down_proj
    down.weight_scale.mul_(4)  # a deliberately wrong scale, 4x, on one layer
    assert fp8.weight_error(model.layers[0].down_proj.weight, down) > 1.0  # the load check refuses it ...
    wrong = _measure(bad, model, rows)  # ... and past it, the owner's rule judges the score:
    v = _gate(wrong, accepted, lossy=True)
    drop = accepted["accuracy"]["acc"] - wrong["accuracy"]["acc"]
    assert (v["verdict"] == "confirmed") == (drop <= 0.005 + 1e-9), v["reason"]
    assert v["alerts"] and "over the owner's KL budget" in v["alerts"][0]  # whatever the score, the owner is told


def test_the_calibration_tool_scores_kl_and_each_planted_bug_changes_a_scale():
    import copy

    import torch
    from torch import nn

    from infra.launcher import fp8_calibrate as cal
    fp8 = _engine_fp8()
    ids, ref = [torch.tensor([[1, 2, 3]])], [torch.zeros(3, 5)]
    same = cal.compare(ids, ref, ref)
    assert same["kl_mean"] == pytest.approx(0) and same["k3_actual_mean"] == pytest.approx(0)
    assert same["top1_agree"] == 1.0 and same["tokens"] == 3
    assert cal.compare(ids, ref, [torch.tensor([[0.0, 0, 0, 0, 3]] * 3)])["kl_mean"] > 0.1
    model = nn.Sequential()
    model.add_module("up_proj", nn.Linear(32, 32, bias=False))
    model.add_module("down_proj", nn.Linear(32, 32, bias=False))
    for bug in cal.BUGS:
        m = copy.deepcopy(model)
        fp8.prepare_fp8_modules(m, fp8.Fp8Settings())
        before = {name: x.weight_scale.clone() for name, x in m.named_modules() if isinstance(x, fp8.Fp8Linear)}
        cal.plant(m, bug, fp8)
        assert any(not torch.equal(x.weight_scale, before[name]) for name, x in m.named_modules()
                   if isinstance(x, fp8.Fp8Linear)), bug

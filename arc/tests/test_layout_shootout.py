"""Tests for Wave-2 Pure-Physics Multi-GPU Layout Shootout with Option-2 independent target forking."""
from __future__ import annotations

from arc import layout_shootout as ls


def test_enumerate_and_prefilter_4xh100_moe_layouts():
    cfg = {"num_attention_heads": 64, "num_experts": 128, "dense_weights_gb": 12.0, "expert_weights_gb": 48.0}
    layouts = ls.enumerate_layouts(4, cfg, gpu_hbm_gb=96.0)
    names = {l.name for l in layouts}
    assert "tp4-ep4" in names and "adp4-ep4" in names and "cp4-ep4" in names
    top = ls.prefilter_layouts(layouts, mean_isl=65536.0, max_candidates=3)
    assert len(top) == 3
    assert any(l.tp == 4 and l.ep == 4 for l in top)
    assert any(l.dp_attn > 1 for l in top)
    assert any(l.cp > 1 for l in top)


def test_evaluate_shootout_forks_independent_targets_on_borderline_or_pareto_split():
    tp4 = ls.Layout(tp=4, dp_attn=1, ep=4, cp=1)
    hyb = ls.Layout(tp=2, dp_attn=2, ep=4, cp=1)

    # Clear winner (>15% on both tput and p90i) -> single target
    clear = ls.evaluate_shootout([
        {"layout": tp4, "tput_per_gpu": 26000, "p50_intvty": 190, "p90_intvty": 110, "p90_ttft": 0.7},
        {"layout": hyb, "tput_per_gpu": 20000, "p50_intvty": 140, "p90_intvty": 70, "p90_ttft": 1.4},
    ])
    assert clear["action"] == "single" and clear["winner"]["layout"] == tp4

    # Borderline gap (within 15%) -> Option-2 fork_targets
    borderline = ls.evaluate_shootout([
        {"layout": tp4, "tput_per_gpu": 24000, "p50_intvty": 180, "p90_intvty": 100, "p90_ttft": 0.8},
        {"layout": hyb, "tput_per_gpu": 22500, "p50_intvty": 170, "p90_intvty": 94, "p90_ttft": 0.9},
    ])
    assert borderline["action"] == "fork_targets" and len(borderline["targets"]) == 2

    # Pareto-split (tp4 wins p90i, hyb wins tput) -> Option-2 fork_targets
    pareto = ls.evaluate_shootout([
        {"layout": tp4, "tput_per_gpu": 22000, "p50_intvty": 195, "p90_intvty": 120, "p90_ttft": 0.6},
        {"layout": hyb, "tput_per_gpu": 29000, "p50_intvty": 150, "p90_intvty": 85, "p90_ttft": 1.1},
    ])
    assert pareto["action"] == "fork_targets"
    specs = ls.fork_target_specs({"model": "M", "note": "4xH100"}, pareto)
    assert len(specs) == 2 and {s["layout_target"]["name"] for s in specs} == {"tp4-ep4", "tp2-adp2-ep4"}

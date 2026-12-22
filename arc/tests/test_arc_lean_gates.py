"""Tests for Arc Lean gates: Noise-Aware Pareto judge, conditional paired A/B, and Tier-0 negctl preflight."""
from __future__ import annotations

from arc import lean_gates as lg


def test_pareto_judge_scales_with_measured_noise_and_supports_single_axis_wins():
    base = [{"conc": 16, "p90_intvty": 10.0, "p50_intvty": 40.0, "output_tput_per_gpu": 180.0, "p90_ttft": 8.0}]
    # +18% p90i win with flat p50 & +12% TTFT jitter under 6% baseline noise (reg_bar=15%, win_bar=9%) -> CONFIRMED!
    cand = [{"conc": 16, "p90_intvty": 11.8, "p50_intvty": 40.5, "output_tput_per_gpu": 185.0, "p90_ttft": 8.9}]
    v = lg.pareto_judge(cand, base, baseline_noise_pct=6.0, kl_k3=0.012)
    assert v["verdict"] == "confirmed" and v["win_bar_pct"] == 9.0 and v["reg_bar_pct"] == 15.0

    # Catastrophic KL (>0.25) rejects immediately
    v_kl = lg.pareto_judge(cand, base, baseline_noise_pct=4.0, kl_k3=0.31)
    assert v_kl["verdict"] == "rejected" and "catastrophic_kl" in v_kl["blocked"]

    # Severe TTFT regression (> reg_bar) rejects even with p90i gain
    cand_bad_ttft = [{"conc": 16, "p90_intvty": 14.0, "p50_intvty": 42.0, "output_tput_per_gpu": 190.0, "p90_ttft": 11.0}]
    v_bad = lg.pareto_judge(cand_bad_ttft, base, baseline_noise_pct=4.0, kl_k3=0.001)
    assert v_bad["verdict"] == "rejected" and "TTFT" in v_bad["reason"]


def test_conditional_paired_confirmation_skips_decisive_wins():
    assert lg.needs_paired_confirmation(232.4) is False
    assert lg.needs_paired_confirmation(15.0) is False
    assert lg.needs_paired_confirmation(8.5) is True
    assert lg.needs_paired_confirmation(3.0) is True
    assert lg.needs_paired_confirmation(1.2) is False


def test_tier0_negctl_preflight_scopes_strictly_to_runtime_kv_graph_files():
    # Touching only docs/tests or non-KV/graph runtime files does NOT require a .patch
    req, ok, _ = lg.preflight_negctl_patch(["arc_engine.json", "engine/resin/models/cuda/tests/test_cache.py"])
    assert req is False and ok is True

    # Touching runtime paged_kv.rs without a .patch fails immediately in Tier-0
    req2, ok2, why2 = lg.preflight_negctl_patch(["engine/resin/crates/resin-core/src/resources/paged_kv.rs"])
    assert req2 is True and ok2 is False and "Tier-0 negctl preflight failed" in why2

    # Adding the planted-bug .patch passes Tier-0
    req3, ok3, _ = lg.preflight_negctl_patch([
        "engine/resin/crates/resin-core/src/resources/paged_kv.rs",
        "engine/resin/models/cuda/tests/qwen4_kv_negctl.plant.patch",
    ])
    assert req3 is True and ok3 is True

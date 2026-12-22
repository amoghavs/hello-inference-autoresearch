"""Tests for Pure-Physics `rank()`, Option 3 `ncu` / Option 2 fallback, and 3-part firewalled memory."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from arc import memory_store, ncu_probe, rank_physics as rp


def test_option3_ncu_csv_parse_and_empirical_recoverable_ms():
    sample_csv = "\n".join([
        "==PROF== Connected to process 1234",
        '"ID","Process ID","Kernel Name","NVTX","Metric Name","Metric Unit","Metric Value"',
        '"0","1234","moe_gemm_k","decode:moe","dram__throughput.avg.pct_of_peak_sustained_elapsed","%","80.0"',
        '"0","1234","moe_gemm_k","decode:moe","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","40.0"',
        '"1","1234","qsa_unfused_k","decode:attention","dram__throughput.avg.pct_of_peak_sustained_elapsed","%","15.0"',
        '"1","1234","qsa_unfused_k","decode:attention","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","20.0"',
    ])
    parsed = ncu_probe.parse_ncu_csv(sample_csv)
    assert len(parsed) == 2
    by_k = {r["kernel"]: r for r in parsed}
    assert by_k["moe_gemm_k"]["util"] == pytest.approx(0.80)
    assert by_k["qsa_unfused_k"]["util"] == pytest.approx(0.20)

    buckets = ncu_probe.empirical_recoverable_ms([
        {"kernel": "moe_gemm_k", "subphase": "decode:moe", "measured_ms": 4.0, "util": 0.80},
        {"kernel": "qsa_unfused_k", "subphase": "decode:attention", "measured_ms": 4.0, "util": 0.20},
    ])
    assert buckets["decode:moe"]["recoverable_ms"] == pytest.approx(0.80)
    assert buckets["decode:attention"]["recoverable_ms"] == pytest.approx(3.20)


def test_option2_fallback_catches_invalid_moe_floor_from_v3():
    # Reproduces v3 R0: decode b1 weights measured=4.154 ms, wrong dense floor=8.637 ms -> must NOT zero out!
    rec_ms, invalid = ncu_probe.option2_recoverable_ms(4.154, 8.637)
    assert invalid is True
    assert rec_ms == pytest.approx(4.154)

    # Valid floor (0 < floor < measured): exact gap
    rec_ok, invalid_ok = ncu_probe.option2_recoverable_ms(288.57, 17.96)
    assert invalid_ok is False
    assert rec_ok == pytest.approx(270.61)


def test_probe_ncu_respects_rm_profiling_admin_only(tmp_path):
    fake_ncu = tmp_path / "ncu"
    fake_ncu.write_text("#!/bin/sh\necho 'Version 2025.3.1'\n")
    fake_ncu.chmod(0o755)
    params = tmp_path / "params"
    params.write_text("RmProfilingAdminOnly: 1\n")

    env, why = ncu_probe.probe_ncu(globs=[str(fake_ncu)], params_path=params)
    assert env is None and "RmProfilingAdminOnly=1" in why

    params.write_text("RmProfilingAdminOnly: 0\n")
    # Ensure find_ncu picks our fake_ncu cleanly
    env2, why2 = ncu_probe.probe_ncu(globs=[str(fake_ncu)], params_path=params)
    assert env2 is not None and why2 == ""


def test_zero_constant_ms_ratio_tail_split():
    tel = rp.Telemetry(
        prefill_share=0.572, decode_share=0.428,
        p50_intvty=39.39, p90_intvty=10.26,
        cache_hit_rate=0.598, evictions=423,
        mean_prompt_tokens=32768.0, prefill_tok_per_ms=13.5, prefill_chunk_ms=288.6,
    )
    total_gap, w_kv, w_chunk = rp.tail_weights(tel)
    assert total_gap == pytest.approx(1.0 - 10.26 / 39.39, abs=1e-4)
    assert w_kv + w_chunk == pytest.approx(1.0, abs=1e-6)
    assert w_kv > w_chunk  # heavy KV misses dominate tail stall on v3 R0


def test_antipattern_firewall_blocks_mixed_steps_on_long_context():
    ap = memory_store.match_antipattern("Enable mixed_steps=True with prefill budget", mean_isl=32768)
    assert ap is not None and ap["technique_id"] == "SM-2"
    assert memory_store.match_antipattern("Enable mixed_steps=True", mean_isl=2048) is None


def test_v3_r0_vs_r4_regime_shift_and_orthogonal_portfolio():
    levers = [
        {"lever": "48 GiB Host-DRAM KV+STATE tier + gmu=0.91", "lane": "sched", "area": "MEM-KV", "scope": "runtime"},
        {"lever": "Hopper SM90 WGMMA QSA+MoE prefill kernels", "lane": "kernels", "area": "PREFILL-KERN", "scope": "kernel"},
        {"lever": "Breakable piecewise prefill CUDA graphs", "lane": "runtime", "area": "PREFILL-GRAPH", "scope": "runtime"},
        {"lever": "Full-batch CUDA-graphed MTP k=2..3", "lane": "specdec", "area": "SPECDEC", "scope": "config"},
        {"lever": "Fused Qwen4 decode stack (MoE+GDN+QSA+PDL)", "lane": "step", "area": "DECODE-KERN", "scope": "config"},
        {"lever": "Enable mixed_steps=True on 131K", "lane": "sched", "area": "SCHED-MESH", "scope": "config"},
    ]
    # Snapshot A: v3 R0 (prefill-bound, KV thrashing, draft_tokens=0, empirical AL probe=2.1)
    r0 = rp.Telemetry(
        prefill_share=0.572, decode_share=0.428, p50_intvty=39.39, p90_intvty=10.26,
        cache_hit_rate=0.598, evictions=423, kv_slabs=496,
        prefill_chunk_ms=288.6, al_current=1.0, al_ceiling=2.1,
        ncu_subphases={
            "prefill:all": {"measured_ms": 288.6, "recoverable_ms": 200.0},
            "decode:all": {"measured_ms": 12.5, "recoverable_ms": 6.5},
        },
    )
    ranked_r0 = rp.rank_levers(levers, r0)
    # mixed_steps anti-pattern filtered out cleanly!
    assert all("mixed_steps" not in x["lever"] for x in ranked_r0)
    port_r0 = rp.select_orthogonal_portfolio(ranked_r0, k=3)
    assert len(port_r0) == 3
    assert len({x["area"] for x in port_r0}) == 3  # strictly orthogonal areas
    assert port_r0[0]["area"] == "MEM-KV"  # Host-DRAM KV ranks #1 immediately on R0!

    # Snapshot B: post-R4 Host-DRAM merge (decode-bound 71.3%, hit=88.5%, kv_slabs=702)
    r4 = rp.Telemetry(
        prefill_share=0.287, decode_share=0.713, p50_intvty=53.18, p90_intvty=34.10,
        cache_hit_rate=0.885, evictions=0, kv_slabs=702,
        prefill_chunk_ms=286.9, al_current=1.0, al_ceiling=2.1,
        ncu_subphases={
            "prefill:all": {"measured_ms": 286.9, "recoverable_ms": 195.0},
            "decode:all": {"measured_ms": 12.7, "recoverable_ms": 6.5},
        },
    )
    assert rp.regime_shifted(r0, r4) is True
    ranked_r4 = rp.rank_levers(levers, r4)
    port_r4 = rp.select_orthogonal_portfolio(ranked_r4, k=3)
    # SPECDEC & DECODE-KERN jump to the top automatically after MEM-KV lands!
    assert port_r4[0]["area"] in ("SPECDEC", "DECODE-KERN")


def test_option3b_lower_scope_wins_exact_tie_and_lane_budgets():
    t = rp.Telemetry(
        prefill_share=0.30, decode_share=0.70, p50_intvty=60.0, p90_intvty=55.0,
        cache_hit_rate=0.95, evictions=0,
        ncu_subphases={"decode:moe": {"measured_ms": 5.0, "recoverable_ms": 3.0}},
    )
    levers = [
        {"lever": "Custom SM90 WGMMA MoE decode kernel", "lane": "kernels", "area": "DECODE-KERN", "subphase": "decode:moe", "scope": "kernel"},
        {"lever": "Enable fused MoE decode flag", "lane": "step", "area": "DECODE-KERN", "subphase": "decode:moe", "scope": "config"},
    ]
    ranked = rp.rank_levers(levers, t)
    assert ranked[0]["lever"] == "Enable fused MoE decode flag"  # config wins exact tie over custom kernel
    assert rp.lane_budget_minutes("kernels") == 90
    assert rp.lane_budget_minutes("sched") == 45
    assert rp.lane_budget_minutes("sched", bundled_prereq=True) == 90  # Option A bundled prereq gets 90 min

"""Absolute Speed-of-Light (SoL) & Structural Hardware Efficiency Monitor for Live Serving.

Closes the core blind spot of pure traffic-drift detection: even when live traffic is flat
(zero KS-drift against yesterday), a serving engine sitting far below silicon Speed-of-Light
(low HBM BW / compute utilization, eager prefill fallback, host launch gaps, cache regime
mismatch, or batch-collapsed speculative decoding) MUST trigger an optimization pass and
escalate beyond static config-knob retuning (`retune.py`) into full code evolution
(`arc.architect` + `Orchestrator`).

Strictly hardware-physics and telemetry driven — zero model-specific hardcodings.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

from arc import roofline

# Default thresholds (can be overridden by state/rules.json via arc.rule_engine)
DEFAULT_SOL_THRESHOLDS: dict[str, float] = {
    "min_decode_sol_eff": 0.80,           # trigger if decode efficiency < 80% of hardware roofline SoL
    "min_prefill_sol_eff": 0.72,          # trigger if prefill efficiency < 72% of hardware roofline SoL
    "max_avoidable_waste_pct": 12.0,      # trigger if >12% GPU spend is avoidable vs silicon SoL
    "min_prefill_graph_coverage": 0.85,   # trigger GRAPH_COVERAGE_COLLAPSE below 85% graphed prefills
    "min_decode_graph_coverage": 0.99,    # trigger if any meaningful eager decode fallback
    "max_host_gap_frac": 0.30,            # trigger if CPU/Python dispatch gap > 30% of step wall
    "min_eager_launch_count": 500.0,      # kernel launch count indicating ungraphed / unfused path
    "max_cache_hit_gap_pp": 15.0,         # trigger CACHE_REGIME_MISMATCH if actual lags reuse by >15 pp
    "max_evictions_per_window": 50.0,     # sustained KV thrashing threshold
    "max_context_overflow_share": 0.10,   # >10% requests exceeding captured graph width / context
    "min_spec_c1_al": 1.45,               # specdec active at c=1 ...
    "max_spec_high_c_al": 1.15,           # ... yet collapsed at high concurrency -> SPECDEC_BATCH_COLLAPSE
    "ref_tput_gap_pct": 10.0,             # trigger if trailing reference throughput by >10%
    "hysteresis_windows": 2.0,            # consecutive windows required before firing escalation
}

# Structural triggers that cannot be fixed by config-knob retuning alone -> escalate directly to Tier 2 code evolution
STRUCTURAL_TRIGGERS = frozenset({
    "GRAPH_COVERAGE_COLLAPSE",
    "CACHE_REGIME_MISMATCH",
    "SPECDEC_BATCH_COLLAPSE",
    "CONTEXT_ENVELOPE_OVERFLOW",
})


def _safe_float(v: Any, default: float | None = None) -> float | None:
    if v is None or isinstance(v, bool):
        return default
    try:
        x = float(v)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def _thresholds_from_rules(overrides: dict[str, float] | None = None) -> dict[str, float]:
    th = dict(DEFAULT_SOL_THRESHOLDS)
    try:
        from arc import rule_engine

        rule_val = rule_engine.get_rule("sol_watch_thresholds", None)
        if isinstance(rule_val, dict):
            for k, v in rule_val.items():
                fv = _safe_float(v)
                if fv is not None:
                    th[k] = fv
    except Exception:  # noqa: BLE001
        pass
    if overrides:
        for k, v in overrides.items():
            fv = _safe_float(v)
            if fv is not None:
                th[k] = fv
    return th


def _compute_roofline_bounds(
    model_id: str,
    hw_name: str,
    gpus: int,
    *,
    batch: int = 16,
    ctx_tokens: int = 4096,
    prefill_tokens: int = 2048,
) -> dict[str, Any]:
    """Query arc.roofline for absolute silicon Speed-of-Light bounds; gracefully degrade if model not registered."""
    hw = roofline.HARDWARE_PROFILES.get(hw_name) or roofline.HARDWARE_PROFILES.get("H200")
    usd_h = 4.99
    try:
        from arc.spec import GPUS
        usd_h = float((GPUS.get(hw_name) or {}).get("usd_per_h") or 4.99)
    except Exception:  # noqa: BLE001
        pass
    out: dict[str, Any] = {
        "hw_name": hw.name if hw else hw_name,
        "gpus": max(1, int(gpus)),
        "peak_hbm_bw_tb_s": round(hw.hbm_bw_gbs / 1000.0, 2) if hw else 4.8,
        "peak_fp8_tflops": hw.fp8_tflops if hw else 1979.0,
        "usd_per_gpu_h": usd_h,
        "sol_decode_ms": None,
        "sol_prefill_ms": None,
        "registered": model_id in roofline.MODEL_SPECS,
    }
    if model_id not in roofline.MODEL_SPECS or hw is None:
        return out
    try:
        n_gpu = max(1, int(gpus))
        dec = roofline.estimate_decode_sol(
            model_id,
            hw_name,
            batch=max(1, int(batch)),
            verify_rows_per_seq=1,
            tp=n_gpu,
            ep=n_gpu,
            context_tokens=max(256, int(ctx_tokens)),
        )
        out["sol_decode_ms"] = round(float(dec.get("total_sol_ms") or 0.0), 3) or None
        out["sol_decode_subsystems"] = dec.get("subsystems")
        pre = roofline.estimate_decode_sol(
            model_id,
            hw_name,
            batch=1,
            verify_rows_per_seq=max(128, int(prefill_tokens)),
            tp=n_gpu,
            ep=n_gpu,
            context_tokens=max(256, int(ctx_tokens)),
        )
        out["sol_prefill_ms"] = round(float(pre.get("total_sol_ms") or 0.0), 3) or None
    except Exception:  # noqa: BLE001
        pass
    return out


def extract_engine_signals(
    *,
    live_metrics: dict[str, Any] | None = None,
    step_profile: dict[str, Any] | None = None,
    points: list[dict[str, Any]] | None = None,
    ref_points: list[dict[str, Any]] | None = None,
    workload_profile: dict[str, Any] | None = None,
    captured_graph_widths: list[int] | None = None,
) -> dict[str, Any]:
    """Normalize heterogeneous engine/Prometheus/CUPTI/aiperf telemetry into one structural signal dict."""
    m = (live_metrics or {}).get("metrics") or live_metrics or {}
    fam = (live_metrics or {}).get("families") or {}
    fp = m.get("forward_passes") or {}
    gpu_s = m.get("gpu_execution_s") or {}

    pre_g = _safe_float(fp.get("prefill_cuda_graph"), 0.0) or 0.0
    pre_e = _safe_float(fp.get("prefill_none"), 0.0) or 0.0
    dec_g = _safe_float(fp.get("decode_cuda_graph"), 0.0) or 0.0
    dec_e = _safe_float(fp.get("decode_none"), 0.0) or 0.0

    prefill_graph_cov = (pre_g / (pre_g + pre_e)) if (pre_g + pre_e) > 0 else None
    decode_graph_cov = (dec_g / (dec_g + dec_e)) if (dec_g + dec_e) > 0 else None

    dec_s = _safe_float(gpu_s.get("decode"), 0.0) or 0.0
    pre_s = _safe_float(gpu_s.get("prefill"), 0.0) or 0.0
    prefill_gpu_share = (pre_s / (dec_s + pre_s)) if (dec_s + pre_s) > 0 else None

    # Step & prefill host-gap / kernel-launch inspection from CUPTI step_profile
    step = step_profile or {}
    regimes = step.get("regimes") or step.get("decode") or []
    b1_ms = b16_ms = decode_host_gap = None
    decode_launches = None
    for rg in regimes:
        b = int(rg.get("batch") or 0)
        w = _safe_float(rg.get("wall_ms"))
        gb = _safe_float(rg.get("gpu_busy_ms"))
        if b == 1 and w:
            b1_ms = w
        if b >= 8 and w:
            b16_ms = w
            if gb is not None and w > 0:
                decode_host_gap = max(0.0, (w - gb) / w)
            ks = rg.get("kernels") or []
            if ks:
                decode_launches = sum(float(k.get("calls") or 0.0) for k in ks)

    pre_prof = step.get("prefill") if isinstance(step.get("prefill"), dict) else None
    prefill_wall_ms = _safe_float((pre_prof or {}).get("wall_ms"))
    prefill_busy_ms = _safe_float((pre_prof or {}).get("gpu_busy_ms"))
    prefill_host_gap = (
        max(0.0, (prefill_wall_ms - prefill_busy_ms) / prefill_wall_ms)
        if (prefill_wall_ms and prefill_busy_ms is not None and prefill_wall_ms > 0)
        else None
    )
    prefill_launches = None
    if pre_prof and isinstance(pre_prof.get("kernels"), list):
        prefill_launches = sum(float(k.get("calls") or 0.0) for k in pre_prof["kernels"])

    # Points analysis across concurrencies (throughput, TTFT, cache hit, SpecDec acceptance length).
    # Prefer valid points and compare at the highest shared concurrency so a failed/overran top point never blanks ref comparison.
    pts_by_c = {
        int(p["conc"]): p for p in (points or [])
        if p.get("conc") and p.get("tput_per_gpu") and p.get("valid") is not False
    }
    if not pts_by_c:
        pts_by_c = {int(p["conc"]): p for p in (points or []) if p.get("conc") and p.get("tput_per_gpu")}
    ref_by_c = {
        int(p["conc"]): p for p in (ref_points or [])
        if p.get("conc") and p.get("tput_per_gpu") and p.get("valid") is not False
    }
    shared_cs = sorted(set(pts_by_c) & set(ref_by_c))
    max_c = shared_cs[-1] if shared_cs else (max(pts_by_c) if pts_by_c else None)
    hi_pt = pts_by_c.get(max_c) if max_c is not None else None
    c1_pt = pts_by_c.get(1)

    actual_hit = _safe_float((hi_pt or {}).get("cache_hit_rate"))
    if actual_hit is None:
        actual_hit = _safe_float(m.get("cached_token_share"))

    # Expected reuse potential comes from reference point or workload profile trace reuse
    ref_hi = ref_by_c.get(max_c) if max_c is not None else None
    expected_reuse = _safe_float((ref_hi or {}).get("cache_hit_rate"))
    if expected_reuse is None and workload_profile:
        expected_reuse = _safe_float(workload_profile.get("prefix_reuse"))
    if expected_reuse is None and workload_profile:
        expected_reuse = _safe_float((workload_profile.get("shape") or {}).get("prefix_hit"))

    cache_hit_gap_pp = (
        round(max(0.0, (expected_reuse - actual_hit) * 100.0), 2)
        if (expected_reuse is not None and actual_hit is not None)
        else None
    )

    # SpecDec acceptance across concurrency ladder (None at high conc when c=1 drafts => drafting disabled => AL=1.0)
    al_by_c = {
        c: float(p["acceptance_length"])
        for c, p in pts_by_c.items()
        if _safe_float(p.get("acceptance_length")) is not None
    }
    c1_al = al_by_c.get(1)
    high_c_als = [
        (al_by_c[c] if c in al_by_c else (1.0 if c1_al is not None and c1_al >= 1.25 else None))
        for c in pts_by_c
        if c >= 4
    ]
    high_c_als = [v for v in high_c_als if v is not None]
    high_c_al = min(high_c_als) if high_c_als else None

    # Throughput gap vs reference at highest measured concurrency
    tput_per_gpu = _safe_float((hi_pt or {}).get("tput_per_gpu"))
    ref_tput_per_gpu = _safe_float((ref_hi or {}).get("tput_per_gpu"))
    ref_tput_gap_pct = (
        round(((ref_tput_per_gpu - tput_per_gpu) / ref_tput_per_gpu) * 100.0, 2)
        if (tput_per_gpu and ref_tput_per_gpu and ref_tput_per_gpu > 0)
        else None
    )

    # Context width overflow share vs captured graph widths
    ctx_overflow_share = None
    if workload_profile:
        long_info = workload_profile.get("long_context")
        if isinstance(long_info, dict) and _safe_float(long_info.get("share")) is not None:
            ctx_overflow_share = float(long_info["share"])
        elif captured_graph_widths and isinstance(workload_profile.get("dims"), dict):
            max_w = max(captured_graph_widths)
            samp = (workload_profile["dims"].get("prompt_tokens") or {}).get("sample") or []
            if samp:
                ctx_overflow_share = sum(1 for x in samp if float(x) > max_w) / len(samp)

    count = _safe_float(fam.get("resin:prefix_cache_evictions_total"))
    evictions = int(count) if count is not None else None
    kv_slab_use = _safe_float(m.get("kv_slab_use") or fam.get("resin:token_usage"))

    return {
        "max_conc": max_c,
        "tput_per_gpu": tput_per_gpu,
        "ref_tput_per_gpu": ref_tput_per_gpu,
        "ref_tput_gap_pct": ref_tput_gap_pct,
        "p50_ttft_ms": round(float(hi_pt["p50_ttft"]) * 1000.0, 1) if hi_pt and hi_pt.get("p50_ttft") is not None else None,
        "p90_ttft_ms": round(float(hi_pt["p90_ttft"]) * 1000.0, 1) if hi_pt and hi_pt.get("p90_ttft") is not None else None,
        "ref_p50_ttft_ms": round(float(ref_hi["p50_ttft"]) * 1000.0, 1) if ref_hi and ref_hi.get("p50_ttft") is not None else None,
        "p90_intvty": _safe_float((hi_pt or {}).get("p90_intvty")),
        "ref_p90_intvty": _safe_float((ref_hi or {}).get("p90_intvty")),
        "prefill_cuda_graph_passes": int(pre_g),
        "prefill_eager_passes": int(pre_e),
        "prefill_graph_coverage": round(prefill_graph_cov, 4) if prefill_graph_cov is not None else None,
        "decode_cuda_graph_passes": int(dec_g),
        "decode_eager_passes": int(dec_e),
        "decode_graph_coverage": round(decode_graph_cov, 4) if decode_graph_cov is not None else None,
        "prefill_gpu_share": round(prefill_gpu_share, 4) if prefill_gpu_share is not None else None,
        "b1_decode_ms": round(b1_ms, 3) if b1_ms is not None else None,
        "b16_decode_ms": round(b16_ms, 3) if b16_ms is not None else None,
        "decode_host_gap_frac": round(decode_host_gap, 4) if decode_host_gap is not None else None,
        "decode_kernel_launches": round(decode_launches, 1) if decode_launches is not None else None,
        "prefill_wall_ms": round(prefill_wall_ms, 2) if prefill_wall_ms is not None else None,
        "prefill_gpu_busy_ms": round(prefill_busy_ms, 2) if prefill_busy_ms is not None else None,
        "prefill_host_gap_frac": round(prefill_host_gap, 4) if prefill_host_gap is not None else None,
        "prefill_kernel_launches": round(prefill_launches, 1) if prefill_launches is not None else None,
        "cache_hit_rate": round(actual_hit, 4) if actual_hit is not None else None,
        "expected_reuse_share": round(expected_reuse, 4) if expected_reuse is not None else None,
        "cache_hit_gap_pp": cache_hit_gap_pp,
        "evictions": evictions,
        "kv_slab_use": round(kv_slab_use, 4) if kv_slab_use is not None else None,
        "c1_acceptance_length": round(c1_al, 3) if c1_al is not None else None,
        "high_c_acceptance_length": round(high_c_al, 3) if high_c_al is not None else None,
        "context_overflow_share": round(ctx_overflow_share, 4) if ctx_overflow_share is not None else None,
    }


def evaluate_sol_window(
    signals: dict[str, Any],
    *,
    model_id: str,
    hw_name: str = "H200",
    gpus: int = 1,
    ctx_tokens: int = 4096,
    prefill_tokens: int = 2048,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Score one live/measured window against absolute hardware Speed-of-Light and structural invariants.

    Returns triggers, severity, recommended escalation tier (`ok`, `tier1_retune`, `tier2_code_evolution`),
    and concrete diagnostic rationale ready for `arc.live.watch`, `arc.architect`, and `arc.invent`.
    """
    th = _thresholds_from_rules(thresholds)
    rl = _compute_roofline_bounds(
        model_id,
        hw_name,
        gpus,
        batch=int(signals.get("max_conc") or 16),
        ctx_tokens=ctx_tokens,
        prefill_tokens=prefill_tokens,
    )

    b16_ms = _safe_float(signals.get("b16_decode_ms"))
    sol_dec_ms = _safe_float(rl.get("sol_decode_ms"))
    decode_sol_eff = (
        round(min(1.0, sol_dec_ms / b16_ms), 4)
        if (b16_ms and sol_dec_ms and b16_ms > 0)
        else None
    )

    pre_wall_ms = _safe_float(signals.get("prefill_wall_ms"))
    sol_pre_ms = _safe_float(rl.get("sol_prefill_ms"))
    prefill_sol_eff = (
        round(min(1.0, sol_pre_ms / pre_wall_ms), 4)
        if (pre_wall_ms and sol_pre_ms and pre_wall_ms > 0)
        else None
    )

    tput = _safe_float(signals.get("tput_per_gpu"))
    usd_h = float(rl["usd_per_gpu_h"])
    cost_per_1m_usd = round((usd_h / (tput * 3600.0)) * 1e6, 5) if (tput and tput > 0) else None
    ref_tput = _safe_float(signals.get("ref_tput_per_gpu"))
    ref_cost_per_1m_usd = round((usd_h / (ref_tput * 3600.0)) * 1e6, 5) if (ref_tput and ref_tput > 0) else None

    # Estimate avoidable GPU waste from gap to reference or SoL
    waste_components: list[float] = []
    if signals.get("ref_tput_gap_pct") is not None and float(signals["ref_tput_gap_pct"]) > 0:
        waste_components.append(float(signals["ref_tput_gap_pct"]))
    if decode_sol_eff is not None and decode_sol_eff < 1.0:
        waste_components.append((1.0 - decode_sol_eff) * 100.0)
    if signals.get("prefill_host_gap_frac") is not None:
        share = _safe_float(signals.get("prefill_gpu_share"), 0.35) or 0.35
        waste_components.append(float(signals["prefill_host_gap_frac"]) * share * 100.0)
    avoidable_waste_pct = round(max(waste_components), 1) if waste_components else 0.0

    triggers: list[dict[str, Any]] = []

    # 1. GRAPH_COVERAGE_COLLAPSE — eager prefill/decode fallback or massive Python launch gap
    pg_cov = _safe_float(signals.get("prefill_graph_coverage"))
    dg_cov = _safe_float(signals.get("decode_graph_coverage"))
    pre_hgap = _safe_float(signals.get("prefill_host_gap_frac"))
    pre_launches = _safe_float(signals.get("prefill_kernel_launches"))
    if (
        (pg_cov is not None and pg_cov < th["min_prefill_graph_coverage"])
        or (dg_cov is not None and dg_cov < th["min_decode_graph_coverage"])
        or (pre_hgap is not None and pre_hgap > th["max_host_gap_frac"])
        or (pre_launches is not None and pre_launches >= th["min_eager_launch_count"] and (pre_hgap or 0.0) >= 0.20)
    ):
        details = []
        if pg_cov is not None and pg_cov < th["min_prefill_graph_coverage"]:
            details.append(f"prefill graph coverage {pg_cov*100:.1f}% < {th['min_prefill_graph_coverage']*100:.0f}% ({signals.get('prefill_eager_passes')} eager passes)")
        if dg_cov is not None and dg_cov < th["min_decode_graph_coverage"]:
            details.append(f"decode graph coverage {dg_cov*100:.1f}% < {th['min_decode_graph_coverage']*100:.0f}%")
        if pre_hgap is not None and pre_hgap > th["max_host_gap_frac"]:
            details.append(f"prefill CPU/host dispatch gap {pre_hgap*100:.1f}% ({signals.get('prefill_wall_ms')} ms wall vs {signals.get('prefill_gpu_busy_ms')} ms GPU busy)")
        if pre_launches is not None and pre_launches >= th["min_eager_launch_count"]:
            details.append(f"{int(pre_launches):,} kernel launches per eager prefill")
        triggers.append({
            "code": "GRAPH_COVERAGE_COLLAPSE",
            "severity": "critical" if (pg_cov is not None and pg_cov < 0.50) or (pre_hgap is not None and pre_hgap > 0.35) else "high",
            "summary": "; ".join(details),
            "recommended_lanes": ["step", "runtime"],
            "structural": True,
        })

    # 2. CACHE_REGIME_MISMATCH — prefix reuse lags trace/ref reuse potential OR heavy KV thrashing
    hit_gap_pp = _safe_float(signals.get("cache_hit_gap_pp"))
    evictions = _safe_float(signals.get("evictions"))
    thrashing = evictions is not None and evictions >= th["max_evictions_per_window"]
    if (hit_gap_pp is not None and hit_gap_pp >= th["max_cache_hit_gap_pp"]) or thrashing:
        details = []
        if hit_gap_pp is not None and hit_gap_pp >= th["max_cache_hit_gap_pp"]:
            act = (signals.get("cache_hit_rate") or 0.0) * 100.0
            exp = (signals.get("expected_reuse_share") or 0.0) * 100.0
            details.append(f"cache hit rate {act:.1f}% lags workload/reference reuse {exp:.1f}% by {hit_gap_pp:.1f} pp")
        if thrashing:
            details.append(f"{evictions:,} KV prefix evictions (kv_slab_use={(signals.get('kv_slab_use') or 0)*100:.1f}%)")
        triggers.append({
            "code": "CACHE_REGIME_MISMATCH",
            "severity": "critical" if (hit_gap_pp or 0.0) >= 30.0 else "high",
            "summary": "; ".join(details),
            "recommended_lanes": ["sched", "runtime"],
            "structural": True,
        })

    # 3. SPECDEC_BATCH_COLLAPSE — speculative decoding works at c=1 but collapses at high concurrency
    c1_al = _safe_float(signals.get("c1_acceptance_length"))
    hi_al = _safe_float(signals.get("high_c_acceptance_length"))
    if c1_al is not None and hi_al is not None and c1_al >= th["min_spec_c1_al"] and hi_al <= th["max_spec_high_c_al"]:
        triggers.append({
            "code": "SPECDEC_BATCH_COLLAPSE",
            "severity": "high",
            "summary": f"speculative acceptance length drops from {c1_al:.2f} at c=1 to {hi_al:.2f} at c={signals.get('max_conc')} (drafting disabled or ungraphed at higher batch)",
            "recommended_lanes": ["specdec", "step"],
            "structural": True,
        })

    # 4. CONTEXT_ENVELOPE_OVERFLOW — requests exceeding captured graph width / context envelope
    ctx_ov = _safe_float(signals.get("context_overflow_share"))
    if ctx_ov is not None and ctx_ov >= th["max_context_overflow_share"]:
        triggers.append({
            "code": "CONTEXT_ENVELOPE_OVERFLOW",
            "severity": "high",
            "summary": f"{ctx_ov*100:.1f}% of requests exceed captured graph width / measured context envelope (>= {th['max_context_overflow_share']*100:.0f}%)",
            "recommended_lanes": ["step", "sched"],
            "structural": True,
        })

    # 5. SOL_GAP_SUSTAINED — absolute distance from hardware Speed-of-Light or reference throughput
    ref_gap = _safe_float(signals.get("ref_tput_gap_pct"))
    sol_details = []
    if decode_sol_eff is not None and decode_sol_eff < th["min_decode_sol_eff"]:
        sol_details.append(f"decode SoL efficiency {decode_sol_eff*100:.1f}% < {th['min_decode_sol_eff']*100:.0f}% ({b16_ms:.2f} ms vs {sol_dec_ms:.2f} ms SoL)")
    if prefill_sol_eff is not None and prefill_sol_eff < th["min_prefill_sol_eff"]:
        sol_details.append(f"prefill SoL efficiency {prefill_sol_eff*100:.1f}% < {th['min_prefill_sol_eff']*100:.0f}% ({pre_wall_ms:.1f} ms vs {sol_pre_ms:.1f} ms SoL)")
    if ref_gap is not None and ref_gap >= th["ref_tput_gap_pct"]:
        sol_details.append(f"throughput {tput:,.1f} tok/s/GPU trails reference {ref_tput:,.1f} by {ref_gap:.1f}%")
    if sol_details:
        triggers.append({
            "code": "SOL_GAP_SUSTAINED",
            "severity": "critical" if (ref_gap or 0.0) >= 25.0 or (decode_sol_eff is not None and decode_sol_eff < 0.45) else "high",
            "summary": "; ".join(sol_details),
            "recommended_lanes": ["step", "kernels", "sched"],
            "structural": any(t["structural"] for t in triggers) or (ref_gap or 0.0) >= 20.0,
        })

    has_structural = any(t.get("structural") for t in triggers)
    if not triggers:
        escalation = "ok"
    elif has_structural:
        escalation = "tier2_code_evolution"
    else:
        escalation = "tier1_retune"

    return {
        "model": model_id,
        "hardware": rl,
        "efficiency": {
            "decode_sol_efficiency": decode_sol_eff,
            "prefill_sol_efficiency": prefill_sol_eff,
            "cost_per_1m_usd": cost_per_1m_usd,
            "ref_cost_per_1m_usd": ref_cost_per_1m_usd,
            "avoidable_waste_pct": avoidable_waste_pct,
        },
        "signals": signals,
        "triggers": triggers,
        "trigger_codes": [t["code"] for t in triggers],
        "escalation": escalation,
        "requires_code_evolution": escalation == "tier2_code_evolution",
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


@dataclass
class SoLWatchState:
    """Stateful hysteresis tracker embedded into `arc.live.watch.Watch`."""
    streak: int = 0
    open_alert_id: str | None = None
    last_trigger_codes: list[str] = field(default_factory=list)
    last_escalation: str = "ok"
    proposals_emitted: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "streak": self.streak,
            "open_alert_id": self.open_alert_id,
            "last_trigger_codes": list(self.last_trigger_codes),
            "last_escalation": self.last_escalation,
            "proposals_emitted": self.proposals_emitted,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "SoLWatchState":
        if not isinstance(d, dict):
            return cls()
        return cls(
            streak=int(d.get("streak") or 0),
            open_alert_id=d.get("open_alert_id"),
            last_trigger_codes=list(d.get("last_trigger_codes") or []),
            last_escalation=str(d.get("last_escalation") or "ok"),
            proposals_emitted=int(d.get("proposals_emitted") or 0),
        )


def step_sol_watch(
    state: SoLWatchState,
    evaluation: dict[str, Any],
    *,
    parent_run: str,
    window_id: str,
    hysteresis_windows: int = 2,
    trace_file: str | None = None,
    budget_usd: float | None = None,
) -> tuple[SoLWatchState, list[dict[str, Any]]]:
    """Advance stateful SoL watcher by one window; emit alerts & code-evolution proposals after hysteresis."""
    events: list[dict[str, Any]] = []
    codes = list(evaluation.get("trigger_codes") or [])
    esc = str(evaluation.get("escalation") or "ok")

    events.append({
        "kind": "sol_window",
        "window_id": window_id,
        "escalation": esc,
        "trigger_codes": codes,
        "efficiency": evaluation.get("efficiency"),
        "summary": (
            f"SoL check ({window_id}): {esc}"
            + (f" [{', '.join(codes)}]" if codes else " (within hardware SoL bounds)")
        ),
    })

    if not codes:
        if state.open_alert_id:
            events.append({
                "kind": "alert_closed",
                "alert_id": state.open_alert_id,
                "why": f"hardware SoL efficiency recovered on {window_id}",
            })
        return SoLWatchState(proposals_emitted=state.proposals_emitted), events

    new_streak = state.streak + 1
    new_state = SoLWatchState(
        streak=new_streak,
        open_alert_id=state.open_alert_id,
        last_trigger_codes=codes,
        last_escalation=esc,
        proposals_emitted=state.proposals_emitted,
    )

    if new_streak >= max(1, int(hysteresis_windows)) and not new_state.open_alert_id:
        new_state.proposals_emitted += 1
        aid = f"sol-{window_id}-{new_state.proposals_emitted}"
        new_state.open_alert_id = aid
        summaries = "; ".join(t["summary"] for t in (evaluation.get("triggers") or []))
        events.append({
            "kind": "sol_alert",
            "alert_id": aid,
            "escalation": esc,
            "trigger_codes": codes,
            "summary": f"Sustained Speed-of-Light / structural gap ({new_streak} windows): {summaries}",
        })
        if esc == "tier2_code_evolution":
            pid = f"evolve-{new_state.proposals_emitted}"
            events.append({
                "kind": "proposal",
                "item": {
                    "id": pid,
                    "kind": "code_evolution",
                    "action": "launch_code_evolution",
                    "rationale": f"Config retuning cannot resolve structural SoL triggers ({', '.join(codes)}): {summaries}",
                    "content": {
                        "parent_run": parent_run,
                        "alert_id": aid,
                        "trigger_codes": codes,
                        "triggers": evaluation.get("triggers") or [],
                        "efficiency": evaluation.get("efficiency"),
                        "signals": evaluation.get("signals"),
                        "trace_file": trace_file,
                        "budget_usd": budget_usd,
                    },
                },
            })
    return new_state, events

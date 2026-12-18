"""Regime weight normalization in Orchestrator.rank().

Verifies that decode regime weights divide the decode time share across decode total rows only
(excluding prefill total rows), both with measured workload_regime shares and in the default
0.2 / 0.8 fallback, so decode kernel levers are not penalized by 1/3 when a prefill row exists.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from arc import kb
from arc.orchestrator import Orchestrator


def _stub_rank_orchestrator(
    levers: dict[str, dict],
    workload_regime: dict | None,
    *,
    signals: dict | None = None,
) -> Orchestrator:
    o = object.__new__(Orchestrator)
    o.kb_check_chain = lambda: None
    o.kb_scope = lambda: {}
    o.capabilities = lambda: []
    o.latest_signals = lambda: signals or {}
    o.workload_regime = lambda: workload_regime
    o.read = lambda stream: []
    o.capability_match = lambda: {"enabled": []}
    o.lever_states = lambda: levers
    o.set_lever = lambda *a, **kw: None
    o.spec = SimpleNamespace(lane_enabled=lambda lane: True)
    o._architect_lane_weights = {}
    return o


def _by_lever(ranked: list[dict]) -> dict[str, dict]:
    return {item["lever"]: item for item in ranked}


def test_decode_weights_divide_by_decode_regime_count_only(monkeypatch):
    monkeypatch.setattr(kb, "lever_prior", lambda lever, have, **scope: (1.0, []))

    # With est_gain_pct=100 and gap_ms == measured_ms, each lever's score equals weight(regime) directly.
    rows = [
        {"regime": "prefill", "total": True, "measured_ms": 100.0},
        {"regime": "prefill", "phase": "prefill_p", "gap_ms": 100.0, "measured_ms": 100.0},
        {"regime": "decode b1", "total": True, "measured_ms": 100.0},
        {"regime": "decode b1", "phase": "decode_b1_p", "gap_ms": 100.0, "measured_ms": 100.0},
        {"regime": "decode b16", "total": True, "measured_ms": 100.0},
        {"regime": "decode b16", "phase": "decode_b16_p", "gap_ms": 100.0, "measured_ms": 100.0},
    ]
    levers = {
        "prefill_lever": {
            "status": "proposed", "lane": "step", "phase": "prefill_p",
            "regime": "prefill", "est_gain_pct": 100, "source": "winner",
        },
        "decode_b1_lever": {
            "status": "proposed", "lane": "step", "phase": "decode_b1_p",
            "regime": "decode b1", "est_gain_pct": 100, "source": "winner",
        },
        "decode_b16_lever": {
            "status": "proposed", "lane": "step", "phase": "decode_b16_p",
            "regime": "decode b16", "est_gain_pct": 100, "source": "winner",
        },
    }
    wr = {"prefill_share": 0.60, "shares": {"1": 0.60, "16": 0.60}}
    ranked = _by_lever(_stub_rank_orchestrator(levers, wr).rank(rows))

    assert ranked["prefill_lever"]["score"] == pytest.approx(0.60, abs=1e-5)
    assert ranked["decode_b1_lever"]["score"] == pytest.approx(0.20, abs=1e-5)
    assert ranked["decode_b16_lever"]["score"] == pytest.approx(0.20, abs=1e-5)
    assert (
        ranked["decode_b1_lever"]["score"] + ranked["decode_b16_lever"]["score"]
        == pytest.approx(0.40, abs=1e-5)
    )
    assert (
        ranked["prefill_lever"]["score"]
        + ranked["decode_b1_lever"]["score"]
        + ranked["decode_b16_lever"]["score"]
        == pytest.approx(1.00, abs=1e-5)
    )


def test_single_decode_regime_gets_full_decode_share(monkeypatch):
    monkeypatch.setattr(kb, "lever_prior", lambda lever, have, **scope: (1.0, []))

    rows = [
        {"regime": "prefill", "total": True, "measured_ms": 100.0},
        {"regime": "prefill", "phase": "prefill_p", "gap_ms": 100.0, "measured_ms": 100.0},
        {"regime": "decode b16", "total": True, "measured_ms": 100.0},
        {"regime": "decode b16", "phase": "decode_b16_p", "gap_ms": 100.0, "measured_ms": 100.0},
    ]
    levers = {
        "prefill_lever": {
            "status": "proposed", "lane": "step", "phase": "prefill_p",
            "regime": "prefill", "est_gain_pct": 100, "source": "winner",
        },
        "decode_b16_lever": {
            "status": "proposed", "lane": "step", "phase": "decode_b16_p",
            "regime": "decode b16", "est_gain_pct": 100, "source": "winner",
        },
    }
    wr = {"prefill_share": 0.60, "shares": {"16": 0.60}}
    ranked = _by_lever(_stub_rank_orchestrator(levers, wr).rank(rows))

    assert ranked["prefill_lever"]["score"] == pytest.approx(0.60, abs=1e-5)
    assert ranked["decode_b16_lever"]["score"] == pytest.approx(0.40, abs=1e-5)


def test_fallback_weights_without_shares_divide_by_decode_regime_count(monkeypatch):
    monkeypatch.setattr(kb, "lever_prior", lambda lever, have, **scope: (1.0, []))

    rows = [
        {"regime": "prefill", "total": True, "measured_ms": 100.0},
        {"regime": "prefill", "phase": "prefill_p", "gap_ms": 100.0, "measured_ms": 100.0},
        {"regime": "decode b1", "total": True, "measured_ms": 100.0},
        {"regime": "decode b1", "phase": "decode_b1_p", "gap_ms": 100.0, "measured_ms": 100.0},
        {"regime": "decode b16", "total": True, "measured_ms": 100.0},
        {"regime": "decode b16", "phase": "decode_b16_p", "gap_ms": 100.0, "measured_ms": 100.0},
    ]
    levers = {
        "prefill_lever": {
            "status": "proposed", "lane": "step", "phase": "prefill_p",
            "regime": "prefill", "est_gain_pct": 100, "source": "winner",
        },
        "decode_b1_lever": {
            "status": "proposed", "lane": "step", "phase": "decode_b1_p",
            "regime": "decode b1", "est_gain_pct": 100, "source": "winner",
        },
        "decode_b16_lever": {
            "status": "proposed", "lane": "step", "phase": "decode_b16_p",
            "regime": "decode b16", "est_gain_pct": 100, "source": "winner",
        },
    }
    ranked = _by_lever(_stub_rank_orchestrator(levers, None).rank(rows))

    assert ranked["prefill_lever"]["score"] == pytest.approx(0.20, abs=1e-5)
    assert ranked["decode_b1_lever"]["score"] == pytest.approx(0.40, abs=1e-5)
    assert ranked["decode_b16_lever"]["score"] == pytest.approx(0.40, abs=1e-5)
    assert (
        ranked["prefill_lever"]["score"]
        + ranked["decode_b1_lever"]["score"]
        + ranked["decode_b16_lever"]["score"]
        == pytest.approx(1.00, abs=1e-5)
    )


def test_decode_kernel_lever_gains_1_5x_base_score_and_outranks_modest_prefill_lever(monkeypatch):
    monkeypatch.setattr(kb, "lever_prior", lambda lever, have, **scope: (1.0, []))

    # Accurate decode measured_ms alongside prefill + decode b1 + decode b16 total rows.
    rows = [
        {"regime": "prefill 4096 tok", "total": True, "measured_ms": 226.0},
        {"regime": "prefill 4096 tok", "phase": "prefill", "gap_ms": 200.0, "measured_ms": 226.0},
        {"regime": "decode b1 @32k", "total": True, "measured_ms": 12.0},
        {"regime": "decode b1 @32k", "phase": "weights (GEMM + MoE)", "gap_ms": 6.0, "measured_ms": 8.0},
        {"regime": "decode b16 @32k", "total": True, "measured_ms": 30.0},
        {"regime": "decode b16 @32k", "phase": "weights (GEMM + MoE)", "gap_ms": 22.0, "measured_ms": 25.0},
    ]
    levers = {
        "fused_gemm_moe_winner": {
            "status": "proposed", "lane": "kernels", "phase": "weights (GEMM + MoE)",
            "regime": "decode b16 @32k", "est_gain_pct": 28, "source": "winner",
        },
        "fused_gemm_moe_architect": {
            "status": "proposed", "lane": "kernels", "phase": "weights (GEMM + MoE)",
            "regime": "decode b16 @32k", "est_gain_pct": 28, "source": "architect:llm",
        },
        "modest_prefill_tuning": {
            "status": "proposed", "lane": "runtime", "phase": "prefill",
            "regime": "prefill 4096 tok", "est_gain_pct": 12, "source": "winner",
        },
    }
    wr = {"prefill_share": 0.60, "shares": {"16": 0.60}}
    ranked = _stub_rank_orchestrator(levers, wr).rank(rows)
    by_name = _by_lever(ranked)

    # New base score uses weight = (1 - 0.60) / 2 = 0.20 instead of (1 - 0.60) / 3 = 0.13333...
    expected_new_base = 0.28 * (22.0 / 30.0) * 0.20
    old_buggy_base = 0.28 * (22.0 / 30.0) * (0.40 / 3.0)
    assert by_name["fused_gemm_moe_winner"]["score"] == pytest.approx(round(expected_new_base, 5), abs=1e-5)
    assert by_name["fused_gemm_moe_winner"]["score"] / old_buggy_base == pytest.approx(1.5, rel=1e-3)

    # Architect decode kernel lever (0.08213) escapes the 0.06 floor and outranks modest prefill (0.06372);
    # under the old 1/3 denominator it was clamped to 0.06000 and ranked behind modest_prefill_tuning.
    assert by_name["fused_gemm_moe_architect"]["score"] == pytest.approx(round(expected_new_base * 2.0, 5), abs=1e-5)
    assert by_name["fused_gemm_moe_architect"]["score"] > 0.06
    assert ranked[0]["lever"] == "fused_gemm_moe_architect"
    assert ranked[1]["lever"] == "modest_prefill_tuning"
    assert ranked[2]["lever"] == "fused_gemm_moe_winner"


def test_prefill_only_rows_handle_empty_decode_tops_without_division_by_zero(monkeypatch):
    monkeypatch.setattr(kb, "lever_prior", lambda lever, have, **scope: (1.0, []))

    rows = [
        {"regime": "prefill", "total": True, "measured_ms": 100.0},
        {"regime": "prefill", "phase": "prefill_p", "gap_ms": 50.0, "measured_ms": 100.0},
        {"regime": "decode b16", "phase": "decode_p", "gap_ms": 10.0, "measured_ms": 20.0},
    ]
    levers = {
        "decode_without_total": {
            "status": "proposed", "lane": "kernels", "phase": "decode_p",
            "regime": "decode b16", "est_gain_pct": 20, "source": "winner",
        },
    }
    wr = {"prefill_share": 0.60, "shares": {"16": 0.60}}
    ranked = _by_lever(_stub_rank_orchestrator(levers, wr).rank(rows))
    assert ranked["decode_without_total"]["score"] == pytest.approx(round(0.20 * (10.0 / 20.0) * 0.40, 5), abs=1e-5)

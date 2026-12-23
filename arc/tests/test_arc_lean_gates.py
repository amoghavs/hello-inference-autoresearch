"""Tests for Arc Lean gates: Noise-Aware Pareto judge, conditional paired A/B, Tier-0 negctl preflight, and free local retries."""
from __future__ import annotations

from collections import defaultdict
import importlib.util
from pathlib import Path
import sys
from types import ModuleType

import pytest

from arc import lean_gates as lg, review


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


def test_is_tier0_local_failure_matches_zero_gpu_preflight_errors_only():
    for reason in (
        "RuntimeError: Tier-0 pytest failed (rc=1): AssertionError",
        "RuntimeError: Tier-0 131K load/graph smoke failed (rc=1): graph capture failed",
        "Tier-0 negctl preflight failed: runtime KV/graph files changed without .patch",
        "ValueError: Unsupported keys in arc_engine.json: 'enable_overlap'",
        "ValueError: Invalid arc_engine.json syntax",
    ):
        assert lg.is_tier0_local_failure(reason) is True
        assert lg.is_tier0_local_failure({"verdict": "failed", "reason": reason}) is True

    # Explicit flags also trigger detection
    assert lg.is_tier0_local_failure({"verdict": "failed", "tier0_local_failure": True, "reason": "custom"}) is True
    assert lg.is_tier0_local_failure({"verdict": "failed", "failure_kind": "tier0_failed", "reason": "custom"}) is True

    # Non-Tier-0 failures and non-failed verdicts must NOT be treated as free Tier-0 retries
    assert lg.is_tier0_local_failure({"verdict": "failed", "reason": "OutOfMemoryError during full eval"}) is False
    assert lg.is_tier0_local_failure({"verdict": "failed", "reason": "max_iterations reached"}) is False
    assert lg.is_tier0_local_failure({"verdict": "confirmed", "reason": "Tier-0 pytest failed"}) is False
    assert lg.is_tier0_local_failure({"verdict": "rejected", "reason": "p90 TTFT regression"}) is False
    assert lg.is_tier0_local_failure(None) is False


def test_tier0_free_retries_limit_and_charged_gate_attempts(monkeypatch):
    monkeypatch.delenv("ARC_TIER0_FREE_RETRIES", raising=False)
    assert lg.tier0_free_retries_limit() == 2
    assert lg.tier0_free_retries_limit({"ARC_TIER0_FREE_RETRIES": "0"}) == 0
    assert lg.tier0_free_retries_limit({"ARC_TIER0_FREE_RETRIES": "3"}) == 3
    assert lg.tier0_free_retries_limit({"ARC_TIER0_FREE_RETRIES": "not-an-int"}) == 2

    recs = [
        {"kind": "gate_requested", "request": "g-1", "agent": "a"},
        {"kind": "gate_verdict", "request": "g-1", "agent": "a", "verdict": "failed",
         "reason": "RuntimeError: Tier-0 pytest failed (rc=1)"},
        {"kind": "gate_requested", "request": "g-2", "agent": "a"},
        {"kind": "gate_verdict", "request": "g-2", "agent": "a", "verdict": "failed",
         "reason": "ValueError: Unsupported keys in arc_engine.json: 'enable_overlap'"},
        {"kind": "gate_requested", "request": "g-3", "agent": "a"},
        {"kind": "gate_verdict", "request": "g-3", "agent": "a", "verdict": "failed",
         "reason": "RuntimeError: Tier-0 131K load/graph smoke failed (rc=1)"},
    ]
    # First 2 Tier-0 failures are free; the 3rd exhausts the free cap and counts as 1 charged attempt
    assert lg.charged_gate_attempts(recs, "a", free_retries=2) == (1, 2)
    assert lg.charged_gate_attempts(recs, "a", free_retries=0) == (3, 0)

    v1 = lg.annotate_tier0_retry(
        {"verdict": "failed", "reason": "RuntimeError: Tier-0 pytest failed (rc=1)"},
        prior_free_used=0,
        max_iterations=2,
        free_retries=2,
    )
    assert v1["tier0_local_failure"] is True
    assert v1["tier0_free_retry"] is True
    assert v1["tier0_free_retries_used"] == 1
    assert v1["tier0_free_retries_remaining"] == 1
    assert "not charged to max_iterations" in v1["reason"]
    assert "FREE local Tier-0 fix retry" in v1["next"]

    v3 = lg.annotate_tier0_retry(
        {"verdict": "failed", "reason": "RuntimeError: Tier-0 pytest failed (rc=1)"},
        prior_free_used=2,
        max_iterations=2,
        free_retries=2,
    )
    assert v3["tier0_free_retry"] is False
    assert v3["tier0_free_retries_remaining"] == 0


def test_orchestrator_grants_two_free_tier0_retries_before_charging_max_iterations(tmp_path, monkeypatch):
    if importlib.util.find_spec("scipy") is None:
        scipy_mod = ModuleType("scipy")
        opt_mod = ModuleType("scipy.optimize")
        opt_mod.least_squares = lambda *a, **k: None
        scipy_mod.optimize = opt_mod
        monkeypatch.setitem(sys.modules, "scipy", scipy_mod)
        monkeypatch.setitem(sys.modules, "scipy.optimize", opt_mod)

    from arc.orchestrator import Orchestrator, SpoolRefused
    from arc.spec import RunSpec

    monkeypatch.setenv("ARC_TIER0_FREE_RETRIES", "2")
    o = object.__new__(Orchestrator)
    o.dir, o.rid = tmp_path, "tier0-free-retry-test"
    o.spec = RunSpec(model="example/model", workload={"conc": [8]})
    o.spec.lanes.max_iterations = 2
    o.events, o.states, o.gate_threads = defaultdict(list), {}, {}
    o.rec = lambda stream, kind, **kw: o.events[stream].append(dict(kind=kind, **kw))
    o.read = lambda stream: list(o.events[stream])
    o.lever_states = lambda: o.states
    o.set_lever = lambda name, status, **kw: o.states.update({name: dict(status=status, **kw)})
    o.guard = o.alert_spend = lambda: None
    o.ingest_spools = o.serve_jobs = o.serve_kar = o._reap_gates = lambda: None
    o._max_parallel_gates = lambda: 1
    monkeypatch.setattr(review, "record_acceptances", lambda rid: [])

    start = dict(agent="lane-a", lane="kernels", worktree=str(tmp_path), lever="L", branch="run/b")
    # 2 prior Tier-0 local failures (should both be free -> 0 charged attempts)
    o.rec("gate", "gate_requested", request="g-1", **start)
    o.rec("gate", "gate_verdict", request="g-1", agent="lane-a", verdict="failed",
          reason="RuntimeError: Tier-0 pytest failed (rc=1)")
    o.rec("gate", "gate_requested", request="g-2", **start)
    o.rec("gate", "gate_verdict", request="g-2", agent="lane-a", verdict="failed",
          reason="ValueError: Unsupported keys in arc_engine.json: 'enable_overlap'")

    # 3rd and 4th requests are the 2 real charged gates (both allowed!)
    ran: list[str] = []

    def fake_run_gate(req: dict) -> dict:
        ran.append(req["request"])
        v = {"kind": "gate_verdict", "request": req["request"], "agent": req["agent"],
             "verdict": "rejected", "reason": "slower on full eval"}
        o.events["gate"].append(v)
        return v

    o.run_gate = fake_run_gate
    o.rec("gate", "gate_requested", request="g-3", **start)
    o.rec("gate", "gate_requested", request="g-4", **start)
    o.rec("gate", "gate_requested", request="g-5", **start)
    o.serve_requests()

    assert ran == ["g-3", "g-4"]
    last = o.read("gate")[-1]
    assert last["request"] == "g-5" and last["reason"] == "max_iterations reached"

    # Spool validation also refuses once 2 real attempts are charged
    with pytest.raises(SpoolRefused, match="max_iterations"):
        o._validate("lane-a", start, 6, dict(seq=6, cmd="gate", args={}), "g-6")


def test_common_brief_instructs_local_smoke_before_gate():
    brief = (Path(__file__).resolve().parents[1] / "briefs" / "_common.md").read_text(encoding="utf-8")
    assert "--smoke-only" in brief
    assert "local_gpu_job" in brief

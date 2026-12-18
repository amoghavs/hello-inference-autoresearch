"""End-to-end verification tests for Arc's Self-Evolving Architect (Phases 1, 2, 3).

Verifies:
  1. Phase 1 (`arc.live.sol_watch` + `arc.live.watch` + `arc.live.loop`):
     - Absolute Speed-of-Light & structural triggers fire even on completely flat traffic (zero KS-drift).
     - `Watch.ingest` emits `sol_alert` and `code_evolution` proposals after hysteresis.
  2. Phase 2 (`arc.researcher` + `arc.architect`):
     - Zero-secret read-only ResearchAgent validates URLs & caches cited technical briefs.
     - Offline replay on REAL pre-turbo autonomous Qwen4 R18 telemetry (`9,668 tok/s`, `0%` hit,
       eager prefill host gap, `c=1 AL=2.1` vs `c=16 AL=1.0`) independently triggers
       `CACHE_REGIME_MISMATCH`, `GRAPH_COVERAGE_COLLAPSE`, `SPECDEC_BATCH_COLLAPSE`,
       and `SOL_GAP_SUSTAINED`, throttles micro-kernel lanes, and synthesizes compound campaigns
       with ZERO model-specific cheat codes.
     - Non-monotonic valley-crossing (`evaluate_valley_unlock`) catches a `9.7k -> 7.2k` prefix-cache
       valley (`hit 0% -> 58.6%`, clean GSM8K), stages it instead of rejecting, and queues Step B
       (graphed prefill) branched directly off Step A's commit.
  3. Phase 3 (`arc.meta_learner` + `arc.rule_engine` + `state/playbooks.json`):
     - Versioned mutable playbook store loads, matches by architecture features & triggers, records
       outcomes, promotes newly confirmed >= +5% discoveries, and self-updates rules via KB replay gate.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from arc import architect, meta_learner, researcher, rule_engine
from arc.live import sol_watch


def test_phase1_sol_watch_fires_on_flat_traffic_and_escalates_to_code_evolution():
    """Even with flat traffic (zero KS-drift), low SoL / eager prefills / cache mismatch escalate to Tier 2."""
    signals = sol_watch.extract_engine_signals(
        live_metrics={
            "metrics": {
                "forward_passes": {
                    "prefill_cuda_graph": 12,
                    "prefill_none": 480,
                    "decode_cuda_graph": 9000,
                    "decode_none": 0,
                },
                "gpu_execution_s": {"prefill": 120.0, "decode": 180.0},
                "kv_slab_use": 0.12,
                "cached_token_share": 0.0,
            },
            "families": {"resin:prefix_cache_evictions_total": 0},
        },
        step_profile={
            "regimes": [{"batch": 1, "wall_ms": 7.5}, {"batch": 16, "wall_ms": 18.5, "gpu_busy_ms": 17.0}],
            "prefill": {"tokens": 8192, "wall_ms": 494.5, "gpu_busy_ms": 278.9, "kernels": [{"calls": 1800}]},
        },
        points=[
            {"conc": 1, "tput_per_gpu": 1953.0, "p90_intvty": 256.1, "p50_ttft": 0.25, "p90_ttft": 0.30, "cache_hit_rate": 0.0, "acceptance_length": 2.09},
            {"conc": 16, "tput_per_gpu": 9668.1, "p90_intvty": 73.2, "p50_ttft": 0.22, "p90_ttft": 0.45, "cache_hit_rate": 0.0, "acceptance_length": 1.0},
        ],
        ref_points=[
            {"conc": 1, "tput_per_gpu": 2813.2, "p90_intvty": 331.6, "p50_ttft": 0.094, "cache_hit_rate": 0.172},
            {"conc": 16, "tput_per_gpu": 14146.4, "p90_intvty": 94.4, "p50_ttft": 0.116, "cache_hit_rate": 0.466},
        ],
    )
    ev = sol_watch.evaluate_sol_window(signals, model_id="generic-hybrid-35b", hw_name="H200", gpus=1)
    codes = set(ev["trigger_codes"])
    assert "GRAPH_COVERAGE_COLLAPSE" in codes
    assert "CACHE_REGIME_MISMATCH" in codes
    assert "SPECDEC_BATCH_COLLAPSE" in codes
    assert "SOL_GAP_SUSTAINED" in codes
    assert ev["escalation"] == "tier2_code_evolution"
    assert ev["requires_code_evolution"] is True

    # Hysteresis: window 1 records sol_window only; window 2 emits sol_alert + code_evolution proposal
    st = sol_watch.SoLWatchState()
    st, evs1 = sol_watch.step_sol_watch(st, ev, parent_run="r-test", window_id="w1", hysteresis_windows=2)
    assert not any(e["kind"] == "proposal" for e in evs1)
    st, evs2 = sol_watch.step_sol_watch(st, ev, parent_run="r-test", window_id="w2", hysteresis_windows=2)
    assert any(e["kind"] == "sol_alert" for e in evs2)
    props = [e["item"] for e in evs2 if e["kind"] == "proposal"]
    assert len(props) == 1
    assert props[0]["kind"] == "code_evolution"
    assert props[0]["action"] == "launch_code_evolution"


def test_phase2_architect_offline_replay_on_pre_turbo_r18_and_valley_crossing(tmp_path: Path, monkeypatch):
    """Chief Architect independently diagnoses pre-turbo R18 bottlenecks & crosses the prefix-cache valley."""
    monkeypatch.setattr(architect.ledger, "ROOT", tmp_path)
    base_r18 = {
        "points": [
            {"conc": 1, "tput_per_gpu": 1953.0, "p90_intvty": 256.11, "p50_ttft": 0.18, "p90_ttft": 0.21, "cache_hit_rate": 0.0, "acceptance_length": 2.09},
            {"conc": 8, "tput_per_gpu": 6663.6, "p90_intvty": 103.59, "p50_ttft": 0.20, "p90_ttft": 0.35, "cache_hit_rate": 0.0, "acceptance_length": None},
            {"conc": 16, "tput_per_gpu": 9668.1, "p90_intvty": 73.22, "p50_ttft": 0.24, "p90_ttft": 0.42, "cache_hit_rate": 0.0, "acceptance_length": None},
        ],
        "step": {
            "regimes": [{"batch": 1, "wall_ms": 6.8}, {"batch": 16, "wall_ms": 14.5}],
            "prefill": {"tokens": 8192, "wall_ms": 494.5, "gpu_busy_ms": 278.9, "kernels": [{"calls": 2200}]},
        },
    }
    ref_vllm = {
        "points": [
            {"conc": 1, "tput_per_gpu": 2813.2, "p90_intvty": 331.62, "p50_ttft": 0.094, "cache_hit_rate": 0.172},
            {"conc": 8, "tput_per_gpu": 10328.1, "p90_intvty": 140.03, "p50_ttft": 0.113, "cache_hit_rate": 0.436},
            {"conc": 16, "tput_per_gpu": 14146.4, "p90_intvty": 94.42, "p50_ttft": 0.116, "cache_hit_rate": 0.466},
        ]
    }
    diag = architect.diagnose_full_stack(
        model_id="Qwen/Qwen4-35B-A3B-FP8",
        hw_name="H200",
        gpus=1,
        model_features=["moe", "recurrent_state", "prefix_state", "sparse_attention", "drafter", "single_gpu"],
        baseline_result=base_r18,
        reference_result=ref_vllm,
        workload_regime={"bound": "decode", "prefill_share": 0.38, "decode_share": 0.62},
        recent_rounds=[{"round": 19, "integration": {}}, {"round": 20, "integration": {}}],
    )
    assert diag["needs_architect_intervention"] is True
    assert diag["throttle_micro_kernels"] is True
    assert diag["lane_weights"]["kernels"] < 0.5
    assert diag["lane_weights"]["sched"] > 2.0
    assert diag["lane_weights"]["step"] > 2.0
    assert diag["lane_weights"]["specdec"] > 2.0

    # Mock research + deterministic architect planning (zero network)
    brief = researcher.research_bottleneck(
        rid="test-run",
        topic="piecewise prefill CUDA graphs and recurrent state prefix checkpointing",
        bottleneck_summary="0% hit on recurrent model and 44% eager prefill host gap",
        model_features=["recurrent_state", "sparse_attention"],
        mock=True,
        out_dir=tmp_path / "research",
    )
    assert brief["techniques"] and all(t["source_url"].startswith("https://") for t in brief["techniques"])

    plan = architect.plan_round(
        rid="test-arch-r18",
        checkout=tmp_path,
        diagnosis=diag,
        use_web_research=True,
        use_llm_architect=False,
        mock=True,
    )
    lanes = {p["lane"] for p in plan["proposals"]}
    assert {"sched", "step", "specdec"} <= lanes
    assert any(p.get("allow_valley_dip") for p in plan["proposals"])

    # Non-monotonic valley crossing: Step A enables prefix cache (0% -> 58.6% hit) but eager tails drop c16 to 7.2k
    cand_valley = {
        "points": [
            {"conc": 1, "tput_per_gpu": 1835.2, "p90_intvty": 250.0, "p50_ttft": 0.363, "p90_ttft": 0.39, "cache_hit_rate": 0.25, "acceptance_length": 2.05},
            {"conc": 16, "tput_per_gpu": 7202.7, "p90_intvty": 42.71, "p50_ttft": 0.255, "p90_ttft": 0.38, "cache_hit_rate": 0.5864, "acceptance_length": 1.0},
        ]
    }
    greedy_reject = {"verdict": "rejected", "reason": "p90 interactivity -25.1%; p90 TTFT regressed >10%", "blocked": []}
    vu = architect.evaluate_valley_unlock(
        baseline_result=base_r18,
        candidate_result=cand_valley,
        judge_verdict=greedy_reject,
    )
    assert vu is not None
    assert vu["valley_unlock"] is True
    assert vu["unlock_kind"] == "cache_hit_unlock"
    assert vu["hit_delta_pp"] > 50.0
    assert vu["followup"]["lane"] == "step"

    # Must NEVER valley-stage if accuracy or reliability was blocked!
    blocked_reject = {"verdict": "rejected", "reason": "accuracy failed", "blocked": ["accuracy -2.5 pts"]}
    assert architect.evaluate_valley_unlock(
        baseline_result=base_r18,
        candidate_result=cand_valley,
        judge_verdict=blocked_reject,
    ) is None


def test_phase3_meta_learner_playbooks_promotion_and_rule_self_update(tmp_path: Path):
    """Meta-Learner promotes >= +5% confirmed discoveries and updates rules via KB-gated retrospective."""
    pb_path = tmp_path / "playbooks.json"
    rules_path = tmp_path / "rules.json"

    pbs = meta_learner.matching_playbooks(
        features=["recurrent_state", "drafter"],
        trigger_codes=["CACHE_REGIME_MISMATCH", "GRAPH_COVERAGE_COLLAPSE"],
        path=pb_path,
    )
    top_ids = [p["id"] for p in pbs[:3]]
    assert "pb_recurrent_state_prefix_checkpointing" in top_ids
    assert "pb_piecewise_or_bucketed_prefill_graphs" in top_ids

    rep = meta_learner.retrospect_round(
        rid="test-meta-run",
        round_no=4,
        diagnosis={
            "model_features": ["recurrent_state", "sparse_attention"],
            "trigger_codes": ["CACHE_REGIME_MISMATCH", "GRAPH_COVERAGE_COLLAPSE"],
            "plateau_rounds": 3,
        },
        verdicts=[
            {
                "lever": "Piecewise prefill CUDA graphs across variable token buckets",
                "lane": "step",
                "verdict": "confirmed",
                "commit": "abcdef123456",
                "reason": "p90 interactivity +41.2%",
                "perf": {"delta_pct": 41.2, "phase": "prefill"},
            }
        ],
        all_gate_verdicts=[
            {"lane": "kernels", "verdict": "neutral"},
            {"lane": "kernels", "verdict": "rejected"},
            {"lane": "kernels", "verdict": "neutral"},
        ],
        rules_path=rules_path,
        playbooks_path=pb_path,
    )
    assert len(rep["promoted_playbooks"]) == 1
    plateau = next(u for u in rep["rule_updates"] if u["rule_id"] == "architect_plateau_rounds")
    assert not plateau["accepted"] and plateau["gate"]["reason"] == "no_evaluator"
    assert rule_engine.get_rule("architect_plateau_rounds", path=rules_path) == 2
    assert rule_engine.get_rule("throttle_micro_kernels_under_macro_blockers", path=rules_path) is True

    # Confirm promoted playbook is persisted in JSON store
    saved = json.loads(pb_path.read_text(encoding="utf-8"))
    assert any(pb["id"] == rep["promoted_playbooks"][0] for pb in saved["playbooks"])


def test_neon_agy_worker_backend_and_stream_parser(tmp_path: Path, monkeypatch) -> None:
    from arc import agents, sandbox

    monkeypatch.delenv("ARC_AGENT_BACKEND", raising=False)
    binary = tmp_path / "agy"
    binary.touch()  # test backend selection independently of installed developer CLIs
    monkeypatch.setattr(agents, "agy_binary", lambda: str(binary))
    assert agents.active_backend() == "agy"

    settings_p = agents.agy_settings_file(tmp_path / "ro.json", read_only=True, clone=tmp_path / "clone")
    cfg = json.loads(settings_p.read_text())
    assert "write_file(*)" in cfg["permissions"]["deny"]
    assert "command(*)" in cfg["permissions"]["deny"]

    argv = agents.agy_argv("Say OK", read_only=True, add_dir=tmp_path, settings_path=settings_p)
    assert "--output-format" in argv and "stream-json" in argv
    assert "--dangerously-skip-permissions" in argv
    assert any(a.startswith("--print=") for a in argv)

    bwrap_cmd = sandbox.build([], [tmp_path], tmp_path, ["/usr/bin/true"], {"HOME": str(tmp_path)}, allow_net=True)
    assert "--unshare-net" not in bwrap_cmd
    assert "/etc/resolv.conf" in bwrap_cmd

    rid = "test-agy-stream"
    ag = "lane-1"
    monkeypatch.setattr(agents, "ROOT", tmp_path)
    ad = tmp_path / "runs" / rid / "agents" / ag
    ad.mkdir(parents=True, exist_ok=True)
    (ad / "stream.jsonl").write_text("\n".join([
        json.dumps({"event": "init", "conversation_id": "conv-abc"}),
        json.dumps({"event": "step_update", "step_update": {"state": "DONE", "step_type": "view_file"}}),
        json.dumps({"event": "step_update", "step_update": {"state": "DONE", "step_type": "agent_response"}}),
        json.dumps({"event": "result", "result": {"conversation_id": "conv-abc", "status": "SUCCESS", "response": "READY\n", "num_turns": 2}}),
    ]))
    out = agents.outcome(rid, ag)
    assert out["subtype"] == "success"
    assert out["turns"] == 2
    assert out["tool_calls"] == 1
    assert "READY" in (out["result"] or "")
    assert agents.result_text(rid, ag) == "READY\n"
    assert agents.session_id(rid, ag) == "conv-abc"


def test_neon_agy_live_smoke(tmp_path: Path) -> None:
    """Verify headless `agy` (Neon) executes cleanly via agy_argv + agy_settings_file and emits valid stream-json."""
    import subprocess
    from arc import agents

    if not Path(agents.agy_binary()).is_file():
        return
    settings_p = agents.agy_settings_file(tmp_path / "agy_settings.json", read_only=True)
    cmd = agents.agy_argv(
        "Reply with exactly NEON_WORKER_OK",
        read_only=True,
        settings_path=settings_p,
    )
    env = {
        k: v for k, v in os.environ.items()
        if k not in ("ARC_OPERATOR_SECRET", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "ANTHROPIC_API_KEY")
    }
    proc = subprocess.run(cmd, cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, f"agy failed rc={proc.returncode}: {(proc.stderr or proc.stdout)[-600:]}"
    assert '"event":"result"' in proc.stdout and "NEON_WORKER_OK" in proc.stdout


def test_extract_agy_response_formats() -> None:
    from arc import agents

    assert agents.extract_agy_response('{"response": "FLAT"}') == "FLAT"
    assert agents.extract_agy_response('{"result": {"response": "NESTED"}}') == "NESTED"
    ndjson = '\n'.join([
        '{"event":"init","conversation_id":"c1"}',
        '{"event":"step_update","step_update":{"state":"DONE","step_type":"tool"}}',
        '{"event":"result","result":{"status":"SUCCESS","response":"STREAM_JSON"}}',
    ])
    assert agents.extract_agy_response(ndjson) == "STREAM_JSON"
    assert agents.extract_agy_response("PLAIN_TEXT") == "PLAIN_TEXT"


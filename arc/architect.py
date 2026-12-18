"""Arc Chief Architect — Holistic Full-Stack Strategist & Non-Monotonic Valley-Crossing Planner.

Sits above Arc's specialist lanes (`kernels`, `step`, `sched`, `runtime`, `specdec`, `arith`)
so the system reasons like a world-class GPU/inference architect instead of isolated micro-tuners:

  1. Full-Stack Telemetry Diagnosis (`diagnose_full_stack`):
     Unifies `arc.live.sol_watch` (hardware SoL gaps, graph coverage, host launch gap, cache hit
     gap, SpecDec batch collapse), time accounting (prefill vs decode share), model feature tags,
     and recent round ROI into one coherent system picture.

  2. Strategic Planning + Literature Research (`plan_round`):
     Matches open structural blockers against versioned general playbooks (`state/playbooks.json`),
     dispatches `arc.researcher` for live web literature when hitting plateaus or novel bottlenecks,
     and optionally runs a read-only LLM Chief Architect over the live codebase + profiler dossier
     to synthesize concrete single-step or 2-step compound campaigns.

  3. Non-Monotonic Valley-Crossing (`evaluate_valley_unlock`):
     When Step A achieves a major structural counter unlock (e.g., prefix cache hit jumps +25 pp,
     or high-concurrency SpecDec AL jumps +0.4) while temporarily exposing a secondary bottleneck
     (e.g., eager short-prefill launch latency), marks the commit `valley_staged` instead of
     poisoning KB with a greedy rejection, diagnoses the exposed secondary bottleneck, and spawns
     Step B branched directly off Step A's commit for joint gating.

ZERO model-specific cheat codes — 100% first-principles telemetry, architecture features, and
live codebase/literature reasoning.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from arc import accounting, agents, ledger, researcher, rule_engine
from arc.live import sol_watch

ROOT = Path(__file__).resolve().parents[1]
from arc import env as arc_env

AGY_BIN = arc_env.cli_bin("agy", "ARC_AGY")
CLAUDE_BIN = arc_env.cli_bin("claude", "ARC_CLAUDE")


def diagnose_full_stack(
    *,
    model_id: str,
    hw_name: str,
    gpus: int,
    model_features: list[str] | None = None,
    baseline_result: dict[str, Any] | None = None,
    reference_result: dict[str, Any] | None = None,
    live_metrics: dict[str, Any] | None = None,
    accounting_rows: list[dict[str, Any]] | None = None,
    workload_regime: dict[str, Any] | None = None,
    recent_rounds: list[dict[str, Any]] | None = None,
    gate_verdicts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Synthesize a unified full-stack systems diagnosis from raw run telemetry."""
    base = baseline_result or {}
    ref = reference_result or {}
    feats = sorted(set(model_features or []))

    sig = sol_watch.extract_engine_signals(
        live_metrics=live_metrics,
        step_profile=base.get("step"),
        points=base.get("points") or [],
        ref_points=ref.get("points") or [],
    )
    # Fill prefill_gpu_share from workload_regime when live Prometheus metrics aren't attached
    if sig.get("prefill_gpu_share") is None and isinstance(workload_regime, dict):
        ps = workload_regime.get("prefill_share")
        if isinstance(ps, (int, float)):
            sig["prefill_gpu_share"] = round(float(ps), 4)

    sol_eval = sol_watch.evaluate_sol_window(
        sig,
        model_id=model_id,
        hw_name=hw_name,
        gpus=gpus,
    )

    # Detect plateau: consecutive recent rounds with zero confirmed merges
    rounds = list(recent_rounds or [])
    plateau_rounds = 0
    for rd in reversed(rounds):
        integ = rd.get("integration") or {}
        if integ.get("merged"):
            break
        plateau_rounds += 1

    # Count recent lane attempts & outcomes to detect micro-kernel tunnel vision
    recent_lane_counts: dict[str, int] = {}
    recent_lane_wins: dict[str, int] = {}
    for v in (gate_verdicts or [])[-12:]:
        ln = str(v.get("lane") or "unknown")
        recent_lane_counts[ln] = recent_lane_counts.get(ln, 0) + 1
        if v.get("verdict") == "confirmed":
            recent_lane_wins[ln] = recent_lane_wins.get(ln, 0) + 1

    # Determine dominant phase & macro bottleneck class
    trigger_codes = list(sol_eval.get("trigger_codes") or [])
    prefill_share = float(sig.get("prefill_gpu_share") or 0.0)
    macro_blockers: list[str] = []
    for t in sol_eval.get("triggers") or []:
        if t.get("structural"):
            macro_blockers.append(f"{t['code']}: {t['summary']}")

    # Dynamic lane boost/throttle weights (purely from measured bottleneck attribution!)
    lane_weights: dict[str, float] = {
        "sched": 1.0,
        "step": 1.0,
        "runtime": 1.0,
        "specdec": 1.0,
        "kernels": 1.0,
        "arith": 1.0,
    }
    if "CACHE_REGIME_MISMATCH" in trigger_codes:
        lane_weights["sched"] *= 2.4
        lane_weights["runtime"] *= 1.8
    if "GRAPH_COVERAGE_COLLAPSE" in trigger_codes:
        lane_weights["step"] *= 2.4
        lane_weights["runtime"] *= 1.8
    if "SPECDEC_BATCH_COLLAPSE" in trigger_codes:
        lane_weights["specdec"] *= 2.2
        lane_weights["step"] *= 1.4
    if "CONTEXT_ENVELOPE_OVERFLOW" in trigger_codes:
        lane_weights["step"] *= 1.6
        lane_weights["sched"] *= 1.6

    # Throttle single-op decode micro-kernel lane if macro prefill/cache/specdec blockers dominate
    throttle_micro = bool(
        rule_engine.get_rule("throttle_micro_kernels_under_macro_blockers", True)
        and (
            {"CACHE_REGIME_MISMATCH", "GRAPH_COVERAGE_COLLAPSE", "SPECDEC_BATCH_COLLAPSE"} & set(trigger_codes)
        )
        and (prefill_share >= 0.25 or (sig.get("ref_tput_gap_pct") or 0.0) >= 15.0)
    )
    if throttle_micro:
        lane_weights["kernels"] = 0.45

    return {
        "model": model_id,
        "hardware": f"{gpus}x {hw_name}",
        "model_features": feats,
        "sol_evaluation": sol_eval,
        "signals": sig,
        "trigger_codes": trigger_codes,
        "macro_blockers": macro_blockers,
        "plateau_rounds": plateau_rounds,
        "recent_lane_counts": recent_lane_counts,
        "recent_lane_wins": recent_lane_wins,
        "throttle_micro_kernels": throttle_micro,
        "lane_weights": {k: round(v, 3) for k, v in lane_weights.items()},
        "top_accounting_gaps": sorted(
            [r for r in (accounting_rows or []) if not r.get("total") and (r.get("gap_ms") or 0) > 0],
            key=lambda r: -float(r.get("gap_ms") or 0.0),
        )[:6],
        "needs_architect_intervention": bool(
            macro_blockers
            or "SOL_GAP_SUSTAINED" in trigger_codes
            or plateau_rounds >= int(rule_engine.get_rule("architect_plateau_rounds", 2))
            or (sig.get("ref_tput_gap_pct") or 0.0) >= 15.0
        ),
    }


def _extract_json_block(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    blocks = re.findall(r"```json\s*(\{.*?\})\s*```", text, re.S)
    for raw in reversed(blocks):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


ACCOUNTING_PHASES = (*accounting.LANE_OF, "step")


def accounting_phase(phase: str | None, lane: str) -> str:
    """Step is the aggregate decode row. Speculative decoding is a lane, not a phase."""
    value = str(phase or "").strip().casefold()
    if value in ("decode", "specdec"):
        return "step"
    return next((p for p in ACCOUNTING_PHASES if p.casefold() == value),
                "prefill" if lane == "sched" else "step")


def _build_architect_prompt(
    diagnosis: dict[str, Any],
    playbooks: list[dict[str, Any]],
    research_md: str,
    existing_levers: list[str] | dict[str, list[str]],
    rejected_summary: list[str],
) -> str:
    groups = existing_levers if isinstance(existing_levers, dict) else {"open": existing_levers}
    inventory = "\n".join(f"- {status.capitalize()} levers: {', '.join(groups.get(status) or []) or 'none'}"
                          for status in ("merged", "open", "rejected"))
    sig = diagnosis.get("signals") or {}
    sol = diagnosis.get("sol_evaluation") or {}
    pb_lines = "\n".join(
        f"- [{p.get('id')}] ({', '.join(p.get('features') or ['general'])}): {p.get('pattern')} | Trigger: {p.get('trigger')}"
        for p in playbooks[:10]
    )
    return f"""You are Arc's Chief GPU Kernel, Serving-Systems & Inference Economics Architect — combining the
deepest first-principles mastery of:
  - **Tri Dao** (IO-aware SRAM/HBM kernel design, FlashAttention/SSM/GDN fusion, minimizing HBM round-trips & launch overhead)
  - **Lianmin Zheng** (SGLang RadixAttention/prefix-tree reuse, zero-overhead overlap scheduling, breakable/piecewise CUDA graphs, hybrid recurrent+KV state checkpointing)
  - **Dylan Patel** (hardware Speed-of-Light roofline economics, $/1M tokens, Amdahl's Law prioritization — attacking the 20-60% macro cliffs first)
  - **Horace He** (PyTorch/CUDA compilation, torch.inference_mode & graph-capture invariants, host-dispatch elimination, exact roofline forensics)
  - **Vijay Thakker** (CUTLASS / Hopper wgmma / TMA / persistent kernels, split-K & tile sizing for small-M MoE/GEMM, PDL griddepcontrol)

You have READ-ONLY access to this engine repository (both Rust core and Python/Triton/CUDA runners).
Inspect the actual source files directly, analyze the measured telemetry and prior lane failure reports
from first principles, and design the highest-leverage next optimization campaign(s) to push the engine
to **absolute hardware Speed-of-Light** (crushing the reference engine is ONLY an intermediate sanity waypoint, NEVER the goal!).

## Full-Stack Measured Telemetry & Hardware Roofline
- Model: {diagnosis.get('model')} ({diagnosis.get('hardware')})
- Architecture Features: {', '.join(diagnosis.get('model_features') or [])}
- Hardware Roofline Floor: {json.dumps(sol.get('hardware') or {})}
- Hardware SoL Efficiency: {json.dumps(sol.get('efficiency') or {})}
- Top Accounting Gaps Above Silicon Floor (ms): {json.dumps(diagnosis.get('top_accounting_gaps') or [])}
- Throughput (max conc c={sig.get('max_conc')}): {sig.get('tput_per_gpu')} tok/s/GPU vs ref {sig.get('ref_tput_per_gpu')} (gap: {sig.get('ref_tput_gap_pct')}%)
- p90 Interactivity: {sig.get('p90_intvty')} vs ref {sig.get('ref_p90_intvty')} | TTFT p50/p90: {sig.get('p50_ttft_ms')} / {sig.get('p90_ttft_ms')} ms (ref p50: {sig.get('ref_p50_ttft_ms')} ms)
- Cache Hit Rate: {sig.get('cache_hit_rate')} vs expected/ref {sig.get('expected_reuse_share')} (gap: {sig.get('cache_hit_gap_pp')} pp, evictions: {sig.get('evictions')})
- Prefill Graph Coverage: {sig.get('prefill_graph_coverage')} ({sig.get('prefill_cuda_graph_passes')} graphed vs {sig.get('prefill_eager_passes')} eager)
- Prefill Step Profile: wall={sig.get('prefill_wall_ms')} ms, gpu_busy={sig.get('prefill_gpu_busy_ms')} ms, host_gap={sig.get('prefill_host_gap_frac')}, launches={sig.get('prefill_kernel_launches')}
- Decode Step Profile: b1={sig.get('b1_decode_ms')} ms, b16={sig.get('b16_decode_ms')} ms, prefill_gpu_share={sig.get('prefill_gpu_share')}
- SpecDec Acceptance Length: c=1={sig.get('c1_acceptance_length')} vs high-c={sig.get('high_c_acceptance_length')}
- Active Structural & SoL Triggers: {', '.join(diagnosis.get('trigger_codes') or ['none'])}
- Plateau rounds without confirmed merge: {diagnosis.get('plateau_rounds')}

## Macro Blockers Detected
{chr(10).join('- ' + b for b in (diagnosis.get('macro_blockers') or ['None']))}

## General Systems Playbooks Available (Versioned Store)
{pb_lines or '(none)'}

{research_md}

## Recently Attempted / Existing Levers & Diagnostic Failure Forensics (Learn & Never Repeat Dead Ends!)
{inventory}
- Recent rejections & lane reports: {'; '.join(rejected_summary[-10:]) if rejected_summary else 'none'}

## Rules of Engagement (Production-Grade Speed-of-Light Standards)
0. **Hardware Speed-of-Light is the ONLY finish line — NOT the reference engine!** Even when Resin already beats vLLM/SGLang, compute the exact milliseconds above the GPU silicon floor (`sol_decode_ms`, `sol_prefill_ms`, `top_accounting_gaps`) and target `>=80%` HBM3e bandwidth on decode, `>=72%` tensor-core compute on prefill, full-concurrency speculative acceptance, and near-zero launch/host/padding overhead.
1. **Inspect actual source files** (Rust core + Python runner + cache + scheduler + Triton/CUDA kernels) before proposing anything — cite exact file paths, line numbers, and constants.
2. **NEVER assume a 0% metric means "nothing to optimize" when the reference achieves >0% on the exact same workload!** If ref `cache_hit_rate` is e.g. 46% and ours is 0%, the workload DOES share prefixes — find out WHY our engine misses (block/checkpoint granularity larger than prompt length, alignment mismatch, hash/key mismatch, missing state snapshot, or disabled switch). **Never treat hardcoded constants (like block sizes, alignment intervals, or batch caps) as immutable!**
3. **Attack the largest remaining end-to-end Amdahl bottleneck first** (never waste a round on 0.1 ms micro-kernels while prefix cache hit lags reference by >20 pp, prefill has >100 ms excess over roofline, or batched speculative decoding is capped or stalled).
4. **Root-cause every prior miss:** read the lane diagnostic reports above carefully — if a previous attempt missed because of a specific constant, host sync, missing device continuation, or secondary bottleneck, explicitly fix THAT exact mechanism!
5. **Think in compound campaigns when an optimization crosses a valley:** if Step A unlocks a major counter (`cache_hit_rate`, `high_c_acceptance_length`, `prefill_graph_coverage`) while temporarily exposing a secondary bottleneck, declare `allow_valley_dip: true` and specify the exact paired Step B.
6. **Production-grade, general engineering only:** context-length-independent CUDA graphs, zero silent fallbacks, 0-ULP graph vs eager parity, `torch.inference_mode()` safety, planted-bug negative controls, clean full-size verification.
7. **Be surgical with your read budget:** inspect the 5–8 highest-leverage source files directly tied to the measured bottleneck, then emit your final ```json``` proposal promptly without exhaustive repo browsing.
8. Output strictly a ```json``` block:
```json
{{
  "macro_diagnosis": "Concise 2-4 sentence first-principles root cause analysis citing exact files/lines inspected",
  "proposals": [
    {{
      "lever": "Concise, concrete lever title (<=120 chars)",
      "lane": "sched|step|runtime|specdec|kernels|arith",
      "phase": "{'|'.join(ACCOUNTING_PHASES)}",
      "est_gain_pct": 25.0,
      "playbook_id": "optional matching playbook id or null",
      "allow_valley_dip": false,
      "valley_counter": "optional counter name e.g. cache_hit_rate | high_c_acceptance_length | prefill_graph_coverage",
      "followup_lever": "optional Step B lever title if Step A hits a valley",
      "followup_lane": "optional Step B lane",
      "brief_note": "Detailed, actionable architectural spec citing the exact files, invariants, and verification checks the coding lane should implement"
    }}
  ]
}}
```"""


def _deterministic_proposals_from_playbooks(
    diagnosis: dict[str, Any],
    playbooks: list[dict[str, Any]],
    existing_levers: set[str],
) -> list[dict[str, Any]]:
    """Synthesize general first-principles proposals directly from active structural triggers & playbooks.

    Used both as fast offline fallback (mock/unit tests) and to guarantee open structural blockers
    always have concrete high-leverage proposals even if the LLM architect times out.
    """
    codes = set(diagnosis.get("trigger_codes") or [])
    feats = set(diagnosis.get("model_features") or [])
    sig = diagnosis.get("signals") or {}
    pb_by_id = {p.get("id"): p for p in playbooks}
    out: list[dict[str, Any]] = []

    def _add(item: dict[str, Any]) -> None:
        if item["lever"] not in existing_levers and all(x["lever"] != item["lever"] for x in out):
            out.append(item)

    if "CACHE_REGIME_MISMATCH" in codes:
        is_rec = "recurrent_state" in feats or "prefix_state" in feats
        pb = pb_by_id.get("pb_recurrent_state_prefix_checkpointing") if is_rec else None
        hit_pct = round((sig.get("cache_hit_rate") or 0.0) * 100.0, 1)
        exp_pct = round((sig.get("expected_reuse_share") or 0.0) * 100.0, 1)
        if is_rec:
            _add({
                "lever": "Coupled recurrent + KV prefix state checkpointing and restore across shared prompt blocks",
                "lane": "sched",
                "phase": "prefill",
                "est_gain_pct": 35.0,
                "playbook_id": pb["id"] if pb else "pb_recurrent_state_prefix_checkpointing",
                "allow_valley_dip": True,
                "valley_counter": "cache_hit_rate",
                "followup_lever": "CUDA-graphed / piecewise prefill execution for short uncached tails and variable chunks",
                "followup_lane": "step",
                "brief_note": (
                    f"Measured prefix cache hit rate is {hit_pct}% vs {exp_pct}% reuse potential on a recurrent-state model. "
                    "Implement block-aligned (and/or prompt-end) coupled state checkpointing (recurrent hidden state + conv ring + KV pages) "
                    "in the model cache/runner so shared prefixes reuse computed state cleanly. Verify 0-ULP checkpoint/restore parity "
                    "and rollback safety. Note: if enabling prefix hits exposes eager short-tail prefill latency, this branch will be "
                    "valley-staged and immediately paired with graphed prefill capture."
                ),
            })
        else:
            _add({
                "lever": "Eliminate KV prefix eviction thrashing via larger safe KV pool / tiered cache retention",
                "lane": "sched",
                "phase": "prefill",
                "est_gain_pct": 22.0,
                "playbook_id": None,
                "allow_valley_dip": False,
                "brief_note": (
                    f"Measured cache hit rate {hit_pct}% lags expected {exp_pct}% with {sig.get('evictions')} evictions. "
                    "Audit KV slab utilization, cache publication granularity, and eviction policy to retain active prefix trees."
                ),
            })

    if "GRAPH_COVERAGE_COLLAPSE" in codes:
        pb = pb_by_id.get("pb_piecewise_or_bucketed_prefill_graphs")
        _add({
            "lever": "Piecewise / bucketed prefill CUDA graphs to eliminate eager Python dispatch floor",
            "lane": "step",
            "phase": "prefill",
            "est_gain_pct": 35.0,
            "playbook_id": pb["id"] if pb else "pb_piecewise_or_bucketed_prefill_graphs",
            "allow_valley_dip": False,
            "brief_note": (
                f"Measured prefill graph coverage={sig.get('prefill_graph_coverage')}, eager passes={sig.get('prefill_eager_passes')}, "
                f"prefill wall={sig.get('prefill_wall_ms')} ms vs GPU busy={sig.get('prefill_gpu_busy_ms')} ms "
                f"(host gap={sig.get('prefill_host_gap_frac')}, launches={sig.get('prefill_kernel_launches')}). "
                "Eliminate the eager Python/Triton launch floor by capturing CUDA graphs for prefill (short uncached suffix tails, "
                "chunked/bucketed token lengths, and mixed-batch partitioned dispatch or piecewise graphs around dynamic attention/recurrent ops). "
                "Verify exact eager == graph numerical parity."
            ),
        })

    if "SPECDEC_BATCH_COLLAPSE" in codes:
        pb = pb_by_id.get("pb_full_batch_specdec_scaling")
        _add({
            "lever": "Scale CUDA-graphed speculative decoding and fused verify/commit across full concurrency batch",
            "lane": "specdec",
            "phase": "step",
            "est_gain_pct": 30.0,
            "playbook_id": pb["id"] if pb else "pb_full_batch_specdec_scaling",
            "allow_valley_dip": True,
            "valley_counter": "high_c_acceptance_length",
            "followup_lever": "Fuse speculative verify/commit and widen decode MoE/attention kernels for full speculative row count",
            "followup_lane": "step",
            "brief_note": (
                f"Speculative acceptance length is {sig.get('c1_acceptance_length')} at c=1 but collapses to "
                f"{sig.get('high_c_acceptance_length')} at c={sig.get('max_conc')}. Extend graphed speculative draft+verify+commit "
                "across all active batch buckets and fuse verify/commit/MoE paths so multi-token acceptance scales to high concurrency "
                "without decode step blowup."
            ),
        })

    if "CONTEXT_ENVELOPE_OVERFLOW" in codes:
        _add({
            "lever": "Dynamic context-length graph buckets and sparse-attention width scaling for long prompts",
            "lane": "step",
            "phase": "attention",
            "est_gain_pct": 20.0,
            "playbook_id": None,
            "allow_valley_dip": False,
            "brief_note": (
                f"{(sig.get('context_overflow_share') or 0)*100:.1f}% of requests exceed captured graph width/context. "
                "Add context-width buckets or context-independent piecewise graphs so long prompts stay off the eager fallback path."
            ),
        })

    return out


def plan_round(
    *,
    rid: str,
    checkout: Path,
    diagnosis: dict[str, Any],
    existing_levers: list[str] | dict[str, list[str]] | None = None,
    rejected_summary: list[str] | None = None,
    use_web_research: bool = True,
    use_llm_architect: bool = True,
    mock: bool = False,
    timeout_s: int = 150,
) -> dict[str, Any]:
    """Run one Chief Architect strategic planning turn (ResearchAgent + Code-Reading Strategist + Playbooks)."""
    from arc import meta_learner

    playbooks = meta_learner.matching_playbooks(
        features=diagnosis.get("model_features") or [],
        trigger_codes=diagnosis.get("trigger_codes") or [],
    )
    existing_set = ({name for group in existing_levers.values() for name in group}
                    if isinstance(existing_levers, dict) else set(existing_levers or []))

    # 1. Dispatch Read-Only Web Research Agent for open structural blockers when needed
    research_briefs: list[dict[str, Any]] = []
    if use_web_research and diagnosis.get("needs_architect_intervention"):
        topics: list[tuple[str, str]] = []
        codes = set(diagnosis.get("trigger_codes") or [])
        feats = diagnosis.get("model_features") or []
        sig = diagnosis.get("signals") or {}
        if "CACHE_REGIME_MISMATCH" in codes:
            topics.append((
                f"prefix caching state checkpointing {' '.join(feats[:3])}",
                f"Cache hit rate {sig.get('cache_hit_rate')} lags expected {sig.get('expected_reuse_share')} with {sig.get('evictions')} evictions on {diagnosis.get('hardware')}.",
            ))
        if "GRAPH_COVERAGE_COLLAPSE" in codes:
            topics.append((
                "piecewise breakable prefill CUDA graphs dynamic sequence length",
                f"Prefill graph coverage {sig.get('prefill_graph_coverage')}, eager host gap {sig.get('prefill_host_gap_frac')}, {sig.get('prefill_kernel_launches')} kernel launches/prefill.",
            ))
        if "SPECDEC_BATCH_COLLAPSE" in codes:
            topics.append((
                "batched speculative decoding CUDA graphs fused verification",
                f"Acceptance length {sig.get('c1_acceptance_length')} at c=1 drops to {sig.get('high_c_acceptance_length')} at c={sig.get('max_conc')}.",
            ))
        if not topics and diagnosis.get("plateau_rounds", 0) >= 2:
            topics.append((
                f"LLM inference Speed of Light optimization {' '.join(feats[:3])}",
                f"Plateau after {diagnosis.get('plateau_rounds')} rounds; throughput gap {sig.get('ref_tput_gap_pct')}% vs reference.",
            ))
        for topic, summary in topics[:2]:
            brief = researcher.research_bottleneck(
                rid=rid,
                topic=topic,
                bottleneck_summary=summary,
                model_features=feats,
                hw_name=str(diagnosis.get("hardware") or "H200").split()[-1],
                mock=mock,
            )
            research_briefs.append(brief)

    research_md = researcher.format_research_for_brief(research_briefs)

    # 2. Invoke Read-Only Chief Architect LLM session over the actual codebase (when live)
    llm_proposals: list[dict[str, Any]] = []
    macro_diagnosis = ""
    architect_mode = "deterministic"
    architect_error: str | None = None

    if use_llm_architect and not mock and diagnosis.get("needs_architect_intervention"):
        backend = agents.orchestrator_backend()
        bin_path = Path(agents.agy_binary()) if backend == "agy" else Path(CLAUDE_BIN)
        if bin_path.exists() and Path(checkout).is_dir():
            prompt = _build_architect_prompt(
                diagnosis=diagnosis,
                playbooks=playbooks,
                research_md=research_md,
                existing_levers=existing_levers or [],
                rejected_summary=rejected_summary or [],
            )
            drop_keys = {"ARC_OPERATOR_SECRET", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"}
            if backend == "agy":
                drop_keys.add("ANTHROPIC_API_KEY")
            env = {k: v for k, v in os.environ.items() if k not in drop_keys}
            env["DISABLE_AUTOUPDATER"] = "1"
            env["DISABLE_TELEMETRY"] = "1"
            gkey = agents.gemini_api_key()
            if gkey and backend == "agy":
                env["GEMINI_API_KEY"] = gkey
            try:
                with tempfile.TemporaryDirectory(prefix="arc_arch_") as tmpdir:
                    if backend == "agy":
                        settings_p = Path(tmpdir) / "arch_settings.json"
                        arch_cfg: dict[str, Any] = {
                            "permissions": {"deny": ["write_file(*)", "command(*)", "mcp(*)"]}
                        }
                        if gkey:
                            arch_cfg["modelProvider"] = "gemini"
                        settings_p.write_text(json.dumps(arch_cfg))
                        cmd = [
                            str(bin_path.resolve()),
                            "--dangerously-skip-permissions",
                            "--effort", os.environ.get("ARC_AGY_EFFORT", "high"),
                            "--disable-slash-commands",
                            "--output-format", "stream-json",
                            "--settings", str(settings_p),
                            "--add-dir", str(checkout),
                            f"--print={prompt}",
                        ]
                        run_cwd = str(checkout)
                    else:
                        cmd = [
                            str(bin_path.resolve()),
                            "-p",
                            prompt,
                            "--output-format",
                            "text",
                            "--permission-mode",
                            "dontAsk",
                            "--allowedTools",
                            "Read,Glob,Grep",
                            "--disallowedTools",
                            "Edit,Write,Bash,NotebookEdit,WebFetch,WebSearch",
                            "--max-budget-usd",
                            "1.25",
                        ]
                        run_cwd = str(checkout)
                    proc = subprocess.run(
                        cmd,
                        cwd=run_cwd,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=max(timeout_s, 900),
                    )
                    if backend == "agy" and proc.stdout:
                        try:
                            art = ledger.ROOT / "runs" / rid / "artifacts"
                            art.mkdir(parents=True, exist_ok=True)
                            (art / "architect_stream.jsonl").write_text(proc.stdout, encoding="utf-8")
                        except OSError:
                            pass
                if proc.returncode == 0:
                    raw_out = agents.extract_agy_response(proc.stdout) if backend == "agy" else proc.stdout
                    parsed = _extract_json_block(raw_out)
                    if parsed and isinstance(parsed.get("proposals"), list):
                        architect_mode = "llm_architect"
                        macro_diagnosis = str(parsed.get("macro_diagnosis") or "")[:1000]
                        valid_lanes = {"sched", "step", "runtime", "specdec", "kernels", "arith"}
                        for p in parsed["proposals"][:3]:
                            if not isinstance(p, dict) or not str(p.get("lever") or "").strip():
                                continue
                            lane = str(p.get("lane") or "step").strip()
                            if lane not in valid_lanes:
                                lane = "step"
                            llm_proposals.append({
                                "lever": str(p["lever"]).strip()[:140],
                                "lane": lane,
                                "phase": accounting_phase(p.get("phase"), lane),
                                "est_gain_pct": float(p["est_gain_pct"] if p.get("est_gain_pct") is not None else 20.0),
                                "playbook_id": str(p.get("playbook_id") or "").strip() or None,
                                "allow_valley_dip": bool(p.get("allow_valley_dip")),
                                "valley_counter": p.get("valley_counter"),
                                "followup_lever": p.get("followup_lever"),
                                "followup_lane": p.get("followup_lane") or "step",
                                "brief_note": (
                                    str(p.get("brief_note") or "")
                                    + ("\n\n" + research_md if research_md else "")
                                ).strip()[:3500],
                            })
                else:
                    architect_error = f"rc={proc.returncode}: {(proc.stderr or proc.stdout).strip()[:240]}"
            except (subprocess.TimeoutExpired, OSError) as exc:
                architect_error = str(exc)

    # Always supplement with deterministic structural proposals if LLM didn't emit any
    det_proposals = _deterministic_proposals_from_playbooks(diagnosis, playbooks, existing_set)
    proposals = llm_proposals or det_proposals
    if not macro_diagnosis:
        macro_diagnosis = (
            "Structural blockers: " + "; ".join(diagnosis.get("macro_blockers") or ["none"])
            + (f" (plateau_rounds={diagnosis.get('plateau_rounds')})" if diagnosis.get("plateau_rounds") else "")
        )

    plan = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "mode": architect_mode,
        "error": architect_error,
        "macro_diagnosis": macro_diagnosis,
        "lane_weights": diagnosis.get("lane_weights") or {},
        "throttle_micro_kernels": bool(diagnosis.get("throttle_micro_kernels")),
        "trigger_codes": diagnosis.get("trigger_codes") or [],
        "research_ids": [b["id"] for b in research_briefs],
        "research_briefs": research_briefs,
        "matched_playbooks": [p["id"] for p in playbooks],
        "proposals": proposals,
    }
    art = ledger.ROOT / "runs" / rid / "artifacts" / "architect_plan.json"
    art.parent.mkdir(parents=True, exist_ok=True)
    art.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return plan


def evaluate_valley_unlock(
    *,
    baseline_result: dict[str, Any],
    candidate_result: dict[str, Any],
    judge_verdict: dict[str, Any],
    lever_meta: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Detect a non-monotonic 'valley unlock': Step A passed correctness & moved a structural
    counter dramatically in the right direction while temporarily exposing a secondary bottleneck.

    Returns a staging directive (with automatically diagnosed Step B follow-up) or None.
    """
    if not rule_engine.get_rule("enable_valley_crossing_campaigns", True):
        return None
    if judge_verdict.get("verdict") != "rejected":
        return None
    # Never valley-stage a candidate that broke accuracy, numerics/lossy rules, SLO hard-crash, or reliability
    if judge_verdict.get("blocked"):
        return None

    b_pts = {int(p["conc"]): p for p in (baseline_result.get("points") or []) if p.get("conc")}
    c_pts = {int(p["conc"]): p for p in (candidate_result.get("points") or []) if p.get("conc")}
    if not b_pts or not c_pts:
        return None
    hi_c = max(set(b_pts) & set(c_pts), default=None)
    if hi_c is None:
        return None
    bp, cp = b_pts[hi_c], c_pts[hi_c]

    b_hit = sol_watch._safe_float(bp.get("cache_hit_rate"), 0.0) or 0.0
    c_hit = sol_watch._safe_float(cp.get("cache_hit_rate"), 0.0) or 0.0
    hit_delta_pp = (c_hit - b_hit) * 100.0

    b_al = sol_watch._safe_float(bp.get("acceptance_length"), 1.0) or 1.0
    c_al = sol_watch._safe_float(cp.get("acceptance_length"), 1.0) or 1.0
    al_delta = c_al - b_al

    b_ttft = sol_watch._safe_float(bp.get("p90_ttft"), 0.0) or 0.0
    c_ttft = sol_watch._safe_float(cp.get("p90_ttft"), 0.0) or 0.0

    meta = lever_meta or {}
    unlock_kind = None
    unlock_summary = ""
    followup_lever = meta.get("followup_lever")
    followup_lane = meta.get("followup_lane") or "step"
    followup_note = ""

    # Unlock 1: Prefix cache hit jumped >= +20 pp (e.g. 0% -> 58%) while exposing eager tail prefill latency
    if hit_delta_pp >= 20.0:
        unlock_kind = "cache_hit_unlock"
        unlock_summary = (
            f"Prefix cache hit rate jumped {b_hit*100:.1f}% -> {c_hit*100:.1f}% (+{hit_delta_pp:.1f} pp at c={hi_c}) "
            f"with clean accuracy & 0 errors, while p90 TTFT moved {b_ttft*1000:.0f} ms -> {c_ttft*1000:.0f} ms "
            "(classic non-monotonic valley: cache hits create short uncached suffix tails that stall on eager Python prefill)."
        )
        followup_lever = followup_lever or "Pair staged prefix cache with CUDA-graphed / piecewise prefill for short uncached tails"
        followup_lane = "step"
        followup_note = (
            f"VALLEY-CROSSING STEP 2 (branched off staged prefix-cache commit): {unlock_summary} "
            "Profile the candidate's eager prefill path (prefill_none passes and short suffix tails) and capture "
            "CUDA graphs (short-tail + chunk/piecewise prefill) on top of this staged branch so the combined "
            "(prefix cache + graphed prefill) pair clears the end-to-end gate together."
        )

    # Unlock 2: High-concurrency SpecDec acceptance length jumped >= +0.35 while exposing verify/MoE contention
    elif hi_c >= 4 and al_delta >= 0.35:
        unlock_kind = "specdec_batch_unlock"
        unlock_summary = (
            f"High-concurrency speculative acceptance length jumped {b_al:.2f} -> {c_al:.2f} (+{al_delta:.2f} at c={hi_c}) "
            "with clean accuracy & 0 errors, while decode step contention caused a temporary throughput/latency valley."
        )
        followup_lever = followup_lever or "Pair staged batched SpecDec with fused verify/commit & wider MoE/attention decode kernels"
        followup_lane = "step"
        followup_note = (
            f"VALLEY-CROSSING STEP 2 (branched off staged SpecDec commit): {unlock_summary} "
            "Optimize the verification forward pass, state commit kernel, and batched MoE/attention dispatch on top of "
            "this staged branch so the combined (batched SpecDec + fused verify) pair beats the baseline end-to-end."
        )

    if not unlock_kind:
        return None

    return {
        "valley_unlock": True,
        "unlock_kind": unlock_kind,
        "unlock_summary": unlock_summary,
        "hit_delta_pp": round(hit_delta_pp, 2),
        "al_delta": round(al_delta, 3),
        "followup": {
            "lever": str(followup_lever)[:140],
            "lane": followup_lane,
            "phase": "prefill" if unlock_kind == "cache_hit_unlock" else "step",
            "est_gain_pct": 40.0,
            "brief_note": followup_note,
        },
    }

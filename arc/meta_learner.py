"""Recursive Meta-Learner & Mutable Versioned Playbook Store for Arc.

Closes the self-improvement loop so Arc evaluates and upgrades its *own* search policies,
rules, lane priorities, and general optimization playbooks across rounds and campaigns:

  1. Versioned Playbook Store (`state/playbooks.json`):
     Replaces hardcoded Python playbook lists with a persistent, feature-tagged, versioned
     JSON store. Seeded ONLY with general, hardware/architecture-class systems principles
     (zero model-specific cheat codes!). When Arc independently proves a new high-impact
     optimization (`delta >= +5%` + quality gate passed), `promote_discovery()` distills it
     into a reusable playbook for future runs and future traffic regimes.

  2. Post-Round Meta-Retrospective (`retrospect_round`):
     Audits Arc's *own* recent ledger (`loop`, `gate`, `agents`, `accounting`):
       - Computes lane ROI (`confirmed_wins / attempts` and `avg_delta_pct`).
       - Detects micro-kernel tunnel vision (wasting >=2 rounds on low-impact lanes while
         macro structural triggers like `GRAPH_COVERAGE_COLLAPSE`, `CACHE_REGIME_MISMATCH`,
         or `SPECDEC_BATCH_COLLAPSE` remain open).
       - Detects greedy rejection of structural unlocks -> enforces valley-crossing rules.
       - Proposes KB-replay-gated updates to `state/rules.json` via `arc.rule_engine` with
         full audit trail and rollback safety.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any

from arc import ledger, rule_engine

ROOT = Path(__file__).resolve().parents[1]
STATE_ROOT = ledger.ROOT if (ledger.ROOT / "state").exists() else ROOT
PLAYBOOKS_PATH = STATE_ROOT / "state" / "playbooks.json"

# Strictly general, first-principles systems & GPU compiler playbooks (NO model-specific cheat codes!)
DEFAULT_PLAYBOOKS: list[dict[str, Any]] = [
    {
        "id": "pb_topology_v05_tp_ep",
        "stage": "v0.5",
        "version": 1,
        "status": "active",
        "features": ["multi_gpu", "moe"],
        "trigger_codes": ["SOL_GAP_SUSTAINED"],
        "pattern": "Replace CP/DP with NVLink TP+EP when MoE all-to-all exceeds 20% of prefill or dense weights dominate b=1.",
        "trigger": "prefill_a2a_share > 0.20 or b1_dense_share > 0.30",
        "method": "Shard attention heads & dense matrices across NVLink TP ranks with a unified high-utilization KV pool.",
        "wins": 1,
        "attempts": 1,
    },
    {
        "id": "pb_ordered_streamk_epilogue",
        "stage": "v2",
        "version": 1,
        "status": "active",
        "features": ["quantized", "moe"],
        "trigger_codes": ["SOL_GAP_SUSTAINED"],
        "pattern": "Unlock fast stream-K GEMM/MoE tiles while preserving 0-ULP CUDA graph capture determinism via slice-ordered epilogue reduction.",
        "trigger": "kernel uses slow batch-invariant fallback OR unordered stream-K fails graph replay",
        "method": "Use deterministic slice-ordered epilogue reduction + deterministic routing sort; gate with 0-ULP graph replay oracle.",
        "wins": 1,
        "attempts": 1,
    },
    {
        "id": "pb_zero_dequant_shape_adaptive_fp8",
        "stage": "v2",
        "version": 1,
        "status": "active",
        "features": ["quantized"],
        "trigger_codes": ["SOL_GAP_SUSTAINED"],
        "pattern": "Eliminate per-step BF16 weight dequantization & fake-quant fallbacks via M-adaptive native FP8 dispatch.",
        "trigger": "weight dequant or fake-quant kernels exceed 0.4 ms/step in CUPTI",
        "method": "Benchmark native quantized MMA backends per (M, N, K) bucket; never force one tile/backend across all row counts.",
        "wins": 1,
        "attempts": 1,
    },
    {
        "id": "pb_single_launch_boundary_megakernel",
        "stage": "v2/v3",
        "version": 1,
        "status": "active",
        "features": ["general"],
        "trigger_codes": ["SOL_GAP_SUSTAINED", "GRAPH_COVERAGE_COLLAPSE"],
        "pattern": "Fuse sequential memory-bound inter-sublayer ops (Norm, Quant, Residual/Hyper-Connections, RoPE+KV write) into minimal launches with PDL.",
        "trigger": "consecutive memory-bound elementwise/norm/glue kernels exceed 1.5 ms or 150 launches/step",
        "method": "Keep intermediate activations in registers/SMEM with 1 CTA/row fusion and overlap dependent launches with Hopper PDL.",
        "wins": 1,
        "attempts": 1,
    },
    {
        "id": "pb_epilogue_residual_fusion",
        "stage": "v2",
        "version": 1,
        "status": "active",
        "features": ["moe"],
        "trigger_codes": ["SOL_GAP_SUSTAINED"],
        "pattern": "Fold shared-expert / residual BF16 additions directly into producer combine kernel epilogues.",
        "trigger": "standalone elementwise add kernels follow MoE/attention combine across every layer",
        "method": "Pass optional residual tensor into combine kernel epilogue; verify 0-ULP parity.",
        "wins": 1,
        "attempts": 1,
    },
    {
        "id": "pb_tp_shard_replicated_prefill_work",
        "stage": "v2",
        "version": 1,
        "status": "active",
        "features": ["multi_gpu", "sparse_attention"],
        "trigger_codes": ["SOL_GAP_SUSTAINED"],
        "pattern": "Shard replicated TP prefill work (e.g., sparse attention indexers) across TP ranks and all-gather compact int32 indices.",
        "trigger": "identical full-chunk compute runs redundantly on every TP rank with small index output",
        "method": "Split query rows across TP ranks, run local indexer, all-gather compact selected indices.",
        "wins": 1,
        "attempts": 1,
    },
    {
        "id": "pb_piecewise_or_bucketed_prefill_graphs",
        "stage": "v2/v3",
        "version": 1,
        "status": "active",
        "features": ["general"],
        "trigger_codes": ["GRAPH_COVERAGE_COLLAPSE", "CONTEXT_ENVELOPE_OVERFLOW"],
        "pattern": "Eliminate eager Python/Triton prefill launch overhead via Piecewise (Breakable) or bucketed prefill CUDA graphs + mixed-batch graph partitioning.",
        "trigger": "prefill_graph_coverage < 0.85 OR eager prefill host_gap > 30% OR >500 kernel launches per prefill",
        "method": "Capture CUDA graphs over power-of-two / active prefill token buckets (short uncached tails + dense/chunk prefills, or piecewise graphs keeping dynamic attention/recurrent ops outside) so prefill batches never pay eager CPU dispatch overhead.",
        "wins": 0,
        "attempts": 0,
    },
    {
        "id": "pb_recurrent_state_prefix_checkpointing",
        "stage": "v2/v3",
        "version": 1,
        "status": "active",
        "features": ["recurrent_state", "prefix_state"],
        "trigger_codes": ["CACHE_REGIME_MISMATCH"],
        "pattern": "Checkpoint coupled recurrent hidden states, causal conv windows, and KV pages at aligned block/turn boundaries so hybrid recurrent models achieve full prefix reuse.",
        "trigger": "recurrent_state model has cache_hit_rate lagging trace/reference reuse by >15 pp",
        "method": "Allocate a coupled state-checkpoint pool alongside KV pages, snapshot/restore atomically on prefix hit, verify alignment & rollback safety, and pair with graphed short-tail prefill if prefix hits expose eager tail latency (valley crossing).",
        "wins": 0,
        "attempts": 0,
    },
    {
        "id": "pb_full_batch_specdec_scaling",
        "stage": "v2/v3",
        "version": 1,
        "status": "active",
        "features": ["drafter"],
        "trigger_codes": ["SPECDEC_BATCH_COLLAPSE"],
        "pattern": "Scale CUDA-graphed multi-token speculative draft+verify+commit and fused verification kernels across all active concurrency buckets.",
        "trigger": "acceptance_length >= 1.45 at c=1 yet collapses <= 1.15 at higher concurrency",
        "method": "Remove batch=1 speculative cap, capture per-bucket speculative CUDA graphs, fuse verification + recurrent/KV commit, and widen MoE/attention decode kernels for total verify rows (B * (1 + k)).",
        "wins": 0,
        "attempts": 0,
    },
]


def load_playbooks(path: Path | None = None) -> dict[str, Any]:
    """Load mutable `state/playbooks.json`, seeding general defaults on first access."""
    p = path or PLAYBOOKS_PATH
    if not p.exists():
        now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        payload = {
            "schema_version": 1,
            "updated_at": now,
            "playbooks": [{**pb, "updated_at": now} for pb in DEFAULT_PLAYBOOKS],
            "evolution_log": [],
        }
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return payload
    return json.loads(p.read_text(encoding="utf-8"))


def matching_playbooks(
    *,
    features: list[str] | None = None,
    trigger_codes: list[str] | None = None,
    path: Path | None = None,
) -> list[dict[str, Any]]:
    """Return active playbooks ranked by trigger match, feature overlap, and historical win rate."""
    data = load_playbooks(path)
    feat_set = set(features or [])
    trig_set = set(trigger_codes or [])
    scored: list[tuple[float, dict[str, Any]]] = []

    for pb in data.get("playbooks") or []:
        if pb.get("status") != "active":
            continue
        pb_feats = set(pb.get("features") or ["general"])
        pb_trigs = set(pb.get("trigger_codes") or [])
        # Feature filter: match if 'general' or any feature overlaps (when caller provides features)
        if feat_set and "general" not in pb_feats and not (pb_feats & feat_set):
            continue
        trig_hits = len(pb_trigs & trig_set)
        feat_hits = len(pb_feats & feat_set)
        wins = float(pb.get("wins") or 0)
        attempts = float(pb.get("attempts") or 0)
        win_rate = (wins + 1.0) / (attempts + 2.0)  # Laplace-smoothed prior
        score = trig_hits * 5.0 + feat_hits * 1.5 + win_rate
        scored.append((score, pb))

    scored.sort(key=lambda item: -item[0])
    return [pb for _, pb in scored]


def record_playbook_outcome(
    playbook_id: str,
    *,
    confirmed: bool,
    delta_pct: float = 0.0,
    run_id: str = "",
    path: Path | None = None,
) -> dict[str, Any] | None:
    """Update a playbook's win/attempt stats and deprecate chronically failing strategies."""
    if not playbook_id:
        return None
    p = path or PLAYBOOKS_PATH
    data = load_playbooks(p)
    now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    target = next((pb for pb in (data.get("playbooks") or []) if pb.get("id") == playbook_id), None)
    if target is None:
        return None
    target["attempts"] = int(target.get("attempts") or 0) + 1
    if confirmed:
        target["wins"] = int(target.get("wins") or 0) + 1
    target["last_delta_pct"] = round(float(delta_pct), 2)
    target["updated_at"] = now
    # Auto-retire if tried >= 5 times with 0 wins
    if target["attempts"] >= 5 and target["wins"] == 0:
        target["status"] = "retired"
    log = list(data.get("evolution_log") or [])
    log.insert(0, {
        "t": now,
        "event": "outcome",
        "playbook_id": playbook_id,
        "confirmed": confirmed,
        "delta_pct": round(float(delta_pct), 2),
        "run_id": run_id,
    })
    data["evolution_log"] = log[:100]
    data["updated_at"] = now
    p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return target


def promote_discovery(
    *,
    lever: str,
    lane: str,
    phase: str,
    delta_pct: float,
    features: list[str],
    trigger_codes: list[str],
    mechanism: str,
    run_id: str,
    commit: str = "",
    path: Path | None = None,
) -> dict[str, Any] | None:
    """Promote a newly confirmed high-impact autonomous discovery (>= +5%) into `state/playbooks.json`."""
    if float(delta_pct) < 5.0:
        return None
    p = path or PLAYBOOKS_PATH
    data = load_playbooks(p)
    now = time.strftime("%Y-%m-%dT%H:%M:%S%z")

    slug = re.sub(r"[^a-z0-9]+", "_", lever.lower()).strip("_")[:48]
    h = hashlib.sha256(f"{slug}:{lane}:{phase}".encode("utf-8")).hexdigest()[:6]
    pid = f"pb_auto_{slug[:36]}_{h}"

    playbooks = list(data.get("playbooks") or [])
    existing = next((pb for pb in playbooks if pb.get("id") == pid or pb.get("pattern") == lever), None)
    if existing is not None:
        existing["wins"] = int(existing.get("wins") or 0) + 1
        existing["attempts"] = int(existing.get("attempts") or 0) + 1
        existing["version"] = int(existing.get("version") or 1) + 1
        existing["last_delta_pct"] = round(float(delta_pct), 2)
        existing["updated_at"] = now
        entry = existing
    else:
        entry = {
            "id": pid,
            "stage": "v2/v3",
            "version": 1,
            "status": "active",
            "origin": "autonomous_discovery",
            "features": sorted(set(features)) or ["general"],
            "trigger_codes": sorted(set(trigger_codes)) or ["SOL_GAP_SUSTAINED"],
            "lane": lane,
            "phase": phase,
            "pattern": lever[:180],
            "trigger": f"open {', '.join(trigger_codes) or phase} gap on {', '.join(features) or 'general'} architecture",
            "method": (mechanism or lever)[:500],
            "proven_delta_pct": round(float(delta_pct), 2),
            "evidence": {"run_id": run_id, "commit": commit[:12]},
            "wins": 1,
            "attempts": 1,
            "updated_at": now,
        }
        playbooks.append(entry)

    log = list(data.get("evolution_log") or [])
    log.insert(0, {
        "t": now,
        "event": "promoted",
        "playbook_id": entry["id"],
        "delta_pct": round(float(delta_pct), 2),
        "run_id": run_id,
        "commit": commit[:12],
    })
    data["playbooks"] = playbooks
    data["evolution_log"] = log[:100]
    data["updated_at"] = now
    p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return entry


def speed_regression(v: dict) -> bool:
    """Only material, unblocked speed losses are evidence against the optimization."""
    delta = (v.get("perf") or {}).get("delta_pct")
    return (v.get("verdict") == "rejected" and not v.get("blocked") and not v.get("review_fix")
            and isinstance(delta, (float, int)) and math.isfinite(delta) and delta <= -3.0)


def retrospect_round(
    *,
    rid: str,
    round_no: int,
    diagnosis: dict[str, Any],
    verdicts: list[dict[str, Any]],
    all_gate_verdicts: list[dict[str, Any]] | None = None,
    rules_path: Path | None = None,
    playbooks_path: Path | None = None,
) -> dict[str, Any]:
    """Post-round self-critique over Arc's own decisions, spend efficiency, and rule evolution."""
    actions: list[dict[str, Any]] = []
    promoted: list[str] = []
    rule_updates: list[dict[str, Any]] = []

    feats = list(diagnosis.get("model_features") or [])
    trigs = list(diagnosis.get("trigger_codes") or [])
    history = list(all_gate_verdicts or verdicts)

    # 1. Promote any confirmed >= +5% discovery into versioned `state/playbooks.json`
    for v in verdicts:
        delta = float(((v.get("perf") or {}).get("delta_pct")) or 0.0)
        pb_id = v.get("playbook_id")
        if pb_id and (v.get("verdict") == "confirmed" or speed_regression(v)):
            record_playbook_outcome(
                str(pb_id),
                confirmed=(v.get("verdict") == "confirmed"),
                delta_pct=delta,
                run_id=rid,
                path=playbooks_path,
            )
        if v.get("verdict") == "confirmed" and delta >= 5.0 and v.get("lever"):
            entry = promote_discovery(
                lever=str(v["lever"]),
                lane=str(v.get("lane") or "step"),
                phase=str(((v.get("perf") or {}).get("phase")) or "decode"),
                delta_pct=delta,
                features=feats,
                trigger_codes=trigs,
                mechanism=str(v.get("reason") or v["lever"]),
                run_id=rid,
                commit=str(v.get("commit") or ""),
                path=playbooks_path,
            )
            if entry:
                promoted.append(entry["id"])
                actions.append({
                    "kind": "playbook_promoted",
                    "playbook_id": entry["id"],
                    "summary": f"Promoted confirmed +{delta:.1f}% discovery '{v['lever'][:70]}' into state/playbooks.json",
                })

    # 2. Audit micro-kernel tunnel vision: if >= 4 recent kernel-lane attempts produced <= 1 win while
    #    macro structural blockers remain open, ensure micro-kernel throttling rule is active & logged
    recent = history[-10:]
    k_attempts = [v for v in recent if v.get("lane") == "kernels"]
    k_wins = [v for v in k_attempts if v.get("verdict") == "confirmed"]
    macro_open = bool({"CACHE_REGIME_MISMATCH", "GRAPH_COVERAGE_COLLAPSE", "SPECDEC_BATCH_COLLAPSE"} & set(trigs))
    if macro_open and len(k_attempts) >= 3 and len(k_wins) <= 1:
        upd = rule_engine.propose_rule_update(
            "throttle_micro_kernels_under_macro_blockers",
            True,
            rationale=(
                f"Meta-retrospective (run {rid} r{round_no}): kernels lane had {len(k_wins)}/{len(k_attempts)} wins "
                f"while macro structural blockers {trigs} remained open; throttle decode micro-kernels until macro blockers clear."
            ),
            category="scheduling",
            description="Down-weight isolated micro-kernel tasks whenever macro prefill/cache/specdec structural blockers are open.",
            path=rules_path,
        )
        rule_updates.append(upd)
        actions.append({
            "kind": "rule_audit",
            "rule_id": "throttle_micro_kernels_under_macro_blockers",
            "accepted": upd.get("accepted"),
            "summary": (f"Micro-kernel throttling under macro blockers: {len(k_wins)}/{len(k_attempts)} recent "
                        f"kernel wins; rule update {'accepted' if upd.get('accepted') else 'declined'}"),
        })

    # 3. Audit valley-crossing effectiveness: if any candidate hit valley_staged, ensure rule remains active
    staged = [v for v in verdicts if v.get("verdict") == "valley_staged"]
    if staged:
        upd = rule_engine.propose_rule_update(
            "enable_valley_crossing_campaigns",
            True,
            rationale=(
                f"Meta-retrospective (run {rid} r{round_no}): {len(staged)} candidate(s) achieved major structural "
                "counter unlocks with temporary greedy dip; valley-crossing staged them for paired Step B follow-up."
            ),
            category="invention",
            description="Stage non-monotonic structural unlocks (cache hit / SpecDec batch jump) for paired follow-up instead of greedy rejection.",
            path=rules_path,
        )
        rule_updates.append(upd)
        actions.append({
            "kind": "valley_crossing_verified",
            "count": len(staged),
            "summary": f"Staged {len(staged)} non-monotonic structural unlock(s) for paired Step B follow-up",
        })

    # 4. Plateau tightening: if plateau_rounds >= 3, tighten architect_plateau_rounds to 1 so Strategist intervenes immediately
    plateau = int(diagnosis.get("plateau_rounds") or 0)
    if plateau >= 3 and int(rule_engine.get_rule("architect_plateau_rounds", 2, path=rules_path) or 2) > 1:
        upd = rule_engine.propose_rule_update(
            "architect_plateau_rounds",
            1,
            rationale=f"Meta-retrospective (run {rid} r{round_no}): {plateau} consecutive plateau rounds without confirmed merge; tightening Chief Architect trigger to 1 round.",
            category="invention",
            description="Consecutive zero-merge rounds before invoking Chief Architect + ResearchAgent.",
            path=rules_path,
        )
        rule_updates.append(upd)
        actions.append({
            "kind": "rule_tightened" if upd.get("accepted") else "rule_audit",
            "rule_id": "architect_plateau_rounds",
            "accepted": upd.get("accepted"),
            "summary": (f"Tightened architect_plateau_rounds -> 1 after {plateau} plateau rounds" if upd.get("accepted")
                        else f"Kept architect_plateau_rounds: {upd['gate'].get('reason') or upd['reason']}"),
        })

    report = {
        "run_id": rid,
        "round": round_no,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "trigger_codes": trigs,
        "plateau_rounds": plateau,
        "lane_roi_recent": {
            ln: {
                "attempts": sum(1 for v in recent if v.get("lane") == ln),
                "wins": sum(1 for v in recent if v.get("lane") == ln and v.get("verdict") == "confirmed"),
            }
            for ln in sorted({str(v.get("lane") or "unknown") for v in recent})
        },
        "promoted_playbooks": promoted,
        "rule_updates": rule_updates,
        "actions": actions,
    }
    return report

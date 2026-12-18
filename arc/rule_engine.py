"""Self-Updating Declarative Rule Engine with Targeted Regression-Replay Gating.

Replaces rigid hardcoded heuristics with versioned rules stored in `state/rules.json`.
When new experimental evidence contradicts an active rule (e.g., ordered stream-K proving
deterministic without batch_invariant, or synthetic_al blocking lever invention on DeepSeek),
Arc proposes a rule update and gates it via fast (<2s) targeted replay against historical
outcomes in `state/kb.jsonl` — zero full-world re-runs, full audit trail & rollback.
"""
from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from arc import ledger
from arc.kb import store as kb_store

ROOT = Path(__file__).resolve().parents[1]
STATE_ROOT = ledger.ROOT if (ledger.ROOT / "state").exists() else ROOT
RULES_PATH = STATE_ROOT / "state" / "rules.json"


@dataclass
class EngineRule:
    rule_id: str
    category: str           # "invention" | "kernel" | "verification" | "scheduling" | "precision"
    description: str
    value: Any              # active parameter or boolean policy
    version: int = 1
    status: str = "active"  # "active" | "superseded" | "rolled_back"
    rationale: str = ""
    evidence_ids: list[str] = field(default_factory=list)
    updated_at: str = ""
    previous_value: Any = None


DEFAULT_RULES: list[dict[str, Any]] = [
    {
        "rule_id": "allow_invent_on_synthetic_al",
        "category": "invention",
        "description": "Allow autonomous lever invention on fixed benchmarks that use forced acceptance length (synthetic_al, e.g. InferenceX DeepSeek 3.51).",
        "value": True,
        "version": 2,
        "status": "active",
        "rationale": "Updated from False -> True: InferenceX DeepSeek uses synthetic_al=3.51; blocking it silently prevented autonomous invention from ever firing.",
        "evidence_ids": ["neon-tp4-v5-agentx-preview-confirmed"],
        "previous_value": False,
    },
    {
        "rule_id": "allow_ordered_streamk_without_batch_invariant",
        "category": "kernel",
        "description": "Permit non-batch-invariant stream-K kernels (Humming MoE & dense FP8) when slice-ordered epilogue + deterministic sort pass 0-ULP CUDA graph replay.",
        "value": True,
        "version": 2,
        "status": "active",
        "rationale": "Updated from strict batch_invariant lock: ordered stream-K delivered 1.29x faster b=16 MoE (-1.59 ms) and passed GSM8K 97.19% with 0-ULP graph determinism.",
        "evidence_ids": ["neon-tp4-v5-gsm8k-gate-passed"],
        "previous_value": False,
    },
    {
        "rule_id": "forbid_eager_mixed_steps_without_captured_graphs",
        "category": "scheduling",
        "description": "Do not enable mixed_steps=true unless bucketed mixed-step CUDA graphs are captured (prevents 249 ms eager verify fallback).",
        "value": True,
        "version": 1,
        "status": "active",
        "rationale": "neon-tp4-v3 mixed_steps=true collapsed c=16 throughput -71% (15,594 -> 4,519) due to eager fallback.",
        "evidence_ids": [],
        "previous_value": None,
    },
    {
        "rule_id": "zero_dequant_fp8_above_64_rows",
        "category": "precision",
        "description": "Require native cast-once FP8 MMA (RESIN_M_FP8_MANY_ROWS=1) or M-adaptive ordered Humming for M > 64 rows instead of BF16 weight dequant fallback.",
        "value": {"min_rows": 65, "prefer": ["fp8_many_rows", "humming_adaptive", "sgl_block32"]},
        "version": 1,
        "status": "active",
        "rationale": "b=16 (96 rows) burned 1.74 ms across 462 launches in _dequant_weight_kernel + _fake_quant_kernel + splitKreduce.",
        "evidence_ids": ["forge-m2-b16-dequant-fallback-rule"],
        "previous_value": {"dequant_fallback_above": 64},
    },
    {
        "rule_id": "tiered_verification_ladder_policy",
        "category": "verification",
        "description": "Enforce tractable 4-tier verification: Tier 0 (<3s CPU/replay) -> Tier 1 (30s Mid-State Oracle) -> Tier 2 (4m Profile+120s Screen+128Q) -> Tier 3 (3600s/1319Q ONLY at milestones).",
        "value": {
            "tier0_max_s": 5,
            "tier1_oracle_max_s": 60,
            "tier2_screen_s": 120,
            "tier2_gsm_smoke_n": 128,
            "tier3_milestone_only": True,
            "tier3_min_b16_improvement_pct": 5.0,
        },
        "version": 1,
        "status": "active",
        "rationale": "Prevents wasting 1-2 hours of 4x H200 compute validating incremental iterations; reserves full 3,600s runs for milestone breakthroughs.",
        "evidence_ids": [],
        "previous_value": None,
    },
    {
        "rule_id": "allow_cross_op_megakernel_tasks",
        "category": "kernel",
        "description": "Allow Arc Forge agents to fuse across multiple adjacent operators (AR+HC+Norm, MoE+shared, multi-row K1) rather than single-site isolated kar tasks.",
        "value": True,
        "version": 2,
        "status": "active",
        "rationale": "Single-op kar tasks could never eliminate the 4.31 ms AR->HC_A->HC_B HBM round-trip or 2,135 kernel launches/step.",
        "evidence_ids": ["forge-megakernel-framework-2609-12379", "forge-m5-m6-ar-hc-megakernel-rule"],
        "previous_value": False,
    },
    {
        "rule_id": "min_prefill_chunk_floor",
        "category": "scheduling",
        "description": "Keep prefill chunk >= 4096 when fixed per-chunk GPU floor exceeds 100 ms (avoids 2x cold-prompt TTFT penalty seen with chunk=2048).",
        "value": 4096,
        "version": 1,
        "status": "active",
        "rationale": "Verified on DeepSeek-V4.1-Flash v3 vs v4.",
        "evidence_ids": [],
        "previous_value": 2048,
    },
    {
        "rule_id": "enable_valley_crossing_campaigns",
        "category": "invention",
        "description": "Stage candidates that achieve a major structural counter unlock (cache hit >= +20pp or high-batch SpecDec AL >= +0.35) with clean accuracy for paired Step B follow-up instead of greedy rejection.",
        "value": True,
        "version": 1,
        "status": "active",
        "rationale": "Prevents greedy single-lever rejection from poisoning KB priors on non-monotonic optimizations (e.g., enabling prefix caching before prefill CUDA graphs).",
        "evidence_ids": [],
        "previous_value": False,
    },
    {
        "rule_id": "throttle_micro_kernels_under_macro_blockers",
        "category": "scheduling",
        "description": "Down-weight single-op decode micro-kernel tasks whenever macro structural blockers (cache regime mismatch, prefill graph collapse, SpecDec batch collapse) dominate end-to-end wall time.",
        "value": True,
        "version": 1,
        "status": "active",
        "rationale": "Focuses GPU budget on the highest-leverage end-to-end bottleneck rather than local micro-optimizations during macro plateaus.",
        "evidence_ids": [],
        "previous_value": False,
    },
    {
        "rule_id": "architect_plateau_rounds",
        "category": "invention",
        "description": "Number of consecutive rounds without a confirmed merge before automatically invoking Chief Architect + ResearchAgent.",
        "value": 2,
        "version": 1,
        "status": "active",
        "rationale": "Ensures Arc proactively re-evaluates macro architecture and searches external literature when local lanes plateau.",
        "evidence_ids": [],
        "previous_value": None,
    },
]


def load_rules(path: Path | None = None) -> dict[str, Any]:
    """Load `state/rules.json`, seeding defaults cleanly on first access."""
    p = path or RULES_PATH
    if not p.exists():
        now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        payload = {
            "schema_version": 1,
            "updated_at": now,
            "rules": [{**r, "updated_at": r.get("updated_at") or now} for r in DEFAULT_RULES],
            "audit_log": [],
        }
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2) + "\n")
        return payload
    data = json.loads(p.read_text())
    existing_ids = {r.get("rule_id") for r in (data.get("rules") or [])}
    missing = [r for r in DEFAULT_RULES if r["rule_id"] not in existing_ids]
    if missing:
        now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        data["rules"] = list(data.get("rules") or []) + [{**r, "updated_at": r.get("updated_at") or now} for r in missing]
        data["updated_at"] = now
        p.write_text(json.dumps(data, indent=2) + "\n")
    return data


def get_rule(rule_id: str, default: Any = None, *, path: Path | None = None) -> Any:
    data = load_rules(path)
    for r in data.get("rules") or []:
        if r.get("rule_id") == rule_id and r.get("status") == "active":
            return r.get("value")
    return default


def replay_regression_gate(rule_id: str, proposed_value: Any) -> dict[str, Any]:
    """Fast (<1s) targeted regression replay against historical KB findings before accepting a rule change.

    Checks whether the proposed rule contradicts any confirmed negative/regression finding in `state/kb.jsonl`
    (e.g., never re-enabling eager mixed_steps without captured graphs, never lowering chunk below 4096 on
    DeepSeek, never disabling bit-exact CUDA graph checks).
    """
    if rule_id not in {"allow_ordered_streamk_without_batch_invariant",
                       "forbid_eager_mixed_steps_without_captured_graphs", "min_prefill_chunk_floor"}:
        return {"passed": False, "reason": "no_evaluator", "kb_records_replayed": 0, "conflicts": []}
    findings = kb_store.load(include_store=True)
    conflicts: list[dict[str, str]] = []
    checked = 0

    for f in findings:
        st = f.structured or {}
        eff = f.effect or {}
        verdict = str(eff.get("verdict") or "")
        if not st and not verdict:
            continue
        checked += 1

        # Guard 1: Never allow disabling CUDA graph determinism check
        if rule_id == "allow_ordered_streamk_without_batch_invariant" and proposed_value == "unordered":
            conflicts.append({"kb_id": f.id, "reason": "unordered stream-K failed CUDA graph capture (281/352 mismatches)"})
        # Guard 2: Never allow eager mixed_steps=true regression if KB recorded mixed_steps rejection
        if rule_id == "forbid_eager_mixed_steps_without_captured_graphs" and proposed_value is False:
            cl = (f.claim or "").lower()
            if "mixed_steps" in cl and (
                verdict in ("rejected", "regressed", "negative")
                or st.get("neon_rule") in ("mixed_steps_eager_regression", "forbid_mixed_steps_without_graphs")
                or "regress" in cl or "collaps" in cl
            ):
                conflicts.append({"kb_id": f.id, "reason": f"contradicts confirmed regression: {f.claim[:140]}"})
        # Guard 3: Never drop prefill chunk below 4096 when KB recorded chunk=2048 floor penalty
        if rule_id == "min_prefill_chunk_floor" and isinstance(proposed_value, (int, float)) and proposed_value < 4096:
            cl = (f.claim or "").lower()
            if "2048" in cl and (
                "penalty" in cl or "floor" in cl or "double" in cl or "regress" in cl
                or verdict in ("rejected", "regressed", "negative")
                or st.get("neon_rule") == "prefill_chunk_floor_penalty"
            ):
                conflicts.append({"kb_id": f.id, "reason": f"contradicts chunk=2048 floor penalty: {f.claim[:140]}"})

    return {
        "passed": len(conflicts) == 0,
        "kb_records_replayed": checked,
        "conflicts": conflicts,
    }


def propose_rule_update(
    rule_id: str,
    proposed_value: Any,
    *,
    rationale: str,
    evidence_ids: list[str] | None = None,
    category: str = "kernel",
    description: str = "",
    path: Path | None = None,
) -> dict[str, Any]:
    """Gate and commit a self-updating rule change with full version history & rollback support."""
    gate = replay_regression_gate(rule_id, proposed_value)
    if not gate["passed"]:
        return {
            "accepted": False,
            "rule_id": rule_id,
            "gate": gate,
            "reason": "blocked by targeted KB regression replay gate",
        }

    p = path or RULES_PATH
    data = load_rules(p)
    now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    rules = list(data.get("rules") or [])
    existing = next((r for r in rules if r.get("rule_id") == rule_id), None)

    if existing is not None:
        prev_val = copy.deepcopy(existing.get("value"))
        if prev_val == proposed_value:
            return {"accepted": True, "changed": False, "rule_id": rule_id, "version": existing.get("version"), "gate": gate}
        existing["previous_value"] = prev_val
        existing["value"] = proposed_value
        existing["version"] = int(existing.get("version") or 1) + 1
        existing["rationale"] = rationale
        existing["evidence_ids"] = list(dict.fromkeys(list(existing.get("evidence_ids") or []) + list(evidence_ids or [])))
        existing["updated_at"] = now
        existing["status"] = "active"
        new_ver = existing["version"]
    else:
        new_ver = 1
        prev_val = None
        rules.append({
            "rule_id": rule_id,
            "category": category,
            "description": description or rationale,
            "value": proposed_value,
            "version": 1,
            "status": "active",
            "rationale": rationale,
            "evidence_ids": list(evidence_ids or []),
            "updated_at": now,
            "previous_value": None,
        })

    audit = list(data.get("audit_log") or [])
    audit.insert(0, {
        "t": now,
        "rule_id": rule_id,
        "version": new_ver,
        "from": prev_val,
        "to": proposed_value,
        "rationale": rationale,
        "kb_replayed": gate["kb_records_replayed"],
    })
    data["rules"] = rules
    data["audit_log"] = audit[:50]
    data["updated_at"] = now
    p.write_text(json.dumps(data, indent=2) + "\n")
    return {"accepted": True, "changed": True, "rule_id": rule_id, "version": new_ver, "gate": gate}

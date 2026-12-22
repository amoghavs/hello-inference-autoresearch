"""Pure-physics `rank()` engine: zero magic multipliers, dual p50/p90 headroom, orthogonal k=3 portfolio.

Scoring contract (frozen design):
- `p50_headroom`:
  - Compute / kernel / graph levers: Option 3 (`ncu` empirical recoverable_ms) primary, Option 2
    (sanity-checked analytical roofline with measured-share fail-safe) fallback.
  - `MEM-KV` / `STATE-CKPT` levers: `prefill_share * max(0, target_hit_rate - cache_hit_rate)`.
  - `SPECDEC` levers: `decode_share * max(0, 1 - al_current / al_ceiling)` using Option 2B empirical AL probe.
- `p90_tail_headroom`:
  - `total_tail_gap = max(0, 1 - p90_intvty / p50_intvty)`
  - Zero-constant `ms`-ratio split between `kv_stall_ms` and `chunk_stall_ms`:
    `w_kv = kv_stall_ms / (kv_stall_ms + chunk_stall_ms)`, `w_chunk = 1 - w_kv`.
- `priority_score = max(p50_headroom, p90_tail_headroom)`.
- Same-subphase tie-breaker (Option 3B): lower-scope first (`config/flag -> Python/Rust -> CUDA/Triton`),
  then Architect / proposal order.
- Orthogonal portfolio (`k = 3`): distinct optimization areas and non-overlapping target files.
- Lane-class budgets: `kernels`/`step` = 90 min (with WIP branch resume); `sched`/`runtime`/`specdec` = 45 min.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from arc import memory_store, ncu_probe

# Standardized 7-area optimization taxonomy
AREAS: tuple[str, ...] = (
    "MEM-KV",
    "STATE-CKPT",
    "PREFILL-GRAPH",
    "PREFILL-KERN",
    "DECODE-KERN",
    "SPECDEC",
    "SCHED-MESH",
)

# Option 3B tie-break ordering (lower integer wins exact physical_headroom ties)
SCOPE_RANK: dict[str, int] = {
    "config": 0,
    "flag": 0,
    "runtime": 1,
    "sched": 1,
    "graph": 1,
    "python": 1,
    "rust": 1,
    "kernel": 2,
    "cuda": 2,
    "triton": 2,
}

# Lane-class wall-clock budgets (minutes)
LANE_BUDGET_MIN: dict[str, int] = {
    "kernels": 90,
    "step": 90,
    "sched": 45,
    "runtime": 45,
    "specdec": 45,
    "arith": 45,
    "quant": 45,
}

MIN_HEADROOM: float = 0.02


@dataclass(frozen=True)
class Telemetry:
    """Measured baseline telemetry driving pure-physics `rank()`."""

    prefill_share: float
    decode_share: float
    p50_intvty: float
    p90_intvty: float
    cache_hit_rate: float
    evictions: int = 0
    kv_slabs: int = 0
    mean_prompt_tokens: float = 32768.0
    prefill_tok_per_ms: float = 15.0
    prefill_chunk_ms: float = 200.0
    al_current: float = 1.0
    al_ceiling: float = 1.0  # from Option 2B 15-second empirical probe on R0
    target_hit_rate: float = 0.95
    model_family: str = "*"
    # Optional Option-3 ncu per-subphase recoverable_ms/measured_ms maps, keyed by subphase
    ncu_subphases: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    # Option-2 fallback accounting rows (each: regime, phase, measured_ms, floor_ms, total)
    accounting_rows: Sequence[Mapping[str, Any]] = field(default_factory=tuple)


def lane_budget_minutes(lane: str, *, bundled_prereq: bool = False) -> int:
    """Return lane-class coding budget in minutes (Option A bundled levers get the 90-min tier)."""
    if bundled_prereq:
        return 90
    return LANE_BUDGET_MIN.get(lane, 45)


def infer_area(lever: Mapping[str, Any]) -> str:
    """Classify a lever into one of the 7 standardized optimization areas."""
    explicit = str(lever.get("area") or "").upper()
    if explicit in AREAS:
        return explicit
    text = f"{lever.get('lever', '')} {lever.get('phase', '')} {lever.get('subphase', '')}".lower()
    lane = str(lever.get("lane") or "").lower()
    if lane == "specdec" or re.search(r"\b(mtp|specdec|speculative|dspark|draft_tokens)\b", text):
        return "SPECDEC"
    if re.search(r"(host[-_ ]?dram|host[-_ ]?tier|host[-_ ]?kv|ple.*offload|uva|window[-_ ]?publish|kv[-_ ]?slab|gmu|evict)", text):
        return "MEM-KV"
    if re.search(r"(state[-_ ]?block|state[-_ ]?ckpt|checkpoint|fla[-_ ]?state|swa[-_ ]?replay)", text):
        return "STATE-CKPT"
    if re.search(r"(prefill.*graph|piecewise.*graph|breakable.*graph|prefill_short|prefill_chunk|token_memo)", text):
        return "PREFILL-GRAPH"
    if lane == "kernels" and "prefill" in text:
        return "PREFILL-KERN"
    if re.search(r"(wgmma.*prefill|qsa[-_ ]?prefill|far_fa|shear|varlen.*conv1d|tp.*prefill.*indexer)", text):
        return "PREFILL-KERN"
    if lane == "sched" or re.search(r"(mixed_steps|chunk|short[-_ ]?first|decode_turns|allreduce|tp4|ep4)", text):
        return "SCHED-MESH"
    if "prefill" in text:
        return "PREFILL-KERN"
    return "DECODE-KERN"


def infer_scope_rank(lever: Mapping[str, Any]) -> int:
    """Option 3B tie-breaker: 0 = config/flag, 1 = Python/Rust runtime/graph/sched, 2 = custom CUDA/Triton kernel."""
    explicit = str(lever.get("scope") or "").lower()
    if explicit in SCOPE_RANK:
        return SCOPE_RANK[explicit]
    text = str(lever.get("lever") or "").lower()
    lane = str(lever.get("lane") or "").lower()
    if re.search(r"(wgmma|triton|cutlass|deepgemm|ptx|megakernel|custom.*kernel|sm90)", text) or lane == "kernels":
        return 2
    if re.search(r"(arc_engine\.json|flag|gmu|chunk_size|draft_tokens|config)", text):
        return 0
    return 1


def tail_weights(t: Telemetry) -> tuple[float, float, float]:
    """Compute `(total_tail_gap, w_kv, w_chunk)` using the zero-constant `ms`-ratio split."""
    if t.p50_intvty <= 0.0:
        return 0.0, 0.5, 0.5
    total_tail_gap = max(0.0, 1.0 - (t.p90_intvty / t.p50_intvty))
    if total_tail_gap <= 0.0:
        return 0.0, 0.0, 0.0
    miss_rate = max(0.0, 1.0 - min(1.0, max(0.0, t.cache_hit_rate)))
    kv_stall_ms = (miss_rate * max(0.0, t.mean_prompt_tokens) / max(1e-6, t.prefill_tok_per_ms)) if (
        t.evictions > 0 or miss_rate > 0.0
    ) else 0.0
    chunk_stall_ms = max(0.0, t.prefill_chunk_ms)
    denom = kv_stall_ms + chunk_stall_ms
    if denom <= 0.0:
        return total_tail_gap, 0.5, 0.5
    w_kv = kv_stall_ms / denom
    return total_tail_gap, w_kv, 1.0 - w_kv


def _subphase_headroom(subphase: str | None, regime_kind: str, t: Telemetry) -> tuple[float, str, bool]:
    """Return `(p50_headroom, source, floor_invalid)` using Option 3 (`ncu`) primary or Option 2 fallback."""
    share = t.prefill_share if regime_kind == "prefill" else t.decode_share
    # Option 3 (primary): empirical ncu hardware counters
    if t.ncu_subphases:
        total_ms = sum(float(v.get("measured_ms") or 0.0) for k, v in t.ncu_subphases.items()
                       if k.startswith(f"{regime_kind}:") or (regime_kind == "decode" and ":" not in k))
        if total_ms > 0.0:
            key = subphase if (subphase and subphase in t.ncu_subphases) else None
            if key is None and subphase:
                prefixed = f"{regime_kind}:{subphase}"
                if prefixed in t.ncu_subphases:
                    key = prefixed
            if key is not None:
                rec = float(t.ncu_subphases[key].get("recoverable_ms") or 0.0)
                return share * min(1.0, max(0.0, rec / total_ms)), "ncu_opt3", False
            # Sum across all subphases in this regime when lever targets the whole regime
            rec_all = sum(float(v.get("recoverable_ms") or 0.0) for k, v in t.ncu_subphases.items()
                          if k.startswith(f"{regime_kind}:") or (regime_kind == "decode" and ":" not in k))
            return share * min(1.0, max(0.0, rec_all / total_ms)), "ncu_opt3", False

    # Option 2 (fallback): sanity-checked analytical roofline with fail-safe measured-share fallback
    rows = [r for r in t.accounting_rows if str(r.get("regime") or "").startswith(regime_kind)]
    totals = {str(r["regime"]): float(r.get("measured_ms") or 0.0) for r in rows if r.get("total")}
    # For prefill rows without a separate total row, the row itself is the total
    if not totals and rows:
        totals = {str(r["regime"]): float(r.get("measured_ms") or 0.0) for r in rows}
    phase_name = (subphase or "").split(":", 1)[-1]
    matched = [r for r in rows if not r.get("total") and (not phase_name or str(r.get("phase") or "") == phase_name)]
    if not matched:
        matched = [r for r in rows if not r.get("total")] or rows
    if not matched:
        return 0.0, "opt2_empty", False
    fracs: list[float] = []
    any_invalid = False
    for r in matched:
        wall = totals.get(str(r.get("regime") or ""), float(r.get("measured_ms") or 0.0))
        if wall <= 0.0:
            continue
        rec_ms, invalid = ncu_probe.option2_recoverable_ms(float(r.get("measured_ms") or 0.0), r.get("floor_ms"))
        any_invalid = any_invalid or invalid
        fracs.append(min(1.0, max(0.0, rec_ms / wall)))
    if not fracs:
        return 0.0, "opt2_empty", any_invalid
    return share * (sum(fracs) / len(fracs)), "roofline_opt2", any_invalid


def score_lever(lever: Mapping[str, Any], t: Telemetry) -> dict[str, Any]:
    """Compute pure-physics `p50_headroom`, `p90_tail_headroom`, and `score = max(p50, p90)`."""
    area = infer_area(lever)
    total_tail_gap, w_kv, w_chunk = tail_weights(t)
    p50_h = 0.0
    p90_h = 0.0
    source = "physics"
    floor_invalid = False
    subphase = str(lever.get("subphase") or lever.get("phase") or "")

    if area in ("MEM-KV", "STATE-CKPT"):
        hit_gap = max(0.0, t.target_hit_rate - min(1.0, max(0.0, t.cache_hit_rate)))
        p50_h = t.prefill_share * hit_gap
        p90_h = total_tail_gap * w_kv
        source = "kv_recompute"
    elif area == "SPECDEC":
        if t.al_ceiling > t.al_current and t.al_ceiling > 1.0:
            p50_h = t.decode_share * max(0.0, 1.0 - (t.al_current / t.al_ceiling))
        p90_h = 0.0
        source = "specdec_al_probe"
    elif area in ("PREFILL-KERN", "PREFILL-GRAPH"):
        p50_h, source, floor_invalid = _subphase_headroom(subphase or None, "prefill", t)
        p90_h = total_tail_gap * w_chunk
    elif area == "SCHED-MESH":
        p50_h, source, floor_invalid = _subphase_headroom(subphase or None, "prefill", t)
        p90_h = total_tail_gap * w_chunk
    else:  # DECODE-KERN
        p50_h, source, floor_invalid = _subphase_headroom(subphase or None, "decode", t)
        p90_h = 0.0

    score = max(p50_h, p90_h)
    return {
        **dict(lever),
        "area": area,
        "scope_rank": infer_scope_rank(lever),
        "p50_headroom": round(p50_h, 5),
        "p90_tail_headroom": round(p90_h, 5),
        "score": round(score, 5),
        "priority_score": round(score, 5),
        "headroom_source": source,
        "floor_invalid": floor_invalid,
        "budget_min": lane_budget_minutes(
            str(lever.get("lane") or "step"),
            bundled_prereq=bool(lever.get("bundled_prereq")),
        ),
    }


def regime_shifted(prev: Telemetry, cur: Telemetry) -> bool:
    """Return True when a merge materially shifted regime (`|delta prefill_share| >= 10 pp` or `kv_slabs >= 25%`)."""
    if abs(cur.prefill_share - prev.prefill_share) >= 0.10:
        return True
    if prev.kv_slabs > 0 and abs(cur.kv_slabs - prev.kv_slabs) / prev.kv_slabs >= 0.25:
        return True
    return False


def rank_levers(
    levers: Sequence[Mapping[str, Any]],
    t: Telemetry,
    *,
    attempted_in_regime: set[str] | None = None,
    antipatterns: list[dict[str, Any]] | None = None,
    min_headroom: float = MIN_HEADROOM,
) -> list[dict[str, Any]]:
    """Score, filter (anti-patterns & already-attempted), and sort levers strictly by pure physics."""
    tried = attempted_in_regime or set()
    scored: list[dict[str, Any]] = []
    for idx, lv in enumerate(levers):
        name = str(lv.get("lever") or "")
        if not name or name in tried:
            continue
        if lv.get("status") not in (None, "proposed"):
            continue
        if not lv.get("override_antipattern"):
            ap = memory_store.match_antipattern(
                name, model_family=t.model_family, mean_isl=t.mean_prompt_tokens, antipatterns=antipatterns
            )
            if ap is not None:
                continue
        item = score_lever(lv, t)
        if item["score"] < min_headroom:
            continue
        item["_order"] = int(lv.get("architect_order", idx))
        scored.append(item)
    # Sort: highest physical headroom first; Option 3B tie-breaker: lower scope first, then Architect/proposal order.
    scored.sort(key=lambda x: (-x["score"], x["scope_rank"], x["_order"]))
    for x in scored:
        x.pop("_order", None)
    return scored


def select_orthogonal_portfolio(scored: Sequence[Mapping[str, Any]], k: int = 3) -> list[dict[str, Any]]:
    """Pick up to `k` top-scoring levers from distinct optimization areas with non-overlapping target files."""
    picked: list[dict[str, Any]] = []
    used_areas: set[str] = set()
    used_files: set[str] = set()
    for item in scored:
        area = str(item.get("area") or infer_area(item))
        files = {str(f) for f in (item.get("target_files") or []) if f}
        if area in used_areas:
            continue
        if files and (files & used_files):
            continue
        picked.append(dict(item))
        used_areas.add(area)
        used_files |= files
        if len(picked) >= k:
            break
    return picked

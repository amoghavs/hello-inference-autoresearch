"""3-part firewalled cross-campaign memory (zero float multipliers in rank()).

1. `antipatterns.json`: verified dead ends keyed by `(model_family, regime_predicate)` used strictly for
   pre-rank filtering and Chief Architect warnings.
2. `playbooks.json`: proven winning techniques added to `winner-r0` as ordinary unboosted candidate seeds.
3. `hw_calibration.json`: empirical GPU bandwidth / compute constants used strictly by Option-2 fallback floors.

None of these stores ever injects a numeric score multiplier into `rank()`.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

DEFAULT_DIR = Path(__file__).resolve().parent / "memory"

BUILTIN_ANTIPATTERNS: tuple[dict[str, Any], ...] = (
    {
        "id": "ap-mixed-steps-long-ctx",
        "technique_id": "SM-2",
        "pattern": r"mixed[_ ]?steps",
        "model_family": "*",
        "min_mean_isl": 16384,
        "reason": "mixed_steps=True starved long prompts across 3 campaigns when mean_isl >= 16K",
    },
    {
        "id": "ap-hc-fused-hopper-ds",
        "technique_id": "DK-10",
        "pattern": r"HC_FUSED|hc_fused",
        "model_family": "deepseek_v41",
        "min_mean_isl": 0,
        "reason": "RESIN_M_HC_FUSED=1 regressed Hopper b=16 decode by +30.6% via register/occupancy pressure",
    },
)

BUILTIN_PLAYBOOKS: tuple[dict[str, Any], ...] = (
    {
        "technique_id": "MK-1",
        "area": "MEM-KV",
        "subphase": "kv_recompute",
        "scope": "runtime",
        "lane": "sched",
        "lever": "Pinned Host-DRAM KV+STATE prefix tier with prompt-boundary write-through and turn eviction",
    },
    {
        "technique_id": "MK-2",
        "area": "MEM-KV",
        "subphase": "kv_recompute",
        "scope": "runtime",
        "lane": "runtime",
        "lever": "UVA zero-copy pinned CPU RAM offload for large embedding/PLE tables + activation reserve right-sizing",
    },
    {
        "technique_id": "PK-1",
        "area": "PREFILL-KERN",
        "subphase": "prefill:attention",
        "scope": "kernel",
        "lane": "kernels",
        "lever": "Hopper SM90 BF16 WGMMA sparse attention prefill scorer + grouped sparse attention",
    },
    {
        "technique_id": "PK-2",
        "area": "PREFILL-KERN",
        "subphase": "prefill:moe",
        "scope": "kernel",
        "lane": "kernels",
        "lever": "Hopper SM90 WGMMA FP8 grouped MoE prefill + 2-kernel GPU route bucketing",
    },
    {
        "technique_id": "PG-1",
        "area": "PREFILL-GRAPH",
        "subphase": "prefill:launch_gap",
        "scope": "runtime",
        "lane": "runtime",
        "lever": "Breakable piecewise prefill CUDA graphs + prefill_short capture for variable-length continuations",
    },
    {
        "technique_id": "SD-1",
        "area": "SPECDEC",
        "subphase": "specdec",
        "scope": "config",
        "lane": "specdec",
        "lever": "Full-concurrency CUDA-graphed MTP speculative decoding with warm prefix draft-state persistence",
    },
)

BUILTIN_HW_CALIBRATION: dict[str, dict[str, float]] = {
    "H100": {"hbm_bw_gbs": 3350.0, "fp8_tflops": 1979.0, "pcie_uva_gbs": 48.0},
    "H200": {"hbm_bw_gbs": 4800.0, "fp8_tflops": 1979.0, "pcie_uva_gbs": 52.0},
    "B200": {"hbm_bw_gbs": 8000.0, "fp8_tflops": 4500.0, "pcie_uva_gbs": 56.0},
}


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def load_antipatterns(root: Path = DEFAULT_DIR) -> list[dict[str, Any]]:
    data = _read_json(root / "antipatterns.json")
    extra = [x for x in data if isinstance(x, dict)] if isinstance(data, list) else []
    seen = {x.get("id") for x in extra if x.get("id")}
    return [*extra, *(x for x in BUILTIN_ANTIPATTERNS if x["id"] not in seen)]


def load_playbooks(root: Path = DEFAULT_DIR) -> list[dict[str, Any]]:
    data = _read_json(root / "playbooks.json")
    extra = [x for x in data if isinstance(x, dict)] if isinstance(data, list) else []
    seen = {x.get("technique_id") for x in extra if x.get("technique_id")}
    return [*extra, *(x for x in BUILTIN_PLAYBOOKS if x["technique_id"] not in seen)]


def load_hw_calibration(root: Path = DEFAULT_DIR) -> dict[str, dict[str, float]]:
    data = _read_json(root / "hw_calibration.json")
    merged = {k: dict(v) for k, v in BUILTIN_HW_CALIBRATION.items()}
    if isinstance(data, dict):
        for gpu, vals in data.items():
            if isinstance(vals, dict):
                merged[str(gpu)] = {**merged.get(str(gpu), {}), **{k: float(v) for k, v in vals.items()}}
    return merged


def match_antipattern(
    lever: str,
    *,
    model_family: str = "*",
    mean_isl: float = 0.0,
    antipatterns: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Return the first matching anti-pattern record for `(lever, model_family, mean_isl)`, else None."""
    for ap in (antipatterns if antipatterns is not None else load_antipatterns()):
        fam = str(ap.get("model_family") or "*")
        if fam != "*" and fam.lower() != (model_family or "").lower():
            continue
        if mean_isl < float(ap.get("min_mean_isl") or 0.0):
            continue
        pat = str(ap.get("pattern") or "")
        if pat and re.search(pat, lever, re.I):
            return ap
    return None

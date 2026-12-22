"""Wave-2 Pure-Physics Round-0 Multi-GPU Layout Shootout with Option-2 Independent Target Forking.

Replaces hardcoded `arc/decider.py` (`deepseek_v41`/`H200` curve fits) with a model-agnostic 3-step selector:
1. Enumerate valid `(tp, dp_attn, ep, cp)` splits from checkpoint `config.json` + GPU count `N`.
2. Physics pre-filter (HBM KV capacity + comm balance) down to the top 2-3 feasible layouts.
3. Evaluate short `120 s` (discard first `60 s`) shootout results; when top-2 layouts are borderline (`<= 15%`)
   or Pareto-split (one wins latency/p90, the other wins throughput/KV capacity), fork independent targets
   (Option 2) so no promising topology branch is pruned prematurely.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class Layout:
    tp: int
    dp_attn: int
    ep: int
    cp: int

    @property
    def name(self) -> str:
        parts = []
        if self.tp > 1:
            parts.append(f"tp{self.tp}")
        if self.dp_attn > 1:
            parts.append(f"adp{self.dp_attn}")
        if self.cp > 1:
            parts.append(f"cp{self.cp}")
        if self.ep > 1:
            parts.append(f"ep{self.ep}")
        return "-".join(parts) or "tp1"


def enumerate_layouts(
    gpu_count: int,
    model_cfg: Mapping[str, Any],
    *,
    gpu_hbm_gb: float = 96.0,
    min_kv_gb_per_gpu: float = 8.0,
) -> list[Layout]:
    """Enumerate all hardware-valid `(tp, dp_attn, ep, cp)` splits that fit weights + minimum KV headroom."""
    n = max(1, int(gpu_count))
    if n == 1:
        return [Layout(tp=1, dp_attn=1, ep=1, cp=1)]

    n_heads = int(model_cfg.get("num_attention_heads") or model_cfg.get("n_heads") or 64)
    n_experts = int(model_cfg.get("num_experts") or model_cfg.get("n_routed_experts") or 0)
    dense_gb = float(model_cfg.get("dense_weights_gb") or 0.0)
    expert_gb = float(model_cfg.get("expert_weights_gb") or 0.0)
    total_gb = float(model_cfg.get("total_weights_gb") or (dense_gb + expert_gb))
    if dense_gb == 0.0 and expert_gb == 0.0:
        dense_gb = total_gb

    divisors = [d for d in range(1, n + 1) if n % d == 0]
    ep_choices = [d for d in divisors if n_experts == 0 or n_experts % d == 0] if n_experts > 0 else [1]
    if n_experts > 0 and n in ep_choices:
        ep_choices = [n] + [e for e in ep_choices if e != n]

    seen: set[Layout] = set()
    out: list[Layout] = []
    for tp in divisors:
        if n_heads % tp != 0:
            continue
        rem = n // tp
        for dp in divisors:
            if rem % dp != 0:
                continue
            cp = rem // dp
            for ep in ep_choices:
                # Per-GPU weight footprint: dense sharded by tp, experts sharded by ep (or tp when ep==1)
                w_per_gpu = dense_gb / tp + (expert_gb / ep if ep > 1 else expert_gb / tp)
                if w_per_gpu + min_kv_gb_per_gpu > gpu_hbm_gb:
                    continue
                lay = Layout(tp=tp, dp_attn=dp, ep=ep, cp=cp)
                if lay not in seen:
                    seen.add(lay)
                    out.append(lay)
    return out


def prefilter_layouts(
    layouts: Sequence[Layout],
    *,
    mean_isl: float = 32768.0,
    max_candidates: int = 3,
) -> list[Layout]:
    """Select up to `max_candidates` structurally diverse layouts (TP-first, hybrid/DP, CP for long context)."""
    if len(layouts) <= max_candidates:
        return list(layouts)
    chosen: list[Layout] = []

    def pick_first(pred) -> None:
        for lay in layouts:
            if lay not in chosen and pred(lay):
                chosen.append(lay)
                return

    # 1. Pure TP (+ max EP if MoE): strongest single-request latency & zero cross-rank lockstep
    pick_first(lambda x: x.dp_attn == 1 and x.cp == 1 and x.ep == max(l.ep for l in layouts))
    # 2. Hybrid TP+DP or pure ADP (+ EP): highest aggregate HBM KV capacity
    pick_first(lambda x: x.dp_attn > 1 and x.cp == 1)
    # 3. Context-parallel split when long prompts dominate (>= 32K)
    if mean_isl >= 32768.0:
        pick_first(lambda x: x.cp > 1)
    for lay in layouts:
        if len(chosen) >= max_candidates:
            break
        if lay not in chosen:
            chosen.append(lay)
    return chosen[:max_candidates]


def evaluate_shootout(
    results: Sequence[Mapping[str, Any]],
    *,
    borderline_pct: float = 15.0,
) -> dict[str, Any]:
    """Decide single winner vs. Option-2 independent target forking from empirical shootout results.

    Each item in `results`: `{"layout": Layout | dict, "tput_per_gpu": float, "p50_intvty": float,
    "p90_intvty": float, "p90_ttft": float, "error": str | None}`.
    """
    valid = [r for r in results if not r.get("error") and (r.get("tput_per_gpu") or 0) > 0 and (r.get("p90_intvty") or 0) > 0]
    if not valid:
        return {"action": "failed", "winner": None, "targets": [], "reason": "no valid layout shootout result"}
    if len(valid) == 1:
        return {"action": "single", "winner": valid[0], "targets": [valid[0]], "reason": "only one valid layout"}

    # Rank by composite throughput x p90 interactivity, and also find best p90 vs best throughput separately
    by_combo = sorted(valid, key=lambda r: -(float(r["tput_per_gpu"]) * float(r["p90_intvty"])))
    best_tput = max(valid, key=lambda r: float(r["tput_per_gpu"]))
    best_p90 = max(valid, key=lambda r: float(r["p90_intvty"]))

    top1, top2 = by_combo[0], by_combo[1]
    # Option 2 Case A: Pareto-split (one layout wins throughput/KV, a different layout wins p90 interactivity)
    if best_tput["layout"] != best_p90["layout"]:
        return {
            "action": "fork_targets",
            "winner": top1,
            "targets": [best_p90, best_tput],
            "reason": "Pareto-split across layouts (distinct p90-interactivity leader vs throughput leader); forking independent targets",
        }
    # Option 2 Case B: Borderline gap (<= borderline_pct on EITHER throughput or p90 interactivity)
    tput_gap = 100.0 * (float(top1["tput_per_gpu"]) / float(top2["tput_per_gpu"]) - 1.0)
    p90_gap = 100.0 * (float(top1["p90_intvty"]) / float(top2["p90_intvty"]) - 1.0)
    if tput_gap <= borderline_pct or p90_gap <= borderline_pct:
        return {
            "action": "fork_targets",
            "winner": top1,
            "targets": [top1, top2],
            "reason": f"borderline gap (tput {tput_gap:+.1f}%, p90i {p90_gap:+.1f}% <= {borderline_pct:g}%); forking independent targets",
        }
    return {
        "action": "single",
        "winner": top1,
        "targets": [top1],
        "reason": f"clear winner (tput {tput_gap:+.1f}%, p90i {p90_gap:+.1f}% > {borderline_pct:g}%)",
    }


def fork_target_specs(base_spec: Mapping[str, Any], decision: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Materialize independent per-layout campaign spec copies for Option-2 target forking."""
    specs: list[dict[str, Any]] = []
    for item in decision.get("targets") or []:
        lay = item["layout"]
        lay_dict = asdict(lay) if isinstance(lay, Layout) else dict(lay)
        lay_name = lay.name if isinstance(lay, Layout) else str(lay_dict.get("name") or f"tp{lay_dict.get('tp', 1)}")
        sp = copy.deepcopy(dict(base_spec))
        sp["layout_target"] = {**lay_dict, "name": lay_name}
        sp["note"] = f"{sp.get('note') or ''} [layout={lay_name}]".strip()
        specs.append(sp)
    return specs

"""Arc Lean gate helpers: Noise-Aware Pareto judge, conditional paired A/B, and Tier-0 negctl preflight."""
from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

# Narrow runtime-only KV allocator and CUDA graph capture paths (never triggers on tests/docs/unrelated files).
KV_GRAPH_RUNTIME_RE = re.compile(
    r"(?:^|/)(?:paged_kv|kv_cache|cache_pool|cache|cuda|graphs?|prefill_graph|state_ckpt)\.(?:py|rs|cu|cc|cpp)$",
    re.I,
)
CATASTROPHIC_KL_DEFAULT: float = 0.25


def _geomean(vals: Sequence[float]) -> float | None:
    pos = [float(v) for v in vals if v is not None and float(v) > 0.0 and math.isfinite(float(v))]
    return math.exp(sum(math.log(v) for v in pos) / len(pos)) if pos else None


def pareto_judge(
    cand_points: Sequence[Mapping[str, Any]],
    base_points: Sequence[Mapping[str, Any]],
    *,
    baseline_noise_pct: float = 3.0,
    kl_k3: float | None = None,
    catastrophic_kl: float = CATASTROPHIC_KL_DEFAULT,
) -> dict[str, Any]:
    """Single noise-aware Pareto rule replacing 7 hardcoded speed cutoffs.

    - Catastrophic KL circuit-breaker (`kl_k3 > catastrophic_kl`) rejects immediately; mid-range KL does not spam alerts.
    - `win_bar = max(3.0, 1.5 * baseline_noise_pct)`
    - `reg_bar = max(15.0, 2.5 * baseline_noise_pct)`
    - Confirmed if any primary metric (`p90_intvty`, `p50_intvty`, `output_tput_per_gpu`) gains `>= win_bar`
      without regressing any guard metric (`p90_intvty`, `p50_intvty`, `p90_ttft`) beyond `reg_bar`.
    """
    if kl_k3 is not None and float(kl_k3) > catastrophic_kl:
        return {
            "verdict": "rejected",
            "reason": f"catastrophic KL divergence {float(kl_k3):.4f} > {catastrophic_kl:g}",
            "blocked": ["catastrophic_kl"],
            "win_bar_pct": None,
            "reg_bar_pct": None,
        }

    b_by_c = {int(p["conc"]): p for p in base_points if p.get("conc") and p.get("valid") is not False}
    p90_r, p50_r, tput_r, ttft_r = [], [], [], []
    for p in cand_points:
        c = int(p.get("conc") or 0)
        b = b_by_c.get(c)
        if not b or p.get("valid") is False:
            continue
        if (b.get("p90_intvty") or 0) > 0 and (p.get("p90_intvty") or 0) > 0:
            p90_r.append(float(p["p90_intvty"]) / float(b["p90_intvty"]))
        if (b.get("p50_intvty") or 0) > 0 and (p.get("p50_intvty") or 0) > 0:
            p50_r.append(float(p["p50_intvty"]) / float(b["p50_intvty"]))
        b_out = b.get("output_tput_per_gpu") or b.get("tput_per_gpu") or 0
        c_out = p.get("output_tput_per_gpu") or p.get("tput_per_gpu") or 0
        if b_out > 0 and c_out > 0:
            tput_r.append(float(c_out) / float(b_out))
        if (b.get("p90_ttft") or 0) > 0 and (p.get("p90_ttft") or 0) > 0:
            # Faster TTFT => positive gain (base / cand > 1)
            ttft_r.append(float(b["p90_ttft"]) / float(p["p90_ttft"]))

    noise = max(0.0, float(baseline_noise_pct))
    win_bar = max(3.0, 1.5 * noise)
    reg_bar = max(15.0, 2.5 * noise)

    def pct(rs: list[float]) -> float | None:
        g = _geomean(rs)
        return round((g - 1.0) * 100.0, 2) if g is not None else None

    d_p90, d_p50, d_tput, d_ttft = pct(p90_r), pct(p50_r), pct(tput_r), pct(ttft_r)
    regressions: list[str] = []
    if d_p90 is not None and d_p90 <= -reg_bar:
        regressions.append(f"p90 interactivity {d_p90:+.1f}% <= -{reg_bar:.1f}%")
    if d_p50 is not None and d_p50 <= -reg_bar:
        regressions.append(f"p50 interactivity {d_p50:+.1f}% <= -{reg_bar:.1f}%")
    if d_ttft is not None and d_ttft <= -reg_bar:
        regressions.append(f"p90 TTFT {d_ttft:+.1f}% <= -{reg_bar:.1f}%")

    wins = [
        f"{name} {val:+.1f}%"
        for name, val in (("p90i", d_p90), ("p50i", d_p50), ("tput", d_tput))
        if val is not None and val >= win_bar
    ]
    if regressions:
        verdict, reason = "rejected", "; ".join(regressions)
    elif wins:
        verdict, reason = "confirmed", f"Pareto win ({', '.join(wins)}) above noise bar {win_bar:.1f}%"
    else:
        verdict, reason = "neutral", f"inside noise band (+/-{win_bar:.1f}%)"

    primary_delta = d_p90 if d_p90 is not None else (d_p50 if d_p50 is not None else (d_tput or 0.0))
    return {
        "verdict": verdict,
        "reason": reason,
        "blocked": [],
        "delta_pct": primary_delta,
        "p90_delta_pct": d_p90,
        "p50_delta_pct": d_p50,
        "tput_delta_pct": d_tput,
        "ttft_delta_pct": d_ttft,
        "win_bar_pct": round(win_bar, 2),
        "reg_bar_pct": round(reg_bar, 2),
    }


def needs_paired_confirmation(
    delta_pct: float,
    *,
    min_gain_pct: float = 3.0,
    decisive_pct: float = 15.0,
) -> bool:
    """Conditional paired A/B: run `repeats=2` ONLY in the ambiguous gray zone `[min_gain_pct, decisive_pct)`."""
    return min_gain_pct <= float(delta_pct) < decisive_pct


def preflight_negctl_patch(changed_files: Sequence[str], *, is_test_fn=None) -> tuple[bool, bool, str]:
    """Tier-0 preflight check for Rule-8 planted-bug `.patch` registration BEFORE spending a TW GPU gate.

    Returns `(required, ok, reason)`.
    - Only runtime KV-allocator / CUDA-graph-capture files trigger `required=True` (never tests or docs).
    - When `required=True`, at least one `.patch` file must be committed in `changed_files`.
    """
    from arc import review

    is_test = is_test_fn or review.is_test_path
    runtime_hits = [f for f in changed_files if not is_test(f) and KV_GRAPH_RUNTIME_RE.search(f)]
    if not runtime_hits:
        return False, True, ""
    patches = [f for f in changed_files if f.endswith(".patch")]
    if not patches:
        return (
            True,
            False,
            f"Tier-0 negctl preflight failed: runtime KV/graph files changed ({', '.join(runtime_hits[:4])}) "
            "without a committed planted-bug .patch negative control",
        )
    return True, True, f"negctl patch present ({patches[0]}) for {len(runtime_hits)} runtime KV/graph file(s)"

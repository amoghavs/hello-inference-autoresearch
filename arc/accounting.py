"""Time accounting: where each engine step's time goes, against its floor, per load regime.

Input: the engine job's `step` stats (per regime: decode wall time, GPU-busy time, host gap, kernels by time; one
prefill chunk) and the feasibility numbers (weight bytes, KV bytes per token, MoE shape), plus the hardware.

Floors are rooflines, not guesses about software:
  weights  (GEMM + MoE)   bytes the step must read / HBM bandwidth: dense bytes + routed-expert bytes x the share of
                          experts touched (batch B touches E*(1-(1-k/E)^B)); the split is the planner's model of the
                          config (arc.planner.model), sized to the checkpoint
  attention               KV bytes read (B sequences x context x bytes/token) / HBM bandwidth
  collectives             all-reduce bytes per step / all-reduce bus bandwidth (0 on one GPU)
  elementwise, sampling   0: everything here is a fusion target
  host gap                0: wall - GPU busy is launch and scheduler overhead a fused, graphed, overlapped step removes
  prefill                 max(2 x active params x tokens / checkpoint GEMM peak (BF16 or FP8), bytes read / bandwidth)
Bandwidths and peaks come from arc.hwprofile: measured on these GPUs by the bring-up probe, else the datasheet, and
every basis says which. A number nobody knows makes its floor 0, labelled as a lower bound: never a guess.
A phase is "at floor" when its gap is within 10% of its floor (or under 2% of the regime's step floor when the floor
is 0). The stopping rule (arc.spec.STOP_RULE) needs every row at floor.
"""
from __future__ import annotations

import re

from arc import hwprofile

LOWER_BOUND = "floor 0 (a lower bound)"
CATS = [  # (category, regex on the kernel name), first match wins
    ("collectives", r"nccl|all_?reduce|allgather|all_gather|reduce_scatter|cross_device|custom_ar|one_shot|two_shot"),
    ("moe", r"moe|expert|grouped|marlin|mxfp4|topk_gating|routing|permute|w13_kernel|w2_kernel|router_kernel|align_routes|combine_routes"),
    ("attention", r"attn|attention|flash|mla|fmha|paged|sdpa|kv_?decode_kernel|splitkv|merge_state|cascade|qsa_|block_scores|gdn_|gated_delta|deltanet|conv_kernel|causal_conv|ssm_|mamba"),
    ("gemm", r"gemm|matmul|cutlass|cublas|xmma|nvjet|wgmma|linear|bmm"),
    ("sampling", r"sampl|top_?k|top_?p|argmax|softmax|logit|multinomial|gumbel"),
    ("elementwise", r"norm|rope|rotary|silu|swiglu|gelu|act|add|mul|copy|cat|elementwise|vectorized|reduce|fill|index|"
                    r"embed|quant|cast|scatter|gather|hyper|mix_up|gate_mean|_down_kernel|ple_gate|sinkhorn"),
]
LANE_OF = {  # which lane closes a phase's gap
    "weights (GEMM + MoE)": "kernels", "attention": "kernels", "collectives": "step", "elementwise + norms": "step",
    "sampling": "step", "host gap": "runtime", "prefill": "sched", "other kernels": "step",
}


def category(name: str) -> str:
    n = name.lower()
    for cat, rx in CATS:
        if re.search(rx, n):
            return cat
    return "other"


def _cfg(cfg: dict) -> dict:
    """Keep the checkpoint's quantization recipe when selecting the language model config."""
    text = cfg.get("text_config") or cfg.get("language_config") or cfg
    if text is not cfg and cfg.get("quantization_config"):
        return {**text, "quantization_config": cfg["quantization_config"]}
    return text


def _checkpoint_config(feas: dict, cfg: dict) -> dict:
    # Older saved text configs may predate preservation of the outer recipe.
    text = _cfg(cfg)
    quant = (feas.get("config") or {}).get("quantization_config")
    return {**text, "quantization_config": quant} if quant and not text.get("quantization_config") else text


def _moe_frac_touched(t: dict, batch: int) -> float | None:
    e = t.get("num_local_experts") or t.get("n_routed_experts") or t.get("num_experts")
    k = t.get("num_experts_per_tok") or t.get("num_experts_per_token") or t.get("experts_per_token") or t.get("moe_top_k")
    if not (e and k):
        return None
    return 1 - (1 - k / e) ** max(1, batch)


def model_bytes(feas: dict, cfg_text: dict) -> dict:
    """Weight bytes on the GPUs split into dense (read every step) and routed experts (read when routed to), and the
    active parameters per token, from the planner's model of the config sized to the checkpoint. A MoE config it can't
    read counts every byte as routed (the least a step could read: a lower bound) and says so."""
    from arc.planner import model as pm
    w = (feas.get("weights_gb") or 0) * 1e9
    host = (feas.get("host_gb") or 0) * 1e9
    cfg_text = _checkpoint_config(feas, cfg_text)
    on_gpu = max(0.0, w - host)
    try:
        ms = pm.from_config(str(feas.get("model") or "model"), cfg_text, w or None)
        dense, routed = ms.dense_bytes, ms.routed_bytes if ms.moe else 0.0
        if w and host:
            # The planner already excludes known host tables. Cap its split rather than subtracting twice.
            routed = min(routed, on_gpu)
            dense = min(dense, on_gpu - routed)
        return {"dense": dense, "routed": routed, "active_params": ms.active_params, "note": None}
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        if _moe_frac_touched(cfg_text, 1) is None:
            return {"dense": on_gpu, "routed": 0.0, "active_params": None, "note": None}
        return {"dense": 0.0, "routed": on_gpu, "active_params": None,
                "note": "expert share unknown (config unreadable): every byte counted as a routed expert, "
                        "a lower bound"}


def floors(feas: dict, cfg_text: dict, gpu: str, count: int, batch: int, ctx: int, hw: dict | None = None) -> dict:
    """Floor in ms per decode step at `batch` sequences of `ctx` tokens, by phase. `hw`: arc.hwprofile.resolve(...);
    None is the datasheet's numbers, labelled."""
    hw = hw or hwprofile.resolve(gpu, count, None)
    cfg_text = _checkpoint_config(feas, cfg_text)
    hbm = hw["hbm_tbs"]
    bw = (hbm["value"] or 0) * 1e12 * count  # aggregate: weights are split across GPUs
    mb = model_bytes(feas, cfg_text)
    frac = _moe_frac_touched(cfg_text, batch)
    w_read = mb["dense"] + mb["routed"] * (frac if frac is not None else 1.0)
    kv = batch * ctx * (feas.get("kv_bytes_per_token") or 0)
    comm, cbasis = 0.0, "one GPU: no collectives"
    if count > 1:
        hidden, layers, link = cfg_text.get("hidden_size"), cfg_text.get("num_hidden_layers"), hw["allreduce_gbs"]
        if not (hidden and layers):
            cbasis = f"{LOWER_BOUND}: the config gives no hidden size or layer count"
        elif not link["value"]:
            cbasis = f"{LOWER_BOUND}: all-reduce bandwidth unknown for {gpu} (no measurement, no datasheet link)"
        else:
            # 2 all-reduces per layer, bf16, ring: bus bytes 2(n-1)/n x the message, as the probe's bus bandwidth
            ar_bytes = 2 * int(layers) * batch * int(hidden) * 2 * 2 * (count - 1) / count
            comm = ar_bytes / (link["value"] * 1e9) * 1e3
            over = hwprofile.cite(link, "allreduce_gbs")
            cbasis = f"{ar_bytes / 1e6:.2f} MB all-reduce bus traffic per step over {over}"
    ms = (lambda b: b / bw * 1e3) if bw else (lambda b: 0.0)
    basis = (f"{w_read / 1e9:.2f} GB weights + {kv / 1e9:.2f} GB KV per step over "
             f"{hwprofile.cite(hbm, 'hbm_tbs')} x {count}" + (f"; {mb['note']}" if mb["note"] else "")
             + ("" if bw else f"; HBM bandwidth unknown: {LOWER_BOUND}"))
    return {"weights (GEMM + MoE)": ms(w_read), "attention": ms(kv), "collectives": comm,
            "elementwise + norms": 0.0, "sampling": 0.0, "other kernels": 0.0, "host gap": 0.0,
            "_basis": basis, "_basis_collectives": cbasis}


def account(step: dict, feas: dict, cfg_text: dict, gpu: str, count: int, hw: dict | None = None) -> list[dict]:
    """Rows {regime, phase, measured_ms, floor_ms, gap_ms, gap_pct, at_floor, lane, basis} for every measured regime.
    `hw`: as for floors()."""
    hw = hw or hwprofile.resolve(gpu, count, None)
    cfg_text = _checkpoint_config(feas, cfg_text)
    rows: list[dict] = []
    for reg in step.get("regimes") or []:
        b = int(reg.get("batch") or 1)
        ctx = int(reg.get("context_tokens") or 4096)
        fl = floors(feas, cfg_text, gpu, count, b, ctx, hw)
        meas = {"weights (GEMM + MoE)": 0.0, "attention": 0.0, "collectives": 0.0, "elementwise + norms": 0.0,
                "sampling": 0.0, "other kernels": 0.0}
        for k in reg.get("kernels") or []:
            c = category(str(k.get("name", "")))
            key = {"gemm": "weights (GEMM + MoE)", "moe": "weights (GEMM + MoE)", "attention": "attention",
                   "collectives": "collectives", "elementwise": "elementwise + norms", "sampling": "sampling"}.get(
                c, "other kernels")
            meas[key] += float(k.get("us_per_step") or 0) / 1e3
        busy = float(reg.get("gpu_busy_ms") or sum(meas.values()))
        wall = float(reg.get("wall_ms") or busy)
        meas["host gap"] = max(0.0, float(reg.get("host_gap_ms") if reg.get("host_gap_ms") is not None else wall - busy))
        step_floor = sum(v for k, v in fl.items() if not k.startswith("_"))
        regime = f"decode b{b}" + (f" @{ctx // 1000}k" if ctx >= 1000 else "")
        for ph, m in meas.items():
            f = fl[ph]
            gap = max(0.0, m - f)
            tol = max(0.10 * f, 0.02 * step_floor, 0.002)
            rows.append({"regime": regime, "phase": ph, "measured_ms": round(m, 4), "floor_ms": round(f, 4),
                         "gap_ms": round(gap, 4), "gap_pct": round(100 * gap / wall, 1) if wall else None,
                         "at_floor": gap <= tol, "lane": LANE_OF.get(ph, "step"),
                         "basis": fl["_basis"] if ph in ("weights (GEMM + MoE)", "attention") else
                         (fl["_basis_collectives"] if ph == "collectives" else "fusion/overhead target: floor 0")})
        rows.append({"regime": regime, "phase": "step", "measured_ms": round(wall, 4), "floor_ms": round(step_floor, 4),
                     "gap_ms": round(max(0.0, wall - step_floor), 4), "gap_pct": None,
                     "at_floor": wall <= 1.10 * step_floor, "lane": None, "basis": "sum of the phase floors",
                     "total": True})
    pf = step.get("prefill") or {}
    if pf.get("wall_ms"):
        toks = int(pf.get("tokens") or 0)
        mb = model_bytes(feas, cfg_text)
        frac = _moe_frac_touched(cfg_text, toks)
        quant = cfg_text.get("quantization_config") or {}
        fmt = str(quant.get("quant_algo") or quant.get("quant_method") or
                  cfg_text.get("torch_dtype") or cfg_text.get("dtype") or "").lower()
        precision = "fp8" if "fp8" in fmt or "float8" in fmt else "bf16"
        peak_key = f"{precision}_tflops"
        peak, hbm = hw.get(peak_key) or {"value": None}, hw["hbm_tbs"]
        comp = (2 * mb["active_params"] * toks / (peak["value"] * 1e12 * count) * 1e3
                if mb["active_params"] and peak["value"] else 0.0)
        read = mb["dense"] + mb["routed"] * (frac if frac is not None else 1.0)
        mem = read / (hbm["value"] * 1e12 * count) * 1e3 if hbm["value"] else 0.0
        f = max(comp, mem)
        m = float(pf["wall_ms"])
        cnote = (f"compute {comp:.2f} ms at {precision.upper()} {hwprofile.cite(peak, peak_key)}" if comp else
                 f"compute: {LOWER_BOUND} (active parameters or {precision.upper()} peak unknown)")
        rows.append({"regime": f"prefill {toks} tok", "phase": "prefill", "measured_ms": round(m, 3),
                     "floor_ms": round(f, 3), "gap_ms": round(max(0.0, m - f), 3),
                     "gap_pct": round(100 * max(0.0, m - f) / m, 1), "at_floor": m <= 1.15 * f, "lane": "sched",
                     "basis": f"max({cnote}, weights {mem:.2f} ms over {hwprofile.cite(hbm, 'hbm_tbs')})"
                              + (f"; {mb['note']}" if mb["note"] else "")})
    for row in rows:
        # A negative gap beyond measurement noise indicates inconsistent attribution or a bad
        # roofline, not a successful optimization. Keep recoverable milliseconds nonnegative.
        floor = row["floor_ms"]
        row["below_floor"] = floor - row["measured_ms"] > max(0.10 * floor, 0.002)
        if row["below_floor"]:
            row["at_floor"] = False
            row["basis"] += "; measured below floor: check attribution and roofline inputs"
    return rows


def _prefill_share(mix: dict) -> float | None:
    """The prompt work's share of summed step time in one step mix (infra/launcher/diag.py `step_mix_of`): a mixed
    step counts by its prompt tokens against its decode rows. None without step times: counts alone don't say it."""
    if mix.get("prefill_time_frac") is not None:
        return float(mix["prefill_time_frac"])
    t = mix.get("time_ms") or {}
    total = sum(float(t.get(k) or 0.0) for k in ("prefill", "mixed", "decode"))
    if not total:
        return None
    return (float(t.get("prefill") or 0.0) + float(t.get("mixed_prefill") or 0.0)) / total


def workload_regime(workload: dict, points: list[dict], signals: dict | None) -> dict | None:
    """How the served workload's step time splits between prompt work and decode, at each concurrency point, from
    the step tap of a diagnostic pass over that workload (one window per point). The workload's share is the mean
    over its points; each point keeps its own share and bound. None when no point has step times: the regime is
    then unknown, and no lever lane may start (docs/lessons.md #4)."""
    sig = signals or {}
    shares = {}
    for c, mix in (sig.get("step_mix_by_conc") or {}).items():
        sh = _prefill_share(mix or {})
        if sh is not None:
            shares[int(c)] = round(sh, 4)
    if not shares or not points:
        return None
    mean = sum(shares.values()) / len(shares)
    bases = {str((sig.get("step_mix_by_conc") or {}).get(str(c), {}).get("basis") or "") for c in shares}
    return {"workload": workload, "measured_conc": sorted(shares), "shares": {str(c): v for c, v in shares.items()},
            "bound_by_conc": {str(c): ("prefill" if v >= 0.5 else "decode") for c, v in shares.items()},
            "prefill_share": round(mean, 3), "decode_share": round(1.0 - mean, 3),
            "bound": "prefill" if mean >= 0.5 else "decode",
            "basis": "; ".join(sorted(b for b in bases if b)) or "summed step time per concurrency point",
            "ttft": sig.get("ttft"), "prefix_hit_rate": sig.get("prefix_hit_rate")}


def regime_matches(rec: dict, workload: dict) -> bool:
    """A workload-regime record covers this workload: same kind, mode, prompt and output lengths and trace, and a
    share measured at every concurrency point."""
    w = rec.get("workload") or {}
    same = all(w.get(k) == workload.get(k) for k in ("kind", "mode", "isl", "osl", "trace_name"))
    return same and set(workload.get("conc") or []) <= set(rec.get("measured_conc") or [])


def open_gaps(rows: list[dict]) -> list[dict]:
    """Phase rows not at floor, largest gap first (the order lanes are staffed in)."""
    return sorted([r for r in rows if not r.get("total") and not r["at_floor"]], key=lambda r: -r["gap_ms"])


def summary(rows: list[dict]) -> str:
    tot = [r for r in rows if r.get("total")]
    gaps = open_gaps(rows)
    if not tot:
        return "no regimes measured"
    head = "; ".join(f"{r['regime']}: {r['measured_ms']:.2f} ms vs floor {r['floor_ms']:.2f} ms" for r in tot)
    top = ", ".join(f"{g['phase']} {g['gap_ms']:.2f} ms ({g['regime']})" for g in gaps[:3])
    return f"{head}. Largest gaps: {top or 'none'}."

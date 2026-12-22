# Arc Lean Simplification Rationale (Wave 1 + Wave 2)

This document summarizes the engineering rationale behind the commits on `feat/arc-lean-simplifications`.
Every change targets a concrete failure mode or wasted GPU-hour class observed across multi-round inference optimization campaigns, while preserving 100% of correctness, accuracy, and anti-reward-hacking safeguards.

## Commit-by-Commit Rationale

1. **Non-blocking PR Hygiene (`arc/briefs/_common.md`, `arc/review.py`)**
   - *Problem:* Cosmetic code-review rules (module docstrings, minor formatting, test docstrings) blocked verified multi-hour GPU winners from merging despite zero runtime or accuracy defects.
   - *Change:* Move formatting and docstring rules into the shared coder brief (`_common.md`) and downgrade rules `1, 2, 3, 6` and docstring-only findings to non-blocking `minor` notes. Keep runtime correctness, collective safety, losslessness, anti-reward-hacking (Rule 5), and negative-control verification (Rule 8) strictly blocking.

2. **7-Point Low-Noise `config_search` (`arc/config_search.py`, `arc/orchestrator.py`)**
   - *Problem:* 60-second `p90_intvty` sweeps on cold KV caches suffered 30%+ variance; a one-way `max(rung0_band, confirm_band)` noise ratchet discarded genuine `+15%` speculative-decoding wins that beat baseline on every interleaved confirmation pair.
   - *Change:* Tune memory headroom (`gmu`) first; screen with composite `geomean(output_tput_per_gpu, p50_intvty)` (preserving TTFT guardrails); measure noise via `5 x 180 s` trimmed baseline repeats with cache resets and zero server restarts; replay deterministic sequential traces; run `120 s` windows discarding the first `60 s`; evaluate confirmation via paired per-round deltas.

3. **Option-3 `ncu` Hardware Counters + Option-2 Roofline Fallback (`arc/ncu_probe.py`)**
   - *Problem:* Analytical roofline floors silently zeroed out valid bottlenecks when model sparsity invalidated dense-weight formulas (`floor_ms > measured_ms`).
   - *Change:* Probe Nsight Compute (`ncu`) and `RmProfilingAdminOnly == 0` on the host; when available, measure empirical kernel utilization (`max(dram__throughput, sm__throughput)`) to compute `recoverable_ms = measured_ms * (1 - util)`. When unavailable, fall back automatically to Option-2 sanity-checked roofline floors (`0 < floor_ms < measured_ms`, failing safe to `measured_ms` if a floor violates physics).

4. **3-Part Firewalled Cross-Campaign Memory (`arc/memory_store.py`)**
   - *Problem:* Float `kb_prior` multipliers (`0.3x..1.5x`) in `rank()` distorted scoring across different model/workload regimes.
   - *Change:* Split cross-campaign knowledge into three plain JSON stores strictly firewalled from `rank()` math: `antipatterns.json` (pre-rank dead-end filter), `playbooks.json` (unboosted candidate seeds), and `hw_calibration.json` (empirical GPU bandwidth/compute constants for Option-2 fallback).

5. **Pure-Physics `rank()` and Orthogonal Portfolio Selection (`arc/rank_physics.py`, `arc/orchestrator.py`)**
   - *Problem:* Stacking 6 heuristic multipliers (`>50x` distortion) plus raw LLM `est_gain_pct` guesses staffed duplicate/conflicting lanes, starved custom kernel lanes, and under-scored memory/KV capacity levers.
   - *Change:* Score every lever strictly by `max(p50_headroom, p90_tail_headroom)` with zero magic constants: Option-3/Option-2 compute headroom, KV-eviction recompute headroom, empirical-probe `SPECDEC` headroom, and a zero-constant `ms`-ratio tail split (`kv_stall_ms` vs `chunk_stall_ms`). Break exact ties by lower change scope (`config -> Python/Rust -> custom CUDA/Triton`), select an orthogonal `k=3` portfolio (distinct areas and non-overlapping files), reset attempts on regime shifts, and assign lane-class time budgets (`90 min` for `kernels`/`step`/bundled prerequisites, `45 min` for `sched`/`runtime`/`specdec`).

6. **Arc Lean Gates: Noise-Aware Pareto `judge()`, Conditional Paired A/B, Tier-0 `negctl` (`arc/lean_gates.py`, `arc/orchestrator.py`)**
   - *Problem:* 7 hardcoded speed cutoffs ignored workload variance; unconditional `repeats=2` burned ~70 min confirming decisive `+50%+` wins; missing planted-bug `.patch` files were caught only after wasting a full GPU gate.
   - *Change:* Replace hardcoded cutoffs with one noise-calibrated Pareto rule (`win_bar = max(3%, 1.5 * noise)`, `reg_bar = max(15%, 2.5 * noise)`) plus a catastrophic KL breaker (`> 0.25`); skip paired A/B repeats for decisive wins (`>= +15%`); preflight Rule-8 `.patch` files in Tier-0 strictly for runtime KV/graph files.

7. **Zero-Waste Stage A (`arc/orchestrator.py`)**
   - *Problem:* Re-running external vLLM calibration repeated published benchmark bars within `~1%`, and running a full baseline before `config_search` discarded that baseline as soon as `config_search` adopted new settings.
   - *Change:* Support importing published calibration bars directly (`0` GPU min) and running `config_search` before the single adopted full baseline run (`preflight -> config_search -> single adopted baseline -> deep profile -> winner-r0`).

8. **Wave-2 Pure-Physics Multi-GPU Layout Shootout (`arc/layout_shootout.py`)**
   - *Problem:* Existing multi-GPU layout estimation was hardcoded to one model/GPU pair and could not model pure `TP+EP` splits.
   - *Change:* Enumerate hardware-valid `(tp, dp_attn, ep, cp)` splits from `config.json` + GPU count, pre-filter by HBM/comm balance to 2-3 candidates, evaluate on short steady-state runs, and fork independent target campaigns (Option 2) whenever the top 2 layouts are borderline (`<= 15%`) or Pareto-split so no promising topology branch is pruned prematurely.

"""Config search: tune the settings the engine and harness already expose, before agent lanes are credited
(docs/config_search.md).

A knob is one existing setting, declared once in KNOBS: where it is applied (an arc_engine.json key or an engine
environment variable), the values worth trying, whether it can change the numerics of a request (then only a run with
a fidelity gate may search it, and the adopted configuration is judged on fidelity) and its cost to change (restart or
live). `search` is budgeted successive halving over configurations near the incumbent, on short measured points of the
run's own workload; the caller supplies the measurement and its cost, so the same code runs on the mock engine and on
GPUs. Operator settings (state/operator.json, key "config_search") override every number here.
"""
from __future__ import annotations

import importlib
import json
import math
import os
from dataclasses import dataclass
from statistics import fmean
from typing import Callable

from arc import canonical, ledger


@dataclass(frozen=True)
class Knob:
    name: str  # the arc_engine.json key, or the environment variable when where == "env"
    values: tuple  # the values worth trying, default included
    default: object  # used when neither arc_engine.json nor the last measurement names a value (a mock engine's)
    numerics: bool  # can change the math applied to a request; when unsure, True (the cost is one fidelity gate)
    change: str  # "restart": the engine must start again; "live": it can change on a running server
    why: str  # what it does, and why it is (or is not) a numerics setting
    where: str = "config"  # "config" | "env"
    wired: bool = True  # the harness passes it to the engine today (infra/launcher/resin_worker.py)
    lane: str | None = None  # a lane the run's spec must have on (arc.spec.Lanes), e.g. draft tokens: specdec
    off: bool = False  # not a speed setting: searched only when the operator's settings list it under "on"


KNOBS: tuple[Knob, ...] = (
    Knob("max_batch", (32, 64, 128, 256), 64, False, "restart",
         "requests that share a decode step; the fidelity oracle scores each row alone, so its numbers do not move"),
    Knob("gmu", (0.85, 0.90, 0.94), 0.90, False, "restart", "the GPU memory fraction for weights + KV pool"),
    Knob("enable_overlap", (True, False), True, False, "restart",
         "host scheduling of the next step overlaps the current one; the kernels are the same"),
    Knob("chunk", (2048, 4096, 8192, 16384), 8192, True, "restart",
         "the prefill chunk: moving its split points changes attention's accumulation order"),
    Knob("prefix_cache", (True, False), True, True, "restart",
         "a cached prefix reuses KV computed in an earlier pass with other chunk boundaries"),
    Knob("draft_tokens", (0, 1, 2, 3, 4), 0, True, "restart",
         "speculative decoding: lossless in distribution, but the verify path runs other kernels", lane="specdec"),
    Knob("ARC_ROUTER_MODE", ("default", "fp32"), "default", True, "restart",
         "a gpt-oss fidelity probe (infra/launcher/routing_probe.py): FP32 router logits + torch.topk, which changes "
         "the experts a token picks; it is not a speed setting", where="env", off=True),
    # exposed by the engine (engine/resin/deploy/models.py create_runner), not passed through by the worker yet
    Knob("decode_batch_sizes", (), None, True, "restart",
         "CUDA-graph decode buckets: a batch padded to another bucket runs other kernel shapes", wired=False),
    Knob("decode_graph", ("full", "breakable"), "full", True, "restart",
         "the decode CUDA-graph mode", wired=False),
    Knob("expert_backend", (), None, True, "restart", "the MoE expert GEMM backend", wired=False),
)

DEFAULTS = {
    "enabled": True,
    "budget_frac": 0.15,  # share of the run's remaining GPU budget the first search may spend
    "retune_budget_frac": 0.05,  # share for a search after a big merge
    "retune_gain_pct": 10.0,  # an integration that moved the metric at least this much is a big merge
    "repeats": 3,  # finalist confirmation pairs (and fallback noise repeats under tight budget)
    "noise_repeats": 5,  # baseline noise estimator repeats (5 x 180 s with cache reset, zero restarts)
    "noise_duration_s": 180,  # seconds per baseline noise repeat
    "eta": 2,  # successive halving: each rung keeps 1/eta of the candidates and multiplies the duration by eta
    "rung0_s": 120,  # seconds per concurrency point on the first rung
    "discard_initial_s": 60,  # warm-up prefix discarded from each measurement window (steady-state slice)
    "gmu_first": True,  # tune memory headroom (gmu) before noise estimation and other knobs
    "score_metric": "tput_p50",  # composite geomean(output_tput_per_gpu, p50_intvty); falls back to p90_intvty
    "max_rungs": 3,
    "min_gain_pct": 1.0,  # a gain below this never counts, however quiet the noise
    "ttft_slack": 1.10,  # a candidate's p90 TTFT may be at most this times the incumbent's (the judge's own limit)
    "restart_s": 300,  # engine start (load + graph capture) per point that needs a restart
    "values": {},  # knob name -> values to try instead of KNOBS'
    "off": [],  # knob names never searched
    "on": [],  # knob names declared off=True (not speed settings) to search anyway
}


def settings() -> dict:
    """The operator's config-search settings merged over DEFAULTS (read on every call)."""
    try:
        op = json.loads(canonical.state("operator.json", ledger.ROOT).read_text()).get("config_search") or {}
    except (OSError, ValueError):
        op = {}
    return {**DEFAULTS, **{k: v for k, v in op.items() if k in DEFAULTS}}


def space(knobs: tuple[Knob, ...], lane_on: Callable[[str], bool], fidelity_gate: bool,
          cfg: dict | None = None) -> tuple[list[Knob], list[dict]]:
    """(the knobs to search, the refused ones with the reason). A numerics knob needs the run's fidelity gate."""
    cfg = cfg or settings()
    out, refused = [], []
    for k in knobs:
        vals = tuple(cfg["values"].get(k.name, k.values))
        if k.name in cfg["off"]:
            why = "turned off in the operator's settings"
        elif k.off and k.name not in cfg["on"]:
            why = "off by default, not a speed setting (the operator's settings can turn it on)"
        elif not k.wired:
            why = "the engine exposes it but the harness does not pass it through yet"
        elif k.lane and not lane_on(k.lane):
            why = f"lane {k.lane} is off in this run's spec"
        elif k.numerics and not fidelity_gate:
            why = "it can change numerics and this run has no fidelity gate (no reference oracle)"
        elif len(vals) < 2:
            why = "fewer than two values to try"
        else:
            out.append(Knob(**{**k.__dict__, "values": vals}))
            continue
        refused.append({"knob": k.name, "numerics": k.numerics, "why": why})
    return out, refused


def job_hook(name: str) -> Callable | None:
    module = os.environ.get("ARC_JOB_MODULE", "").strip()
    return getattr(importlib.import_module(module), name, None) if module else None


def upstream_view(cfg: dict) -> dict:
    """Expose the worker's knob names without dropping non-knob settings or the environment."""
    view = job_hook("upstream_knob_view")
    return {**cfg, **view(dict(cfg))} if view and cfg else cfg


def incumbent(knobs: list[Knob], engine_cfg: dict, own: dict | None = None) -> dict:
    """Resolve each layer before overlaying the checkout, even if the two use different spellings."""
    ran, own = upstream_view(engine_cfg), upstream_view(own or {})
    env = {**(ran.get("env") or {}), **(own.get("env") or {})}
    cfg = {**ran, **own}
    return {k.name: (env if k.where == "env" else cfg).get(k.name, k.default) for k in knobs}


def overrides(knobs: list[Knob], cfg: dict) -> tuple[dict, dict]:
    """(arc_engine.json keys, engine env) that apply `cfg`; env values are strings, as the engine reads them."""
    where = {k.name: k.where for k in knobs}
    conf = {n: v for n, v in cfg.items() if where.get(n) == "config"}
    env = {n: str(v) for n, v in cfg.items() if where.get(n) == "env"}
    return conf, env


def changed(cfg: dict, base: dict) -> dict:
    return {n: v for n, v in cfg.items() if base.get(n) != v}


def numerics_changed(knobs: list[Knob], cfg: dict, base: dict) -> list[str]:
    num = {k.name for k in knobs if k.numerics}
    return sorted(n for n in changed(cfg, base) if n in num)


def point_seconds(knobs: list[Knob], prev: dict | None, cfg: dict, duration_s: float, n_points: int,
                  restart_s: float) -> float:
    """GPU seconds of one measurement: the engine start when a restart knob differs from the configuration measured
    just before (or nothing ran yet), plus the load at every concurrency point."""
    live = {k.name for k in knobs if k.change == "live"}
    restart = prev is None or any(n not in live for n in changed(cfg, prev))
    return (restart_s if restart else 0.0) + duration_s * max(1, n_points)


def score_points(points: list[dict], metric: str = "tput_p50") -> tuple[float | None, float | None]:
    """(screening score, geomean p90 TTFT) over measured concurrency points.

    When `metric == "tput_p50"` (the default), uses sqrt(geomean(output_tput_per_gpu) * geomean(p50_intvty)) to cut
    tail variance on short windows, falling back cleanly to geomean(p90_intvty) when those fields are absent."""
    def gm(xs):
        xs = [x for x in xs if x and x > 0]
        return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None

    ttft = gm([p.get("p90_ttft") for p in points])
    if metric == "tput_p50":
        out_gm = gm([p.get("output_tput_per_gpu") or p.get("output_tokens_per_s") for p in points])
        p50_gm = gm([p.get("p50_intvty") for p in points])
        if out_gm and p50_gm:
            return math.sqrt(out_gm * p50_gm), ttft
        if out_gm:
            return out_gm, ttft
        if p50_gm:
            return p50_gm, ttft
    return gm([p.get("p90_intvty") for p in points]), ttft


def _mean_ttft(points: list[dict]) -> float | None:
    values = [p["ttft"] for p in points if p.get("ttft") is not None]
    return fmean(values) if values else None


def _key(cfg: dict) -> str:
    return json.dumps(cfg, sort_keys=True, default=str)


def neighbours(knobs: list[Knob], inc: dict) -> list[dict]:
    """Every configuration one setting away from the incumbent."""
    return [{**inc, k.name: v} for k in knobs for v in k.values if v != inc.get(k.name)]


class Search:
    """One budgeted search. measure(cfg, duration_s, rep) -> {"score", "ttft", "cost_usd"} or {"error"};
    cost(prev_cfg, cfg, duration_s) -> the estimated cost in USD of that measurement, before it starts."""

    def __init__(self, knobs: list[Knob], inc: dict, measure: Callable, cost: Callable, budget_usd: float,
                 cfg: dict | None = None, log: Callable[[dict], None] | None = None):
        self.knobs, self.inc, self.measure, self.cost = knobs, dict(inc), measure, cost
        self.origin_inc = dict(inc)  # original starting incumbent before any Stage-0 gmu promotion
        self.budget, self.spent, self.s = float(budget_usd), 0.0, {**DEFAULTS, **(cfg or settings())}
        self.points: list[dict] = []
        self.failed: set[str] = set()  # failed screens cannot return as a speed-only fallback or a pruned subset
        self.prev: dict | None = None
        self.single: dict[str, float] = {}  # setting -> its own gain on the first rung (the weakest is checked first)
        self.dropped: list[dict] = []  # settings left out of a combination: their gain in it was inside the noise
        self.log = log or (lambda rec: None)
        self.stop: str | None = None
        self._measure_accepts_discard = False
        try:
            import inspect
            sig = inspect.signature(measure)
            self._measure_accepts_discard = (
                "discard_initial_s" in sig.parameters
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            )
        except (TypeError, ValueError):
            self._measure_accepts_discard = False

    # ---- measuring, within the budget -------------------------------------------------------------------------
    def fits(self, cfgs: list[dict], duration_s: float, reserve: float = 0.0) -> bool:
        prev, need = self.prev, 0.0
        for c in cfgs:
            need += self.cost(prev, c, duration_s)
            prev = c
        return self.spent + need + reserve <= self.budget + 1e-9

    def point(self, cfg: dict, duration_s: float, rung: int | str, *, discard_initial_s: float | None = None) -> dict | None:
        """One measurement, or None when it would cross the budget (the search stops). `rep` counts the earlier
        measurements of the same configuration, so a repeat is a new sample of the engine's noise."""
        if not self.fits([cfg], duration_s):
            self.stop = self.stop or "budget"
            return None
        rep = sum(1 for p in self.points if p["cfg"] == cfg)
        disc = float(self.s["discard_initial_s"]) if discard_initial_s is None else float(discard_initial_s)
        disc = max(0.0, min(disc, max(0.0, duration_s - 10.0))) if duration_s > 10.0 else 0.0
        if self._measure_accepts_discard:
            m = self.measure(cfg, duration_s, rep, discard_initial_s=disc)
        else:
            m = self.measure(cfg, duration_s, rep)
        self.spent += float(m.get("cost_usd") or self.cost(self.prev, cfg, duration_s))
        self.prev = cfg
        p = {"cfg": cfg, "changed": changed(cfg, self.origin_inc), "rung": rung, "duration_s": duration_s,
             "discard_initial_s": disc, "rep": rep, "score": m.get("score"), "ttft": m.get("ttft"),
             "error": m.get("error"), "spent_usd": round(self.spent, 4)}
        self.points.append(p)
        self.log(p)
        return p

    # ---- the search ---------------------------------------------------------------------------------------------
    def band(self, scores: list[float]) -> float:
        """The gain (percent) a candidate must beat: trimmed spread when >= 5 repeats (drops 1 outlier), else full spread."""
        if len(scores) <= 1:
            return float(self.s["min_gain_pct"])
        ordered = sorted(scores)
        core = ordered[1:-1] if len(ordered) >= 5 else ordered
        mean = sum(core) / len(core)
        spread = 100 * (max(core) - min(core)) / mean if len(core) > 1 and mean else 0.0
        return max(float(self.s["min_gain_pct"]), spread)

    def _paired_noise(self, deltas: list[float]) -> float:
        """Half-spread of paired per-round percentage deltas (robust across interleaved pairs, at least min_gain_pct)."""
        if len(deltas) <= 1:
            return float(self.s["min_gain_pct"])
        ordered = sorted(deltas)
        core = ordered[1:-1] if len(ordered) >= 5 else ordered
        spread = (max(core) - min(core)) / 2.0
        return max(float(self.s["min_gain_pct"]), spread)

    def ttft_regressed(self, ttft: float | None, base: float | None) -> bool:
        try:
            from arc.orchestrator import TTFT_NOISE_FLOOR_S
        except ImportError:
            TTFT_NOISE_FLOOR_S = 0.15
        return (base is not None and ttft is not None
                and ttft > max(float(self.s["ttft_slack"]) * base, base + TTFT_NOISE_FLOOR_S))

    def gain(self, p: dict, inc_score: float, inc_ttft: float | None) -> float | None:
        """Percent over the incumbent, or None when the point failed or its TTFT broke the judge's limit."""
        if p is None or p["error"] or not p["score"] or self.ttft_regressed(p["ttft"], inc_ttft):
            return None
        return 100 * (p["score"] / inc_score - 1)

    def reserve(self, cfg: dict, dur: float, repeats: int) -> float:
        """Hold back confirmation at the duration actually reached, including any speed-only fallback."""
        speed = self.speed_only(cfg)
        finalists = [self.inc, cfg] + ([speed] if speed not in (self.inc, cfg) else [])
        checks = self.checks(cfg) if len(changed(cfg, self.inc)) > 1 else 0
        return repeats * (sum(self.cost(None, c, dur) for c in finalists) + checks * self.cost(None, self.inc, dur))

    def _tune_gmu_first(self, dur: float, R: int) -> tuple[bool, list[Knob]]:
        """Stage 0: tune memory headroom (`gmu`) first so KV capacity stabilizes before noise estimation & other knobs."""
        gmu_knob = next((k for k in self.knobs if k.name == "gmu"), None)
        if not self.s.get("gmu_first", True) or gmu_knob is None:
            return False, self.knobs
        others = [k for k in self.knobs if k.name != "gmu"]
        gmu_cands = [{**self.inc, "gmu": v} for v in gmu_knob.values if v != self.inc.get("gmu")]
        if not gmu_cands or not others:
            return False, self.knobs
        main_min = [self.inc] * R + neighbours(others, self.inc)[:1]
        if not self.fits([self.inc] + gmu_cands + main_min, dur, self.reserve(gmu_cands[0], dur, R)):
            return False, self.knobs
        base_p = self.point(self.inc, dur, "gmu")
        if not base_p or base_p["error"] or not base_p["score"]:
            return False, self.knobs
        best_score, best_cfg = base_p["score"], self.inc
        for c in gmu_cands:
            p = self.point(c, dur, "gmu")
            if p is None:
                break
            g = self.gain(p, base_p["score"], base_p["ttft"])
            if g is None:
                self.failed.add(_key(c))
            elif p["score"] > best_score and g > float(self.s["min_gain_pct"]):
                best_score, best_cfg = p["score"], c
        if best_cfg != self.inc:
            self.inc = dict(best_cfg)
            self.single["gmu"] = 100 * (best_score / base_p["score"] - 1)
            return True, others
        return False, others

    def run(self) -> dict:
        s, eta, R = self.s, max(2, int(self.s["eta"])), max(2, int(self.s["repeats"]))
        dur, rungs = float(s["rung0_s"]), max(1, int(s["max_rungs"]))
        gmu_promoted, active_knobs = self._tune_gmu_first(dur, R)
        cands, alive = neighbours(active_knobs, self.inc), []
        if not cands:
            if gmu_promoted:
                return self.confirm(self.inc, float(s["min_gain_pct"]), dur, R, incumbent=self.origin_inc)
            return self.result(None, None, "nothing to search", None)
        noise_R = max(R, int(s.get("noise_repeats") or R))
        noise_dur = max(dur, float(s.get("noise_duration_s") or dur))
        reserve = self.reserve(cands[0], dur, R)
        if not self.fits([self.inc] * noise_R, noise_dur, reserve + self.cost(self.inc, cands[0], dur)):
            noise_R, noise_dur = R, dur
        if not self.fits([self.inc] * noise_R, noise_dur, reserve + self.cost(self.inc, cands[0], dur)):
            need = sum(self.cost(None, c, dur) for c in [self.inc] * R + cands[:1]) + reserve
            return self.result(None, None, f"budget: the smallest search needs ~${need:.2f}, "
                                           f"${self.budget:.2f} is available", None)
        inc = [p for p in (self.point(self.inc, noise_dur, 0) for _ in range(noise_R))
               if p and not p["error"] and p["score"]]
        if len(inc) != noise_R:
            return self.result(None, None, self.stop or "the incumbent did not measure", None)
        band = self.band([p["score"] for p in inc])
        inc_score = fmean(p["score"] for p in inc)
        inc_ttft = _mean_ttft(inc)
        for rung in range(rungs):
            if rung:
                longer = dur * eta
                reserve = max(self.reserve(c, longer, R) for c in cands)
                if not self.fits([self.inc] + cands, longer, reserve):
                    self.stop = "budget"
                    break
                dur = longer
                p = self.point(self.inc, dur, rung)
                if not p or p["error"] or not p["score"]:
                    return self.result(None, None, self.stop or "the incumbent did not measure", band)
                inc_score, inc_ttft = p["score"], p["ttft"] or inc_ttft
            measured = []
            for c in cands:
                reserve = max(reserve, self.reserve(c, dur, R))
                if not self.fits([c], dur, reserve):
                    self.stop = "budget"
                    break
                g = self.gain(self.point(c, dur, rung), inc_score, inc_ttft)
                if g is None:
                    self.failed.add(_key(c))
                else:
                    measured.append((g, c))
            if rung == 0 and not self.stop:
                combo = self.combine(measured, band)
                if combo and self.fits([combo], dur, max(reserve, self.reserve(combo, dur, R))):
                    g = self.gain(self.point(combo, dur, rung), inc_score, inc_ttft)
                    if g is not None:
                        measured.append((g, combo))
            above = sorted((m for m in measured if m[0] > band), key=lambda m: -m[0])
            alive = above[:max(1, math.ceil(len(above) / eta))]
            if not alive:
                if gmu_promoted:
                    self.stop = self.stop or "gmu improved alone"
                    return self.confirm(self.inc, band, dur, R, incumbent=self.origin_inc)
                return self.result(None, None, self.stop or "no setting beats the incumbent by more than the noise",
                                   band)
            if self.stop or len(alive) == 1:
                break
            cands = [c for _, c in alive]
        self.stop = self.stop or ("one candidate left" if len(alive) == 1 else "last rung")
        return self.confirm(alive[0][1], band, dur, R, incumbent=self.origin_inc)

    def combine(self, measured: list[tuple[float, dict]], band: float) -> dict | None:
        """The incumbent with each setting at its best value above the noise, when two or more settings have one."""
        best: dict[str, tuple[float, object]] = {}
        for g, c in measured:
            (n, v), = changed(c, self.inc).items()
            if g > band and g > best.get(n, (-1e9, None))[0]:
                best[n] = (g, v)
        self.single = {n: g for n, (g, _) in best.items()}
        return {**self.inc, **{n: v for n, (_, v) in best.items()}} if len(best) >= 2 else None

    def speed_only(self, cfg: dict) -> dict:
        """`cfg` with every numerics setting back at the incumbent's value."""
        num = {k.name for k in self.knobs if k.numerics}
        return {n: (self.inc[n] if n in num else v) for n, v in cfg.items()}

    def checks(self, combo: dict) -> int:
        """How many left-out configurations prune() measures at least, for a combination and its speed-only part."""
        n, m = len(changed(combo, self.inc)), len(changed(self.speed_only(combo), self.inc))
        return n + (m if 1 < m < n else 0)

    def prune(self, cfg: dict, ps: list[dict], band: float, dur: float, R: int) -> tuple[dict, list[dict]] | None:
        """A combination's settings must each earn their place: it is measured again without each one (weakest first),
        and a setting whose removal costs no more than the noise is left out, after which the rest are checked again
        against what remains. The whole combination's gain says nothing about its weakest part, and two settings can
        share one gain. On budget exhaustion keep the last validated configuration, never a partial check. A failed
        measurement (as opposed to an unaffordable one) invalidates the check."""
        def mean(xs):
            return sum(p["score"] for p in xs) / len(xs)

        kept: set[str] = set()
        while len(changed(cfg, self.inc)) > 1:
            n = min((x for x in changed(cfg, self.inc) if x not in kept), default=None,
                    key=lambda x: self.single.get(x, 0.0))
            if n is None:
                break
            less, got, gain, noise = {**cfg, n: self.inc[n]}, [], 0.0, band
            if _key(less) in self.failed:
                return None
            for _ in range(R):
                p = self.point(less, dur, "check")
                if p is None:
                    self.stop = "budget: kept the last validated configuration during pruning"
                    return cfg, ps
                if p["error"] or not p["score"]:
                    return None
                got.append(p)
                gain = 100 * (mean(ps) / mean(got) - 1)
                noise = max(band, self.band([x["score"] for x in ps]), self.band([x["score"] for x in got]))
                if len(got) >= 2 and gain > 2 * noise:  # one unusually slow sample cannot justify retaining a knob
                    break
            if gain > noise:
                kept.add(n)
            else:
                self.dropped.append({"setting": n, "value": cfg[n], "of": changed(cfg, self.inc),
                                     "gain_pct": round(gain, 2), "noise_pct": round(noise, 2)})
                cfg, ps, kept = less, got, set()
        return cfg, ps

    def confirm(self, win: dict, band: float, dur: float, R: int, *, incumbent: dict | None = None) -> dict:
        """Confirm winner against incumbent via interleaved paired per-round deltas (no one-way Rung-0 noise ratchet)."""
        inc_cfg = self.origin_inc if incumbent is None else incumbent
        prev_inc = self.inc
        self.inc = inc_cfg
        try:
            finalists = [win]
            speed = self.speed_only(win)
            if speed != win and changed(speed, self.inc) and _key(speed) not in self.failed:
                finalists.append(speed)
            runs: dict[str, list[dict]] = {_key(c): [] for c in [self.inc] + finalists}
            for _ in range(R):
                for c in [self.inc] + finalists:
                    p = self.point(c, dur, "confirm")
                    if p is not None and not p["error"] and p["score"]:
                        runs[_key(c)].append(p)
            inc = runs[_key(self.inc)]
            if len(inc) != R:
                return self.result(None, None, "incomplete incumbent confirmation", band)
            confirm_band = self.band([p["score"] for p in inc])
            base_ttft = _mean_ttft(inc)

            def verdict(c: dict, ps: list[dict]) -> dict | None:
                if len(ps) != R or any(self.ttft_regressed(p["ttft"], base_ttft) for p in ps):
                    self.failed.add(_key(c))
                    return None
                paired = [100 * (p["score"] / b["score"] - 1) for p, b in zip(ps, inc)]
                g = fmean(paired)
                p_noise = self._paired_noise(paired)
                consistent = all(d > 0 for d in paired) if len(paired) >= 2 else g > 0
                return {"cfg": c, "gain_pct": round(g, 2), "paired_deltas": [round(d, 2) for d in paired]} if (
                    consistent and g > p_noise) else None

            ok = [verdict(c, runs[_key(c)]) for c in finalists]
            for i, c in enumerate(finalists):
                if ok[i] and len(changed(c, self.inc)) > 1:
                    pruned = self.prune(c, runs[_key(c)], confirm_band, dur, R)
                    ok[i] = verdict(*pruned) if pruned else None
                    if pruned is None:
                        self.stop = "a combination's settings could not all be checked" + (
                            f" ({self.stop})" if self.stop else "")
            win_ok = ok[0]
            speed_ok = ok[1] if len(ok) > 1 else None
            if win_ok and speed_ok and win_ok["cfg"] == speed_ok["cfg"]:
                speed_ok = None
            return self.result(win_ok, speed_ok, self.stop or "confirmed", confirm_band)
        finally:
            self.inc = prev_inc

    def result(self, win: dict | None, speed: dict | None, stop: str, band: float | None) -> dict:
        return {"incumbent": self.origin_inc, "winner": win, "speed_only": speed, "stop": stop,
                "noise_pct": None if band is None else round(band, 2), "spent_usd": round(self.spent, 4),
                "budget_usd": round(self.budget, 4), "points": self.points, "dropped": self.dropped,
                "numerics": numerics_changed(self.knobs, win["cfg"], self.origin_inc) if win else []}

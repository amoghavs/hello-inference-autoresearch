"""A launcher run's spec: what the user picks on the Launch panel (or POSTs to /runs), validated.

A run is one directory, runs/<id>/, holding spec.json, an append-only ledger (arc.ledger) and artifacts. The
orchestrator (arc.orchestrator) reads spec.json and records every phase in the ledger.

GPU list prices are Modal's (modal.com/pricing, checked 2026-12-01). They price the estimate for leased time that
`modal billing report` has not caught up with yet; billed spend always wins once it exists.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import time
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from arc import trace_schema
from arc.planner.hardware import CATALOG

# Modal GPU types (launchable here): memory, HBM bandwidth (for the time-accounting floor), list price, compute
# capability. mem_gb is what the engines see (GiB; B300's 288 GB is 268 GiB).
_MODAL: dict[str, dict] = {
    "H200": {"mem_gb": 141, "hbm_tbs": 4.8, "bf16_tflops": 989, "fp8_tflops": 1979, "usd_per_h": 4.99, "cc": "9.0", "modal": "H200"},
    "H100": {"mem_gb": 80, "hbm_tbs": 3.35, "bf16_tflops": 989, "fp8_tflops": 1979, "usd_per_h": 4.29, "cc": "9.0", "modal": "H100!"},
    "B200": {"mem_gb": 180, "hbm_tbs": 8.0, "bf16_tflops": 2250, "fp8_tflops": 4500, "usd_per_h": 7.49, "cc": "10.0", "modal": "B200"},
    "B300": {"mem_gb": 268, "hbm_tbs": 8.0, "bf16_tflops": 2500, "fp8_tflops": 5000, "usd_per_h": 8.99, "cc": "10.3", "modal": "B300"},
    "A100-80GB": {"mem_gb": 80, "hbm_tbs": 2.04, "bf16_tflops": 312, "fp8_tflops": 312, "usd_per_h": 2.69, "cc": "8.0", "modal": "A100-80GB"},
    "A100-40GB": {"mem_gb": 40, "hbm_tbs": 1.56, "bf16_tflops": 312, "fp8_tflops": 312, "usd_per_h": 2.19, "cc": "8.0", "modal": "A100-40GB"},
    "RTX-PRO-6000": {"mem_gb": 96, "hbm_tbs": 1.79, "bf16_tflops": 500, "fp8_tflops": 1000, "usd_per_h": 3.39, "cc": "12.0", "modal": "RTX-PRO-6000"},
    "L40S": {"mem_gb": 48, "hbm_tbs": 0.86, "bf16_tflops": 362, "fp8_tflops": 733, "usd_per_h": 1.99, "cc": "8.9", "modal": "L40S"},
}
# Scale-up domain of the Modal types the planner catalog doesn't model (8-GPU NVLink node; PCIe cards: none) and its
# datasheet link bandwidth per GPU per direction (A100 NVLink 3: 600 GB/s bidirectional; PCIe cards: none).
_DOMAIN = {"A100-80GB": (8, "NVLink node", 300), "A100-40GB": (8, "NVLink node", 300),
           "RTX-PRO-6000": (1, "PCIe server", None), "L40S": (1, "PCIe server", None)}
_CC = {"hopper": "9.0", "blackwell": "10.0", "cdna3": "gfx942", "cdna4": "gfx950"}


def _domain_name(a) -> str:
    return "NVL72 rack" if a.domain >= 72 else ("Infinity Fabric node" if a.vendor == "amd" else "NVLink node")


# Every GPU type a run may name. `launchable`: this operator can run it (Modal). The planner catalog's other types
# (rack-scale NVL72, AMD) can be planned and specified; their execution phases wait for a backend that offers them.
GPUS: dict[str, dict] = {}
for _name, _a in CATALOG.items():
    GPUS[_name] = {**_MODAL.get(_name, {"mem_gb": _a.hbm_gb, "hbm_tbs": _a.hbm_tbs, "bf16_tflops": _a.tflops["bf16"],
                                         "fp8_tflops": _a.tflops.get("fp8", _a.tflops["bf16"]),
                                         "usd_per_h": _a.usd_per_h, "cc": _CC[_a.arch], "modal": None}),
                   "launchable": _name in _MODAL, "domain": _domain_name(_a), "domain_size": _a.domain,
                   "max_gpus": _a.max_gpus, "link_gbs": _a.scaleup_gbs, "price_source": _a.price_source}
for _name, _g in _MODAL.items():
    if _name not in GPUS:
        _size, _dname, _link = _DOMAIN[_name]
        GPUS[_name] = {**_g, "launchable": True, "domain": _dname, "domain_size": _size, "max_gpus": 8,
                       "link_gbs": _link, "price_source": "modal.com/pricing, list price per GPU-hour, checked 2026-12-01"}
_gpu_mem_override = os.environ.get("ARC_GPU_MEM_GB", "").strip()
if _gpu_mem_override.isdigit() and "H100" in GPUS:
    GPUS["H100"]["mem_gb"] = int(_gpu_mem_override)
PRICE_SOURCE = "modal.com/pricing (list price per GPU-hour, 2026-12-01) where Modal sells the part; else a labelled estimate"
# Stage v0 (docs/researcher_spec.md): does Resin run the model, and if so start it, serve it and measure it on the fixed
# benchmark's harness, trace, time and loads ("v0 metrics", docs/benchmark_fixed.md): speculative decoding off, prefix
# caching on (with it off the harness's warm-up could not finish: the lead's decision, 2026-12-03). Other phases: later stages.
V0_PHASES = ("feasibility", "weights", "reference", "calibration", "engine", "report")  # the reference on the same benchmark
V0_ENGINE = {"prefix_cache": True, "draft_tokens": 0}
V0_FEATURES = ("prefix_cache", "speculative_decoding")  # what a v0 run may turn back on, named in its spec (v0_on)


def v0_engine(on: list[str] | tuple[str, ...]) -> dict:
    """Stage v0's engine settings (V0_ENGINE), with speculative decoding back to the model's own setting when `on` names it.
    Prefix caching is always on in v0 (docs/benchmark_fixed.md); naming it in `on` changes nothing and says so."""
    out = dict(V0_ENGINE)
    if "speculative_decoding" in on:
        out.pop("draft_tokens")
    return out
# Stage v0.5: the roofline and parallelism analysis (the plan phase's table, arc/planner/parallelism.py) on the run's own
# hardware numbers (the hardware phase: the KB's fresh measurement, else a probe), before anything is optimized.
# Stage v1: v0.5, then the profile phase: every situation the owner named, profiled on the engine's own setting and held to
# v0.5's bound for the same shape (docs/profile_phase.md, docs/inkling_v05_v1.md). The two work in tandem, so v1 redoes v0.5.
V05_PHASES = ("plan", "feasibility", "hardware", "report")
V1_PHASES = ("plan", "feasibility", "weights", "hardware", "profile", "report")
# Stage v2 (docs/researcher_spec.md, docs/v2_deepseek.md): everything is known, the kernels are optimized. The kernel loop
# is the only thing that changes the engine; every engine job is a kernel test (start, fidelity, GSM8K, the step profile)
# with no benchmark load. The fixed benchmark is its own job, never one of these.
V2_PHASES = ("feasibility", "weights", "reference", "engine", "loop", "report")
# Stage v3 (docs/researcher_spec.md, docs/v3_overheads.md): with v1's records in hand (overhead_loop.profile_run), the loop
# removes what is not GPU work. The overhead loop ranks the sites and proposes the levers; the kernel loop runs as
# configured (both rank in seconds lost per hour of the fixed benchmark's traffic, one queue); the reference is the
# quality gate's.
V3_PHASES = ("feasibility", "weights", "reference", "engine", "accounting", "loop", "report")
STAGE_PHASES = {"v0": V0_PHASES, "v0.5": V05_PHASES, "v1": V1_PHASES, "v2": V2_PHASES, "v3": V3_PHASES}
PHASES = ("plan", "feasibility", "weights", "hardware", "reference", "calibration", "engine", "profile", "accounting", "winner",
          "loop", "release", "report")
PHASE_TITLES = {
    "plan": "Deployment plan: layouts, KV tiers and predicted curves from first principles",
    "feasibility": "Feasibility: weights + KV against the hardware",
    "hardware": "Hardware bring-up: HBM bandwidth, GEMM per dtype and collectives measured on these GPUs",
    "weights": "Weights into arc-hf-cache",
    "reference": "Reference engine + oracle (fixed prompts, logprobs, accuracy)",
    "calibration": "Reference on the official harness (the bar)",
    "engine": "Template engine bring-up (Resin), or a port lane",
    "profile": "Profile (v1): every situation the owner named, on the engine's own setting, against v0.5's bound for the same "
               "shape",
    "accounting": "Measure + time accounting against the floors",
    "winner": "Unanchored winner pass: the lever catalog",
    "loop": "Autoresearch loop: rank by gap, staff lanes, gate, integrate, re-measure",
    "release": "Release: the gated engine as a versioned artifact, deployed behind auth and checked ready",
    "report": "Stopping rule verdict and open gaps",
    "watch": "Live traffic: profile it, test it for drift against the profile the engine was optimized on, propose a "
             "re-run on the new traffic",
}
LIVE_PHASES = ("watch",)  # a live run (spec.live.deployed_run set) watches a deployed engine; docs/live_loop.md
STOP_RULE = ("Stop only when every phase in every measured load regime is at its floor and every lever is measured and "
             "closed; budget or timeline may stop the run earlier, and then the report lists the open gaps. A target "
             "goal, once met, is a checkpoint and the run continues, unless the owner set stop_at_target.")


from arc.decide_spec import Decide
from arc.kernel_spec import KernelLoop, OverheadLoop  # noqa: E402 (the loops' settings; below, clear of busy import lines)


class Hardware(BaseModel):
    gpu: str = "H200"
    count: int = Field(1, ge=1)
    # The bring-up probe (docs/hardware_bringup.md). auto: reuse the KB's measurements of this GPU type and count when
    # none is older than probe_max_age_days, else measure; always: measure; never: floors use the datasheet, labelled
    probe: Literal["auto", "always", "never"] = "auto"
    probe_max_age_days: int = Field(30, ge=0, le=3650)

    @field_validator("gpu")
    @classmethod
    def _known(cls, v: str) -> str:
        v = {"GB200": "GB200-NVL72", "GB300": "GB300-NVL72"}.get(v.upper().replace(" ", "-"), v.upper().replace(" ", "-"))
        if v not in GPUS:
            raise ValueError(f"unknown GPU {v!r}; choose from {', '.join(GPUS)}")
        return v

    @model_validator(mode="after")
    def _within_hardware(self) -> "Hardware":
        """The only limit on GPU count is the hardware's own (a full NVL72 rack is 72)."""
        top = GPUS[self.gpu]["max_gpus"]
        if self.count > top:
            raise ValueError(f"{self.count}x {self.gpu} is more than one deployment of this hardware ({top})")
        return self


MAX_CONC = 1024  # the most requests in flight a load point may hold
REPLAY_TAIL_S = 300  # a timestamp replay is sized as the trace's span plus this, for its last requests to finish


class LengthBin(BaseModel):
    """One (ISL, OSL) shape of a mix and its share of requests (aiperf --sequence-distribution)."""
    isl: int = Field(ge=1)
    osl: int = Field(ge=1)
    share: float = Field(gt=0, le=1)
    isl_std: float = Field(0.0, ge=0)
    osl_std: float = Field(0.0, ge=0)


class Workload(BaseModel):
    kind: Literal["agentx", "fixed", "mix", "trace"] = "agentx"
    # AgentX: official = the fixed benchmark (docs/benchmark_fixed.md: 3,600 s, the harness's own warm-up), the default
    # since 2026-12-03 (docs/researcher_spec.md: no short modes). fast = InferenceX AIPERF_EXPERIMENTAL_FAST (1,200 s, 1
    # warm-up request per lane): for tuning only, never shown as the benchmark.
    mode: Literal["fast", "official"] = "official"
    conc: list[int] = Field(default_factory=lambda: [8])  # concurrency points; the first is the calibration point
    duration_s: int | None = None  # None: the mode's own (fast 1200 s, official 3600 s); timestamps: the whole trace
    isl: int | None = None  # fixed
    osl: int | None = None  # fixed
    isl_std: float = Field(0.0, ge=0)  # fixed: spread of the prompt length (aiperf --synthetic-input-tokens-stddev)
    osl_std: float = Field(0.0, ge=0)  # fixed: spread of the reply length
    lengths: list[LengthBin] = Field(default_factory=list)  # mix: the shapes and their shares (summing to 1)
    trace_name: str | None = None  # trace: the uploaded file's name
    trace_jsonl: str | None = Field(None, repr=False)  # trace: uploaded content (mooncake-style JSONL), stored as a file
    trace_file: str | None = None  # trace: where the launcher stored it (runs/<id>/inputs/trace.jsonl)
    trace_stats: dict | None = None  # trace: its summary from the schema check (arc/trace_schema.py)
    # trace: what a session's later rows hold (infra/launcher/replay.py). whole: the whole prompt (captured traffic); new:
    # only the new part (aiperf's own form); auto: whole when a row's hash ids continue the turn before, else new
    turns: Literal["auto", "whole", "new"] = "auto"
    # How requests arrive (docs/workload_slo.md). concurrency: a closed loop at each conc point. rate: an open loop at
    # rates[i] requests/s with at most conc[i] in flight (conc[i] names the point). timestamps: a trace replayed on its
    # own times, one load point; max_in_flight and duration_s are the only limits, and both are off unless set.
    arrival: Literal["concurrency", "rate", "timestamps"] = "concurrency"
    rates: list[float] = Field(default_factory=list)
    pattern: Literal["poisson", "constant", "gamma"] = "poisson"  # rate: the arrival process (aiperf --arrival-pattern)
    burstiness: float | None = Field(None, gt=0)  # gamma: < 1 bursty, 1 Poisson, > 1 smooth (--arrival-smoothness)
    max_in_flight: int | None = Field(None, ge=1, le=MAX_CONC)  # timestamps: a cap on sessions in flight; None: no cap
    # timestamps: the largest KS distance between the trace's and the replay's arrival times (infra/launcher/points.py,
    # arrival) at which the replay still counts as the trace's traffic
    arrival_tolerance: float = Field(0.01, gt=0, le=1)
    max_context: int | None = Field(None, ge=1024)  # optional context window override (e.g., 131072 for long-ctx AgentX)

    # Fields added after calibration keys were first recorded: left out of the key at their defaults (arc/reuse.py)
    _LATER: ClassVar[tuple[str, ...]] = ("isl_std", "osl_std", "lengths", "arrival", "rates", "pattern", "burstiness",
                                          "max_in_flight", "arrival_tolerance", "turns", "max_context")

    @model_validator(mode="after")
    def _check(self) -> "Workload":
        if self.kind == "fixed" and not (self.isl and self.osl):
            raise ValueError("fixed workload needs isl and osl")
        if self.kind == "trace" and not (self.trace_jsonl or self.trace_file):
            raise ValueError("trace workload needs an uploaded trace")
        if self.kind == "trace" and self.trace_jsonl:
            self.trace_stats = trace_schema.validate(self.trace_jsonl)  # a TraceError: a 422 listing the bad lines
        if self.kind != "fixed" and (self.isl_std or self.osl_std):
            raise ValueError("isl_std and osl_std spread a fixed workload's lengths; a mix sets them per shape")
        if self.kind == "mix":
            if not self.lengths:
                raise ValueError("a mix needs lengths: [{isl, osl, share}, ...]")
            total = sum(b.share for b in self.lengths)
            if abs(total - 1) > 1e-6:
                raise ValueError(f"a mix's shares sum to {total:g}, not 1")
        elif self.lengths:
            raise ValueError("lengths describe a mix (kind = 'mix')")
        if self.rates and self.arrival != "rate":
            raise ValueError("rates set the load points of arrival = 'rate'")
        if self.max_in_flight is not None and self.arrival != "timestamps":
            raise ValueError("max_in_flight caps a timestamp replay; at a concurrency or a rate, conc is the cap")
        if self.burstiness is not None and not (self.arrival == "rate" and self.pattern == "gamma"):
            raise ValueError("burstiness shapes gamma arrivals: set arrival = 'rate' and pattern = 'gamma'")
        if self.arrival == "timestamps":
            self._check_timestamps()
        if self.arrival == "rate":
            self._check_rate()
        if not self.conc or any(c < 1 or c > MAX_CONC for c in self.conc):
            raise ValueError(f"conc must be 1..{MAX_CONC}")
        return self

    def _check_timestamps(self) -> None:
        if self.kind != "trace":
            raise ValueError("arrival = 'timestamps' replays an uploaded trace on its own times; this workload has none")
        if self.trace_stats is not None and not self.trace_stats.get("timestamps"):
            raise ValueError("arrival = 'timestamps', but the trace has no timestamps: add one to each session's first "
                             "row (milliseconds), or replay it at a concurrency")
        label = [self.max_in_flight or MAX_CONC]  # the one load point, named by its cap (none: MAX_CONC)
        if "conc" in self.model_fields_set and self.conc != label:
            raise ValueError("a replay on the trace's timestamps is one load point: leave conc out, and set "
                             "max_in_flight to cap the sessions in flight")
        self.conc = label

    def _check_rate(self) -> None:
        if self.kind == "agentx":
            raise ValueError("AgentX replays recorded sessions as lanes at a concurrency; a rate load needs a fixed, "
                             "mix or trace workload")
        if not self.rates or any(not (math.isfinite(r) and r > 0) for r in self.rates):
            raise ValueError("arrival = 'rate' needs rates: requests per second, each above 0")
        if len(self.conc) != len(self.rates) or len(set(self.conc)) != len(self.conc):
            raise ValueError(f"a rate load pairs each rate with a concurrency cap that names its load point: give conc "
                             f"with one distinct cap per rate (got {len(self.rates)} rates and {len(self.conc)} caps)")

    @property
    def duration(self) -> int:
        if self.duration_s:
            return self.duration_s
        if self.arrival == "timestamps" and (self.trace_stats or {}).get("span_s") is not None:
            return math.ceil(self.trace_stats["span_s"]) + REPLAY_TAIL_S
        return 1200 if self.mode == "fast" else 3600

    def describe(self) -> str:
        """The workload in words: its shape, then how requests arrive."""
        if self.kind == "agentx":
            shape = f"AgentX ({self.mode}, {self.duration} s per point)"
        elif self.kind == "fixed":
            spread = f" (std {self.isl_std:g} / {self.osl_std:g})" if self.isl_std or self.osl_std else ""
            shape = f"fixed ISL {self.isl} / OSL {self.osl}{spread}"
        elif self.kind == "mix":
            shape = "a mix of ISL/OSL " + ", ".join(f"{b.isl}/{b.osl} {100 * b.share:g}%" for b in self.lengths)
        else:
            shape = f"uploaded trace {self.trace_name}"
        if self.arrival == "rate":
            pts = ", ".join(f"{r:g} req/s (at most {c} in flight)" for r, c in zip(self.rates, self.conc))
            return (f"{shape} at {pts}, {self.pattern} arrivals"
                    + (f" (burstiness {self.burstiness:g})" if self.burstiness else ""))
        if self.arrival == "timestamps":
            cap = f"at most {self.max_in_flight} in flight" if self.max_in_flight else "no cap on requests in flight"
            return (f"{shape} on its own timestamps, {cap}"
                    + (f", cut at {self.duration_s} s" if self.duration_s else ", the whole trace"))
        return f"{shape} at concurrency {', '.join(map(str, self.conc))}"

    def key(self) -> dict:
        """What identifies a measurement of this workload (arc/reuse.py): every field but the trace's text and its
        summary (the trace's sha stands for both), and the later fields while they hold their defaults."""
        later = {f for f in self._LATER if getattr(self, f) == type(self).model_fields[f].get_default(
            call_default_factory=True)}
        return self.model_dump(exclude={"trace_jsonl", "trace_stats"} | later)


class SLO(BaseModel):
    """The user's service level: what the deployment plan, the gate at every load point (arc/slo.py) and the report
    hold the run to. Each limit is optional; null: not held (the planner uses its default). An unknown limit is refused:
    dropping one the user asked for would leave it unheld."""
    model_config = ConfigDict(extra="forbid")

    p90_intvty: float | None = Field(None, gt=0, allow_inf_nan=False, description="tok/s per user at p90, at least")
    p90_ttft: float | None = Field(None, gt=0, allow_inf_nan=False, description="seconds at p90, at most")
    p90_itl_ms: float | None = Field(None, gt=0, allow_inf_nan=False,
                                     description="inter-token latency at p90, milliseconds, at most")
    tput_per_gpu: float | None = Field(None, gt=0, allow_inf_nan=False,
                                       description="tok/s per GPU (input + output), at least")
    usd_per_mtok_all: float | None = Field(None, gt=0, allow_inf_nan=False,
                                           description="$ per million tokens (input + output) at the GPU's list price, "
                                                       "at most (the plan's usd_per_mtok_all)")

    def limits(self) -> dict:
        """The limits that are set (arc/slo.py checks a load point against them)."""
        return {k: v for k, v in self.model_dump(include=set(SLO.model_fields)).items() if v is not None}


class TargetPoint(SLO):
    """A target goal: the limits to reach (the SLO's fields, each optional) at one load point; conc None: at any."""
    conc: int | None = Field(None, ge=1, le=MAX_CONC)


class Goal(BaseModel):
    kind: Literal["pareto", "target"] = "pareto"
    factor: float = 2.0  # pareto: beat the reference by this factor at every interactivity level
    target: TargetPoint | None = None
    # The owner's rule: a met target is a checkpoint, never a finish line; the loop continues until no scope remains,
    # or the budget or the timeline ends it. True: stop at the target (runs limited by cost).
    stop_at_target: bool = False

    @model_validator(mode="after")
    def _target(self) -> "Goal":
        if self.kind == "target" and (self.target is None or not self.target.limits()):
            raise ValueError("a target goal needs a target with at least one of " + ", ".join(SLO.model_fields))
        return self


class EvalSet(BaseModel):
    """An accuracy eval the merge gate runs against the reference besides GSM8K (infra/launcher/evals.py,
    docs/evals.md). jsonl: the user's rows, uploaded as content (the launcher stores them as
    runs/<id>/inputs/evals/<name>.jsonl); needle: long-context retrieval at `lengths`; tool_call: tool-call format."""
    name: str = Field(pattern=r"^[A-Za-z0-9][\w.\-]{0,63}$")
    kind: Literal["jsonl", "needle", "tool_call"] = "jsonl"
    jsonl: str | None = Field(None, repr=False)
    file: str | None = None
    tol: float | None = Field(None, ge=0, le=1)  # None: fidelity.accuracy_tol
    lengths: list[int] = Field(default_factory=lambda: [2000, 8000, 32000])  # needle: prompt tokens, about
    max_tokens: int | None = Field(None, ge=1, le=32768)  # per row; None: the row's own, else 512
    # the share of rows a harmless engine answers differently from the reference; sizes the plan's wrong-fail estimate
    discord: float | None = Field(None, gt=0, lt=1)  # None: evals.HARMLESS_DISCORD (measured on GSM8K)
    accept_small: bool = False  # the owner accepts the plan's wrong-fail rate for an eval too small for its tolerance

    @model_validator(mode="after")
    def _rows(self) -> "EvalSet":
        if self.kind == "jsonl":
            if not (self.jsonl or self.file):
                raise ValueError(f"eval {self.name!r} needs its rows (jsonl)")
            if self.jsonl:
                from infra.launcher.evals import parse_rows
                try:
                    parse_rows(self.jsonl)
                except ValueError as e:
                    raise ValueError(f"eval {self.name!r}: {e}") from None
        if self.kind == "needle" and (not self.lengths or any(n < 100 or n > 2_000_000 for n in self.lengths)):
            raise ValueError("needle lengths must be 100..2,000,000 tokens")
        return self

    def rows(self, root) -> list[dict]:
        """The rows the reference renders, in order."""
        from infra.launcher import evals
        if self.kind == "needle":
            rows = evals.needle_rows(self.lengths)
        elif self.kind == "tool_call":
            rows = evals.tool_call_rows()
        else:
            rows = evals.parse_rows(self.jsonl if self.jsonl else (root / self.file).read_text())
        return [{**r, "max_tokens": self.max_tokens or r.get("max_tokens") or 512} for r in rows]


class Fidelity(BaseModel):
    metric: Literal["kl_k3"] = "kl_k3"
    threshold: float = 1e-5  # KL (k3 estimator) against the reference, per token, mean: above it an alert, no rejection
    accuracy_eval: Literal["gsm8k", "none"] = "gsm8k"
    # GSM8K questions, the same subset for the reference and every candidate. None: the smallest size at which a
    # harmless change fails the gate at most eval_alpha of the time at accuracy_tol (docs/evals.md), capped at the
    # full test split. A smaller size is kept only with accuracy_accept_small; without it the safe size is used.
    accuracy_n: int | None = Field(None, ge=1)
    accuracy_escalate_n: int | None = Field(None, ge=1, le=1319)
    accuracy_escalate_min_p: float = Field(0.01, ge=0, le=1)
    # The quality rule (the owner's, Dec 3 2026): a candidate's benchmark score may be at most this far below the
    # reference's on the same questions (0.01: one point, the owner 2026-12-04; was 0.005). KL, top-1 and parity are reported, with an alert
    accuracy_tol: float = Field(0.01, ge=0, le=1)
    accuracy_accept_small: bool = False  # keep an accuracy_n below the safe size (the plan states its wrong-fail rate)
    # GSM8K's answer-length limit for the reference and every candidate (they share the reference's gsm8k.json). None:
    # the model's own (infra/launcher/gsm8k.py MODEL_MAX_TOKENS: the quality benchmark's limit), else 2,048
    gsm8k_max_tokens: int | None = Field(None, ge=64, le=32768)
    evals: list[EvalSet] = Field(default_factory=list)  # more evals, each gated against the reference
    eval_alpha: float = Field(0.05, gt=0, lt=0.5)  # the wrong-fail rate the plan calls safe for a benchmark's size

    def gsm8k_safe_n(self) -> int:
        """The smallest GSM8K size whose wrong-fail rate at accuracy_tol is at most eval_alpha, capped at the split."""
        from infra.launcher import evals, gsm8k
        need = evals.min_rows(self.accuracy_tol, 0.0, evals.HARMLESS_DISCORD, target=self.eval_alpha)
        return min(need or gsm8k.FULL, gsm8k.FULL)

    def gsm8k_limit(self, model: str) -> int:
        """The answer-length limit this run's GSM8K uses: the spec's, else the model's own."""
        from infra.launcher import gsm8k
        return self.gsm8k_max_tokens or gsm8k.max_tokens(model)

    def gsm8k_n(self) -> int:
        """The GSM8K questions this run asks: the user's size when it is safe or accepted, else the safe size."""
        from infra.launcher import gsm8k
        n = self.accuracy_n
        if n is not None and (self.accuracy_accept_small or n >= self.gsm8k_safe_n()):
            return min(n, gsm8k.FULL)
        return self.gsm8k_safe_n()

    @field_validator("evals")
    @classmethod
    def _unique(cls, v: list[EvalSet]) -> list[EvalSet]:
        names = [e.name for e in v]
        if len(set(names)) != len(names):
            raise ValueError("eval names must be unique")
        return v

    # The owner's choice: numerics narrower than the accepted engine's (quantized weights, a narrower KV cache). Off: a
    # candidate that narrows them is rejected. On: it is judged by its benchmark scores, as every candidate is.
    lossy: bool = False
    # Optional: KL over the starting engine's, in nats, one total for all the run's lossy changes. Above it an alert is
    # raised; it rejects nothing (docs/quantization.md).
    lossy_kl_budget: float | None = Field(None, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _lossy_needs_a_task_eval(self) -> "Fidelity":
        # evals: the owner's own eval sets (lane G7); a run with only those is a valid lossy run
        if self.lossy and self.accuracy_eval == "none" and not self.evals:
            raise ValueError("lossy numerics need a task eval as the quality bar: set fidelity.accuracy_eval")
        return self


class Lanes(BaseModel):
    kernels: bool = True  # kar kernel rewrites
    step: bool = True  # step structure: fusion, PDL, graphs, megakernel
    sched: bool = True  # scheduling, batching, KV tier
    runtime: bool = True  # host-path / step-driver rewrite
    # speculative decoding ablations: off unless asked; runs use the model's best existing drafter (lessons #15)
    specdec: bool = False
    arith: bool = True  # arithmetic optimizations inside the KL gate
    quant: bool = True  # quantization levers (FP8 weights, KV cache): staffed only when fidelity.lossy is on
    # Model-API caps, enforced by the proxy with a reservation per request (docs/launcher.md, "Setting the API caps")
    max_agent_usd: float = Field(25.0, gt=0, le=1_000, allow_inf_nan=False)  # per lane agent (claude --max-budget-usd)
    # all of the run's agents; None: RunSpec.api_cap() derives it
    max_api_usd: float | None = Field(None, gt=0, le=100_000, allow_inf_nan=False)
    # GPU-job budget per lane agent (docs/gpu_jobs.md); the run's budget_usd caps them all
    max_job_usd: float = Field(20.0, gt=0, le=10_000, allow_inf_nan=False)
    max_iterations: int = 2  # gates per lane agent
    max_concurrent: int = Field(3, ge=1, le=32)  # lane agents working at once (their gates share the run's GPUs)
    agents: Literal["auto", "mock", "agy", "claude"] = "auto"  # auto: mock in dry runs, headless Neon (agy) otherwise
    agent_model: str | None = None  # claude --model for lane agents (None: Claude Code's default)

    def enabled(self, lane: str) -> bool:
        return bool(getattr(self, lane, True)) if lane in ("kernels", "step", "sched", "runtime", "specdec",
                                                            "arith", "quant") else True


class Deployment(BaseModel):
    """The deployment the user accepted from POST /v1/plan (a candidate's id and layout), stored as given."""
    model_config = ConfigDict(extra="allow")
    candidate: str | None = None
    label: str | None = None
    gpus: int | None = Field(None, ge=1)
    engine: str | None = None
    pd_ratio: list[int] | None = None
    af_ratio: list[int] | None = None
    pools: list[dict] = Field(default_factory=list)
    plan_version: str | None = None
    sample: bool = False  # chosen from the app's sample planner, not /v1/plan


class Steering(BaseModel):
    """How the run takes the owner's steering (arc/steering.py): each proposal (the plan, a round's lever ranking, a
    lane's staffing, a merge) waits window_s seconds for an owner to edit, approve or veto it, then the run accepts it
    itself. 0, the default: zero-handholding, accepted at once (still editable while the run can honour an edit)."""
    window_s: float = Field(0.0, ge=0, le=86_400, allow_inf_nan=False)


class Live(BaseModel):
    """Live optimization (docs/live_loop.md): watch the deployed engine's traffic and re-run the loop when it changes.
    Off unless the user turns it on. Each threshold is derived from the settings here; the note gives every reason."""
    enabled: bool = False
    deployed_run: str | None = None  # the run whose engine is served; set on a live run
    source: str | None = None  # the telemetry folder (RESIN_TELEMETRY_DIR of the serving engine)
    # How long one look at the traffic is. Short windows are no less safe: the false-alarm rate is set by the owner's
    # false_trigger_days, so a shorter window needs stronger evidence. What a replay needs is min_replay_s.
    window_s: float = Field(900.0, ge=60, le=86_400, allow_inf_nan=False)
    min_replay_s: float = Field(900.0, ge=120, le=86_400, allow_inf_nan=False)  # new traffic to collect before a re-run
    false_trigger_days: float = Field(30.0, gt=0, le=3650, allow_inf_nan=False)  # tolerated mean time between false alarms
    hysteresis: int = Field(2, ge=1, le=12)  # k: consecutive trusted windows to open, and to clear, an alert
    shape_shift: float = Field(1.5, gt=1.0, le=16.0, allow_inf_nan=False)  # material change of a median or p90
    slo_percentile: float = Field(90.0, gt=50.0, lt=100.0)  # the SLO's percentile (the gate and the report use p90)
    capture_prompts: bool = False  # replay real prompts (RESIN_TELEMETRY_CONTENT); else numbers are approximate
    auto_rerun: bool = False  # start a proposed re-run without waiting for the owner
    # settings: the deployed engine's settings, re-tuned on the new traffic (arc/live/retune.py; minutes to an hour).
    # engine: a whole run of the loop on the new traffic, agents included, starting from the deployed engine
    rerun_kind: Literal["settings", "engine"] = "settings"
    rerun_jobs: int = Field(5, ge=2, le=40)  # engine jobs a settings re-run may use, the deployed engine's included
    # owner_rule: at most 0.5 benchmark points below the reference engine on the same questions, and at most 0.5 below the
    # deployed engine. deployed_only: compared with the deployed engine alone; a drill, never the owner's rule
    gate: Literal["owner_rule", "deployed_only"] = "owner_rule"
    auto_deploy: bool = False  # deploy an engine that passed both gates without waiting for the owner (canary first)
    canary_max_share: float = Field(0.5, gt=0.0, le=0.5, allow_inf_nan=False)
    canary_max_windows: int = Field(20, ge=2, le=200)  # a canary that is not shown good by then is taken out
    rerun_budget_usd: float | None = Field(None, gt=0, le=800, allow_inf_nan=False)  # None: the parent run's budget

    @model_validator(mode="after")
    def _a_test(self) -> "Live":
        """The drift test's per-window false-alarm rate, (window_s / false_trigger_days)^(1/hysteresis), is what k
        windows in a row multiply down to the owner's rate. It must be below 1: at 1, every window counts as a real
        change and the owner's rate is not met (a false-alarm interval shorter than one window)."""
        if self.window_s >= self.false_trigger_days * 86_400:
            raise ValueError(f"false_trigger_days {self.false_trigger_days:g} is not longer than one {self.window_s:g} s "
                             f"window: the drift test could not keep false alarms that rare")
        return self


RUN_REF = r"^[A-Za-z0-9][\w.\-]*$"


class BuildsOn(BaseModel):
    """What a stage run builds on (docs/researcher_spec.md: v0, then v0.5, then v1, then v2/v3), each by run id and record:
    the v0 result (our engine on the fixed benchmark: a ledger record `<stream>:<sha prefix>` or a file of that run)
    and the v0.5 roofline its bounds come from (a file of that run, e.g. analysis/roofline.json). A run whose v0 is
    missing names why (`v0_missing`); the launcher then records it as a blocking gap the page shows (arc/runs.py)."""
    v0_run: str | None = Field(None, max_length=128, pattern=RUN_REF)
    v0_record: str | None = Field(None, max_length=256)
    v0_missing: str | None = Field(None, max_length=500)
    v05_run: str | None = Field(None, max_length=128, pattern=RUN_REF)
    v05_file: str | None = Field(None, max_length=256)

    @model_validator(mode="after")
    def _named_by_run_and_record(self) -> "BuildsOn":
        if bool(self.v0_run) != bool(self.v0_record):
            raise ValueError("builds_on: the v0 result needs both v0_run and v0_record")
        if bool(self.v05_run) != bool(self.v05_file):
            raise ValueError("builds_on: the v0.5 roofline needs both v05_run and v05_file")
        if self.v0_run and self.v0_missing:
            raise ValueError("builds_on: v0_missing is for a run with no v0 result; this one names one")
        return self


class TargetBenchmark(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=200)  # arc.targets.benchmark_name of the run it is compared with
    settings: dict = Field(default_factory=dict)  # what the source measured with (engine, image, flags, acceptance)


class TargetHardware(BaseModel):
    model_config = ConfigDict(extra="forbid")
    gpu: str
    count: int = Field(ge=1)


class Target(BaseModel):
    """A published number the run is measured against (arc/targets.py): one metric at one load of one benchmark."""
    model_config = ConfigDict(extra="forbid")
    metric: Literal["total_tok_s_gpu", "output_tok_s_gpu", "ttft_p50_s", "ttft_p90_s", "itl_p50_ms", "itl_p90_ms",
                    "interactivity_p50", "interactivity_p90", "acceptance_length"]
    value: float = Field(gt=0, allow_inf_nan=False)
    unit: str
    better: Literal["higher", "lower"]
    users: int = Field(ge=1)
    context: int | None = Field(None, ge=1)
    benchmark: TargetBenchmark
    hardware: TargetHardware
    model: str
    source: str = Field(min_length=1, max_length=1000)
    date: str = Field(min_length=1, max_length=40)
    note: str | None = Field(None, max_length=2000)

    @model_validator(mode="after")
    def _consistent(self) -> "Target":
        from arc.targets import METRICS
        _, unit, better = METRICS[self.metric]
        if self.better != better:
            raise ValueError(f"{self.metric}: {better} is better, not {self.better}")
        if self.unit != unit:
            raise ValueError(f"{self.metric} is in {unit}, not {self.unit!r}")
        return self


class Origin(BaseModel):
    """Where a re-run came from: the run whose engine it starts from, and the live run and proposal that asked."""
    model_config = ConfigDict(extra="forbid")
    parent: str
    parent_commit: str | None = None
    live_run: str | None = None
    proposal: str | None = None
    profile: str | None = None
    alert: str | None = None


VOLUME = "arc-hf-cache"  # the checkpoint cache volume every job mounts; `arc-hf-cache:<dir>` names a folder on it
_TOKEN = re.compile(r"^\s*hf_[A-Za-z0-9]{20,}\s*$")  # a Hugging Face access token
_REDACTED = "<redacted: a token, not a secret name>"


def _redact(data):
    """A token pasted as the secret's name is replaced before validation, so no error can echo it (validation errors
    carry the input they rejected)."""
    if isinstance(data, dict) and isinstance(data.get("hf_token_secret"), str) and _TOKEN.match(data["hf_token_secret"]):
        return {**data, "hf_token_secret": _REDACTED}
    return data


class Weights(BaseModel):
    """Where the checkpoint comes from (docs/bringup_g1.md). Default: Hugging Face, anonymously.
    hf_token_secret: the name of a Modal secret holding HF_TOKEN, for gated or private repos. Only the fetch jobs mount
    it, so the token stays in Modal: it is never in the spec, the ledger or a log.
    path: a checkpoint folder on this machine (absolute; uploaded once into the cache volume) or one already on the
    volume (`arc-hf-cache:<dir>`). Its revision is the content hash of its files."""
    hf_token_secret: str | None = None
    path: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _not_a_token(cls, data):
        return _redact(data)

    @model_validator(mode="after")
    def _check(self) -> "Weights":
        name, path = self.hf_token_secret, self.path
        if name == _REDACTED:
            raise ValueError("weights.hf_token_secret takes the name of a Modal secret holding HF_TOKEN, not the token "
                             "itself (the value given was not stored)")
        if name is not None and not re.fullmatch(r"[A-Za-z0-9][\w.\-]{0,63}", name):
            raise ValueError("weights.hf_token_secret must be a Modal secret name (letters, digits, - _ .)")
        if path is not None:
            rel = path[len(VOLUME) + 1:] if path.startswith(f"{VOLUME}:") else None
            if rel is None and not path.startswith("/"):
                raise ValueError(f"weights.path must be an absolute folder on this machine or {VOLUME}:<dir>")
            if (rel is not None and not rel.strip("/")) or ".." in Path(rel if rel is not None else path).parts:
                raise ValueError("weights.path must name a folder, without ..")
            if name:
                raise ValueError("weights: a checkpoint folder needs no Hugging Face token; give one or the other")
        return self

    @property
    def local(self) -> bool:
        """A folder on this machine (uploaded by the weights phase)."""
        return bool(self.path) and not self.path.startswith(f"{VOLUME}:")


class Release(BaseModel):
    """The release phase (arc/release.py, docs/deploy.md): what it deploys and how it judges a deploy and a canary."""
    deploy: bool = False  # True: deploy the released engine behind auth (dry runs simulate it); False: the record only.
    # Off by default: a deploy is public-facing, so the owner turns it on for a run
    ready_timeout_s: int = Field(3600, ge=60, le=4 * 3600)  # a cold start: weights, graph capture, warm-up
    probe_interval_s: float = Field(20.0, ge=1, le=600, allow_inf_nan=False)
    canary_max_share: float = Field(0.5, gt=0, le=1, allow_inf_nan=False)  # docs/live_loop.md section 5
    windows_k: int = Field(2, ge=1, le=10)  # trusted no-worse windows in a row before a canary is promoted


class Reliability(BaseModel):
    """How a GPU job survives what is not the change under test (infra/launcher/loadgen.py, arc/orchestrator.py).
    A restart saves the data, never the verdict: an engine failure during a measured point fails the reliability line."""
    infra_retries: int = Field(1, ge=0, le=3)  # re-runs of a job that failed outside the engine (Modal, network)
    server_restarts: int = Field(1, ge=0, le=3)  # per job: a point re-runs once on a restarted server
    health_every_s: float = Field(30, ge=1, le=600, allow_inf_nan=False)  # the server's health URL during a load
    health_timeout_s: float = Field(10, ge=1, le=120, allow_inf_nan=False)
    unhealthy_after_s: float = Field(180, ge=10, le=3600, allow_inf_nan=False)  # failing every check this long: unresponsive
    ready_timeout_s: float = Field(300, ge=10, le=3600, allow_inf_nan=False)  # readiness before each load
    # minutes added to every reference and engine job's cap, for a model whose start and accuracy pass take longer than
    # the app's defaults (orchestrator JOB_MIN): a 510 GB checkpoint on 4 GPUs, for one. 0: the defaults
    start_extra_min: float = Field(0, ge=0, le=240, allow_inf_nan=False)
    # a load past its allowance (the measured or assumed overrun, mostly the official warm-up) runs on while the harness
    # still completes requests, up to this many seconds beyond its length (None: it stops at its allowance, as before);
    # the job's time limit and budget reserve it (infra/launcher/loadgen.py run_point)
    load_ceiling_s: float | None = Field(None, gt=0, le=12 * 3600, allow_inf_nan=False)
    # past its allowance, a load stops when no request has completed for this long (a stall), and says so
    stall_s: float = Field(1200, ge=60, le=4 * 3600, allow_inf_nan=False)


class RunSpec(BaseModel):
    model: str
    revision: str | None = None
    hardware: Hardware = Field(default_factory=Hardware)
    budget_usd: float = Field(25.0, gt=0, le=800)
    timeline_h: float = Field(4.0, gt=0, le=168)
    # stop cleanly after this phase (plan, feasibility, weights, hardware, ...): a run that only analyses or measures a part
    stop_after: Literal["plan", "feasibility", "weights", "hardware", "reference", "calibration", "engine", "profile",
                        "accounting"] | None = None
    # no loop round starts after this many (verdict "max_rounds"); None: only the stopping rule, budget or timeline end it
    max_rounds: int | None = Field(None, ge=1, le=10_000)
    integration_confirm_repeats: int = Field(1, ge=1)  # candidate measurements including the initial gate
    # "v0": only V0_PHASES, the engine measured with V0_ENGINE (docs/researcher_spec.md); "v0.5" and "v1": their own phases
    # (STAGE_PHASES); "v2": only V2_PHASES, the kernel loop alone changes the engine, engine jobs carry no load
    # (docs/v2_deepseek.md); "v3": only V3_PHASES, the overhead loop on (docs/v3_overheads.md); "full": every phase but the
    # profile phase
    stage: Literal["full", "v0", "v0.5", "v1", "v2", "v3"] = "full"
    # GPU priority at launch (arc.lease_low): "lane" waits as a lane does and never yields; "low" only backfills and yields
    # to lanes, but never once a job's scored part has started (Orchestrator.scored_started). The lead, 2026-12-03 14:46.
    priority: Literal["lane", "low"] = "lane"
    # published numbers this run is measured against (arc/targets.py); the launcher records them as targets_set
    targets: list[Target] = Field(default_factory=list)
    # stage v0 only: which of V0_FEATURES stay on, written before the run and shown with every number
    v0_on: list[Literal["prefix_cache", "speculative_decoding"]] = Field(default_factory=list)
    # stage v2 measures stage v0's metrics first, in its engine phase, at these loads of the fixed benchmark's file
    # (docs/benchmark_fixed.md "v0 metrics": AgentX, prefix caching on, speculative decoding off, a fresh server per load)
    v0_loads: list[int] = Field(default_factory=list, max_length=8)
    # the model's named engine setting (infra/launcher/named_settings.py), e.g. "frozen-1203"; None: the file's default
    setting: str | None = Field(None, max_length=64, pattern=r"^[A-Za-z0-9][\w.\-]*$")
    # stage v1: named settings of this model (infra/launcher/<model>.json) to compare with the run's own on ONE engine in the
    # profile phase's prompt-reading windows: each must differ from it only in environment switches the engine reads at
    # run time (the profile job's variants); the records are P2 and P2@<setting>
    profile_compare: list[str] = Field(default_factory=list, max_length=4)
    # a previous run of the same model and setting (a run id under runs/, or a run folder) whose profile this run follows
    # up: its profile phase runs only the drill-downs that run's measurements call for (profile_followups), each
    # predicted before it runs, not the planned jobs again
    followup_of: str | None = None
    # stages v1, v2 and v3: the v0 result and the v0.5 roofline this run builds on (the launcher refuses a v1 run
    # without the roofline, and records a missing v0 as a blocking gap: arc/runs.py basis())
    builds_on: BuildsOn | None = None
    workload: Workload = Field(default_factory=Workload)
    goal: Goal = Field(default_factory=Goal)
    reference: Literal["vllm", "sglang", "calibration"] = "vllm"
    fidelity: Fidelity = Field(default_factory=Fidelity)
    kernel_loop: KernelLoop = Field(default_factory=KernelLoop)
    overhead_loop: OverheadLoop = Field(default_factory=OverheadLoop)  # stage v3: host and launch overheads
    decide: Decide = Field(default_factory=Decide)
    lanes: Lanes = Field(default_factory=Lanes)
    dry_run: bool = False
    note: str | None = None
    slo: SLO = Field(default_factory=SLO)
    deployment: Deployment | None = None
    steering: Steering = Field(default_factory=Steering)
    live: Live = Field(default_factory=Live)
    origin: Origin | None = None  # a re-run: its parent run and the drift that started it
    weights: Weights = Field(default_factory=Weights)

    @field_validator("weights", mode="before")
    @classmethod
    def _weights_not_a_token(cls, v):
        return _redact(v)  # here too: the nested model's errors carry what this level hands it
    release: Release = Field(default_factory=Release)
    reliability: Reliability = Field(default_factory=Reliability)

    @field_validator("model")
    @classmethod
    def _hf_id(cls, v: str) -> str:
        v = v.strip()
        if not re.fullmatch(r"[A-Za-z0-9][\w.\-]*/[\w.\-]+", v):
            raise ValueError(f"model must be a Hugging Face id like org/name, got {v!r}")
        return v

    @model_validator(mode="after")
    def _revision_is_hf(self) -> "RunSpec":
        if self.weights.path and self.revision:
            raise ValueError("a checkpoint folder has no Hugging Face revision: its revision is its content hash")
        return self

    @model_validator(mode="after")
    def _v2_is_the_kernel_loop(self) -> "RunSpec":
        """Stage v2 is the kernel loop's stage: it must be on, and no lever lane may change the engine beside it."""
        if self.stage != "v2":
            if self.v0_loads:
                raise ValueError("v0_loads: stage v2 measures v0 metrics before its kernel loop; set stage to v2")
            return self
        if not self.kernel_loop.enabled:
            raise ValueError("stage v2 runs the kernel loop: kernel_loop.enabled must be true")
        on = [k for k in ("kernels", "step", "sched", "runtime", "specdec", "arith", "quant") if self.lanes.enabled(k)]
        if on:
            raise ValueError(f"stage v2: only the kernel loop changes the engine; turn these lanes off: {', '.join(on)}")
        return self

    @model_validator(mode="after")
    def _v3_is_the_overhead_loop(self) -> "RunSpec":
        """Stage v3 removes overheads: the overhead loop must be on, with a lane that can take its levers, and it reads the
        records of the v1 run it follows (V3_PHASES has no profile phase of its own)."""
        if self.stage != "v3":
            return self
        if not self.overhead_loop.enabled:
            raise ValueError("stage v3 runs the overhead loop: overhead_loop.enabled must be true")
        if not (self.lanes.enabled("runtime") or self.lanes.enabled("step")):
            raise ValueError("stage v3: the overhead levers go to the runtime and step lanes; turn one of them on")
        if not self.overhead_loop.profile_run:
            raise ValueError("stage v3 follows a v1 run: set overhead_loop.profile_run to its run id")
        return self

    def gpu(self) -> dict:
        return GPUS[self.hardware.gpu]

    def lane_enabled(self, lane: str) -> bool:
        """A lane may be staffed: on in `lanes`, and for the quant lane, lossy numerics allowed by the owner."""
        return self.lanes.enabled(lane) and (lane != "quant" or self.fidelity.lossy)

    def usd_per_hour(self) -> float:
        return self.gpu()["usd_per_h"] * self.hardware.count

    def api_cap(self) -> float:
        """The run's model-API cap: lanes.max_api_usd when set, else derived from the run's budget and agents: the
        larger of one full wave of agents at their cap and half the GPU budget (a run sized for a long search gets
        room for many agents; a small run still gets one full wave)."""
        if self.lanes.max_api_usd is not None:
            return float(self.lanes.max_api_usd)
        return float(math.ceil(max(self.lanes.max_agent_usd * self.lanes.max_concurrent, 0.5 * self.budget_usd)))


def run_id(spec: RunSpec, now: float | None = None) -> str:
    short = re.sub(r"[^a-z0-9]+", "-", spec.model.split("/")[-1].lower()).strip("-")[:20]
    hw = f"{spec.hardware.gpu.lower().split('-')[0]}x{spec.hardware.count}"
    stamp = time.strftime("%m%d-%H%M%S", time.localtime(now or time.time()))
    return f"{short}-{hw}-{stamp}{'-dry' if spec.dry_run else ''}"


def app_name(rid: str, job: str) -> str:
    """Modal app name for one job of a run: billing attributes spend to the run by this prefix.
    When > 63 chars, disambiguate the tail with a stable 6-char hash so concurrent gates never collide."""
    prefix = f"neon-arc-run-{rid}-"
    full = f"{prefix}{job}"
    if len(full) <= 63:
        return full
    h = hashlib.sha1(job.encode()).hexdigest()[:6]
    keep = max(0, 63 - len(prefix) - 7)
    return f"{prefix}{job[:keep]}-{h}"[:63]


def app_job(job: str, params: dict) -> str:
    """The job part of a job's app name: its name, and the suffix its params give it (a gate's engine job has one)."""
    return f"{job}-{params['job_suffix']}" if params.get("job_suffix") else job


def app_prefix(rid: str) -> str:
    return f"neon-arc-run-{rid}-"[:63]

"""Inside the `resin` job's container: one Resin engine, measured, then served over HTTP for the load harness.

  <venv python> resin_worker.py --config /tmp/worker.json

The engine runs the topology in the config's engine.topology (infra/launcher/layout.py: the run's saved layout, or the
preset's): on one GPU, in this process; on more, one process per GPU, started and watched here the way Resin's own
deploy/modal_serve.py and infra/h200 start theirs (resin.process.spawn, NCCL, ParallelGroups). Ranks that are not
replica drivers follow the drivers' commands (DistributedWorker.serve); every driver runs the passes below, only rank 0
submits work and writes status and results, and loops that end on what rank 0 sees end on every driver at once.

In order, on one engine (loaded and graph-captured once):
  1. fidelity: the reference's oracle sequences scored on identical ids, with Resin's logprobs of the reference's
     top-K ids at every position (prompt_target_logprobs) -> fidelity.summarize
  2. accuracy: the same GSM8K prompt ids, greedy, the recipe's stop tokens
  3. time accounting: decode steps at batch 1 and at the workload's top concurrency (median wall per step from
     untraced steps; per-kernel GPU time from a torch-profiler window over graph replay), and one prefill chunk
  4. HTTP: Resin's OpenAI server with the AgentX throughput recipe (ignore_eos server-wide: the harness requires
     ignore_eos, which Resin's HTTP layer does not parse; lane A's approach in infra/h200/arc_v41_proxy.py)
With "serve_only" (a release, infra/launcher/serve_app.py) it skips 1-3 and serves with the model's own recipe, which
stops at end of sequence, on "host". With "passes" false (an engine copy that is not measured, or a restarted server:
infra/launcher/resin_app.py) it skips 1-3 too, but serves as 4 does.
Status and results go to files the Modal function polls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import threading
import time
import traceback


AXES = ("world_size", "attn_dp", "attn_tp", "ep", "cp")
NUMERICS_OPTIONS = ("weight_quantization", "kv_cache_dtype")  # arc_engine.json keys for create_runner


def numerics_options(engine: dict) -> dict:
    """The lossy-numerics choices arc_engine.json makes (docs/quantization.md). Unset keys are not passed, so an
    engine that predates them still starts."""
    return {k: engine[k] for k in NUMERICS_OPTIONS if engine.get(k) is not None}


def numerics(runner) -> dict:
    """The runner's numerics, which the gate compares with the accepted engine's (arc/numerics.py)."""
    return {"weights": getattr(runner, "weight_quantization", None),
            "kv_cache": getattr(runner, "kv_cache_dtype", None)}


def status(path: str | None, **kw) -> None:
    if not path:  # a rank other than 0 reports through rank 0, or through its exit
        return
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"t": time.time(), **kw}, f, default=str)
    os.replace(tmp, path)


def trace_crashes() -> None:
    """A crash in C code (a segmentation fault, an abort) prints every thread's Python stack to stderr, which is the rank's
    worker.log. Without it such a death leaves only an exit code."""
    import faulthandler
    try:
        faulthandler.enable(file=sys.stderr, all_threads=True)
    except (OSError, ValueError, RuntimeError):
        pass


class LoadWatch:
    """Where one rank is while the engine loads: its stage, and every `every_s` the Python stack of all its threads, in two
    small files next to the job's results. Nothing here may fail a start.

    The stacks are sampled by an ordinary Python thread (sys._current_frames, under the GIL), the main thread last. The
    earlier version armed faulthandler.dump_traceback_later, whose C thread reads other threads' frames without the GIL
    while they change; that killed starts with a segmentation fault (2026-12-03: an Inkling start died in the middle of
    its 120 s dump; arc/tests/test_load_watch.py has the stress check). A call that holds the GIL and never returns stops
    this sampler too: the job's load limit still ends such a start."""

    def __init__(self, directory: str, rank: int, every_s: float = 120.0):
        import threading
        self.path, self.rank, self.t0, self.every_s = os.path.join(directory, f"load_rank{rank}"), rank, time.time(), every_s
        self.stop = threading.Event()
        try:
            threading.Thread(target=self._sample, daemon=True, name=f"load-watch-{rank}").start()
        except RuntimeError:
            pass

    def stacks(self) -> str:
        """Every other thread's Python stack, most recent call first, the main thread last (where readers look first)."""
        import threading
        import traceback
        me, main = threading.get_ident(), threading.main_thread().ident
        names = {t.ident: t.name for t in threading.enumerate()}
        frames = sorted(((i, f) for i, f in sys._current_frames().items() if i != me), key=lambda x: x[0] == main)
        lines = [f"Timeout ({time.time() - self.t0:.0f} s)!"]
        for ident, frame in frames:
            lines.append(f"Thread 0x{ident:016x} {names.get(ident, '')} (most recent call first):")
            lines += [f'  File "{f.filename}", line {f.lineno} in {f.name}' for f in reversed(traceback.extract_stack(frame))]
        return "\n".join(lines) + "\n\n"

    def _sample(self) -> None:
        while not self.stop.wait(self.every_s):
            try:
                text = self.stacks()
                with open(self.path + ".stack", "a") as f:
                    f.write(text)
            except Exception:  # noqa: BLE001 - a sample must never end the start
                pass

    def stage(self, name: str) -> None:
        at = round(time.time() - self.t0, 1)
        try:
            with open(self.path + ".json", "a") as f:
                f.write(json.dumps({"rank": self.rank, "stage": name, "at_s": at, "pid": os.getpid()}) + "\n")
        except OSError:
            pass
        print(f"[worker] rank {self.rank}: {name} at {at} s", flush=True)

    def done(self) -> None:
        self.stop.set()


class _TokAdapter:
    """Adapt any tokenizer (native or HF) to the .encode(text).ids / .decode(ids) interface."""

    def __init__(self, inner):
        self._inner = inner

    def encode(self, text: str):
        out = self._inner.encode(text)
        if hasattr(out, "ids"):
            return out
        from types import SimpleNamespace
        return SimpleNamespace(ids=list(out))

    def decode(self, ids, skip_special_tokens: bool = True):
        return self._inner.decode(ids, skip_special_tokens=skip_special_tokens)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _load_worker_tokenizer(checkpoint: str, recipe, Tokenizer):
    tok_json = os.path.join(checkpoint, "tokenizer.json")
    if os.path.isfile(tok_json):
        return Tokenizer.from_file(tok_json)
    rec_tok = getattr(recipe, "tokenizer", None)
    if rec_tok is not None and hasattr(rec_tok, "encode") and hasattr(rec_tok, "decode"):
        return _TokAdapter(rec_tok)
    from transformers import AutoTokenizer
    return _TokAdapter(AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=True))


class _RawParser:
    """Incremental detokenizer for the ignore_eos server: plain decoded text, no channel parsing."""

    def __init__(self, tokenizer):
        self.tokenizer, self.ids, self.sent = tokenizer, [], ""

    def _events(self, final: bool):
        from resin.recipe import TextDelta

        text = self.tokenizer.decode(self.ids, skip_special_tokens=True)
        if not final and text.endswith("�"):
            return []
        delta, self.sent = text[len(self.sent):], text
        return [TextDelta(delta)] if delta else []

    def feed(self, token_ids):
        self.ids.extend(int(x) for x in token_ids)
        return self._events(False)

    def finish(self, reason):
        return self._events(True)


class IgnoreEosRecipe:
    """The native recipe without stop tokens and with a plain-text parser (AgentX throughput mode; never for evals)."""

    def __init__(self, native, tokenizer):
        self.native, self._tok = native, tokenizer

    @property
    def stop_token_ids(self):
        return ()

    def create_parser(self, prompt):
        return _RawParser(self._tok)

    def __getattr__(self, name):
        return getattr(self.native, name)


def http_server(HttpServer, engine, recipe, model: str, e: dict):
    """Resin's HTTP server with the engine config's HTTP settings (arc_engine.json: request_timeout_s, a request
    running longer is ended with an error and cancelled; sigterm_drain_s, how long in-flight requests may finish after
    SIGTERM). A setting the engine's HttpServer does not take (an older source) is named and left out."""
    import inspect

    kw = {k: e[k] for k in ("request_timeout_s", "sigterm_drain_s") if e.get(k) is not None}
    takes = inspect.signature(HttpServer.__init__).parameters
    left = sorted(k for k in kw if k not in takes)
    if left:
        print(f"[worker] this engine's HttpServer takes no {', '.join(left)}: not set", flush=True)
    return HttpServer(engine, recipe=recipe, model=model, **{k: v for k, v in kw.items() if k in takes})


def force_acceptance(runner, e: dict, result: dict, release: bool = False) -> None:
    """Benchmark only: make every decode step yield a fixed mean number of tokens, as InferenceX's AgentX does. Called just
    before a load, after the fidelity, accuracy and timing passes. A release never takes it: its text would be wrong."""
    al = e.get("synthetic_al")
    if al is None:
        return
    if release:
        raise ValueError("a release can't force acceptance (synthetic_al): that is for benchmarks only")
    if not hasattr(runner, "set_synthetic_acceptance"):
        raise ValueError(f"{type(runner).__name__} can't force acceptance (synthetic_al)")
    runner.set_synthetic_acceptance(float(al))
    result["synthetic_al"] = float(al)


def read_back(engine, runner, flags: dict | None = None) -> dict:
    """The settings the engine runs with, read from its own objects and not from the config it was given. For each flag the
    job set, only whether this process has it as asked (never a value from the environment)."""
    eng = local(engine)
    sc, rc = eng.scheduler_config, runner.runner_config
    turns = getattr(engine, "decode_turns", None)
    pick = lambda o, names: {k: getattr(o, k, None) for k in names}  # noqa: E731
    return {"scheduler": pick(sc, ("max_batch_tokens", "prefill_chunk_size", "mixed_steps", "prefill_budget_while_decoding")),
            "runner_config": pick(rc, ("max_batch_tokens", "prefill_chunk_size", "mixed_steps")),
            "max_running_requests": eng.max_running_requests, "context_length": eng.context_length,
            "prefix_cache": eng.prefix_cache_stats is not None,
            "decode_turns": None if turns is None else [turns.decode_steps_per_prefill, turns.decode_on_prefilling_ranks],
            # the engine's own answer: None when this engine has no such switch
            "overlap_while_prefilling": getattr(turns, "overlap_while_prefilling", None),
            "runner": {k: getattr(runner, a, None) for k, a in (("swa_replay_mode", "_swa_replay_mode"), ("swa_replay_tokens", "_swa_replay_tokens"),
                                                               ("cp_partition", "cp_partition"), ("cp_min_rows_per_rank", "cp_min_rows_per_rank"),
                                                               ("draft_tokens", "speculative_draft_tokens"))},
            "flags_as_asked": {k: os.environ.get(k) == str(v) for k, v in (flags or {}).items()},
            "inkling_attention": inkling_attention()}


def inkling_attention() -> dict | None:
    """Inkling's switches as its modules see them (attention_sm90: FAR_LOOP, FAR_FA, SHEAR_BIAS, SHEAR_PROJECT;
    triton: LOOP_MIX_ROWS, CONV_ROWS), every RESIN_INKLING_* switch's value in this process, and how many times
    far_flash ran (a captured graph calls it once at capture). None for other models."""
    try:
        from resin_models_cuda.inkling2 import attention_sm90 as a
    except ImportError:
        return None
    try:
        from resin_models_cuda.inkling2 import triton as t
    except ImportError:
        t = None
    call = lambda m, name: getattr(m, name)() if m is not None and callable(getattr(m, name, None)) else None  # noqa: E731
    # every RESIN_INKLING_* switch either module declares, with its value in this process
    switches = sorted({v for m in (a, t) if m is not None for v in vars(m).values()
                       if isinstance(v, str) and v.startswith("RESIN_INKLING_")})
    return {"far_loop": call(a, "far_loop"), "far_fa": call(a, "far_fa"), "shear_bias": call(a, "shear_on"),
            "shear_project": call(a, "shear_project_on"), "loop_mix_rows": call(t, "loop_mix_rows"),
            "conv_rows": call(t, "conv_rows"),
            "far_fa_calls": (getattr(a, "FAR_FA_CALLS", None) or [None])[0],
            "env": {k: os.environ.get(k) for k in switches}}



def drain(engine) -> list:
    events = []
    while engine.has_work():
        events.extend(engine.step() or [])
    return events


def local(engine):
    """The replica's own request engine: a DistributedEngine's, or the engine itself."""
    return getattr(engine, "local", engine)


def agree(engine, flag: bool) -> bool:
    """True when any replica driver says so (a collective on a multi-replica engine; local otherwise)."""
    worker = getattr(engine, "worker", None)
    if worker is None:
        return bool(flag)
    states, errors = worker.driver_vote("arc agree", (int(bool(flag)),))
    failed = [e for e in errors if e]
    if failed:
        raise RuntimeError(f"a replica driver failed: {failed[0]}")
    return any(state[0] for state in states)


def topology(cfg: dict) -> dict:
    """The topology the job asked for (resin_app puts it in engine.topology); one GPU when it names none."""
    t = (cfg.get("engine") or {}).get("topology") or {}
    return {k: int(t.get(k) or 1) for k in AXES}


def host_tier(e: dict) -> dict:
    """The Engine options of a host-DRAM prefix tier, when the setting names one (prefix_cache_storage_gb): a pinned
    MemoryCacheStorage of that many GiB, and its write policy (write_through by default: a checkpoint is copied out when
    it is published, so a conversation evicted from the GPU before its next turn is still on the host)."""
    gb = float(e.get("prefix_cache_storage_gb") or 0)
    if gb <= 0:
        return {}
    from resin import MemoryCacheStorage
    return {"prefix_cache_storage": MemoryCacheStorage(max_bytes=int(gb * 2**30)),
            "prefix_cache_storage_policy": e.get("prefix_cache_storage_policy") or "write_through"}


class _Stopped:
    """What watch_host_tier returns when there is nothing to watch: stop() does nothing."""

    def stop(self) -> None:
        pass


class _TierWatch:
    def __init__(self, thread, event) -> None:
        self.thread, self.event = thread, event

    def stop(self, timeout: float = 10.0) -> None:
        """End the watcher and wait for it (a last snapshot is written first), so no thread outlives serving."""
        self.event.set()
        self.thread.join(timeout)


def report_host_tier(storage, path: str, every_s: float = 30.0):
    """Every `every_s` seconds, the host tier's bytes held, its size and its entries to `path` (host_tier.rank<r>.json
    beside the rank's status), for the load's live snapshots (infra/launcher/live_load.host_tier): the engine's /metrics
    has the prompt tokens found there, not the tier's bytes. Reads two numbers; never raises into the engine. Returns a
    handle whose stop() ends it (the serve path calls it when serving ends; atexit calls it otherwise, before the
    interpreter shuts down), and it writes nothing once the interpreter is finalizing (watch_host_tier's pattern)."""
    import atexit
    stop = threading.Event()

    def write() -> None:
        if sys.is_finalizing():
            return
        doc = {"t": time.time(), "bytes_held": int(getattr(storage, "nbytes", 0) or 0),
               "max_bytes": int(getattr(storage, "max_bytes", 0) or 0), "entries": len(getattr(storage, "objects", ()))}
        with open(path + ".part", "w") as fh:
            json.dump(doc, fh)
        os.replace(path + ".part", path)

    def loop() -> None:
        while True:
            try:
                write()
            except Exception as e:  # noqa: BLE001 - a snapshot without the tier's bytes, not a worker that stops
                if not sys.is_finalizing():
                    print(f"[host tier] not reported: {type(e).__name__}: {e}"[:300], flush=True)
            if stop.wait(every_s):
                return

    thread = threading.Thread(target=loop, daemon=True, name="host-tier-report")
    thread.start()
    handle = _TierWatch(thread, stop)
    atexit.register(handle.stop, 5.0)  # a process that ends without stop() still ends it before shutdown
    return handle


def host_memory_gib(tier=None) -> dict:
    """This process's resident memory and its container's (cgroup) memory in use, GiB, and the host tier's size: the
    engine's own host use is what is left beside the tier (the CPU tier's fair size is one GPU's share of the node's
    host memory less the engine's own, the lead 2026-12-04). Whatever the kernel does not offer is left out."""
    out = {}
    try:
        rss = next(line for line in open("/proc/self/status") if line.startswith("VmRSS:"))
        out["rss"] = round(int(rss.split()[1]) / 2**20, 1)
    except (OSError, StopIteration, ValueError, IndexError):
        pass
    for path in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
        try:
            out["cgroup"] = round(int(open(path).read()) / 2**30, 1)
            break
        except (OSError, ValueError):
            continue
    if tier is not None and getattr(tier, "max_bytes", None) is not None:
        out["tier"] = round(tier.max_bytes / 2**30, 1)
    return out


def watch_host_tier(options: dict, result: dict, save, every_s: float = 60.0):
    """While the engine serves, the host tier's own counters (MemoryCacheStorage.stats: per direction the copies,
    bytes and seconds, and the most operations queued) go into the job's result every `every_s` seconds, with the
    seconds since the engine started serving: a load's copy cost is read from its record, never estimated. Returns a
    handle whose stop() ends the watcher (the caller calls it when serving ends)."""
    import threading
    tier = options.get("prefix_cache_storage")
    if tier is None or not callable(getattr(tier, "stats", None)):
        return _Stopped()
    t0, event = time.time(), threading.Event()

    def snapshot() -> None:
        if sys.is_finalizing():  # never touch stdout (or anything) once the interpreter is shutting down
            return
        try:
            result["host_tier"] = {"serving_s": round(time.time() - t0, 1), **tier.stats(),
                                      "memory_gib": host_memory_gib(tier)}
            save()
            if not sys.is_finalizing():
                print(f"[host-tier] {json.dumps(result['host_tier'])}", flush=True)
        except Exception:  # noqa: BLE001 - the counters must never stop the server
            pass

    def watch() -> None:
        while not event.wait(every_s):
            snapshot()
        snapshot()  # the last counters, at stop
    thread = threading.Thread(target=watch, daemon=True, name="host-tier-stats")
    thread.start()
    handle = _TierWatch(thread, event)
    import atexit
    atexit.register(handle.stop, 5.0)  # a process that ends without stop() still ends the watcher before shutdown
    return handle


def deployment(ran, devices: list[str], engine_cfg: dict) -> dict:
    """What ran: the topology the process groups were built from (`ran`: groups.topology, or the asked-for dict on
    one GPU), each rank's device, the layout it came from and the engine settings with where each came from."""
    axes = {k: int(ran[k] if isinstance(ran, dict) else getattr(ran, k)) for k in AXES}
    asked = engine_cfg.get("topology") or {}
    return {**axes, "expert_tp": axes["world_size"] // axes["ep"], "devices": list(devices),
            "source": asked.get("source", "preset"), "chosen": asked.get("chosen"), "label": asked.get("label"),
            "settings": {k: engine_cfg.get(k) for k in ("context", "max_batch", "chunk", "gmu", "draft_tokens",
                                                         "prefix_cache", "enable_overlap", "runner_options", "scheduler", "decode_turns",
                                                         "checkpoint_interval", "prefix_cache_storage_gb",
                                                         "prefix_cache_storage_policy") if k in engine_cfg},
            "settings_source": engine_cfg.get("settings_source")}


def kernel_table(prof, steps: int, top: int = 40) -> dict:
    """GPU kernels from a torch profiler window: per-step time by kernel name (top N + other), and the busy sum."""
    from torch.autograd import DeviceType

    by: dict[str, list[float]] = {}
    for e in prof.events():
        if getattr(e, "device_type", None) != DeviceType.CUDA:
            continue
        name = e.name
        if name.startswith(("Memcpy", "Memset")) and "Kernel" not in name:
            name = name.split(" ")[0]
        dur = e.time_range.elapsed_us() if hasattr(e, "time_range") else getattr(e, "device_time", 0.0)
        s = by.setdefault(name, [0.0, 0])
        s[0] += float(dur)
        s[1] += 1
    rows = sorted(({"name": k[:200], "us_per_step": v[0] / steps, "calls": v[1] / steps} for k, v in by.items()),
                  key=lambda r: -r["us_per_step"])
    busy = sum(r["us_per_step"] for r in rows)
    out = [{**r, "us_per_step": round(r["us_per_step"], 2), "calls": round(r["calls"], 2)} for r in rows[:top]]
    rest = rows[top:]
    if rest:
        out.append({"name": "other", "us_per_step": round(sum(r["us_per_step"] for r in rest), 2),
                    "calls": round(sum(r["calls"] for r in rest), 2), "kernels": len(rest)})
    return {"gpu_busy_ms": round(busy / 1000, 4), "kernels": out, "distinct_kernels": len(rows)}


COMM: dict | None = None  # the engine job's comm windows (run_rank sets it when the job asks and there are several GPUs)
COMM_STEPS = 10  # decode steps in a regime's comm window


def comm_window(name: str, run, lead: bool) -> None:
    """One more stretch of a measured regime, recorded on every rank by profile_recorder (its recorder thread runs in
    every rank's process, followers included), for the regime's comm accounting (arc/comm_accounting.py). `run()` takes
    the steps and returns how many; every driver calls this (the others only take the same steps)."""
    if COMM is None:
        return
    if not lead:
        run()
        return
    import profile_recorder
    k = COMM["k"]
    rec = profile_recorder.window(COMM["folder"], k, COMM["world"], lambda: {"steps": run()}, {"regime": name})
    COMM["windows"].append({"k": k, "regime": name, **{x: rec.get(x) for x in ("steps", "wall_s", "all_started",
                                                                                "all_stopped", "stalled")}})
    COMM["k"] += 1


def comm_results(lead: bool) -> dict | None:
    """After the windows: every rank writes its recordings; the comm accounting of each regime (lead only)."""
    if COMM is None or not lead or not COMM["windows"]:
        return None
    from pathlib import Path

    import comm_accounting as ca
    import comm_skew as cs
    import profile_recorder
    missing = profile_recorder.convert(COMM["folder"], COMM["k"], COMM["world"])
    out = {"missing": missing, "windows": COMM["windows"], "by_regime": {}}
    for w in COMM["windows"]:
        if w.get("stalled") or not (w.get("all_started") and w.get("all_stopped")):  # some rank's recording is missing
            out["by_regime"][w["regime"]] = {"error": "not every rank started and stopped this window: "
                                              f"stalled {sorted((w.get('stalled') or {}).keys())}", "wall_s": w.get("wall_s"),
                                              "all_stopped": w.get("all_stopped")}
            continue
        try:
            acc = ca.account(cs.load(Path(COMM["folder"]), w["k"]), float(w.get("steps") or 0))
        except Exception as ex:  # noqa: BLE001 - one window's accounting never costs the measurement
            acc = {"error": f"{type(ex).__name__}: {ex}"[:300]}
        out["by_regime"][w["regime"]] = {**acc, "wall_s": w.get("wall_s"), "all_stopped": w.get("all_stopped")}
    return out


def RECORD(regime: str):
    """The kernel tracer's recording pass around a regime's warm-up (infra/launcher/kernel_slots.py installs it: CUDA
    graphs off and the tracer keeping calls, so every recorded call is that op's real inputs at call time); otherwise
    nothing. The timed and profiled passes after it run as served."""
    import contextlib
    return contextlib.nullcontext()


RECORD_STEPS = 2  # eager decode steps the recording pass takes after warm-up (not timed)


def decode_regime(engine, SamplingParams, prompt_ids: list[int], batch: int, steps_timed: int = 60,
                  steps_prof: int = 20, profile: bool = True, lead: bool = True, prompts: list[list[int]] | None = None,
                  context_tokens: int | None = None) -> dict:
    """`batch` requests in steady decode: median wall per step (untraced), then a profiled window. `lead`: this
    driver submits the requests (rank 0); other drivers take the same steps with nothing of their own. `prompts`: each
    request's own prompt (else prompt_ids for all); `context_tokens` names the window's context (its regime)."""
    import torch

    # a step can give up to 1 + draft tokens per request; every request must still be decoding at the last profiled step
    # (it is cancelled after), or the window would time steps with nothing to do
    total = 8 * (8 + steps_timed + steps_prof + 64)
    leases = [engine.submit(list(prompts[i] if prompts else prompt_ids) + [100 + i], sampling_params=SamplingParams(
        max_output_tokens=total, temperature=0.0, stop_token_ids=[])) for i in range(batch)] if lead else []
    # run until every request is decoding (all prefills done): each step then yields one token per request
    warm = 0
    while engine.has_work() and warm < 400:
        ev = engine.step() or []
        warm += 1
        if agree(engine, lead and len(ev) >= batch and warm >= 6):
            break
    ctx = int(context_tokens or 4096)
    with RECORD(f"decode b{batch}" + (f" @{ctx // 1000}k" if ctx >= 1000 else "")):
        for _ in range(RECORD_STEPS):
            engine.step()
    torch.cuda.synchronize()
    walls, toks = [], 0
    for _ in range(steps_timed):
        t = time.perf_counter()
        ev = engine.step() or []
        walls.append((time.perf_counter() - t) * 1000)
        toks += len(ev)
    out = {"batch": batch, "wall_ms": round(statistics.median(walls), 4), "wall_ms_mean": round(sum(walls) / len(walls), 4),
           "tokens_per_step": round(toks / max(1, steps_timed), 2), "steps_timed": steps_timed,
           **({"context_tokens": int(context_tokens)} if context_tokens else {})}
    if profile and not lead:
        for _ in range(steps_prof):
            engine.step()
    elif profile:
        from torch.profiler import ProfilerActivity, profile as tprof

        torch.cuda.synchronize()
        with tprof(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(steps_prof):
                engine.step()
            torch.cuda.synchronize()
        kt = kernel_table(prof, steps_prof)
        out.update(kt)
        out["host_gap_ms"] = round(max(0.0, out["wall_ms"] - kt["gpu_busy_ms"]), 4)
        out["graph_kernels_visible"] = kt["distinct_kernels"] > 3

    def comm_steps() -> int:
        for _ in range(COMM_STEPS):
            engine.step()
        torch.cuda.synchronize()
        return COMM_STEPS
    ctx = int(context_tokens or 4096)  # named as the kernel loop names the regime (arc/kernel_loop.py regime_name)
    comm_window(f"decode b{batch}" + (f" @{ctx // 1000}k" if ctx >= 1000 else ""), comm_steps, lead)
    for lease in leases:
        engine.cancel(lease)
    drain(engine)
    return out


def prefill_regime(engine, SamplingParams, tokens: list[int], profile: bool = True, lead: bool = True) -> dict:
    from contextlib import nullcontext

    import torch

    from torch.profiler import ProfilerActivity, profile as tprof

    local(engine).clear_prefix_cache()
    # the first prompt of this size compiles its kernels: run one first, or the number is mostly that (2026-12-03: 1,806 ms
    # for one 2,048-token chunk, about 350 ms once it was warm)
    with RECORD(f"prefill {len(tokens)} tok"):
        lease = engine.submit([t + 3 for t in tokens], sampling_params=SamplingParams(max_output_tokens=1, temperature=0.0,
                                                                                     stop_token_ids=[])) if lead else None
        drain(engine)
    if lead:
        lease.take_result()
    local(engine).clear_prefix_cache()
    torch.cuda.synchronize()
    t = time.perf_counter()
    lease = engine.submit(tokens, sampling_params=SamplingParams(max_output_tokens=1, temperature=0.0,
                                                                 stop_token_ids=[])) if lead else None
    drain(engine)
    torch.cuda.synchronize()
    wall = (time.perf_counter() - t) * 1000
    if lead:
        lease.take_result()
    out = {"tokens": len(tokens), "wall_ms": round(wall, 3)}
    if profile:
        local(engine).clear_prefix_cache()
        with (tprof(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) if lead else nullcontext()) as prof:
            lease = engine.submit([t + 1 for t in tokens], sampling_params=SamplingParams(
                max_output_tokens=1, temperature=0.0, stop_token_ids=[])) if lead else None
            drain(engine)
            torch.cuda.synchronize()
        if not lead:
            return out
        lease.take_result()
        kt = kernel_table(prof, 1, top=40)
        out["gpu_busy_ms"] = kt["gpu_busy_ms"]
        out["kernels"] = kt["kernels"]
    return out


def mixed_regime(engine, SamplingParams, prompt_ids: list[int], reader: list[int], batch: int, steps_timed: int = 20,
                 lead: bool = True) -> dict:
    """`batch` requests in steady decode while one long prompt (`reader`, longer than `steps_timed` chunks) is read:
    every timed step is a mixed one, decode rows plus a prompt chunk, the scored loads' commonest step."""
    import torch

    total = 8 * (8 + steps_timed + 64)
    leases = [engine.submit(list(prompt_ids) + [100 + i], sampling_params=SamplingParams(
        max_output_tokens=total, temperature=0.0, stop_token_ids=[])) for i in range(batch)] if lead else []
    warm = 0
    while engine.has_work() and warm < 400:
        ev = engine.step() or []
        warm += 1
        if agree(engine, lead and len(ev) >= batch and warm >= 6):
            break
    torch.cuda.synchronize()
    long = engine.submit(reader, sampling_params=SamplingParams(max_output_tokens=1, temperature=0.0,
                                                               stop_token_ids=[])) if lead else None
    walls, toks = [], 0
    for _ in range(steps_timed):
        t = time.perf_counter()
        ev = engine.step() or []
        walls.append((time.perf_counter() - t) * 1000)
        toks += len(ev)
    for lease in leases + ([long] if long is not None else []):
        engine.cancel(lease)
    drain(engine)
    return {"batch": batch, "reading": len(reader), "wall_ms": round(statistics.median(walls), 4),
            "wall_ms_mean": round(sum(walls) / len(walls), 4), "tokens_per_step": round(toks / max(1, steps_timed), 2),
            "steps_timed": steps_timed}


def overhead_ab(engine, SamplingParams, prompt: list[int], prompts: list[list[int]], e: dict, spec: dict,
                lead: bool) -> dict:
    """The step recorder's cost (infra/launcher/step_recorder.py), in one engine: the same step shapes timed with the
    recorder off and on, in the order off, on, on, off per round (a drift in time weighs on both alike). Shapes: steady
    decode at each batch of spec["batches"], decode with a prompt being read at each batch of spec["mixed"], and one
    prompt chunk read from an empty cache. Per shape: every pass's median step wall (ms), off and on; the median of each;
    the difference; and the noise, the spread of the off passes."""
    import step_recorder

    rounds = int(spec.get("rounds", 2))
    batches = [min(int(b), int(e["max_batch"])) for b in spec.get("batches") or [1, 4, 8, 16, 32]]
    mixed = [min(int(b), int(e["max_batch"])) for b in spec.get("mixed") or [4, 16]]
    steps, mixed_steps, chunk = int(spec.get("steps", 60)), int(spec.get("mixed_steps", 20)), int(e["chunk"])
    pool = text_pool(prompts, (mixed_steps + 2) * chunk + 8 * rounds * len(mixed) * STRIDE)
    chunk_ids = pool[:chunk]
    passes: dict[str, dict[str, list]] = {}
    order: list[str] = []
    reads = 0

    def put(name: str, state: str, rec: dict) -> None:
        passes.setdefault(name, {"off": [], "on": [], "tokens_per_step": []})[state].append(rec.get("wall_ms"))
        passes[name]["tokens_per_step"].append(rec.get("tokens_per_step"))

    t0 = time.time()
    for r in range(rounds):
        for on in (False, True, True, False):
            state = "on" if on else "off"
            step_recorder.switch(on)
            order.append(state)
            for b in batches:
                put(f"decode_b{b}", state, decode_regime(engine, SamplingParams, prompt, b, steps_timed=steps,
                                                         profile=False, lead=lead))
            for b in mixed:
                start = reads * STRIDE  # each pass reads text it has not read before: no prefix-cache hit
                reads += 1
                put(f"mixed_b{b}", state, mixed_regime(engine, SamplingParams, prompt,
                                                       pool[start:start + (mixed_steps + 2) * chunk], b,
                                                       steps_timed=mixed_steps, lead=lead))
            put(f"prefill_{chunk}", state, prefill_regime(engine, SamplingParams, chunk_ids, profile=False, lead=lead))
            print(f"[worker] overhead_ab round {r} {state}: " + json.dumps({k: v[state][-1] for k, v in passes.items()}),
                  flush=True)
    step_recorder.switch(False)
    shapes = {}
    for name, v in passes.items():
        off, on = [x for x in v["off"] if x], [x for x in v["on"] if x]
        if not off or not on:
            shapes[name] = {"off": v["off"], "on": v["on"], "error": "a pass has no time"}
            continue
        mo, mn = statistics.median(off), statistics.median(on)
        shapes[name] = {"off_ms": off, "on_ms": on, "off_median_ms": round(mo, 4), "on_median_ms": round(mn, 4),
                        "diff_ms": round(mn - mo, 4), "diff_pct": round(100 * (mn - mo) / mo, 3),
                        "noise_pct": round(100 * (max(off) - min(off)) / mo, 3),
                        "tokens_per_step": statistics.median([x for x in v["tokens_per_step"] if x is not None] or [0])}
    rec = step_recorder.REC.drained() if step_recorder.REC is not None else None
    return {"shapes": shapes, "order": order, "rounds": rounds, "seconds": round(time.time() - t0, 1),
            "recorder": rec, "method": overhead_ab.__doc__.split("\n\n")[0] if overhead_ab.__doc__ else None}


def text_pool(prompts: list[list[int]], need: int) -> list[int]:
    """`need` tokens of real text: the eval prompts one after another (repeated when short), so a long prompt routes its
    tokens to experts as text does; one short prompt repeated would send every chunk to the same few experts."""
    flat = [t for ids in prompts for t in ids] or [1]
    return (flat * (need // len(flat) + 1))[:need]


STRIDE = 7_919  # tokens between two requests' starts in the text pool: each history its own (no shared prefix)


def histories(pool: list[int], users: int, context: int) -> list[list[int]]:
    """`users` histories of `context` tokens of real text, request i starting i x STRIDE into the pool (cycled), so no
    two share a prefix (the prefix cache would hand one request another's state) and a window of fewer users at the
    same context reuses the first ones, already read."""
    n = len(pool)
    return [[pool[(i * STRIDE + j) % n] for j in range(context)] for i in range(users)]


def read_histories(engine, SamplingParams, prompts: list[list[int]], lead: bool = True) -> None:
    """Each prompt read once, one after another, and left in the prefix cache: the decode window's requests then
    compute only their last tokens, and every one of them decodes from its first steps."""
    for ids in prompts:
        if lead:
            engine.submit(ids, sampling_params=SamplingParams(max_output_tokens=1, temperature=0.0, stop_token_ids=[]))
        drain(engine)


def read_history(engine, SamplingParams, pool: list[int], depth: int, lead: bool = True) -> None:
    """The history of a prompt chunk at depth: the first `depth` tokens of `pool` read once and left in the prefix cache.
    Outside the measured window, so the window holds only chunks read at this depth."""
    local(engine).clear_prefix_cache()
    if lead:
        engine.submit(pool[:depth], sampling_params=SamplingParams(max_output_tokens=1, temperature=0.0, stop_token_ids=[]))
    drain(engine)


PREFILL_TIMED = 3  # timed chunks per depth window; the median is reported (wall_ms_each keeps all)


def prefill_at_depth(engine, SamplingParams, pool: list[int], depth: int, chunk: int, profile: bool = True,
                     lead: bool = True) -> dict:
    """One prompt chunk read at depth (stage v2's P scenarios), after read_history: the history plus `chunk` new tokens is
    read once (kernels compiled for its shapes), timed PREFILL_TIMED times with other new tokens (the median is the
    number: one timed chunk swung 10% between two measurements of the same engine, run 143750's P1 and P2, as the ranks'
    all-to-all waits moved), and once more under the profiler, so each request computes only its last chunk, against
    `depth` tokens of history. `pool`: real text, at least depth + (PREFILL_TIMED + 2) x chunk tokens. The engine's own
    count of tokens restored from its prefix cache says whether only the chunk was read; a window that computed more is
    an error, never a number."""
    from contextlib import nullcontext

    import torch

    from torch.profiler import ProfilerActivity, profile as tprof

    if len(pool) < depth + (PREFILL_TIMED + 2) * chunk:
        raise ValueError(f"the text pool has {len(pool)} tokens; depth {depth} needs {depth + (PREFILL_TIMED + 2) * chunk}")
    base = pool[:depth]
    name = f"prefill {chunk} tok" + (f" @{depth // 1000}k" if depth >= 1000 else "")

    def run(k: int) -> int | None:
        """Read the history plus the k-th new chunk; the prompt tokens this request computed (None off the lead)."""
        ids = base + pool[depth + k * chunk: depth + (k + 1) * chunk]
        lease = engine.submit(ids, sampling_params=SamplingParams(max_output_tokens=1, temperature=0.0,
                                                                  stop_token_ids=[])) if lead else None
        drain(engine)
        if not lead:
            return None
        lease.take_result()
        cached = getattr(lease, "cached_tokens", None)
        return None if cached is None else len(ids) - int(cached)

    with RECORD(name):  # one chunk at this depth first: kernels compiled for its shapes (and the tracer's recording pass)
        run(0)
    walls, computed = [], None
    for k in range(1, PREFILL_TIMED + 1):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        c = run(k)
        torch.cuda.synchronize()
        walls.append((time.perf_counter() - t0) * 1000)
        computed = c if computed is None or (c is not None and c > computed) else computed
    wall = sorted(walls)[len(walls) // 2]
    out = {"prefill": True, "tokens": chunk, "depth": depth, "name": name, "wall_ms": round(wall, 3),
           "wall_ms_each": [round(w, 3) for w in walls], "computed_tokens": computed}
    if profile:
        with (tprof(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) if lead else nullcontext()) as prof:
            computed_p = run(PREFILL_TIMED + 1)
            torch.cuda.synchronize()
        if lead:
            kt = kernel_table(prof, 1, top=40)
            out.update(gpu_busy_ms=kt["gpu_busy_ms"], kernels=kt["kernels"], computed_tokens_profiled=computed_p,
                       host_gap_ms=round(max(0.0, wall - kt["gpu_busy_ms"]), 4))
    if COMM is not None and len(pool) >= depth + (PREFILL_TIMED + 3) * chunk:  # one more chunk, every rank recorded

        def comm_chunk() -> int:
            run(PREFILL_TIMED + 2)
            torch.cuda.synchronize()
            return 1  # per chunk: the window is one chunk's read (its prefill and its one sampled token)
        comm_window(name, comm_chunk, lead)
    worst = max((c for c in (computed, out.get("computed_tokens_profiled")) if c is not None), default=None)
    if lead and worst is not None and worst > chunk + 256:  # one block of alignment at most
        out["error"] = (f"the prefix cache did not hold the {depth}-token history: a timed request computed {worst} "
                        f"prompt tokens, not {chunk}")
    return out


_CRASH_FILES: dict = {}


def _crash_log(folder: str, rank: int, stage: str) -> None:
    """The profile phase's own trail per rank: the last stage it reached, in crash_rank<r>.txt in the job's folder. A crash's
    Python stacks go to the worker log (trace_crashes); this file says where in the profile phase the rank was."""
    try:
        os.makedirs(folder, exist_ok=True)
        if rank not in _CRASH_FILES:
            _CRASH_FILES[rank] = open(os.path.join(folder, f"crash_rank{rank}.txt"), "a", buffering=1)
        _CRASH_FILES[rank].write(f"{time.strftime('%H:%M:%S')} {stage}\n")
    except OSError:
        pass


def run_rank(rank: int, port: int | None, cfg: dict) -> None:
    """One rank of the engine: on one GPU the whole job; on more, rank 0 leads the passes and writes the results."""
    lead = rank == 0
    st = cfg["status"] if lead else None
    res_path = cfg["result"]
    result: dict = {}
    t0 = time.time()

    def save() -> None:
        if lead:
            json.dump(result, open(res_path, "w"), default=str)
    trace_crashes()
    watch = LoadWatch(os.path.dirname(cfg["status"]) or ".", rank)
    if cfg.get("profile_phase"):
        _crash_log(cfg["profile_phase"]["folder"], rank, "rank started")
    capture = os.path.join(os.path.dirname(cfg["status"]) or ".", "capture") if cfg.get("capture") else None
    if capture:
        import step_recorder
    if capture and cfg["capture"] in ("full", "engine"):  # the engine's own request and step records, switched on
        os.environ.update(step_recorder.capture_env(capture, rank))  # before it starts (infra/launcher/step_recorder.py)
    try:
        status(st, state="loading")
        watch.stage("importing")
        import numpy as np
        import torch

        sys.path.insert(0, cfg["lib"])
        import evals as evals_mod
        import fidelity
        import gsm8k
        from deploy.models import create_recipe, create_runner, get_model, prepare_runtime
        from resin import Engine, SamplingParams, SchedulerConfig
        from resin.server import HttpServer
        from tokenizers import Tokenizer

        e = cfg["engine"]
        mode = os.environ.get("ARC_ROUTER_MODE", "default")
        if mode in ("fp32", "bf16_topk"):  # routing probe: router precision / tie-breaking, before graph capture
            import torch as _t
            import resin_models_cuda.gpt_oss.cuda as _gm

            if mode == "fp32":
                def _rl(router, hidden):
                    b = router.bias.float() if router.bias is not None else None
                    return _t.nn.functional.linear(hidden.float(), router.weight.float(), b)
                _gm._router_logits = _rl

            def _rt(router, logits):
                v, i = _t.topk(logits, router.top_k, dim=-1, sorted=True)
                return i.to(_t.int32), _t.softmax(v.float(), dim=-1).to(_t.bfloat16).to(_t.float32)
            _gm._route = _rt
            print(f"[worker] routing probe: {mode}", flush=True)
        import kernel_slots  # the kernel loop's kernels and its tracer, when the source tree has them
        kernel_slots.hook(cfg, result, globals(), lead=lead)
        spec = get_model(cfg["model"])
        torch.cuda.set_device(rank)
        torch.set_num_threads(4)
        prepare_runtime(spec)
        topo = topology(cfg)
        groups = None
        watch.stage("joining the other GPUs")
        if topo["world_size"] > 1:
            from datetime import timedelta

            import torch.distributed as dist
            from resin import Parallelism
            from resin.backend.topology import ParallelGroups

            dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank,
                                    world_size=topo["world_size"], device_id=torch.device("cuda", rank),
                                    timeout=timedelta(minutes=60))
            # fidelity scores long rows while other drivers wait in a vote: an hour, not Resin's 10-minute default
            watch.stage("making the GPU groups")
            groups = ParallelGroups.create(Parallelism(**topo), timeout=timedelta(minutes=60))
        watch.stage("loading the model")
        runner = create_runner(spec, cfg["checkpoint"], device=f"cuda:{rank}", groups=groups,
                               context_length=e["context"] + (spec.family == "gpt_oss"),
                               max_batch_size=e["max_batch"], prefill_chunk_size=e["chunk"],
                               draft_tokens=e.get("draft_tokens", 0), gpu_memory_utilization=e["gmu"],
                               **numerics_options(e),
                               **({"runner_options": e["runner_options"]} if e.get("runner_options") else {}))
        load_s = time.time() - t0
        if capture and cfg.get("capture") in ("full", "switch"):  # every step at the runner's boundary, on every rank,
            step_recorder.start(capture, rank, runner)               # before the engine binds the runner
            step_recorder.switch(cfg["capture"] == "full")  # "switch": attached, off until overhead_ab turns it on
        tap = None
        if cfg.get("tap") and lead:  # diagnostic pass only: inference-observe's step tap + GPU expert counting
            from io_taps.resin_tap import ResinTap
            tap = ResinTap(metrics_url=f"http://127.0.0.1:{cfg['port']}/metrics")
            tap.attach(runner, moe=bool(cfg.get("moe", True)))  # before graph capture, before the Engine binds
        if cfg.get("route_counts") and lead:  # stage v2: routed-expert counts per regime, before graph capture
            import route_counts
            route_counts.attach(runner)
        status(st, state="capturing", load_s=round(load_s, 1))
        t1 = time.time()
        watch.stage("capturing graphs")
        runner.capture_cuda_graphs()
        watch.done()
        capture_s = time.time() - t1
        if groups is not None:
            from resin.backend.distributed import DistributedEngine, DistributedWorker

            worker = DistributedWorker(runner, groups)
            if not groups.is_driver:  # this rank follows its replica's driver until the engine closes
                if cfg.get("comm_windows") and not cfg.get("profile_phase"):  # the comm windows record every GPU
                    import profile_recorder
                    profile_recorder.start(cfg["comm_windows"]["folder"], rank, None, runner, 0)
                if cfg.get("profile_phase"):  # the profile phase records every GPU, followers included
                    _crash_log(cfg["profile_phase"]["folder"], rank, "follower: recorder starting")
                    import profile_recorder
                    profile_recorder.start(cfg["profile_phase"]["folder"], rank, cfg["profile_phase"].get("tool"), runner,
                                           float(cfg["profile_phase"].get("host_hz") or 0))
                worker.serve()
                os._exit(0)
        recipe = create_recipe(spec, cfg["checkpoint"], runner=runner)
        batch_tokens = getattr(runner.runner_config, "max_batch_tokens", e["chunk"])
        options = dict(max_running_requests=e["max_batch"], context_length=e["context"],
                       prefix_cache=e.get("prefix_cache", True), enable_overlap=e.get("enable_overlap", True),
                       max_top_logprobs=max(32, int(cfg.get("k", 20))),
                       scheduler_config=SchedulerConfig(**{"max_batch_tokens": batch_tokens, "prefill_chunk_size": e["chunk"],
                                                           **(e.get("scheduler") or {})}))
        if e.get("checkpoint_interval"):
            options["prefix_cache_checkpoint_interval"] = int(e["checkpoint_interval"])
        options.update(host_tier(e))
        tier_report = _Stopped()
        if options.get("prefix_cache_storage") is not None:  # its bytes, for the load's live snapshots
            tier_report = report_host_tier(options["prefix_cache_storage"],
                                           os.path.join(os.path.dirname(cfg["status"]) or ".", f"host_tier.rank{rank}.json"))
        if e.get("decode_turns") and groups is not None:
            from resin.backend.decode_turns import DecodeTurns
            options["decode_turns"] = DecodeTurns(int(e["decode_turns"][0]), bool(e["decode_turns"][1]))
        engine = Engine(runner, **options) if groups is None else DistributedEngine(worker, **options)
        globals()["RUNNER"] = runner  # the kernel tracer's recording pass turns its CUDA graphs off (kernel_slots)
        if e.get("decode_turns") and groups is None:  # one GPU: the same turn rule, applied by a driver (no replica vote)
            from resin import BatchPhase
            from resin.backend.decode_turns import DecodeTurns, EngineTurns
            engine = EngineTurns(engine, DecodeTurns(int(e["decode_turns"][0]), bool(e["decode_turns"][1])),
                                 prefill=BatchPhase.PREFILL, decode=BatchPhase.DECODE)
        tok = _load_worker_tokenizer(cfg["checkpoint"], recipe, Tokenizer)
        devices = [torch.cuda.get_device_name(r) for r in range(topo["world_size"])]
        gpu = devices[rank]
        ran = deployment(groups.topology if groups is not None else topo, devices, e)
        result.update(runner=f"resin {spec.family} ({type(runner).__mro__[1].__name__})", device=gpu,
                      load_s=round(load_s, 1), capture_s=round(capture_s, 1), max_batch_tokens=batch_tokens,
                      cache=str(getattr(runner, "cache_capacity_plan", ""))[:400], numerics=numerics(runner), deployment=ran, tp=ran["attn_tp"],
                      fp8_weights=getattr(runner, "fp8_weights", None))
        try:
            result["read_back"] = read_back(engine, runner, cfg.get("flags"))
        except Exception as ex:  # noqa: BLE001 - an engine that lacks a field: said, never guessed
            result["read_back"] = {"error": f"{type(ex).__name__}: {ex}"[:300]}
        # warm up through the real path
        drain(engine)
        lease = engine.submit(tok.encode("Count from 1 to 50.").ids, sampling_params=SamplingParams(
            max_output_tokens=32, temperature=0.0, stop_token_ids=[])) if lead else None
        drain(engine)
        if lead:
            lease.take_result()
        result["ready_s"] = round(time.time() - t0, 1)
        if cfg.get("overhead_ab"):  # the step recorder's cost: the same step shapes with it off and on, then the end
            status(st, state="profiling", ready_s=result["ready_s"])
            save()
            g = cfg.get("gsm8k") or {}
            prompt = (g.get("prompt_ids") or [tok.encode("Write a long story about a lighthouse keeper.").ids])[0]
            result["overhead_ab"] = overhead_ab(engine, SamplingParams, prompt, g.get("prompt_ids") or [prompt], e,
                                                cfg["overhead_ab"], lead)
            save()
            engine.close()
            status(st, state="done", ready_s=result["ready_s"])
            return
        if cfg.get("profile_phase"):  # the profile phase (docs/profile_phase.md): its scenarios, then the engine closes
            import profile_recorder
            import profile_worker
            pp = cfg["profile_phase"]
            _crash_log(pp["folder"], rank, "driver: recorder starting")
            profile_recorder.start(pp["folder"], rank, pp.get("tool"), runner, float(pp.get("host_hz") or 0))
            _crash_log(pp["folder"], rank, "driver: recorder started; scenarios starting")
            status(st, state="profiling", ready_s=result["ready_s"])
            save()  # the deployment and settings, before any window: under nsys the engine ends when its capture does
            recs = profile_worker.run(engine, SamplingParams, tok, pp["scenarios"], pp["folder"], topo["world_size"], lead,
                                      agree, local, int(pp.get("steps", 40)),
                                      float(pp.get("limit_s", 300)),
                                      groups.drivers.local_rank if groups is not None else 0, int(topo.get("attn_dp") or 1),
                                      0 if pp.get("tool") else int(pp.get("site_steps", 3)),  # sites need the torch profiler
                                      pp.get("prompt_file"))
            if lead:
                # every recorded window, a variant's warm-up step's included (profile_worker: warm_windows): the
                # recordings are numbered across all of them, and convert writes only the first `windows`
                windows = sum(len(r.get("windows") or []) + len(r.get("warm_windows") or []) + bool(r.get("sites_window"))
                              for r in recs)
                result["profile_phase"] = {"records": recs, "windows": windows,
                                           "not_converted": profile_recorder.convert(pp["folder"], windows, topo["world_size"])}
                save()
            engine.close()
            status(st, state="done", ready_s=result["ready_s"])
            return
        if tap is not None:
            tap.hello(model=spec.repo_id, runner=runner, config={
                "engine_template": "resin (arc launcher, diagnostic pass)", "device": gpu,
                "max_running_requests": e["max_batch"], "context_length": e["context"],
                "prefill_chunk_size": e["chunk"], "max_batch_tokens": batch_tokens, "gpu_memory_utilization": e["gmu"],
                "prefix_caching": e.get("prefix_cache", True), "overlap_schedule": e.get("enable_overlap", True),
                "tp": ran["attn_tp"], "attention_dp": ran["attn_dp"], "expert_parallel": ran["ep"],
                "cuda_graph_decode": "full", "spec_method": None, "load_s": round(load_s, 1),
                "capture_s": round(capture_s, 1)})
            tap.start()
        # the diagnostic pass; or ("passes" false) an engine measured elsewhere in this job that only serves its loads:
        # a copy other than copy 0, and every worker of a restart
        if cfg.get("tap") or not cfg.get("passes", True):
            force_acceptance(runner, e, result)
            save()
            tier_watch = watch_host_tier(options, result, save)
            status(st, state="serving", ready_s=result["ready_s"])
            what = "diagnostic engine (tap on)" if cfg.get("tap") else "engine that only serves"
            print(f"[worker] {what} on :{cfg['port']}", flush=True)
            try:
                http_server(HttpServer, engine, IgnoreEosRecipe(recipe, tok), spec.repo_id, e).serve(host="127.0.0.1",
                                                                                                    port=cfg["port"])
            finally:
                tier_watch.stop()
                tier_report.stop()
            return
        if cfg.get("serve_only"):  # a release (infra/launcher/serve_app.py): the measured engine, served as is
            force_acceptance(runner, e, result, release=True)
            save()
            tier_watch = watch_host_tier(options, result, save)
            status(st, state="serving", ready_s=result["ready_s"])
            host = cfg.get("host", "127.0.0.1")
            print(f"[worker] release serving on {host}:{cfg['port']} ({gpu}); the model's own recipe, so "
                  "generation stops at end of sequence", flush=True)
            try:
                http_server(HttpServer, engine, recipe, spec.repo_id, e).serve(host=host, port=cfg["port"])
            finally:
                tier_watch.stop()
                tier_report.stop()
            return
        status(st, state="fidelity", ready_s=result["ready_s"])

        # 1. fidelity on identical ids
        od = cfg.get("oracle_dir")
        if od and os.path.exists(f"{od}/oracle.json"):
            meta = json.load(open(f"{od}/oracle.json"))
            k = int(meta.get("k", 20))
            pairs = []
            tf = time.time()
            for row in meta["rows"]:
                ref = dict(np.load(f"{od}/oracle/row{row['index']}.npz"))
                tokens = ref["tokens"].tolist()
                targets = [[]] + [[int(x) for x in r if x >= 0] for r in ref["ids"][1:]]
                lease = engine.submit(tokens, sampling_params=SamplingParams(
                    max_output_tokens=0, prompt_logprobs=True, prompt_top_logprobs=k, temperature=0.0),
                    prompt_target_logprobs=targets) if lead else None
                drain(engine)
                if not lead:
                    continue
                scores = lease.prompt_logprobs or []
                n = len(tokens)
                actual = np.full(n, np.nan, dtype=np.float32)
                top_ids = np.full((n, k), -1, dtype=np.int32)
                tgt = np.full((n, k), -np.inf, dtype=np.float32)
                for t, sc in enumerate(scores):
                    if sc is None:
                        continue
                    actual[t] = sc.logprob
                    for j, (tid, lp) in enumerate(sc.top_logprobs[:k]):
                        top_ids[t, j] = tid
                    tmap = dict(sc.target_logprobs)
                    for j, tid in enumerate(ref["ids"][t]):
                        if tid >= 0 and int(tid) in tmap:
                            tgt[t, j] = tmap[int(tid)]
                pairs.append((ref, {"actual": actual, "top_ids": top_ids, "tgt_lps": tgt}))
                if cfg.get("fidelity_dir"):  # per-row scores, so a mismatch can be traced to positions and tokens
                    os.makedirs(cfg["fidelity_dir"], exist_ok=True)
                    top_lps = np.full((n, k), -np.inf, dtype=np.float32)
                    for t, sc in enumerate(scores):
                        if sc is not None:
                            for j, (tid, lp) in enumerate(sc.top_logprobs[:k]):
                                top_lps[t, j] = lp
                    np.savez_compressed(f"{cfg['fidelity_dir']}/row{row['index']}.npz", actual=actual, top_ids=top_ids,
                                        top_lps=top_lps, tgt_lps=tgt)
                print(f"[worker] fidelity {row['id']}: {n} tokens", flush=True)
        if lead and od and os.path.exists(f"{od}/oracle.json"):
            fid = fidelity.summarize(pairs, float(cfg["threshold"]))
            fid["by_class"] = fidelity.by_class(pairs, meta.get("base_vocab"), [r["id"] for r in meta["rows"]][:len(pairs)])
            fid["practical"] = fidelity.practical(pairs, [r["id"] for r in meta["rows"]][:len(pairs)])
            fid["router_mode"] = os.environ.get("ARC_ROUTER_MODE", "default")
            fid["seconds"] = round(time.time() - tf, 1)
            fid["k"] = k
            result["fidelity"] = fid
            print(f"[worker] fidelity: {json.dumps({kk: fid.get(kk) for kk in ('mean_abs_dlogprob', 'top1_agree', 'kl_k3_mean', 'kl_topk_mean', 'pass')})}", flush=True)
        elif lead:
            result["fidelity"] = {"error": "no oracle given", "pass": False}
        status(st, state="accuracy", ready_s=result["ready_s"])

        # 2. accuracy: the reference's GSM8K prompt ids, greedy
        g = cfg.get("gsm8k") or {}
        if g.get("prompt_ids"):
            ta = time.time()
            leases = [engine.submit(ids, sampling_params=SamplingParams(
                max_output_tokens=int(g.get("max_tokens", 2048)), temperature=0.0,
                stop_token_ids=list(recipe.stop_token_ids))) for ids in g["prompt_ids"]] if lead else []
            drain(engine)
        if lead and g.get("prompt_ids"):
            outs = [lease.take_result() for lease in leases]
            texts = [tok.decode(o, skip_special_tokens=False) for o in outs]
            acc = gsm8k.score(g["golds"], texts)
            ref_ok = g.get("ref_correct") or []
            if ref_ok:
                acc["agree_with_ref"] = round(sum(a == b for a, b in zip(acc["correct"], ref_ok)) / len(ref_ok), 4)
            if not g.get("paired"):
                acc.pop("correct", None)
            acc["seconds"] = round(time.time() - ta, 1)
            acc["truncated"] = sum(len(o) >= int(g.get("max_tokens", 2048)) for o in outs)
            # the greedy token ids of every answer, in prompt order: two runs with the same digest decoded the same bits
            digest = hashlib.sha256()
            for o in outs:
                digest.update(json.dumps([int(x) for x in o]).encode() + b"\n")
            acc["outputs_sha256"] = digest.hexdigest()
            acc["output_tokens"] = sum(len(o) for o in outs)
            result["accuracy"] = acc
            print(f"[worker] gsm8k {acc['acc']} on {acc['n']}", flush=True)
        if g.get("accuracy_only"):
            save()
            tier_report.stop()
            engine.close()
            status(st, state="done", ready_s=result["ready_s"])
            return
        # the other evals (infra/launcher/evals.py): the reference's prompt ids, greedy, scored row by row
        for es in (cfg.get("evals") or {}).get("sets") or []:
            ta = time.time()
            leases = [engine.submit(ids, sampling_params=SamplingParams(
                max_output_tokens=int(r.get("max_tokens", 512)), temperature=0.0,
                stop_token_ids=list(recipe.stop_token_ids))) for ids, r in zip(es["prompt_ids"], es["rows"])] if lead else []
            drain(engine)
            if not lead:
                continue
            texts = [tok.decode(lease.take_result(), skip_special_tokens=False) for lease in leases]
            sc = evals_mod.score(es["name"], es["rows"], texts)
            sc["seconds"] = round(time.time() - ta, 1)
            result.setdefault("evals", []).append(sc)
            print(f"[worker] eval {es['name']} {sc['acc']} on {sc['n']}", flush=True)
        status(st, state="profiling", ready_s=result["ready_s"])

        # 3. time accounting
        global COMM
        if cfg.get("comm_windows") and topo["world_size"] > 1:  # every rank recorded in each regime's comm window
            import profile_recorder
            os.makedirs(cfg["comm_windows"]["folder"], exist_ok=True)
            profile_recorder.start(cfg["comm_windows"]["folder"], rank, None, runner, 0)
            COMM = {"folder": cfg["comm_windows"]["folder"], "world": topo["world_size"], "k": 0, "windows": []}
        routes = {} if cfg.get("route_counts") and lead else None
        if routes is not None:
            import route_counts
            route_counts.snapshot("before the regimes")  # capture, warm-up and the accuracy pass: not counted

        def count(name: str) -> None:
            if routes is not None:
                snap = route_counts.snapshot(name)
                if snap is not None and not name.startswith("("):
                    routes[name] = snap
        prompt = (g.get("prompt_ids") or [tok.encode("Write a long story about a lighthouse keeper.").ids])[0]
        want = int(cfg.get("step_prompt_tokens") or 0)  # stage v2: the v1 scenario's prompt length (D1: 512 tokens)
        step_prompt = (prompt * (want // max(1, len(prompt)) + 1))[:want] if want else prompt
        regimes = []
        shapes = [(min(int(u), int(e["max_batch"])), int(c)) for u, c in cfg.get("step_decode") or []]
        if shapes:  # stage v2: the served traffic's own shapes, each request with its own history (read first)
            depths = [int(d) for d in cfg.get("step_prefill_depths") or []]
            need = max([c + STRIDE * u for u, c in shapes] + [max(depths, default=0) + (PREFILL_TIMED + 3) * int(e["chunk"])])
            tpool = text_pool(g.get("prompt_ids") or [prompt], min(need, 4_000_000))
        for u, c in shapes:
            try:
                hist = histories(tpool, u, c)
                read_histories(engine, SamplingParams, hist, lead=lead)
                count("(history reads)")
                regimes.append(decode_regime(engine, SamplingParams, hist[0], u, profile=cfg.get("profile", True),
                                             lead=lead, prompts=hist, context_tokens=c))
                count(f"decode b{u}" + (f" @{c // 1000}k" if c >= 1000 else ""))
                print(f"[worker] decode b{u} @{c // 1000}k: {json.dumps({kk: regimes[-1].get(kk) for kk in ('wall_ms', 'gpu_busy_ms', 'host_gap_ms', 'tokens_per_step', 'distinct_kernels')})}", flush=True)
            except Exception as ex:  # noqa: BLE001
                regimes.append({"batch": u, "context_tokens": c, "error": f"{type(ex).__name__}: {ex}"[:400]})
        batches = [] if shapes else cfg.get("step_batches") or [1, int(cfg.get("top_batch", 1))]  # stage v2 names them (D1, D3)
        for b in sorted({min(int(x), int(e["max_batch"])) for x in batches}):
            try:
                # named by its context when the stage names one, as stage v1's records name the same scenario: the
                # tracer's window gets the same name (kernel_slots.hook), or its sites would miss the loop's regime
                regimes.append(decode_regime(engine, SamplingParams, step_prompt, b, profile=cfg.get("profile", True),
                                             lead=lead, **({"context_tokens": len(step_prompt)} if want else {})))
                print(f"[worker] decode b{b}: {json.dumps({kk: regimes[-1].get(kk) for kk in ('wall_ms', 'gpu_busy_ms', 'host_gap_ms', 'tokens_per_step', 'distinct_kernels')})}", flush=True)
            except Exception as ex:  # noqa: BLE001
                regimes.append({"batch": b, "error": f"{type(ex).__name__}: {ex}"[:400]})
        depths = [int(d) for d in cfg.get("step_prefill_depths") or []]
        pool = text_pool(g.get("prompt_ids") or [prompt], max(depths) + (PREFILL_TIMED + 3) * int(e["chunk"])) if depths else []
        # stage v2 reads its shallow chunk from the same real text as the deep ones (one short prompt repeated sends
        # every token of the chunk to the same few experts)
        chunk_ids = pool[: e["chunk"]] if pool else (prompt * (e["chunk"] // max(1, len(prompt)) + 1))[: e["chunk"]]
        try:
            pre = prefill_regime(engine, SamplingParams, chunk_ids, profile=cfg.get("profile", True), lead=lead)
        except Exception as ex:  # noqa: BLE001
            pre = {"error": f"{type(ex).__name__}: {ex}"[:400]}
        deep = []  # stage v2: one prompt chunk read at each named depth (prompt reading on long agentic prompts)
        for d in depths:
            try:
                read_history(engine, SamplingParams, pool, d, lead=lead)
                count("(history reads)")
                deep.append(prefill_at_depth(engine, SamplingParams, pool, d, int(e["chunk"]),
                                             profile=cfg.get("profile", True), lead=lead))
                count(deep[-1].get("name") or f"prefill @{d // 1000}k")
                print(f"[worker] {deep[-1]['name']}: {deep[-1].get('wall_ms')} ms, computed "
                      f"{deep[-1].get('computed_tokens')} tokens{'; ' + deep[-1]['error'] if deep[-1].get('error') else ''}",
                      flush=True)
            except Exception as ex:  # noqa: BLE001
                deep.append({"prefill": True, "depth": int(d), "error": f"{type(ex).__name__}: {ex}"[:400]})
        b1 = next((r for r in regimes if r.get("batch") == 1 and r.get("wall_ms")), None)
        try:
            comm = comm_results(lead)
        except Exception as ex:  # noqa: BLE001 - the comm accounting never costs the measurement
            comm = {"error": f"{type(ex).__name__}: {ex}"[:400]}
        result["step"] = {
            **({"comm": comm} if comm else {}),
            **({"route_counts": {"by_regime": routes, "attached": route_counts.INFO,
                                 "rows": "rank 0: every decode row; its own share of each prompt chunk"}}
               if routes is not None else {}),
            "regimes": regimes, "prefill": pre, "prefills": [x for x in deep if x.get("wall_ms") and not x.get("error")],
            "prefill_errors": [x for x in deep if x.get("error")],
            "c1_itl_p50_ms": b1["wall_ms"] if b1 else None,
            "c1_tok_s": round(1000.0 / b1["wall_ms"], 1) if b1 and b1["wall_ms"] else None,
            "method": ("decode: median wall per engine.step() over 60 untraced steps in steady decode (CUDA-graph "
                       "replay, overlap scheduling as served); kernels: torch profiler (CUPTI) over 20 more steps, "
                       "kernel nodes inside graph replays are reported individually; host_gap = wall - GPU busy "
                       "(kernels on overlapping streams can make busy exceed wall). c1 ITL = batch-1 step wall."),
        }
        local(engine).clear_prefix_cache()
        force_acceptance(runner, e, result)
        save()

        # 4. serve
        tier_watch = watch_host_tier(options, result, save)
        status(st, state="serving", ready_s=result["ready_s"])
        print(f"[worker] serving on :{cfg['port']} ({gpu})", flush=True)
        try:
            http_server(HttpServer, engine, IgnoreEosRecipe(recipe, tok), spec.repo_id, e).serve(host="127.0.0.1",
                                                                                                port=cfg["port"])
        finally:
            tier_watch.stop()
            tier_report.stop()
    except BaseException as ex:  # noqa: BLE001
        result["error"] = f"{type(ex).__name__}: {ex}"[:2000]
        result["traceback"] = traceback.format_exc()[-6000:]
        save()
        status(st, state="error", error=result["error"])
        raise


def launch(cfg: dict, world: int) -> None:
    """One process per GPU (resin.process.spawn, as deploy/modal_serve.py and infra/h200 start theirs), watched here:
    a rank that fails stops its peers and ends the job with its traceback, so no rank waits on it in a collective."""
    import socket

    import resin.process

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = resin.process.spawn(run_rank, args=(port, cfg), devices=[f"cuda:{r}" for r in range(world)], join=False)
    try:
        while not ctx.join(timeout=5):
            pass
    except resin.process.ProcessError as ex:
        try:
            result = json.load(open(cfg["result"]))
        except (OSError, ValueError):
            result = {}
        result.setdefault("error", f"rank {ex.rank} exited with code {ex.exitcode}")
        result.setdefault("traceback", (ex.worker_traceback or "")[-6000:])
        json.dump(result, open(cfg["result"], "w"), default=str)
        status(cfg["status"], state="error", error=result["error"])
        raise
    finally:
        ctx.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = json.load(open(ap.parse_args().config))
    world = topology(cfg)["world_size"]
    if world == 1:
        run_rank(0, None, cfg)
    else:
        sys.path.insert(0, cfg["lib"])
        launch(cfg, world)


if __name__ == "__main__":
    main()

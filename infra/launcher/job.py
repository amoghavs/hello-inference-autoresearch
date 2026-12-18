"""One Modal job of a launcher run. Called by arc.orchestrator (which holds the GPU lease around GPU jobs).

  python3 -m infra.launcher.job <fetch|reference|agentx|resin|check> \
      --run <rid> --params <params.json> --out <result.json>

Exit 0 with the result JSON in --out; on failure {"error": ...} (+ a log tail) and exit 1. Progress goes to stdout.
The Modal app is arc.spec.app_name(rid, job), so `modal billing report` attributes spend to the run. GPU type and
count come from params.spec.hardware; the function timeout is params.timeout_s. Files the orchestrator needs land under
runs/<rid>/artifacts/<job>/ and are named in the result by paths relative to the repo root.

Every job's app runs detached (infra/launcher/detached.py): a driver that is killed, or whose parent dies, loses
nothing; the container keeps its outputs on the arc-results volume (infra/launcher/outbox.py), and the same command
with --attach collects the call in the job's record. SIGINT or SIGTERM is a stop: the app is stopped by its id.
SIGHUP (a closed terminal) is not.

params by job:
  hwprobe    {spec, timeout_s, quick?}   (the bring-up probe on the run's GPUs: infra/hwprobe.py)
  fetch      {spec}
  reference  {spec, timeout_s, k?, max_prompt_tokens?, gsm_max_tokens?}
  agentx     {spec, conc:[...], duration_s, timeout_s, reliability?}
  resin      {spec, oracle_file, ref_accuracy, conc:[...], duration_s, timeout_s, resin_src, profile?,
              diagnostic?, diag_s?, layout?, reliability?, engine_config?, engine_env?, search?}
              (resin_src/arc_engine.json overrides the engine config, and engine_config and engine_env override that;
              layout: the layout the orchestrator saved when the engine phase started, which the job runs exactly or
              refuses before any app; search: a short config-search point)
  reliability: the run's spec.reliability and the load allowance (allowance_s), for infra/launcher/loadgen.py
  check      {spec, which: "vllm"|"resin"|"fetch"}   (CPU image checks)
  dry        {spec, seconds?, step_s?, big_mb?, timeout_s?}   (CPU, no model: the detached path itself, infra/launcher/dry_app.py)
  servable   {spec, image, slot?, need_files?, engine?}   (CPU: does this reference image's engine load the model;
             reference-engine resolution; need_files: checkpoint files the bar needs, reported missing_files when not
             in the cache; engine "transformers": the Transformers reference in that image)
  fetch_files {spec, files}   (CPU: download those files into the cache)
  inspect    {spec}   (CPU: the checkpoint's config.json and weight size, for feasibility, when Hugging Face can't be
             read anonymously: a gated or private repo through the run's token secret, or a folder on the volume)
The run's HF token secret (spec weights.hf_token_secret, a Modal secret's name) is mounted by the fetch app's jobs
only (fetch, fetch_files, inspect); a checkpoint folder (weights.path) is uploaded and adopted by `fetch`.
reference and agentx take ref_image, the run's resolved reference image pinned by digest; reference takes ref_engine
("transformers": the oracle on Hugging Face Transformers, infra/launcher/hf_ref.py).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from arc import ledger  # noqa: E402

HOME = ledger.ROOT  # where a run keeps its files; ROOT is the checkout whose code runs (the same folder for a run started from main)

from arc.remote_end import interrupt_on_sigterm, note_event, record_of, recorded  # noqa: E402
from arc.spec import GPUS, RunSpec, app_job, app_name  # noqa: E402
from infra.launcher import detached, layout, loadgen, named_settings  # noqa: E402

INTERRUPTED = "the job was interrupted before the engine returned (a stop, or its GPU yielded to a lane)"
# The engine job's load records (infra/launcher/step_recorder.py): off until their overhead is measured within noise
# (the lead, 2026-12-03 20:31; infra/launcher/capture_ab.py); a job may still ask for "engine" or "full"
CAPTURE_DEFAULT = "off"
from infra.launcher.registry import RESIN, parallel_capabilities, resin_runner  # noqa: E402

RESIN_PATTERNS = ["*.json", "*.jinja", "*.model", "tokenizer*", "model*.safetensors", "merges.txt", "vocab.json"]
DEFAULT_PATTERNS = ["*.json", "*.jinja", "*.model", "tokenizer*", "*.safetensors", "*.txt", "*.tiktoken", "*.py"]
IGNORE = ["original/*", "metal/*", "*.pth", "*.bin", "*.gguf", "*.onnx"]
FETCH_JOBS = ("fetch", "inspect")  # the jobs of infra/launcher/fetch_app.py (fetch, fetch-files, inspect)


def log(msg: str) -> None:
    print(f"[job {time.strftime('%H:%M:%S')}] {msg}", flush=True)


RECORD: Path | None = None  # this job's own record of the Modal app it starts (arc/remote_end.py)
ATTACH = False  # --attach: collect the call in RECORD instead of starting one (infra/launcher/detached.py)
CALLED: list[str] = []  # the calls this process collected, noted in RECORD once the result is written


def _watch_parent() -> None:
    """A parent (the orchestrator, a runner) that dies no longer stops the job: until 2026-12-03 it did, and a killed
    driver lost its run. The job goes on and writes its result; its lease's keeper holds the GPUs until Modal shows the
    app ended (arc/remote_end.keep)."""
    parent = os.getppid()

    def loop():
        while os.getppid() == parent:
            time.sleep(5)
        try:
            print("[job] parent exited: the job goes on and writes its result (its app runs detached)", flush=True)
        except OSError:  # its output went to the process that exited
            pass

    threading.Thread(target=loop, daemon=True).start()


def _call(app, fn, *args, **kw) -> dict:
    """fn(*args, **kw) on Modal in a detached app: its call goes into RECORD, and the result comes back as `.remote()`
    gave it, with app_id, call_id and how it was collected. With ATTACH, the call already in RECORD is collected instead
    (nothing is started). A stop leaves the result INTERRUPTED, as before."""
    name = getattr(app, "name", None)
    try:
        res = detached.collect(RECORD, name) if ATTACH else detached.call(app, fn, args, kw, RECORD, recorded=recorded)
    except Exception as e:  # the function raised (as `.remote()` raised it): its call has ended all the same
        if call := getattr(e, "arc_call", None):
            CALLED.append(call[1])
        raise
    if res.get("collected") and res.get("call_id"):
        CALLED.append(res["call_id"])
    return res


def _env(rid: str, job: str, spec: RunSpec, timeout_s: int, resin_src: str | None = None,
         ref_image: str | None = None) -> None:
    g = GPUS[spec.hardware.gpu]
    os.environ["ARC_JOB_APP"] = app_name(rid, job)
    if ref_image:  # the run's resolved reference image, pinned by digest (arc/reference_engine.py)
        os.environ["ARC_REF_IMAGE"] = ref_image
    os.environ["ARC_JOB_GPU"] = f"{g['modal']}:{spec.hardware.count}"
    os.environ["ARC_JOB_TIMEOUT"] = str(int(max(300, timeout_s)))
    # the startup watchdog's deadline (infra/launcher/detached.Watchdog): the function's start (image up, imports done),
    # not the engine's load, which comes after it; a job may set its own (params start_deadline_s)
    os.environ["ARC_JOB_START_S"] = str(int(os.environ.get("ARC_JOB_START_OVERRIDE_S") or 900))
    secret = spec.weights.hf_token_secret if job.startswith(FETCH_JOBS) else None
    if secret:  # its name: the token stays in Modal, mounted by the fetch app's functions only
        os.environ["ARC_HF_SECRET"] = secret
    else:
        os.environ.pop("ARC_HF_SECRET", None)
    if resin_src:
        os.environ["ARC_RESIN_SRC"] = str(resin_src)


def _artifacts(rid: str, job: str) -> Path:
    d = HOME / "runs" / rid / "artifacts" / job
    d.mkdir(parents=True, exist_ok=True)
    return d


SUMMARY: Path | None = None  # main(): result.summary.json beside the result, written before the harness files


def _pull(d: Path, res: dict) -> None:
    """Everything the container mirrored to the volume (detached.pull_work) into the job's artifacts folder, checked
    file by file against its manifest: res["files_complete"] says whether all of it arrived, and what did not."""
    try:
        got = detached.pull_work(res.get("call_id"), d)
    except Exception as e:  # noqa: BLE001 - the numbers are written whatever happened to the files
        got = {"complete": False, "why": f"{type(e).__name__}: {e}"[:300], "missing": [], "mismatched": []}
    res["files_complete"] = got.get("complete")
    res["files_pulled"] = {k: got.get(k) for k in ("files", "of", "bytes", "missing", "mismatched", "why") if got.get(k)}


def _keep(d: Path, res: dict) -> dict:
    """What came back from the container, kept in two steps so a full disk can't lose its numbers (15:52 on
    2026-12-03 it lost vLLM DeepSeek's 16-user point): first the result without the harness files (small: the points
    and settings) as result.summary.json, then the files. A failure to write the files is an error in the result,
    which main() still writes; the points then keep the container's own numbers."""
    files = res.pop("files", {}) or {}
    if SUMMARY is not None:
        try:
            SUMMARY.parent.mkdir(parents=True, exist_ok=True)
            SUMMARY.write_text(json.dumps(res, indent=1, default=str))
        except OSError as e:
            log(f"result.summary.json not written: {type(e).__name__}: {e}")
    try:
        res["artifacts"] = _save_files(d, files)
    except OSError as e:
        res["artifacts"], res["files_not_saved"] = [], sorted(files)
        res.setdefault("error", f"the harness files were not saved ({type(e).__name__}: {e}); the points are the "
                                f"container's own numbers")
    _pull(d, res)  # then the whole of it, from the volume: the return value carries only the small files
    return res


def _save_files(d: Path, files: dict) -> list[str]:
    out = []
    for rel, b in (files or {}).items():
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b if isinstance(b, (bytes, bytearray)) else base64.b64decode(b))
        out.append(str(p.relative_to(HOME)))
    return out


def _recompute_points(res: dict, d: Path, gpus: int) -> None:
    """Recompute each point on the workstation with arc.agentx_metrics (the bar's definitions) when its artifacts
    came home; the container's value stays as `container_*` if they differ."""
    try:
        from arc import agentx_metrics
    except ImportError:
        return
    for pt in res.get("points") or []:
        art = d / f"c{pt.get('conc')}" / "aiperf_artifacts"
        if not (art / "profile_export_aiperf.json").exists() or not (art / "profile_export.jsonl").exists():
            continue
        try:
            loc = agentx_metrics.point(art, gpus)
        except Exception as e:  # noqa: BLE001
            pt["local_metrics_error"] = str(e)[:200]
            continue
        for k in ("tput_per_gpu", "p90_intvty", "p90_ttft", "p50_ttft", "p50_intvty", "p50_itl", "p90_itl",
                  "output_tput_per_gpu", "cache_hit_rate", "acceptance_length"):
            if loc.get(k) is None and k in ("cache_hit_rate", "acceptance_length"):
                continue  # the server's export stayed in the volume (too big to bring home): keep the container's value
            if pt.get(k) != loc.get(k):
                pt[f"container_{k}"] = pt.get(k)
            pt[k] = loc.get(k)
        pt["metrics"] = "arc.agentx_metrics (recomputed on the workstation)"
        pt["artifacts"] = str(art.relative_to(HOME))


def _model_meta(spec: RunSpec, rid: str, resin_src: str | None = None) -> dict:
    """Repo, pinned revision, Resin preset and context window, consistent across all jobs of a run. resin_src: the
    checkout an engine job measures; its registry names the runner (a port lane's branch adds one)."""
    resin = Path(resin_src) / "engine" / "resin" if resin_src else RESIN
    rr = resin_runner(spec.model, spec.hardware.gpu, spec.hardware.count, resin=resin)
    fetched = HOME / "runs" / rid / "artifacts" / "fetch" / "fetch.json"
    rev = spec.revision
    ctx = None
    if fetched.exists():
        f = json.loads(fetched.read_text())
        rev = rev or f.get("revision")
        ctx = f.get("max_position_embeddings")
    if rr.get("revision") and not spec.revision and not spec.weights.path:  # a folder's revision is its own hash
        rev = rr["revision"]
    ctx = getattr(spec.workload, "max_context", None) or rr.get("context_length") or ctx or 131072
    return {"repo": spec.model, "revision": rev, "resin": rr, "context": int(ctx)}


# ------------------------------------------------------------------------------------------------------- jobs
NEEDS_TOKEN = ("set weights.hf_token_secret to the name of a Modal secret holding HF_TOKEN (the token stays in "
               "Modal), or weights.path to a copy of the checkpoint")


def job_fetch(rid: str, spec: RunSpec, p: dict) -> dict:
    from huggingface_hub import HfApi

    if spec.weights.path:
        return _fetch_folder(rid, spec, p)
    rr = resin_runner(spec.model, spec.hardware.gpu, spec.hardware.count)
    secret = spec.weights.hf_token_secret
    info = None
    try:
        info = HfApi().model_info(spec.model, revision=spec.revision or rr.get("revision"), token=False)
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        gated = "gated" in msg.lower() or "401" in msg or "403" in msg
        if not (gated and secret):  # with the run's token, the fetch container reads it
            return {"error": (f"gated or private repo {spec.model}: {NEEDS_TOKEN}" if gated
                              else f"model_info failed: {msg[:300]}"), "gated": gated}
    if info is not None and getattr(info, "gated", False) and not secret:
        return {"error": f"gated repo {spec.model} ({info.gated}): {NEEDS_TOKEN}", "gated": True}
    rev = spec.revision or rr.get("revision") or (info.sha if info is not None else None)
    # A supported registry preset names what its runner reads (a bundled drafter included); else the stack's sets
    allow = rr.get("patterns") or (RESIN_PATTERNS if rr.get("revision") else DEFAULT_PATTERNS)
    _env(rid, "fetch", spec, p.get("timeout_s", 7200))
    from infra.launcher import fetch_app
    res = _call(fetch_app.app, fetch_app.fetch, spec.model, rev, allow, IGNORE, rr.get("required_files") or [])
    d = _artifacts(rid, "fetch")
    (d / "fetch.json").write_text(json.dumps(res, indent=1))
    res["artifact"] = str((d / "fetch.json").relative_to(HOME))
    return res


def _fetch_folder(rid: str, spec: RunSpec, p: dict) -> dict:
    """weights.path: a folder on this machine is hashed and uploaded once (arc/weights/<model>/<hash> on the volume);
    then the fetch app adopts the volume folder as a snapshot of the run's model at that hash, checking it."""
    from infra.launcher import fetch_app
    path, up = spec.weights.path, None
    _env(rid, "fetch", spec, p.get("timeout_s", 7200))
    if spec.weights.local:
        sha = fetch_app.manifest_sha(path)
        src = f"arc/weights/{spec.model.replace('/', '--')}/{sha}"
        try:
            have = bool(list(fetch_app.vol.listdir(f"/{src}")))
        except Exception:  # noqa: BLE001 - not uploaded yet
            have = False
        if not have:
            t0 = time.time()
            with fetch_app.vol.batch_upload() as batch:
                batch.put_directory(path, f"/{src}")
            up = {"uploaded_from": path, "upload_minutes": round((time.time() - t0) / 60, 2)}
        else:
            up = {"uploaded_from": path, "upload": "already on the volume"}
    else:
        sha, src = None, path.split(":", 1)[1].strip("/")
    res = _call(fetch_app.app, fetch_app.adopt, spec.model, src, sha)
    res.update(up or {})
    d = _artifacts(rid, "fetch")
    (d / "fetch.json").write_text(json.dumps(res, indent=1))
    res["artifact"] = str((d / "fetch.json").relative_to(HOME))
    return res


def job_inspect(rid: str, spec: RunSpec, p: dict) -> dict:
    """CPU: config.json and the weight size of a checkpoint the workstation can't read anonymously (fetch_app.inspect)."""
    from infra.launcher import fetch_app
    path = spec.weights.path
    src = path.split(":", 1)[1].strip("/") if path and not spec.weights.local else None
    _env(rid, "inspect", spec, 900)
    return _call(fetch_app.app, fetch_app.inspect, spec.model, spec.revision, src)


def _prompts() -> list[dict]:
    return [json.loads(x) for x in (ROOT / "bench" / "oracle_prompts.jsonl").read_text().splitlines() if x.strip()]


def job_reference(rid: str, spec: RunSpec, p: dict) -> dict:
    if spec.reference != "vllm":
        return {"error": f"reference engine {spec.reference!r} is not implemented yet in the launcher (vLLM is)"}
    m = _model_meta(spec, rid)
    _env(rid, app_job("reference", p), spec, p["timeout_s"], ref_image=p.get("ref_image"))
    from infra.launcher import vllm_app
    ref = vllm_app.reference_hf if p.get("ref_engine") == "transformers" else vllm_app.reference
    from arc import fixed_benchmark
    own = fixed_benchmark.oracle_server(spec.model) if ref is vllm_app.reference else {}  # the model's own serving args
    first_n = spec.fidelity.gsm8k_n()
    target = spec.fidelity.accuracy_escalate_n if spec.fidelity.accuracy_eval == "gsm8k" and not p.get("skip_gsm") else None
    full_n = max(first_n, target or 0)
    if full_n > first_n:
        own = {**own, "gsm_prefix_n": first_n}
    if ref is vllm_app.reference:
        own = {**own, "evals": [{"name": e.name, "rows": e.rows(HOME)} for e in spec.fidelity.evals]}
    res = _call(vllm_app.app, ref, m["repo"], m["revision"], spec.hardware.count, m["context"], _prompts(),
                int(p.get("k", 20)), int(p.get("max_prompt_tokens", 40_000)), full_n,
                int(p.get("gsm_max_tokens", 2048)), bool(p.get("ab", True)), bool(p.get("skip_gsm", False)), **own)
    d = _artifacts(rid, app_job("reference", p))  # a reference measured again (job_suffix) keeps the first one's files
    _keep(d, res)
    res["oracle_file"] = str((d / "oracle.json").relative_to(HOME))
    res["gsm8k_file"] = str((d / "gsm8k.json").relative_to(HOME))
    if (d / "evals.json").exists():
        res["evals_file"] = str((d / "evals.json").relative_to(HOME))
    try:  # the reference's own A/B band per position class: the fidelity gate's yardstick
        sys.path.insert(0, str(Path(__file__).parent))
        import fidelity
        res["ab_band"] = fidelity.ab_band(str(d))
    except Exception as e:  # noqa: BLE001
        res["ab_band"] = {"error": f"{type(e).__name__}: {e}"[:300]}
    (d / "reference.json").write_text(json.dumps(res, indent=1, default=str))
    return res


def _trace_text(rid: str, spec: RunSpec) -> str | None:
    """The trace as recorded; the load harness prepares it for its replay (infra/launcher/loadgen.py, sent_trace)."""
    if spec.workload.kind != "trace":
        return None
    f = HOME / "runs" / rid / "inputs" / "trace.jsonl"
    if f.exists():
        return f.read_text()
    return spec.workload.trace_jsonl


def _replay_error(res: dict) -> None:
    """A load that replayed some other traffic than the trace fails the job: nothing is judged on it."""
    for pt in res.get("points") or []:
        why = (pt.get("replay") or {}).get("why")
        if why and not res.get("error"):
            res["error"] = f"c{pt.get('conc')}: {why}"


def _fixed_lock(spec: RunSpec, conc: list[int], duration: int, benchmark: str | None,
                fresh_per_load: bool = False) -> str | None:
    """The fixed benchmark's lock (arc/fixed_benchmark.py), before any GPU: a job asked as a named benchmark must have
    the file's settings, and the standard (official) AgentX workload is always held to them. A job may run several
    loads only when it starts a fresh server for each (fresh_per_load: the resin job in standard mode)."""
    from arc import fixed_benchmark as fb
    wl = spec.workload.model_dump(exclude={"trace_jsonl"})
    if not benchmark and not (wl.get("kind") == "agentx" and wl.get("mode") == "official"):
        return None
    why = fb.check_run({**wl, "conc": conc, "duration_s": duration})
    if len(conc) != 1 and not fresh_per_load:  # InferenceX run.py:79-87: one load per server, a fresh one each
        why.append(f"{len(conc)} loads in one job: the fixed benchmark runs one load per server")
    if benchmark and benchmark not in fb.BENCHMARKS:
        why.append(f"benchmark {benchmark!r} is not one of {fb.BENCHMARKS}")
    return ("refused, not the fixed benchmark (docs/benchmark_fixed.md): " + "; ".join(why)) if why else None


def _check_fixed(res: dict, benchmark: str | None) -> None:
    """After a locked run: the command each load actually ran, checked again (the same check for both engines)."""
    from arc import fixed_benchmark as fb
    res["benchmark"] = benchmark or "fixed"
    bad = fb.check_points(res.get("points") or [])
    if bad and not res.get("error"):
        res["error"] = "a load ran another command than the fixed benchmark's: " + " | ".join(bad)


def _resin_locked(spec: RunSpec, p: dict, conc: list[int]) -> bool:
    """Whether an engine job is held to the fixed benchmark: a named benchmark, or the standard (official) AgentX
    workload. Not held: a job with no loads (fidelity or profile only) and a config-search point (p["search"]), whose
    numbers are labelled as not the fixed benchmark."""
    if not conc or p.get("search"):
        return False
    return bool(p.get("benchmark")) or (spec.workload.kind == "agentx" and spec.workload.mode == "official")


def job_agentx(rid: str, spec: RunSpec, p: dict) -> dict:
    if spec.reference != "vllm":
        return {"error": f"reference engine {spec.reference!r} is not implemented yet in the launcher (vLLM is)"}
    conc = [int(c) for c in (p.get("conc") or spec.workload.conc)]
    duration = int(p.get("duration_s") or spec.workload.duration)
    refused = _fixed_lock(spec, conc, duration, p.get("benchmark"))  # first, before anything is read or started
    locked = bool(p.get("benchmark")) or (spec.workload.kind == "agentx" and spec.workload.mode == "official")
    if locked:  # the acceptance the server forces, as InferenceX sets it (arc/fixed_benchmark.check_serve_args)
        from arc import fixed_benchmark as fb
        if why := fb.check_serve_args(spec.model, p.get("benchmark"), p.get("ref_serve_args")):
            refused = (refused + "; " if refused else "refused, not the fixed benchmark (docs/benchmark_fixed.md): ") \
                + "; ".join(why)
    if refused:
        return {"error": refused, "refused": True}
    m = _model_meta(spec, rid)
    _env(rid, app_job("agentx", p), spec, p["timeout_s"], ref_image=p.get("ref_image"))
    from infra.launcher import vllm_app
    wl = spec.workload.model_dump(exclude={"trace_jsonl"})
    ctx = int(p.get("context") or m["context"])  # a benchmark plan names the model's own window when it knows it
    res = _call(vllm_app.app, vllm_app.agentx, m["repo"], m["revision"], spec.hardware.count, ctx, conc, duration,
                spec.workload.mode, wl, _trace_text(rid, spec), serve_args=p.get("ref_serve_args") or None,
                reliability=p.get("reliability"), serve_env=p.get("ref_serve_env") or None)
    d = _artifacts(rid, app_job("agentx", p))  # one folder per load of a benchmark (job_suffix), never shared
    _keep(d, res)
    res["artifacts_dir"] = str(d.relative_to(HOME))
    _recompute_points(res, d, spec.hardware.count)
    _replay_error(res)
    if locked:
        _check_fixed(res, p.get("benchmark"))
        if (why := fb.check_serve_args(spec.model, p.get("benchmark"), res.get("serve_args"))) and not res.get("error"):
            res["error"] = "the server ran another acceptance than the fixed benchmark's: " + "; ".join(why)
    (d / "agentx.json").write_text(json.dumps(res, indent=1, default=str))
    return res


def _load_oracle(oracle_file: str) -> tuple[dict, dict, dict]:
    """oracle.json + its row npz files, gsm8k.json and evals.json (the reference's prompts for each eval)."""
    of = (HOME / oracle_file) if not os.path.isabs(oracle_file) else Path(oracle_file)
    d = of.parent
    files = {"oracle.json": of.read_bytes()}
    for npz in sorted((d / "oracle").glob("row*.npz")):
        files[f"oracle/{npz.name}"] = npz.read_bytes()
    gsm, ev = d / "gsm8k.json", d / "evals.json"
    return (files, json.loads(gsm.read_text()) if gsm.exists() else {},
            json.loads(ev.read_text()) if ev.exists() else {})


def _ran_other(asked: dict, ran: dict | None) -> str | None:
    """Why the engine's recorded deployment is not the topology the job asked for, or None."""
    if not ran:
        return "the engine recorded no deployment"
    diff = [k for k in (*layout.AXES, "copies") if (ran.get(k) or 1) != (asked.get(k) or 1)]
    if not diff:
        return None
    return (f"the engine ran {', '.join(f'{k} {ran.get(k)}' for k in diff)}, not the "
            f"{asked.get('label') or asked.get('source')} layout's {', '.join(f'{k} {asked.get(k) or 1}' for k in diff)}")


def _gate_gsm(gsm: dict, spec: RunSpec, p: dict) -> dict:
    """Slice every paired column together. Never silently score a partial second stage."""
    n = int(p.get("accuracy_n") or spec.fidelity.gsm8k_n())
    columns = ("prompt_ids", "golds", "ref_correct")
    if n < 1 or any(len(gsm.get(k) or []) < n for k in columns):
        raise ValueError(f"GSM8K reference does not have {n} paired rows")
    return {**gsm, **{k: gsm[k][:n] for k in (*columns, "ref_texts") if k in gsm},
            "n": n, "paired": True, "accuracy_only": bool(p.get("accuracy_only"))}


def job_resin(rid: str, spec: RunSpec, p: dict) -> dict:
    if p.get("accuracy_only"):
        p = {**p, "conc": [], "profile": False, "diagnostic": False}
    conc = [int(c) for c in (p.get("conc") if p.get("conc") is not None else spec.workload.conc)]
    duration = int(p.get("duration_s") or spec.workload.duration)
    locked = _resin_locked(spec, p, conc)  # first, before anything is read or started
    if locked:
        from arc import fixed_benchmark as fb
        if "synthetic_al" not in p:  # the fixed benchmark's forced acceptance: the file's per-model row (DeepSeek 3.51)
            p = {**p, "synthetic_al": fb.forced_al(spec.model, p.get("benchmark"))}
        refused = _fixed_lock(spec, conc, duration, p.get("benchmark"), fresh_per_load=True)
        if why := fb.check_forced(spec.model, p.get("benchmark"), p.get("synthetic_al")):
            refused = (refused + "; " if refused else "refused, not the fixed benchmark (docs/benchmark_fixed.md): ") \
                + "; ".join(why)
        if refused:
            return {"error": refused, "refused": True}
    src = p.get("resin_src") or str(ROOT)
    m = _model_meta(spec, rid, src)
    per_engine = layout.engine_gpus(p.get("layout"), spec.hardware.count)
    rr = m["resin"] if per_engine == spec.hardware.count else resin_runner(
        spec.model, spec.hardware.gpu, per_engine, resin=Path(src) / "engine" / "resin")
    if layout.runner_reason(rr):
        return {"error": f"no Resin registry runner for this job: {rr.get('reason')}", "registry": rr}
    try:
        rr["topology"] = named_settings.topology(spec.model, spec.hardware.gpu, per_engine, rr["topology"], p.get("setting"))
    except named_settings.SettingError as e:
        return {"error": f"the engine job can't use the model's settings: {e}"}
    try:
        topo = layout.topology(p.get("layout"), rr["topology"], spec.hardware.count)
    except layout.NotDeployable as e:
        return {"error": f"the engine job can't run the run's layout: {e}", "layout": p.get("layout")}
    why = layout.unsupported(topo, parallel_capabilities(rr.get("family"), Path(src) / "engine" / "resin"))
    if why:  # before any app starts: the engine would refuse it after the GPUs are paid for
        return {"error": f"the engine job can't run the run's layout: {why}", "layout": p.get("layout")}
    overrides, named = {}, None
    try:
        waiting_ok = bool(locked and p.get("gate_waiting_ok"))  # a benchmark load only, its point not counted
        why = named_settings.refusal(spec.model, spec.hardware.gpu, spec.hardware.count, per_engine, topo, p.get("setting"),
                                     gate_waiting_ok=waiting_ok)
        if why:
            return {"error": f"the engine job can't run the run's layout: {why}", "layout": p.get("layout")}
        named = named_settings.launch(spec.model, spec.hardware.gpu, per_engine, topo, name=p.get("setting"),
                                      show=waiting_ok)
    except named_settings.SettingError as e:
        return {"error": f"the engine job can't use the model's settings: {e}"}
    if p.get("setting") and not named:  # never measure something else under a setting's name
        return {"error": f"setting {p['setting']!r} was asked, and no settings file names this model on {per_engine} GPU(s)"}
    ov = Path(src) / "arc_engine.json"
    if ov.exists():
        overrides = json.loads(ov.read_text())
    carried = layout.settings(p.get("layout"))  # the prompt chunk the layout was chosen with
    if named:  # the model's named setting, then arc_engine.json, then the layout's own chunk
        overrides = {**named["engine"], **overrides, "env": {**named["env"], **(overrides.get("env") or {})}}
    overrides = {**overrides, **carried}
    if named and (off := named_settings.forbidden(named_settings.find(spec.model, spec.hardware.gpu, per_engine), {
            **(overrides.get("env") or {}), **(p.get("engine_env") or {})})):  # a lane's own switches are held to it too
        return {"error": f"the engine job can't use the run's settings: {off}"}
    if p.get("synthetic_al") is not None:  # benchmark only: never with the gate's checks, so it can't reach a verdict
        # except the fixed benchmark, whose speed runs force it on both engines as InferenceX does: the worker runs the
        # fidelity, accuracy and timing passes for real and forces acceptance only after them, for the loads
        # (resin_worker.force_acceptance), as InferenceX's evals verify for real (synthetic_acceptance.py:256-261)
        if not locked and (p.get("oracle_file") or not p.get("skip_accuracy")):
            return {"error": "forced acceptance (synthetic_al) can't run with the gate's checks"}
        overrides = {**overrides, "synthetic_al": float(p["synthetic_al"])}
    if p.get("accuracy_only"):
        # No fidelity arrays, auxiliary evals, step profiling or performance loads.
        path = (HOME / p["oracle_file"]).with_name("gsm8k.json")
        oracle_files, gsm, evals = {}, json.loads(path.read_text()), {}
    else:
        oracle_files, gsm, evals = _load_oracle(p["oracle_file"]) if p.get("oracle_file") else ({}, {}, {})
    if p.get("skip_accuracy"):
        gsm, evals = {}, {}
    elif p.get("accuracy_only") or (gsm and spec.fidelity.accuracy_eval == "gsm8k" and spec.fidelity.accuracy_escalate_n):
        gsm = _gate_gsm(gsm, spec, p)
    if p.get("overhead_ab"):  # the recorder's overhead A/B: the reference's GSM8K prompts only as text, no gate checks
        oracle_files, evals = {}, {}
    if p.get("engine_config"):  # a config-search point (arc/config_search.py): {"max_batch": 128, ...}
        overrides = {**overrides, **{k: v for k, v in p["engine_config"].items() if k != "env"}}
    if p.get("engine_env"):  # e.g. the routing probe: {"ARC_ROUTER_MODE": "fp32"}
        overrides = {**overrides, "env": {**(overrides.get("env") or {}), **p["engine_env"]}}
    _env(rid, app_job("resin", p), spec, p["timeout_s"], src)
    os.environ["ARC_JOB_FAMILY"] = str(rr.get("family") or "")  # which kernel libraries the image carries
    # a host prefix tier is pinned host memory: the container is asked for it on top of its usual memory
    os.environ["ARC_JOB_HOST_TIER_GB"] = str(float(overrides.get("prefix_cache_storage_gb") or 0))
    from infra.launcher import resin_app
    wl = spec.workload.model_dump(exclude={"trace_jsonl"})
    if p.get("search"):  # a short point: a timestamp replay is cut at its length, or it would replay the whole trace
        wl = loadgen.windowed(wl, duration)
    res = _call(resin_app.app, resin_app.resin, rr["name"], m["repo"], m["revision"], m["context"], oracle_files, gsm,
                conc, duration, spec.workload.mode, wl, _trace_text(rid, spec), spec.fidelity.threshold, overrides,
                bool(p.get("profile", True)), p.get("ref_accuracy"), bool(p.get("diagnostic", False)),
                int(p.get("diag_s", 300)), rid, evals=evals, topology=topo, preset=rr["engine"],
                reliability=p.get("reliability"), **({"probe": p["probe"]} if p.get("probe") else {}),
                fresh_per_load=locked, capture=str(p.get("capture") or CAPTURE_DEFAULT),
                **({"profile_phase": p["profile_phase"]} if p.get("profile_phase") else {}),
                **({"step_prompt_tokens": int(p["step_prompt_tokens"])} if p.get("step_prompt_tokens") else {}),
                **({"step_batches": [int(b) for b in p["step_batches"]]} if p.get("step_batches") else {}),
                **({"step_prefill_depths": [int(d) for d in p["step_prefill_depths"]]}
                   if p.get("step_prefill_depths") else {}),
                **({"step_decode": [[int(u), int(c)] for u, c in p["step_decode"]]} if p.get("step_decode") else {}),
                **({"comm_windows": True} if p.get("comm_windows") else {}),
                **({"route_counts": True} if p.get("route_counts") else {}),
                **({"overhead_ab": dict(p["overhead_ab"])} if p.get("overhead_ab") else {}))
    if not res.get("error") and (why := _ran_other(topo, res.get("deployment"))):
        res["error"] = why  # never report another layout's numbers as the saved one's
    ran = ((res.get("deployment") or {}).get("settings") or {}).get("chunk")
    want = (p.get("engine_config") or {}).get("chunk", carried.get("chunk"))
    if not res.get("error") and want and ran != want:
        res["error"] = f"the engine ran prompt chunks of {ran} tokens, not the layout's {want}"
    d = _artifacts(rid, app_job("resin", p))
    _keep(d, res)
    res["resin_src"] = src
    if p.get("synthetic_al") is not None:
        ran_al = res.get("synthetic_al")
        if not res.get("error") and ran_al != float(p["synthetic_al"]):
            res["error"] = f"the engine forced {ran_al} tokens per step, not {p['synthetic_al']}"
        for pt in res.get("points") or []:
            pt["spec"] = f"forced acceptance {p['synthetic_al']} tokens per step, real drafts (benchmark only)"
    if named:
        res["named_setting"] = {"name": named["name"], "gate": named["gate"]}
        if named["gate"] != "passed":  # measured before its quality gate ended: the point does not count until it passes
            res["counted"] = False
            res["not_counted_because"] = f"setting {named['name']!r} gate {named['gate']!r}: counts only once it passes"
            for pt in res.get("points") or []:
                pt["counted"], pt["not_counted_because"] = False, res["not_counted_because"]
    _recompute_points(res, d, spec.hardware.count)
    _replay_error(res)
    if locked:
        _check_fixed(res, p.get("benchmark"))
        if not res.get("error") and res.get("points") and res.get("fresh_per_load") is not True:
            res["error"] = "the loads did not each run on a fresh server (the fixed benchmark's rule)"
        want_k = fb.per_model(spec.model)["draft_tokens"] if p.get("synthetic_al") is not None else None
        ran_k = (res.get("engine_config") or {}).get("draft_tokens")
        if not res.get("error") and want_k is not None and ran_k != want_k:  # a forced length is per draft width
            res["error"] = f"the engine drafted {ran_k} tokens per step: the forced length is for {want_k} (the file)"
    else:  # never shown as the fixed benchmark: a search point, or a workload that is not the standard one
        for pt in res.get("points") or []:
            pt.setdefault("fixed_benchmark", False)
    (d / "resin.json").write_text(json.dumps(res, indent=1, default=str))
    return res


def job_check(rid: str, spec: RunSpec, p: dict) -> dict:
    which = p.get("which", "vllm")
    _env(rid, f"check-{which}", spec, 900, p.get("resin_src"))
    os.environ["ARC_JOB_FAMILY"] = str(_model_meta(spec, rid, p.get("resin_src"))["resin"].get("family") or "")  # its image
    if which == "vllm":
        from infra.launcher import vllm_app as mod
    elif which == "resin":
        from infra.launcher import resin_app as mod
    else:
        raise ValueError(which)
    return _call(mod.app, mod.check, *([os.environ["ARC_JOB_FAMILY"]] if which == "resin" else []),
                 **(p.get("check") or {}))


def job_servable(rid: str, spec: RunSpec, p: dict) -> dict:
    """CPU: whether a candidate reference image's engine loads this model (vllm_app.servable); no GPU."""
    m = _model_meta(spec, rid)
    image = p["image"]
    _env(rid, f"servable-{p.get('slot', 0)}", spec, 1200, ref_image=image)
    from infra.launcher import vllm_app
    if p.get("engine") == "transformers":  # the Transformers reference in the same image (hf_ref.servable)
        return _call(vllm_app.app, vllm_app.servable_hf, m["repo"], m["revision"])
    return _call(vllm_app.app, vllm_app.servable, m["repo"], m["revision"], p.get("need_files") or None)


def job_fetch_files(rid: str, spec: RunSpec, p: dict) -> dict:
    """CPU: download named files of the run's checkpoint into the cache (files the weights phase's patterns left out,
    such as a drafter the reference's bar needs)."""
    m = _model_meta(spec, rid)
    files = [str(f) for f in p.get("files") or []]
    if not files:
        return {"files": {}, "note": "nothing to fetch"}
    _env(rid, "fetch-files", spec, p.get("timeout_s", 3600))
    from infra.launcher import fetch_app
    res = _call(fetch_app.app, fetch_app.fetch, m["repo"], m["revision"], files, [])
    res["requested"] = files
    return res


def job_hwprobe(rid: str, spec: RunSpec, p: dict) -> dict:
    """The bring-up probe on spec.hardware's GPUs; the result lands in runs/<rid>/artifacts/hwprobe/hwprobe.json."""
    _env(rid, "hwprobe", spec, p.get("timeout_s", 1200))
    from infra.launcher import hwprobe_app
    res = _call(hwprobe_app.app, hwprobe_app.probe, bool(p.get("quick")))
    app_id = res.pop("app_id", None)
    if res.get("error"):
        return {"error": res["error"], "app_id": app_id}
    d = _artifacts(rid, "hwprobe")
    (d / "hwprobe.json").write_text(json.dumps(res, indent=1))
    return {"probe": res, "artifact": str((d / "hwprobe.json").relative_to(HOME)), "app_id": app_id}


def profile_scenarios(p: dict) -> tuple[list[dict], tuple, tuple]:
    """The scenarios a profile job runs (the plan's job, then only, batch, windows, shapes, variants), its plan's
    scenario ids and tools; the plan is checked against the owner's situations first."""
    from arc import profile_phase as PP

    scens = PP.scenarios(int(p["context"]), int(p["max_batch"]), p.get("dtypes"), p.get("long_tokens"), p.get("loads"))
    PP.check_plan(scens)  # every situation the owner named is planned in some job, or nothing runs
    jobs = {name: (ids, tools) for name, ids, tools in PP.JOB_PLAN}
    ids, tools = jobs[p["job"]]
    chosen = [dict(s) for s in scens if s["id"] in ids or s["id"].split("-")[0] in ids]
    if p.get("only"):  # a drill-down: some of this job's scenarios (the plan stays checked above)
        unknown = sorted(set(p["only"]) - {s["id"] for s in chosen})
        if unknown:
            raise ValueError(f"only: {unknown} not in job {p['job']}'s plan ({[s['id'] for s in chosen]})")
        chosen = [s for s in chosen if s["id"] in p["only"]]
    for sid, n in (p.get("batch") or {}).items():  # a drill-down at a stated batch; the record says planned and asked
        hit = [s for s in chosen if s["id"] == sid]
        if not hit:
            raise ValueError(f"batch: {sid} is not among this job's scenarios ({[s['id'] for s in chosen]})")
        if not 1 <= int(n) <= int(p["max_batch"]):
            raise ValueError(f"batch: {sid} at {n} is outside 1..max batch {p['max_batch']}")
        hit[0].update(planned_batch=hit[0]["batch"], batch=int(n), batch_set_by_job=True)
    for sid, n in (p.get("windows") or {}).items():  # fewer (or more) one-step windows of a prompt read, e.g. one under ncu
        hit = [s for s in chosen if s["id"] == sid]
        if not hit or hit[0]["kind"] != "prefill":
            raise ValueError(f"windows: {sid} is not a prompt-reading scenario of this job ({[s['id'] for s in chosen]})")
        if not 1 <= int(n) <= 16:
            raise ValueError(f"windows: {sid} at {n} windows is outside 1..16")
        hit[0].update(planned_windows=hit[0].get("windows", 1), windows=int(n), windows_set_by_job=True)
    if p.get("shapes"):  # a drill-down at several shapes in one engine: {S: [{batch?, prompt_tokens?}, ...]} -> S@b<n>[p<t>]
        extra = []
        for sid, shapes in p["shapes"].items():
            base = [s for s in chosen if s["id"] == sid]
            if not base:
                raise ValueError(f"shapes: {sid} is not among this job's scenarios ({[s['id'] for s in chosen]})")
            for sh in shapes:
                n, t = int(sh.get("batch", base[0]["batch"])), int(sh.get("prompt_tokens", base[0]["prompt_tokens"]))
                if not 1 <= n <= int(p["max_batch"]):
                    raise ValueError(f"shapes: {sid} at {n} users is outside 1..max batch {p['max_batch']}")
                r = sh.get("reply_tokens")  # a mixed scenario's replies' own context (default 512)
                if r is not None and base[0]["kind"] != "mixed":
                    raise ValueError(f"shapes: reply_tokens is for a mixed scenario, not {sid}")
                extra.append({**base[0], "id": f"{sid}@b{n}" + (f"p{t}" if t != base[0]["prompt_tokens"] else "")
                              + (f"r{int(r)}" if r is not None and int(r) != 512 else ""),
                              "batch": n, "prompt_tokens": t, "planned_batch": base[0]["batch"],
                              "planned_prompt_tokens": base[0]["prompt_tokens"], "shape_set_by_job": True,
                              **({"reply_tokens": int(r)} if r is not None else {})})
        chosen = [s for s in chosen if s["id"] not in p["shapes"]] + extra
    if p.get("variants"):  # like for like in one engine: each scenario again with a run-time switch set (id S@suffix)
        extra = []
        for v in p["variants"]:
            if not v.get("suffix") or not v.get("env"):
                raise ValueError(f"a variant needs a suffix and env: {v}")
            extra += [{**s, "id": f"{s['id']}@{v['suffix']}", "variant": v["suffix"], "env": dict(v["env"])}
                      for s in chosen if not s["id"].startswith("T1")]
        chosen = chosen + extra
    return chosen, ids, tools


def prompt_targets(chosen: list[dict]) -> list[dict]:
    """The benchmark requests a profile job needs: for each length, the most requests of it any scenario submits (a
    mixed scenario: its replies' 512-token prompts and its one long prompt)."""
    need: dict = {}
    for s in chosen:
        for length, n in ([(int(s.get("reply_tokens") or 512), s["batch"]), (s["prompt_tokens"], 1)] if s["kind"] == "mixed"
                          else [(s["prompt_tokens"], s["batch"])]):
            need[int(length)] = max(need.get(int(length), 0), int(n))
    return [{"id": str(k), "tokens": k, "n": v} for k, v in sorted(need.items())]


def job_profile_prompts(rid: str, spec: RunSpec, p: dict) -> dict:
    """CPU only, no GPU lease: the benchmark's own requests for a profile job (prompts: "agentx"), from the volume's
    cache when this (model, revision, context, targets, harness, builder) was built before. Returns {prompt_build}; the
    caller passes it to the profile job as params["prompt_build"]."""
    from infra.launcher import agentx_prompts_app

    chosen, _, _ = profile_scenarios(p)
    pb = agentx_prompts_app.prompt_file(spec.model if spec else p["spec"]["model"], p.get("revision"), int(p["context"]),
                                        prompt_targets(chosen))
    if pb.get("rc") or not pb.get("file"):
        raise RuntimeError(f"the benchmark-prompt step failed: {str(pb.get('log'))[-800:]}")
    return {"prompt_build": {k: pb.get(k) for k in ("file", "sha256", "info", "targets", "wire", "cache", "key")}}


def job_profile(rid: str, spec: RunSpec, p: dict) -> dict:
    """The profile phase (docs/profile_phase.md): the planned scenarios on one engine start, recorded on every GPU, and a
    record per scenario under runs/<rid>/profile/<tag>/. Return scenario_records for the orchestrator to anchor in the
    profile stream. The plan is checked against the owner's situations before any app starts.

    params: {spec, timeout_s, job ("A"..."D", the plan's job), tag, context?, max_batch?, long_tokens?, dtypes?, steps?,
             setting?, layout?, resin_src?, engine_config?, limit_s?, roofline? (v0.5's roofline.json), loads? (extra
             decode batches), tool? (nsys, nsys-cpu, ncu, ncu-metrics, ncu-tensor, ncu-graph), ncu_kernels?, site_steps?,
             only? (scenario ids of this job to run), batch? ({scenario id: n}: run it at n users), host_sampling?
             (true: sample the host's Python stack during timed windows), host_sampling_hz? (default 500), variants?
             ([{suffix, env}]: each scenario again as <id>@<suffix> with those variables set in every engine process
             for its windows), prompts? ("agentx": the benchmark's own requests, built on CPU by the installed harness),
             shapes? ({S: [{batch?, prompt_tokens?}]}: S run at each shape in one engine, ids S@b<n>[p<tokens>]),
             windows? ({S: n}: a prompt-reading scenario S with n one-step windows, evenly spaced, instead of its planned
             count; n = 1 is the read's middle step), prompt_build? (job profile_prompts' result, made before the GPU
             lease)}"""
    from arc import ledger, profile_phase as PP

    chosen, ids, tools = profile_scenarios(p)
    prompt_build = None
    if p.get("prompts") == "agentx":  # the benchmark's own requests (the installed harness's code, on CPU), not plain text
        # built before the GPU lease by the caller (job profile_prompts: the orchestrator and saved_job run it first), so
        # the leased GPUs never wait on the CPU step; built here only when the caller did not (cached on the volume)
        prompt_build = p.get("prompt_build") or job_profile_prompts(rid, spec, p)["prompt_build"]
    for s in chosen:
        s["chunk"] = (p.get("engine_config") or {}).get("chunk")
        if s["id"].startswith("T1") and s.get("dtype") == "the model's own" and "D1" in ids:
            s["same_as"] = "D1"  # the same engine and the same situation: not run twice
    tag = p.get("tag") or f"{p['job']}-{time.strftime('%Y%m%d-%H%M%S')}"
    res = job_resin(rid, spec, {**p, "conc": [], "skip_accuracy": True, "oracle_file": None, "profile": False,
                                "profile_phase": {"tag": tag, "scenarios": chosen, "steps": int(p.get("steps", 40)),
                                                  "limit_s": float(p.get("limit_s", 300)), "tool": p.get("tool"),
                                                  "tools": list(tools), "ncu_kernels": p.get("ncu_kernels"),
                                                  "site_steps": int(p.get("site_steps", 3)),
                                                  # what the host runs while the GPU waits (in-process sampler)
                                                  "host_hz": float(p.get("host_sampling_hz", 500)) if p.get("host_sampling") else 0,
                                                  "prompt_file": (prompt_build or {}).get("file")}})
    out = {"tag": tag, "job": p["job"], "scenarios": [s["id"] for s in chosen],
           "tools_planned": [p["tool"]] if p.get("tool") else list(tools),
           "prompts": ({k: prompt_build.get(k) for k in ("file", "sha256", "info", "targets", "wire")} if prompt_build
                       else "repeated English text"),
           "app_id": res.get("app_id"), "error": res.get("error"), "deployment": res.get("deployment"),
           "engine_config": res.get("engine_config"), "read_back": res.get("read_back")}
    pr = res.get("profile_phase") or {}
    d = ledger.ROOT / "runs" / rid / "profile" / tag  # where the ledger line says (ARC_HOME), not this checkout
    d.mkdir(parents=True, exist_ok=True)
    (d / "job_result.json").write_text(json.dumps({k: v for k, v in res.items() if k != "files"}, indent=1, default=str))
    if not isinstance(pr.get("windows"), list):  # the app's analysis failed (analysis_error): the worker's count stays
        pr["windows_recorded"], pr["windows"] = pr.get("windows"), []
    by_window = {w["meta"]["k"]: w for w in pr.get("windows") or []}
    tout = pr.get("tool_outputs") or {}
    if not pr.get("records") and tout.get("devices"):  # the tool ended the engine: the tool's report is the record
        devices = tout["devices"]
        pr["records"] = [{"scenario": chosen[0], "ended_by_tool": pr.get("ended_by_tool"), "tool": tout.get("tool"),
                          "windows": [{"k": 0, "steps": devices[0].get("steps"), "by": tout.get("tool")}]}]
        by_window[0] = {"meta": {"k": 0}, "ranks": [{"rank": d["device"], **d} for d in devices]}
    dep = res.get("deployment") or {}
    split = {"attn_dp": dep.get("attn_dp"), "cp": dep.get("cp"), "tp": dep.get("attn_tp"), "ep": dep.get("ep"),
             "chunk": (dep.get("settings") or {}).get("chunk")}
    roof = Path(p["roofline"]) if p.get("roofline") else None
    out["scenario_records"] = []
    for rec in pr.get("records") or []:
        sid = rec["scenario"]["id"]
        rec["windows"] = [{**w, "recorded": by_window.get(w.get("k"))} if w else w for w in rec.get("windows") or []]
        rec["limits"] = _profile_limits(rec, roof, split)
        if rec.get("sites_window"):  # which code launched each kernel (graphs off); sites only, never per-step times
            rec["sites"] = (by_window.get(rec["sites_window"].get("k")) or {}).get("sites")
        (d / f"{sid}.json").write_text(json.dumps(rec, indent=1, default=str))
        out["scenario_records"].append({"scenario": sid, "file": str((d / f"{sid}.json").relative_to(ledger.ROOT)),
                                        "error": rec.get("error"),
                                        "measured": "milliseconds per step by kernel group, every GPU; see the file"})
    out["records"] = sorted(p.name for p in d.glob("*.json"))
    out["analysis_error"] = pr.get("analysis_error")
    if pr.get("tool_outputs"):
        (d / "tool_outputs.json").write_text(json.dumps(pr["tool_outputs"], indent=1, default=str))
        if pr["tool_outputs"].get("kernels") is not None or pr["tool_outputs"].get("kernels_error"):
            # per-kernel bytes and FLOPs (ncu), for the classifier: names are labels; sums over the window's launches
            steps = [w.get("steps") for r in pr.get("records") or [] for w in r.get("windows") or []]
            # a kernel the tool left without numbers (NaN) is not a measurement: kept out of the rows and named, and the
            # job fails (nothing measured) or is partial (some measured), never done (Inkling run 3's D-ncu-tensor)
            prob = PP.tool_problems(pr["tool_outputs"].get("kernels") or [], pr["tool_outputs"])
            (d / "kernels.json").write_text(json.dumps({
                "tool": p.get("tool"), "metrics": list(PP.NCU_TENSOR_METRICS if p.get("tool") == "ncu-tensor" else PP.NCU_METRICS),
                "scenarios": [s["id"] for s in chosen],
                "rank": 0, "device": 0, "window_steps": steps, "kernels": prob["good"], "missing": prob["missing"],
                "tool_errors": prob["errors"], "error": pr["tool_outputs"].get("kernels_error")}, indent=1))
            if prob["missing"] or (prob["errors"] and not prob["good"]):
                why = (f"{len(prob['missing'])} kernel(s) without numbers ({', '.join(str(x)[:80] for x in prob['missing'][:3])})"
                       + (f"; the tool said: {' | '.join(prob['errors'][:2])}" if prob["errors"] else ""))
                if prob["good"]:
                    out["partial"] = {"missing": prob["missing"], "measured": len(prob["good"]), "why": why}
                else:
                    out["error"] = out.get("error") or f"the tool measured nothing: {why}"
        out["tool_outputs"] = {k: v for k, v in pr["tool_outputs"].items() if k in ("tool", "reports")}
    return out


def _profile_limits(rec: dict, roof: Path | None, split: dict) -> list[dict]:
    from arc import profile_phase as PP
    return PP.window_limits(rec, roof, split)


def job_dry(rid: str, spec: RunSpec, p: dict) -> dict:
    """CPU, no model: a job that only takes `seconds`, through the same detached path as every job (dry_app.py). Its
    files land in runs/<rid>/artifacts/dry/ as a load's do."""
    _env(rid, "dry", spec, int(p.get("timeout_s", 900)))
    if p.get("fail_import"):  # the startup watchdog's check: a container that fails at import (dry_app.py)
        os.environ["ARC_DRY_FAIL_IMPORT"] = "1"
    from infra.launcher import dry_app
    res = _call(dry_app.app, dry_app.dry, int(p.get("seconds", 120)), int(p.get("step_s", 10)), int(p.get("big_mb", 0)))
    d = _artifacts(rid, "dry")
    _keep(d, res)
    res["artifacts_dir"] = str(d.relative_to(HOME))
    return res


JOBS = {"profile": job_profile, "profile_prompts": job_profile_prompts, "hwprobe": job_hwprobe, "fetch": job_fetch, "reference": job_reference,
        "agentx": job_agentx, "resin": job_resin, "check": job_check, "servable": job_servable,
        "fetch_files": job_fetch_files, "inspect": job_inspect, "dry": job_dry}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=sorted(JOBS))
    ap.add_argument("--run", required=True)
    ap.add_argument("--params", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--attach", action="store_true",
                    help="collect the call in the job's record (<out>.apps.jsonl) instead of starting one")
    a = ap.parse_args()
    global RECORD, SUMMARY, ATTACH
    RECORD = record_of(a.out)
    SUMMARY = a.out.with_name(a.out.stem + ".summary.json")
    ATTACH = a.attach
    signal.signal(signal.SIGHUP, signal.SIG_IGN)  # a closed terminal is not a stop: the job goes on (before the handlers)
    interrupt_on_sigterm()
    _watch_parent()
    params = json.loads(a.params.read_text())
    if params.get("start_deadline_s"):  # the job's own startup deadline (detached.Watchdog), read by _env
        os.environ["ARC_JOB_START_OVERRIDE_S"] = str(int(params["start_deadline_s"]))
    t0 = time.time()
    try:
        spec = RunSpec.model_validate(params["spec"])
        log(f"{a.job} for run {a.run}: {spec.model} on {spec.hardware.count}x {spec.hardware.gpu}")
        res = JOBS[a.job](a.run, spec, params)
    except BaseException as e:  # noqa: BLE001
        res = {"error": f"{type(e).__name__}: {e}"[:4000], "traceback": traceback.format_exc()[-4000:]}
    res.setdefault("wall_minutes", round((time.time() - t0) / 60, 2))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, default=str))
    from infra.launcher import snapshot
    if (code := snapshot.current()) is not None:  # the commit(s) this job ran (infra/launcher/snapshot.py)
        res["code"] = {**code, **({"engine": json.loads(os.environ[snapshot.ENV + "_ENGINE"])}
                                  if os.environ.get(snapshot.ENV + "_ENGINE") else {})}
        a.out.write_text(json.dumps(res, indent=1, default=str))
    for call_id in CALLED:  # written down: a later driver does not collect it again (detached.attachable)
        note_event(RECORD, "collected", call_id=call_id, out=str(a.out))
    ok = not res.get("error")
    log(f"{a.job} {'done' if ok else 'FAILED: ' + str(res.get('error'))[:300]}")
    return 0 if ok else 1


def launch(argv: list[str]) -> None:
    """The command line's way in: the job runs from a snapshot of this checkout's commit, and of the engine checkout it
    measures when that is another one (infra/launcher/snapshot.py), never from a live tree; a tree with uncommitted
    changes is refused unless params give a dirty_reason. The refusal is the job's result, written to --out."""
    from infra.launcher import snapshot
    if snapshot.current() is not None:
        return
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("job")
    ap.add_argument("--params", type=Path)
    ap.add_argument("--out", type=Path)
    a, _ = ap.parse_known_args(argv)
    params = json.loads(a.params.read_text()) if a.params and a.params.exists() else {}
    if os.environ.get("ARC_DIRTY_REASON") and not params.get("dirty_reason"):
        params["dirty_reason"] = os.environ["ARC_DIRTY_REASON"]  # a launcher's own reason, for every job it starts
    src = params.get("resin_src")
    try:
        if src and Path(src).resolve() != ROOT.resolve():  # another checkout's engine: its own snapshot, in a params copy
            eng = snapshot.make(Path(src), params.get("dirty_reason"))
            params = {**params, "resin_src": eng["path"], "resin_src_checkout": src}
            snap_params = a.params.with_name(a.params.stem + ".snapshot.json")
            snap_params.write_text(json.dumps(params, indent=1, default=str))
            argv = [snap_params.resolve().as_posix() if x == str(a.params) else x for x in argv]
            os.environ[snapshot.ENV + "_ENGINE"] = json.dumps(eng)
        snapshot.run_from_snapshot("infra.launcher.job", argv, ROOT, params.get("dirty_reason"))
    except (snapshot.DirtyTree, subprocess.CalledProcessError) as e:
        res = {"error": f"refused: {e}"[:2000], "refused": True}
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(res, indent=1))
        log(f"{a.job} REFUSED: {e}"[:400])
        sys.exit(1)


if __name__ == "__main__":
    launch(sys.argv[1:])
    sys.exit(main())

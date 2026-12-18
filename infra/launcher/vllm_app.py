"""Jobs `reference` and `agentx` on the reference engine (vLLM, TP = GPU count), for any Hugging Face model.

reference  oracle: the fixed prompts in bench/oracle_prompts.jsonl that fit the model, greedy continuations, and
           teacher-forced prompt logprobs with top-K on prompt + continuation (identical ids for every candidate);
           plus the accuracy eval: a fixed GSM8K subset, greedy, prompts rendered once with the checkpoint's template
           and handed to candidates as token ids.
agentx     the official AgentX harness (or fixed ISL/OSL, or an uploaded trace) at each concurrency point.

The image is lane A's InferenceX vLLM image (infra/vllm_ref.py: same base, same agentx venv, same env), so Modal
reuses its cached layers and the AgentX corpus already warmed in arc-hf-cache. App name, GPU and timeout come from env
ARC_JOB_APP / ARC_JOB_GPU / ARC_JOB_TIMEOUT, set by infra.launcher.job before import.
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import time

import modal

from infra.launcher import outbox

PINNED_IMAGE = ("vllm/vllm-openai:v0.33.0@sha256:"
                "d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e")
# the run's reference image, pinned by digest: the orchestrator resolves it (arc/reference_engine.py: the pinned
# release, else the model's own recipe, else nightly) and passes it to every reference-engine job
VLLM_IMAGE = os.environ.get("ARC_REF_IMAGE") or PINNED_IMAGE
if "@sha256:" not in VLLM_IMAGE:
    raise SystemExit(f"reference image {VLLM_IMAGE!r} is not pinned by digest")
# the AgentX harness's own venv. The pinned image keeps its original layer (cached); newer images may ship a Python
# the harness does not support yet (vLLM nightly: 3.14; agentx-harness 1.0.14 needs < 3.14), so there the venv gets
# a uv-managed Python 3.12
AGENTX_VENV = ("python3 -m venv /opt/agentx && /opt/agentx/bin/pip install -q 'agentx-harness==1.0.14'"
               if VLLM_IMAGE == PINNED_IMAGE else
               "python3 -c 'import sys; sys.exit(sys.version_info >= (3, 14))' "
               "&& (python3 -m venv /opt/agentx && /opt/agentx/bin/pip install -q 'agentx-harness==1.0.14') "
               "|| ((command -v uv >/dev/null || python3 -m pip install -q uv || python3 -m pip install -q "
               "--break-system-packages uv) && uv venv -q --python 3.12 /opt/agentx "
               "&& uv pip install -q --python /opt/agentx/bin/python 'agentx-harness==1.0.14')")
HERE = os.path.dirname(os.path.abspath(__file__))
LIB = "/opt/arcl"
PORT = 8000
AGENTX_DIR = "/tmp/agentx"  # the agentx job's working folder in its container

app = modal.App(os.environ.get("ARC_JOB_APP", "arc-run-dev-vllm"))
hf = modal.Volume.from_name("arc-hf-cache", version=2)
results = modal.Volume.from_name("neon-arc-results", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(
        VLLM_IMAGE,
        setup_dockerfile_commands=["RUN ln -sf \"$(command -v python3)\" /usr/local/bin/python && python --version"],
    )
    .entrypoint([])
    .run_commands(AGENTX_VENV)
    .env({"HF_HOME": "/cache/hf", "HF_HUB_OFFLINE": "1", "VLLM_USE_RUST_FRONTEND": "1",
          "VLLM_ENGINE_READY_TIMEOUT_S": "7200", "PYTHONUNBUFFERED": "1",
          "ARC_REF_IMAGE": VLLM_IMAGE})  # so the container reports the image it runs, not the default
    .add_local_dir(HERE, LIB, ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_file(os.path.join(HERE, "..", "..", "arc", "agentx_metrics.py"), f"{LIB}/agentx_metrics.py")
)
GPU = os.environ.get("ARC_JOB_GPU", "H200:1")
NGPU = int(GPU.split(":")[1]) if ":" in GPU else 1
TIMEOUT = int(os.environ.get("ARC_JOB_TIMEOUT", "3600"))
# What this module reads when it is imported again inside the container: without it the container takes the defaults above
CONTAINER_ENV = {"ARC_JOB_GPU": GPU, "ARC_JOB_TIMEOUT": str(TIMEOUT)}
KW = dict(image=image, gpu=GPU, cpu=8.0 * NGPU, memory=(65536 * NGPU, 196608 * NGPU), timeout=TIMEOUT, env=CONTAINER_ENV,
          volumes={"/cache": hf, "/results": results})


def _engine() -> str:
    """The engine as it runs in this container: vLLM's own version string (a nightly's carries its commit)."""
    try:
        import vllm
        return f"vllm {vllm.__version__}"
    except Exception as e:  # noqa: BLE001
        return f"vllm (version unreadable: {type(e).__name__})"


def _engine_meta() -> dict:
    """Version and commit of the vLLM in this image, for the ledger and the report."""
    import re
    out: dict = {"engine": "vllm", "version": None, "commit": None, "image": VLLM_IMAGE}
    try:
        import vllm
        out["version"] = vllm.__version__
        m = re.search(r"\+g([0-9a-f]{7,40})", vllm.__version__)
        if m:
            out["commit"] = m.group(1)
        for mod, attr in (("vllm.version", "__commit__"), ("vllm._version", "__commit_id__")):
            try:
                c = getattr(__import__(mod, fromlist=[attr]), attr)
                if c:
                    c = str(c)
                    out["commit"] = c[1:] if c[:1] == "g" and c[1:].isalnum() else c  # setuptools-scm's g<sha>
                    break
            except Exception:  # noqa: BLE001
                pass
    except Exception as e:  # noqa: BLE001
        out["version_error"] = f"{type(e).__name__}: {e}"[:300]
    return out


def _lib():
    if LIB not in sys.path:
        sys.path.insert(0, LIB)


def _gpu_names() -> list[str]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                         text=True).stdout
    return [x.strip() for x in out.splitlines() if x.strip()]


def _snapshot(repo: str, revision: str | None) -> str:
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, revision=revision, local_files_only=True)


SERVE_FLAGS = ("--served-model-name", "--port", "--tensor-parallel-size", "--max-model-len", "--max-logprobs",
               "--gpu-memory-utilization", "--max-num-seqs", "--disable-uvicorn-access-log", "--no-enable-prefix-caching",
               "--speculative-config")
SERVE_FIELDS = {"--served-model-name": ("served_model_name", "engine"), "--port": ("port", "frontend"),
                "--tensor-parallel-size": ("tensor_parallel_size", "engine"),
                "--max-model-len": ("max_model_len", "engine"), "--max-logprobs": ("max_logprobs", "engine"),
                "--gpu-memory-utilization": ("gpu_memory_utilization", "engine"),
                "--max-num-seqs": ("max_num_seqs", "engine"),
                "--disable-uvicorn-access-log": ("disable_uvicorn_access_log", "frontend"),
                "--no-enable-prefix-caching": ("enable_prefix_caching", "engine"),
                "--speculative-config": ("speculative_config", "engine")}


def _needs_trust_remote_code(path: str) -> bool:
    """Detect checkpoints shipping custom HF tokenizer/model code (auto_map in config.json or tokenizer_config.json)."""
    for fname in ("config.json", "tokenizer_config.json"):
        fp = os.path.join(path, fname)
        if not os.path.isfile(fp):
            continue
        try:
            doc = json.load(open(fp))
            if isinstance(doc, dict) and (
                doc.get("auto_map")
                or (isinstance(doc.get("text_config"), dict) and doc["text_config"].get("auto_map"))
            ):
                return True
        except Exception:  # noqa: BLE001
            pass
    return False


def _load_tokenizer(path: str):
    """Load HF AutoTokenizer, using trust_remote_code=True when the checkpoint ships custom HF code."""
    from transformers import AutoTokenizer

    if _needs_trust_remote_code(path):
        return AutoTokenizer.from_pretrained(path, trust_remote_code=True), True
    try:
        return AutoTokenizer.from_pretrained(path), False
    except ValueError as exc:
        if "trust_remote_code" not in str(exc):
            raise
        return AutoTokenizer.from_pretrained(path, trust_remote_code=True), True


def _serve(path: str, served: str, tp: int, ctx: int, k: int, prefix_cache: bool, max_seqs: int, log_path: str,
           extra: list[str] | None = None, own_group: bool = False, env_extra: dict | None = None):
    extra = [str(x) for x in (extra or [])]  # the bar's published serving config (the model's recipe), if any
    args = ["vllm", "serve", path, "--served-model-name", served, "--port", str(PORT),
            "--tensor-parallel-size", str(tp), "--max-model-len", str(ctx), "--max-logprobs", str(k),
            "--gpu-memory-utilization", "0.90", "--disable-uvicorn-access-log"]
    if "--trust-remote-code" not in extra and _needs_trust_remote_code(path):
        args.append("--trust-remote-code")
    if "--max-num-seqs" not in extra:  # a recipe's own limit for this load wins (the fixed benchmark's reference)
        args += ["--max-num-seqs", str(max_seqs)]
    if not prefix_cache:
        args.append("--no-enable-prefix-caching")
    args += extra
    env = {k2: v for k2, v in os.environ.items() if k2 != "VLLM_USE_RUST_FRONTEND"}  # DeepSeek recipe only
    env.update(env_extra or {})  # the recipe's own environment (the DeepSeek recipe sets VLLM_USE_RUST_FRONTEND=1)
    log = open(log_path, "w")
    proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=own_group)
    proc.own_group = own_group  # _stop then stops every process of the server, so a restart finds the GPUs free
    return proc, args


def _root_cause(text: str) -> str:
    """The engine's own error from a whole server log: the engine core's ERROR lines and the last exception line that
    is not a wrapper (the API server's "Engine core initialization failed" only points back at it)."""
    import re
    lines = text.splitlines()
    wrappers = ("Engine core initialization failed", "exited rc=", "Traceback", "See root cause above")
    exc = [ln.strip() for ln in lines if re.search(r"\b[A-Za-z_][\w.]*(Error|Exception)(: |$)|Value error, ", ln)
           and not any(w in ln for w in wrappers)]
    core = [ln.strip() for ln in lines if re.search(r"(EngineCore|Worker|core\.py).*\b(ERROR|CRITICAL)\b", ln)
            and not any(w in ln for w in wrappers)]
    picked = (exc[-1:] + core[-3:]) or exc[-3:] or ["(no error line in the server log)"]
    return " | ".join(x[:400] for x in picked)


def _wait_ready(proc, log_path: str, timeout_s: float = 3600) -> float:
    import urllib.request
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            text = open(log_path, errors="replace").read()
            raise RuntimeError(f"vllm exited rc={proc.returncode}: root cause: {_root_cause(text)}\n{text[-3000:]}")
        try:
            with urllib.request.urlopen(f"http://localhost:{PORT}/health", timeout=5) as r:
                if r.status == 200:
                    return time.time() - t0
        except Exception:  # noqa: BLE001
            pass
        time.sleep(5)
    raise TimeoutError("vllm not ready")


def _stop(proc) -> None:
    if not getattr(proc, "own_group", False):
        proc.terminate()
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            proc.kill()
        return
    import signal
    for sig, wait in ((signal.SIGTERM, 60), (signal.SIGKILL, 10)):  # the group: workers outlive a killed API server
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            proc.wait(wait)
        except subprocess.TimeoutExpired:
            pass


def _npz(**arrays) -> bytes:
    import numpy as np
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def _parse_prompt_logprobs(plp: list, seq: list[int], k: int):
    import numpy as np
    n = len(seq)
    ids = np.full((n, k), -1, dtype=np.int32)
    lps = np.full((n, k), -np.inf, dtype=np.float32)
    actual = np.full(n, np.nan, dtype=np.float32)
    for t in range(1, n):
        entry = plp[t] if t < len(plp) else None
        if not entry:
            continue
        ranked = sorted(((v["rank"], int(key.split(":")[-1]), v["logprob"]) for key, v in entry.items()
                         if v.get("rank")), key=lambda x: x[0])
        for j, (_, tid, lp) in enumerate(ranked[:k]):
            ids[t, j], lps[t, j] = tid, lp
        hit = entry.get(str(seq[t])) or entry.get(f"token_id:{seq[t]}")
        if hit is not None:
            actual[t] = hit["logprob"]
    return ids, lps, actual


def _oracle_inputs(prompts: list[dict], tok, limit: int) -> tuple[list[tuple], list[dict]]:
    """The oracle's rows, as every reference engine takes them: each fixed prompt rendered once with the checkpoint's
    chat template, duplicates dropped, and a row whose prompt plus continuation is over `limit` tokens skipped with
    the reason. Returns [(prompt, ids, max_tokens)] and the skipped rows."""
    todo, seen, skipped = [], set(), []
    for p in prompts:
        text = p.get("text") or tok.apply_chat_template(p["messages"], tokenize=False, add_generation_prompt=True,
                                                        **p.get("template_kwargs", {}))
        ids = tok(text, add_special_tokens=False)["input_ids"]
        mt = int(p.get("max_tokens", 256))
        if tuple(ids) in seen:
            continue
        if len(ids) + mt > limit:
            skipped.append({"id": p["id"], "n_prompt": len(ids),
                            "why": f"with {mt} tokens to generate it is over the limit of {limit:,} tokens"})
            continue
        seen.add(tuple(ids))
        todo.append((p, ids, mt))
    return todo, skipped


GSM8K_FILE = "/cache/arc/gsm8k_test.jsonl"  # written by the weights phase (fetch_app)


def _gsm_inputs(tok, n: int, ctx: int, max_tokens: int) -> tuple[list[dict], list[list[int]], list, int]:
    """The accuracy eval's fixed GSM8K subset, rendered once with the checkpoint's template: rows, prompt ids, golds,
    and the output budget, which a short context window caps (the longest prompt plus it must fit: an engine refuses
    a request that cannot); gsm8k.json records it, so every candidate decodes with the same one."""
    import gsm8k
    gsm = [json.loads(x) for x in open(GSM8K_FILE)][:n]
    g_ids = [tok(tok.apply_chat_template(gsm8k.messages(r["question"]), tokenize=False, add_generation_prompt=True),
                 add_special_tokens=False)["input_ids"] for r in gsm]
    budget = min(max_tokens, ctx - max((len(x) for x in g_ids), default=0))
    return gsm, g_ids, [gsm8k.gold(r["answer"]) for r in gsm], budget


@app.function(**KW)
@outbox.durable(results, "/results")
def reference(repo: str, revision: str | None, tp: int, ctx: int, prompts: list[dict], k: int = 20,
              max_prompt_tokens: int = 40_000, gsm_n: int = 200, gsm_max_tokens: int = 2048, ab: bool = True,
              skip_gsm: bool = False, evals: list[dict] | None = None, serve_extra: list[str] | None = None,
              serve_env: dict | None = None, gsm_prefix_n: int | None = None) -> dict:
    """Oracle + accuracy on the reference engine. Returns the oracle rows and GSM8K prompts as files (bytes).
    serve_extra / serve_env: the model's own serving arguments from its recipe, without its drafter or per-load limits
    (arc/fixed_benchmark.py oracle_server), for a model vLLM serves only with them."""
    _lib()
    import concurrent.futures as cf

    import httpx
    import evals as evals_mod
    import gsm8k
    from transformers import AutoTokenizer

    t0 = time.time()
    path = _snapshot(repo, revision)
    tok, needs_trust = _load_tokenizer(path)
    out_dir = f"/tmp/ref"
    os.makedirs(out_dir, exist_ok=True)
    log_path = f"{out_dir}/server.log"
    ref_extra = list(serve_extra or [])
    if needs_trust and "--trust-remote-code" not in ref_extra:
        ref_extra.append("--trust-remote-code")
    proc, args = _serve(path, repo, tp, ctx, k, prefix_cache=False, max_seqs=128, log_path=log_path,
                        extra=ref_extra, env_extra=serve_env)
    meta: dict = {"engine": _engine(), "image": VLLM_IMAGE, "gpus": _gpu_names(), "serve_args": args[3:],
                  "model_path": path, "k": k}
    outbox.watch(meta)
    outbox.mirror(log_path)
    outbox.mirror_dir(out_dir)
    files: dict[str, bytes] = {}
    try:
        meta["ready_s"] = round(_wait_ready(proc, log_path))
        print(f"[reference] vllm ready in {meta['ready_s']} s", flush=True)
        url = f"http://localhost:{PORT}/v1/completions"
        rows, seqs = [], []
        todo, skipped = _oracle_inputs(prompts, tok, min(max_prompt_tokens, ctx))
        with httpx.Client(timeout=3600) as c:
            for p, ids, mt in todo:
                g = c.post(url, json={"model": repo, "prompt": ids, "max_tokens": mt, "temperature": 0.0,
                                      "logprobs": 1, "return_tokens_as_token_ids": True}).json()
                ch = g["choices"][0]
                gen = [int(t.split(":")[-1]) for t in (ch.get("logprobs") or {}).get("tokens") or []]
                seq = ids + gen
                s = c.post(url, json={"model": repo, "prompt": seq, "max_tokens": 1, "temperature": 0.0,
                                      "prompt_logprobs": k}).json()
                plp = s["choices"][0]["prompt_logprobs"]
                tid, lps, actual = _parse_prompt_logprobs(plp, seq, k)
                i = len(rows)
                seqs.append((i, seq))
                import numpy as np
                files[f"oracle/row{i}.npz"] = _npz(ids=tid, lps=lps, actual=actual,
                                                   tokens=np.asarray(seq, dtype=np.int32), n_prompt=len(ids))
                rows.append({"index": i, "id": p["id"], "n_prompt": len(ids), "n_gen": len(gen),
                             "finish": ch.get("finish_reason"), "text": ch.get("text", "")[:400]})
                print(f"[reference] oracle {p['id']}: {len(ids)}+{len(gen)} tokens", flush=True)
        meta["prompts"] = len(rows)
        meta["skipped"] = skipped
        # accuracy: a fixed GSM8K subset
        gsm, g_ids, golds, gsm_max_tokens = _gsm_inputs(tok, 0 if skip_gsm else gsm_n, ctx, gsm_max_tokens)

        def one(ids):
            with httpx.Client(timeout=3600) as c2:
                r = c2.post(url, json={"model": repo, "prompt": ids, "max_tokens": gsm_max_tokens,
                                       "temperature": 0.0, "logprobs": 1, "return_tokens_as_token_ids": True}).json()
            ch = r["choices"][0]
            gen = [int(t.split(":")[-1]) for t in (ch.get("logprobs") or {}).get("tokens") or []]
            return gen, ch.get("finish_reason")

        tg = time.time()
        with cf.ThreadPoolExecutor(64) as ex:
            outs = list(ex.map(one, g_ids))
        texts = [tok.decode(g, skip_special_tokens=False) for g, _ in outs]
        acc = gsm8k.score(golds, texts)
        acc["seconds"] = round(time.time() - tg, 1)
        acc["truncated"] = sum(f == "length" for _, f in outs)
        meta["accuracy"] = {k2: v for k2, v in acc.items() if k2 != "correct"}
        if gsm_prefix_n:
            meta["accuracy_full"] = acc
            meta["accuracy"] = gsm8k.score(golds[:gsm_prefix_n], texts[:gsm_prefix_n])
        print(f"[reference] gsm8k {acc['acc']} on {acc['n']} ({acc['truncated']} truncated)", flush=True)
        files["gsm8k.json"] = json.dumps({"n": len(gsm), "max_tokens": gsm_max_tokens, "prompt_ids": g_ids,
                                          "golds": golds, "ref_correct": acc["correct"],
                                          "ref_texts": [t[-600:] for t in texts]}).encode()
        # the other evals (infra/launcher/evals.py): rendered here once, answered greedily, scored row by row
        ev_sets, meta["evals"] = [], []
        for es in evals or []:
            kept, ids_list, ev_skipped = [], [], []
            for r in es["rows"]:
                text = tok.apply_chat_template(evals_mod.messages(r), tokenize=False, add_generation_prompt=True,
                                               **evals_mod.template_kwargs(r))
                ids = tok(text, add_special_tokens=False)["input_ids"]
                if len(ids) + int(r["max_tokens"]) > ctx:
                    ev_skipped.append({"id": r["id"], "n_prompt": len(ids), "why": f"over the context of {ctx:,}"})
                    continue
                kept.append(r)
                ids_list.append(ids)

            def one_ev(item):
                ids, mt = item
                with httpx.Client(timeout=3600) as c2:
                    r2 = c2.post(url, json={"model": repo, "prompt": ids, "max_tokens": mt, "temperature": 0.0,
                                            "logprobs": 1, "return_tokens_as_token_ids": True}).json()
                return [int(t.split(":")[-1]) for t in (r2["choices"][0].get("logprobs") or {}).get("tokens") or []]

            te = time.time()
            with cf.ThreadPoolExecutor(64) as ex:
                gens = list(ex.map(one_ev, [(ids, int(r["max_tokens"])) for ids, r in zip(ids_list, kept)]))
            ev_texts = [tok.decode(g, skip_special_tokens=False) for g in gens]
            sc = {**evals_mod.score(es["name"], kept, ev_texts), "seconds": round(time.time() - te, 1),
                  "skipped": ev_skipped}
            meta["evals"].append(sc)
            ev_sets.append({"name": es["name"], "rows": kept, "prompt_ids": ids_list, "ref_correct": sc["correct"],
                            "ref_texts": [t[-600:] for t in ev_texts], "skipped": ev_skipped})
            print(f"[reference] eval {es['name']} {sc['acc']} on {sc['n']} ({len(ev_skipped)} skipped)", flush=True)
        if ev_sets:
            files["evals.json"] = json.dumps({"sets": ev_sets}).encode()
        files["oracle.json"] = json.dumps({"engine": meta["engine"], "k": k, "rows": rows, "skipped": skipped,
                                           "model_path": path, "base_vocab": int(tok.vocab_size),
                                           "ab": bool(ab)}).encode()
        if ab:  # the reference's own A/B: a fresh server re-scores the same sequences, concurrently (batch noise too)
            _stop(proc)
            log_b = f"{out_dir}/server_b.log"
            proc, _ = _serve(path, repo, tp, ctx, k, prefix_cache=False, max_seqs=128, log_path=log_b)
            meta["ready_b_s"] = round(_wait_ready(proc, log_b))

            def score_b(item):
                i, seq = item
                with httpx.Client(timeout=3600) as c3:
                    s2 = c3.post(url, json={"model": repo, "prompt": seq, "max_tokens": 1, "temperature": 0.0,
                                            "prompt_logprobs": k}).json()
                return i, _parse_prompt_logprobs(s2["choices"][0]["prompt_logprobs"], seq, k)

            import numpy as np
            with cf.ThreadPoolExecutor(8) as ex:
                for i, (tid_b, lps_b, act_b) in ex.map(score_b, seqs):
                    files[f"oracle_b/row{i}.npz"] = _npz(ids=tid_b, lps=lps_b, actual=act_b)
            print(f"[reference] A/B pass: {len(seqs)} rows re-scored on a fresh server, concurrently", flush=True)
    finally:
        _stop(proc)
        try:
            files["server.log"] = open(log_path, "rb").read()[-2_000_000:]
        except OSError:
            pass
    meta["minutes"] = round((time.time() - t0) / 60, 2)
    meta["files"] = files
    return meta


@app.function(**KW)
def reference_hf(repo: str, revision: str | None, tp: int, ctx: int, prompts: list[dict], k: int = 20,
                 max_prompt_tokens: int = 40_000, gsm_n: int = 200, gsm_max_tokens: int = 2048, ab: bool = True,
                 skip_gsm: bool = False, row_tokens: int = 16_384, ab_budget: int = 32_768,
                 gsm_batch: int = 32, gsm_prefix_n: int | None = None) -> dict:
    """The oracle and accuracy on Hugging Face Transformers (hf_ref), for a model no vLLM build loads; the same files
    as `reference`. A row is at most row_tokens long (its logits exist at once); pass B re-scores the rows padded
    together in batches of at most ab_budget tokens, the reference's own noise band. More than one GPU: the model is
    split across them with device_map="auto" (needs accelerate in the image)."""
    _lib()
    import gsm8k
    import hf_ref
    import numpy as np
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    path = _snapshot(repo, revision)
    tok, needs_trust = _load_tokenizer(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype="auto", device_map="auto" if tp > 1 else None,
                                                 trust_remote_code=needs_trust)
    model = (model if tp > 1 else model.to("cuda")).eval()
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    e = model.generation_config.eos_token_id
    eos = {int(x) for x in (e if isinstance(e, list) else [e, tok.eos_token_id]) if x is not None}
    meta: dict = {"engine": f"transformers {transformers.__version__}", "image": VLLM_IMAGE, "gpus": _gpu_names(),
                  "model_path": path, "k": k, "torch": torch.__version__, "dtype": str(model.dtype),
                  "row_tokens": row_tokens, "ready_s": round(time.time() - t0)}
    files: dict[str, bytes] = {}
    todo, skipped = _oracle_inputs(prompts, tok, min(max_prompt_tokens, ctx, row_tokens))
    rows, seqs = [], []
    for p, ids, mt in todo:
        (gen, finish), = hf_ref.generate(model, [ids], mt, pad, eos)
        seq = ids + gen
        (tid, lps, actual), = hf_ref.score(model, [seq], k, pad)
        i = len(rows)
        seqs.append(seq)
        files[f"oracle/row{i}.npz"] = _npz(ids=tid, lps=lps, actual=actual, tokens=np.asarray(seq, dtype=np.int32),
                                           n_prompt=len(ids))
        rows.append({"index": i, "id": p["id"], "n_prompt": len(ids), "n_gen": len(gen), "finish": finish,
                     "text": tok.decode(gen)[:400]})
        print(f"[reference_hf] oracle {p['id']}: {len(ids)}+{len(gen)} tokens", flush=True)
    meta["prompts"] = len(rows)
    meta["skipped"] = skipped
    gsm, g_ids, golds, gsm_max_tokens = _gsm_inputs(tok, 0 if skip_gsm else gsm_n, ctx, gsm_max_tokens)
    tg = time.time()
    outs = hf_ref.generate(model, g_ids, gsm_max_tokens, pad, eos, batch=gsm_batch)
    texts = [tok.decode(g, skip_special_tokens=False) for g, _ in outs]
    acc = gsm8k.score(golds, texts)
    acc["seconds"] = round(time.time() - tg, 1)
    acc["truncated"] = sum(f == "length" for _, f in outs)
    meta["accuracy"] = {k2: v for k2, v in acc.items() if k2 != "correct"}
    if gsm_prefix_n:
        meta["accuracy_full"] = acc
        meta["accuracy"] = gsm8k.score(golds[:gsm_prefix_n], texts[:gsm_prefix_n])
    print(f"[reference_hf] gsm8k {acc['acc']} on {acc['n']} ({acc['truncated']} truncated)", flush=True)
    files["gsm8k.json"] = json.dumps({"n": len(gsm), "max_tokens": gsm_max_tokens, "prompt_ids": g_ids,
                                      "golds": golds, "ref_correct": acc["correct"],
                                      "ref_texts": [t[-600:] for t in texts]}).encode()
    files["oracle.json"] = json.dumps({"engine": meta["engine"], "k": k, "rows": rows, "skipped": skipped,
                                       "model_path": path, "base_vocab": int(tok.vocab_size), "ab": bool(ab)}).encode()
    if ab:  # pass B: the same sequences padded together (other shapes and kernels): this reference's own noise
        groups = hf_ref.batches([len(s) for s in seqs], ab_budget)
        for g in groups:
            for i, (tid_b, lps_b, act_b) in zip(g, hf_ref.score(model, [seqs[i] for i in g], k, pad)):
                files[f"oracle_b/row{i}.npz"] = _npz(ids=tid_b, lps=lps_b, actual=act_b)
        meta["ab"] = {"method": "pass B: rows padded together", "batches": len(groups),
                      "alone": sum(len(g) == 1 for g in groups)}
        print(f"[reference_hf] A/B pass: {len(seqs)} rows in {len(groups)} padded batches", flush=True)
    meta["minutes"] = round((time.time() - t0) / 60, 2)
    meta["files"] = files
    return meta


@app.function(**KW)
@outbox.durable(results, "/results")
def agentx(repo: str, revision: str | None, tp: int, ctx: int, conc: list[int], duration: int, mode: str,
           workload: dict, trace_text: str | None = None, serve_args: list[str] | None = None,
           reliability: dict | None = None, serve_env: dict | None = None) -> dict:
    """The reference engine under the load harness, one point per concurrency (loadgen.run_point: health checks, a
    deadline per load, at most reliability.server_restarts restarts of the server)."""
    _lib()
    import loadgen
    import points

    t0 = time.time()
    path = _snapshot(repo, revision)
    out_dir = AGENTX_DIR
    os.makedirs(out_dir, exist_ok=True)
    trace_file = None
    if trace_text:
        trace_file = f"{out_dir}/trace.jsonl"
        open(trace_file, "w").write(trace_text)
    meta: dict = {"engine": _engine(), "image": VLLM_IMAGE, "gpus": _gpu_names(), "points": [], "files": {}}
    outbox.watch(meta)  # each load's point and files reach the volume as they land (infra/launcher/outbox.py)
    outbox.mirror_dir(out_dir)  # and the whole folder (every harness file whatever its size), checked by a manifest
    if workload.get("kind", "agentx") == "agentx":
        meta["datasets"] = loadgen.datasets_ready()
    logs: list[str] = []

    def start(n: int):
        log_path = f"{out_dir}/server.log" if n == 0 else f"{out_dir}/server.restart-{n}.log"
        logs.append(log_path)
        outbox.mirror(log_path)
        proc, args = _serve(path, repo, tp, ctx, 20, prefix_cache=True, max_seqs=max(16, 2 * max(conc)),
                            log_path=log_path, extra=serve_args, own_group=True, env_extra=serve_env)
        meta.setdefault("serve_args", args[3:])
        meta.setdefault("serve_env", serve_env or {})
        first = float((serve_env or {}).get("VLLM_ENGINE_READY_TIMEOUT_S") or 3600)  # a recipe's own start-up limit
        try:  # a restart may take twice the first start, at least 10 minutes: not the first start's hour
            return proc, _wait_ready(proc, log_path, first if n == 0 else max(600.0, 2 * (srv.ready_s or 0)))
        except BaseException:
            _stop(proc)
            raise

    base = f"http://localhost:{PORT}"
    spans = _OtlpReceiver(f"{out_dir}/otlp_spans.bin") if "--otlp-traces-endpoint" in (serve_args or []) else None
    srv = loadgen.Server(start, _stop, f"{base}/health", [f"{base}/health", f"{base}/v1/models"], reliability)
    try:
        meta["ready_s"] = round(srv.start())
        print(f"[agentx] vllm ready in {meta['ready_s']} s", flush=True)
        for c in conc:
            def argv(d: str, c: int = c) -> list[str]:
                return loadgen.argv(url=base, model=repo, tokenizer=path, conc=c, duration=duration, mode=mode,
                                    workload=workload, context=ctx, out_dir=f"{d}/aiperf_artifacts",
                                    metrics_url=f"{base}/metrics", trace_file=trace_file)

            def measure(d: str, r: dict, c: int = c) -> dict:
                return points.point(__import__("pathlib").Path(f"{d}/aiperf_artifacts"), engine="vllm", conc=c,
                                    gpus=tp, mode=mode, duration_s=duration, gpu_names=meta["gpus"], stdout=r["stdout"],
                                    **loadgen.schedule(workload, trace_file))

            pt = loadgen.run_point(srv, c, f"{out_dir}/c{c}", argv, measure, duration_s=duration,
                                   container_end=t0 + TIMEOUT,
                                   env_extra={"AIPERF_REQUIRED_SERVER_METRIC_PREFIX": "vllm:"},
                                   live={"engine": "vllm", "metrics_url": f"{base}/metrics",
                                         "publish": outbox.live})  # a snapshot every 3 min (live_load.py)
            meta["points"].append(pt)
            print(f"[agentx] c{c}: {json.dumps({k2: pt.get(k2) for k2 in ('p90_intvty', 'tput_per_gpu', 'p90_ttft', 'requests', 'errors', 'valid', 'after_restart')})}",
                  flush=True)
            meta["files"].update(loadgen.collect_point(out_dir, c, pt))
    finally:
        srv.stop()
        if spans is not None:  # the server is down: every span it exported is in; decoded for the time accounting
            meta["otlp_spans"] = spans.close(f"{out_dir}/spans.jsonl")
        meta["server_failures"], meta["server_restarts"] = srv.failures, srv.restarts
        for log_path in logs:
            try:
                meta["files"][os.path.basename(log_path)] = open(log_path, "rb").read()[-2_000_000:]
            except OSError:
                pass
    meta["minutes"] = round((time.time() - t0) / 60, 2)
    return meta


@app.function(image=image, cpu=2, memory=8192, timeout=1200, volumes={"/cache": hf})
def servable(repo: str, revision: str | None, need_files: list[str] | None = None) -> dict:
    """CPU preflight: does this image's vLLM load the model? The same calls `vllm serve` makes before it touches a
    GPU: its config loader (Transformers must know the model type, or vLLM must register a config for it) and its
    model registry (a model class for one of the config's architectures). Reads the checkpoint already cached by the
    weights phase; no GPU, no weights loaded."""
    meta = _engine_meta()
    try:
        path = _snapshot(repo, revision)
    except Exception as e:  # noqa: BLE001
        return {**meta, "ok": False, "cause": f"checkpoint not in the cache: {type(e).__name__}: {e}"[:400]}
    meta["missing_files"] = [f for f in (need_files or []) if not os.path.exists(os.path.join(path, f))]
    try:
        from vllm.transformers_utils.config import get_config
        cfg = get_config(path, trust_remote_code=False)
    except Exception as e:  # noqa: BLE001
        msg = " ".join(str(e).split())
        return {**meta, "ok": False, "stage": "config", "cause": f"{type(e).__name__}: {msg}"[:600]}
    archs = list(getattr(cfg, "architectures", None) or [])
    try:
        from vllm.model_executor.models import ModelRegistry
        supported = set(ModelRegistry.get_supported_archs())
    except Exception as e:  # noqa: BLE001
        return {**meta, "ok": False, "stage": "registry", "cause": f"{type(e).__name__}: {e}"[:400],
                "model_type": getattr(cfg, "model_type", None), "architectures": archs}
    ok = any(a in supported for a in archs)
    base = {**meta, "model_type": getattr(cfg, "model_type", None), "architectures": archs}
    if not ok:
        return {**base, "ok": False, "stage": "registry",
                "cause": f"vLLM {meta.get('version')} loads the config but has no model class for {archs}"}
    # the flags the reference jobs pass to `vllm serve` (_serve) must all still exist in this build
    helptext, tried = "", []
    for argv in (["vllm", "serve", "--help=all"], ["vllm", "serve", "--help"],
                 ["python3", "-m", "vllm.entrypoints.cli.main", "serve", "--help=all"]):
        try:
            r = subprocess.run(argv, capture_output=True, text=True, timeout=300)
            helptext = (r.stdout or "") + (r.stderr or "")
        except Exception as e:  # noqa: BLE001
            helptext = f"{type(e).__name__}: {e}"
        tried.append(" ".join(argv[1:]))
        if "--max-model-len" in helptext:
            break
    py = subprocess.run(["/opt/agentx/bin/python", "--version"], capture_output=True, text=True).stdout.strip()
    if "--max-model-len" in helptext:
        missing, how = [f for f in SERVE_FLAGS if f not in helptext], "vllm serve --help"
    else:  # without a GPU the CLI may not start (nightly imports vllm._C); its argument dataclasses still import
        fields = _arg_fields()
        if not fields["engine"]:  # neither: say so, don't guess
            return {**base, "ok": True, "stage": "registry", "agentx_python": py, "flags_checked": False,
                    "flags_note": f"could not read vllm serve's flags ({'; '.join(tried)}): {helptext[-300:]}",
                    "cause": None}
        names = fields["engine"] | fields["frontend"]
        checkable = [f for f in SERVE_FLAGS if fields["frontend"] or SERVE_FIELDS[f][1] == "engine"]
        missing = [f for f in checkable if SERVE_FIELDS[f][0] not in names]
        how = "vLLM's argument dataclasses" + ("" if fields["frontend"] else " (engine flags only)")
    base["flags_checked"] = how
    if missing:
        return {**base, "ok": False, "stage": "flags", "agentx_python": py,
                "cause": f"vllm serve in this build has no {', '.join(missing)} (the reference jobs pass them)"}
    return {**base, "ok": True, "stage": "flags", "agentx_python": py, "cause": None}


@app.function(image=image, cpu=2, memory=8192, timeout=1200, volumes={"/cache": hf})
def servable_hf(repo: str, revision: str | None) -> dict:
    """CPU preflight of the Transformers reference (hf_ref.servable) in this image, on the cached checkpoint."""
    _lib()
    import hf_ref
    try:
        path = _snapshot(repo, revision)
    except Exception as e:  # noqa: BLE001
        return {"engine": "transformers", "ok": False, "cause": f"checkpoint not in the cache: {type(e).__name__}: {e}"[:400]}
    return {**hf_ref.servable(path), "image": VLLM_IMAGE}


class _OtlpReceiver:
    """vLLM's per-request spans (--otlp-traces-endpoint, OTLP over HTTP/protobuf) received in the job's container: each
    export request is appended as it arrives (length-prefixed, never parsed on the way in), and decoded at the end into
    one JSON line per span (name, start and end, every attribute: queue, prefill, decode, TTFT, e2e, request id)."""

    def __init__(self, path: str, port: int = 4318):
        import http.server
        import struct
        import threading
        self.path, self.lock, self.count = path, threading.Lock(), 0
        self.fh = open(path, "ab")
        me = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802 - http.server's name
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if (self.headers.get("Content-Encoding") or "").lower() == "gzip":
                    import gzip
                    body = gzip.decompress(body)
                with me.lock:
                    me.fh.write(struct.pack("<I", len(body)) + body)
                    me.fh.flush()
                    me.count += 1
                self.send_response(200)
                self.send_header("Content-Type", "application/x-protobuf")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *a):
                pass
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)  # fixed_benchmark.OTLP_URL
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self, out: str) -> dict:
        import struct
        self.server.shutdown()
        with self.lock:
            self.fh.close()
        spans, err = 0, None
        try:
            from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
            from google.protobuf.json_format import MessageToDict
            with open(self.path, "rb") as fh, open(out, "w") as w:
                while head := fh.read(4):
                    req = ExportTraceServiceRequest.FromString(fh.read(struct.unpack("<I", head)[0]))
                    for rs in req.resource_spans:
                        for ss in rs.scope_spans:
                            for sp in ss.spans:
                                d = MessageToDict(sp, preserving_proto_field_name=True)
                                attrs = {a["key"]: next(iter(a.get("value", {}).values()), None)
                                         for a in d.get("attributes", [])}
                                w.write(json.dumps({"name": d.get("name"), "start_ns": int(d.get("start_time_unix_nano", 0)),
                                                    "end_ns": int(d.get("end_time_unix_nano", 0)), "attributes": attrs}) + "\n")
                                spans += 1
        except Exception as e:  # noqa: BLE001 - the raw file still comes home and can be decoded there
            err = f"{type(e).__name__}: {e}"[:300]
        return {"exports": self.count, "spans": spans, "raw": os.path.basename(self.path), "error": err}


@app.function(image=image, cpu=2, memory=4096, timeout=900)
def capture_support() -> dict:
    """CPU: what this image's vLLM can report per request without changing how it serves (the fixed-benchmark capture,
    docs/benchmark_fixed.md): whether `--enable-prompt-tokens-details` and `--otlp-traces-endpoint` are flags it parses,
    whether OpenTelemetry is installed, and every place the package reads the two settings or the Rust frontend
    switch (file:line and the line), so a person can see what each one touches."""
    import importlib.util
    import pathlib
    import re
    out = {**_engine_meta(), "image": VLLM_IMAGE, "fields": {}, "otel": {}, "reads": {}}
    f = _arg_fields()
    for name in ("enable_prompt_tokens_details", "otlp_traces_endpoint", "collect_detailed_traces"):
        out["fields"][name] = name in f["frontend"] or name in f["engine"]
    for mod in ("opentelemetry.sdk.trace", "opentelemetry.exporter.otlp.proto.grpc.trace_exporter",
                "opentelemetry.exporter.otlp.proto.http.trace_exporter"):
        try:
            out["otel"][mod] = importlib.util.find_spec(mod) is not None
        except Exception as e:  # noqa: BLE001
            out["otel"][mod] = f"{type(e).__name__}: {e}"[:200]
    import vllm
    root = pathlib.Path(vllm.__file__).parent
    pat = re.compile(r"enable_prompt_tokens_details|otlp_traces_endpoint|VLLM_USE_RUST_FRONTEND|rust_frontend")
    for p in sorted(root.rglob("*.py")):
        try:
            lines = p.read_text(errors="replace").splitlines()
        except OSError:
            continue
        for i, line in enumerate(lines, 1):
            m = pat.search(line)
            if m:
                out["reads"].setdefault(m.group(0), []).append(f"{p.relative_to(root)}:{i}: {line.strip()[:160]}")
    for name in ("enable_prompt_tokens_details", "otlp_traces_endpoint"):  # FrontendArgs moved between releases
        if not out["fields"].get(name):
            out["fields"][name] = any("cli_args.py" in x and f"{name}:" in x for x in out["reads"].get(name, []))
    # the Rust frontend (VLLM_USE_RUST_FRONTEND=1) serves HTTP from its own binary: what serve.py hands it, and which of
    # the capture's words the binary contains (a word absent is a feature it cannot have; one present is not proof)
    serve = root / "entrypoints" / "cli" / "serve.py"
    lines = serve.read_text(errors="replace").splitlines() if serve.exists() else []
    out["serve_rust"] = [f"{i}: {ln.rstrip()[:180]}" for i, ln in enumerate(lines, 1)
                         if any(w in ln for w in ("rust", "binary", "argv", "args", "otlp", "prompt_tokens"))][:120]
    try:
        import vllm.envs as envs
        path = getattr(envs, "VLLM_RUST_FRONTEND_PATH", None)
    except Exception as e:  # noqa: BLE001
        path = f"{type(e).__name__}: {e}"
    out["rust_frontend_path"] = path
    words = [b"prompt_tokens_details", b"cached_tokens", b"enable-prompt-tokens-details", b"enable_prompt_tokens_details",
             b"otlp", b"traces", b"time_in_queue", b"opentelemetry"]
    if isinstance(path, str) and pathlib.Path(path).is_file():
        data = pathlib.Path(path).read_bytes()
        out["rust_binary"] = {"bytes": len(data), "has": {w.decode(): data.count(w) for w in words}}
    return out


def _arg_fields() -> dict:
    """Field names of vLLM's engine and frontend argument dataclasses (the source of `vllm serve`'s flags)."""
    out: dict = {"engine": set(), "frontend": set()}
    try:
        from vllm.engine.arg_utils import AsyncEngineArgs
        out["engine"] = set(getattr(AsyncEngineArgs, "__dataclass_fields__", {}) or {})
    except Exception:  # noqa: BLE001
        pass
    try:
        from vllm.entrypoints.openai.cli_args import FrontendArgs
        out["frontend"] = set(getattr(FrontendArgs, "__dataclass_fields__", {}) or {})
    except Exception:  # noqa: BLE001
        pass
    return out


@app.function(image=image, cpu=2, memory=4096, timeout=900, volumes={"/cache": hf})
def check() -> dict:
    """CPU: the image, the agentx venv's pinned packages, the corpus offline, the GSM8K file."""
    _lib()
    import loadgen
    freeze = subprocess.run(["/opt/agentx/bin/pip", "freeze"], capture_output=True, text=True).stdout
    try:
        ds = loadgen.datasets_ready()
    except Exception as e:  # noqa: BLE001
        ds = {"error": str(e)[:500]}
    py = subprocess.run(["/opt/agentx/bin/python", "--version"], capture_output=True, text=True).stdout.strip()
    return {"agentx_python": py, "agentx_freeze": freeze, "datasets": ds,
            "gsm8k": os.path.exists("/cache/arc/gsm8k_test.jsonl")}

"""Which template-engine runner serves a model on a given GPU: Resin's own registry plus the stack's ports.

Pure Python: reads engine/resin/deploy/models.py (which has no torch, CUDA or Modal imports) and its validate_gpu
rule, without importing torch. Falls back to an AST read if that import ever grows heavier.

    resin_runner("openai/gpt-oss-20b", "H200", 1)
    -> {"supported": True, "name": "gpt-oss-20b", "family": "gpt_oss", "revision": "6cee5e81...", "standins": [],
        "reason": ...}   (standins: ops that run a labelled stand-in on that GPU, deploy.models.kernel_plan)
"""
from __future__ import annotations

import ast
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESIN = ROOT / "engine" / "resin"

# The engine job runs the layout the orchestrator saved when the run's engine phase started (mapped by
# infra/launcher/layout.py), or refuses it before any GPU work; the run's controls read this to tell the owner so.
LAYOUT_FROM_PLAN = True

# Ports the stack has built itself (not in Resin's upstream registry).
PORTS = [
    {"repo": "deepseek-ai/DeepSeek-V4.1-Flash", "gpus": ("H200",), "count": 4, "name": "deepseek-v41-hopper",
     "family": "deepseek_v41", "runner": "lane A Hopper port", "where": "infra/h200 (ADP4 x EP4, stage 1)"},
    {"repo": "Qwen/Qwen4-35B-A3B-FP8", "gpus": ("H100",), "count": 1, "name": "qwen4-35b-a3b-fp8",
     "family": "qwen4", "runner": "H100 96GB PLE-offload port",
     "where": "engine/resin/models/cuda/resin_models_cuda/qwen4"},
]


# Engine metadata the merge gate reads (arc/review.py): source paths, relative to the repository root, whose changes
# reach the KV cache or captured CUDA graphs, so a change to any of them needs a negative control. Resin's model code
# runs inside captured decode graphs, so all of it counts; so do the CUDA backend, the KV resources and the planner
# that sizes them. Read from engine/resin (2026-12-02); extend it when the engine grows such code elsewhere.
ENGINE_META = {
    "resin": {"kv_graph_paths": [
        "engine/resin/crates/resin-core/src/resources/**",
        "engine/resin/crates/resin-core/src/scheduler.rs",
        "engine/resin/crates/resin-core/src/planning.rs",
        "engine/resin/crates/resin-core/src/batch.rs",
        "engine/resin/crates/resin-core/src/engine.rs",
        "engine/resin/crates/resin-py/src/cache*.rs",
        "engine/resin/resin/backend/cuda/**",
        "engine/resin/resin/*cache*.py",
        "engine/resin/models/cuda/resin_models_cuda/**",
        "engine/resin/models/mlx/resin_models_mlx/**",
    ]},
}


def _specs(resin: Path = RESIN) -> list[dict]:
    """Every Resin registry entry as {name, repo, revision, family, gpu, world_size, backend, supported_gpus}."""
    try:
        sys.path.insert(0, str(resin))
        saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "deploy" or k.startswith("deploy.")}
        try:
            models = importlib.import_module("deploy.models")
            out = []
            plan = getattr(models, "kernel_plan", None)  # engines before the kernel table have none
            for name, s in models.MODEL_SPECS.items():
                supported, standins = [], {}
                for gpu in ("H100", "H200", "B200", "B300", "A100-80GB", "RTX-PRO-6000", "L40S", s.gpu):
                    try:
                        models.validate_gpu(s, gpu)
                        supported.append(gpu)
                        standins[gpu] = plan(s, gpu)["standins"] if plan else []
                    except ValueError:
                        pass
                out.append({"name": name, "repo": s.repo_id, "revision": s.revision, "family": s.family,
                            "gpu": s.gpu, "world_size": s.world_size, "backend": s.backend,
                            "context_length": s.context_length, "supported_gpus": sorted(set(supported)),
                            # per GPU: ops that run a labelled stand-in there (each a lever), from kernel_plan
                            "standins": standins,
                            # the preset's own layout and engine settings: what runs when the run has no plan
                            "topology": {"world_size": s.world_size, "attn_dp": s.attn_dp, "attn_tp": s.attn_tp,
                                         "ep": s.ep, "cp": 1},
                            "engine": {"max_batch": s.max_batch_size, "chunk": s.prefill_chunk_size,
                                       "gmu": s.gpu_memory_utilization},
                            # what the preset's runner reads from the checkpoint (a bundled drafter included)
                            "patterns": list(s.checkpoint.patterns),
                            "required_files": list(s.checkpoint.required_files)})
            return out
        finally:
            for k in [k for k in sys.modules if k == "deploy" or k.startswith("deploy.")]:
                sys.modules.pop(k)
            sys.modules.update(saved)
            sys.path.remove(str(resin))
    except Exception:  # noqa: BLE001 - fall back to a static read
        return _specs_ast(resin)


def _specs_ast(resin: Path) -> list[dict]:
    """Coarse fallback: repo ids and GPUs from string literals in deploy/models.py (no validate_gpu rule)."""
    tree = ast.parse((resin / "deploy" / "models.py").read_text())
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "ModelSpec":
            kw = {k.arg: k.value for k in node.keywords}
            name = kw.get("name")
            gpu = kw.get("gpu")
            if isinstance(name, ast.Constant) and isinstance(gpu, ast.Constant):
                out.append({"name": name.value, "repo": None, "revision": None, "family": None, "gpu": gpu.value,
                            "world_size": 1, "backend": "cuda", "context_length": None,
                            "supported_gpus": [gpu.value]})
    return out


def parallel_capabilities(family: str | None, resin: Path = RESIN) -> dict | None:
    """What a model family's engine code declares it can be split by: {"attn_dp", "attn_tp", "cp", "ep", "expert_tp"}, read
    from its source. None when it declares nothing that can be read."""
    f = resin / "models" / "cuda" / "resin_models_cuda" / str(family) / "cuda.py"
    try:
        tree = ast.parse(f.read_text())
    except (OSError, SyntaxError):
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "ParallelismCapabilities":
            return {k: False for k in ("attn_dp", "attn_tp", "cp", "ep", "expert_tp")} | {
                k.arg: bool(k.value.value) for k in node.keywords if isinstance(k.value, ast.Constant)}
    return None


def _norm(repo: str) -> str:
    return repo.strip().lower()


def resin_runner(model: str, gpu: str, count: int, resin: Path = RESIN) -> dict:
    """Is there a runner for `model` on `count` x `gpu`? Resin's registry first, then the stack's own ports.
    `resin`: the engine/resin of the checkout being measured (a port lane registers its runner on its own branch)."""
    gpu = gpu.upper()
    want = _norm(model)
    specs = [s for s in _specs(resin) if s["repo"] and _norm(s["repo"]) == want and s["backend"] == "cuda"]
    for p in PORTS:  # a port the engine source has no preset for yet
        if not specs and _norm(p["repo"]) == want:
            if gpu in p["gpus"] and count == p["count"]:
                return {"supported": True, "name": p["name"], "family": p["family"], "revision": None,
                        "runner": p["runner"], "reason": f"stack port: {p['where']}"}
            return {"supported": False, "name": p["name"], "family": p["family"], "revision": None,
                    "runner": p["runner"],
                    "reason": f"the stack's port runs on {p['count']}x {'/'.join(p['gpus'])}, not {count}x {gpu}"}
    if not specs:
        return {"supported": False, "name": None, "family": None, "revision": None, "runner": None,
                "reason": f"no Resin runner for {model}: needs a port lane"}
    fits = [s for s in specs if gpu in s["supported_gpus"]]
    if not fits:
        for p in PORTS:
            if _norm(p["repo"]) == want and gpu in p["gpus"] and count == p["count"]:
                s = specs[0]
                return {"supported": True, "name": p["name"], "family": p["family"], "revision": s["revision"],
                        "runner": p["runner"], "context_length": s.get("context_length"),
                        "topology": s.get("topology"), "engine": s.get("engine"), "standins": [],
                        "reason": f"stack port: {p['where']}"}
        s = specs[0]
        return {"supported": False, "name": s["name"], "family": s["family"], "revision": s["revision"],
                "runner": f"resin {s['family']}",
                "reason": f"Resin's {s['name']} is compiled for {', '.join(s['supported_gpus'])}, not {gpu}: "
                          f"needs a hardware port lane"}
    exact = [s for s in fits if s["world_size"] == count]
    s = (exact or fits)[0]
    if s["world_size"] != count:
        return {"supported": False, "name": s["name"], "family": s["family"], "revision": s["revision"],
                "runner": f"resin {s['family']}",
                "reason": f"Resin's {s['name']} preset runs on {s['world_size']} GPU(s), not {count}"}
    standins = (s.get("standins") or {}).get(gpu) or []
    reason = f"Resin registry preset {s['name']} ({s['family']}) on {gpu}"
    if standins:
        reason += (" with stand-ins: " + "; ".join(f"{x['op']} ({x['standin']})" for x in standins)
                   + "; each is a lever")
    return {"supported": True, "name": s["name"], "family": s["family"], "revision": s["revision"],
            "runner": f"resin {s['family']}", "context_length": s["context_length"],
            "patterns": s.get("patterns"), "required_files": s.get("required_files"),
            "topology": s.get("topology"), "engine": s.get("engine"),
            "standins": standins, "reason": reason}


if __name__ == "__main__":
    import json

    for args in (("openai/gpt-oss-20b", "H200", 1), ("openai/gpt-oss-20b", "B200", 1), ("openai/gpt-oss-120b", "H200", 1),
                 ("deepseek-ai/DeepSeek-V4.1-Flash", "H200", 4), ("deepseek-ai/DeepSeek-V4.1-Flash", "H100", 1),
                 ("Qwen/Qwen3-8B", "H100", 1)):
        print(args, json.dumps(resin_runner(*args)))

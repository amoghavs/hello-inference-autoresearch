"""Reference reuse: a run does not measure the same reference twice (the lead, 2026-12-02).

The reference phase (the fidelity oracle and the GSM8K subset) and the calibration phase (the reference under the
load harness: the bar) cost a GPU hour or more. Their results depend only on what is in the key below, so a run
whose key matches a recorded measurement exactly reuses it: the knowledge base holds a `measurement` finding per
measured key (structured.reuse), citing the measuring run's own phase record, and a later run copies that run's
artifacts into its own folder and says "reused from run X" in its phase summary, its ledger and its report.

  every key    the served context (--max-model-len) too: for the bar it decides which traces run at all
  reference    model, revision, reference image (by digest), hardware, oracle prompt set (sha256), its settings
               (top-k, prompt cap, accuracy eval and n, GSM8K token cap)
  calibration  model, revision, reference image, hardware, workload (kind, mode, concurrency, duration, lengths,
               trace sha256), the harness version, the bar's serve arguments

Anything else differing (another digest, another nightly, one more concurrency point) is a different key: no reuse.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from infra.launcher import replay

HARNESS = "agentx-harness==1.0.14"  # infra/launcher/vllm_app's AgentX venv (arc/tests checks they agree)
REFERENCE_DEFAULTS = {"k": 20, "max_prompt_tokens": 40_000, "gsm_max_tokens": 2048, "ab": True, "skip_gsm": False}


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _checkpoint_hash(path: str, revision: str | None) -> str | None:
    # Fetch already content-addresses local weights. Only hash the files ourselves
    # for a runner without a fetch revision; don't import a remote SDK to do it.
    if revision or not Path(path).is_absolute() or not Path(path).is_dir():
        return revision
    h = hashlib.sha256()
    for directory, _, names in sorted(os.walk(path)):
        for name in sorted(names):
            file = Path(directory) / name
            h.update(str(file.relative_to(path)).encode() + b"\0")
            with file.open("rb") as source:
                for block in iter(lambda: source.read(1 << 20), b""):
                    h.update(block)
            h.update(b"\0")
    return h.hexdigest()[:40]


def key(kind: str, spec, revision: str | None, image: str | None, root: Path, params: dict | None = None,
        bar_serve_args: list | None = None, context: int | None = None) -> dict:
    """The exact key of a reference measurement (kind: reference | calibration). `context`: the served context
    (--max-model-len); for the bar it decides which traces run at all."""
    params = params or {}
    config = root / "arc_engine.json"
    k = {"kind": kind, "model": spec.model, "revision": revision, "image": image,
         "reference": spec.reference, "runner_module": os.environ.get("ARC_JOB_MODULE", "").strip() or "infra.launcher.job",
         "setting": spec.setting, "engine_config_sha256": key_sha({
             "file": _sha(config.read_bytes()) if config.is_file() else None,
             "overrides": params.get("engine_config"), "env": params.get("engine_env")}),
         "hardware": {"gpu": spec.hardware.gpu, "count": spec.hardware.count}, "context": context}
    if spec.weights.path:
        k["checkpoint_path"] = spec.weights.path
        k["checkpoint_hash"] = params.get("checkpoint_hash") or _checkpoint_hash(spec.weights.path, revision)
    if kind == "reference":
        prompts = root / "bench" / "oracle_prompts.jsonl"
        k["prompts_sha256"] = _sha(prompts.read_bytes()) if prompts.exists() else None
        k["settings"] = {**REFERENCE_DEFAULTS, **{x: (params or {})[x] for x in REFERENCE_DEFAULTS if x in (params or {})},
                         "accuracy_eval": spec.fidelity.accuracy_eval, "accuracy_n": spec.fidelity.gsm8k_n()}
        if spec.fidelity.accuracy_eval == "gsm8k" and spec.fidelity.accuracy_escalate_n:
            k["settings"]["accuracy_escalate_n"] = spec.fidelity.accuracy_escalate_n
        if spec.fidelity.evals:  # the eval rows the reference answered (added only when set: older keys still match)
            k["settings"]["evals"] = {e.name: _sha(json.dumps(e.rows(root), sort_keys=True).encode())
                                      for e in spec.fidelity.evals}
    elif kind == "calibration":
        w = spec.workload.key()
        if spec.workload.trace_jsonl:
            w["trace_sha256"] = _sha(spec.workload.trace_jsonl.encode())
            rows = [json.loads(x) for x in spec.workload.trace_jsonl.splitlines() if x.strip()]
            done = replay.new_parts(rows, spec.workload.turns)[1]
            if done["cut_to_new_part"] or done["started_anew"]:  # only these were ever replayed another way
                w["replay"] = replay.RULE
        k["workload"] = {**w, **{x: (params or {})[x] for x in ("conc", "duration_s") if x in (params or {})}}
        k["harness"] = HARNESS
        k["bar_serve_args"] = list(bar_serve_args or [])
    else:
        raise ValueError(kind)
    return k


def served_context(res: dict | None) -> int | None:
    """The --max-model-len a measurement was served with, from its recorded serve arguments."""
    args = [str(x) for x in ((res or {}).get("serve_args") or [])]
    try:
        return int(args[args.index("--max-model-len") + 1])
    except (ValueError, IndexError):
        return None


def key_sha(k: dict) -> str:
    return _sha(json.dumps(k, sort_keys=True, separators=(",", ":"), default=str).encode())


def find(findings: list, kind: str, ksha: str) -> list:
    """Recorded measurements with exactly this key, newest first."""
    hits = [f for f in findings if ((getattr(f, "structured", None) or {}).get("reuse") or {}).get("key_sha") == ksha
            and f.structured["reuse"].get("kind") == kind and not getattr(f, "sample", False)]
    return sorted(hits, key=lambda f: str(f.date), reverse=True)


def nearest(findings: list, kind: str, k: dict) -> dict | None:
    """The recorded measurement of this kind and model whose key differs from `k` in the fewest fields, and those fields
    (a settings field as settings.<name>), so a miss says why it missed. None when none of this model is recorded."""
    best = None
    for f in findings:
        r = (getattr(f, "structured", None) or {}).get("reuse") or {}
        theirs = r.get("key") or {}
        if r.get("kind") != kind or theirs.get("model") != k.get("model") or getattr(f, "sample", False):
            continue
        differs = [x for x in sorted(set(theirs) | set(k)) if x != "settings" and theirs.get(x) != k.get(x)]
        ts, ks_ = theirs.get("settings") or {}, k.get("settings") or {}
        differs += [f"settings.{x}" for x in sorted(set(ts) | set(ks_)) if ts.get(x) != ks_.get(x)]
        cand = {"finding": f.id, "differs": differs,
                "values": {d: [_at(theirs, d), _at(k, d)] for d in differs}}
        if best is None or len(differs) < len(best["differs"]):
            best = cand
    return best


def _at(k: dict, field: str):
    return (k.get("settings") or {}).get(field.split(".", 1)[1]) if field.startswith("settings.") else k.get(field)


def finding(kind: str, k: dict, rid: str, index: int, sha: str):
    """The KB measurement that makes a run's reference or calibration reusable."""
    import time

    from arc import kb
    ks = key_sha(k)
    return kb.Finding(
        id=f"reuse-{kind}-{ks[:16]}",
        claim=(f"{kind} of {k['model']} @ {str(k.get('revision'))[:12]} on {k['hardware']['count']}x "
               f"{k['hardware']['gpu']}, reference {k.get('image')}: measured in run {rid}"),
        kind="measurement", scope={"hardware": k["hardware"]["gpu"], "engine": "vllm"},
        evidence=[{"kind": "ledger", "run": rid, "stream": "phases", "index": index, "sha": sha[:16]}],
        date=time.strftime("%Y-%m-%d"), confidence="high", measured_by=f"run {rid}", topics=["reference"],
        structured={"reuse": {"kind": kind, "key": k, "key_sha": ks, "run": rid}})


def backfill(rid: str) -> list[str]:
    """Findings for a finished run's reference and calibration, derived from its own records, exactly as the
    orchestrator writes them now (for runs that started before it did)."""
    from arc import kb, ledger
    from arc.gpu_lease import ROOT
    from arc.spec import RunSpec
    spec = RunSpec.model_validate(json.loads((ROOT / "runs" / rid / "spec.json").read_text()))
    if spec.dry_run:
        return []
    try:
        rev = json.loads((ROOT / "runs" / rid / "artifacts" / "fetch" / "fetch.json").read_text()).get("revision")
    except (OSError, ValueError):
        rev = spec.revision
    eng = [r for r in ledger.read(rid, "reference") if r.get("kind") == "reference_engine"]
    image = eng[-1]["image"] if eng else None
    bar = eng[-1].get("bar_serve_args") if eng else None
    rows = [json.loads(x) for x in (ROOT / "runs" / rid / "ledger" / "phases.jsonl").read_text().splitlines() if x.strip()]
    out = []
    for i, row in enumerate(rows):
        r = row["rec"]
        if r.get("kind") != "phase_done" or r.get("phase") not in ("reference", "calibration"):
            continue
        res = r.get("result") or {}
        if res.get("reused_from") or res.get("error"):
            continue
        params = {} if r["phase"] == "reference" else {"conc": spec.workload.conc, "duration_s": spec.workload.duration}
        f = finding(r["phase"], key(r["phase"], spec, rev, image, ROOT, params, bar, served_context(res)), rid, i,
                    row["sha"])
        kb.add(f)
        out.append(f.id)
    return out


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["backfill"] and len(sys.argv) == 3:
        print(json.dumps(backfill(sys.argv[2])))
    else:
        raise SystemExit("usage: python -m arc.reuse backfill <run id>")

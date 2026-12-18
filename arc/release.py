"""A run's release: the gated engine as a versioned artifact, deployed behind auth, rolled back by id.

    python -m arc.release list <run id>
    python -m arc.release deploy <run id>                     (a finished run: build its release and deploy it)
    python -m arc.release adopt <run id> --commit C --why "..."   (a line's first engine, measured but not gated)
    python -m arc.release rollback <run id> <release id> --reason "..." [--by NAME]

docs/deploy.md has the design. The orchestrator's `release` phase builds the artifact and deploys it
(Orchestrator.p_release); this module holds what does not need the orchestrator: the artifact, its id, the readiness
probe, the canary rule of docs/live_loop.md section 5, and the records' shapes.

Records go in the run's `releases` stream; deploys and rollbacks are also alerts (stream `alerts`, kinds `deploy` and
`rollback`), in the format lane P's runs.alerts() reads: text fields are text, nothing it works out itself is written.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from arc import config_search, ledger, signing
from arc.serving_auth import auth_headers, serving_auth  # noqa: F401 (the callers' names)

STREAM = "releases"
ALERT_KINDS = ("deploy", "rollback")
ALERT_TEXT = ("title", "summary", "level", "scope", "app")  # runs.alerts() shows a line with any other type there
PASSING = ("confirmed", "neutral")
# The files the served image is a function of, besides the engine source: the launcher's image builder, the worker the
# gate measured, and the serving app. Their blob hashes are part of the release's identity.
BUILDER = ("infra/launcher/resin_app.py", "infra/launcher/resin_worker.py", "infra/launcher/serve_app.py")
LOCKS = ("engine/resin/uv.lock", "engine/resin/Cargo.lock", "engine/resin/pyproject.toml")
SERVE_NOTE = ("The gate measured this engine with end-of-sequence ignored server-wide (the load harness needs fixed "
              "output lengths); the deployed server uses the model's own recipe and stops at end of sequence. Kernels, "
              "scheduler and engine settings are the same.")


CODE = Path(__file__).resolve().parents[1]  # the launcher's checkout this code runs from


def _git(*args: str, cwd: Path | None = None) -> str | None:
    p = subprocess.run(["git", *args], cwd=str(cwd or ledger.ROOT), capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else None


def _blob(commit: str, path: str, cwd: Path | None = None) -> str | None:
    return _git("rev-parse", "--verify", "--quiet", f"{commit}:{path}", cwd=cwd)


def _result(read, phase: str) -> dict | None:
    done = [r for r in read("phases") if r.get("kind") == "phase_done" and r.get("phase") == phase]
    return done[-1].get("result") if done else None


def _confirmed_config(row: dict) -> bool:
    result = row.get("result") or {}
    return (row.get("kind") == "config_baseline" and row.get("verdict") == "confirmed"
            and bool(row.get("commit")) and not result.get("error") and (result.get("fidelity") or {}).get("pass") is not False)


def gated_engine(read) -> dict:
    """Release the newest confirmed tuning baseline or signed, merged integration in loop order.
    Fall back to the template only when it passed fidelity. Never trust a loop integration without its signed gate."""
    gates = [g for g in read("gate") if g.get("kind") == "gate_verdict" and g.get("verdict") in PASSING]
    unsigned = [g.get("request") for g in gates if not signing.verify(g)]
    gates = [g for g in gates if signing.verify(g)]
    integ = [g for g in gates if g.get("lane") == "integration" and g.get("merged") and g.get("commit")]
    eng = _result(read, "engine") or {}
    fid = eng.get("fidelity") or {}
    base = {"unsigned_ignored": unsigned}
    for row in reversed(read("loop")):
        if integ and row.get("kind") == "integration" and row.get("commit") == integ[-1]["commit"]:
            break
        if _confirmed_config(row):
            # A gate may have been persisted just before an interruption, without its loop row.
            if integ and row.get("t") and integ[-1].get("t") and row["t"] < integ[-1]["t"]:
                break
            return {**base, "commit": row["commit"], "source": f"config_baseline ({row.get('key')})", "gate": row}
    if integ:
        g = integ[-1]
        return {**base, "commit": g["commit"], "source": f"integration gate {g.get('request')}", "gate": g}
    if not eng.get("engine_commit"):
        return {**base, "commit": None, "why": "no gate passed a merged engine, and the engine phase recorded no "
                                               "commit (it ran before releases existed, or never finished)"}
    if fid.get("pass") is not True:
        return {**base, "commit": None, "why": "no lever merged, and the template engine did not pass its own "
                                               f"fidelity check (pass={fid.get('pass')!r}): nothing gated to release"}
    return {**base, "commit": eng["engine_commit"], "source": "engine phase (template engine, no lever merged)",
            "gate": None}


def measured_config(read, commit: str) -> dict | None:
    """The engine config as the gate's job ran it at this commit (resin_app's defaults, the registry's drafter and
    arc_engine.json, resolved): what the release serves. From the accepted loop measurement, else the engine phase."""
    for r in reversed(read("loop")):
        if r.get("commit") == commit and (r.get("kind") in ("integration", "layout_baseline") or _confirmed_config(r)):
            if measured := (r.get("result") or {}).get("engine_config"):
                return measured
    eng = _result(read, "engine") or {}
    return eng.get("engine_config") if eng.get("engine_commit") == commit else None


def version_id(identity: dict) -> str:
    """`rel-` + 12 hex of the sha256 of the identity: the same engine, settings, checkpoint and image, the same id."""
    canon = json.dumps(identity, sort_keys=True, separators=(",", ":"), default=str)
    return "rel-" + hashlib.sha256(canon.encode()).hexdigest()[:12]


def build(rid: str, spec, read, launcher_commit: str | None = None) -> dict:
    """The release record for a run (not yet written). `read(stream)` reads the run's ledger. `deployable` is False,
    with `why`, when nothing gated can be released."""
    pick = gated_engine(read)
    weights = _result(read, "weights") or {}
    feas = _result(read, "feasibility") or {}
    commit = pick.get("commit")
    launcher = launcher_commit or _git("rev-parse", "HEAD", cwd=CODE)  # the launcher that runs, not ARC_HOME's checkout
    gpu = f"{spec.hardware.gpu}:{spec.hardware.count}"
    rec: dict = {"run": rid, "model": spec.model, "deployable": bool(commit), "why": pick.get("why"),
                 "line": engine_line(rid, spec), "dry": bool(spec.dry_run)}
    if not commit:
        return {**rec, "version": None}
    # A revert changes HEAD without changing its tree. Never substitute a checkout from another run.
    ref = f"refs/heads/run/{rid}/integration"
    head = _git("rev-parse", "--verify", "--quiet", ref)
    selected = _git("rev-parse", "--verify", "--quiet", f"{commit}^{{tree}}")
    current = _git("rev-parse", "--verify", "--quiet", f"{head}^{{tree}}") if head else None
    rec.update(integration_head=head, release_tree=selected, integration_tree=current,
               integration_tree_match=(selected == current if selected and current else None))
    if not selected or (head and not current):
        return {**rec, "deployable": False, "version": None, "why": "could not resolve the release or integration tree"}
    if head and current != selected:
        return {**rec, "deployable": False, "version": None, "engine_commit": commit,
                "why": f"release tree at {commit[:12]} diverges from integration HEAD {head[:12]}"}
    if not head:
        rec["integration_warning"] = f"{ref} unavailable; release tree not compared with integration HEAD"
    settings_txt = _git("show", f"{commit}:arc_engine.json")
    try:
        settings = json.loads(settings_txt) if settings_txt else {}
    except ValueError:
        return {**rec, "deployable": False, "version": None, "why": f"arc_engine.json at {commit[:12]} is not JSON"}
    measured = measured_config(read, commit)
    if not measured:
        return {**rec, "deployable": False, "version": None,
                "why": f"the engine config the gate measured at {commit[:12]} is not on record"}
    # serve_app passes measured_config straight to the worker. Keep the committed settings in native form.
    measured = config_search.upstream_view(measured)
    missing = [k for k in ("context", "max_batch", "chunk", "gmu") if measured.get(k) is None]
    if missing and not spec.dry_run:
        return {**rec, "deployable": False, "version": None, "measured_config": measured,
                "why": f"serve_app requires measured engine settings: {', '.join(missing)}"}
    identity = {
        "model": spec.model,
        "checkpoint_revision": weights.get("revision") or spec.revision,
        "resin_model": (feas.get("resin") or {}).get("name"),
        "engine_commit": commit,
        "engine_settings": settings,
        "image": {"builder": {p: _blob(launcher, p) for p in BUILDER} if launcher else {},
                  "engine_source": {"commit": commit, "path": "engine/resin"},
                  "locks": {p: _blob(commit, p) for p in LOCKS}, "gpu": gpu},
    }
    gates = []
    for g in read("gate"):
        if g.get("kind") != "gate_verdict" or g.get("verdict") not in PASSING or not g.get("commit"):
            continue
        if g.get("lane") not in ("integration", "port") or not signing.verify(g):
            continue
        if g["commit"] == commit or _git("merge-base", "--is-ancestor", g["commit"], commit) is not None:
            gates.append({"request": g.get("request"), "lane": g.get("lane"), "verdict": g.get("verdict"),
                          "rule": g.get("rule"), "commit": g["commit"], "reason": str(g.get("reason") or "")[:300],
                          "signed": True})
    fid = (_result(read, "engine") or {}).get("fidelity") or {}
    return {**rec, "version": version_id(identity), **identity, "launcher_commit": launcher,
            "source": pick.get("source"), "gates": gates, "measured_config": measured,
            "template_fidelity": {k: fid.get(k) for k in ("pass", "kl_k3_mean", "top1_agree")},
            "unsigned_gates_ignored": pick.get("unsigned_ignored") or [],
            "serving": {"auth": "modal_proxy", "eos": "model recipe (stops at end of sequence)",
                        "measured_with": "end of sequence ignored server-wide", "note": SERVE_NOTE,
                        "app": app_for(version_id(identity)), "scale_to_zero": True}}


def adopt(rid: str, spec, res: dict, commit: str, *, by: str, why: str) -> dict:
    """A release of an engine the operator brings: measured by one engine job (`res`), but with no gate verdict. The
    record says so; it is for a line's first engine only (a later one must pass a gate and a canary)."""
    commit = _git("rev-parse", "--verify", "--quiet", f"{commit}^{{commit}}")
    if not commit:
        raise ValueError("the engine commit is not in this repository")
    if res.get("error") or not res.get("engine_config"):
        raise ValueError(f"the engine was not measured: {res.get('error') or 'no engine config on record'}")
    launcher = _git("rev-parse", "HEAD", cwd=CODE)
    from arc.agents import worktree
    from infra.launcher.registry import resin_runner
    src, _ = worktree(rid, "adopted-engine", commit)
    rr = resin_runner(spec.model, spec.hardware.gpu, spec.hardware.count, resin=src / "engine" / "resin")
    if not rr.get("supported"):
        raise ValueError(f"the engine at {commit[:12]} does not run this model here: {rr.get('reason')}")
    measured = res["engine_config"]
    preset = {k: v for k, v in measured.items() if k not in ("topology", "settings_source", "context", "env")}
    identity = {"model": spec.model, "checkpoint_revision": spec.revision or rr.get("revision"),
                "resin_model": rr.get("name"), "engine_commit": commit, "engine_settings": preset,
                "image": {"builder": {p: _blob(launcher, p) for p in BUILDER},
                          "engine_source": {"commit": commit, "path": "engine/resin"},
                          "locks": {p: _blob(commit, p) for p in LOCKS},
                          "gpu": f"{spec.hardware.gpu}:{spec.hardware.count}"}}
    v = version_id(identity)
    return {"run": rid, "deployable": True, "why": None, "line": engine_line(rid, spec), "dry": bool(spec.dry_run),
            "version": v, **identity, "launcher_commit": launcher, "gates": [], "adopted": {"by": by, "why": why},
            "source": f"adopted by {by}, measured but not gated: {why}",
            "measured_config": config_search.upstream_view(measured),
            "template_fidelity": {k: (res.get("fidelity") or {}).get(k) for k in ("pass", "kl_k3_mean", "top1_agree")},
            "unsigned_gates_ignored": [],
            "serving": {"auth": "modal_proxy", "eos": "model recipe (stops at end of sequence)",
                        "measured_with": "end of sequence ignored server-wide", "note": SERVE_NOTE, "app": app_for(v),
                        "scale_to_zero": False}}


def with_settings(rel: dict, measured: dict, settings: dict, *, source: str, gates: list[dict], run: str,
                  launcher_commit: str | None = None, engine_commit: str | None = None) -> dict:
    """A new release beside `rel`: the same engine with other settings (what a settings re-run gives when its gate
    passed), or another engine commit. Its launcher is the one that runs now, recorded like any release's, so its own
    id names everything that changed."""
    launcher = launcher_commit or _git("rev-parse", "HEAD", cwd=CODE)
    keep = {k: rel[k] for k in ("model", "checkpoint_revision", "resin_model", "engine_commit")}
    image = {**rel["image"], "builder": {p: _blob(launcher, p) for p in BUILDER}}
    if engine_commit:
        keep["engine_commit"] = engine_commit
        image.update(engine_source={"commit": engine_commit, "path": "engine/resin"},
                     locks={p: _blob(engine_commit, p) for p in LOCKS})
    identity = {**keep, "engine_settings": settings, "image": image}
    v = version_id(identity)
    return {"run": run, "deployable": True, "why": None, "line": rel["line"], "dry": rel.get("dry", False),
            "version": v, **identity, "launcher_commit": launcher, "source": source, "gates": gates,
            "measured_config": config_search.upstream_view(measured), "template_fidelity": rel.get("template_fidelity"),
            "unsigned_gates_ignored": [], "parent_version": rel["version"],
            "serving": {**(rel.get("serving") or {}), "app": app_for(v)}}


def engine_line(rid: str, spec) -> str:
    """The engine line a run's engine serves (docs/live_loop.md section 5): the live run a re-run names, else the
    run itself."""
    origin = getattr(spec, "origin", None)
    return getattr(origin, "live_run", None) or rid


def app_for(version: str) -> str:
    """The Modal app (and web label) one release is served by: its id names the version, so its URL does too."""
    return f"arc-{version}"[:63]


# ---- readiness (separate from liveness), and auth --------------------------------------------------------------
def _http(method: str, url: str, headers: dict, body: dict | None, timeout: float) -> tuple[int | None, dict | str]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={**headers, **({"Content-Type": "application/json"} if data else {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            status = r.status
    except urllib.error.HTTPError as e:
        raw, status = e.read(), e.code
    except (urllib.error.URLError, OSError) as e:
        return None, f"{type(e).__name__}: {e}"[:200]
    try:
        return status, json.loads(raw)
    except ValueError:
        return status, raw.decode(errors="replace")[:200]


def _headers(auth, url: str) -> dict:
    """The headers for one request: a serving_auth.Auth gives fresh ones each time, a dict is used as it is."""
    return auth.headers(url) if hasattr(auth, "headers") else dict(auth)


def check(url: str, auth, model: str, timeout: float = 30.0) -> dict:
    """One look at a served release. `auth`: headers, or a serving_auth.Auth. liveness: GET /health is 200 with the token. auth: GET /v1/models without the
    token is refused (401/403); an answer means the endpoint is public. ready: /v1/models lists the model and a
    one-token greedy completion returns 200 with a choice. `ok` needs all three."""
    url = url.rstrip("/")
    out: dict = {}
    try:
        auth = _headers(auth, url)
    except Exception as e:  # noqa: BLE001 - no credentials yet (Modal does not know a just-deployed app): not ready
        why = f"no credentials for it: {type(e).__name__}"
        return {"ok": False, "error": f"{why}: {e}"[:300], "liveness": {"ok": False, "status": None, "why": why},
                "auth": {"ok": False, "status": None, "why": why}, "ready": {"ok": False, "why": why}}
    st, body = _http("GET", f"{url}/health", auth, None, timeout)
    out["liveness"] = {"ok": st == 200, "status": st}
    st, body = _http("GET", f"{url}/v1/models", {}, None, timeout)
    out["auth"] = {"ok": st in (401, 403), "status": st,
                   **({"why": "answered without a token: the endpoint is public"} if st and st < 400 else {})}
    st, body = _http("GET", f"{url}/v1/models", auth, None, timeout)
    ids = [m.get("id") for m in (body.get("data") or [])] if isinstance(body, dict) else []
    listed = model in ids
    st2, body2 = _http("POST", f"{url}/v1/chat/completions", auth,
                       {"model": model, "messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 1,
                        "temperature": 0}, timeout * 4)
    answered = st2 == 200 and isinstance(body2, dict) and bool(body2.get("choices"))
    out["ready"] = {"ok": st == 200 and listed and answered, "models_status": st, "models": ids[:4],
                    "completion_status": st2}
    out["ok"] = all(out[k]["ok"] for k in ("liveness", "auth", "ready"))
    return out


def wait_ready(url: str, auth, model: str, timeout_s: float, interval_s: float, clock=time.time,
               sleep=time.sleep) -> dict:
    """Probe until the release is live, refuses anonymous requests and is ready, or the time is up. A public
    endpoint ends the wait at once: it never becomes acceptable by waiting."""
    t0 = clock()
    last: dict = {}
    while True:
        last = check(url, auth, model)
        if last["ok"] or (last["auth"]["status"] and last["auth"]["status"] < 400):
            break
        if clock() - t0 >= timeout_s:
            break
        sleep(interval_s)
    return {**last, "waited_s": round(clock() - t0, 1)}


# ---- canary: docs/live_loop.md section 5 ---------------------------------------------------------------------
def canary_share(n_min: int, rate_rps: float, window_s: float, cap: float) -> float | None:
    """The smallest share that collects n_min requests per window at the live rate, capped. None: even the cap
    cannot collect n_min in a window (the canary shows "collecting")."""
    if rate_rps <= 0 or window_s <= 0:
        return None
    need = n_min / (rate_rps * window_s)
    return round(need, 4) if need <= cap else None


def canary_step(windows: list[dict], k: int) -> dict:
    """What to do with a canary after its windows so far, each lane L2's per-window verdict
    (arc.live.drift.canary_window: {trusted, no_worse, regression, error_rate_higher, crashed, why}). A rollback is
    immediate on a regression, a higher error rate or a crash; promotion needs k trusted windows in a row that are no
    worse; an untrusted window neither promotes nor rolls back."""
    run = 0
    for i, w in enumerate(windows):
        for flag, word in (("crashed", "crashed"), ("regression", "regressed"), ("error_rate_higher", "has a higher "
                                                                                                       "error rate")):
            if w.get(flag) and (flag == "crashed" or w.get("trusted")):
                return {"action": "rollback", "window": i, "why": f"the canary {word} in window {i}: {w.get('why')}"}
        if not w.get("trusted"):
            run = 0
            continue
        run = run + 1 if w.get("no_worse") else 0
        if run >= k:
            return {"action": "promote", "window": i, "why": f"{k} trusted windows in a row no worse than the current "
                                                             f"engine (windows {i - k + 1}..{i})"}
    return {"action": "continue", "window": len(windows) - 1, "why": f"{run} of {k} trusted no-worse windows in a row"}


# ---- the line's state, from its records ----------------------------------------------------------------------
def state(read) -> dict:
    """The line's current release, its history, and the deploy in progress, if any (a deploy_started with no end)."""
    recs = read(STREAM)
    built = {r["version"]: r for r in recs if r.get("kind") == "release_built" and r.get("version")}
    cur = [r for r in recs if r.get("kind") == "current"]
    ended = {r.get("deploy") for r in recs if r.get("kind") in ("deploy_ready", "deploy_failed", "deploy_superseded")}
    open_ = [r for r in recs if r.get("kind") == "deploy_started" and r.get("deploy") not in ended]
    ready = {}
    for r in recs:
        if r.get("kind") == "deploy_ready":
            ready[r["version"]] = r
    canary = None  # the canary in progress: started, and neither ended nor made the current release by a rollback
    for r in recs:
        if r.get("kind") == "canary_started":
            canary = r
        elif canary and (r.get("kind") == "canary_ended" and r.get("version") == canary["version"]
                         or r.get("kind") == "deploy_superseded" and r.get("version") == canary["version"]
                         or r.get("kind") == "current"):
            canary = None
    return {"current": cur[-1].get("version") if cur else None, "previous": cur[-1].get("previous") if cur else None,
            "built": built, "ready": ready, "canary": canary, "in_progress": open_[-1] if open_ else None,
            "history": [{k: r.get(k) for k in ("t", "kind", "version", "from_version", "to_version", "reason")}
                        for r in recs if r.get("kind") in ("current", "rollback_done", "deploy_failed")]}


def alert(kind: str, level: str, version: str, title: str, summary: str, **fields) -> dict:
    """An alert record's body for runs.alerts(): its text fields are text, and nothing alerts() works out is set."""
    if kind not in ALERT_KINDS:
        raise ValueError(kind)
    body = {"title": title, "summary": summary, "level": level, "scope": f"release:{version}",
            "app": app_for(version), "version": version, **fields}
    for k in ("id", "type", "resolved", "resolutions", "confirmation"):
        body.pop(k, None)
    for k in ALERT_TEXT:
        if not isinstance(body.get(k), (str, type(None))):
            raise TypeError(f"{k} must be text")
    json.dumps(body, allow_nan=False)
    return body


# ---- Modal: deploy and stop one release's app (real runs only; never delete) -----------------------------------
from arc import env as arc_env  # noqa: E402

MODAL = arc_env.modal_bin()
SERVE_MODULE = "infra.launcher.serve_app"
SERVER_NAME = "engine"  # serve_app's Modal Server
URL = r"https://[\w.-]+\.modal\.(?:direct|run)"


def builder_mismatch(rel: dict) -> list[str]:
    """The builder files whose content at the release's launcher commit is not what its id was computed from (empty:
    deploying from that commit builds exactly the release)."""
    want = (rel.get("image") or {}).get("builder") or {}
    return [p for p, h in want.items() if _blob(rel.get("launcher_commit") or "", p) != h]


def launcher_tree(rel: dict) -> Path:
    """A checkout of the launcher at the release's own commit. Every deploy of a release runs from it, so a rollback
    weeks later builds the server the release was made with, not today's code."""
    from arc.agents import WT_ROOT
    commit = _git("rev-parse", "--verify", "--quiet", f"{rel.get('launcher_commit') or ''}^{{commit}}")
    if not commit:
        raise ValueError(f"release {rel.get('version')}: its launcher commit {rel.get('launcher_commit')!r} is not in "
                         "this repository, so the server it was made with cannot be rebuilt")
    if bad := builder_mismatch(rel):
        raise ValueError(f"release {rel.get('version')}: {', '.join(bad)} at launcher commit {commit[:12]} is not what "
                         "the release was made from")
    path = WT_ROOT / "launchers" / commit[:16]
    if not (path / ".git").exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        if _git("worktree", "add", "--detach", str(path), commit) is None:
            raise ValueError(f"release {rel.get('version')}: could not check out launcher commit {commit[:12]}")
    if _git("rev-parse", "HEAD", cwd=path) != commit or _git("status", "--porcelain", "--untracked-files=no", cwd=path):
        raise ValueError(f"the launcher checkout {path} was changed: deploy refused")
    return path


def modal_deploy(rel_file: Path, src: Path, gpu: str, root: Path, timeout_s: int = 3600,
                 env: dict | None = None) -> dict:
    """`modal deploy` of the serving app for one release: its engine source is the release's checkout, its settings
    and identity come from its release.json, and `root` is the launcher's checkout at the release's own commit
    (launcher_tree). Returns rc, the endpoint URL, and the output's tail."""
    import os
    import re
    env = {**os.environ, "ARC_RELEASE_FILE": str(rel_file), "ARC_RESIN_SRC": str(src), "ARC_JOB_GPU": gpu,
           "ARC_HOME": str(ledger.ROOT), **(env or {})}
    try:
        p = subprocess.run([MODAL, "deploy", "-m", SERVE_MODULE], cwd=str(root), env=env, capture_output=True,
                           text=True, timeout=timeout_s)
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"rc": None, "url": None, "tail": f"{type(e).__name__}: {e}"[:600]}
    text = p.stdout + p.stderr
    urls = re.findall(URL, text)
    url = urls[-1] if urls else None
    if p.returncode == 0 and not url:
        url = server_url(app_for(json.loads(Path(rel_file).read_text())["version"]))
    return {"rc": p.returncode, "url": url, "tail": text[-1500:]}


def server_url(app: str) -> str | None:
    """The address of a deployed release's server, asked from Modal."""
    try:
        import modal
        return modal.Server.from_name(app, SERVER_NAME).get_url()
    except Exception:  # noqa: BLE001 - no address is a failed deploy, which the caller records
        return None


def app_running(app: str) -> bool:
    """Does Modal list this app as deployed? Modal not answering counts as yes: the app is then waited for, as before."""
    from arc import remote_end
    got = remote_end.look(app)
    return got is None or bool(got["running"])


def modal_stop(app: str) -> dict:
    """Stop a release's app (a stop: its history and image stay; nothing is deleted)."""
    try:
        p = subprocess.run([MODAL, "app", "stop", "--yes", app], capture_output=True, text=True, timeout=300)
        return {"rc": p.returncode, "tail": (p.stdout + p.stderr)[-400:]}
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"rc": None, "tail": f"{type(e).__name__}: {e}"[:400]}


class RollbackWins(Exception):
    """An operator's rollback arrived while a deploy was being checked: the deploy ends, the rollback runs."""


class line_lock:
    """One deploy or rollback at a time per engine line (docs/live_loop.md section 5): runs/<line>/release.lock."""

    def __init__(self, line: str):
        self.path = ledger.ROOT / "runs" / line / "release.lock"

    def __enter__(self):
        import fcntl
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.path, "a+")
        fcntl.flock(self.fh, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        import fcntl
        fcntl.flock(self.fh, fcntl.LOCK_UN)
        self.fh.close()
        return False


def _as_orchestrator(rid: str):
    """The run's orchestrator, when none is running: (orchestrator, lock) holding its lock and its anchor, else
    (None, None). Records then go through the orchestrator's own ledger helpers, so the anchor stays in step."""
    import fcntl
    from arc.anchor import Tampered
    from arc.orchestrator import Orchestrator
    lock = open(ledger.ROOT / "runs" / rid / "orchestrator.lock", "a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return None, None
    o = Orchestrator(rid)
    try:
        o.anchor.load()
    except Tampered:
        lock.close()
        raise
    return o, lock


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys
    ap = argparse.ArgumentParser(prog="python -m arc.release", description="A run's releases; deploy; rollback by id.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").add_argument("rid")
    sub.add_parser("deploy", help="build the run's release and deploy it (a finished run)").add_argument("rid")
    ad = sub.add_parser("adopt", help="release and deploy a measured engine that no gate judged (a line's first only)")
    ad.add_argument("rid")
    ad.add_argument("--job", default="base", help="the run's engine job whose result measured it")
    ad.add_argument("--commit", required=True)
    ad.add_argument("--why", required=True)
    ad.add_argument("--by", default="operator")
    rb = sub.add_parser("rollback")
    rb.add_argument("rid")
    rb.add_argument("version")
    rb.add_argument("--reason", required=True)
    rb.add_argument("--by", default="operator")
    a = ap.parse_args(argv)
    read = lambda s: ledger.read(a.rid, s)  # noqa: E731
    st = state(read)
    if a.cmd == "list":
        print(json.dumps({"current": st["current"], "previous": st["previous"],
                          "in_progress": (st["in_progress"] or {}).get("version"),
                          "releases": {v: {"engine_commit": r.get("engine_commit"), "deployable": r.get("deployable"),
                                           "url": (st["ready"].get(v) or {}).get("url")}
                                       for v, r in st["built"].items()},
                          "history": st["history"]}, indent=1, default=str))
        return 0
    if a.cmd == "rollback" and a.version not in st["built"]:
        print(f"no release {a.version} in run {a.rid}; known: {', '.join(st['built']) or 'none'}", file=sys.stderr)
        return 2
    from arc.anchor import Tampered
    try:
        o, lock = _as_orchestrator(a.rid)
    except Tampered as e:
        print(f"ledger tampered, nothing done: {e}", file=sys.stderr)
        return 1
    if o is None and a.cmd in ("deploy", "adopt"):
        print("the run's orchestrator is running: its release phase deploys", file=sys.stderr)
        return 2
    if o is None:  # the run's orchestrator is running: it acts on the request at its next check
        ledger.append(a.rid, "control", {"kind": "rollback_requested", "version": a.version, "reason": a.reason,
                                         "by": a.by, "summary": f"rollback to {a.version} requested: {a.reason}"})
        print(f"rollback to {a.version} requested; the running orchestrator acts on it at its next check")
        return 0
    o.serve_rollbacks()  # requests filed while an orchestrator held the run, in order, before anything else
    if a.cmd == "adopt":
        if st["current"]:
            print("the run already serves a release: a later engine must pass a gate", file=sys.stderr)
            return 2
        res = json.loads((ledger.ROOT / "runs" / a.rid / "jobs" / a.job / "result.json").read_text())
        rel = adopt(a.rid, o.spec, res, a.commit, by=a.by, why=a.why)
        d = o.dir / "releases" / rel["version"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "release.json").write_text(json.dumps(rel, indent=1, sort_keys=True, default=str) + "\n")
        o.rec(STREAM, "release_built", **rel, summary=f"release {rel['version']}: {rel['source']}"[:600])
        out = o.deploy(rel["version"]) if o.spec.release.deploy else {"deployed": False, "why": "release.deploy is off"}
        ok = bool(out.get("deployed")) or not o.spec.release.deploy
    elif a.cmd == "deploy":
        out, summary = o.p_release()
        out = {**out, "summary": summary}
        ok = bool(out.get("deployed"))
    else:
        out = o.rollback(a.version, a.reason, a.by)
        ok = bool(out.get("ok"))
    o.anchor.commit()
    lock.close()
    print(json.dumps(out, indent=1, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Lane agents: headless Claude Code in the run's own git worktrees, on an explicit tool allowlist.

    claude -p <brief> --output-format stream-json --verbose --permission-mode dontAsk --allowedTools ... \
           --disallowedTools ... --max-budget-usd <lanes.max_agent_usd> --session-id <uuid>

`dontAsk` denies every tool call the allowlist doesn't cover instead of prompting (there is nobody to ask), and
--dangerously-skip-permissions is never used. The allowlist (checked on claude 2.1.334):
  Read, Glob, Grep                         read (the operator's state and the anchor repository are denied)
  Edit(/**), Write(/**)                    inside the agent's own clone, never its .git
  Bash(<python> <ROOT>/arc/lane_tools.py:*)   the only command: git (a vetted subset) and the gate/kar/negctl
                                              requests the orchestrator runs under the GPU lease and the budget
Lanes have no raw git: `git diff --no-index`, `git log --output=` and `git commit -F` read and write arbitrary files.

Every agent (and the reviewer, and the mocks in dry runs) runs inside bubblewrap: the filesystem read-only except
its own clone and its spool directory, a private /tmp, the operator's state/, the anchor repository and credentials
it doesn't need masked; the network stays (the model API). Its requests go to its spool, which the orchestrator
validates into the ledger: the orchestrator is the ledger's only writer. No bubblewrap, no agents.

Each agent's stream-json goes to runs/<rid>/agents/<agent>/stream.jsonl. Dry runs use arc/mock_agent.py instead of
claude: same clones, same sandbox, same lane tool calls.
"""
from __future__ import annotations

import hashlib
import json
import re
import os
import shutil
import signal
import string
import subprocess
import sys
import uuid
from pathlib import Path

from arc import env as arc_env
from arc import sandbox
from arc.anchor import anchor_home
from arc.gpu_lease import ROOT

PY = arc_env.python_bin()
CLAUDE = arc_env.cli_bin("claude", "ARC_CLAUDE")
AGY = arc_env.cli_bin("agy", "ARC_AGY")
AGENT_BACKEND = os.environ.get("ARC_AGENT_BACKEND", "agy").strip().lower() or "agy"
WT_ROOT = Path(os.environ.get("ARC_WT_ROOT", str(ROOT.parent / f"{ROOT.name}-runs")))
LANE_TOOLS = f"{PY} {ROOT}/arc/lane_tools.py"
KAR_REPO: Path | None = arc_env.kar_repo()
BRIEFS = ROOT / "arc" / "briefs"
LANES = {
    "port": "Port the model onto the template engine for this hardware",
    "winner": "Unanchored winner pass",
    "kernels": "Kernel rewrites through kar",
    "step": "Step structure: fusion, PDL, CUDA graphs, megakernel",
    "sched": "Scheduling, batching and the KV tier",
    "runtime": "Runtime rewrite: the host path, step driver, scheduler",
    "specdec": "Speculative decoding ablations under real acceptance",
    "arith": "Arithmetic optimizations that keep the benchmark score",
    "quant": "Quantization the owner allowed (FP8 weights, KV cache), judged on task accuracy",
    "integrate": "Integration: resolve merge conflicts between confirmed levers",
}


def allowed_tools() -> list[str]:
    """A lane's tools: read, edit its own clone, and the lane tool (which also carries its git)."""
    return ["Read", "Glob", "Grep", "Edit(/**)", "Write(/**)", f"Bash({LANE_TOOLS}:*)"]


def denied_tools(clone: Path | None = None) -> list[str]:
    """Agents never edit the shared checkout, kar or their clone's .git, never read the operator's state (its secret
    signs review acceptances) or the anchor repository, and never reach the web."""
    out = [f"Edit(/{ROOT}/**)", f"Write(/{ROOT}/**)",
           f"Read(/{ROOT}/state/**)", f"Read(/{anchor_home()}/**)", "WebFetch", "WebSearch"]
    if KAR_REPO is not None:
        out += [f"Edit(/{KAR_REPO}/**)", f"Write(/{KAR_REPO}/**)"]
    if clone:
        out += [f"Edit(/{clone}/.git/**)", f"Write(/{clone}/.git/**)"]
    return out


# ---- the sandbox (arc/sandbox.py) ------------------------------------------------------------------------------
SandboxUnavailable = sandbox.Unavailable


def sandbox_ok() -> tuple[bool, str]:
    return sandbox.available()


# The settings a sandboxed Claude Code agent starts with (written by the orchestrator, read-only to the agent).
AGENT_SETTINGS = {"includeCoAuthoredBy": False, "cleanupPeriodDays": 30,
                  "permissions": {"deny": ["WebFetch", "WebSearch"]}}
AGENT_ENV = {"DISABLE_AUTOUPDATER": "1", "DISABLE_TELEMETRY": "1", "DISABLE_ERROR_REPORTING": "1",
             "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}
DRY_RUN_KNOBS = ("ARC_REPLAY", "ARC_MOCK_TAP", "ARC_MOCK_API_LIMIT")  # the mocks' own switches, passed to mock agents only


def isolated_home(path: Path) -> Path:
    """A HOME of the agent's own: generated Claude Code settings (bound read-only) and a minimal ~/.claude.json.
    No credential is ever here: the model-API proxy adds them outside the sandbox."""
    (path / ".claude").mkdir(parents=True, exist_ok=True)
    settings, want = path / ".claude" / "settings.json", json.dumps(AGENT_SETTINGS, indent=1)
    if not settings.exists() or settings.read_text() != want:  # a resumed agent's HOME: start() made it read-only
        if settings.exists():
            settings.chmod(0o644)
        settings.write_text(want)
    if not (path / ".claude.json").exists():
        (path / ".claude.json").write_text(json.dumps({"hasCompletedOnboarding": True}))
    return path


def claude_binary() -> str:
    """The real Claude Code executable (the sandbox mounts the file, not the symlink chain in $HOME)."""
    return str(Path(CLAUDE).resolve())


def agy_binary() -> str:
    """The real Antigravity / Neon CLI executable (`agy`)."""
    cand = os.environ.get("ARC_AGY") or AGY
    if cand and Path(cand).exists():
        return str(Path(cand).resolve())
    found = shutil.which("agy")
    if found:
        return str(Path(found).resolve())
    return str(Path(AGY))


def active_backend() -> str:
    """Which autonomous worker CLI backend to use for coding lanes: defaults to 'agy' (Neon)."""
    want = os.environ.get("ARC_AGENT_BACKEND", AGENT_BACKEND).strip().lower() or "agy"
    if want in ("neon", "antigravity"):
        want = "agy"
    if want == "agy" and Path(agy_binary()).is_file():
        return "agy"
    if want == "claude" and Path(CLAUDE).exists():
        return "claude"
    if Path(agy_binary()).is_file():
        return "agy"
    return "claude"


def orchestrator_backend() -> str:
    """Which CLI backend powers the Chief Architect / Researcher orchestrator brain.

    Supports mixed mode ('Neon as orchestrator + Claude Code as coding agents') via:
      ARC_ORCHESTRATOR_BACKEND=agy
      ARC_AGENT_BACKEND=claude
    """
    want = os.environ.get("ARC_ORCHESTRATOR_BACKEND", "").strip().lower()
    if want in ("neon", "antigravity"):
        want = "agy"
    if want == "agy" and Path(agy_binary()).is_file():
        return "agy"
    if want == "claude" and Path(CLAUDE).exists():
        return "claude"
    return active_backend()


def gemini_api_key() -> str | None:
    """Return GEMINI_API_KEY from environment or ~/.gemini/antigravity-cli/gemini_api_key.env when set."""
    if os.environ.get("ARC_AGY_USE_API_KEY", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    val = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if val:
        return val
    env_p = Path.home() / ".gemini" / "antigravity-cli" / "gemini_api_key.env"
    if env_p.is_file():
        try:
            for ln in env_p.read_text(encoding="utf-8", errors="replace").splitlines():
                m = re.match(r'^\s*(?:export\s+)?GEMINI_API_KEY\s*=\s*["\']?([^"\'#\s]+)["\']?', ln)
                if m and m.group(1).strip():
                    return m.group(1).strip()
        except OSError:
            pass
    return None


def agy_settings_file(path: Path, *, read_only: bool, clone: Path | None = None,
                      spool: Path | None = None) -> Path:
    """Write a read-only session settings JSON for headless `agy` (Neon) workers."""
    deny = [
        f"write_file({ROOT}/arc/**)",
        f"write_file({ROOT}/engine/**)",
        f"write_file({ROOT}/infra/**)",
        f"write_file({ROOT}/app/**)",
        f"write_file({ROOT}/state/**)",
        f"write_file({ROOT}/runs/*/ledger/**)",
        *([f"write_file({KAR_REPO}/**)"] if KAR_REPO is not None else []),
        f"read_file({ROOT}/state/**)",
        f"read_file({anchor_home()}/**)",
        "command(modal *)",
        "command(git push*)",
    ]
    if clone:
        deny.append(f"write_file({clone}/.git/**)")
    if read_only:
        deny += ["write_file(*)", "command(*)", "read_url(*)", "execute_url(*)", "mcp(*)"]
    data: dict = {"permissions": {"deny": deny}}
    if gemini_api_key():
        data["modelProvider"] = "gemini"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.chmod(0o644)
    path.write_text(json.dumps(data, indent=1))
    path.chmod(0o444)
    return path


def agy_argv(brief: str, *, read_only: bool = False, add_dir: Path | None = None,
             settings_path: Path | None = None, model: str | None = None,
             resume_session: str | None = None, brief_file: Path | None = None) -> list[str]:
    """Headless Antigravity / Neon (`agy`) CLI invocation for lane workers and reviewers."""
    argv = [
        agy_binary(),
        "--dangerously-skip-permissions",
        "--effort", os.environ.get("ARC_AGY_EFFORT", "high"),
        "--disable-slash-commands",
        "--output-format", "stream-json",
    ]
    if settings_path:
        argv += ["--settings", str(settings_path)]
    if add_dir:
        argv += ["--add-dir", str(add_dir)]
    use_model = os.environ.get("ARC_AGY_MODEL") or (
        model if model and not str(model).lower().startswith("claude") else None
    )
    if use_model:
        argv += ["--model", str(use_model)]
    if resume_session:
        argv += ["--resume", str(resume_session)]
    if brief_file and len(brief.encode("utf-8", errors="ignore")) > 90_000:
        prompt_arg = f"Read and execute the complete task brief at {brief_file} immediately."
    else:
        prompt_arg = brief
    argv.append(f"--print={prompt_arg}")
    return argv


def _git(*args: str, cwd: Path | str | None = None, check: bool = True) -> str:
    p = subprocess.run(["git", *args], cwd=str(ROOT if cwd is None else cwd), capture_output=True, text=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {p.stderr.strip()[:400]}")
    return p.stdout.strip()


# What a dry run's sparse checkouts hold besides top-level files (cone mode also takes each parent folder's own files):
# the mock lanes' change files, a port lane's notes, and the Resin registry a port edits and the engine job reads.
SPARSE = ("arc_levers", "docs/ports", "engine/resin/deploy")


def _sparse(path: Path) -> None:
    """Cone mode, set in its own step: before git 2.35, `set --cone` takes "--cone" for a folder, and the checkout then
    loses every top-level file, arc_engine.json (the tuned settings) among them."""
    _git("sparse-checkout", "init", "--cone", cwd=path)
    _git("sparse-checkout", "set", *SPARSE, cwd=path)


def _assert_wt_root_outside_repo() -> None:
    """Lane clones MUST live outside ROOT: denied_tools() blocks Edit/Write under /{ROOT}/** to protect the shared
    checkout, which would silently deny every file edit if ARC_WT_ROOT pointed inside ROOT."""
    root_res = ROOT.resolve()
    wt_res = WT_ROOT.resolve()
    if wt_res == root_res or root_res in wt_res.parents:
        raise RuntimeError(
            f"ARC_WT_ROOT ({wt_res}) must be outside ARC_HOME ({root_res}); "
            f"denied_tools() blocks Edit/Write under /{ROOT}/**"
        )


def worktree(rid: str, name: str, base: str, sparse: bool = False) -> tuple[Path, str]:
    """Create (or reuse) the worktree for `name` on branch run/<rid>/<name>, branched from `base`.
    sparse (dry runs): only top-level files and the SPARSE folders are checked out; commits keep every other file."""
    _assert_wt_root_outside_repo()
    path = WT_ROOT / rid / name
    branch = f"run/{rid}/{name}"
    if (path / ".git").exists():
        return path, branch
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = subprocess.run(["git", "rev-parse", "--verify", "--quiet", branch], cwd=str(ROOT),
                            capture_output=True).returncode == 0
    args = ["worktree", "add"] + (["--no-checkout"] if sparse else [])
    args += [str(path), branch] if exists else ["-b", branch, str(path), base]
    _git(*args)
    if sparse:
        _sparse(path)
        _git("checkout", branch, cwd=path)
    return path, branch


def remove_worktree(path: Path) -> None:
    """Remove an ephemeral git worktree checkout from disk and git's worktree list.

    Tolerates already-removed paths and cleans up any residual directory without deleting
    any Git branch or commit. Never removes the main repository checkout (`ROOT`).
    """
    p = Path(path)
    try:
        if p.resolve() == ROOT.resolve():
            raise ValueError(f"refusing to remove main repository checkout: {p}")
    except OSError:
        pass
    res = subprocess.run(
        ["git", "worktree", "remove", "--force", str(p)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    if p.exists():
        shutil.rmtree(p, ignore_errors=True)
    if res.returncode != 0:
        subprocess.run(
            ["git", "worktree", "prune"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )


def lane_clone(rid: str, name: str, base: str, sparse: bool = False) -> tuple[Path, str]:
    """A lane agent's own repository: a shared clone of the main repository (it reads the main repository's objects
    and writes only its own), on branch run/<rid>/<name> at `base`. The orchestrator fetches the branch back."""
    _assert_wt_root_outside_repo()
    path = WT_ROOT / rid / name
    branch = f"run/{rid}/{name}"
    if (path / ".git").is_dir():
        return path, branch
    path.parent.mkdir(parents=True, exist_ok=True)
    _git("clone", "-q", "--shared", "--no-checkout", str(ROOT), str(path))
    if sparse:
        _sparse(path)
    _git("checkout", "-q", "-b", branch, base, cwd=path)
    _git("config", "user.name", f"arc lane {name}", cwd=path)
    _git("config", "user.email", f"{name}@arc.local", cwd=path)
    return path, branch


def blind_clone(rid: str, name: str, source_branch: str) -> tuple[Path, str]:
    """A blind test's agent repository: a clone of ONE commit (source_branch's, the blind base) with no history, no other
    branches and no shared objects, on branch run/<rid>/<name>. The orchestrator fetches the branch back as usual."""
    _assert_wt_root_outside_repo()
    path = WT_ROOT / rid / name
    branch = f"run/{rid}/{name}"
    if (path / ".git").is_dir():
        return path, branch
    path.parent.mkdir(parents=True, exist_ok=True)
    _git("-c", "protocol.file.allow=always", "clone", "-q", "--no-local", "--depth", "1", "--single-branch", "--no-tags",
         "--branch", source_branch, f"file://{ROOT}", str(path))
    _git("remote", "remove", "origin", cwd=path)
    _git("checkout", "-q", "-b", branch, cwd=path)
    _git("config", "user.name", f"arc lane {name}", cwd=path)
    _git("config", "user.email", f"{name}@arc.local", cwd=path)
    return path, branch


def git_config_sha(clone: Path | str) -> str:
    """The clone's .git/config as the orchestrator wrote it: the lane tool refuses to run git if it changes."""
    return hashlib.sha256((Path(clone) / ".git" / "config").read_bytes()).hexdigest()


def fetch(clone: Path | str, branch: str, commit: str) -> bool:
    """Bring a lane's branch into the main repository; True when `commit` is on it."""
    p = subprocess.run(["git", "-c", "protocol.file.allow=always", "fetch", "-q", "--no-tags", str(clone),
                        f"+refs/heads/{branch}:refs/heads/{branch}"], cwd=str(ROOT), capture_output=True, text=True)
    if p.returncode != 0:
        return False
    return subprocess.run(["git", "merge-base", "--is-ancestor", commit, f"refs/heads/{branch}"], cwd=str(ROOT),
                          capture_output=True).returncode == 0


def main_objects() -> Path:
    """The main repository's object store (a worktree's common one): the only store a lane clone may borrow from."""
    common = Path(_git("rev-parse", "--git-common-dir"))
    return ((ROOT / common) if not common.is_absolute() else common).resolve() / "objects"


def head(path: Path | str) -> str:
    return _git("rev-parse", "HEAD", cwd=path)


def dirty(path: Path | str) -> bool:
    return bool(_git("status", "--porcelain", "--untracked-files=no", cwd=path))


def _merge_json_3way(base: object, ours: object, theirs: object) -> tuple[bool, object]:
    """Strict 3-way deep merge for JSON objects (e.g. arc_engine.json): merges non-overlapping keys
    from ours and theirs relative to base; returns (False, None) on any genuine same-key conflict."""
    if ours == theirs:
        return True, ours
    if ours == base:
        return True, theirs
    if theirs == base:
        return True, ours
    if isinstance(ours, dict) and isinstance(theirs, dict):
        base_d = base if isinstance(base, dict) else {}
        out: dict = {}
        for k in sorted(set(base_d) | set(ours) | set(theirs)):
            in_b, in_o, in_t = k in base_d, k in ours, k in theirs
            if in_o and in_t:
                ok, val = _merge_json_3way(base_d.get(k) if in_b else _MISSING, ours[k], theirs[k])
                if not ok:
                    return False, None
                out[k] = val
            elif in_o:
                if not in_b or ours[k] != base_d[k]:  # kept/added by ours unless theirs deleted an unchanged base key
                    if in_b and not in_t:
                        return False, None
                    out[k] = ours[k]
            elif in_t:
                if not in_b or theirs[k] != base_d[k]:
                    if in_b and not in_o:
                        return False, None
                    out[k] = theirs[k]
        return True, out
    return False, None


_MISSING = object()


def _try_resolve_json_conflicts(into: Path, files: list[str], branch: str) -> dict | None:
    """When a git merge conflicts ONLY on arc_engine.json, resolve via strict 3-way JSON dict merge."""
    if not files or any(f != "arc_engine.json" for f in files):
        return None
    stages: list[object] = []
    for stage in (1, 2, 3):
        p = subprocess.run(["git", "show", f":{stage}:arc_engine.json"], cwd=str(into), capture_output=True, text=True)
        if p.returncode != 0:
            stages.append({})
            continue
        try:
            stages.append(json.loads(p.stdout))
        except ValueError:
            return None
    ok, merged = _merge_json_3way(stages[0], stages[1], stages[2])
    if not ok or not isinstance(merged, dict):
        return None
    (into / "arc_engine.json").write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n")
    _git("add", "arc_engine.json", cwd=into)
    c = subprocess.run(["git", "commit", "--no-edit", "-m", f"integrate {branch}"],
                       cwd=str(into), capture_output=True, text=True)
    if c.returncode != 0:
        return None
    return {"ok": True, "commit": head(into), "resolved": ["arc_engine.json"]}


def merge(into: Path, branch: str) -> dict:
    """Merge a lane branch into the integration worktree. On conflict the merge is aborted (nothing is deleted),
    except pure non-overlapping JSON config merges on arc_engine.json which are resolved via strict 3-way dict merge.
    A commit that was merged and taken back is already in the history, so git would call it up to date and leave its
    change out: its revert is reverted instead."""
    undo = _reverted(into, branch)
    if undo:
        r = revert_merge(into, undo)
        return {"ok": True, "commit": r["commit"]} if r["ok"] else {"ok": False, "conflicts": [], "error": r["error"]}
    p = subprocess.run(["git", "merge", "--no-ff", "--no-edit", "-m", f"integrate {branch}", branch],
                       cwd=str(into), capture_output=True, text=True)
    if p.returncode == 0:
        return {"ok": True, "commit": head(into)}
    files = _git("diff", "--name-only", "--diff-filter=U", cwd=into, check=False).splitlines()
    resolved = _try_resolve_json_conflicts(into, files, branch)
    if resolved is not None:
        return resolved
    subprocess.run(["git", "merge", "--abort"], cwd=str(into), capture_output=True)
    return {"ok": False, "conflicts": files, "error": (p.stdout + p.stderr)[-400:]}


def _reverted(into: Path, branch: str) -> str | None:
    """The commit that took an earlier merge of `branch` back out, if its change is out now."""
    tip = _git("rev-parse", f"{branch}^{{commit}}", cwd=into)
    if subprocess.run(["git", "merge-base", "--is-ancestor", tip, "HEAD"], cwd=str(into)).returncode != 0:
        return None
    last, undo = None, None  # walk the first-parent history forward: in by its merge, out by a revert, in by that one's revert
    for rec in _git("log", "--first-parent", "--reverse", "--format=%H%x1f%P%x1f%b%x1e", cwd=into).split("\x1e"):
        sha, parents, body = (rec.strip().split("\x1f") + ["", ""])[:3]
        if tip in parents.split()[1:]:
            last, undo = sha, None
        elif last and f"This reverts commit {last}" in body:
            last, undo = sha, (sha if undo is None else None)
    return undo


def tree(into: Path, commit: str = "HEAD") -> str:
    return _git("rev-parse", "--verify", f"{commit}^{{tree}}", cwd=into)


def revert_merge(into: Path, commit: str) -> dict:
    """Revert a merge, or a revert of one (history kept)."""
    main = ["-m", "1"] if len(_git("rev-list", "--parents", "-n", "1", commit, cwd=into).split()) > 2 else []
    p = subprocess.run(["git", "revert", "--no-edit", *main, commit], cwd=str(into), capture_output=True, text=True)
    if p.returncode:
        subprocess.run(["git", "revert", "--abort"], cwd=str(into), capture_output=True)
    return {"ok": p.returncode == 0, "commit": head(into) if p.returncode == 0 else None, "error": p.stderr[-300:]}


def render(lane: str, ctx: dict, common: bool = True) -> str:
    """A lane's brief: its own template, then the run's common context (lane agents only: the reviewer gets its
    template alone, with no run context and no author conclusions)."""
    body = string.Template((BRIEFS / f"{lane}.md").read_text()).safe_substitute(ctx)
    if not common:
        return body
    return body + "\n\n" + string.Template((BRIEFS / "_common.md").read_text()).safe_substitute(ctx)


# The independent reviewer reads; it never edits, runs commands or reaches the network.
REVIEW_TOOLS = ["Read", "Glob", "Grep"]
REVIEW_DENIED = ["Edit", "Write", "NotebookEdit", "Bash", "WebFetch", "WebSearch"]


def claude_argv(brief: str, budget_usd: float, session: str, model: str | None = None, read_only: bool = False,
                add_dir: Path | None = None, clone: Path | None = None, resume: bool = False) -> list[str]:
    """The headless Claude Code command for an agent. read_only (the reviewer): REVIEW_TOOLS, user settings only (no
    project CLAUDE.md or .claude/ settings load), and the checkout reached through --add-dir. resume: continue the
    session `session` (its context kept) with `brief` as the next message."""
    argv = [claude_binary(), "-p", brief, "--output-format", "stream-json", "--verbose", "--permission-mode", "dontAsk",
            "--max-budget-usd", f"{budget_usd:.2f}", "--resume" if resume else "--session-id", session,
            "--allowedTools", *(REVIEW_TOOLS if read_only else allowed_tools()),
            "--disallowedTools", *(REVIEW_DENIED + denied_tools() if read_only else denied_tools(clone))]
    if read_only:
        argv += ["--setting-sources", "user"] + (["--add-dir", str(add_dir)] if add_dir else [])
    if model:
        argv[3:3] = ["--model", model]
    return argv


def spool_dir(rid: str, agent: str) -> Path:
    """Where an agent's lane tool writes its requests (the only part of the run directory it can write)."""
    return ROOT / "runs" / rid / "spool" / agent


def start(rid: str, agent: str, lane: str, brief: str, cwd: Path, *, mock: bool, budget_usd: float,
          extra: dict | None = None, model: str | None = None, read_only: bool = False,
          add_dir: Path | None = None, model_socket: Path | None = None, resume_session: str | None = None) -> dict:
    """Start one agent detached (its own process group) inside the sandbox (arc/sandbox.py). Returns its record.
    A lane agent works in `cwd`, its own clone: it reads arc/, its run's ledger and spec and the object stores its
    clone borrows, and writes only the clone, its spool and its isolated HOME. read_only: the reviewer (REVIEW_TOOLS,
    user settings only), started in an empty `cwd`, with the checkout `add_dir` read-only. A real agent reaches the
    model API only through `model_socket`, the orchestrator's proxy."""
    d = ROOT / "runs" / rid / "agents" / agent
    d.mkdir(parents=True, exist_ok=True)
    if resume_session:  # the same session continues: its brief stays, the new message is kept beside it
        (d / f"resume-{len(list(d.glob('resume-*.md'))) + 1}.md").write_text(brief)
    else:
        (d / "brief.md").write_text(brief)
    stream = d / "stream.jsonl"  # appended to: a resumed session's output follows the first part's
    session = resume_session or str(uuid.uuid4())
    spool = spool_dir(rid, agent)
    spool.mkdir(parents=True, exist_ok=True)
    home = isolated_home(d / "home")
    run = ROOT / "runs" / rid
    ro: list[Path | str] = [ROOT / "arc"]
    rw: list[Path] = [cwd, home]
    if read_only:
        ro += [add_dir] if add_dir else []
    else:
        results = run / "results" / agent  # its GPU jobs' results (docs/gpu_jobs.md), written by the orchestrator
        results.mkdir(parents=True, exist_ok=True)
        (run / "keys").mkdir(parents=True, exist_ok=True)  # the job-verdict public key: a folder, never a file
        ro += [run / "ledger", run / "spec.json", results, run / "keys"] + \
            [p for p in sandbox.object_stores(cwd, main_objects()) if p != (cwd / ".git" / "objects").resolve()]
        if (run / "checkpoint_meta").is_dir():
            ro.append(run / "checkpoint_meta")  # read-only model config/modeling/tokenizer/template metadata for port lanes
        if lane == "kernels" and KAR_REPO is not None and KAR_REPO.is_dir():
            ro.append(KAR_REPO)  # kar's driver runs inside the sandbox and sends GPU work as job requests
        rw.append(spool)
    env = {"HOME": str(home), "ARC_HOME": str(ROOT), "ARC_RUN": rid, "ARC_AGENT": agent, **AGENT_ENV}
    if mock:
        cmd = [PY, str(ROOT / "arc" / "mock_agent.py"), "--run", rid, "--agent", agent, "--lane", lane,
               "--extra", json.dumps(extra or {})]
        env.update({k: os.environ[k] for k in DRY_RUN_KNOBS if k in os.environ})
        mode_name = "mock"
        allow_net = False
        use_socket = model_socket
    elif active_backend() == "agy":
        mode_name = "agy"
        settings_path = agy_settings_file(d / "agy_settings.json", read_only=read_only,
                                          clone=None if read_only else cwd, spool=None if read_only else spool)
        brief_file = (d / f"resume-{len(list(d.glob('resume-*.md')))}.md") if resume_session else (d / "brief.md")
        cmd = agy_argv(
            brief,
            read_only=read_only,
            add_dir=add_dir if read_only else cwd,
            settings_path=settings_path,
            model=model,
            resume_session=resume_session,
            brief_file=brief_file,
        )
        agy_env = {
            k: v for k, v in os.environ.items()
            if k not in ("ARC_OPERATOR_SECRET", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "ANTHROPIC_API_KEY")
        }
        agy_env.update({
            "ARC_HOME": str(ROOT),
            "ARC_RUN": rid,
            "ARC_AGENT": agent,
            **AGENT_ENV,
        })
        if extra and extra.get("budget_min"):
            agy_env["ARC_NEON_TIMEOUT_SECS"] = str(int(extra["budget_min"]) * 60)
        gkey = gemini_api_key()
        if gkey:
            agy_env["GEMINI_API_KEY"] = gkey
        with open(stream, "ab") as out, open(d / "stderr.log", "ab") as err:
            p = subprocess.Popen(cmd, cwd=str(cwd), stdout=out, stderr=err, stdin=subprocess.DEVNULL,
                                 env=agy_env, start_new_session=True)
        (d / "pid").write_text(str(p.pid))
        return {"agent": agent, "lane": lane, "pid": p.pid, "session": session, "worktree": str(cwd),
                "mode": mode_name, "stream_file": str(stream.relative_to(ROOT)),
                "brief": str((d / "brief.md").relative_to(ROOT)), "budget_usd": budget_usd, "sandbox": "agy-settings",
                "spool": None if read_only else str(spool.relative_to(ROOT)),
                "git_config_sha": None if read_only or not (cwd / ".git" / "config").is_file() else git_config_sha(cwd),
                "allowed_tools": None if mock else (REVIEW_TOOLS if read_only else allowed_tools())}
    else:
        mode_name = "claude"
        allow_net = False
        use_socket = model_socket
        if not model_socket:
            raise SandboxUnavailable("no model-API proxy socket: a real agent has no other way to the model")
        ro.append(claude_binary())
        cmd = sandbox.through_proxy(claude_argv(brief, budget_usd, session, model, read_only, add_dir,
                                                None if read_only else cwd, resume=bool(resume_session)))
    (home / ".claude" / "settings.json").chmod(0o444)
    git = cwd / ".git"
    ro_inside = [git / "config", git / "hooks", git / "info", git / "objects" / "info"] if git.is_dir() else []
    for q in ro_inside + [git, git / "objects"]:  # what the agent could have swapped for a link out of its clone
        if q.is_symlink() or (q.exists() and cwd.resolve() not in q.resolve().parents):
            raise SandboxUnavailable(f"{q} is a link or leads out of the clone; the agent's clone is not started")
    ro_inside.append(home / ".claude" / "settings.json")
    argv = sandbox.argv(ro, rw, cwd, cmd, env, ro_inside=ro_inside, model_socket=use_socket, allow_net=allow_net)
    pop_env = {**os.environ, **env} if sandbox._worktree_sandbox_mode() else {"PATH": "/usr/bin:/bin"}
    with open(stream, "ab") as out, open(d / "stderr.log", "ab") as err:
        p = subprocess.Popen(argv, cwd=str(cwd), stdout=out, stderr=err, stdin=subprocess.DEVNULL,
                             env=pop_env, start_new_session=True)
    (d / "pid").write_text(str(p.pid))
    return {"agent": agent, "lane": lane, "pid": p.pid, "session": session, "worktree": str(cwd),
            "mode": mode_name, "stream_file": str(stream.relative_to(ROOT)),
            "brief": str((d / "brief.md").relative_to(ROOT)), "budget_usd": budget_usd, "sandbox": "bubblewrap",
            "spool": None if read_only else str(spool.relative_to(ROOT)),
            "git_config_sha": None if read_only or not (cwd / ".git" / "config").is_file() else git_config_sha(cwd),
            "allowed_tools": None if mock else (REVIEW_TOOLS if read_only else allowed_tools())}


def kar_driver_argv(rid: str, agent: str, run_dir: Path, cmd: list[str], model_socket: Path | None) -> list[str]:
    """kar's driver for a lane's `kar` request (docs/launcher.md, "Nested views"): started by the orchestrator, never
    by the lane agent (which could steer it through its environment), in its own sandbox. It is the one sandbox
    allowed user namespaces, to give each of kar's coding agents a narrower view (arc/sandbox_nest.py --kar-agent).
    Writable: the kar run folder and the lane's spool (GPU job requests); read-only: arc, kar, the run's keys, its
    results, spec and ledger; the model API through the lane agent's proxy."""
    run = ROOT / "runs" / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    spool = spool_dir(rid, agent)
    spool.mkdir(parents=True, exist_ok=True)
    for d in (run / "keys", run / "results" / agent):
        d.mkdir(parents=True, exist_ok=True)
    ro: list[Path | str] = [ROOT / "arc", *([KAR_REPO] if KAR_REPO is not None else []),
                            run / "keys", run / "results" / agent, run / "spec.json", run / "ledger"]
    if model_socket:
        ro.append(claude_binary())
    kar_str = str(KAR_REPO) if KAR_REPO is not None else ""
    env = {"HOME": str(run_dir), "ARC_HOME": str(ROOT), "ARC_RUN": rid, "ARC_AGENT": agent,
           **({"KAR_REPO": kar_str} if kar_str else {}),
           "PYTHONPATH": f"{ROOT}:{kar_str}" if kar_str else str(ROOT),
           "PYTHONDONTWRITEBYTECODE": "1", **AGENT_ENV}
    return sandbox.argv(ro, [run_dir, spool], run_dir, sandbox.through_proxy(cmd) if model_socket else cmd, env,
                        model_socket=model_socket, userns=True)


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:  # reap our own zombie children
        return os.waitpid(pid, os.WNOHANG) == (0, 0)
    except ChildProcessError:
        return True


def stop(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass


def session_id(rid: str, agent: str) -> str | None:
    """Actual conversation/session id recorded in stream.jsonl (used by agy --resume)."""
    f = ROOT / "runs" / rid / "agents" / agent / "stream.jsonl"
    if not f.exists():
        return None
    cid = None
    for ln in f.read_text(errors="replace").splitlines():
        try:
            e = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if isinstance(e, dict):
            if e.get("conversation_id"):
                cid = str(e["conversation_id"])
            elif isinstance(e.get("result"), dict) and e["result"].get("conversation_id"):
                cid = str(e["result"]["conversation_id"])
            elif e.get("session_id"):
                cid = str(e["session_id"])
    return cid


def outcome(rid: str, agent: str) -> dict:
    """Parse the agent's stream-json (both Neon/agy and legacy Claude formats): turns, cost, denials, final text."""
    f = ROOT / "runs" / rid / "agents" / agent / "stream.jsonl"
    res: dict = {"turns": 0, "cost_usd": 0.0, "denials": 0, "result": None, "subtype": None, "tool_calls": 0}
    if not f.exists():
        return res
    for ln in f.read_text(errors="replace").splitlines():
        try:
            e = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if not isinstance(e, dict):
            continue
        # Neon / agy stream-json schema
        ev = e.get("event")
        if ev == "step_update":
            su = e.get("step_update") or {}
            st_type = str(su.get("step_type") or "")
            if su.get("state") == "DONE":
                if "tool" in st_type or st_type in ("run_command", "view_file", "replace_file_content",
                                                    "multi_replace_file_content", "write_to_file", "grep_search",
                                                    "find_by_name", "list_dir", "search_web"):
                    res["tool_calls"] += 1
                elif st_type == "agent_response":
                    res["turns"] += 1
        elif ev == "result" and isinstance(e.get("result"), dict):
            r = e["result"]
            status = str(r.get("status") or "").lower()
            usage = r.get("usage") if isinstance(r.get("usage"), dict) else None
            if usage:
                res["usage"] = {
                    "input_tokens": int(usage.get("input_tokens") or 0),
                    "output_tokens": int(usage.get("output_tokens") or 0),
                    "thinking_tokens": int(usage.get("thinking_tokens") or 0),
                    "cache_read_tokens": int(usage.get("cache_read_tokens") or 0),
                }
            res.update(
                subtype="success" if status in ("success", "ok", "done") else (status or "error"),
                result=str(r.get("response") or r.get("error") or "")[:2000],
                turns=int(r.get("num_turns") or res["turns"] or 1),
            )
        # Legacy Claude stream-json schema
        elif e.get("type") == "assistant":
            res["turns"] += 1
            res["tool_calls"] += sum(1 for c in e.get("message", {}).get("content", []) if c.get("type") == "tool_use")
        elif e.get("type") == "result":  # Claude --resume reports cumulative total_cost_usd across parts
            res.update(cost_usd=max(res["cost_usd"], float(e.get("total_cost_usd") or 0)), subtype=e.get("subtype"),
                       result=str(e.get("result") or "")[:2000], denials=len(e.get("permission_denials") or []),
                       turns=e.get("num_turns") or res["turns"])
    return res


# An agent the model API cut off (rate limit, overload, expired OAuth token) is resumed, not judged: arc/orchestrator.py _wait.
API_LIMIT = re.compile(r"API Error[^\n]*?(\b401\b|\b429\b|\b529\b|rate limit|overloaded|token has expired|RESOURCE_EXHAUSTED|UNAVAILABLE)", re.I)
API_RESUMES = 3
API_BACKOFF_S = (120.0, 300.0, 600.0)


def api_limited(out: dict) -> bool:
    """Whether the agent's last part ended because the model API refused it, not by its own choice."""
    return bool(API_LIMIT.search(str(out.get("result") or "")))


def extract_agy_response(raw_out: str) -> str:
    """Extract the final response text from `agy` output across stream-json (NDJSON), flat JSON, or nested result JSON."""
    if not raw_out:
        return ""
    stripped = raw_out.strip()
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            if obj.get("response"):
                return str(obj["response"])
            if isinstance(obj.get("result"), dict) and obj["result"].get("response"):
                return str(obj["result"]["response"])
    except ValueError:
        pass
    text = None
    for ln in stripped.splitlines():
        try:
            e = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if not isinstance(e, dict):
            continue
        if e.get("event") == "result" and isinstance(e.get("result"), dict) and e["result"].get("response"):
            text = str(e["result"]["response"])
        elif e.get("response") and not e.get("event"):
            text = str(e["response"])
    return text if text is not None else raw_out


def result_text(rid: str, agent: str) -> str | None:
    """The agent's final message in full (outcome() keeps 2,000 characters for the ledger)."""
    f = ROOT / "runs" / rid / "agents" / agent / "stream.jsonl"
    text = None
    if f.exists():
        for ln in f.read_text(errors="replace").splitlines():
            try:
                e = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if not isinstance(e, dict):
                continue
            if e.get("event") == "result" and isinstance(e.get("result"), dict):
                text = str(e["result"].get("response") or "")
            elif e.get("type") == "result":
                text = str(e.get("result") or "")
    return text


if __name__ == "__main__":
    print(json.dumps({"allowed": allowed_tools(), "denied": denied_tools(), "wt_root": str(WT_ROOT)}, indent=1))
    sys.exit(0)

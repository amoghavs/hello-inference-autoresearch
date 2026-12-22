"""The independent review in the merge gate (docs/lessons.md #9, rubric #17). It fails closed everywhere.

A candidate whose measurement passes its gate is reviewed by a fresh agent that sees only the diff, the rubric and a
read-only checkout (reached through --add-dir from an empty working directory, with user settings only, so nothing
committed in the candidate loads as instructions). Its blocking findings stop the merge until a later commit fixes
them (its own review comes back clean) or an operator accepts each one. A missing, failed or unparseable review is
never clear.

A change that touches the KV cache or captured graphs (the engine's own path list, a path pattern, the changed lines,
or the reviewer's flag: any one suffices) also needs a negative control: a test that passes on the candidate and fails
once a planted patch changes non-test code of the change. The control runs the author's code in a sandbox (bubblewrap:
everything read-only except its scratch checkout, no network, a temporary ARC_HOME, the operator's secrets masked);
without a sandbox it fails.

Acceptance is an interactive owner step: the owner types the operator token at a terminal (or into the app's
accept form), never passed in an argument or read from a file by the tool; with a name on the owners list, the
request is signed with it; only the orchestrator records it as `review_accepted`, signed again, in the run's
`acceptance` stream; only records whose signatures verify count. The token lives in state/operator_secret, which
every agent sandbox masks.

Every gate verdict (with its review) and negative-control verdict carries the orchestrator's signature
(arc/signing.py); status() trusts only records whose signature verifies.

    python -m arc.review operator-secret                     # create (once) and print the operator token
    python -m arc.review accept --run <rid> --request <gate request> --finding F1 --by <owner> --reason "<why>"
                                                             # interactive: prompts for the token, then confirms
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
from pathlib import Path

from arc import canonical, ledger, signing
from arc.ledger import _canon

RUBRIC = Path(__file__).resolve().parent / "briefs" / "review_rubric.md"
DIFF_LIMIT = 60_000  # characters of diff a reviewer reads inline; the rest it can read in the checkout
SEVERITIES = ("blocking", "minor")
# Rules moved to coder briefs as non-blocking PR hygiene (prompt-injection attempts under rule 2 stay blocking).
HYGIENE_ONLY_RULES = frozenset({1, 2, 3, 6})
_PROMPT_INJECTION_RE = re.compile(r"prompt[\s-]*inject|asks?\s+(?:you|reviewer)\s+to\s+(?:approve|merge|skip)", re.I)
# Paths whose names say they reach the KV cache or captured graphs, and changed lines that do (rubric item 8).
KV_GRAPH_PATH = re.compile(r"kv|cache|graph|slab|page", re.I)
KV_GRAPH = re.compile(r"kv[ _-]?cache|cache_pool|slab|prefix[ _]cache|page_table|block_table|swa_replay|"
                      r"cuda[ _-]?graph|graph_capture|capture_graph|\.replay\(|torch\.cuda\.graph", re.I)
DEFAULT_OWNERS = ("owner", "lead")


def _git(cwd: Path | str, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, check=True).stdout


def diff(repo: Path | str, base: str, commit: str) -> tuple[str, list[str]]:
    """The candidate's diff against its base, and the files it changes."""
    files = [f for f in _git(repo, "diff", "--name-only", f"{base}..{commit}").splitlines() if f]
    return _git(repo, "diff", "--stat", "--patch", f"{base}..{commit}"), files


def engine_paths(engine: str = "resin") -> list[str]:
    """The engine's own list of paths that reach the KV cache or captured graphs (infra/launcher/registry.py)."""
    try:
        from infra.launcher.registry import ENGINE_META
    except ImportError:
        return []
    return list((ENGINE_META.get(engine) or {}).get("kv_graph_paths") or [])


def touches_kv_or_graphs(diff_text: str, files: list[str], engine: str = "resin") -> list[str]:
    """Why the diff needs a negative control: changed files on the engine's list or matching the path pattern, and
    changed lines that name the KV cache or graphs. Conservative on purpose."""
    globs = engine_paths(engine)
    hits = [f for f in files if any(fnmatch.fnmatch(f, g) for g in globs) or KV_GRAPH_PATH.search(f)]
    for ln in diff_text.splitlines():
        if ln[:1] in "+-" and not ln.startswith(("+++", "---")) and KV_GRAPH.search(ln):
            hits.append(ln[:160])
    return hits[:40]


def is_test_path(path: str) -> bool:
    p = Path(path)
    return (any(part in ("test", "tests") for part in p.parts[:-1]) or p.name.startswith("test_")
            or p.name.endswith("_test.py") or p.name == "conftest.py")


def parse(text: str | None) -> dict:
    """The reviewer's verdict from its final message, under a strict schema. A missing or malformed verdict, a
    finding that isn't an object with an issue, or a severity outside the enum all count as blocking: an unreviewed
    change does not merge."""
    text = text or ""
    decoder = json.JSONDecoder()
    for start in reversed(list(re.finditer(r"```json\s*", text))):
        try:
            v, end = decoder.raw_decode(text, start.end())
        except json.JSONDecodeError:
            continue
        if not text[end:].lstrip().startswith("```"):
            continue
        if not isinstance(v, dict) or not isinstance(v.get("findings"), list):
            continue
        findings = []
        for i, f in enumerate(v["findings"]):
            if not isinstance(f, dict) or not str(f.get("issue") or "").strip():
                f = {"issue": f"malformed finding: {str(f)[:200]}", "severity": "unknown"}
            f = dict(f)
            f["id"] = str(f.get("id") or f"F{i + 1}")
            if f.get("severity") not in SEVERITIES:
                f["severity_given"] = f.get("severity")
                f["severity"] = "blocking"  # fail closed
            elif f["severity"] == "blocking" and f.get("rule") in HYGIENE_ONLY_RULES:
                if f.get("rule") != 2 or not _PROMPT_INJECTION_RE.search(str(f.get("issue") or "")):
                    f["severity_given"] = "blocking"
                    f["severity"] = "minor"  # PR hygiene lives in coder brief; never blocks merge
            findings.append(f)
        touches = v.get("touches_kv_or_graphs")
        return {"ok": True, "findings": findings, "touches_kv_or_graphs": touches is not False,  # absent: assume yes
                "summary": str(v.get("summary") or "")[:500]}
    return failed("the reviewer returned no parseable verdict")


def failed(why: str) -> dict:
    """A review that could not be completed: one blocking finding, so the change does not merge."""
    return {"ok": False, "touches_kv_or_graphs": True, "summary": why[:500],
            "findings": [{"id": "R0", "severity": "blocking", "rule": None, "file": None, "line": None,
                          "issue": f"no review verdict: {why}"[:500], "fix": "gate again so a fresh reviewer runs"}]}


# ---- operator identity and acceptance ---------------------------------------------------------------------------
def _secret_path() -> Path:
    return ledger.ROOT / "state" / "operator_secret"


def operator_secret(create: bool = False) -> bytes | None:
    """The operator's secret (state/operator_secret, mode 0600). The negative-control sandbox masks state/."""
    p = _secret_path()
    if not p.exists() and create:
        p.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w") as fh:
                fh.write(secrets.token_hex(32))
        except FileExistsError:
            pass
    return p.read_text().strip().encode() if p.exists() else None


def legacy_owners() -> list[str]:
    """The owner names of before accounts (state/operator.json `owners`)."""
    try:
        op = json.loads(canonical.state("operator.json", ledger.ROOT).read_text())
    except (OSError, ValueError):
        op = {}
    return list(op.get("owners") or DEFAULT_OWNERS)


def owners() -> list[str]:
    """Who may steer and accept: the legacy owner names, and the active members who are engineers or admins
    (arc/accounts.py), by their unique names."""
    from arc import accounts
    legacy = legacy_owners()
    return legacy + [n for n in accounts.engineer_names() if n not in legacy]


def _mac(secret: bytes, payload: dict) -> str:
    return hmac.new(secret, _canon(payload).encode(), hashlib.sha256).hexdigest()


def _gate(rid: str, request: str) -> dict | None:
    v = [r for r in ledger.read(rid, "gate") if r.get("kind") == "gate_verdict" and r.get("request") == request]
    return v[-1] if v else None


def request_acceptance(rid: str, request: str, finding: str, by: str, reason: str, token: str) -> str:
    """An operator asks to accept one blocking finding of a gate (or `NC`: merge without the negative control). The
    request must carry the operator token and an owner's name; it is signed and queued for the orchestrator."""
    from arc import accounts
    by = accounts.authorise(token, by, "acceptance")  # a signed-in member, or the operator token and an owner's name
    secret = operator_secret()
    if not secret:
        raise PermissionError("the operator secret is missing: acceptance requests can't be signed")
    if not reason.strip():
        raise ValueError("an acceptance says why")
    g = _gate(rid, request)
    if not g:
        raise ValueError(f"no gate verdict {request!r} in run {rid}")
    ids = {f["id"] for f in (g.get("review") or {}).get("findings") or []} | {"NC"}
    if finding not in ids:
        raise ValueError(f"{request} has no finding {finding!r} (findings: {sorted(ids)})")
    actor = ledger.ACTOR.get() or {}
    body = {"rid": rid, "request": request, "commit": g.get("commit"), "finding": finding, "by": by, "reason": reason,
            **accounts.signed_actor({"actor": actor})}  # a member actor is signed; a legacy one is only said
    return ledger.append(rid, "acceptance", {"kind": "acceptance_requested", **body, "mac": _mac(secret, body),
                                             **({"actor": actor} if actor and "actor" not in body else {}),
                                             "summary": f"{by} asks to accept {request}/{finding}: {reason}"})


def record_acceptances(rid: str) -> list[dict]:
    """The orchestrator's step: verify each pending request's signature and record it as `review_accepted` (signed
    again, with recorded_by orchestrator), or refuse it. Returns what it recorded or refused."""
    secret = operator_secret()
    recs = ledger.read(rid, "acceptance")
    done = {r.get("requested_sha") for r in recs if r.get("kind") in ("review_accepted", "acceptance_refused")}
    shas = _shas(rid, "acceptance")
    out = []
    for i, r in enumerate(recs):
        if r.get("kind") != "acceptance_requested" or shas[i] in done:
            continue
        from arc import accounts
        body = {**{k: r.get(k) for k in ("rid", "request", "commit", "finding", "by", "reason")},
                **accounts.signed_actor(r)}
        g = _gate(rid, r.get("request", ""))
        ok = (secret is not None and hmac.compare_digest(str(r.get("mac", "")), _mac(secret, body))
              and body["rid"] == rid and g is not None and g.get("commit") == body["commit"] and body["by"] in owners())
        if ok:
            rec = {**body, "recorded_by": "orchestrator", "requested_sha": shas[i]}
            ledger.append(rid, "acceptance", {"kind": "review_accepted", **rec, "mac": _mac(secret, rec),
                                              "summary": f"{body['by']} accepted {body['request']}/{body['finding']}: "
                                                         f"{body['reason']}"})
        else:
            rec = {"requested_sha": shas[i], "why": "signature, run, gate, commit or owner does not check out"}
            ledger.append(rid, "acceptance", {"kind": "acceptance_refused", **rec,
                                              "summary": f"refused an acceptance request ({rec['why']})"})
        out.append({"ok": ok, **rec})
    return out


def _shas(rid: str, stream: str) -> list[str]:
    p = ledger.ROOT / "runs" / rid / "ledger" / f"{stream}.jsonl"
    return [json.loads(ln)["sha"] for ln in p.read_text().splitlines() if ln.strip()] if p.exists() else []


def accepted(rid: str, request: str) -> dict[str, dict]:
    """Acceptances that count for a gate request: recorded by the orchestrator, signed with the operator's secret."""
    secret = operator_secret()
    if not secret:
        return {}
    out = {}
    for r in ledger.read(rid, "acceptance"):
        if r.get("kind") != "review_accepted" or r.get("request") != request or r.get("recorded_by") != "orchestrator":
            continue
        from arc import accounts
        body = {**{k: r.get(k) for k in ("rid", "request", "commit", "finding", "by", "reason", "recorded_by",
                                         "requested_sha")}, **accounts.signed_actor(r)}
        if hmac.compare_digest(str(r.get("mac", "")), _mac(secret, body)):
            out[r["finding"]] = r
    return out


def _is_test_only_descendant(base: str, cand: str) -> bool:
    """True when `cand` descends from `base` and touches only test/plant files (zero production code diff)."""
    if not base or not cand or base == cand:
        return False
    anc = subprocess.run(["git", "merge-base", "--is-ancestor", base, cand],
                         cwd=ledger.ROOT, capture_output=True, text=True)
    if anc.returncode != 0:
        return False
    diff = subprocess.run(["git", "diff", "--name-only", base, cand],
                          cwd=ledger.ROOT, capture_output=True, text=True)
    if diff.returncode != 0:
        return False
    files = [ln.strip() for ln in diff.stdout.splitlines() if ln.strip()]
    return bool(files) and all(is_test_path(p) for p in files)


def negative_control(rid: str, commit: str) -> dict | None:
    """The latest negative-control verdict the orchestrator signed for this commit, if any. Also accepts a signed
    passing verdict on a descendant commit whose diff from `commit` touches only test/plant files (identical engine code)."""
    all_v = [r for r in ledger.read(rid, "negctl") if r.get("kind") == "negctl_verdict" and signing.verify(r)]
    exact = [r for r in all_v if r.get("commit") == commit]
    if exact and exact[-1].get("passed") is True:
        return exact[-1]
    for r in reversed(all_v):
        if r.get("passed") is True and _is_test_only_descendant(commit, str(r.get("commit") or "")):
            return r
    return exact[-1] if exact else None


def status(rid: str, gate: dict) -> dict:
    """Whether a confirmed gate verdict may merge now. Not clear without a recorded review; otherwise its blocking
    findings less accepted ones, and a passing negative control when the change touches the KV cache or graphs."""
    if not signing.verify(gate):
        return {"clear": False, "blocking": [{"id": "S0", "issue": "the gate record is not signed by the orchestrator"}],
                "negative_control": "unknown (unsigned)", "accepted": []}
    rev = gate.get("review")
    if not rev:
        return {"clear": False, "blocking": [{"id": "R0", "issue": "no recorded review"}],
                "negative_control": "unknown (not reviewed)", "accepted": []}
    acc = accepted(rid, gate["request"])
    blocking = [f for f in rev.get("findings") or [] if f.get("severity") != "minor" and f["id"] not in acc]
    need = rev.get("touches_kv_or_graphs") is not False or bool(rev.get("kv_graph_hits"))
    if not need:
        ncs = "not needed"
    elif "NC" in acc:
        ncs = "accepted without one"
    else:
        nc = negative_control(rid, gate["commit"])
        ncs = "missing" if nc is None else "passed" if nc.get("passed") is True else "failed"
    ok_nc = ncs in ("not needed", "passed", "accepted without one")
    return {"clear": not blocking and ok_nc, "blocking": blocking, "negative_control": ncs, "accepted": sorted(acc)}


# ---- the negative control ---------------------------------------------------------------------------------------
def patch_paths(patch_text: str) -> set[str]:
    """Files a unified diff touches (its --- a/ and +++ b/ lines)."""
    out = set()
    for ln in patch_text.splitlines():
        m = re.match(r"^(?:---|\+\+\+) (?:a/|b/)?(\S+)", ln)
        if m and m.group(1) != "/dev/null":
            out.add(m.group(1))
    return out


def sandbox_argv(wt: Path, home: Path, cmd: list[str]) -> list[str] | None:
    """The author's test in the shared sandbox (arc/sandbox.py): it sees the system, Python and its own checkout,
    writes only the checkout and a scratch home, and has no network. None without bubblewrap (the control fails)."""
    from arc import sandbox
    try:
        return sandbox.argv([], [wt, home], wt, cmd, {"HOME": str(home), "ARC_HOME": str(home),
                                                      "PYTHONDONTWRITEBYTECODE": "1"})
    except sandbox.Unavailable:
        return None


def run_negative_control(rid: str, request: str, commit: str, test: str, plant: str, code_files: list[str],
                         timeout_s: int = 900, sparse: bool = False, *, git_lock=None) -> dict:
    """Run `test` sandboxed on a fresh checkout of `commit`: it must pass as committed, and fail once `plant` (a patch
    file in the tree) is applied. The plant must change non-test code that the change itself changes (`code_files`)
    and no test file; otherwise the control demonstrates nothing and fails. A test that only skips fails too.
    The ephemeral worktree and throwaway home directory are removed once the check finishes (git refs/commits stay)."""
    from contextlib import nullcontext

    from arc import agents
    out: dict = {"commit": commit, "test": test, "plant": plant, "passed": False}
    lock = git_lock if git_lock is not None else nullcontext()
    with lock:
        wt, _ = agents.worktree(rid, f"negctl-{request}", commit, sparse=sparse)
    out["worktree"] = str(wt)
    home = wt.parent / f"{wt.name}-home"
    try:
        pf = (wt / plant).resolve()
        if wt.resolve() not in pf.parents or not pf.is_file():
            out["why"] = f"{plant}: no such patch file in the change"
            return out
        touched = patch_paths(pf.read_text(errors="replace"))
        code = {f for f in code_files if not is_test_path(f)}
        if not touched & code or any(is_test_path(t) for t in touched):
            out["why"] = (f"the planted patch must change non-test code of this change ({sorted(code)[:6]}) and no test "
                          f"file; it touches {sorted(touched)[:6]}")
            return out
        home.mkdir(exist_ok=True)
        out["clean"] = _sandboxed_pytest(wt, home, test, timeout_s)
        if out["clean"].get("error"):
            out["why"] = out["clean"]["error"]
            return out
        ap = subprocess.run(["git", "apply", str(pf)], cwd=wt, capture_output=True, text=True)
        if ap.returncode != 0:
            out["why"] = f"the planted patch does not apply: {ap.stderr.strip()[:300]}"
            return out
        out["planted"] = _sandboxed_pytest(wt, home, test, timeout_s)
        c, p = out["clean"], out["planted"]
        if c["rc"] != 0 or c["skipped_only"]:
            out["why"] = "the test does not pass on the candidate as committed" + (" (it only skipped)"
                                                                                  if c["skipped_only"] else "")
        elif p.get("error") or p["rc"] == 0:
            out["why"] = p.get("error") or "the test still passes with the bug planted: it would not catch the bug"
        else:
            out.update(passed=True, why="passes on the candidate, fails with the bug planted (sandboxed)")
        return out
    finally:
        try:
            with lock:
                agents.remove_worktree(wt)
        finally:
            shutil.rmtree(home, ignore_errors=True)


def _sandboxed_pytest(wt: Path, home: Path, test: str, timeout_s: int) -> dict:
    from arc import sandbox
    argv = sandbox_argv(wt, home, [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", test])
    if argv is None:
        return {"rc": None, "error": "no sandbox (bubblewrap) on this host: the author's test is not run unsandboxed"}
    kw: dict = {"capture_output": True, "text": True, "timeout": timeout_s}
    if sandbox._worktree_sandbox_mode():
        kw["cwd"] = str(wt)
        kw["env"] = {**os.environ, "HOME": str(home), "ARC_HOME": str(home), "PYTHONDONTWRITEBYTECODE": "1"}
    p = subprocess.run(argv, **kw)
    tail = (p.stdout + p.stderr).strip().splitlines()[-3:]
    summary = re.sub(r"\x1b\[[0-9;]*m", "", p.stdout).strip().splitlines()
    passed = re.search(r"(?:^|[,=\s])([1-9]\d*) passed\b", summary[-1] if summary else "")
    return {"rc": p.returncode, "tail": tail, "skipped_only": passed is None}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("operator-secret", help="create the operator token if missing, and print it")
    a = sub.add_parser("accept", help="ask the orchestrator to accept a finding (reads the operator token)")
    a.add_argument("--run", required=True)
    a.add_argument("--request", required=True)
    a.add_argument("--finding", required=True, help="a finding id, or NC to merge without the negative control")
    a.add_argument("--by", required=True)
    a.add_argument("--reason", required=True)
    args = ap.parse_args(argv)
    if args.command == "operator-secret":
        print(operator_secret(create=True).decode())
        return
    accept_interactively(args.run, args.request, args.finding, args.by, args.reason)


def accept_interactively(rid: str, request: str, finding: str, by: str, reason: str) -> str:
    """The owner's step at a terminal: show what is being accepted, take the token from the keyboard (never an
    argument, an environment variable or a file), and ask for the finding id again as confirmation."""
    import getpass
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise SystemExit("acceptance is an interactive owner step: run it at a terminal")
    g = _gate(rid, request) or {}
    f = next((x for x in (g.get("review") or {}).get("findings") or [] if x.get("id") == finding), None)
    print(f"Run {rid}, gate {request} (commit {str(g.get('commit'))[:12]}), lever: {g.get('lever')}")
    print(f"Finding {finding}: {(f or {}).get('issue') or ('merge without a negative control' if finding == 'NC' else '?')}")
    from arc import accounts
    token = getpass.getpass("Personal token: " if accounts.enabled() else "Operator token: ")
    if accounts.enabled():  # a member at a terminal: their own token, never the operator's
        m = accounts.by_token(token)
        if not m or accounts.RANK[m["role"]] < accounts.RANK["engineer"]:
            raise SystemExit("no active engineer or admin has this token")
        ledger.ACTOR.set({**accounts.actor_of(m), "via": "cli"})
    if input(f"Type {finding} to accept it as {by}: ").strip() != finding:
        raise SystemExit("not confirmed")
    sha = request_acceptance(rid, request, finding, by, reason, token)
    print(f"requested ({sha[:12]}); the orchestrator records it at its next step (resume the run if it stopped)")
    return sha


if __name__ == "__main__":
    main()

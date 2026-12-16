"""The sandbox every piece of untrusted code runs in: lane agents, the reviewer, the mock agents of dry runs, and
negative-control tests. It runs as the operator's Unix user, so the sandbox, not file permissions, is the boundary.

What the code inside sees (bubblewrap; the root starts empty and only what is listed is mounted):
  read-only   /usr (and the /bin, /lib... links), a few /etc files the loader, libc and git need, the Python
              toolchain, the Claude Code binary (real agents), and the repository paths the caller names
  writable    its own area (a clone, a spool directory, an isolated HOME, a checkout)
  nothing     else from $HOME or the host: no other repositories, no browser profiles, no credentials
  /tmp, /run  fresh tmpfs: no Docker, D-Bus, systemd, keyring, SSH-agent or editor sockets
  network     none (--unshare-net). The model API is reached through one Unix socket, bound at MODEL_SOCKET, to the
              orchestrator's proxy (arc/model_proxy.py), which injects the credentials outside
  processes   its own PID, IPC and UTS namespaces
  environment built from scratch (ENV_ALLOWED plus what the caller sets), never inherited
Without a working bubblewrap nothing runs: callers raise or fail closed.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from arc import env as arc_env

PY = arc_env.python_bin()
MODEL_SOCKET = "/run/arc/model.sock"
MERGED_USR = ("/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32")
SYSTEM_RO = ("/usr", "/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d", "/etc/alternatives", "/etc/passwd",
             "/etc/group", "/etc/nsswitch.conf", "/etc/localtime", "/etc/hosts", "/etc/ssl", "/etc/ca-certificates")
ENV_ALLOWED = {"LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "TERM": "dumb"}


class Unavailable(RuntimeError):
    pass


_CHECKED: dict = {}


def _worktree_sandbox_mode() -> bool:
    return os.environ.get("ARC_AGENT_SANDBOX", "").strip().lower() == "worktree"


def available() -> tuple[bool, str]:
    """Whether bubblewrap is installed and can build this sandbox here (checked once per process)."""
    if _worktree_sandbox_mode():
        return True, "worktree"
    if "ok" not in _CHECKED:
        if not shutil.which("bwrap"):
            _CHECKED.update(ok=False, why="bubblewrap (bwrap) is not installed")
        else:
            p = subprocess.run(build([], [], Path("/"), ["/usr/bin/true"], {}), capture_output=True, text=True)
            _CHECKED.update(ok=p.returncode == 0,
                            why="" if p.returncode == 0 else (p.stderr.strip()[:300] or "bwrap self-test failed"))
    return _CHECKED["ok"], _CHECKED.get("why", "")


def toolchains() -> list[str]:
    """The Python installation the stack's tools and the mocks run on."""
    return [str(Path(PY).resolve().parents[1])]


def borrowed(store: Path) -> list[Path]:
    """An object store and every store it borrows from (objects/info/alternates, followed), resolved."""
    out, todo = [], [store]
    while todo:
        d = todo.pop().resolve()
        if d in out or not d.is_dir():
            continue
        out.append(d)
        alt = d / "info" / "alternates"
        if alt.is_file():
            todo += [Path(x.strip()) if x.strip().startswith("/") else d / x.strip()
                     for x in alt.read_text(errors="replace").splitlines() if x.strip() and not x.startswith("#")]
    return out


def object_stores(repo: Path, main_store: Path) -> list[Path]:
    """A clone's object store and the stores it borrows from, keeping only the main repository's own chain (its store
    and what it borrows: the operator's, mounted read-only). The clone's alternates file is the agent's to write, so
    nothing it names outside that chain is ever mounted."""
    own = (repo / ".git" / "objects").resolve()
    if not (repo / ".git").is_dir() or not own.is_dir():
        return []
    trusted = borrowed(main_store)
    return [own] + [d for d in borrowed(own)[1:] if d in trusted]


EXEC = str(Path(__file__).resolve().parent / "sandbox_exec.py")


def build(ro: list[Path | str], rw: list[Path | str], cwd: Path, cmd: list[str], env: dict,
          ro_inside: list[Path] | None = None, model_socket: Path | None = None, userns: bool = False,
          allow_net: bool = False) -> list[str]:
    """The bwrap command line (without the availability check). Unless `userns`, it starts through
    arc/sandbox_exec.py, whose seccomp filter refuses new user namespaces inside (no `unshare -Urm`, no nested
    bwrap). Only kar's driver sandbox, started by the orchestrator, may create them, to build its agents' narrower
    views (arc/sandbox_nest.py)."""
    net_flags = [] if allow_net else ["--unshare-net"]
    argv = ([shutil.which("bwrap") or "bwrap"] if userns else [PY, "-I", EXEC]) + [
        *net_flags, "--unshare-pid", "--unshare-ipc", "--unshare-uts",
        "--unshare-cgroup-try", "--die-with-parent", "--new-session", "--clearenv",
        "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--tmpfs", "/run"]
    for link in MERGED_USR:
        if os.path.islink(link):
            argv += ["--symlink", os.readlink(link), link]
        elif os.path.isdir(link):
            argv += ["--ro-bind", link, link]
    argv += [x for p in SYSTEM_RO if os.path.exists(p) for x in ("--ro-bind", p, p)]
    if allow_net and os.path.exists("/etc/resolv.conf"):
        resolv = str(Path("/etc/resolv.conf").resolve())
        if os.path.exists(resolv):
            argv += ["--ro-bind", resolv, "/etc/resolv.conf"]
    argv += [x for p in toolchains() + [str(q) for q in ro] if os.path.exists(p) for x in ("--ro-bind", str(p), str(p))]
    argv += [x for p in rw for x in ("--bind", str(p), str(p))]
    argv += [x for p in ro_inside or [] if p.exists() for x in ("--ro-bind", str(p), str(p))]
    if model_socket:
        argv += ["--bind", str(model_socket), MODEL_SOCKET]
    for k, v in {**ENV_ALLOWED, "PATH": f"/usr/bin:/bin:{toolchains()[0]}/bin", **env}.items():
        argv += ["--setenv", k, str(v)]
    return argv + ["--chdir", str(cwd), *cmd]


def argv(ro: list[Path | str], rw: list[Path | str], cwd: Path, cmd: list[str], env: dict,
         ro_inside: list[Path] | None = None, model_socket: Path | None = None, userns: bool = False,
         allow_net: bool = False) -> list[str]:
    """The sandboxed command; raises Unavailable instead of running anything unsandboxed."""
    if _worktree_sandbox_mode():
        return list(cmd)
    ok, why = available()
    if not ok:
        raise Unavailable(why)
    return build(ro, rw, cwd, cmd, env, ro_inside, model_socket, userns, allow_net=allow_net)


def through_proxy(cmd: list[str]) -> list[str]:
    """Wrap a model-API client so it talks to the proxy socket: the shim (inside the sandbox) listens on loopback and
    forwards to MODEL_SOCKET, and runs `cmd` with ANTHROPIC_BASE_URL pointing at itself."""
    shim = Path(__file__).resolve().parent / "sandbox_shim.py"
    return [PY, "-I", str(shim), MODEL_SOCKET, "--", *cmd]


if __name__ == "__main__":
    print(available())
    sys.exit(0)

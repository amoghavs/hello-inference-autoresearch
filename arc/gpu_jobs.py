"""GPU jobs from the spool (docs/gpu_jobs.md): the orchestrator's side of a lane's request for GPU time.

A lane writes a `job` request to its spool. The orchestrator validates it here, snapshots its inputs into a directory
of its own (from the agent's commit, or from the agent's spool/inputs/ without following any link), runs it with
infra/launcher/gpu_job.py (a Modal sandbox with no network and no credentials, or a local bubblewrap box in dry runs),
unpacks the outputs it allows, and signs the verdict.

Everything that comes from the agent (the request, its spool files, the commit's tree) or from the job's container
(the output archive, its stdout) is data: checked against a size, a shape and a name rule before use.
"""
from __future__ import annotations

import hashlib
import importlib
import io
import json
import math
import os
import re
import stat
import subprocess
import tarfile
import threading
import time
from pathlib import Path, PurePosixPath

from arc import canonical, ledger
from arc.ledger import ROOT

NAME = re.compile(r"[A-Za-z0-9._-]{1,64}")
ENV_NAME = re.compile(r"[A-Z][A-Z0-9_]{0,63}")
ENV_DENY = re.compile(r"KEY|TOKEN|SECRET|PASSW|AUTH|CRED|COOKIE|^LD_|^PYTHON|^MODAL_|^CUDA_VISIBLE_DEVICES$|"
                      r"^NVIDIA_|^PATH$|^HOME$|^TMPDIR$|^TRITON_CACHE_DIR$|^CUDA_CACHE_PATH$")
GRACE_S = 30  # SIGTERM, then this long before SIGKILL; the outputs are collected either way
OVERHEAD_S = 120  # container start, input upload, output collection: billed, so reserved from the job's money
MIN_COMMAND_S = 10
STATUSES = ("ok", "failed", "timeout", "cancelled", "over_budget")
DEFAULTS = {"job_max_seconds": 3600, "job_input_mb": 256, "job_input_files": 5000, "job_output_mb": 1024,
            "job_output_files": 2000, "job_parallel": 4}
TORCH_CU128 = "https://download.pytorch.org/whl/cu128"
# The operator's catalog (state/operator.json "job_images" adds or replaces entries). The default mirrors kar's own
# Modal backend (kar/backends/modal_backend.py): CUDA 12.8.1 devel, torch built for CUDA 12.8, numpy, cuda-python 12.x.
DEFAULT_IMAGES = {
    "cuda-torch": {"base": "nvidia/cuda:12.8.1-devel-ubuntu22.04", "python": "3.11", "apt": [],
                   "torch_index": TORCH_CU128, "pip": ["numpy", "cuda-python>=12.6,<13"]},
    "cuda-profile": {"base": "nvidia/cuda:12.8.1-devel-ubuntu22.04", "python": "3.11",
                     "apt": ["cuda-nsight-systems-12-8", "cuda-nsight-compute-12-8"],
                     "torch_index": TORCH_CU128, "pip": ["numpy", "cuda-python>=12.6,<13"]},
}


class Invalid(ValueError):
    """The request breaks a rule: it is refused on the record and nothing runs."""


class OverBudget(Invalid):
    pass


def settings() -> dict:
    """Operator settings (state/operator.json) over DEFAULTS, plus the image catalog."""
    try:
        op = json.loads(canonical.state("operator.json", ROOT).read_text())
    except (OSError, ValueError):
        op = {}
    out = {k: op.get(k, v) for k, v in DEFAULTS.items()}
    out["images"] = {**DEFAULT_IMAGES, **(op.get("job_images") or {})}
    return out


def rel_path(p, what: str) -> str:
    """A relative path that stays where it is put: no absolute path, no `..`, no empty or `.` part, and printable
    (names reach the ledger and terminals: no escape sequences, newlines or bidirectional controls)."""
    if not isinstance(p, str) or not 0 < len(p) <= 512 or "\0" in p or "\\" in p:
        raise Invalid(f"{what}: {str(p)[:80]!r} is not a path")
    if not p.isprintable():
        raise Invalid(f"{what}: {p[:80]!r} has characters that are not printable")
    pp = PurePosixPath(p)
    if pp.is_absolute() or any(part in ("..", ".", "") for part in p.split("/")):
        raise Invalid(f"{what}: {p[:80]!r} must be relative, without '..' or '.'")
    return str(pp)


def validate(args: dict, *, gpu_type: str, gpu_count: int, max_job_usd: float, st: dict | None = None) -> dict:
    """The request's fields, checked and normalized (docs/gpu_jobs.md, "Validation"); raises Invalid."""
    st = st or settings()

    def need(ok, why: str) -> None:
        if not ok:
            raise Invalid(why)
    need(isinstance(args, dict), "args must be an object")
    known = {"name", "image", "inputs_from", "inputs", "workdir", "command", "outputs", "progress", "gpu",
             "max_seconds", "max_usd", "env", "cache", "commit", "store"}
    need(not set(args) - known, f"unknown fields {sorted(set(args) - known)}")
    need(isinstance(args.get("name"), str) and NAME.fullmatch(args["name"]), "name: [A-Za-z0-9._-]{1,64}")
    need(args.get("image") in st["images"], f"image must be one of {sorted(st['images'])}")
    src = args.get("inputs_from", "commit")
    need(src in ("commit", "spool"), "inputs_from: 'commit' or 'spool'")
    inputs = args.get("inputs")
    need(isinstance(inputs, list) and 1 <= len(inputs) <= 32, "inputs: 1 to 32 paths")
    inputs = [rel_path(p, "inputs") for p in inputs]
    workdir = rel_path(args.get("workdir"), "workdir")
    need(any(workdir == i or workdir.startswith(i + "/") for i in inputs), "workdir must be an input or inside one")
    cmd = args.get("command")
    need(isinstance(cmd, list) and 1 <= len(cmd) <= 64 and all(isinstance(c, str) and len(c) <= 4096 and "\0" not in c
                                                                for c in cmd), "command: 1 to 64 strings (argv)")
    need(cmd[0] and "=" not in cmd[0] and not cmd[0].startswith("-"), "command[0] must name a program")
    outputs = args.get("outputs", [])
    need(isinstance(outputs, list) and len(outputs) <= 32, "outputs: at most 32 globs")
    outputs = [rel_path(g, "outputs") for g in outputs]
    progress = args.get("progress")
    progress = None if progress is None else rel_path(progress, "progress")
    gpu = args.get("gpu")
    need(isinstance(gpu, dict) and gpu.get("type") == gpu_type, f"gpu.type must be the run's GPU ({gpu_type})")
    need(isinstance(gpu.get("count"), int) and 1 <= gpu["count"] <= gpu_count, f"gpu.count: 1 to {gpu_count}")
    ms = args.get("max_seconds")
    need(isinstance(ms, int) and not isinstance(ms, bool) and MIN_COMMAND_S <= ms <= int(st["job_max_seconds"]),
         f"max_seconds: {MIN_COMMAND_S} to {st['job_max_seconds']}")
    mu = args.get("max_usd")
    need(isinstance(mu, (int, float)) and not isinstance(mu, bool) and 0 < mu <= max_job_usd and math.isfinite(mu),
         f"max_usd: above 0 and at most the lane's GPU-job cap (${max_job_usd:g})")
    env = args.get("env") or {}
    need(isinstance(env, dict) and len(env) <= 20, "env: at most 20 settings")
    for k, v in env.items():
        need(isinstance(k, str) and ENV_NAME.fullmatch(k), f"env: {str(k)[:40]!r} is not a setting name")
        need(not ENV_DENY.search(k), f"env: {k} is not a setting a job may set")
        need(isinstance(v, str) and len(v) <= 1024 and "\0" not in v, f"env: {k}'s value must be text up to 1 KB")
    need(isinstance(args.get("cache", False), bool), "cache: true or false")
    need(isinstance(args.get("store", False), bool), "store: true or false")
    return {"name": args["name"], "image": args["image"], "inputs_from": src, "inputs": inputs, "workdir": workdir,
            "command": list(cmd), "outputs": outputs, "progress": progress,
            "gpu": {"type": gpu_type, "count": gpu["count"]}, "max_seconds": ms, "max_usd": float(mu), "env": env,
            "cache": bool(args.get("cache", False)), "store": bool(args.get("store", False))}


def request_sha256(args: dict) -> str:
    return hashlib.sha256(ledger._canon(args).encode()).hexdigest()


def inputs_sha256(manifest: list[dict]) -> str:
    """sha256 of the sorted lines `relpath NUL sha256(file) LF`."""
    h = hashlib.sha256()
    for m in sorted(manifest, key=lambda m: m["path"]):
        h.update(f"{m['path']}\0{m['sha256']}\n".encode())
    return h.hexdigest()


# ---- input snapshots ---------------------------------------------------------------------------------------------
class _Budget:
    def __init__(self, max_bytes: int, max_files: int):
        self.bytes, self.files, self.max_bytes, self.max_files = 0, 0, max_bytes, max_files

    def add(self, n: int, what: str) -> None:
        self.bytes += n
        self.files += 1
        if self.bytes > self.max_bytes or self.files > self.max_files:
            raise Invalid(f"{what}: over the limit of {self.max_bytes >> 20} MB or {self.max_files} files")


def _copy_fd(fd: int, dest: Path, mode: int, b: _Budget, rel: str) -> dict:
    h, n = hashlib.sha256(), 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    with os.fdopen(fd, "rb") as src, open(dest, "xb") as out:
        while chunk := src.read(1 << 20):
            n += len(chunk)
            if b.bytes + n > b.max_bytes:
                raise Invalid(f"inputs: over the limit of {b.max_bytes >> 20} MB")
            h.update(chunk)
            out.write(chunk)
    b.add(n, "inputs")
    dest.chmod(0o755 if mode & 0o111 else 0o644)
    return {"path": rel, "bytes": n, "sha256": h.hexdigest()}


def _walk_fd(dirfd: int, rel: str, dest: Path, b: _Budget, out: list[dict]) -> None:
    for name in sorted(os.listdir(dirfd)):
        sub = f"{rel}/{name}"
        if not name.isprintable():
            raise Invalid(f"inputs: {sub[:80]!r} has characters that are not printable")
        try:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=dirfd)
        except OSError as e:
            raise Invalid(f"inputs: {sub} is a link or cannot be read ({e.strerror})") from e
        st = os.fstat(fd)
        if stat.S_ISDIR(st.st_mode):
            try:
                _walk_fd(fd, sub, dest / name, b, out)
            finally:
                os.close(fd)
        elif stat.S_ISREG(st.st_mode):
            out.append(_copy_fd(fd, dest / name, st.st_mode, b, sub))
        else:
            os.close(fd)
            raise Invalid(f"inputs: {sub} is not a regular file or a folder")


def snapshot_spool(src_root: Path, inputs: list[str], dest: Path, st: dict | None = None) -> list[dict]:
    """Copy the named files and folders under the agent's spool/inputs/ into `dest` (fresh, the orchestrator's own),
    opening every path component without following links (the agent can write src_root at any moment). Returns the
    manifest [{path, bytes, sha256}]."""
    st = st or settings()
    b = _Budget(int(st["job_input_mb"]) << 20, int(st["job_input_files"]))
    dest.mkdir(parents=True, exist_ok=False)
    out: list[dict] = []
    try:
        root = os.open(src_root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError as e:
        raise Invalid(f"inputs: no spool inputs folder ({e.strerror})") from e
    try:
        for rel in inputs:
            fd, parts = os.dup(root), rel.split("/")
            try:
                for i, part in enumerate(parts):
                    last = i == len(parts) - 1
                    try:
                        nfd = os.open(part, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
                                      | (0 if last else os.O_DIRECTORY), dir_fd=fd)
                    except OSError as e:
                        raise Invalid(f"inputs: {rel} is missing, a link, or under a link ({e.strerror})") from e
                    os.close(fd)
                    fd = nfd
                s = os.fstat(fd)
                if stat.S_ISDIR(s.st_mode):
                    _walk_fd(fd, rel, dest / rel, b, out)
                elif stat.S_ISREG(s.st_mode):
                    out.append(_copy_fd(os.dup(fd), dest / rel, s.st_mode, b, rel))
                else:
                    raise Invalid(f"inputs: {rel} is not a regular file or a folder")
            finally:
                os.close(fd)
    finally:
        os.close(root)
    if not out:
        raise Invalid("inputs: no files")
    return out


def snapshot_commit(repo: Path, commit: str, inputs: list[str], dest: Path, st: dict | None = None) -> list[dict]:
    """Copy the named files and folders as they are in `commit` (already fetched into `repo`) into `dest`. Links and
    submodules are refused. Returns the manifest."""
    st = st or settings()
    b = _Budget(int(st["job_input_mb"]) << 20, int(st["job_input_files"]))
    env = {**os.environ, "GIT_LITERAL_PATHSPECS": "1"}
    p = subprocess.run(["git", "ls-tree", "-r", "-l", "-z", "--full-tree", commit, "--", *inputs], cwd=str(repo),
                       capture_output=True, env=env)
    if p.returncode != 0:
        raise Invalid(f"inputs: cannot list {commit[:12]} ({p.stderr.decode(errors='replace').strip()[:200]})")
    entries = []
    for e in p.stdout.split(b"\0"):
        if not e:
            continue
        meta, path = e.split(b"\t", 1)
        mode, typ, sha, size = meta.decode().split()
        path = rel_path(path.decode("utf-8", errors="strict"), "inputs")
        if typ != "blob" or mode == "120000":
            raise Invalid(f"inputs: {path} is a link or a submodule in {commit[:12]}")
        entries.append((mode, sha, int(size), path))
    missing = [i for i in inputs if not any(path == i or path.startswith(i + "/") for *_, path in entries)]
    if missing:
        raise Invalid(f"inputs: {missing[:3]} not in {commit[:12]}")
    dest.mkdir(parents=True, exist_ok=False)
    out = []
    for mode, sha, size, path in entries:
        if b.bytes + size > b.max_bytes:
            raise Invalid(f"inputs: over the limit of {b.max_bytes >> 20} MB")
        data = subprocess.run(["git", "cat-file", "blob", sha], cwd=str(repo), capture_output=True, check=True).stdout
        b.add(len(data), "inputs")
        f = dest / path
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)
        f.chmod(0o755 if mode == "100755" else 0o644)
        out.append({"path": path, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    return out


def pack(staging: Path, out: Path) -> None:
    """A deterministic tar of the snapshot (regular files and folders only)."""
    with tarfile.open(out, "w") as tar:
        for p in sorted(staging.rglob("*")):
            ti = tar.gettarinfo(str(p), arcname=str(p.relative_to(staging)))
            ti.uid = ti.gid = 0
            ti.uname = ti.gname = ""
            ti.mtime = 0
            if p.is_file() and not p.is_symlink():
                with open(p, "rb") as fh:
                    tar.addfile(ti, fh)
            elif p.is_dir() and not p.is_symlink():
                tar.addfile(ti)


# ---- limits and money --------------------------------------------------------------------------------------------
def limits(job: dict, usd_per_s: float, money_left: float) -> tuple[int, int]:
    """(box lifetime, command time limit) in seconds. The lifetime is paid for in full at most, so it never exceeds
    what the job's max_usd (or the money left) buys; the command gets what remains after the grace period and the
    start-up and collection overhead. Raises OverBudget when that is under MIN_COMMAND_S."""
    money = min(job["max_usd"], money_left)
    life = min(job["max_seconds"] + GRACE_S + OVERHEAD_S, int(money / usd_per_s)) if usd_per_s > 0 else \
        job["max_seconds"] + GRACE_S + OVERHEAD_S
    cmd = life - GRACE_S - OVERHEAD_S
    if cmd < MIN_COMMAND_S:
        raise OverBudget(f"over_budget: ${money:.2f} buys {max(0, life)} s of {job['gpu']['count']}x "
                         f"{job['gpu']['type']}, under the {GRACE_S + OVERHEAD_S + MIN_COMMAND_S} s a job needs")
    return life, cmd


# ---- outputs -----------------------------------------------------------------------------------------------------
def unpack_outputs(tar_path: Path, dest: Path, max_bytes: int, max_files: int) -> tuple[list[dict], list[str]]:
    """Extract the job's output archive (data from the container) into `dest`, a fresh folder the orchestrator owns:
    regular files only, under relative names that stay in `dest`, within the size and count limits. Returns (manifest,
    notes on what was skipped)."""
    dest.mkdir(parents=True, exist_ok=False)
    out: list[dict] = []
    notes: list[str] = []
    total = 0
    if not tar_path.is_file() or tar_path.stat().st_size == 0:
        return out, notes
    try:
        with tarfile.open(tar_path, "r|") as tar:
            for m in tar:
                if m.name == "_arc_collect.json" or m.isdir():
                    continue
                try:
                    name = rel_path(m.name, "output")
                except Invalid as e:
                    notes.append(str(e))
                    continue
                if not m.isreg():
                    notes.append(f"{name}: not a regular file, skipped")
                    continue
                if len(out) >= max_files or total + m.size > max_bytes:
                    notes.append(f"output limit reached ({max_files} files, {max_bytes >> 20} MB): the rest skipped")
                    break
                f = tar.extractfile(m)
                p = dest / name
                p.parent.mkdir(parents=True, exist_ok=True)
                h, n = hashlib.sha256(), 0
                fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
                with os.fdopen(fd, "wb") as fh:
                    while chunk := f.read(1 << 20):
                        n += len(chunk)
                        h.update(chunk)
                        fh.write(chunk)
                total += n
                out.append({"path": name, "bytes": n, "sha256": h.hexdigest()})
    except (tarfile.TarError, OSError, EOFError) as e:
        notes.append(f"the output archive ended early: {type(e).__name__}: {e}"[:300])
    return out, notes


def tail_bytes(path: Path, n: int = 65536, base: Path | None = None) -> bytes:
    """The last n bytes of a regular file, never through a link: `path` itself, and with `base` every component
    below it (a job's box is the job's to rewrite). b"" when it is missing, a link, or not a regular file."""
    try:
        if base is None:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        else:
            fd = os.open(base, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
            parts = path.relative_to(base).parts
            for i, part in enumerate(parts):
                flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
                nfd = os.open(part, flags | (os.O_DIRECTORY if i < len(parts) - 1 else 0), dir_fd=fd)
                os.close(fd)
                fd = nfd
    except (OSError, ValueError):
        return b""
    with os.fdopen(fd, "rb") as fh:
        if not stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
            return b""
        fh.seek(0, io.SEEK_END)
        fh.seek(max(0, fh.tell() - n))
        return fh.read(n)


def touch_nofollow(path: Path) -> None:
    """Create `path` without following a link the job may have put there."""
    try:
        os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o644))
    except OSError:
        pass


# ---- verdict signature (Ed25519; the public key is readable inside every sandbox) --------------------------------
KEY = ROOT / "state" / "job_verdict_key"


def _private():
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    if not KEY.exists():
        KEY.parent.mkdir(parents=True, exist_ok=True)
        raw = Ed25519PrivateKey.generate().private_bytes_raw()
        fd = os.open(KEY, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as fh:
            fh.write(raw.hex())
    return Ed25519PrivateKey.from_private_bytes(bytes.fromhex(KEY.read_text().strip()))


def public_hex() -> str:
    return _private().public_key().public_bytes_raw().hex()


def publish_key(run_dir: Path) -> Path:
    """runs/<rid>/keys/job_verdict.pub (hex), in a folder mounted read-only into the run's sandboxes."""
    d = run_dir / "keys"
    d.mkdir(parents=True, exist_ok=True)
    f = d / "job_verdict.pub"
    if not f.exists() or f.read_text().strip() != public_hex():
        tmp = d / f".job_verdict.pub.{os.getpid()}"
        tmp.write_text(public_hex() + "\n")
        os.replace(tmp, f)
    return f


def _signed_part(rec: dict) -> bytes:
    return ledger._canon({k: v for k, v in rec.items() if k not in ("t", "mac", "sig")}).encode()


def sign(rec: dict) -> str:
    return _private().sign(_signed_part(rec)).hex()


def verify(rec: dict, pub_hex: str) -> bool:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(pub_hex)).verify(bytes.fromhex(rec.get("sig", "")),
                                                                            _signed_part(rec))
        return True
    except (InvalidSignature, ValueError):
        return False


def custom_gpu_job_module() -> str | None:
    """Optional pluggable GPU-job driver module (`ARC_GPU_JOB_MODULE`), exposing `run_gpu_job(params, job_dir, live_dir)`."""
    mod = os.environ.get("ARC_GPU_JOB_MODULE", "").strip()
    return mod or None


class JobRun(threading.Thread):
    """One job's lease and driver process, on a thread of its own so the run's jobs proceed in parallel. It writes
    nothing to the ledger: the orchestrator's main thread records the start and the verdict."""

    def __init__(self, req: dict, argv: list[str], job_dir: Path, lease: bool, label: str,
                 should_stop, should_yield, promoted=None, poll_s: float = 1.0, priority: str | None = None):
        super().__init__(daemon=True, name=f"job-{req['request']}")
        self.req, self.argv, self.dir, self.lease, self.label = req, argv, job_dir, lease, label
        self.priority = priority  # the queue class asked for ("launch" for a run set to it); None: from the label
        self.poll_s = poll_s  # how often the driver process is looked at (a dry run's jobs end in well under a second)
        self.should_stop, self.should_yield, self.promoted = should_stop, should_yield, promoted
        self.cancel_why: str | None = None
        self.rc: int | None = None
        self.error: str | None = None
        self.t_lease: float | None = None
        self.t_end: float | None = None

    @property
    def up(self) -> bool:
        return (self.dir / "started").exists()

    def cancel(self, why: str) -> None:
        if not self.cancel_why:
            self.cancel_why = why
            touch_nofollow(self.dir / "cancel")

    def run(self) -> None:
        try:
            if not self.lease:
                return self._drive()
            from arc.lease_low import low_priority_lease
            with low_priority_lease(self.req["job"]["gpu"]["count"], self.label,
                                    should_stop=lambda: bool(self.cancel_why) or self.should_stop(),
                                    promoted=self.promoted, priority=self.priority):
                self._drive()
        except InterruptedError as e:
            self.error = f"stopped while waiting for GPUs: {e}"[:300]
        except Exception as e:  # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"[:300]
        finally:
            self.t_end = time.time()

    def _drive_custom(self, mod_name: str, params: dict) -> None:
        self.t_lease = time.time()
        live_dir = Path(params.get("live_dir") or (self.dir / "live"))
        live_dir.mkdir(parents=True, exist_ok=True)
        done = threading.Event()

        def _watch() -> None:
            while not done.wait(self.poll_s):
                if not self.cancel_why:
                    if self.should_stop():
                        self.cancel("stopped")
                    elif self.lease and self.should_yield():
                        self.cancel("yield")

        watcher = threading.Thread(target=_watch, daemon=True, name=f"job-watch-{self.req['request']}")
        watcher.start()
        try:
            with open(self.dir / "driver.log", "ab") as log:
                log.write(f"[gpu_jobs] dispatching {self.req['request']} to {mod_name}.run_gpu_job\n".encode())
            mod = importlib.import_module(mod_name)
            fn = getattr(mod, "run_gpu_job")
            res = fn(params, self.dir, live_dir)
            if isinstance(res, dict):
                (self.dir / "result.json").write_text(json.dumps(res, indent=1, default=str))
            self.rc = 0
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"[:2000]
            self.error = err[:300]
            if not (self.dir / "result.json").is_file():
                (self.dir / "result.json").write_text(json.dumps({"error": err}, indent=1))
            with open(self.dir / "driver.log", "ab") as log:
                log.write(f"[gpu_jobs] custom driver error: {err}\n".encode())
            self.rc = 1
        finally:
            done.set()
            watcher.join(timeout=2.0)

    def _drive(self) -> None:
        mod_name = custom_gpu_job_module()
        params = getattr(self, "params", None)
        if params is None and (self.dir / "params.json").is_file():
            try:
                params = json.loads((self.dir / "params.json").read_text())
            except (OSError, ValueError):
                params = None
        if mod_name and (params is None or params.get("backend") != "local"):
            self._drive_custom(mod_name, params or {})
            return
        self.t_lease = time.time()
        with open(self.dir / "driver.log", "ab") as log:
            p = subprocess.Popen(self.argv, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True)
        while p.poll() is None:
            if not self.cancel_why:
                if self.should_stop():
                    self.cancel("stopped")
                elif self.lease and self.should_yield():
                    self.cancel("yield")
            time.sleep(self.poll_s)
        self.rc = p.returncode


STORE_VOLUME, STORE_MOUNT = "arc-kstore", "/kstore"  # recorded op calls' large tensors by content, read-only in a box


def cache_volume(rid: str, agent: str) -> str:
    """The agent's own Modal volume for compiler caches (Triton, NVRTC/PTX JIT, inductor)."""
    return "arc-cache-" + hashlib.sha1(f"{rid}\0{agent}".encode()).hexdigest()[:20]


def keep_aside(p: Path) -> None:
    """Nothing is deleted: a leftover from an interrupted attempt is renamed out of the way."""
    if p.exists():
        n = 1
        while p.with_name(f"{p.name}.attempt-{n}").exists():
            n += 1
        p.rename(p.with_name(f"{p.name}.attempt-{n}"))


__all__ = ["Invalid", "OverBudget", "validate", "snapshot_spool", "snapshot_commit", "pack", "limits",
           "unpack_outputs", "sign", "verify", "publish_key", "settings", "request_sha256", "inputs_sha256",
           "cache_volume", "keep_aside", "tail_bytes", "touch_nofollow", "custom_gpu_job_module", "JobRun"]

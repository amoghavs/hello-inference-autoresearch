"""A job's Modal app outlives the process that started it: a killed driver no longer loses a run.

Until 2026-12-03 every job called its function with `.remote()` inside `app.run()`, an app that Modal stops when its
client goes. At 16:46 that day the workstation ran out of memory, systemd-oomd killed every process of the terminal,
and every run in flight was lost with its driver. Now (infra/launcher/job.py `_call`):

  1. The app is started detached (`app.run(detach=True)`) and the function is spawned. Its call id goes into the job's
     record (`<result>.apps.jsonl`, arc/remote_end.py) as a `called` event, with the app's id and name.
  2. The driver waits for the result as before, printing the container's output. If it is killed outright, the app
     goes on; its container writes what it has to the arc-results volume as it runs (infra/launcher/outbox.py).
  3. Any later driver re-attaches (`python -m infra.launcher.job <job> ... --attach`, or arc.fixed_bench_run and the
     orchestrator, which do it by themselves when the record has a call nobody collected): it waits for the call, then
     takes the result Modal kept for it, or, when Modal no longer has it, the copy in the volume.
  4. A stop that is asked for (SIGINT or SIGTERM to the job: the orchestrator's stop, a GPU yield, a person) still stops
     the job: its app is stopped by its id, as the app's context used to do. A closed terminal (SIGHUP) is not a stop.

A record's events, besides remote_end's: called {app_id, app, call_id}, attached {call_id, pid}, collected {call_id,
how: returned | volume | partial}, stopped {app_id, why}.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from arc.remote_end import born, call_state, note_event
from arc.remote_end import events as remote_end_events
from arc.remote_end import events

VOLUME = "neon-arc-results"  # the volume infra/launcher/outbox.py writes, mounted at /results by the job apps
POLL_S = 30  # each wait for the result; a stop is obeyed between them
LIVE_PULL_S = 60  # while waiting: the call's latest live snapshot (outbox.live) copied beside its record this often
# The startup watchdog (the lead, 2026-12-04 03:4x: a job whose container failed at import was restarted by Modal for
# 30 minutes while its driver waited and its lease held a launch-class GPU idle). The worker's first heartbeat is the
# outbox's started.json, written when the job's function begins (after the image is up and its modules imported).
# Without it within START_DEADLINE_S (env ARC_JOB_START_S, set per job by infra/launcher/job.py), or once
# CRASH_CONTAINERS containers of the app have come and none wrote it (a crash loop), the app is stopped by its id and
# the job fails, saying why; its lease is then released by its driver like any failed job's.
START_DEADLINE_S = 900
CRASH_CONTAINERS = 3
WATCH_S = 30.0
TRANSIENT_TRIES = 60  # failures of the workstation's own link to Modal in a row (about 30 minutes) before it gives up
INTERRUPTED = "the job was interrupted before the engine returned (a stop, or its GPU yielded to a lane)"


def say(msg: str) -> None:
    print(f"[detached {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class App:
    """A Modal app started detached: what remote_end.recorded and remote_end.guarded need (`name`, `run()`)."""

    def __init__(self, app):
        self.app, self.name = app, getattr(app, "name", None)

    def run(self):
        return self.app.run(detach=True)


# ---- the record -----------------------------------------------------------------------------------------------------
def _events(record: Path | None) -> list[dict]:
    return remote_end_events(record)


def last_call(record: Path | None, app: str | None = None) -> tuple[dict | None, str | None]:
    """arc.remote_end.call_state, for a call of an app of this name only (with `app`)."""
    ev, how = call_state(record)
    if ev is None or (app and ev.get("app") and ev["app"] != app):
        return None, None
    return ev, how


def attachable(record: Path | None, app: str | None = None) -> dict | None:
    """The record's last call when it is still open: nobody collected or stopped it, no later start replaced it, and no
    driver of it is alive (that one collects it; a second would count it twice)."""
    mod = os.environ.get("ARC_REMOTE_END_MODULE", "").strip()
    if mod:
        import importlib
        plugin = importlib.import_module(mod)
        if hasattr(plugin, "attachable"):
            return plugin.attachable(record, app)
    ev, how = last_call(record, app)
    return ev if how == "open" else None


# ---- starting and waiting -------------------------------------------------------------------------------------------
def call(app, fn, args: tuple = (), kw: dict | None = None, record: Path | None = None, on_call=None,
         recorded=None, heartbeat: bool = True) -> dict:
    """fn(*args, **kw) on Modal in a detached app, its call in `record`; the result as `.remote()` gave it, with
    app_id, call_id and `collected`. A stop (SIGINT, SIGTERM) stops the app and leaves the result interrupted.
    on_call(app_id, call_id): told once the call exists. recorded: the record's context (remote_end.recorded, or a
    guard around it). heartbeat: the function writes the outbox's started.json (infra/launcher jobs); False for one that
    does not (infra/bench sessions): its watchdog keeps the crash-loop rules (Modal's failed starts, containers that come
    and go) but not the no-heartbeat deadline, which would stop every such call at START_DEADLINE_S."""
    import modal

    from arc import remote_end
    for attempt in range(1, START_TRIES + 1):
        res = {"error": INTERRUPTED, "interrupted": True}  # a stop: the app is stopped and no result comes back
        try:
            with modal.enable_output(), (recorded or remote_end.recorded)(App(app), record) as running:
                res = spawn_and_wait(fn, args, kw or {}, running, getattr(app, "name", None), record, on_call,
                                     heartbeat=heartbeat)
            return res
        except Exception as e:  # noqa: BLE001
            if not _start_retryable(e, record) or attempt == START_TRIES:
                raise
            say(f"the app was not created ({type(e).__name__}: {e}); nothing runs on Modal; starting it again "
                f"(try {attempt + 1} of {START_TRIES})"[:400])
            if record is not None:
                note_event(record, "start_retry", why=f"{type(e).__name__}: {e}"[:300], attempt=attempt + 1)
            time.sleep(START_RETRY_S)
    return res


START_TRIES = 3
START_RETRY_S = 5.0


def _start_retryable(e: BaseException, record: Path | None) -> bool:
    """A start that failed before any app existed, because a file of the code being uploaded changed during the upload
    (Modal: "... was modified during build process"; 2026-12-03 19:13, a file edited while the dry check started): the
    record's last event says the start failed, so nothing runs on Modal and starting again loses nothing."""
    if "modified during build" not in str(e):
        return False
    last = (events(record)[-1:] or [{}])[0] if record is not None else {}
    return record is None or last.get("event") == "start_failed"


def _limit(fn) -> int | None:
    """The function's time limit in seconds, as its app module read it (ARC_JOB_TIMEOUT), when it can be told."""
    try:
        return int(os.environ["ARC_JOB_TIMEOUT"])
    except (KeyError, ValueError):
        return None


class StartupFailed(RuntimeError):
    """The job's function never began: the startup watchdog stopped its app."""


def _started(call_id: str | None) -> bool:
    return bool(call_id) and _read(_volume(), f"calls/{call_id}/started.json") is not None


def _containers(app_id: str | None) -> set[str]:
    """The ids of the app's containers Modal lists now."""
    import json as _json
    import subprocess

    from arc.spend import MODAL
    if not app_id:
        return set()
    try:
        rows = _json.loads(subprocess.run([MODAL, "container", "list", "--json"], capture_output=True, text=True,
                                          timeout=120).stdout or "[]")
    except (ValueError, OSError, subprocess.SubprocessError):
        return set()
    return {r.get("container_id") for r in rows if r.get("app_id") == app_id and r.get("container_id")}


def _start_deadline() -> float:
    try:
        return float(os.environ.get("ARC_JOB_START_S") or START_DEADLINE_S)
    except ValueError:
        return float(START_DEADLINE_S)


FAILED_START = ("failed during startup",)  # Modal's words, once per failed container start ("Function fu-… failed during
#                                            startup."); its "Runner failed with exception" follows the same failure


def _log_lines(app_id: str):
    """The app's log as Modal streams it (modal app logs), line by line, and the process to end it."""
    import subprocess

    from arc.spend import MODAL
    p = subprocess.Popen([MODAL, "app", "logs", app_id], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         stdin=subprocess.DEVNULL, start_new_session=True)
    return iter(p.stdout.readline, ""), p


class Watchdog:
    """Until the call's started.json appears: the failed container starts Modal reports in the app's log, the
    containers seen, and the time since the spawn. check() raises StartupFailed on a crash loop or at the deadline;
    once started, it never looks again. `logs`: (lines, process) for a test; else the app's own log, read on a thread."""

    def __init__(self, app_id: str | None, call_id: str | None, deadline_s: float | None = None, clock=time.time,
                 logs=None):
        self.app_id, self.call_id, self.clock = app_id, call_id, clock
        self.deadline_s = _start_deadline() if deadline_s is None else deadline_s
        self.t0, self.last, self.started, self.seen, self.failed = clock(), None, False, set(), 0
        self.reader = None
        if logs is not None or app_id:
            try:
                lines, self.reader = logs if logs is not None else _log_lines(app_id)
                import threading
                threading.Thread(target=self._count, args=(lines,), daemon=True).start()
            except Exception:  # noqa: BLE001 - without the log, the container count and the deadline remain
                self.reader = None

    def _count(self, lines) -> None:
        for ln in lines:
            if any(w in ln for w in FAILED_START):
                self.failed += 1

    def close(self) -> None:
        if self.reader is not None:
            try:
                self.reader.terminate()
            except Exception:  # noqa: BLE001
                pass
            self.reader = None

    def check(self) -> None:
        if self.started:
            return
        if self.failed >= CRASH_CONTAINERS:  # read at every check: Modal's own count of failed starts
            self.close()
            raise StartupFailed(f"a crash loop: Modal reported {self.failed} failed container starts of app "
                                f"{self.app_id} in {self.clock() - self.t0:.0f} s and none began the job's function "
                                "(no started.json)")
        if self.last is not None and self.clock() - self.last < WATCH_S:
            return
        self.last = self.clock()
        if _started(self.call_id):
            self.started = True
            self.close()
            return
        self.seen |= _containers(self.app_id)
        waited = self.clock() - self.t0
        if len(self.seen) >= CRASH_CONTAINERS:
            self.close()
            raise StartupFailed(f"a crash loop: {len(self.seen)} containers of app {self.app_id} came and none began "
                                f"the job's function in {waited:.0f} s (no started.json)")
        if waited > self.deadline_s:
            self.close()
            raise StartupFailed(f"no heartbeat: the job's function did not begin within {self.deadline_s:.0f} s "
                                f"({len(self.seen)} container(s) seen; no started.json)")


def _watch(fc) -> bool:
    """A real call on Modal is watched (a stand-in in a test is not: it has no app or volume to look at)."""
    try:
        import modal
        return isinstance(fc, modal.FunctionCall)
    except Exception:  # noqa: BLE001
        return False


def spawn_and_wait(fn, args: tuple, kw: dict, running, app_name: str, record: Path | None, on_call=None,
                   heartbeat: bool = True) -> dict:
    """Inside a detached app's context: spawn the call, record it, wait for its result. A stop asked of this process
    stops the app by its id and is raised again (the app's context then ends it quietly, as before)."""
    fc = fn.spawn(*args, **kw)
    call_id = getattr(fc, "object_id", None)
    if record is not None:  # limit_s: how long the app can run with nobody holding its lease (its function's limit)
        note_event(record, "called", app_id=running.app_id, app=app_name, call_id=call_id, pid=os.getpid(),
                   born=born(os.getpid()), limit_s=_limit(fn))
    if on_call is not None:
        on_call(running.app_id, call_id)
    say(f"call {call_id} of app {running.app_id} ({app_name}) is running detached: a driver that dies loses nothing; "
        f"another collects it with --attach")
    dog = (Watchdog(running.app_id, call_id, deadline_s=None if heartbeat else float("inf"))
           if _watch(fc) else None)
    try:
        res = wait(fc, call_id, dog, live_of(record))
    except KeyboardInterrupt:
        stop_app(running.app_id, record, "a stop was asked of the job (SIGINT or SIGTERM)")
        raise
    except StartupFailed as e:
        stop_app(running.app_id, record, f"startup watchdog: {e}")
        e.arc_call = (running.app_id, call_id)
        raise
    except Exception as e:  # the function's own error, or its time limit: the call's end, collected as such
        e.arc_call = (running.app_id, call_id)
        end_app(running.app_id)
        raise
    finally:
        if dog is not None:
            dog.close()
    end_app(running.app_id)  # inside the context: a guard around it (remote_end.guarded) waits for the app's end
    return _mark(res, running.app_id, call_id, "returned")


def live_of(record: Path | None) -> Path | None:
    """Where a call's latest live snapshot is kept on the workstation: beside its record (result.apps.jsonl ->
    result.live.json)."""
    if record is None:
        return None
    name = Path(record).name
    return Path(record).with_name((name[:-len(".apps.jsonl")] if name.endswith(".apps.jsonl") else name) + ".live.json")


def pull_live(call_id: str | None, dest: Path, last: bytes | None = None) -> bytes | None:
    """The call's live.json from the volume, written to `dest` (with when it was pulled) when it changed since `last`;
    what was read (or `last`). A failure to read is not the job's: it is printed and the wait goes on."""
    try:
        raw = _read(_volume(), f"calls/{call_id}/live.json")
    except Exception as e:  # noqa: BLE001
        say(f"live snapshot of call {call_id} not read: {type(e).__name__}: {e}"[:300])
        return last
    if raw is None or raw == last:
        return last
    try:
        doc = {**json.loads(raw), "call_id": call_id, "pulled_t": time.time()}
        tmp = dest.with_name(dest.name + ".part")
        tmp.write_text(json.dumps(doc, indent=1))
        tmp.replace(dest)
    except (OSError, ValueError) as e:
        say(f"live snapshot of call {call_id} not kept: {type(e).__name__}: {e}"[:300])
    return raw


def wait(fc, call_id: str | None, watchdog: Watchdog | None = None, live_to: Path | None = None) -> dict:
    """The call's result: its return value while Modal keeps it, else the copy in the volume. A remote exception and a
    function timeout are raised, as `.remote()` raised them; a failure of the link to Modal is tried again. A watchdog
    (a fresh spawn's) raises StartupFailed when the function never begins. live_to: the call's latest live snapshot is
    copied there every LIVE_PULL_S while it runs (pull_live)."""
    import modal
    tried, last, next_pull = 0, None, time.time() + LIVE_PULL_S
    while True:
        if watchdog is not None:
            watchdog.check()
        try:
            return fc.get(timeout=POLL_S)
        except modal.exception.OutputExpiredError:
            say(f"Modal no longer has call {call_id}'s result: taking it from the volume")
            return from_volume(call_id)
        except TimeoutError:  # the builtin one: still running
            tried = 0
            if live_to is not None and time.time() >= next_pull:
                next_pull = time.time() + LIVE_PULL_S
                last = pull_live(call_id, live_to, last)
            continue
        except Exception as e:  # noqa: BLE001
            if _remote(e) or isinstance(e, (modal.exception.FunctionTimeoutError, modal.exception.RemoteError)):
                raise
            tried += 1
            if tried > TRANSIENT_TRIES:
                raise
            say(f"waiting for call {call_id}: {type(e).__name__}: {e} (try {tried} of {TRANSIENT_TRIES})"[:400])
            time.sleep(min(30, 2 * tried))


def _remote(e: BaseException) -> bool:
    """Whether Modal raised this from the container (the function's own error): its traceback has the task's frames."""
    tb = e.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code.co_filename.startswith("<ta-"):
            return True
        tb = tb.tb_next
    return False


def _mark(res, app_id: str | None, call_id: str | None, how: str) -> dict:
    """The result with where it came from: `how` unless the volume's copy says otherwise (its `_how`)."""
    if not isinstance(res, dict):
        res = {"value": res}
    res["collected"] = res.pop("_how", how)
    res["app_id"], res["call_id"] = app_id, call_id
    return res


def stop_app(app_id: str | None, record: Path | None, why: str) -> None:
    from arc import remote_end
    if not app_id:
        return
    say(f"stopping app {app_id}: {why}")
    remote_end.stop(app_id)
    if record is not None:
        note_event(record, "stopped", app_id=app_id, why=why)


def end_app(app_id: str | None) -> None:
    """After the result is in hand the app has nothing left to do: it is stopped, so it never idles on."""
    from arc import remote_end
    if app_id:
        remote_end.stop(app_id)


# ---- re-attaching ---------------------------------------------------------------------------------------------------
def collect(record: Path | None, app_name: str | None = None) -> dict:
    """Re-attach to the call in the job's record: wait for it while it runs, then take its result. Logs stream from
    `modal app logs` meanwhile. A stop asked of this process stops the app, as for the driver that started it."""
    import modal
    ev = attachable(record, app_name)
    if ev is None:
        return {"error": "nothing to attach to: the job's record has no call that is not collected or stopped"
                         + (f" for app {app_name}" if app_name else ""), "refused": True}
    app_id, call_id = ev.get("app_id"), ev.get("call_id")
    note_event(record, "attached", call_id=call_id, app_id=app_id, pid=os.getpid(), born=born(os.getpid()))
    say(f"attached to call {call_id} of app {app_id} ({ev.get('app')})")
    logs = _stream_logs(app_id)
    try:
        if os.environ.get("ARC_COLLECT_FROM") == "volume":  # the path a call Modal has dropped takes, on purpose
            res = _from_volume_when_done(call_id)
            end_app(app_id)
            return _mark(res, app_id, call_id, "volume")
        try:
            res = wait(modal.FunctionCall.from_id(call_id), call_id, live_to=live_of(record))
        except KeyboardInterrupt:
            stop_app(app_id, record, "a stop was asked of the job while attached (SIGINT or SIGTERM)")
            return {"error": INTERRUPTED, "interrupted": True, "app_id": app_id, "call_id": call_id}
        except Exception as e:  # as spawn_and_wait
            e.arc_call = (app_id, call_id)
            end_app(app_id)
            raise
        end_app(app_id)
        return _mark(res, app_id, call_id, "returned")
    finally:
        if logs is not None:
            logs.terminate()


def _stream_logs(app_id: str | None):
    from arc.spend import MODAL
    if not app_id:
        return None
    try:
        import subprocess
        return subprocess.Popen([MODAL, "app", "logs", app_id], stdout=sys.stdout, stderr=subprocess.DEVNULL,
                                stdin=subprocess.DEVNULL, start_new_session=True)
    except OSError:
        return None


def _volume():
    import modal
    return modal.Volume.from_name(VOLUME, version=2)


def _read(vol, path: str) -> bytes | None:
    try:
        return b"".join(vol.read_file(path))
    except Exception:  # noqa: BLE001 - not there (yet)
        return None


def from_volume(call_id: str | None) -> dict:
    """The call's result as its container left it in the volume (infra/launcher/outbox.py): result.json and its files;
    else result.summary.json (the numbers, no files); else error.json; else progress.json, marked partial."""
    vol = _volume()
    base = f"calls/{call_id}"
    if (raw := _read(vol, f"{base}/result.json")) is not None:
        res = json.loads(raw)
        files = {}
        for rel in res.pop("files_index", []) or []:
            b = _read(vol, f"{base}/files/{rel}")
            if b is not None:
                files[rel] = b
            else:
                res.setdefault("files_not_saved", []).append(rel)
        res["files"], res["_how"] = files, "volume"
        return res
    if (raw := _read(vol, f"{base}/result.summary.json")) is not None:
        return {**json.loads(raw), "files": {}, "_how": "volume",
                "files_not_saved": "the container ended after result.summary.json, before result.json"}
    if (raw := _read(vol, f"{base}/error.json")) is not None:
        return {**json.loads(raw), "_how": "volume"}
    if (raw := _read(vol, f"{base}/progress.json")) is not None:
        res = json.loads(raw)
        return {**res, "files": {}, "_how": "partial", "partial": True,
                "error": res.get("error") or f"the job did not finish: its last progress in the volume is from "
                                              f"{res.get('elapsed_s')} s into the call"}
    return {"error": f"neither Modal nor the volume ({VOLUME}:{base}) has call {call_id}'s result", "_how": "none"}


def pull_work(call_id: str | None, dest: Path) -> dict:
    """Every file the call's container mirrored (infra/launcher/outbox.py work/), downloaded into `dest` file by file
    (streamed, never held in memory) and checked against the container's manifest: {"complete", "files", "bytes",
    "missing", "mismatched"}. complete is True only when every file arrived whole; None when the call kept no
    manifest (a container on older code, or a job that names no folder)."""
    import hashlib
    out = {"complete": None, "files": 0, "bytes": 0, "missing": [], "mismatched": []}
    if not call_id:
        return out
    vol = _volume()
    raw = _read(vol, f"calls/{call_id}/work/manifest.json")
    if raw is None:
        return {**out, "why": "no manifest: the container mirrored no folder (older container code)"}
    entries = json.loads(raw).get("files") or []
    for e in entries:
        dst = Path(dest) / e["name"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(dst.name + ".part")
        try:
            with open(part, "wb") as fh:
                vol.read_file_into_fileobj(f"calls/{call_id}/work/{e['name']}", fh)
        except Exception as err:  # noqa: BLE001 - a file that can't be read is missing, never a reason to stop
            out["missing"].append({"name": e["name"], "why": f"{type(err).__name__}: {err}"[:200]})
            continue
        h, n = hashlib.sha256(), 0
        with open(part, "rb") as fh:
            while chunk := fh.read(1 << 20):
                h.update(chunk)
                n += len(chunk)
        if n != e["size"] or h.hexdigest() != e["sha256"]:
            out["mismatched"].append({"name": e["name"], "size": n, "want_size": e["size"]})
            continue
        part.replace(dst)
        out["files"] += 1
        out["bytes"] += n
    out["complete"] = not out["missing"] and not out["mismatched"] and out["files"] == len(entries)
    out["of"] = len(entries)
    return out


def _from_volume_when_done(call_id: str | None) -> dict:
    """The volume's copy once the call has ended (result.json or error.json there): the path a re-attach takes when
    Modal has dropped the call."""
    vol = _volume()
    while True:
        try:
            vol.reload()
        except Exception:  # noqa: BLE001 - a read on the workstation is always the latest commit
            pass
        for name in ("result.json", "error.json"):
            if _read(vol, f"calls/{call_id}/{name}") is not None:
                return from_volume(call_id)
        time.sleep(POLL_S)


# ---- what runs with nobody collecting it ----------------------------------------------------------------------------
RECORDS = ("runs/*/jobs/*/*.apps.jsonl", "runs/bench-*/*.apps.jsonl", "state/resin_gpu_tests/*.apps.jsonl")


def open_calls(homes: list[Path]) -> list[dict]:
    """Every call that nobody has collected or stopped, in these homes' records: whether a driver of it is alive, and
    until when its app can run at most (its function's limit from the call): the bound on an app nobody holds a lease
    for, as when its driver and its lease's keeper were both killed."""
    out = []
    for home in homes:
        for pattern in RECORDS:
            for rec in sorted(Path(home).glob(pattern)):
                ev, how = last_call(rec)
                if how not in ("open", "live"):
                    continue
                lim = ev.get("limit_s")
                out.append({"record": str(rec), "app": ev.get("app"), "app_id": ev.get("app_id"),
                            "call_id": ev.get("call_id"), "driver_alive": how == "live",
                            "called_at": time.strftime("%F %T", time.localtime(ev.get("t", 0))),
                            "runs_until_at_most": time.strftime("%F %T", time.localtime(ev["t"] + lim))
                            if lim and ev.get("t") else "its function's limit (not recorded)"})
    return out


def main(argv: list[str]) -> int:
    import argparse

    from arc import gpu_lease, ledger
    ap = argparse.ArgumentParser(prog="python -m infra.launcher.detached")
    ap.add_argument("what", choices=["open"])
    ap.add_argument("--home", action="append", default=[],
                    help="a folder with runs/ and state/ (default: the run home and this checkout)")
    a = ap.parse_args(argv)
    homes = [Path(h) for h in a.home] or sorted({ledger.ROOT, Path(__file__).resolve().parents[2]})
    calls = open_calls(homes)
    with open(gpu_lease.LOG, "a+") as fh:
        import fcntl
        fcntl.flock(fh, fcntl.LOCK_SH)
        leases = [{"id": k, **v} for k, v in gpu_lease._active(gpu_lease._read(fh)).items()]
    print(json.dumps({"open_calls": calls, "leases": leases}, indent=1))
    alone = [c for c in calls if not c["driver_alive"]]
    if alone:
        print(f"{len(alone)} call(s) with no live driver: collect each with its runner (it takes them up) or "
              f"`python -m infra.launcher.job <job> ... --attach`", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

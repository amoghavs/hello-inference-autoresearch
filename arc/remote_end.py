"""Has a job's Modal app ended? Stopping the local process does not prove it: on 2026-12-02 two stopped runs gave their
GPU lease back while the job still ran on Modal, for 50 s and for about 3 minutes. Whoever holds a lease around a job
asks here before releasing it.

The launcher's own record of a job (`<result>.apps.jsonl`, one JSON line per event) says what was started:
  spawning     the orchestrator is about to start the job's local process
  spawned      it did: {pid, born} (spawn_failed: it could not, so nothing was started)
  starting     the process is about to create the app; from here on an app may exist that Modal does not list yet
  started      the app exists: {app_id}
  start_failed creating it failed, and Modal's client closed what it had made
  closed       the app's context closed it
  operator_confirmed  a person looked and says nothing of it is running: {by, why, how, alert, at, command, ...}.
                      Counts once, only with its alert in the run's control ledger, and only for what came before it.
                      Known limit: no operator token yet, so any program of this user could do it
A launch that was cut off ("spawning" or "starting" with nothing after it) has no end on record. No waiting time proves
that its app will not appear, so the GPU is held until Modal shows the app and its end, or a person confirms.
Only an app whose id is in this record, and whose name is the job's, is ever stopped. Nothing a job prints is used.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from arc import ledger
from arc.spend import MODAL

STOP_AFTER_S = 0  # the stop is sent first: a job that is closing anyway loses nothing
POLL_S = 5
LOOKS = 2  # clear looks in a row before a job counts as ended
NOTE_S = 60
UNCONFIRMED_AFTER_S = 600  # after this long the owner gets an alert that nothing resolves by itself


STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


def on_first_stop(first) -> None:
    """Of SIGINT, SIGTERM and SIGHUP, only the first is obeyed: `first()` runs once, and every later one, together with
    it or after it, is ignored, so none can cut the cleanup short. SIGHUP that is ignored already (nohup) stays ignored.
    SIGINT is handled even if ignored: a shell starts background jobs with it ignored, and `timeout --signal=INT` must
    still reach them. Only the main thread can ask for this."""
    if threading.current_thread() is not threading.main_thread():
        return
    seen: list[int] = []

    def handler(number, frame):
        if seen:
            return
        seen.append(number)
        first()

    for s in STOP_SIGNALS:
        if s != signal.SIGHUP or signal.getsignal(s) is not signal.SIG_IGN:
            signal.signal(s, handler)


def interrupt_on_sigterm() -> None:
    """The first stop signal ends this process as Ctrl-C does: `with` blocks close their Modal app and release their
    lease (by default SIGTERM and SIGHUP end Python at once and run none of them). Later ones are ignored."""
    def stop():
        raise KeyboardInterrupt("asked to stop")
    on_first_stop(stop)


def stop_process(p: subprocess.Popen, wait_s: float = 120) -> None:
    """SIGTERM to a process group, then SIGKILL if it has not ended."""
    try:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(wait_s)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


# ---- the launcher's record of a job ------------------------------------------------------------------------------
def record_of(out: Path) -> Path:
    return Path(out).with_suffix(".apps.jsonl")


def note_event(record: Path, event: str, **kw) -> None:
    with open(record, "a") as fh:
        fh.write(json.dumps({"event": event, "t": time.time(), **kw}) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def born(pid: int) -> str | None:
    """When a process started (clock ticks since boot), so a reused pid is not taken for it; None when it is gone or
    has exited and waits to be collected."""
    try:
        rest = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if rest[0] in "ZX" else rest[19]
    except (OSError, IndexError):
        return None


@contextlib.contextmanager
def recorded(app, record: Path | None):
    """`app.run()`, with the record kept around it."""
    if record is None:
        with app.run() as running:
            yield running
        return
    note_event(record, "starting")
    up = False
    try:
        with app.run() as running:
            up = True
            note_event(record, "started", app_id=running.app_id)
            yield running
    finally:
        note_event(record, "closed" if up else "start_failed")


def read_record(record: Path | None, unknown: bool = False) -> dict:
    """{"ids": app ids it created, "open": an app may exist that it has no id for, "procs": [(pid, born)]}. A job with
    no record path, or an `unknown` one (a run from before records), stays open until a person confirms; so does one
    with a line that can't be read."""
    out: dict = {"ids": set(), "open": record is None or unknown, "procs": [], "events": 0, "confirmed": False,
                 "covered": set()}
    if record is None:
        return out
    spawning = starting = confirmed = False
    used: set[str] = set()
    bad = False
    try:
        lines = Path(record).read_bytes().splitlines(keepends=True)
    except FileNotFoundError:
        lines = []  # nothing was ever started
    except OSError:
        return {**out, "open": True}
    for n, ln in enumerate(lines):
        try:
            r = json.loads(ln)
            e = r["event"]
        except (ValueError, KeyError, TypeError):
            bad = True
            continue
        out["events"] += 1
        if e == "spawning":
            spawning = True
        elif e == "spawn_failed":
            spawning = False
        elif e == "spawned":
            spawning = False
            out["procs"].append((r.get("pid"), r.get("born")))
        elif e == "starting":
            starting = True
        elif e == "started":
            out["ids"].add(str(r.get("app_id")))
            starting = False
        elif e == "start_failed":
            starting = False
        elif e == "operator_confirmed":  # covers what came before it, never a launch that comes after
            try:
                ok = _confirmed(record, r, used, _hash(b"".join(lines[:n])))
            except Exception:  # noqa: BLE001 - a ledger that can't be read confirms nothing
                ok = False
            if ok:
                spawning = starting = bad = False
                confirmed = True
                out["covered"] = set(out["ids"])  # the apps it speaks for; never one started later
    out["open"] = (out["open"] and not confirmed) or spawning or starting or bad
    out["confirmed"] = confirmed
    return out


def events(record: Path | None) -> list[dict]:
    """The record's events that can be read."""
    out: list[dict] = []
    try:
        lines = Path(record).read_text().splitlines() if record else []
    except OSError:
        return out
    for ln in lines:
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        if isinstance(r, dict):
            out.append(r)
    return out


def call_state(record: Path | None) -> tuple[dict | None, str | None]:
    """A detached job's call (infra/launcher/detached.py): the record's last `called` event and what became of it: "open" (nobody
    collected or stopped it, and no driver that started or attached to it is alive), "live" (open, and a driver of it
    still runs: it will collect it), "collected" (its result was written: the event's `out`), "stopped", or
    "replaced" (a later start, or a person's word that nothing runs). (None, None) when the record has no call."""
    last, how, out, drivers = None, None, None, []
    for r in events(record):
        e = r.get("event")
        if e == "called":
            last, how, out, drivers = r, "open", None, [(r.get("pid"), r.get("born"))]
        elif last is None or how != "open":
            continue
        elif e == "attached" and r.get("call_id") == last.get("call_id"):
            drivers.append((r.get("pid"), r.get("born")))
        elif e == "collected" and r.get("call_id") == last.get("call_id"):
            how, out = "collected", r.get("out")
        elif e == "stopped":
            how = "stopped"
        elif e in ("starting", "operator_confirmed"):
            how = "replaced"
    if last is None:
        return None, None
    if how == "open" and any(pid and b and born(pid) == b for pid, b in drivers):
        how = "live"
    return ({**last, "out": out} if out else last), how


# ---- Modal -------------------------------------------------------------------------------------------------------
def _ask(*what: str):
    """Modal's own list, or None when there is no answer that can be read."""
    try:
        p = subprocess.run([MODAL, *what, "list", "--json"], capture_output=True, text=True, timeout=60,
                           start_new_session=True)
        rows = json.loads(p.stdout) if p.returncode == 0 else None
        return rows if isinstance(rows, list) and all(isinstance(r, dict) for r in rows) else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def by_id(app_id: str) -> str:
    """What Modal says about one app by its id, which works after the app has dropped off `modal app list`:
    "running" (a container of it is up), "known" (Modal knows the id and lists no container of it: not proof that it
    stopped, as it may be starting), "unknown" (Modal has no app with this id) or "no answer"."""
    try:
        p = subprocess.run([MODAL, "container", "list", "--app-id", app_id, "--json"], capture_output=True, text=True,
                           timeout=60, start_new_session=True)
        if p.returncode == 0:
            rows = json.loads(p.stdout)
            if isinstance(rows, list):
                return "running" if rows else "known"
        elif "No App with ID" in p.stdout + p.stderr:
            return "unknown"
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return "no answer"


def _remote_end_plugin():
    mod = os.environ.get("ARC_REMOTE_END_MODULE", "").strip()
    if not mod:
        return None
    import importlib
    return importlib.import_module(mod)


def look(app: str, ids: set[str] = frozenset(), by_name: bool = True) -> dict | None:
    """What Modal says about a job's apps (one of these recorded ids, or, `by_name`, any app of this exact name):
    {"running": ids not stopped, or with a task or a container left, "named": those with this name, "missing": recorded
    ids it does not list}. None when Modal did not answer: a list that can't be read is never an ended job, nor is an app
    it doesn't list."""
    plugin = _remote_end_plugin()
    if plugin is not None and hasattr(plugin, "look"):
        return plugin.look(app, ids, by_name=by_name)
    apps, boxes = _ask("app"), _ask("container")
    if not apps or boxes is None:  # this account always has apps: an empty app list is not an answer
        return None
    try:
        mine = [r for r in apps if (by_name and r["description"] == app) or r["app_id"] in ids]
        busy = {b["app_id"] for b in boxes}
        up = [r for r in mine if r["state"] != "stopped" or int(r["tasks"]) > 0 or r["app_id"] in busy]
        seen = {r["app_id"] for r in apps}
        return {"saw": [{"app_id": r["app_id"], "state": r["state"], "tasks": int(r["tasks"]),
                         "containers": sum(b["app_id"] == r["app_id"] for b in boxes),
                         **({"stopped_at": r["stopped_at"]} if r.get("stopped_at") else {})} for r in mine],
                "running": [r["app_id"] for r in up] + sorted((busy & set(ids)) - seen),
                "named": {r["app_id"] for r in up if r["description"] == app}, "missing": sorted(set(ids) - seen)}
    except (KeyError, TypeError, ValueError):
        return None


def stop(app_id: str) -> None:
    plugin = _remote_end_plugin()
    if plugin is not None and hasattr(plugin, "stop"):
        plugin.stop(app_id)
        return
    with contextlib.suppress(OSError, subprocess.SubprocessError):  # look() is asked again
        subprocess.run([MODAL, "app", "stop", "--yes", app_id], capture_output=True, timeout=90, start_new_session=True)


ERRORS_TOLD = 3  # a confirm whose checks fail this many times in a row says so (see confirm)


def confirm(app: str, record: Path | None = None, note=None, tick=None, unknown: bool = False) -> dict:
    """Return only when the job has ended: its local processes are gone, its record shows how every launch ended, and on
    LOOKS looks in a row Modal lists every app it recorded as stopped with no task and no container, and, while a launch
    on record has no app id yet (it was cut off, or it is a run from before records) or the record names no app at all,
    no unfinished app of its name.
    A record whose every launch has its id is judged by those ids alone: another job's app of the same name (bench
    sessions share one) never holds this one's GPU (the lead, 2026-12-04 00:4x: a keeper held a GPU about 10 minutes
    after its own app stopped). What each of those looks saw is returned as `looks`, to be recorded: later, when Modal no longer
    lists the app, its absence is not proof of anything. An app that Modal doesn't list is not ended. One in the
    record that stays up is stopped by its id.

    There is no give-up and no way out: the caller holds a GPU lease, and an unconfirmed job may still be using the GPU.
    `note(summary, waited)` is told at the first answer that is not "ended", of every stop, and every NOTE_S;
    `tick()` runs at every poll (the caller's other work). Whatever they raise, the wait goes on. A Ctrl-C or an exit
    asked for during the wait is raised after it."""
    t0, last, calm, errors = time.time(), None, 0, 0
    saw: list[dict] = []  # the clear looks that end the wait: stopped apps drop off Modal's list, so this is kept
    stopped: list[str] = []
    waits: list[str] = []  # a detached call's app, waited out and not stopped
    later: BaseException | None = None

    def tell(what: str) -> None:
        nonlocal last
        last = time.time()
        print(f"[job end] {what}", file=sys.stderr, flush=True)
        if note:
            quietly(lambda: note(what, time.time() - t0))

    def quietly(do) -> None:
        """Work that is not the check itself: what it raises never ends the wait or spoils a look."""
        nonlocal later
        try:
            do()
        except Exception as e:  # noqa: BLE001 - a full disk, a broken note
            with contextlib.suppress(Exception):
                print(f"[job end] {app}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        except BaseException as e:  # noqa: BLE001 - Ctrl-C, SystemExit: after the wait
            later = later or e

    while True:
        try:
            before = read_record(record, unknown)
            alive = [p for p, b in before["procs"] if p and b and born(p) == b]
            # asked after the process was seen gone; by name while a launch on record has no app id, or while the
            # record names no app at all (none, unreadable, or confirmed before any app was recorded)
            got = look(app, before["ids"], by_name=before["open"] or not before["ids"])
            job = read_record(record, unknown)
            changed = job["ids"] != before["ids"] or job["open"] != before["open"]  # a launch landed: look again
            waited = time.time() - t0
            missing = [i for i in got["missing"] if i not in job["covered"]] if got else []
            clear = bool(got) and not got["running"] and not missing and not alive and not job["open"] and not changed
            calm = calm + 1 if clear else 0
            look_now = {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "apps": got["saw"], "not_listed": got["missing"]} \
                if clear else None
            saw = [*saw, look_now][-LOOKS:] if clear else []
            errors = 0
            if calm >= LOOKS:
                missing_at_end = bool(got["missing"])  # not listed, and only a person's word says it ended
                break
            ours = [i for i in (got or {"running": []})["running"] if i in job["ids"] and i in got["named"]]
            confirm_it = ("a person must look in Modal and confirm with `python -m arc.remote_end confirm "
                          f"{record} --by NAME --why TEXT`")
            why = ("Modal did not answer" if got is None
                   else f"its local process {alive[0]} is still running" if alive
                   else "Modal still lists it" if ours
                   else "Modal lists an app of its name that this run has no record of starting, or one it recorded "
                        "under another name, so it is not stopped from here" if got["running"]
                   else f"Modal does not list {missing[0]}, which is not the same as ended; asked by its id, Modal "
                        f"says it is {by_id(missing[0])}: {confirm_it}" if missing
                   else f"its launch was cut off and nothing shows how it ended, so it may still appear: {confirm_it}"
                   if job["open"] else "one more look is needed")
            if not clear and (last is None or time.time() - last >= NOTE_S):
                tell(f"{app}: not confirmed ended after {waited:.0f} s ({why}); the GPU is held until it is")
            # a detached call nobody stopped is meant to finish (infra/launcher/detached.py): its driver's death is not a
            # stop, and a stop that was asked for is the job process's own (a `stopped` event). Its app is waited out,
            # never stopped from here: it ends with its call, or at its function's time limit (`limit_s`)
            detached_call = call_state(record)[1] in ("open", "live")
            if detached_call and ours and not waits:
                waits.append(app)  # told once
                tell(f"{app}: a detached call nobody stopped still runs; waiting for it to end (at most its time limit)")
            if waited >= STOP_AFTER_S and not detached_call:
                for i in ours:
                    if i not in stopped:
                        stopped.append(i)
                        tell(f"{app}: still running on Modal {waited:.0f} s after it should have ended; stopping {i}")
                    stop(i)
            if tick:
                quietly(tick)
            time.sleep(POLL_S)
        except Exception as e:  # noqa: BLE001 - a full disk, a broken note: never a reason to free the GPU
            calm, saw, errors = 0, [], errors + 1
            with contextlib.suppress(Exception):
                print(f"[job end] {app}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            # the GPU stays held, but a check that keeps failing is never silent: it is told (an alert in the run's
            # control stream) from the ERRORS_TOLD-th failure in a row, and every NOTE_S after (2026-12-04: a changed
            # signature made every look fail, and a keeper would have held its GPU with nothing said)
            if errors >= ERRORS_TOLD and (last is None or time.time() - last >= NOTE_S):
                with contextlib.suppress(Exception):
                    tell(f"{app}: its end can't be checked: {errors} checks in a row failed ({type(e).__name__}: "
                         f"{str(e)[:200]}); the GPU is held until it can be")
            try:
                time.sleep(POLL_S)
            except BaseException as e2:  # noqa: BLE001 - a Ctrl-C here is obeyed after the wait, like any other
                later = later or e2
        except BaseException as e:  # noqa: BLE001 - Ctrl-C, SystemExit: after the wait
            later = later or e
    end = {"app": app, "seconds": round(time.time() - t0, 1), "stopped_by_id": stopped,
           "modal_gone": not missing_at_end, "confirmed_from_this_computer": job["confirmed"],
           "looks": saw}
    if later is not None:
        later.job_end = end  # type: ignore[attr-defined]
        raise later
    return end


JOB_ALERT_TITLE = "A stopped job is not confirmed ended"
UNCONFIRMED_TITLE = "A job could not be confirmed ended"


ROLES = ("lead", "owner")  # a confirmation names one; nothing checks it until an operator token exists
CONFIRMED_TITLE = "Confirmed from this computer"
CONFIRMED_HOW = "confirmed from this computer"  # there is no operator token yet: the name given is not verified


def alert(app: str | None, summary: str, title: str = JOB_ALERT_TITLE, record: Path | None = None) -> dict:
    """An alert about a job, as stored: its own title and words, and no money fields. What kind of alert it is, its id
    and whether it is resolved are worked out when it is read (arc/runs.alerts), never taken from its words."""
    return {"scope": "job", "level": "critical", "title": title, "app": app, "job_id": job_id(record),
            "summary": summary}


def resolved(app: str, record: Path | None, got: dict) -> dict:
    """A record that an alert's job ended, as stored: appended next to the alert, which stays. `modal_gone` is true: it
    is written only after Modal was asked and listed no unfinished app of this name (confirm)."""
    if not isinstance(got, dict) or got.get("modal_gone") is not True:
        raise ValueError(f"{app}: nothing shows that the job is gone, so its alert is not resolved")
    return {"kind": "job_alert_resolved", **got, **person_seen(sys.argv), "app": app, "job_id": job_id(record),
            "summary": f"{app}: Modal lists the job as stopped, with no task and no container"}


def person_seen(argv: list[str]) -> dict:
    """What this computer saw of a confirmation: the time, the command, and the process that ran it."""
    ppid = os.getppid()
    try:
        parent = Path(f"/proc/{ppid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
    except OSError:
        parent = "could not be read"
    return {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "command": " ".join(argv)[:500], "pid": os.getpid(),
            "parent_pid": ppid, "parent": parent[:500]}


def _run_of(record: Path) -> str | None:
    """The run whose job this record belongs to: runs/<run>/jobs/.../<name>.apps.jsonl; None for any other file."""
    record, runs = Path(record).resolve(), (ledger.ROOT / "runs").resolve()
    if not record.parent.is_dir() or runs not in record.parents or not record.name.endswith(".apps.jsonl"):
        return None
    parts = record.relative_to(runs).parts
    return parts[0] if len(parts) > 2 and parts[1] == "jobs" else None


def job_id(record: Path | None) -> str | None:
    """"<run>/<job>" of a job's record; None for any other file."""
    run = _run_of(record) if record is not None else None
    return f"{run}/{Path(record).resolve().parent.name}" if run else None


def confirm_from_here(record: Path, by: str, why: str, argv: list[str]) -> None:
    """Someone on this computer says nothing of a job is running. The owner is told first: the confirmation counts only
    with its alert in the run's control ledger (_confirmed), so one that can't be reported doesn't count."""
    run = _run_of(record)
    if by not in ROLES:
        raise ValueError(f"the role claimed must be one of {', '.join(ROLES)}, not {by!r}")
    if run is None:
        raise ValueError(f"not a job's record in {ledger.ROOT / 'runs'}/<run>/jobs: {record}")
    record, seen = Path(record).resolve(), person_seen(argv)
    covers = _hash(record.read_bytes() if record.exists() else b"")  # what it covers: the record as it is now
    said = (f"{CONFIRMED_HOW}, claimed: {by} (not verified): {record.name} of {record.parent.name} has ended. "
            f"Reason: {why}. Command: {seen['command']}. Parent process: {seen['parent']}.")
    sha = ledger.append(run, "control", {"kind": "job_confirmation", "record": str(record), "covers": covers, **seen,
                                         "said_by": by, "reason": why,
                                         **alert(None, said, CONFIRMED_TITLE, record)})
    note_event(record, "operator_confirmed", by=by, why=why, how=CONFIRMED_HOW, alert=sha, **seen)


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _confirmed(record: Path, event: dict, used: set[str], before: str) -> bool:
    """Whether a confirmation has its own alert: in the control ledger of the record's run, for this record, hashed, not
    already used by another line, and written when the record held exactly the lines before this one (`before`)."""
    sha, run = event.get("alert"), _run_of(record)
    if not run or not isinstance(sha, str) or sha in used:
        return False
    prev = ledger.GENESIS
    for ln in (ledger.ROOT / "runs" / run / "ledger" / "control.jsonl").read_text().splitlines():
        row = json.loads(ln)
        if ledger.row_check(prev, row) is None:
            return False
        prev, r = row["sha"], row["rec"]
        if row["sha"] == sha:
            used.add(sha)
            return r.get("kind") == "job_confirmation" \
                and r.get("record") == str(Path(record).resolve()) and r.get("covers") == before
    return False


# ---- the shared guard for a launcher's own GPU job ------------------------------------------------------------------
GUARD_VERSION = 1


@contextlib.contextmanager
def guarded(lease, app, *, label: str, run: str, gpus: int = 1, record: Path | None = None):
    """A launcher's GPU job, in one block: `with guarded(gpu_lease(gpus, label), M.app, label=label, run=RUN) as
    running: result = fn.remote(...)`. The lease is freed only after Modal shows the app stopped (confirm), however the
    block ends; while it waits, a keeper process owns the lease, so killing this process frees nothing.

    The first SIGINT, SIGTERM or SIGHUP stops the job: during the block it is raised there (the app's context closes
    the app), and during the check that follows it is only noted. Either way the block ends with KeyboardInterrupt
    after the check, so the caller's own `finally` still runs; one that comes after the lease is taken and before the
    job starts stops it from starting. Any later signal is ignored. The app's id and what the check saw are in `record`
    (runs/<run>/jobs/<label>-<time>/result.apps.jsonl), for others to read. Each guarded job in one process needs its
    own label: a lease helper that yields no id is found by it (gpu_lease.mine)."""
    import arc.gpu_lease as gl
    if not (isinstance(getattr(app, "name", None), str) and app.name.strip()):
        raise ValueError("the app has no name: its end could not be looked up on Modal")
    if getattr(gl, "GUARD_VERSION", None) != GUARD_VERSION:
        raise RuntimeError(f"arc.gpu_lease at {gl.__file__} is an old copy without the job-end guard; update it first")
    record = Path(record or ledger.ROOT / "runs" / run / "jobs" /
                  f"{label}-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}" / "result.apps.jsonl")
    record.parent.mkdir(parents=True, exist_ok=True)
    state = {"body": False, "held": False, "stop": False}

    def first():
        state["stop"] = True
        if state["body"] or not state["held"]:
            raise KeyboardInterrupt("asked to stop")

    on_first_stop(first)
    later: BaseException | None = None
    with lease as lease_id:
        state["held"] = True
        lease_id = lease_id or gl.mine(label)
        if lease_id:
            keep(lease_id, gpus, label, app.name, record, run)
        else:
            print(f"[guard] {label}: no lease id, so no keeper; a killed launcher frees its GPUs early",
                  file=sys.stderr)
        try:
            try:
                state["body"] = True
                if state["stop"]:  # asked to stop after the lease was taken: the job is not started
                    raise KeyboardInterrupt("asked to stop")
                with recorded(app, record) as running:
                    yield running
            finally:
                state["body"] = False
        finally:
            try:
                confirm(app.name, record)
            except BaseException as e:  # noqa: BLE001 - only the first signal raises; check again, then raise it
                later = e
                confirm(app.name, record)
            state["held"] = False
    if later is not None:
        raise later
    if state["stop"]:
        raise KeyboardInterrupt("asked to stop")


# ---- a lease that outlives its owner -----------------------------------------------------------------------------
def keep(lease_id: str, gpus: int, label: str, app: str, record: Path, run: str | None) -> subprocess.Popen | None:
    """Hand a GPU lease to a keeper process. The lease log counts a lease only while its owner lives, so an owner killed
    outright would free the GPU with its job still running. The keeper waits for the owner's release and exits; if the
    owner dies first, it confirms that the job has ended and then releases the lease."""
    from arc import gpu_lease
    spec = {"lease": lease_id, "app": app, "record": str(record), "run": run, "owner": os.getpid(),
            "born": born(os.getpid()), "log": str(gpu_lease.LOG), "root": str(ledger.ROOT), "modal": MODAL,
            "poll": POLL_S, "stop_after": STOP_AFTER_S, "note": NOTE_S,
            "unconfirmed": UNCONFIRMED_AFTER_S}
    p = subprocess.Popen([*_own_scope(f"arc-keeper-{lease_id}"), sys.executable, "-m", "arc.remote_end", "keep",
                          json.dumps(spec)], start_new_session=True,
                         cwd=str(Path(__file__).resolve().parents[1]), stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    gpu_lease.hand_over(lease_id, gpus, label, p.pid)
    return p


_SCOPES: list[bool] = []  # whether this machine starts user scopes (asked once)


def _own_scope(unit: str) -> list[str]:
    """The keeper in its own systemd user scope, apart from its launcher's: on 2026-12-03 16:46 systemd-oomd killed the
    terminal's whole cgroup, keepers with it, and the jobs' GPUs went unleased. `systemd-run --scope` execs the command
    in the same process, so the pid handed the lease is the keeper's. No scope where there is no user manager (a test
    container): the keeper then runs as before, in its launcher's cgroup. ARC_KEEPER_SCOPE=0 turns it off."""
    if os.environ.get("ARC_KEEPER_SCOPE") == "0":
        return []
    if not _SCOPES:
        ok = False
        try:
            ok = subprocess.run(["systemd-run", "--user", "--scope", "--quiet", "--collect", "true"],
                                capture_output=True, timeout=20).returncode == 0
        except (OSError, subprocess.SubprocessError):
            pass
        _SCOPES.append(ok)
    return ["systemd-run", "--user", "--scope", "--quiet", "--collect", f"--unit={unit}"] if _SCOPES[0] else []


def _keeper(s: dict) -> None:
    from arc import gpu_lease
    global MODAL, POLL_S, STOP_AFTER_S, NOTE_S, UNCONFIRMED_AFTER_S
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.SIG_IGN)
    MODAL, POLL_S, STOP_AFTER_S, NOTE_S = s["modal"], s["poll"], s["stop_after"], s["note"]
    UNCONFIRMED_AFTER_S = s["unconfirmed"]
    gpu_lease.LOG, ledger.ROOT = Path(s["log"]), Path(s["root"])
    while born(s["owner"]) == s["born"]:
        if gpu_lease.released(s["lease"]):
            return
        time.sleep(min(1.0, POLL_S))
    if gpu_lease.released(s["lease"]):
        return
    record = Path(s["record"])

    told: list[int] = []

    def note(what: str, waited: float) -> None:
        if s["run"]:
            # the control stream: the only one a process that is not the orchestrator may write to (arc/anchor.py)
            ledger.append(s["run"], "control", {
                "kind": "job_alert", **alert(s["app"], "the orchestrator died: " + what, record=record)})
            if waited >= UNCONFIRMED_AFTER_S and not told:
                told.append(1)
                ledger.append(s["run"], "control", {"kind": "job_not_confirmed", **alert(
                    s["app"], f"not confirmed after {waited:.0f} s: {what}", UNCONFIRMED_TITLE, record)})
    with contextlib.suppress(Exception):
        note(f"{s['app']}: its orchestrator ended without releasing the GPU; checking the job", 0.0)
    got = confirm(s["app"], record, note=note)
    with contextlib.suppress(Exception):
        if s["run"]:
            ledger.append(s["run"], "control", resolved(s["app"], record, got))
    try:
        why = release_note(got)
    except Exception:  # noqa: BLE001 - a note never keeps the GPU
        why = {}
    gpu_lease.release(s["lease"], **why)


def release_note(got: dict) -> dict:
    """What a keeper's release says: that its job's apps had stopped, and when the last one did (Modal's stopped_at,
    in the lease log's time format), so the capacity view measures how long the GPU was held after the job ended."""
    times = []
    for look in (got or {}).get("looks") or []:
        for a in (look or {}).get("apps") or []:
            st = a.get("stopped_at")
            if isinstance(st, str) and st.strip():
                with contextlib.suppress(ValueError):
                    from datetime import datetime
                    times.append(datetime.fromisoformat(st.strip().replace(" ", "T")))
    out = {"why": f"keeper: every app of {got.get('app')} had stopped on Modal ({got.get('seconds')} s of checks)"}
    if times:
        out["app_stopped_at"] = max(times).strftime("%Y-%m-%dT%H:%M:%S%z")
    return out


def _main(argv: list[str]) -> None:
    if argv[0] == "keep":
        return _keeper(json.loads(argv[1]))
    ap = argparse.ArgumentParser(prog="python -m arc.remote_end")
    sub = ap.add_subparsers(dest="do", required=True)
    c = sub.add_parser("confirm", help="a person looked in Modal: nothing of this job is running")
    c.add_argument("record", type=Path)
    c.add_argument("--by", required=True, choices=ROLES, help="the role claimed; nothing checks it yet")
    c.add_argument("--why", required=True)
    a = ap.parse_args(argv)
    if not a.why.strip():
        ap.error("--why must say what was seen in Modal")
    try:
        confirm_from_here(a.record, a.by, a.why, sys.argv)
    except ValueError as e:
        ap.error(str(e))


if __name__ == "__main__":
    _main(sys.argv[1:])

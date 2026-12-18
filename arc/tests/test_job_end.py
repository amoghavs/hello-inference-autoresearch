"""A stopped job: its Modal app has ended before the GPU lease is released; and a job's time limit fits its loads."""
import contextlib
import fcntl
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from arc import ledger, remote_end
from arc import orchestrator as om
from arc.spec import Reliability, app_name

REPO = Path(__file__).resolve().parents[2]
APP = app_name("r", "agentx")
FAKE_MODAL = """#!{py}
import fcntl, json, sys
from pathlib import Path
f = Path({state!r})
lock = open(str(f) + ".lock", "a"); fcntl.flock(lock, fcntl.LOCK_EX)  # its read-and-write-back and a test's put, one at a time
s = json.loads(f.read_text()); s["calls"].append(sys.argv[1:])
out = ""
if sys.argv[1] == "container":
    print(s.get("containers_say") or json.dumps([{{"app_id": i, "container_id": "c"}} for i in s.get("containers", [])]))
    sys.exit(0)
elif sys.argv[2] == "stop":
    for a in s["apps"]:
        if a["app_id"] == sys.argv[-1] and not s.get("stop_ignored"):
            a["state"], a["tasks"] = "stopped", "0"
elif s.get("down", 0) > 0:
    s["down"] -= 1; g = f.with_name(f.name + '.new'); g.write_text(json.dumps(s)); g.replace(f); sys.exit(1)
else:
    out = json.dumps(s["apps"])
    if s.get("ends_after") is not None:
        s["ends_after"] -= 1
        if s["ends_after"] < 0:
            for a in s["apps"]:
                if a["description"] == {app!r}: a["state"], a["tasks"] = "stopped", "0"
            out = json.dumps(s["apps"])
g = f.with_name(f.name + '.new'); g.write_text(json.dumps(s)); g.replace(f); print(out)
"""


def _row(app_id, name, state="ephemeral", tasks="1"):
    return {"app_id": app_id, "description": name, "state": state, "tasks": tasks, "stopped_at": None}


@pytest.fixture
def modal(tmp_path, monkeypatch):
    state = tmp_path / "modal.json"
    exe = tmp_path / "modal"
    exe.write_text(FAKE_MODAL.format(py=sys.executable, state=str(state), app=APP))
    exe.chmod(0o755)
    monkeypatch.setattr(remote_end, "MODAL", str(exe))
    monkeypatch.setattr(remote_end, "POLL_S", 0.02)
    monkeypatch.setattr(remote_end, "STOP_AFTER_S", 0.2)
    monkeypatch.setattr(remote_end, "keep", lambda *a, **k: None)  # its own tests start it

    def put(**kw):
        # Under the stand-in's lock: it reads the state, adds its call and writes the state back, so a put between its
        # read and its write was lost (on a loaded machine, 2026-12-03: an app the test had stopped was listed running
        # again, and the confirm waiting on it never ended)
        with open(str(state) + ".lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            tmp = state.with_suffix(".tmp")  # whole at once: a reader outside the lock (modal.get) sees one or the other
            tmp.write_text(json.dumps({"calls": [], "apps": [_row("ap-1", APP), _row("ap-2", "arc-run-other-agentx")], **kw}))
            os.replace(tmp, state)
    put()
    return SimpleNamespace(put=put, get=lambda: json.loads(state.read_text()), exe=exe)


@pytest.fixture(autouse=True)
def _own_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)


def _at(home, name="result.apps.jsonl"):
    d = home / "runs" / "r" / "jobs" / "c"
    d.mkdir(parents=True, exist_ok=True)
    return d / name


def _say(rec):
    remote_end.confirm_from_here(rec, "lead", "looked", ["python", "-m", "arc.remote_end", "confirm"])


def _record(path, *events):
    """A launcher record: "started:ap-1" is an app that was created with that id."""
    for e in events:
        name, _, app_id = e.partition(":")
        if name == "operator_confirmed":
            _say(path)
            continue
        remote_end.note_event(path, name, **({"app_id": app_id} if app_id else {}))
    return path


@pytest.fixture
def rec1(tmp_path):
    return _record(_at(tmp_path), "starting", "started:ap-1")


def _stops(m):
    return [c[-1] for c in m.get()["calls"] if c[1] == "stop"]


def test_a_job_that_ends_by_itself_is_not_stopped(modal, rec1):
    modal.put(ends_after=1)
    assert remote_end.confirm(APP, rec1)["stopped_by_id"] == [] and _stops(modal) == []


def test_a_job_that_stays_up_is_stopped_by_its_own_id_only(modal, rec1):
    notes = []
    assert remote_end.confirm(APP, rec1, note=lambda w, t: notes.append(w))["stopped_by_id"] == ["ap-1"]
    assert set(_stops(modal)) == {"ap-1"} and any("still running on Modal" in n for n in notes)


def test_a_stopped_app_with_a_task_left_has_not_ended(modal):
    modal.put(apps=[_row("ap-1", APP, "stopped", "1")])
    assert remote_end.look(APP)["running"] == ["ap-1"]


@pytest.mark.parametrize("out", ["", "not json", "{}", "[]", "[1]", '[{"app_id": "x"}]'])
def test_an_answer_that_can_not_be_read_is_not_an_ended_job(modal, out):
    modal.exe.write_text(f"#!/bin/sh\necho '{out}'\n")
    assert remote_end.look(APP) is None


def test_modal_not_answering_is_waited_out(modal, rec1):
    modal.put(down=3, ends_after=0)
    assert remote_end.confirm(APP, rec1)["stopped_by_id"] == []


# ---- lane S 1: only the app this run started is stopped ------------------------------------------------------------
def test_what_a_job_prints_never_stops_another_app(modal, orch, monkeypatch):
    other = "ap-" + "X" * 22
    modal.put(apps=[_row("ap-1", APP), _row(other, "another-lane")])
    _job(orch, monkeypatch, _fake_job(f"print('see {other}'); print('ap-1')", "ap-1", rc=1))
    assert set(_stops(modal)) == {"ap-1"}


def test_an_id_in_the_record_is_stopped_only_under_the_jobs_own_name_and_held_for(modal, tmp_path):
    rec = _record(_at(tmp_path), "starting", "started:ap-2")  # ap-2 runs under another run's name
    modal.put(apps=[_row("ap-1", APP, "stopped", "0"), _row("ap-2", "arc-run-other-agentx")])
    t, _ = _confirming(APP, rec)
    time.sleep(0.9)
    assert t.is_alive() and _stops(modal) == []
    modal.put(apps=[_row("ap-1", APP, "stopped", "0"), _row("ap-2", "arc-run-other-agentx", "stopped", "0")])
    t.join(CEILING_S)
    assert not t.is_alive() and _stops(modal) == []


# ---- an app Modal does not list, a container left over, one look (lanes M, C and I-b's guards) ----------------------
@pytest.mark.parametrize("events", [("starting", "started:ap-1"), ("starting", "started:ap-1", "closed"),
                                    ("spawning", "spawned", "starting", "started:ap-1", "closed")])
def test_a_started_app_that_modal_does_not_list_is_not_ended(modal, tmp_path, events):
    rec = _record(_at(tmp_path), *events)
    modal.put(apps=[_row("ap-2", "other")])
    notes = []
    t, got = _confirming(APP, rec, note=lambda w, s: notes.append(w))
    assert _until(lambda: notes)
    assert "Modal does not list ap-1, which is not the same as ended" in notes[0] and "confirm" in notes[0]
    time.sleep(1.0)
    assert t.is_alive(), "an app that Modal does not list was called ended"
    modal.put(apps=[_row("ap-1", APP)])  # now it is listed, and running
    assert _until(lambda: "ap-1" in _stops(modal))
    t.join(CEILING_S)
    assert not t.is_alive() and got["end"]["modal_gone"] is True


def test_a_person_may_confirm_an_unlisted_app_and_nothing_then_says_modal_did(modal, orch, monkeypatch):
    from arc import runs
    monkeypatch.setattr(om, "ALERT_AFTER_S", 0)
    modal.put(apps=[_row("ap-2", "other")])
    rec = orch.dir / "jobs" / "calibration" / "result.apps.jsonl"
    _when(lambda: [a for a in runs.alerts("r") if not a["confirmation"]], lambda: _say(rec))  # once the job is held
    _job(orch, monkeypatch, _fake_job("", "ap-1", rc=1))
    assert not [r for r in ledger.read("r", "jobs") if r["kind"] == "job_end_confirmed"]
    end, = [r for r in ledger.read("r", "jobs") if r["kind"] == "job_end_not_confirmed"]
    assert end["modal_gone"] is False and "not confirmed: Modal does not list the job" in end["summary"]
    assert "confirmed from this computer" in end["summary"] and "stopped" not in end["summary"]
    stuck, = [a for a in runs.alerts("r") if not a["confirmation"]]
    assert stuck["resolved"] is False and orch.held == ["held", "released"]


def test_a_persons_word_does_not_cover_an_app_started_after_it(modal, tmp_path):
    rec = _record(_at(tmp_path), "starting", "started:ap-1", "operator_confirmed", "starting", "started:ap-7")
    assert remote_end.read_record(rec)["covered"] == {"ap-1"}
    modal.put(apps=[_row("ap-2", "other")])
    t, _ = _confirming(APP, rec)
    time.sleep(0.8)
    assert t.is_alive()
    _say(rec)
    t.join(CEILING_S)
    assert not t.is_alive()


@pytest.mark.parametrize("listed_as", ["stopped", "not listed"])
def test_a_container_left_running_is_not_an_ended_job(modal, rec1, listed_as):
    apps = [_row("ap-1", APP, "stopped", "0")] if listed_as == "stopped" else [_row("ap-2", "other")]
    modal.put(apps=apps, containers=["ap-1", "ap-9"])
    t, _ = _confirming(APP, rec1)
    time.sleep(0.8)
    assert t.is_alive()
    modal.put(apps=[_row("ap-1", APP, "stopped", "0")], containers=["ap-9"])  # ap-9 is another job's
    t.join(CEILING_S)
    assert not t.is_alive()


@pytest.mark.parametrize("say", ["not json", "{}", "[1]", '[{"id": "x"}]'])
def test_a_container_list_that_can_not_be_read_is_not_an_answer(modal, say):
    modal.put(apps=[_row("ap-1", APP, "stopped", "0")], containers_say=say)
    assert remote_end.look(APP, {"ap-1"}) is None


def test_a_job_that_can_not_be_confirmed_has_an_alert_that_nothing_resolves(modal, orch, monkeypatch):
    from arc import runs
    monkeypatch.setattr(om, "ALERT_AFTER_S", 0)
    monkeypatch.setattr(remote_end, "UNCONFIRMED_AFTER_S", 0.5)
    monkeypatch.setattr(remote_end, "NOTE_S", 0.2)
    modal.put(apps=[_row("ap-2", "other")])  # it runs, and Modal does not list it
    _when(lambda: [a for a in runs.alerts("r") if a["title"] == remote_end.UNCONFIRMED_TITLE],  # later it is listed,
          lambda: modal.put(apps=[_row("ap-1", APP, "stopped", "0")]))                         # stopped
    _job(orch, monkeypatch, _fake_job("", "ap-1", rc=1))
    got = runs.alerts("r")
    never, = [a for a in got if a["title"] == remote_end.UNCONFIRMED_TITLE]
    usual, = [a for a in got if a["title"] == remote_end.JOB_ALERT_TITLE]
    assert usual["resolved"] is True and never["resolved"] is False and never["type"] == "job"
    assert "not confirmed after" in never["summary"] and [x["trusted"] for x in never["resolutions"]]
    assert orch.held == ["held", "released"]


def test_before_the_stated_time_there_is_no_such_alert(modal, orch, monkeypatch):
    from arc import runs
    monkeypatch.setattr(om, "ALERT_AFTER_S", 0)
    _job(orch, monkeypatch, _fake_job("", "ap-1", rc=1))
    assert not [a for a in runs.alerts("r") if a["title"] == remote_end.UNCONFIRMED_TITLE]
    assert remote_end.UNCONFIRMED_AFTER_S == 600 and remote_end.STOP_AFTER_S is not None


def test_it_takes_two_clear_looks_in_a_row(rec1, monkeypatch):
    clear = {"saw": [], "running": [], "named": set(), "missing": []}
    busy = {"saw": [], "running": ["ap-1"], "named": {"ap-1"}, "missing": []}
    looks = iter([clear, busy, clear, None, clear, clear])
    asked = []
    monkeypatch.setattr(remote_end, "POLL_S", 0.01)
    monkeypatch.setattr(remote_end, "look", lambda app, ids, **kw: (asked.append(1), next(looks))[1])
    t, got = _confirming(APP, rec1)  # a confirm that never returns fails here, never hangs the suite
    t.join(CEILING_S)
    assert not t.is_alive() and len(asked) == 6


def test_an_error_between_two_looks_starts_the_count_again(rec1, monkeypatch):
    clear = {"saw": [], "running": [], "named": set(), "missing": []}
    steps = iter([clear, RuntimeError("x"), clear, clear])
    asked = []

    def look(app, ids, **kw):
        asked.append(1)
        x = next(steps)
        if isinstance(x, Exception):
            raise x
        return x
    monkeypatch.setattr(remote_end, "POLL_S", 0.01)
    monkeypatch.setattr(remote_end, "look", look)
    remote_end.confirm(APP, rec1)
    assert len(asked) == 4


def test_an_app_of_the_name_with_no_record_is_waited_for_and_not_stopped(modal, tmp_path):
    notes = []
    modal.put(ends_after=20)
    assert remote_end.confirm(APP, tmp_path / "none.jsonl", note=lambda w, t: notes.append(w))["stopped_by_id"] == []
    assert _stops(modal) == [] and any("no record" in n for n in notes)


# ---- lane S 2: a note that can't be written ------------------------------------------------------------------------
@pytest.mark.parametrize("bad", ["job_end_waiting", "job_alert", "phase_waiting", "job_end_confirmed", "all"])
def test_a_note_that_can_not_be_written_keeps_the_gpu_and_the_run_listening(modal, orch, monkeypatch, bad):
    real = orch.rec

    def rec(stream, kind, **kw):
        if kind == bad or (bad == "all" and kind not in ("job_start", "phase_running", "job_done")):
            raise OSError("disk full")
        return real(stream, kind, **kw)
    orch.rec = rec
    monkeypatch.setattr(om, "ALERT_AFTER_S", 0)
    _watch_release(orch, monkeypatch)
    _job(orch, monkeypatch, _fake_job("", "ap-1", rc=1))
    assert orch.held == ["held", "released"] and "ap-1" in _stops(modal)
    assert orch.confirming is False  # a later stop is heard


@pytest.mark.parametrize("bad", ["job_end_waiting", "phase_waiting", "job_alert"])
def test_one_note_that_can_not_be_written_does_not_hide_the_others(modal, orch, monkeypatch, bad):
    real = orch.rec

    def rec(stream, kind, **kw):
        if kind == bad:
            raise OSError("disk full")
        return real(stream, kind, **kw)
    orch.rec = rec
    monkeypatch.setattr(om, "ALERT_AFTER_S", 0)
    _job(orch, monkeypatch, _fake_job("", "ap-1", rc=1))
    got = {r["kind"] for st in ("jobs", "phases", "alerts") for r in ledger.read("r", st)}
    assert {"job_end_waiting", "phase_waiting", "job_alert"} - {bad} <= got and bad not in got


@pytest.mark.parametrize("bad", [None, "job_end_confirmed"])
def test_after_a_restarts_check_the_run_listens_to_stops(modal, orch, bad):
    real = orch.rec

    def rec(stream, kind, **kw):
        if kind == bad:
            raise OSError("disk full")
        return real(stream, kind, **kw)
    orch.rec("jobs", "job_start", job="agentx", tag="calibration", gpu=True, app=APP)
    (orch.dir / "jobs" / "calibration").mkdir(parents=True)
    _record(orch.dir / "jobs" / "calibration" / "result.apps.jsonl", "starting", "started:ap-1")
    orch.rec, orch.read = rec, lambda st: ledger.read("r", st)
    orch.look_for_jobs()
    assert orch.confirming is False and "ap-1" in _stops(modal)


def test_whatever_a_note_or_a_tick_raises_the_wait_goes_on(modal, rec1):
    def boom(*_):
        raise OSError("disk full")
    assert remote_end.confirm(APP, rec1, note=boom, tick=boom)["stopped_by_id"] == ["ap-1"]


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_no_ctrl_c_is_lost_wherever_in_the_wait_it_lands(modal, rec1, monkeypatch, n):
    """Pressed during the pause after a failed note: that pause used to swallow it."""
    left = iter([KeyboardInterrupt] * n)
    real = time.sleep

    def nap(s):
        e = next(left, None)
        if e:
            raise e
        real(min(s, 0.05))
    monkeypatch.setattr(remote_end.time, "sleep", nap)

    def boom(*_):
        raise OSError("disk full")
    with pytest.raises(KeyboardInterrupt) as got:
        remote_end.confirm(APP, rec1, note=boom, tick=boom)
    assert got.value.job_end["stopped_by_id"] == ["ap-1"]


@pytest.mark.parametrize("n", [1, 2, 5])
def test_ctrl_c_during_the_wait_comes_after_it(modal, rec1, n):
    left = iter([KeyboardInterrupt] * n)

    def tick():
        e = next(left, None)
        if e:
            raise e
    with pytest.raises(KeyboardInterrupt) as got:
        remote_end.confirm(APP, rec1, tick=tick)
    assert got.value.job_end["stopped_by_id"] == ["ap-1"] and remote_end.look(APP)["running"] == []


# ---- lane S 3: not listed yet is not ended -------------------------------------------------------------------------
_THREADS: list[threading.Thread] = []


def _confirming(app, rec, **kw):
    """confirm() on a thread, so a test can look at it while it waits."""
    got = {}

    def go():
        got["end"] = remote_end.confirm(app, rec, **kw)
    t = threading.Thread(target=go, daemon=True)
    t.start()
    _THREADS.append(t)
    return t, got


@pytest.fixture(autouse=True)
def _no_wait_left_running():
    """Every test ends the waits it starts. One left running calls whichever stand-in Modal the next tests set
    (remote_end.MODAL is global), so it is reported here, in the test that left it, and never in a later one."""
    _THREADS.clear()
    yield
    left = [t for t in _THREADS if t.is_alive()]
    _THREADS.clear()
    assert not left, f"{len(left)} confirm wait(s) of this test still running: later tests would see their Modal calls"


@pytest.mark.parametrize("appears_after", [0.3, 2.5])
def test_an_app_that_appears_late_is_waited_for_however_late(modal, tmp_path, appears_after):
    rec = _record(_at(tmp_path), "spawning", "spawned", "starting")  # cut off while creating its app
    modal.put(apps=[_row("ap-2", "other")])
    t, _ = _confirming(APP, rec)
    time.sleep(appears_after)
    assert t.is_alive(), "called ended before its app could appear"
    modal.put()  # it appears
    time.sleep(0.5)
    assert t.is_alive() and _stops(modal) == []  # it has no recorded id, so it is not stopped from here
    modal.put(apps=[_row("ap-1", APP, "stopped", "0"), _row("ap-2", "other")])
    time.sleep(0.5)
    assert t.is_alive(), "one app's end does not show how the cut-off launch ended"
    _say(rec)
    t.join(CEILING_S)
    assert not t.is_alive()


def test_a_cut_off_launch_is_held_until_a_person_confirms_and_they_are_told_how(modal, tmp_path):
    d = tmp_path / "runs" / "r" / "jobs" / "calibration"
    d.mkdir(parents=True)
    rec = _record(d / "result.apps.jsonl", "spawning")
    modal.put(apps=[_row("ap-2", "other")])
    notes = []
    t, got = _confirming(APP, rec, note=lambda w, s: notes.append(w))
    assert _until(lambda: notes) and f"arc.remote_end confirm {rec} --by NAME --why TEXT" in notes[0]
    time.sleep(1.0)
    assert t.is_alive()
    out = _cli(tmp_path, rec, "--by", "lead", "--why", "looked")
    t.join(CEILING_S)
    assert out.returncode == 0 and not t.is_alive() and got["end"]["stopped_by_id"] == []


def _cli(home, rec, *args):
    return subprocess.run([sys.executable, "-m", "arc.remote_end", "confirm", str(rec), *args], cwd=REPO,
                          env={**os.environ, "ARC_HOME": str(home)}, capture_output=True, text=True)


def test_each_confirmation_is_recorded_and_the_owner_is_alerted(tmp_path, monkeypatch):
    from arc import runs
    d = tmp_path / "runs" / "r" / "jobs" / "calibration"
    d.mkdir(parents=True)
    rec = _record(d / "result.apps.jsonl", "starting")
    for who in ("lead", "owner"):
        assert _cli(tmp_path, rec, "--by", who, "--why", "looked in Modal").returncode == 0
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    events = [json.loads(x) for x in rec.read_text().splitlines()][1:]
    assert [e["by"] for e in events] == ["lead", "owner"]
    for e in events:
        assert e["how"] == "confirmed from this computer" and "confirm" in e["command"] and str(rec) in e["command"]
        assert e["at"][:4].isdigit() and e["parent_pid"] == os.getpid() and "pytest" in e["parent"]
    ledger.append("r", "control", {"kind": "job_alert_resolved", "app": APP, "summary": "x"})  # hides neither of them
    alerts = runs.alerts("r")
    assert len(alerts) == 2 and all(a["type"] == "job" and a["resolved"] is False for a in alerts)
    assert [(a["confirmation"], a["said_by"], a["reason"], a["confirmed_from"], a["nothing_checks_who"], a["job_id"])
            for a in alerts] == [(True, w, "looked in Modal", "this computer", True, "r/calibration") for w in ("lead", "owner")]
    assert all(a["time"][:4].isdigit() and a["confirmation_id"] == a["id"] for a in alerts)
    assert all(a["title"] == "Confirmed from this computer" for a in alerts)
    assert "confirmed from this computer, claimed: lead (not verified)" in alerts[0]["summary"]
    assert "claimed: owner (not verified)" in alerts[1]["summary"] and "the owner confirmed" not in json.dumps(alerts)
    assert "Parent process" in alerts[0]["summary"] and all(v["ok"] for v in ledger.verify("r").values())


def _rows(home):
    return (home / "runs" / "r" / "ledger" / "control.jsonl")


@pytest.mark.parametrize("how", ["no alert", "made-up alert", "another kind of alert", "another record's alert", "used twice",
                                 "edited alert", "alert cut off", "unreadable ledger", "alert is a number",
                                 "old alert, newer launch", "record changed before it", "real"])
def test_a_confirmation_counts_once_and_only_with_its_own_alert(tmp_path, how):
    rec, other = _at(tmp_path), _at(tmp_path, "other.apps.jsonl")
    _record(rec, "starting")
    if how == "no alert":
        remote_end.note_event(rec, "operator_confirmed", by="x", why="y")
    elif how in ("made-up alert", "alert is a number"):
        remote_end.note_event(rec, "operator_confirmed", alert="0" * 64 if how == "made-up alert" else 7)
    elif how == "another kind of alert":
        sha = ledger.append("r", "control", {"kind": "job_alert", "record": str(rec.resolve()),
                                             "covers": remote_end._hash(rec.read_bytes()), **remote_end.alert(
                                                 APP, "x", remote_end.CONFIRMED_TITLE)})
        remote_end.note_event(rec, "operator_confirmed", alert=sha)
    else:
        _say(other if how == "another record's alert" else rec)
        if how == "another record's alert":
            rec.write_text(rec.read_text() + other.read_text())
        elif how == "used twice":  # the same line again, after a later launch
            line = rec.read_text().splitlines()[-1]
            remote_end.note_event(rec, "starting")
            rec.write_text(rec.read_text() + line + "\n")
        elif how in ("old alert, newer launch", "record changed before it"):
            line = rec.read_text().splitlines()[-1]  # its alert was written; the line itself was not, until now
            first = "" if how == "record changed before it" else rec.read_text().splitlines()[0] + "\n"
            rec.write_text(first)
            remote_end.note_event(rec, "starting")
            rec.write_text(rec.read_text() + line + "\n")
        elif how == "edited alert":
            _rows(tmp_path).write_text(_rows(tmp_path).read_text().replace("not verified", "verified"))
        elif how == "alert cut off":
            _rows(tmp_path).write_text("")
        elif how == "unreadable ledger":
            _rows(tmp_path).write_bytes(b"\xff\xfe")
    assert remote_end.read_record(rec)["open"] is (how != "real")


def test_a_confirmation_the_owner_can_not_be_told_of_is_refused(tmp_path):
    d = tmp_path / "runs" / "r" / "jobs" / "calibration"
    d.mkdir(parents=True)
    rec = _record(d / "result.apps.jsonl", "starting")
    (tmp_path / "runs" / "r" / "ledger").write_text("not a folder")
    assert _cli(tmp_path, rec, "--by", "lead", "--why", "looked").returncode != 0
    assert remote_end.read_record(rec)["open"] is True


@pytest.mark.parametrize("where", ["x.apps.jsonl", "runs/r/x.apps.jsonl", "runs/r/ledger/x.apps.jsonl", "runs/r/jobs/c/x.jsonl",
                                   "runs/r/jobs/c/../../../../x.apps.jsonl", "runs/absent/jobs/c/x.apps.jsonl"])
def test_only_a_jobs_own_record_can_be_confirmed(tmp_path, where):
    for d in ("runs/r/ledger", "runs/r/jobs/c"):
        (tmp_path / d).mkdir(parents=True, exist_ok=True)
    out = _cli(tmp_path, tmp_path / where, "--by", "lead", "--why", "looked")
    assert out.returncode != 0 and not (tmp_path / where).exists() and not list((tmp_path / "runs/r/ledger").iterdir())


def test_a_persons_word_does_not_end_an_app_modal_still_lists(modal, tmp_path):
    rec = _record(_at(tmp_path), "starting")
    _say(rec)
    t, _ = _confirming(APP, rec)  # ap-1, of this name, is still up
    time.sleep(0.8)
    assert t.is_alive()
    modal.put(apps=[_row("ap-2", "other")])
    t.join(CEILING_S)
    assert not t.is_alive()


@pytest.mark.parametrize("args", [["--by", "lead"], ["--why", "x"], ["--by", " ", "--why", "x"], ["--by", "lead", "--why", ""],
                                  ["--by", "other", "--why", "x"], ["--by", "Owner", "--why", "x"],
                                  ["--by", "lead ", "--why", "x"]])
def test_a_confirmation_must_say_who_and_why(tmp_path, args):
    d = tmp_path / "runs" / "r" / "jobs" / "c"
    d.mkdir(parents=True)
    assert _cli(tmp_path, d / "result.apps.jsonl", *args).returncode != 0
    assert not (d / "result.apps.jsonl").exists() and not (tmp_path / "runs" / "r" / "ledger").exists()


def test_a_job_from_before_records_is_held_until_a_person_confirms(modal, tmp_path):
    rec = _at(tmp_path)
    modal.put(apps=[_row("ap-2", "other")])
    t, _ = _confirming(APP, rec, unknown=True)
    time.sleep(0.6)
    assert t.is_alive()
    _say(rec)
    t.join(CEILING_S)
    assert not t.is_alive()


@pytest.mark.parametrize("events,open_", [((), False), (("spawning",), True), (("spawning", "spawned"), False),
                                          (("spawning", "spawn_failed"), False), (("spawning", "starting", "spawned"), True),
                                          (("spawning", "starting", "started:ap-1", "spawned"), False),
                                          (("starting", "operator_confirmed"), False), (("starting",), True),
                                          (("starting", "operator_confirmed", "starting"), True),
                                          (("operator_confirmed", "spawning"), True), (("operator_confirmed", "starting"), True),
                                          (("starting", "operator_confirmed", "starting", "started:ap-1"), False), (("starting", "started:ap-1"), False),
                                          (("starting", "start_failed"), False), (("starting", "start_failed", "starting"), True),
                                          (("starting", "started:ap-1", "closed"), False)])
def test_what_the_record_says_may_still_appear(tmp_path, events, open_):
    assert remote_end.read_record(_record(_at(tmp_path), *events))["open"] is open_


def test_an_unreadable_record_is_not_an_ended_job(tmp_path):
    p = _record(_at(tmp_path), "starting", "started:ap-1")
    with open(p, "a") as fh:
        fh.write("not json\n")
    assert remote_end.read_record(p)["open"] and remote_end.read_record(None)["open"]


def test_a_job_whose_local_process_is_alive_has_not_ended(modal, tmp_path):
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    rec = _at(tmp_path)
    remote_end.note_event(rec, "spawned", pid=p.pid, born=remote_end.born(p.pid))
    modal.put(apps=[_row("ap-2", "other")])
    threading.Timer(0.6, p.kill).start()
    t = time.time()
    remote_end.confirm(APP, rec)
    assert time.time() - t >= 0.5
    p.wait()


@pytest.mark.parametrize("how", ["works", "fails to start", "interrupted"])
def test_the_job_records_its_app_around_app_run(tmp_path, how):
    class App:
        @contextlib.contextmanager
        def run(self):
            if how == "fails to start":
                raise RuntimeError("no image")
            try:
                yield SimpleNamespace(app_id="ap-1")
            except KeyboardInterrupt:  # as Modal's does: it closes the app and swallows it
                return
    rec = _at(tmp_path)
    with contextlib.suppress(RuntimeError):
        with remote_end.recorded(App(), rec):
            assert remote_end.read_record(rec)["ids"] == {"ap-1"}
            if how == "interrupted":
                raise KeyboardInterrupt
    got = [json.loads(x)["event"] for x in rec.read_text().splitlines()]
    assert got == (["starting", "start_failed"] if how == "fails to start" else ["starting", "started", "closed"])


@pytest.fixture
def orch(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    real = time.sleep
    monkeypatch.setattr(om.time, "sleep", lambda s: real(min(s, 0.05)))
    o = object.__new__(om.Orchestrator)
    o.rid, o.dir, o.dry, o.job_proc, o.confirming, o.current = "r", tmp_path / "runs" / "r", False, None, False, "calibration"
    o.term_pending = False
    o._tls, o._job_lock, o._active_procs = threading.local(), threading.Lock(), set()
    o._holding_jobs = o._confirming_jobs = 0
    o.dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(om, "ROOT", tmp_path)
    o.spec = SimpleNamespace(model="m/M", budget_usd=100.0, workload=SimpleNamespace(kind="agentx", conc=[2, 4], duration=1200, mode="fast"),
                             hardware=SimpleNamespace(gpu="H200", count=1), model_dump=lambda: {}, stage="full",
                             reliability=Reliability(infra_retries=0))  # one job's end is the subject here; the retry
    # of a failed job has its own tests (test_reliability.py, which turns it on)
    o.price_h, o.deadline, o.spent = 4.54, time.time() + 1e6, lambda: 0.0
    o.log, o.serve_jobs, o.check, o.ref_params = (lambda *_: None), (lambda: None), (lambda *_: None), (lambda n, p: p)
    o.lane_priority, o.stop_requested, o.waiting = (lambda: False), (lambda: False), (lambda st: None)
    o.rec = lambda stream, kind, **kw: ledger.append("r", stream, {"kind": kind, **kw})
    monkeypatch.setattr(om, "should_yield", lambda *a, **k: None)
    held = []

    @contextlib.contextmanager
    def lease(*a, **k):
        held.append("held")
        try:
            yield "id"
        finally:
            held.append("released")
    monkeypatch.setattr(om, "low_priority_lease", lease)
    o.held = held
    return o


def _fake_job(code, app_id, rc=0):
    """A stand-in for infra.launcher.job: it records the app it "created" where the real one does, then runs `code`."""
    return (f"import sys, time; sys.path.insert(0, {str(REPO)!r})\nfrom pathlib import Path\nfrom arc import remote_end\n"
            "rec = Path(sys.argv[1]).with_suffix('.apps.jsonl')\n"
            f"remote_end.note_event(rec, 'starting'); remote_end.note_event(rec, 'started', app_id={app_id!r})\n"
            f"{code}\nsys.exit({rc})\n")


def _job(o, monkeypatch, code, name="agentx", params=None, tag="calibration"):
    monkeypatch.setattr(om, "PY", sys.executable)
    real = subprocess.Popen

    def popen(argv, **k):
        if "infra.launcher.job" not in argv:
            return real(argv, **k)
        out = argv[argv.index("--out") + 1]
        p = real([sys.executable, "-c", code, out], **k)
        rec = remote_end.record_of(out)  # the app exists before anything can stop the job
        _until(lambda: remote_end.read_record(rec)["ids"] or p.poll() is not None)
        return p
    monkeypatch.setattr(om.subprocess, "Popen", popen)
    try:
        return o.job(name, params or {"conc": [2, 4], "duration_s": 1200}, tag)
    finally:
        monkeypatch.setattr(om.subprocess, "Popen", real)


# A wait for something that is meant to happen (a record written, a stop sent, a thread ended) watches for that event
# itself and fails only after CEILING_S: a loaded machine (a strict suite on shared CPUs) only makes it slower, never
# fails it. A window in which something must NOT happen is a short sleep that starts once the code has shown where it
# is (its note, its record), so it only ever weakens under load, never fails a correct job.
CEILING_S = 300


def _until(cond, s=CEILING_S):
    end = time.time() + s
    while time.time() < end and not cond():
        time.sleep(0.05)
    return cond()


def _when(cond, action) -> threading.Thread:
    """`action()` once `cond()` holds, on a thread (CEILING_S at most): an event, never a fixed time, starts it."""
    def go():
        if _until(cond):
            action()
    t = threading.Thread(target=go, daemon=True)
    t.start()
    return t


def _watch_release(o, monkeypatch):
    real = remote_end.look

    def look(app, ids=frozenset(), **kw):
        assert o.held[-1] == "held", "the lease was released before Modal said the job ended"
        return real(app, ids)
    monkeypatch.setattr(remote_end, "look", look)


@pytest.mark.parametrize("why", ["stop", "budget", "timeline", "yield"])
def test_the_lease_is_held_until_the_remote_job_that_outlived_its_process_has_ended(modal, orch, monkeypatch, why):
    """The local process dies at once and its app stays up on Modal until it is stopped by id."""
    _watch_release(orch, monkeypatch)
    if why == "stop":
        orch.stop_requested = lambda: True
    elif why == "budget":
        orch.spent = iter([0.0, 0.0] + [1e9] * 99).__next__
    elif why == "timeline":
        orch.must_fit, orch.deadline = (lambda *a: None), time.time() - 1
    else:
        yields = iter([{"label": "lane_a-x", "gpus": 1}])
        monkeypatch.setattr(om, "should_yield", lambda *a, **k: next(yields, None))
        orch.poll = 0.01
    if why == "yield":  # it runs again after the yield: the second process ends by itself
        assert _job(orch, monkeypatch, _fake_job("time.sleep(1)", "ap-1"))
        assert orch.held == ["held", "released"] * 2
    else:
        with pytest.raises(om.Halt):
            _job(orch, monkeypatch, _fake_job("time.sleep(60)", "ap-1"))
        assert orch.held == ["held", "released"]
    assert "ap-1" in _stops(modal) and "ap-2" not in _stops(modal)
    assert {"job_end_confirmed", "job_end_waiting"} <= {r["kind"] for r in ledger.read("r", "jobs")}


def test_a_job_whose_scored_part_has_started_is_never_preempted(modal, orch, monkeypatch):
    """The lead, 2026-12-03 14:46: a side probe must never restart an app measurement. A lane keeps asking for the GPU
    the whole time; once the job's log shows its scored part (here the reference's server is up for its load), it runs
    to its end. Before that it would yield (the test above)."""
    _watch_release(orch, monkeypatch)
    monkeypatch.setattr(om, "should_yield", lambda *a, **k: {"label": "lane-profile-probe", "gpus": 1})
    _job(orch, monkeypatch, _fake_job("print('[agentx] vllm ready in 3 s', flush=True); time.sleep(18)", "ap-1"))
    kinds = [r["kind"] for r in ledger.read("r", "jobs")]
    assert "job_yielded" not in kinds and orch.held == ["held", "released"], kinds
    assert not any("yielded" in str(r.get("summary")) for r in ledger.read("r", "phases"))


@pytest.mark.parametrize("line,scored", [("[resin] worker: capturing at 34 s", False), ("[resin] worker: loading at 4 s", False),
                                         ("[resin] worker: fidelity at 54 s", True), ("[resin] worker: serving at 148 s", True),
                                         ("[resin] copy 1: accuracy at 70 s", True), ("[agentx] vllm ready in 175 s", True),
                                         ("[reference] vllm ready in 90 s", True)])
def test_the_scored_part_is_read_from_the_jobs_own_log(tmp_path, line, scored):
    log = tmp_path / "job.log"
    log.write_text("starting\n" + line + "\n")
    assert om.Orchestrator.scored_started(log) is scored
    assert om.Orchestrator.scored_started(tmp_path / "missing.log") is False


def test_launcher_runs_start_at_lane_priority_unless_they_ask_for_low():
    from arc.spec import RunSpec
    assert RunSpec.model_validate({"model": "openai/gpt-oss-20b"}).priority == "lane"
    assert RunSpec.model_validate({"model": "openai/gpt-oss-20b", "priority": "low"}).priority == "low"
    import inspect

    from arc import api_v1, launcher
    for fn in (launcher.launch, api_v1.create):  # both ways to launch a run
        assert "runs.set_priority(rid, spec.priority" in inspect.getsource(fn)


@pytest.mark.parametrize("rc", [0, 1])
def test_however_a_job_ends_modal_is_asked_before_the_lease_is_released(modal, orch, monkeypatch, rc):
    _watch_release(orch, monkeypatch)
    _job(orch, monkeypatch, _fake_job("", "ap-1", rc=rc))
    assert "ap-1" in _stops(modal) and orch.held == ["held", "released"]
    assert [r["kind"] for r in ledger.read("r", "jobs")][-2:] == ["job_end_confirmed", "job_done"]


def test_a_normal_end_waits_for_an_app_that_closes_a_little_later(modal, orch, monkeypatch):
    monkeypatch.setattr(remote_end, "STOP_AFTER_S", 5)
    modal.put(ends_after=6)
    _watch_release(orch, monkeypatch)
    _job(orch, monkeypatch, _fake_job("", "ap-1"))
    assert _stops(modal) == [] and orch.held == ["held", "released"]


def test_what_was_seen_is_recorded_twice_with_its_time(modal, orch, monkeypatch):
    _job(orch, monkeypatch, _fake_job("", "ap-1"))
    end, = [r for r in ledger.read("r", "jobs") if r["kind"] == "job_end_confirmed"]
    assert len(end["looks"]) == remote_end.LOOKS == 2
    for x in end["looks"]:
        assert x["at"][:4].isdigit() and x["not_listed"] == []
        assert x["apps"] == [{"app_id": "ap-1", "state": "stopped", "tasks": 0, "containers": 0}]


def test_a_restart_after_the_app_dropped_off_the_list_needs_the_record_and_not_its_absence(modal, orch):
    orch.rec("jobs", "job_start", job="agentx", tag="calibration", gpu=True, app=APP)
    _record(orch.dir / "jobs" / "calibration" / "result.apps.jsonl", "starting", "started:ap-1") if (
        orch.dir / "jobs" / "calibration").mkdir(parents=True) is None else None
    modal.put(apps=[_row("ap-2", "other")])  # long stopped: Modal no longer lists it
    orch.read = lambda st: ledger.read("r", st)
    t = threading.Thread(target=orch.look_for_jobs, daemon=True)
    t.start()
    time.sleep(0.8)
    assert t.is_alive(), "absence was taken as proof"
    orch.rec("jobs", "job_end_confirmed", app=APP, modal_gone=True)  # recorded when it was seen: nothing to wait for
    done = threading.Thread(target=orch.look_for_jobs, daemon=True)
    done.start()
    done.join(CEILING_S)
    assert not done.is_alive()
    _say(orch.dir / "jobs" / "calibration" / "result.apps.jsonl")
    t.join(CEILING_S)
    assert not t.is_alive()


def test_a_confirmed_app_whose_container_still_runs_is_held_for(modal, tmp_path):
    rec = _record(_at(tmp_path), "starting", "started:ap-1")
    _say(rec)
    modal.put(apps=[_row("ap-2", "other")], containers=["ap-1"])  # not listed, confirmed, and a container of it runs
    t, _ = _confirming(APP, rec)
    time.sleep(0.8)
    assert t.is_alive()
    modal.put(apps=[_row("ap-2", "other")])
    t.join(CEILING_S)
    assert not t.is_alive()


def test_an_exception_in_the_watch_loop_still_confirms_before_release(modal, orch, monkeypatch):
    calls = []

    def boom():
        calls.append(1)
        if len(calls) == 20:  # let the job record its app first
            raise SystemExit(143)
    orch.serve_jobs = boom
    _watch_release(orch, monkeypatch)
    with pytest.raises(SystemExit):
        _job(orch, monkeypatch, _fake_job("time.sleep(3)", "ap-1"))
    assert "ap-1" in _stops(modal) and orch.held == ["held", "released"]


def test_an_earlier_attempts_record_is_kept_aside(modal, orch, monkeypatch):
    modal.put(apps=[_row("ap-1", APP, "stopped", "0"), _row("ap-7", APP, "stopped", "0")])
    _job(orch, monkeypatch, _fake_job("", "ap-1"))
    _job(orch, monkeypatch, _fake_job("", "ap-7"))
    rec = orch.dir / "jobs" / "calibration" / "result.apps.jsonl"
    assert remote_end.read_record(rec)["ids"] == {"ap-7"}
    assert remote_end.read_record(rec.with_name(rec.name + ".attempt-1"))["ids"] == {"ap-1"}


def test_the_runs_other_jobs_are_looked_after_during_the_wait(modal, orch, monkeypatch):
    seen = []
    orch.serve_jobs = lambda: seen.append(orch.confirming)
    _job(orch, monkeypatch, _fake_job("", "ap-1", rc=1))
    assert True in seen


def test_sigterm_during_the_wait_is_obeyed_after_it(modal, orch, monkeypatch):
    def tick():
        orch.term_pending = True  # what main()'s handler does while `confirming`
    orch.serve_jobs = tick
    with pytest.raises(SystemExit) as e:
        _job(orch, monkeypatch, _fake_job("", "ap-1", rc=1))
    assert e.value.code == 143 and orch.held == ["held", "released"] and "ap-1" in _stops(modal)


# ---- lane S 4: an orchestrator killed outright ---------------------------------------------------------------------
OWNER = """
import os, sys, time
sys.path.insert(0, {repo!r})
from pathlib import Path
from arc import gpu_lease, ledger, remote_end
ledger.ROOT = Path({root!r}); gpu_lease.LOG = Path({log!r}); gpu_lease.OPERATOR = Path({root!r}) / "none.json"
remote_end.MODAL, remote_end.POLL_S, remote_end.STOP_AFTER_S = {modal!r}, 0.05, 0.3
rec = Path({rec!r})
with gpu_lease.gpu_lease(1, "run-r-calibration") as lease:
    remote_end.keep(lease, 1, "run-r-calibration", {app!r}, rec, "r")
    remote_end.note_event(rec, "spawning")
    if {recorded!r}:
        remote_end.note_event(rec, "spawned", pid=1, born="x")
        remote_end.note_event(rec, "starting"); remote_end.note_event(rec, "started", app_id="ap-1")
    print("up", flush=True)
    time.sleep({sleep!r})
"""


def _owner(tmp_path, modal, sleep=60, recorded=True):
    log = tmp_path / "leases.jsonl"
    code = OWNER.format(repo=str(REPO), root=str(tmp_path), log=str(log), modal=str(modal.exe), app=APP,
                        rec=str(_at(tmp_path)), sleep=sleep, recorded=recorded)
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "up"
    return p, log


def _held(log, monkeypatch):
    from arc import gpu_lease
    monkeypatch.setattr(gpu_lease, "LOG", log)
    return gpu_lease.in_use()


@pytest.mark.parametrize("recorded", [True, False])
def test_an_orchestrator_killed_outright_does_not_free_the_gpu_before_its_job_has_ended(modal, tmp_path, monkeypatch,
                                                                                       recorded):
    modal.put(stop_ignored=True)
    p, log = _owner(tmp_path, modal, recorded=recorded)
    p.kill()
    p.wait()
    time.sleep(1.5)  # longer than the keeper's poll and stop time
    assert _held(log, monkeypatch) == 1, "the GPU was freed with the job still running"
    from arc import runs
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    assert [a["resolved"] for a in runs.alerts("r")] and not any(a["resolved"] for a in runs.alerts("r"))
    modal.put(apps=[_row("ap-1", APP, "stopped", "0")])  # now it ends
    if not recorded:  # its launch has no end on record: a person must say so
        time.sleep(0.6)
        assert _held(log, monkeypatch) == 1
        _say(_at(tmp_path))
    assert _until(lambda: _held(log, monkeypatch) == 0)
    def marked():
        mine = [a for a in runs.alerts("r") if not a["confirmation"]]
        return mine and all(a["resolutions"] and not a["resolved"] for a in mine)
    assert _until(marked)  # shown as "marked resolved from this computer", and still there
    assert not (tmp_path / "runs" / "r" / "ledger" / "jobs.jsonl").exists()  # only the stream others may write to


def test_a_job_the_dead_orchestrator_had_no_time_to_record_may_still_appear(modal, tmp_path, monkeypatch):
    """Killed between starting the job and recording it, and Modal does not list the job yet."""
    modal.put(apps=[_row("ap-2", "other")])
    p, log = _owner(tmp_path, modal, recorded=False)
    p.kill()
    p.wait()
    time.sleep(2.5)
    assert _held(log, monkeypatch) == 1, "the GPU was freed while the job could still appear"
    _say(_at(tmp_path))
    assert _until(lambda: _held(log, monkeypatch) == 0)


def test_a_normal_release_ends_the_keeper_at_once(modal, tmp_path, monkeypatch):
    p, log = _owner(tmp_path, modal, sleep=0.1)
    p.wait()
    assert _until(lambda: _held(log, monkeypatch) == 0) and modal.get()["calls"] == []
    keeper = json.loads(log.read_text().splitlines()[1])["pid"]
    assert _until(lambda: remote_end.born(keeper) is None)


def test_the_orchestrator_starts_a_keeper_for_every_gpu_job(modal, orch, monkeypatch):
    got = []
    monkeypatch.setattr(remote_end, "keep", lambda *a, **k: got.append(a))
    _job(orch, monkeypatch, _fake_job("", "ap-1"))
    (lease, gpus, label, app, record, run), = got
    assert (lease, gpus, label, app, run) == ("id", 1, "run-r-calibration", APP, "r")
    assert record == orch.dir / "jobs" / "calibration" / "result.apps.jsonl"


@pytest.mark.parametrize("left", ["running", "done", "confirmed", "cpu"])
def test_a_restart_looks_for_the_jobs_an_earlier_orchestrator_left(modal, orch, left):
    orch.rec("jobs", "job_start", job="agentx", tag="calibration", gpu=left != "cpu", app=APP)
    if left == "done":
        orch.rec("jobs", "job_done", job="agentx", tag="calibration")
    elif left == "confirmed":
        orch.rec("jobs", "job_end_confirmed", app=APP)
    d = orch.dir / "jobs" / "calibration"
    d.mkdir(parents=True)
    _record(d / "result.apps.jsonl", "starting", "started:ap-1")
    orch.read = lambda s: ledger.read("r", s)
    orch.look_for_jobs()
    assert _stops(modal) == (["ap-1"] if left == "running" else []) or (left == "running" and set(_stops(modal)) == {"ap-1"})


def test_run_looks_for_left_jobs_before_the_first_phase():
    import inspect
    src = inspect.getsource(om.Orchestrator.run)
    assert src.index("self.look_for_jobs()") < src.index("for name in PHASES")


# ---- lane S 5: it is loud ------------------------------------------------------------------------------------------
def test_a_person_is_told_while_a_job_is_not_confirmed_ended(modal, orch, monkeypatch):
    from arc import runs
    monkeypatch.setattr(runs, "RUNS", ledger.ROOT / "runs")
    monkeypatch.setattr(om, "ALERT_AFTER_S", 0)
    seen = {}

    def tick():
        if not seen:
            ledger.append("r", "control", {"kind": "orchestrator_start", "pid": os.getpid()})
            seen["phase"] = next(p for p in runs._phases("r", True) if p["name"] == "calibration")
            seen["alerts"] = runs.alerts("r")
    orch.serve_jobs = tick
    ledger.append("r", "phases", {"kind": "phase_start", "phase": "calibration"})
    orch_rc = _fake_job("", "ap-1", rc=1)
    orch.serve_jobs = lambda: tick() if orch.confirming else None
    _job(orch, monkeypatch, orch_rc)
    assert seen["phase"]["state"] == "waiting" and seen["phase"]["summary"].startswith("stopping, job not confirmed ended")
    a = seen["alerts"][0]
    assert (a["type"], a["title"], a["level"], a["resolved"]) == ("job", remote_end.JOB_ALERT_TITLE, "critical", False)
    assert "not confirmed ended" in a["summary"] and not [k for k in a if "usd" in k or "cap" in k]
    assert runs.alerts("r")[0]["resolved"] is True


def test_a_job_that_ends_soon_is_a_note_and_not_an_alert(modal, orch, monkeypatch):
    _job(orch, monkeypatch, _fake_job("", "ap-1", rc=1))
    assert ledger.read("r", "alerts") == [] and [r for r in ledger.read("r", "phases") if r["kind"] == "phase_waiting"]


# ---- the local side: SIGTERM closes the app ------------------------------------------------------------------------
@pytest.mark.parametrize("how", ["term", "hup", "int"])
def test_a_stopped_job_process_leaves_its_app_context(tmp_path, how):
    closed = tmp_path / "closed"
    child = f"""
import sys, time; sys.path.insert(0, {str(REPO)!r})
from arc import remote_end
from infra.launcher import job
remote_end.interrupt_on_sigterm(); job._watch_parent()
try:
    print("up", flush=True); time.sleep(60)
finally:
    open({str(closed)!r}, "w").write("closed")
"""
    p = subprocess.Popen([sys.executable, "-c", child], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "up"
    os.kill(p.pid, {"term": signal.SIGTERM, "hup": signal.SIGHUP, "int": signal.SIGINT}[how])
    p.wait(20)
    assert closed.read_text() == "closed"


def test_a_job_whose_parent_dies_goes_on_to_its_end(tmp_path):
    """Its app runs detached (infra/launcher/detached.py): a runner or orchestrator that dies no longer stops the job,
    which writes its result for whoever takes the run up."""
    went_on, closed = tmp_path / "went_on", tmp_path / "closed"
    child = f"""
import sys, time; sys.path.insert(0, {str(REPO)!r})
from arc import remote_end
from infra.launcher import job
remote_end.interrupt_on_sigterm(); job._watch_parent()
try:
    print("up", flush=True); time.sleep(8)
    open({str(went_on)!r}, "w").write("went on")
finally:
    open({str(closed)!r}, "w").write("closed")
"""
    mid = ("import subprocess, sys\n"
           f"p = subprocess.Popen([sys.executable, '-c', {child!r}], stdout=subprocess.PIPE, text=True)\n"
           "p.stdout.readline()")
    subprocess.run([sys.executable, "-c", mid], timeout=30)
    for _ in range(300):
        if closed.exists():
            break
        time.sleep(0.1)
    assert closed.read_text() == "closed" and went_on.read_text() == "went on"


def test_the_job_process_is_not_stopped_by_a_closed_terminal(tmp_path):
    """SIGHUP to a job's process: the job goes on and writes its result (SIGINT and SIGTERM stop it, as above)."""
    out = tmp_path / "result.json"
    (tmp_path / "params.json").write_text(json.dumps({"spec": {"model": "Qwen/Qwen3-0.6B"}}))
    code = f"""
import os, signal, sys, time; sys.path.insert(0, {str(REPO)!r})
from infra.launcher import job
def hup(rid, spec, p):
    os.kill(os.getpid(), signal.SIGHUP)
    time.sleep(0.5)
    return {{"went_on": True}}
job.JOBS["dry"] = hup
sys.argv = ["job", "dry", "--run", "t", "--params", {str(tmp_path / "params.json")!r}, "--out", {str(out)!r}]
sys.exit(job.main())
"""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stdout + p.stderr
    assert json.loads(out.read_text())["went_on"] is True


@pytest.mark.parametrize("how", ["run_yielding", "orchestrator"])
def test_a_job_started_in_the_background_with_sigint_ignored_still_obeys_timeout_signal_int(tmp_path, how):
    """A shell starts background jobs with SIGINT ignored; `timeout --signal=INT` must still reach the guard."""
    script = {"run_yielding": YIELDING, "orchestrator": ORCHESTRATOR}[how].format(
        repo=str(REPO), home=str(tmp_path), job_s=30, check_s=0.3)
    job = subprocess.Popen([sys.executable, "-c", "import signal; signal.signal(signal.SIGINT, signal.SIG_IGN)\n" + script],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    assert job.stdout.readline() == "held\n"
    time.sleep(0.5)
    job.send_signal(signal.SIGINT)
    out = " ".join(job.communicate(timeout=60)[0].split())
    assert out == "confirming gone released" and job.returncode != 0, out


def test_a_run_started_with_nohup_is_not_ended_by_sighup(tmp_path):
    code = f"""
import os, signal, sys; sys.path.insert(0, {str(REPO)!r})
signal.signal(signal.SIGHUP, signal.SIG_IGN)
from arc import remote_end
remote_end.interrupt_on_sigterm()
os.kill(os.getpid(), signal.SIGHUP)
print("still here")
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert out.stdout.strip() == "still here"


# ---- the time limit ------------------------------------------------------------------------------------------------
def test_the_limit_covers_every_load(orch):
    one, two = (orch.job_minutes("agentx", {"conc": c, "duration_s": 1200}) for c in ([2], [2, 4]))
    assert two - one == 20 + om.LOAD_MIN and two > 2 * 25
    assert orch.job_minutes("agentx") == two  # no params: the run's own loads
    assert orch.job_minutes("resin", {"conc": []}) == om.JOB_MIN["resin"]
    assert orch.job_minutes("resin", {"conc": [2, 4], "duration_s": 1200}) > 57.15  # the longest one measured
    assert orch.job_minutes("reference") == om.JOB_MIN["reference"]


@pytest.mark.parametrize("name", ["agentx", "resin"])
@pytest.mark.parametrize("what", ["budget", "timeline", "fits"])
def test_a_job_that_can_not_fit_is_refused_before_it_takes_a_gpu(modal, orch, monkeypatch, name, what):
    need = orch.job_minutes(name, {"conc": [2, 4], "duration_s": 1200})
    if what == "budget":
        orch.spec.budget_usd = (need - 1) / 60 * orch.price_h
    elif what == "timeline":
        orch.deadline = time.time() + (need - 1) * 60
    else:
        orch.spec.budget_usd = (need + 5) / 60 * orch.price_h / 0.95
        orch.deadline = time.time() + (need + 1) * 60
    monkeypatch.setattr(om, "PY", sys.executable)
    modal.put(apps=[_row("ap-2", "other")])  # this stand-in starts no app
    real = subprocess.Popen
    monkeypatch.setattr(om.subprocess, "Popen", lambda argv, **k: real(
        [sys.executable, "-c", "pass"] if "infra.launcher.job" in argv else argv, **k))
    if what == "fits":
        orch.job(name, {"conc": [2, 4], "duration_s": 1200}, "t")
        start = [r for r in ledger.read("r", "jobs") if r["kind"] == "job_start"][0]
        assert start["timeout_s"] == int(need * 60) and orch.held == ["held", "released"]
    else:
        with pytest.raises(om.Halt) as e:
            orch.job(name, {"conc": [2, 4], "duration_s": 1200}, "t")
        text = str(e.value)
        assert e.value.kind == what and text.startswith("not started") and orch.held == []
        assert "2 load(s) of 20 minutes plus 15 each (an assumption: no load this long has been timed" in text
        assert ("would fit this job" in text) and (f"{need:.0f} minutes" in text)


@pytest.mark.parametrize("spent", [0.0, 3.21])
def test_the_budget_a_refusal_names_is_enough_and_one_dollar_less_is_not(modal, orch, monkeypatch, spent):
    import re
    params = {"conc": [2, 4], "duration_s": 1200}
    orch.spent, orch.spec.budget_usd = (lambda: spent), spent + 1.0
    with pytest.raises(om.Halt) as e:
        orch.must_fit("agentx", params)
    fit = int(re.search(r"A budget of \$(\d+) or more would fit", str(e.value))[1])
    assert f"${spent:.2f} of the" in str(e.value)
    orch.spec.budget_usd = fit
    orch.must_fit("agentx", params)
    orch.spec.budget_usd = fit - 1
    with pytest.raises(om.Halt):
        orch.must_fit("agentx", params)


def _timed(home, run, job="agentx", model="m/M", gpu="H200", duration=1200, minutes=(27.3, 26.1), dry=False):
    ledger.append(run, "jobs", {"kind": "job_done", "job": job, "duration_s": duration, "load_minutes": list(minutes)})
    (home / "runs" / run / "spec.json").write_text(json.dumps({"model": model, "hardware": {"gpu": gpu}, "dry_run": dry}))


@pytest.mark.parametrize("over,want", [(99999, 30), (0.1, 5), (7.3, 1.5 * 7.3)])
def test_a_timed_load_moves_the_allowance_only_within_limits(orch, tmp_path, over, want):
    _timed(tmp_path, "a", minutes=(20 + over,))
    (tmp_path / "runs" / "a" / "jobs" / "t").mkdir(parents=True)
    (tmp_path / "runs" / "a" / "jobs" / "t" / "job.log").write_text("[harness] rc=0 in 99999 min\n")  # output is not used
    assert orch.load_allowance("agentx", 1200)[0] == pytest.approx(want)


def test_a_jobs_load_times_are_recorded(modal, orch, monkeypatch):
    _job(orch, monkeypatch, _fake_job("import json; open(sys.argv[1], 'w').write(json.dumps("
                                      "{'points': [{'harness_minutes': 27.3}, {'harness_minutes': 'x'}, {}]}))", "ap-1"))
    done = [r for r in ledger.read("r", "jobs") if r["kind"] == "job_done"][0]
    assert done["load_minutes"] == [27.3] and done["duration_s"] == 1200


@pytest.mark.parametrize("kw", [{"job": "resin"}, {"model": "m/Other"}, {"gpu": "H100"}, {"duration": 600}, {"dry": True},
                                {"minutes": ()}, {"minutes": (6.2,)}])
def test_the_allowance_is_an_assumption_until_a_comparable_load_is_timed(orch, tmp_path, kw):
    _timed(tmp_path, "a", **kw)
    assert orch.load_allowance("agentx", 1200) == (om.LOAD_MIN, orch.load_allowance("agentx", 1200)[1])
    assert "assumption" in orch.load_allowance("agentx", 1200)[1]


def test_the_allowance_comes_from_the_slowest_timed_load(orch, tmp_path):
    _timed(tmp_path, "a")
    (tmp_path / "runs" / "broken").mkdir(parents=True)
    (tmp_path / "runs" / "broken" / "spec.json").write_text("{")
    got, basis = orch.load_allowance("agentx", 1200)
    assert got == pytest.approx(1.5 * 7.3) and "measured: up to 7.3 minutes on 2 load(s)" in basis
    assert orch.job_minutes("agentx", {"conc": [2, 4], "duration_s": 1200}) == pytest.approx(20 + 2 * (20 + 1.5 * 7.3))


def test_a_two_point_official_calibration_gets_both_hours_their_warmups_and_its_start(modal, orch, monkeypatch):
    """Official mode: 3,600 s per point, 10 warmups per lane before each timed window; one job runs both points."""
    orch.spec.workload = SimpleNamespace(conc=[16, 64], duration=3600, mode="official")
    orch.spec.budget_usd = 1e6
    params = {"conc": [16, 64], "duration_s": 3600}
    need = orch.job_minutes("agentx", params)
    assert need * 60 >= 2 * 3600 + 2 * (om.LOAD_MIN + om.OFFICIAL_WARMUP_MIN) * 60 + om.JOB_MIN["agentx"] * 60
    basis = orch.load_allowance("agentx", 3600)[1]
    assert "for the warm-up" in basis and "no official warm-up was measured" in basis  # the assumption, named as one
    _job(orch, monkeypatch, _fake_job("import json; open(sys.argv[1], 'w').write(json.dumps({}))", "ap-1"),
         params=params)
    start = [r for r in ledger.read("r", "jobs") if r["kind"] == "job_start"][0]
    done = [r for r in ledger.read("r", "jobs") if r["kind"] == "job_done"][0]
    assert start["timeout_s"] == int(need * 60) >= 2 * 3600 + 2 * om.LOAD_MIN * 60  # Modal's own timeout
    assert done["mode"] == "official"


def test_an_official_allowance_comes_only_from_official_loads(orch, tmp_path):
    orch.spec.workload = SimpleNamespace(conc=[16], duration=3600, mode="official")
    _timed(tmp_path, "a", duration=3600, minutes=(60 + 4.0,))  # a fast load as long: 1 warmup per lane
    assert orch.load_allowance("agentx", 3600)[0] == om.LOAD_MIN + om.OFFICIAL_WARMUP_MIN
    ledger.append("a", "jobs", {"kind": "job_done", "job": "agentx", "duration_s": 3600, "mode": "official",
                                "load_minutes": [60 + 40.0]})
    got, basis = orch.load_allowance("agentx", 3600)
    assert got == pytest.approx(om.LOAD_LIMITS[1] + om.OFFICIAL_WARMUP_MIN) and "up to 40.0 minutes on 1 load" in basis
    orch.spec.workload.mode = "fast"  # and a fast run is never sized from official loads
    assert orch.load_allowance("agentx", 3600)[0] == pytest.approx(1.5 * 4.0 if 1.5 * 4.0 >= om.LOAD_LIMITS[0]
                                                                   else om.LOAD_LIMITS[0])


# ---- the right app -------------------------------------------------------------------------------------------------
def test_a_gate_job_is_looked_up_under_the_name_it_runs_under(modal, orch, monkeypatch):
    """A gate's engine job has a suffix in its app name; looking up the plain name found nothing and said it ended."""
    modal.put(apps=[_row("ap-9", app_name("r", "resin-g-sched-1"))])
    _job(orch, monkeypatch, _fake_job("", "ap-9", rc=1), "resin",
         {"conc": [2], "duration_s": 60, "job_suffix": "g-sched-1"}, "g-sched-1")
    assert _stops(modal) and set(_stops(modal)) == {"ap-9"}
    assert [r for r in ledger.read("r", "jobs") if r["kind"] == "job_start"][0]["app"] == app_name("r", "resin-g-sched-1")


# ---- run_yielding --------------------------------------------------------------------------------------------------
@pytest.fixture
def low(monkeypatch):
    from arc import lease_low
    held = []

    @contextlib.contextmanager
    def lease(*a, **k):
        held.append("held")
        try:
            yield "id"
        finally:
            held.append("released")
    monkeypatch.setattr(lease_low, "low_priority_lease", lease)
    monkeypatch.setattr(remote_end, "interrupt_on_sigterm", lambda: None)
    real = remote_end.look

    def look(app, ids=frozenset(), **kw):
        assert held[-1] == "held", "the lease was released before Modal said the job ended"
        return real(app, ids)
    monkeypatch.setattr(remote_end, "look", look)
    return SimpleNamespace(mod=lease_low, held=held)


def _yielding(low, monkeypatch, tmp_path, code, yields=()):
    it = iter(yields)
    monkeypatch.setattr(low.mod, "should_yield", lambda *a, **k: next(it, None))
    out = tmp_path / "t.result.json"
    return low.mod.run_yielding([sys.executable, "-c", code, str(out)], 1, "x", poll_s=1.5, app=APP,
                                record=remote_end.record_of(out))


def test_run_yielding_keeps_the_lease_until_the_yielded_job_has_ended(modal, low, monkeypatch, tmp_path):
    code = _fake_job("time.sleep(3)", "ap-1")
    assert _yielding(low, monkeypatch, tmp_path, code, [{"label": "lane_a-x", "gpus": 1}]) == 0
    assert low.held == ["held", "released"] * 2 and set(_stops(modal)) == {"ap-1"}


@pytest.mark.parametrize("rc", [0, 3])
def test_run_yielding_asks_modal_however_its_job_ends(modal, low, monkeypatch, tmp_path, rc):
    assert _yielding(low, monkeypatch, tmp_path, _fake_job("", "ap-1", rc=rc)) == rc
    assert set(_stops(modal)) == {"ap-1"} and low.held == ["held", "released"]


def test_run_yielding_interrupted_stops_its_process_and_confirms(modal, low, monkeypatch, tmp_path):
    def boom(*_, **__):
        raise KeyboardInterrupt
    monkeypatch.setattr(low.mod, "should_yield", boom)
    mark, out = tmp_path / "still", tmp_path / "t.result.json"
    with pytest.raises(KeyboardInterrupt):
        low.mod.run_yielding([sys.executable, "-c", _fake_job(f"time.sleep(4); open({str(mark)!r}, 'w')", "ap-1"), str(out)],
                             1, "x", poll_s=1.5, app=APP, record=remote_end.record_of(out))
    assert low.held == ["held", "released"] and set(_stops(modal)) == {"ap-1"}
    time.sleep(5)  # longer than the process needed to write it, had it lived
    assert not mark.exists()


def test_a_person_confirming_an_old_job_does_not_cover_a_later_launch(tmp_path):
    rec = _record(_at(tmp_path), "operator_confirmed")
    assert remote_end.read_record(rec, unknown=True)["open"] is False
    assert remote_end.read_record(_record(rec, "spawning"), unknown=True)["open"] is True


def test_run_yielding_whose_process_can_not_be_made_leaves_nothing_open(modal, low, tmp_path):
    rec = tmp_path / "t.apps.jsonl"
    with pytest.raises(OSError):
        low.mod.run_yielding([str(tmp_path / "no-such-program")], 1, "x", app=APP, record=rec)
    assert remote_end.read_record(rec)["open"] is False and low.held == ["held", "released"]


def test_run_yielding_must_be_told_its_app():
    from arc import lease_low
    with pytest.raises(TypeError):
        lease_low.run_yielding(["true"], 1, "x")


def test_spend_and_job_alerts_have_their_own_types(tmp_path, monkeypatch):
    from arc import runs
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    ledger.append("r", "alerts", {"kind": "spend_alert", "scope": "run", "level": "near", "spent_usd": 8, "cap_usd": 10})
    ledger.append("r", "alerts", {"kind": "job_alert", **remote_end.alert(APP, "words")})
    assert [(a["type"], a.get("spent_usd"), a.get("summary")) for a in runs.alerts("r")] == [
        ("spend", 8, None), ("job", None, "words")]


def _stuck(run="r", app=APP, **kw):
    return ledger.append(run, "alerts", {"kind": "job_alert", **remote_end.alert(app, "stopping, not confirmed ended"), **kw})


def _ids(run="r"):
    from arc import runs
    return [a["id"] for a in runs.alerts(run)]


@pytest.mark.parametrize("why", ["looked", "it was not confirmed ended", "Spend cap approaching", "resolved", "", "NaN%"])
def test_every_confirmation_is_its_own_alert_whatever_its_words(tmp_path, why):
    """Same second, same reason, two jobs: four confirmations are four alerts."""
    from arc import runs
    a, b = _at(tmp_path), tmp_path / "runs" / "r" / "jobs" / "d" / "result.apps.jsonl"
    b.parent.mkdir()
    for rec in (a, b, a, b):
        remote_end.confirm_from_here(rec, "lead", why, ["cmd"])
    got = runs.alerts("r")
    assert len(got) == 4 and len({x["id"] for x in got}) == 4
    assert all(x["confirmation"] and x["type"] == "job" and x["nothing_checks_who"] and x["reason"] == why for x in got)
    assert sorted(x["job_id"] for x in got) == ["r/c", "r/c", "r/d", "r/d"]


def test_ids_differ_between_runs_with_the_same_first_record(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger.time, "strftime", lambda *_: "2026-12-02T20:00:00-0800")
    _stuck("r1"), _stuck("r2")
    assert _ids("r1") != _ids("r2")


@pytest.mark.parametrize("fields", [{"type": "spend"}, {"confirmation": True, "id": "x"}, {"resolved": True},
                                    {"resolutions": [{"trusted": True}]}, {"nothing_checks_who": False},
                                    {"confirmed_from": "the owner"}, {"confirmation_id": "z"}, {"said_by": "the owner"},
                                    {"reason": "x"}, {"time": "x"}])
def test_a_stored_alert_can_not_choose_how_it_is_shown(tmp_path, fields):
    from arc import runs
    _stuck(**fields)
    a, = runs.alerts("r")
    assert (a["type"], a["confirmation"], a["resolved"], a["resolutions"]) == ("job", False, False, [])
    assert a["id"].startswith("r/alerts/")
    assert not {"confirmed_from", "confirmation_id", "said_by", "reason", "time", "nothing_checks_who"} & set(a)


@pytest.mark.parametrize("by,resolved,trusted", [("orchestrator", True, [True]), ("anyone", False, [False]),
                                                 ("anyone, claiming proof", False, [False]), ("not gone", False, [False]),
                                                 ("another app", False, []), ("another job", False, []), ("before it", False, [])])
def test_a_resolution_is_shown_next_to_its_alert_and_never_hides_it(tmp_path, by, resolved, trusted):
    from arc import runs
    end = {"kind": "job_alert_resolved", "app": APP, "job_id": "r/c", "modal_gone": True, **remote_end.person_seen(["cmd"])}
    if by == "before it":
        ledger.append("r", "alerts", end)
    _stuck(job_id="r/c")
    if by == "orchestrator":
        ledger.append("r", "alerts", end)
    elif by.startswith("anyone"):
        ledger.append("r", "control", end if "proof" in by else {"kind": "job_alert_resolved", "app": APP})
    elif by == "not gone":
        ledger.append("r", "alerts", {**end, "modal_gone": False})
    elif by == "another app":
        ledger.append("r", "alerts", {**end, "app": "arc-run-r-resin"})
    elif by == "another job":
        ledger.append("r", "alerts", {**end, "job_id": "r/d"})
    later = "T23:59:59" if by.startswith("anyone") else None
    if later:  # a tie in seconds is not later in another stream, so make the control record clearly later
        p = tmp_path / "runs" / "r" / "ledger" / "control.jsonl"
        p.write_text(p.read_text().replace(p.read_text().split('"t": "')[1][10:19], later))
    a, = runs.alerts("r")
    assert a["title"] == remote_end.JOB_ALERT_TITLE and a["resolved"] is resolved
    assert [x["trusted"] for x in a["resolutions"]] == trusted
    for x in a["resolutions"]:
        assert x["how"] == ("Modal lists the job as stopped" if x["trusted"] else "marked resolved from this computer")
        assert x["trusted"] or x["how"] != "Modal lists the job as stopped"


def test_the_orchestrators_own_end_of_a_job_resolves_its_alert_and_it_is_still_shown(modal, orch, monkeypatch):
    from arc import runs
    monkeypatch.setattr(om, "ALERT_AFTER_S", 0)
    _job(orch, monkeypatch, _fake_job("", "ap-1", rc=1))
    a, = runs.alerts("r")
    assert a["resolved"] is True and a["job_id"] == "r/calibration" and a["app"] == APP
    assert all(x["command"] and x["parent"] for x in a["resolutions"])


def test_no_resolution_is_written_without_proof_that_the_job_is_gone(modal, orch, monkeypatch):
    monkeypatch.setattr(om, "ALERT_AFTER_S", 0)

    def broken(app, record, note=None, **k):
        note("not ended", 99.0)
        raise RuntimeError("the check itself broke")
    monkeypatch.setattr(remote_end, "confirm", broken)
    with pytest.raises(RuntimeError):
        _job(orch, monkeypatch, _fake_job("", "ap-1", rc=1))
    assert {r["kind"] for r in ledger.read("r", "alerts")} == {"job_alert"}
    assert not [r for r in ledger.read("r", "jobs") if r["kind"] == "job_end_confirmed"]


def _sent(alerts):
    """As the API sends it."""
    return json.loads(json.dumps(alerts, allow_nan=False, ensure_ascii=False).encode())


BAD_LINES = {
    "time is a number": b'{"rec": {"kind": "job_alert", "t": 5, "app": "x"}, "sha": "s"}',
    "time is true": b'{"rec": {"kind": "job_alert", "t": true, "app": "x"}, "sha": "s"}',
    "time is false": b'{"rec": {"kind": "job_confirmation", "t": false}, "sha": "s"}',
    "time is zero": b'{"rec": {"kind": "job_alert", "t": 0, "app": "x"}, "sha": "s"}',
    "no time": b'{"rec": {"kind": "job_alert", "app": "x"}, "sha": "s"}',
    "time is words": b'{"rec": {"kind": "job_alert", "t": "yesterday", "app": "x"}, "sha": "s"}',
    "NaN": b'{"rec": {"kind": "job_alert", "t": "2026-12-02T20:00:00-0800", "n": NaN}, "sha": "s"}',
    "infinity": b'{"rec": {"kind": "job_alert", "t": "2026-12-02T20:00:00-0800", "n": [Infinity]}, "sha": "s"}',
    "half a character": b'{"rec": {"kind": "job_alert", "t": "2026-12-02T20:00:00-0800", "summary": "\\ud800"}, "sha": "s"}',
    "very deep brackets": b'{"rec": {"kind": "job_alert", "x": ' + b"[" * 100000 + b"]" * 100000 + b'}, "sha": "s"}',
    "a title that is not text": b'{"rec": {"kind": "job_alert", "t": "2026-12-02T20:00:00-0800", "title": {"a": 1}}, "sha": "s"}',
    "not json": b"{", "not utf-8": b"\xff\xfe", "a list": b"[]", "a number": b"7", "null": b"null", "no record": b'{"sha": "s"}',
}


@pytest.mark.parametrize("name", BAD_LINES)
@pytest.mark.parametrize("stream", ["control", "alerts", "jobs"])
def test_one_bad_line_never_hides_another_alert(tmp_path, name, stream):
    from arc import runs
    _stuck()
    _say(_record(_at(tmp_path), "starting"))
    before = _sent(runs.alerts("r"))
    p = tmp_path / "runs" / "r" / "ledger" / f"{stream}.jsonl"
    p.write_bytes((p.read_bytes() if p.exists() else b"") + BAD_LINES[name] + b"\n")
    got = _sent(runs.alerts("r"))
    assert [a for a in got if a["type"] == "job"] == before
    bad, = [a for a in got if a["type"] == "other"]
    assert bad["title"] == "An alert record could not be read" and f"{stream} records" in bad["summary"]
    assert len({a["id"] for a in got}) == len(got) == 3


SPEND = {"kind": "spend_alert", "scope": "run", "level": "reached", "spent_usd": 40, "cap_usd": 40, "summary": "cap reached"}


@pytest.mark.parametrize("stream", ["control", "jobs"])
def test_a_spend_alert_from_anywhere_else_is_not_one_and_hides_no_real_one(tmp_path, stream):
    from arc import runs
    ledger.append("r", "alerts", SPEND)
    ledger.append("r", stream, {**SPEND, "level": "approaching", "spent_usd": 1, "summary": "all is well"})
    got = _sent(runs.alerts("r"))
    real, = [a for a in got if a["type"] == "spend"]
    assert (real["level"], real["spent_usd"]) == ("reached", 40)
    fake, = [a for a in got if a["type"] == "other"]
    assert fake["title"] == "An alert record is in the wrong place" and "spent_usd" not in fake
    assert "all is well" not in json.dumps(fake) and "counts as nothing" in fake["summary"]


ALLOWED = {("spend_alert", "alerts"), ("job_alert", "alerts"), ("job_alert", "control"), ("job_confirmation", "control"),
           ("job_alert_resolved", "alerts"), ("job_alert_resolved", "control"), ("job_end_confirmed", "jobs"),
           ("job_not_confirmed", "alerts"), ("job_not_confirmed", "control"), ("job_end_not_confirmed", "jobs")}


@pytest.mark.parametrize("stream", ["alerts", "jobs", "control"])
@pytest.mark.parametrize("kind", sorted({k for k, _ in ALLOWED}))
def test_each_kind_counts_only_from_its_own_stream(tmp_path, kind, stream):
    from arc import runs
    _stuck()
    time.sleep(1.1)  # a later second, so a record in another stream is later
    ledger.append("r", stream, {**SPEND, "kind": kind, "app": APP, "title": "x", "modal_gone": kind != "job_end_not_confirmed"})
    got = _sent(runs.alerts("r"))
    stuck, = [a for a in got if a.get("title") == remote_end.JOB_ALERT_TITLE]
    wrong = [a for a in got if a["title"] == "An alert record is in the wrong place"]
    assert bool(wrong) == ((kind, stream) not in ALLOWED) and stuck["type"] == "job"
    assert stuck["resolved"] is ((kind, stream) in {("job_alert_resolved", "alerts"), ("job_end_confirmed", "jobs")})
    assert [x["trusted"] for x in stuck["resolutions"]] == (
        [True] if stuck["resolved"] or (kind, stream) == ("job_end_not_confirmed", "jobs") and stuck["resolutions"][0]["trusted"]
        else [False] if (kind, stream) in {("job_alert_resolved", "control"), ("job_end_not_confirmed", "jobs")} else [])


def test_a_line_that_copies_another_lines_hash_does_not_take_its_place(tmp_path):
    from arc import runs
    sha = _stuck()
    _say(_record(_at(tmp_path), "starting"))
    p = tmp_path / "runs" / "r" / "ledger" / "control.jsonl"
    real = json.loads(p.read_text().splitlines()[-1])["sha"]
    with open(p, "ab") as fh:
        fh.write(b"\xff\n")  # line 2 can't be read
        for copied in (sha, real, "2", "line-2"):
            fh.write(json.dumps({"rec": {"kind": "job_alert", "t": "2026-12-02T20:00:00-0800", "app": "x",
                                         "title": "fake"}, "sha": copied}).encode() + b"\n")
    got = _sent(runs.alerts("r"))
    assert len(got) == 7 and len({a["id"] for a in got}) == 7
    assert len([a for a in got if a["title"] == remote_end.JOB_ALERT_TITLE]) == 1
    assert len([a for a in got if a.get("confirmation")]) == 1


@pytest.mark.parametrize("got", [None, {}, {"modal_gone": False}, {"modal_gone": None}, {"modal_gone": "yes"}, []])
def test_a_resolution_can_not_be_built_without_proof(got):
    with pytest.raises(ValueError):
        remote_end.resolved(APP, None, got)
    assert remote_end.resolved(APP, None, {"modal_gone": True})["kind"] == "job_alert_resolved"


def test_an_alert_line_that_can_not_be_read_is_shown_as_one_and_hides_no_other(tmp_path):
    from arc import runs
    _stuck()
    p = tmp_path / "runs" / "r" / "ledger" / "alerts.jsonl"
    p.write_bytes(p.read_bytes() + b"\xff\xfe\n" + b'{"rec": 5, "sha": "x"}\n')
    got = runs.alerts("r")
    assert sorted(a["type"] for a in got) == ["job", "other", "other"] and len({a["id"] for a in got}) == 3


def test_a_job_whose_process_can_not_be_made_is_not_held_for(modal, orch, monkeypatch):
    modal.put(apps=[_row("ap-2", "other")])

    real = subprocess.Popen

    def no(argv, *a, **k):
        if argv == ["x"]:  # the job's process only; the question to Modal still works
            raise OSError("no such file")
        return real(argv, *a, **k)
    monkeypatch.setattr(om.subprocess, "Popen", no)
    with pytest.raises(OSError):
        orch._run(["x"], _dir(orch), time.time(), True, APP)
    assert orch.confirming is False


def _dir(o):
    d = o.dir / "jobs" / "t"
    d.mkdir(parents=True)
    return d


# ---- stop signals that arrive together or later (lane I's attacks, 2026-12-02) -------------------------------------
INT, TERM, HUP = signal.SIGINT, signal.SIGTERM, signal.SIGHUP
TOGETHER = {"TERM": (TERM,), "INT": (INT,), "HUP": (HUP,), "TERM+INT": (TERM, INT), "INT+TERM": (INT, TERM),
            "TERM+HUP": (TERM, HUP), "INT+HUP": (INT, HUP), "all": (INT, TERM, HUP), "INT+INT": (INT, INT)}
STAND_INS = """
import contextlib, sys, time
sys.path.insert(0, {repo!r})
from pathlib import Path
from arc import ledger, remote_end
ledger.ROOT = Path({home!r})
def confirm(app, record=None, **k):
    print("confirming", flush=True); time.sleep({check_s!r}); print("gone", flush=True)
    return {{"app": app, "seconds": 0.5, "stopped_by_id": [], "modal_gone": True, "confirmed_from_this_computer": False,
            "looks": []}}
remote_end.confirm, remote_end.keep = confirm, (lambda *a, **k: None)
@contextlib.contextmanager
def lease(*a, **k):
    print("held", flush=True)
    try:
        yield "id"
    finally:
        print("released", flush=True)
"""
YIELDING = STAND_INS + """
from arc import lease_low
lease_low.low_priority_lease, lease_low.should_yield = lease, (lambda *a, **k: None)  # never the real lease log: a live request
# for a GPU made this job yield and run again
lease_low.run_yielding([sys.executable, "-c", "import time; time.sleep({job_s!r})"], 1, "x", poll_s=0.05, app="arc-run-r-x",
                       record=Path({home!r}) / "t.apps.jsonl")
"""
ORCHESTRATOR = STAND_INS + """
import threading
from types import SimpleNamespace
from arc import orchestrator as om
o = object.__new__(om.Orchestrator)
o.rid, o.dir, o.dry, o.job_proc, o.confirming, o.term_pending, o.current = "r", Path({home!r}) / "runs/r", False, None, \
    False, False, "calibration"
o._tls, o._job_lock, o._active_procs = threading.local(), threading.Lock(), set()
o._holding_jobs = o._confirming_jobs = 0
o.dir.mkdir(parents=True, exist_ok=True)
from arc.spec import Reliability
o.spec = SimpleNamespace(model="m/M", budget_usd=100.0, workload=SimpleNamespace(conc=[2], duration=60, mode="fast"),
                         hardware=SimpleNamespace(gpu="H200", count=1), model_dump=lambda: {{}}, stage="full",
                         reliability=Reliability(infra_retries=0))
o.price_h, o.deadline, o.spent = 4.54, time.time() + 1e6, lambda: 0.0
o.log, o.serve_jobs, o.check, o.ref_params = (lambda *_: None), (lambda: None), (lambda *_: None), (lambda n, p: p)
o.lane_priority, o.stop_requested, o.waiting = (lambda: False), (lambda: False), (lambda st: None)
o.rec = lambda stream, kind, **kw: None
om.low_priority_lease, om.should_yield, om.PY = lease, (lambda *a, **k: None), sys.executable
real, nap = om.subprocess.Popen, time.sleep
om.subprocess.Popen = lambda argv, **k: real([sys.executable, "-c", "import time; time.sleep({job_s!r})"], **k)
om.time.sleep = lambda s: nap(min(s, 0.05))
om.install_stop(o)
o.job("agentx", {{"conc": [2], "duration_s": 60}}, "calibration")
"""


def _waves(tmp_path, script, *waves, job_s=30, check_s=0.5, after="held", every=0.05):
    job = subprocess.Popen([sys.executable, "-c", script.format(repo=str(REPO), home=str(tmp_path), job_s=job_s,
                                                                 check_s=check_s)],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    for want in ("held", "confirming")[:1 if after == "held" else 2]:
        assert job.stdout.readline() == want + "\n"
    if after == "held":
        time.sleep(0.5)  # the job is running
    for wave in waves:
        job.send_signal(signal.SIGSTOP)  # queued while it is paused, so they arrive together on any machine
        for s in wave:
            job.send_signal(s)
        job.send_signal(signal.SIGCONT)
        time.sleep(every)
    out = " ".join(job.communicate(timeout=60)[0].split())
    return out, job.returncode


@pytest.mark.parametrize("script", ["run_yielding", "orchestrator"])
@pytest.mark.parametrize("name", TOGETHER)
def test_stop_signals_that_arrive_together_never_skip_the_check(tmp_path, script, name):
    got, rc = _waves(tmp_path, {"run_yielding": YIELDING, "orchestrator": ORCHESTRATOR}[script], TOGETHER[name])
    assert got == "confirming gone released" and rc != 0, got


@pytest.mark.parametrize("script", ["run_yielding", "orchestrator"])
@pytest.mark.parametrize("name", ["TERM", "INT", "all"])
def test_later_stop_signals_do_not_cut_the_check_short(tmp_path, script, name):
    first = TOGETHER[name]
    waves = [first] + [(INT, TERM, HUP)] * 8  # more of them, during the check itself
    got, rc = _waves(tmp_path, {"run_yielding": YIELDING, "orchestrator": ORCHESTRATOR}[script], *waves)
    assert got == "confirming gone released" and rc != 0, got


@pytest.mark.parametrize("script", ["run_yielding", "orchestrator"])
@pytest.mark.parametrize("name", TOGETHER)
def test_a_first_stop_signal_during_the_check_after_a_normal_end_waits_for_it(tmp_path, script, name):
    """Lane M's case: the job ended by itself, so the first stop signal comes while its end is being checked."""
    got, rc = _waves(tmp_path, {"run_yielding": YIELDING, "orchestrator": ORCHESTRATOR}[script], TOGETHER[name],
                     job_s=0.2, check_s=1.5, after="confirming")
    assert got == "gone released" and rc != 0, got


@pytest.mark.parametrize("script", ["run_yielding", "orchestrator"])
def test_a_storm_of_stop_signals_during_the_check_after_a_normal_end(tmp_path, script):
    """Lane I's case: all three, every 10 ms, for the whole check."""
    got, rc = _waves(tmp_path, {"run_yielding": YIELDING, "orchestrator": ORCHESTRATOR}[script],
                     *[(INT, TERM, HUP)] * 100, job_s=0.2, check_s=1.5, after="confirming", every=0.01)
    assert got == "gone released" and rc != 0, got


@pytest.mark.parametrize("script", ["run_yielding", "orchestrator"])
def test_with_no_stop_signal_a_normal_end_ends_normally(tmp_path, script):
    got, rc = _waves(tmp_path, {"run_yielding": YIELDING, "orchestrator": ORCHESTRATOR}[script], job_s=0.2, check_s=0.2,
                     after="confirming")
    assert got == "gone released" and rc == 0, got


# ---- Modal's real answers (read-only lists saved on 2026-12-02 at 21:19) and lane C's points -----------------------
FIXTURES = Path(__file__).parent / "fixtures"


def _real_modal(tmp_path, monkeypatch):
    """A Modal that answers with the saved real lists, as they were (tasks as text, states in lower case)."""
    apps = FIXTURES / "modal_app_list_20261202_2119.json"
    boxes = FIXTURES / "modal_container_list_20261202_2119.json"
    exe = tmp_path / "modal"
    exe.write_text(f"#!/bin/sh\nif [ \"$1\" = container ]; then cat {boxes}; else cat {apps}; fi\n")
    exe.chmod(0o755)
    monkeypatch.setattr(remote_end, "MODAL", str(exe))
    return json.loads(apps.read_text()), json.loads(boxes.read_text())


def test_the_real_lists_are_read_and_classified(tmp_path, monkeypatch):
    apps, boxes = _real_modal(tmp_path, monkeypatch)
    assert {type(a["tasks"]) for a in apps} == {str} and {a["state"] for a in apps} <= {"stopped", "ephemeral", "deployed"}
    for a in apps:
        got = remote_end.look(a["description"], {a["app_id"]})
        running = a["state"] != "stopped" or a["tasks"] != "0" or any(b["app_id"] == a["app_id"] for b in boxes)
        assert got is not None and (a["app_id"] in got["running"]) is running, a
        assert got["missing"] == []
        mine, = [x for x in got["saw"] if x["app_id"] == a["app_id"]]
        assert mine["tasks"] == int(a["tasks"]) and mine["state"] == a["state"]
    stopped = next(a for a in apps if a["state"] == "stopped")
    assert remote_end.look("arc-run-nothing", {stopped["app_id"], "ap-" + "Z" * 22})["missing"] == ["ap-" + "Z" * 22]


def test_a_stopped_job_in_the_real_list_ends_after_two_looks(tmp_path, monkeypatch):
    apps, _ = _real_modal(tmp_path, monkeypatch)
    monkeypatch.setattr(remote_end, "POLL_S", 0.01)
    a = next(a for a in apps if a["state"] == "stopped" and a["tasks"] == "0")
    rec = _record(_at(tmp_path), "starting", f"started:{a['app_id']}")
    got = remote_end.confirm(a["description"], rec)
    assert got["modal_gone"] is True and len(got["looks"]) == 2 and got["stopped_by_id"] == []


def test_the_keeper_is_written_as_the_leases_owner_and_outlives_the_launchers_whole_group(modal, tmp_path, monkeypatch):
    """Lane C's points: the lease log counts a lease while its owner lives, and a kill may be aimed at a whole group."""
    modal.put(stop_ignored=True)
    log = tmp_path / "leases.jsonl"
    code = OWNER.format(repo=str(REPO), root=str(tmp_path), log=str(log), modal=str(modal.exe), app=APP,
                        rec=str(tmp_path / "x.apps.jsonl"), sleep=60, recorded=True)
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, start_new_session=True)
    assert p.stdout.readline().strip() == "up"
    owners = [json.loads(x) for x in log.read_text().splitlines() if '"acquire"' in x]
    assert owners[-1]["pid"] != p.pid and owners[-1]["id"] == owners[0]["id"]  # handed to the keeper
    os.killpg(p.pid, signal.SIGKILL)  # the launcher's whole process group
    p.wait()
    time.sleep(1.5)  # longer than the keeper's poll and stop time; under load it only checks less, never fails
    assert _held(log, monkeypatch) == 1 and remote_end.born(owners[-1]["pid"]) is not None
    modal.put(apps=[_row("ap-1", APP, "stopped", "0")])
    assert _until(lambda: _held(log, monkeypatch) == 0)


def test_only_a_claimed_role_is_accepted(tmp_path):
    rec = _record(_at(tmp_path), "starting")
    for who in ("someone", "", "OWNER"):
        with pytest.raises(ValueError):
            remote_end.confirm_from_here(rec, who, "looked", ["cmd"])
    assert remote_end.read_record(rec)["open"] is True


@pytest.mark.parametrize("say,rc,want", [("[]", 0, "known"), ('[{"app_id": "ap-1"}]', 0, "running"),
                                         ("No App with ID 'ap-1' found", 1, "unknown"), ("not json", 0, "no answer"),
                                         ("boom", 1, "no answer"), ("{}", 0, "no answer")])
def test_asking_by_id_tells_known_from_never_existed_and_empty_is_never_stopped(tmp_path, monkeypatch, say, rc, want):
    exe = tmp_path / "modal"
    exe.write_text(f"#!/bin/sh\necho '{say}'\nexit {rc}\n")
    exe.chmod(0o755)
    monkeypatch.setattr(remote_end, "MODAL", str(exe))
    assert remote_end.by_id("ap-1") == want


def test_a_missing_app_is_still_held_whatever_modal_says_by_its_id(modal, tmp_path, monkeypatch):
    rec = _record(_at(tmp_path), "starting", "started:ap-1")
    modal.put(apps=[_row("ap-2", "other")])
    monkeypatch.setattr(remote_end, "by_id", lambda i: "known")
    notes = []
    t, _ = _confirming(APP, rec, note=lambda w, s: notes.append(w))
    assert _until(lambda: notes) and "asked by its id, Modal says it is known" in notes[0]
    time.sleep(0.8)
    assert t.is_alive()
    _say(rec)
    t.join(CEILING_S)
    assert not t.is_alive()


def test_a_port_is_judged_by_its_latest_passing_gate_not_its_first():
    failed, neutral = {"verdict": "failed", "request": "g-1"}, {"verdict": "neutral", "request": "g-2"}
    assert om.passing_verdict([failed, neutral]) == [neutral]
    assert om.passing_verdict([neutral, failed]) == [neutral]
    assert om.passing_verdict([failed, failed]) == []
    assert om.passing_verdict([]) == []


def test_a_detached_call_nobody_stopped_is_waited_out_never_stopped(modal, tmp_path):
    """Its driver's death (a keeper's owner, a job process killed outright) is not a stop: the call is meant to finish,
    so the app is waited for until it ends by itself (infra/launcher/detached.py). A stop that was asked for is the job
    process's own, recorded as `stopped`; after it the old rule holds."""
    rec = _record(_at(tmp_path), "starting", "started:ap-1")
    remote_end.note_event(rec, "called", app_id="ap-1", app=APP, call_id="fc-1", pid=999999, born="gone")
    modal.put(apps=[_row("ap-1", APP)])
    notes = []
    t, got = _confirming(APP, rec, note=lambda w, s: notes.append(w))
    assert _until(lambda: any("detached call nobody stopped" in n for n in notes))
    time.sleep(0.8)  # longer than the stop time (STOP_AFTER_S 0.2), counted from its decision
    assert t.is_alive() and _stops(modal) == []
    modal.put(apps=[_row("ap-1", APP, "stopped", "0")])  # it ends by itself
    t.join(CEILING_S)
    assert not t.is_alive() and got["end"]["stopped_by_id"] == []
    remote_end.note_event(rec, "stopped", app_id="ap-1", why="a stop")  # once a stop was asked for: stopped by its id
    modal.put(apps=[_row("ap-1", APP)])
    t, got = _confirming(APP, rec)
    assert _until(lambda: "ap-1" in _stops(modal))
    modal.put(apps=[_row("ap-1", APP, "stopped", "0")])
    t.join(CEILING_S)
    assert not t.is_alive()


def test_a_closed_record_is_judged_by_its_own_ids_so_a_same_named_job_still_running_holds_nothing(modal, tmp_path):
    """Two bench sessions under one app name (2026-12-04 00:39: a keeper held a GPU ~10 minutes after its own app
    stopped, waiting on the other session's): the one whose app stopped ends while the other's still runs."""
    first = _record(_at(tmp_path, "first.apps.jsonl"), "starting", "started:ap-1", "closed")
    second = _record(_at(tmp_path, "second.apps.jsonl"), "starting", "started:ap-2")  # still running
    modal.put(apps=[_row("ap-1", APP, "stopped", "0"), _row("ap-2", APP)])  # same name; the second still runs
    t, got = _confirming(APP, first)
    t.join(CEILING_S)
    assert not t.is_alive() and got["end"]["stopped_by_id"] == [] and _stops(modal) == []  # the other one untouched
    assert {a["app_id"] for a in got["end"]["looks"][-1]["apps"]} == {"ap-1"}  # it looked at its own app only
    assert remote_end.read_record(second)["ids"] == {"ap-2"}


def test_while_a_launch_has_no_id_an_app_of_the_name_is_still_waited_for(modal, tmp_path):
    rec = _record(_at(tmp_path), "starting", "started:ap-1", "closed", "starting")  # a second launch, cut off
    modal.put(apps=[_row("ap-1", APP, "stopped", "0"), _row("ap-9", APP)])  # maybe the cut-off launch's app
    t, _ = _confirming(APP, rec)
    time.sleep(0.8)
    assert t.is_alive() and _stops(modal) == []
    _say(rec)
    modal.put(apps=[_row("ap-1", APP, "stopped", "0"), _row("ap-9", APP, "stopped", "0")])
    t.join(CEILING_S)
    assert not t.is_alive()


def test_a_check_that_keeps_failing_is_told_and_the_gpu_stays_held(rec1, monkeypatch):
    """2026-12-04: a look whose signature changed failed on every check; the wait must say so, not spin in silence."""
    monkeypatch.setattr(remote_end, "POLL_S", 0.01)
    monkeypatch.setattr(remote_end, "NOTE_S", 0.05)
    monkeypatch.setattr(remote_end, "look", lambda app, ids: {"saw": [], "running": [], "named": set(), "missing": []})
    notes = []
    t, _ = _confirming(APP, rec1, note=lambda w, s: notes.append(w))
    assert _until(lambda: any("its end can't be checked" in n and "TypeError" in n for n in notes))
    assert t.is_alive()  # still held: an unchecked job is never called ended
    monkeypatch.setattr(remote_end, "look", lambda app, ids, **kw: {"saw": [], "running": [], "named": set(),
                                                                     "missing": []})
    t.join(CEILING_S)
    assert not t.is_alive()


def test_a_job_whose_lease_was_never_granted_is_closed_as_never_started(modal, orch, monkeypatch, tmp_path):
    """2026-12-04 06:16: run 1204-060603's orchestrator was killed with its launcher's service while it waited for the
    reference job's GPU lease. Its successor found a job_start with no end and no launch record and waited for a person
    to confirm an app that could not exist: a job's process is spawned only under its lease."""
    from arc import gpu_lease
    log = tmp_path / "leases.jsonl"
    monkeypatch.setattr(gpu_lease, "LOG", log)
    orch.rec("jobs", "job_start", job="reference", tag="reference", gpu=True, app=APP)
    started = ledger.read("r", "jobs")[-1]["t"]
    log.write_text(json.dumps({"op": "want", "id": "w1", "gpus": 4, "label": "run-r-reference", "pid": 1, "t": started}) + "\n")
    orch.read = lambda s: ledger.read("r", s)
    orch.look_for_jobs()
    done, = [r for r in ledger.read("r", "jobs") if r["kind"] == "job_done"]
    assert done["never_started"] and "never granted" in done["error"] and _stops(modal) == []
    # a lease granted to the label after the job started: something may have been launched, so it is not closed so
    assert not om.Orchestrator.lease_granted("run-r-reference", started)
    with log.open("a") as fh:
        fh.write(json.dumps({"op": "acquire", "id": "w1", "gpus": 4, "label": "run-r-reference", "pid": 1, "t": started}) + "\n")
    assert om.Orchestrator.lease_granted("run-r-reference", started)
    assert not om.Orchestrator.lease_granted("run-r-other", started)

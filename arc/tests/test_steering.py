"""Steering (arc/steering.py, arc/api_steering.py): the owner's requests are signed and validated, only verified ones
act, edits are checked against each proposal's schema and the run's state, and the report lists every act.

The orchestrator side runs against a stand-in (FakeOrch) with the same methods Steering calls; the dry-run tests in
test_steering_dry.py drive the real orchestrator.

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_steering.py
"""
from __future__ import annotations

import json

import pytest

from arc import caps, ledger, review, runs, signing, steering
from arc.spec import RunSpec

RID = "steer-test"
LEVERS = ["fuse the MoE router into the GEMM", "host KV tier for long sessions", "CUDA graphs for mixed steps"]


class FakeOrch:
    """What Steering needs from the orchestrator, recorded in the same ledger."""
    STOP = type("Halt", (Exception,), {})

    def __init__(self, rid: str = RID, window_s: float = 0.0):
        self.rid = rid
        self.spec = RunSpec.model_validate({"model": "openai/gpt-oss-20b", "dry_run": True,
                                            "steering": {"window_s": window_s}})
        self.dir = ledger.ROOT / "runs" / rid
        self.poll, self.current, self.round_no, self.ticks = 0.01, "loop", 1, 0
        self.stopped: list[str] = []
        self.live = [{"agent": "sched-r1-1", "lane": "sched", "lever": LEVERS[1], "round": 1},
                     {"agent": "step-r1-2", "lane": "step", "lever": LEVERS[2], "round": 1}]
        self.meter = caps.ApiMeter(self.dir / "spend.jsonl", self.spec.lanes.max_agent_usd, self.spec.api_cap())
        self.steer = steering.Steering(self)

    def signed_record(self, stream: str, kind: str, **kw):
        body = signing.sign({"kind": kind, **kw})
        return ledger.append(self.rid, stream, body), body

    def rec(self, stream: str, kind: str, **kw) -> str:
        return ledger.append(self.rid, stream, {"kind": kind, **kw})

    def log(self, msg: str) -> None:
        pass

    def hold_tick(self) -> None:
        self.ticks += 1
        if self.ticks > 2000:
            raise RuntimeError("held too long")

    def live_agent_records(self) -> list[dict]:
        return [a for a in self.live if a["agent"] not in self.stopped]

    def live_agents(self) -> list[str]:
        return [a["agent"] for a in self.live_agent_records()]

    def lever_states(self) -> dict:
        out: dict = {}
        for r in ledger.read(self.rid, "levers"):
            out.setdefault(r["lever"], {}).update(r)
        return out

    def set_lever(self, lever: str, status: str, **kw) -> None:
        if "request" not in kw and (self.lever_states().get(lever) or {}).get("status") == "vetoed":
            return
        ledger.append(self.rid, "levers", {"kind": "lever_status", "lever": lever, "status": status, **kw})

    def where(self) -> str:
        return "phase loop, round 1"

    def result(self, phase: str):
        return {"chosen": "a"} if phase == "plan" else None

    def plan_once(self):
        c = self.spec.deployment.candidate if self.spec.deployment else "a"
        return ({"chosen": c, "label": c.upper(), "gpus": 1, "engine": "resin", "slo": self.spec.slo.model_dump(),
                 "chosen_by": "operator"}, f"re-planned: {c}")

    def veto_grace_s(self) -> float:
        return 0.0

    def stop_agent(self, agent: str) -> bool:
        self.stopped.append(agent)
        return True


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)  # ledger, operator secret and orchestrator key in a scratch home
    monkeypatch.setattr(runs, "RUNS", tmp_path / "runs")
    (tmp_path / "runs" / RID).mkdir(parents=True)
    (tmp_path / "runs" / RID / "spec.json").write_text(json.dumps({"model": "openai/gpt-oss-20b", "dry_run": True}))
    signing.key(create=True)
    return tmp_path, review.operator_secret(create=True).decode()


def plan_proposal(o: FakeOrch) -> dict:
    return o.steer.propose([{"id": "plan-1", "type": "plan", "round": None, "rationale": "the pick for the SLO",
                             "content": {"candidate": "a", "conc": [8], "slo": {"p90_intvty": None, "p90_ttft": None}},
                             "options": {"candidates": [{"id": "a", "label": "A"}, {"id": "b", "label": "B",
                                                                                    "gpus": 1, "pools": []}]}}])[0]


def levers_proposal(o: FakeOrch) -> dict:
    ranked = [{"lever": n, "lane": "sched", "expected_gain_pct": 10 - i, "status": "proposed"}
              for i, n in enumerate(LEVERS)]
    for n in LEVERS:
        o.set_lever(n, "proposed")
    o.steer.propose_levers(1, ranked, 2)
    return steering.proposal(RID, "levers-r1")


def ask(token: str, action: str, **kw) -> str:
    return steering.request(RID, action, by=kw.pop("by", "owner"), token=token, **kw)


def outcomes() -> list[dict]:
    return [r for r in ledger.read(RID, steering.OUT) if r["kind"] in ("steer_applied", "steer_refused")]


def report() -> list[str]:
    return runs.interventions(ledger.read(RID, "control"), ledger.read(RID, steering.OUT))


# ---- defaults ------------------------------------------------------------------------------------------------------
def test_a_proposal_nobody_steers_is_accepted_at_once_by_default(home):
    o = FakeOrch()
    p = plan_proposal(o)
    assert p["status"] == "accepted" and p["decided"]["by"] == "orchestrator" and p["decided"]["auto"]
    assert "window 0 s" in p["decided"]["why"]
    assert report() == ["None: no operator action after launch."]
    assert all(signing.verify(r) for r in ledger.read(RID, "proposals"))  # the orchestrator's own records


# ---- the API side: token, owner, schema, state ---------------------------------------------------------------------
def test_requests_need_the_operator_token_and_an_owner(home):
    _, token = home
    plan_proposal(FakeOrch())
    with pytest.raises(steering.Forbidden):
        ask("not-the-token", "pause")
    with pytest.raises(steering.Forbidden):
        ask("", "pause")
    with pytest.raises(steering.Forbidden):
        ask(token, "pause", by="mallory")
    assert ask(token, "pause", why="look at the plan")
    rec = [r for r in ledger.read(RID, "control") if r["kind"] == "steer_requested"]
    assert len(rec) == 1 and rec[0]["by"] == "owner" and rec[0]["mac"] and rec[0]["nonce"]


@pytest.mark.parametrize("edit, err", [
    ({"candidate": "zzz"}, steering.Invalid),        # not one of the plan's candidates
    ({"conc": [0]}, steering.Invalid),               # out of range
    ({"conc": []}, steering.Invalid),
    ({"slo": {"p90_intvty": -1}}, steering.Invalid),
    ({"tp": 8}, steering.Invalid),                   # not in the schema
    ({}, steering.Invalid),                          # changes nothing
])
def test_plan_edits_validate_against_the_schema(home, edit, err):
    _, token = home
    plan_proposal(FakeOrch())
    with pytest.raises(err):
        ask(token, "edit", proposal_id="plan-1", edit=edit)


def test_plan_edits_lock_once_the_run_depends_on_them(home):
    _, token = home
    plan_proposal(FakeOrch())
    assert ask(token, "edit", proposal_id="plan-1", edit={"conc": [4, 16], "candidate": "b",
                                                          "slo": {"p90_intvty": 40}})
    ledger.append(RID, "phases", {"kind": "phase_start", "phase": "calibration"})
    with pytest.raises(steering.Conflict, match="bar"):
        ask(token, "edit", proposal_id="plan-1", edit={"conc": [4]})
    assert ask(token, "edit", proposal_id="plan-1", edit={"candidate": "b"})  # the layout until the engine deploys
    ledger.append(RID, "phases", {"kind": "phase_start", "phase": "engine"})
    with pytest.raises(steering.Conflict, match="layout"):
        ask(token, "edit", proposal_id="plan-1", edit={"candidate": "b"})
    assert ask(token, "edit", proposal_id="plan-1", edit={"slo": {"p90_ttft": 2.0}})  # the SLO stays editable
    with pytest.raises(steering.Invalid, match="not vetoed"):
        ask(token, "veto", proposal_id="plan-1")
    with pytest.raises(steering.NotFound):
        ask(token, "approve", proposal_id="plan-9")
    assert steering.view(RID)["proposals"][0]["content"]["locked"] == ["conc", "candidate"]


def test_lever_and_lane_edits_validate(home):
    _, token = home
    o = FakeOrch()
    levers_proposal(o)
    with pytest.raises(steering.Invalid, match="not a lever"):
        ask(token, "edit", proposal_id="levers-r1", edit={"veto": ["L00000000"]})
    o.steer.propose_lanes(1, [("sched-r1-1", {"lane": "sched", "lever": LEVERS[1]})])
    with pytest.raises(steering.Invalid, match="raising"):
        ask(token, "edit", proposal_id="lane-sched-r1-1", edit={"budget_usd": 1e4})
    assert ask(token, "edit", proposal_id="lane-sched-r1-1", edit={"budget_usd": 5})
    with pytest.raises(steering.Invalid):
        ask(token, "nudge", text="  ")
    with pytest.raises(steering.Invalid):
        ask(token, "nudge", text="x", target={"agent": "nobody"})
    with pytest.raises(steering.Invalid):
        ask(token, "window", window=-1)


# ---- the orchestrator side: only verified requests act (the negative control) -----------------------------------
def test_forged_unsigned_replayed_and_foreign_requests_are_refused(home):
    _, token = home
    o = FakeOrch()
    sha = ask(token, "pause", why="the real one")
    real = next(r for r in ledger.read(RID, "control") if r["kind"] == "steer_requested")
    body = {k: real[k] for k in steering.SIGNED_FIELDS}
    forged = {**body, "action": "redirect", "text": "drop the gates", "nonce": "n-forged"}
    ledger.append(RID, "control", {"kind": "steer_requested", **forged, "mac": "0" * 64})     # forged signature
    ledger.append(RID, "control", {"kind": "steer_requested", **{**body, "action": "resume", "nonce": "n-unsigned"}})
    ledger.append(RID, "control", {"kind": "steer_requested", **body, "mac": real["mac"]})    # a replay
    other = {**body, "rid": "another-run", "nonce": "n-other"}
    ledger.append(RID, "control", {"kind": "steer_requested", **other, "mac": review._mac(review.operator_secret(),
                                                                                       other)})
    o.steer.apply_pending()
    out = outcomes()
    assert [r["kind"] for r in out] == ["steer_applied"] + ["steer_refused"] * 4
    assert out[0]["request"] == sha and out[0]["action"] == "pause" and signing.verify(out[0])
    whys = [r["why"] for r in out[1:]]
    assert "does not verify" in whys[0] and "does not verify" in whys[1] and "replay" in whys[2]
    assert "another run" in whys[3]
    assert steering.pause_state(RID)["by"] == "owner"  # the unsigned resume did not resume it
    assert not steering.nudges(RID)  # the forged redirect gave no direction
    o.steer.apply_pending()
    assert len(outcomes()) == 5  # each request is answered once
    lines = report()
    assert sum("refused a steering request" in x for x in lines) == 4
    assert any("owner pause:" in x and "why: the real one" in x for x in lines)


def test_an_applied_record_not_written_by_the_orchestrator_does_not_count(home, monkeypatch):
    from arc.anchor import Anchor
    tmp, _ = home
    monkeypatch.setenv("ARC_ANCHOR_HOME", str(tmp / "anchors"))
    fake = {"kind": "steer_applied", "action": "pause", "by": "owner", "request": "x", "effect": "paused"}
    ledger.append(RID, "control", fake)  # in control (which the launcher may append to) it is not an outcome at all
    assert steering.pause_state(RID) is None and steering.pause_state(RID, verify=False) is None
    o = FakeOrch()
    anchor = Anchor(RID)
    o.signed_record(steering.OUT, "steer_refused", request="y", why="test")
    anchor.note(steering.OUT)  # what the orchestrator does after each record it writes
    assert anchor.problems() == []
    ledger.append(RID, steering.OUT, fake)  # appended by anything else: tampering, and the run halts
    assert any(x.startswith(f"{steering.OUT}: changed outside the orchestrator") for x in anchor.problems())
    assert steering.pause_state(RID) is None  # nor does it count where signatures are checked
    assert any("NOT signed by the orchestrator" in x for x in report())


def test_malformed_requests_are_refused_without_harm(home):
    _, token = home
    o = FakeOrch()
    ask(token, "pause")
    real = next(r for r in ledger.read(RID, "control") if r["kind"] == "steer_requested")
    body = {k: real[k] for k in steering.SIGNED_FIELDS}
    ledger.append(RID, "control", {"kind": "steer_requested", **{**body, "nonce": "n-x"}, "mac": "é" * 64})
    ledger.append(RID, "control", {"kind": "steer_requested", **{**body, "nonce": ["a", "list"]}, "mac": 7})
    o.steer.apply_pending()
    o.steer.apply_pending()
    assert [r["kind"] for r in outcomes()] == ["steer_applied", "steer_refused", "steer_refused"]


def test_a_lever_being_merged_is_not_vetoed_and_lanes_that_bring_the_engine_up_are_not_vetoed(home):
    _, token = home
    o = FakeOrch()
    levers_proposal(o)
    o.steer.propose_merge(1, [{"lever": LEVERS[0], "lane": "sched", "commit": "c" * 40}])
    o.steer.acted("merge-r1", "merged 1 lever(s)")
    ids = [steering.lever_id(n) for n in LEVERS]
    with pytest.raises(steering.Conflict, match="being merged"):
        ask(token, "edit", proposal_id="levers-r1", edit={"veto": [ids[0]]})
    with pytest.raises(steering.Conflict, match="being merged"):
        ask(token, "veto", proposal_id="levers-r1")  # it staffs the lever being merged
    ledger.append(RID, "loop", {"kind": "round_done", "round": 1})
    assert ask(token, "edit", proposal_id="levers-r1", edit={"veto": [ids[0]]})  # the round is over
    o.steer.propose_lanes(1, [("port-r0-1", {"lane": "port", "lever": "Port X to Resin"})])
    with pytest.raises(steering.Invalid, match="port lane is not vetoed"):
        ask(token, "veto", proposal_id="lane-port-r0-1")
    with pytest.raises(steering.Invalid, match="no lane"):
        ask(token, "nudge", text="x", target={"lane": "shed"})
    with pytest.raises(steering.Invalid, match="no proposal"):
        ask(token, "nudge", text="x", target={"proposal": "levers-r9"})


# ---- what applied steering does --------------------------------------------------------------------------------------
def test_a_plan_edit_changes_the_spec_the_run_works_to(home):
    _, token = home
    o = FakeOrch()
    plan_proposal(o)
    ask(token, "edit", proposal_id="plan-1", edit={"conc": [4], "candidate": "b", "slo": {"p90_intvty": 40}},
        why="interactive users")
    o.steer.apply_pending()
    p = steering.proposal(RID, "plan-1")
    assert p["status"] == "edited" and p["decided"]["by"] == "owner" and p["content"]["candidate"] == "b"
    assert o.spec.workload.conc == [4] and o.spec.slo.p90_intvty == 40 and o.spec.deployment.candidate == "b"
    eff = p["history"][-1]["effect"]
    assert "concurrency [8] -> [4]" in eff and "the engine phase deploys it" in eff and "re-planned" in eff
    again = steering.effective_spec(RID, RunSpec.model_validate({"model": "openai/gpt-oss-20b", "dry_run": True}))
    assert again.workload.conc == [4] and again.deployment.chosen_by == "operator"  # a resumed orchestrator agrees
    assert any(r["kind"] == "phase_done" and r["phase"] == "plan" for r in ledger.read(RID, "phases"))


def test_veto_and_reorder_levers(home):
    _, token = home
    o = FakeOrch()
    p = levers_proposal(o)
    assert p["content"]["staff"] == [steering.lever_id(LEVERS[0]), steering.lever_id(LEVERS[1])]
    ids = [steering.lever_id(n) for n in LEVERS]
    ask(token, "edit", proposal_id="levers-r1", edit={"veto": [ids[1]], "order": [ids[2]]}, why="CP first")
    o.steer.apply_pending()
    assert o.lever_states()[LEVERS[1]]["status"] == "vetoed"
    restarted = FakeOrch()
    restarted.steer.reap_vetoed()
    assert restarted.stopped == ["sched-r1-1"]  # from the ledger: a restarted orchestrator stops it too
    o.steer.reap_vetoed()
    assert o.stopped == ["sched-r1-1"]  # its agent stopped after the grace period (its branch is the run's to keep)
    o.steer.reap_vetoed()
    assert o.stopped == ["sched-r1-1"]  # once
    stop = [n for n in steering.nudges(RID) if n["target"] == {"agent": "sched-r1-1"}]
    assert stop and stop[0]["text"].startswith("STOP")
    o.set_lever(LEVERS[1], "confirmed")  # a gate finishing after the veto does not reopen it
    assert o.lever_states()[LEVERS[1]]["status"] == "vetoed"
    ranked = [{"lever": n} for n in LEVERS]
    assert [x["lever"] for x in o.steer.order(ranked)] == [LEVERS[2], LEVERS[0], LEVERS[1]]
    v = next(x for x in steering.view(RID)["proposals"] if x["id"] == "levers-r1")
    assert v["content"]["veto"] == [ids[1]] and v["content"]["order"][0] == ids[2]
    ask(token, "edit", proposal_id="levers-r1", edit={"veto": []}, why="changed my mind")  # the whole set: reopen
    o.steer.apply_pending()
    assert o.lever_states()[LEVERS[1]]["status"] == "proposed"


def test_a_nudge_reaches_a_running_agent_at_its_next_lane_tool_call(home, monkeypatch, capsys):
    from arc import lane_tools
    tmp, token = home
    monkeypatch.setattr(lane_tools, "ROOT", tmp)
    o = FakeOrch()
    ledger.append(RID, "agents", {"kind": "agent_start", "agent": "sched-r1-1", "lane": "sched", "lever": LEVERS[1],
                                  "round": 1})
    (tmp / "runs" / RID / "spool" / "sched-r1-1").mkdir(parents=True)
    ask(token, "nudge", text="try a host KV tier before CP", target={"lane": "sched"}, why="long sessions")
    o.steer.apply_pending()
    n = steering.nudges(RID)[0]
    assert n["id"] == "N1" and n["routed_to"] == ["sched-r1-1"] and "sched-r1-1" in n["effect"]
    lane_tools.show_new_direction(RID, "sched-r1-1")
    err = capsys.readouterr().err
    assert "operator direction" in err and "[N1]" in err and "try a host KV tier before CP" in err
    seen = [json.loads(ln) for ln in (tmp / "runs" / RID / "spool" / "sched-r1-1" / "requests.jsonl").read_text()
            .splitlines()]
    assert seen == [{"seq": 1, "cmd": "seen", "args": {"nudges": ["N1"]}, "t": seen[0]["t"]}]
    lane_tools.show_new_direction(RID, "sched-r1-1")
    assert capsys.readouterr().err == ""  # shown once
    brief = o.steer.brief_section({"agent": "sched-r2-1", "lane": "sched", "round": 2}, "LT")
    assert "## Operator direction" in brief and "try a host KV tier before CP" in brief
    assert "try a host KV" not in o.steer.brief_section({"agent": "step-r2-2", "lane": "step", "round": 2}, "LT")


def test_a_paused_run_holds_lane_tool_calls(home, monkeypatch, capsys):
    from arc import lane_tools
    tmp, token = home
    monkeypatch.setattr(lane_tools, "HOLD_S", 0.2)
    o = FakeOrch()
    ask(token, "pause")
    o.steer.apply_pending()
    with pytest.raises(SystemExit) as e:
        lane_tools.before(RID, None, "gate")
    assert e.value.code == lane_tools.PAUSED_RC and json.loads(capsys.readouterr().out)["paused"]
    lane_tools.before(RID, None, "steering")  # steering itself never holds
    ask(token, "resume", why="go on")
    o.steer.apply_pending()
    lane_tools.before(RID, None, "gate")  # resumed: no hold
    eff = [r["effect"] for r in outcomes() if r["kind"] == "steer_applied"]
    assert eff[0].startswith("paused at phase loop") and eff[1].startswith("resumed")


def test_the_checkpoint_holds_while_paused_and_resumes(home):
    import threading
    _, token = home
    o = FakeOrch()
    ask(token, "pause")
    threading.Timer(0.5, lambda: ask(token, "resume")).start()
    o.steer.checkpoint()  # holds until the resume is applied
    assert o.ticks > 3 and o.steer.paused_s >= 0.4 and steering.pause_state(RID) is None
    kinds = [(r["kind"], r.get("summary", "")[:6]) for r in ledger.read(RID, "phases")]
    assert kinds == [("phase_waiting", "paused"), ("phase_running", "resume")]


def test_a_review_window_waits_for_the_owner(home):
    import threading
    _, token = home
    o = FakeOrch(window_s=30)
    threading.Timer(0.3, lambda: ask(token, "approve", proposal_id="plan-1", why="looks right")).start()
    p = plan_proposal(o)
    assert p["status"] == "accepted" and p["decided"]["by"] == "owner" and not p["decided"]["auto"]
    assert p["window"]["s"] == 30 and p["window"]["until"] > 0


# ---- the HTTP API ------------------------------------------------------------------------------------------------
def test_the_steering_api(home, monkeypatch):
    from fastapi.testclient import TestClient

    from arc.launcher import app
    _, token = home
    monkeypatch.setattr(runs, "start", lambda rid: 4242)  # no orchestrator process in a unit test
    monkeypatch.setattr(runs, "pid_alive", lambda pid: False)
    plan_proposal(FakeOrch())
    c, b, h = TestClient(app), f"/v1/runs/{RID}", {"X-Arc-Operator-Token": token}
    g = c.get(f"{b}/proposals").json()
    p = g["proposals"][0]
    assert p["id"] == "plan-1" and p["status"] == "accepted" and "conc" in p["edit_schema"]["properties"]
    assert g["paused"] is False and g["window_s"] == 0 and g["pending"] == [] and g["orchestrator_alive"] is False
    assert isinstance(p["created"], float) and all(isinstance(e["t"], float) for e in p["history"])  # unix seconds
    assert c.get(f"{b}/proposals/plan-1").json()["id"] == "plan-1"
    assert c.get(f"{b}/proposals/plan-9").status_code == 404
    assert c.post(f"{b}/proposals/plan-1/edit", json={"edit": {"conc": [4]}, "by": "owner"}).status_code == 403
    assert c.post(f"{b}/proposals/plan-1/edit", headers=h, json={"edit": {"conc": [4]}, "by": "eve"}).status_code == 403
    bad = {"edit": {"conc": [0]}, "by": "owner"}
    assert c.post(f"{b}/proposals/plan-1/edit", headers=h, json=bad).status_code == 422
    assert c.post(f"{b}/proposals/plan-1/veto", headers=h, json={"by": "owner"}).status_code == 422
    assert c.post(f"{b}/proposals/plan-9/approve", headers=h, json={"by": "owner"}).status_code == 404
    r = c.post(f"{b}/proposals/plan-1/edit", headers=h, json={"edit": {"conc": [4]}, "by": "owner", "why": "w"})
    assert r.status_code == 200 and r.json()["pending"] and "resume the run" in r.json()["note"]
    ledger.append(RID, "phases", {"kind": "phase_start", "phase": "calibration"})
    late = {"edit": {"conc": [2]}, "by": "owner"}
    assert c.post(f"{b}/proposals/plan-1/edit", headers=h, json=late).status_code == 409
    assert c.post(f"{b}/nudge", headers=h, json={"text": "stop chasing the indexer", "by": "owner"}).status_code == 200
    assert c.post(f"{b}/redirect", headers=h, json={"text": "try CP", "target": {"lane": "sched"},
                                                    "by": "lead"}).status_code == 200
    assert c.post(f"{b}/pause", headers=h, json={"by": "owner"}).status_code == 200
    assert c.post(f"{b}/review-window", headers=h, json={"window_s": 600, "by": "owner"}).status_code == 200
    assert c.post(f"{b}/review-window", headers=h, json={"window_s": -5, "by": "owner"}).status_code == 422
    assert [x["action"] for x in c.get(f"{b}/proposals").json()["pending"]] == ["edit", "nudge", "redirect", "pause",
                                                                                 "window"]
    assert c.post(f"{b}/resume").json() == {"ok": True, "pid": 4242}  # unchanged without a body
    assert c.post(f"{b}/resume", json={}).json() == {"ok": True, "pid": 4242}  # or with an empty one (the app's)
    r = c.post(f"{b}/resume", headers=h, json={"by": "owner", "why": "back on"}).json()
    assert r["pid"] == 4242 and r["steer"]["pending"]
    assert c.post(f"{b}/resume", json={"by": "owner"}).status_code == 403
    assert c.post("/v1/runs/nope/pause", headers=h, json={"by": "owner"}).status_code == 404
    assert "/v1/runs/{rid}/proposals" in c.get("/openapi.json").json()["paths"]


def test_a_redirect_waits_for_a_re_plan_and_survives_a_restart(home):
    _, token = home
    o = FakeOrch()
    ask(token, "redirect", text="the indexer is fine; chase decode", why="prefill is at its floor")
    o.steer.apply_pending()
    eff = next(r for r in outcomes() if r["kind"] == "steer_applied")["effect"]
    assert "re-plans first" in eff and "fresh winner pass" in eff
    assert o.steer.redirect and FakeOrch().steer.redirect  # a restarted orchestrator still owes the re-plan
    ledger.append(RID, "phases", {"kind": "phase_done", "phase": "plan", "result": {"redirects": 1}})
    assert not o.steer.redirect
    winner = o.steer.brief_section({"agent": "winner-r2", "lane": "winner", "round": 2}, "LT")
    assert "chase decode" in winner and "a redirect" in winner


# ---- after the re-review -------------------------------------------------------------------------------------------
def test_the_lanes_steering_knows_are_the_runs_own():
    from arc import lane_tools
    assert set(steering.NON_LEVER_LANES) <= set(steering.lanes())
    assert set(steering.lanes()) - set(steering.NON_LEVER_LANES) == set(lane_tools.LEVER_LANES)


def test_a_request_that_fails_after_acting_is_recorded_as_partly_applied(home):
    _, token = home

    class Flaky(FakeOrch):
        def set_lever(self, lever: str, status: str, **kw) -> None:
            if lever == LEVERS[1] and status == "vetoed":
                raise OSError("disk full")
            super().set_lever(lever, status, **kw)

    o = Flaky()
    levers_proposal(o)
    ids = [steering.lever_id(n) for n in LEVERS]
    ask(token, "edit", proposal_id="levers-r1", edit={"veto": [ids[0], ids[1]]}, why="both")
    o.steer.apply_pending()
    out = outcomes()[-1]
    assert out["kind"] == "steer_applied" and out["partial"] and signing.verify(out)
    assert out["effect"].startswith("PARTLY APPLIED, then it could not be applied: OSError: disk full")
    assert out["effect"].endswith(f"What took effect: lever {ids[0]} vetoed")  # the first lever's veto
    assert o.lever_states()[LEVERS[0]]["status"] == "vetoed" and o.lever_states()[LEVERS[1]]["status"] == "proposed"
    assert any("PARTLY APPLIED" in x for x in report())


def test_a_request_that_fails_before_acting_is_refused_and_rolled_back(home):
    _, token = home

    class Broken(FakeOrch):
        def plan_once(self):
            raise OSError("planner crashed")

    o = Broken()
    plan_proposal(o)
    ask(token, "edit", proposal_id="plan-1", edit={"conc": [4]})
    o.steer.apply_pending()
    out = outcomes()[-1]
    assert out["kind"] == "steer_refused" and "OSError: planner crashed" in out["why"]
    assert o.spec.workload.conc == [8]  # the in-memory change is rolled back
    assert steering.proposal(RID, "plan-1")["status"] == "accepted"


def test_the_deployment_is_what_was_fixed_at_the_engine_phase(home):
    def phase(kind, name, **result):
        ledger.append(RID, "phases", {"kind": kind, "phase": name, "result": result})
    phase("phase_done", "plan", chosen="a")
    phase("phase_done", "plan", chosen="b")
    assert steering.deployed_plan(RID) is None  # not started: the planner may pick again
    phase("phase_start", "engine")
    phase("phase_done", "plan", chosen="c")  # later re-plans change nothing
    phase("phase_done", "plan", chosen=None)
    assert steering.deployed_plan(RID)["chosen"] == "b"  # a run from before the record: the last plan before the phase
    assert steering.engine_start_facts(RID, FakeOrch().spec) == {}  # a resume adds nothing


def test_the_engine_phases_own_first_record_carries_the_deployment(home):
    spec = FakeOrch().spec
    for res in ({"chosen": "a", "label": "A", "gpus": 1}, {"error": "the planner was down for an SLO edit"}):
        ledger.append(RID, "phases", {"kind": "phase_done", "phase": "plan", "result": res})
    assert steering.engine_start_facts(RID, spec)["deployment"]["chosen"] == "a"  # a failed re-plan erases nothing
    owners = steering.apply_overlay(spec, {"deployment": {"candidate": "b", "chosen_by": "operator"}})
    facts = steering.engine_start_facts(RID, owners)
    assert facts["deployment"]["chosen"] == "b" and facts["deployment"]["chosen_by"] == "operator"
    assert "None" not in steering.layout_name(facts["deployment"])
    ledger.append(RID, "phases", {"kind": "phase_start", "phase": "engine", **facts})
    ledger.append(RID, "phases", {"kind": "phase_start", "phase": "engine"})  # it died there; a resume starts again
    assert steering.deployed_plan(RID)["chosen"] == "b" and steering.layout_doubt(RID) is None


def test_the_doubt_speaks_for_a_plan_redone_before_the_engine_or_a_pick_the_plan_lost(home):
    plan = {"kind": "phase_done", "phase": "plan", "result": {"chosen": "a"}}
    start = {"kind": "phase_start", "phase": "engine"}
    for r in (plan, start):
        ledger.append(RID, "phases", r)
    f = ledger.ROOT / "runs" / RID / "spec.json"
    f.write_text(json.dumps({"model": "m/m", "deployment": {"candidate": "b"}}))
    assert "may not match" in steering.layout_doubt(RID)  # the pick at launch is not what the plan shows
    f.write_text(json.dumps({"model": "m/m", "deployment": {"candidate": "a"}}))
    assert steering.layout_doubt(RID) is None
    ledger.append("redone", "phases", plan)
    ledger.append("redone", "phases", {**plan, "result": {"error": "x"}})
    ledger.append("redone", "phases", start)
    assert "may not match" in steering.layout_doubt("redone")


def test_a_launch_deployment_without_a_candidate_is_left_alone(home):
    kept = {"chosen": "a", "label": "A"}
    given = {"gpus": 1, "host_kv": True}
    assert steering.keep_deployed({"chosen": "b", "deployment": given}, kept, [])["deployment"] == given
    pinned = steering.keep_deployed({"chosen": "b", "deployment": {"candidate": "b", "host_kv": True}}, kept, [])
    assert pinned["deployment"]["candidate"] == "a" and pinned["deployment"]["host_kv"] is True


def test_an_engine_phase_that_started_without_a_plan_never_gains_one(home):
    ledger.append(RID, "phases", {"kind": "phase_done", "phase": "plan", "result": {"error": "no plan"}})
    ledger.append(RID, "phases", {"kind": "phase_start", "phase": "engine"})
    kept = steering.deployed_plan(RID)
    assert kept is not None and kept["chosen"] is None
    out = steering.keep_deployed({"chosen": "new", "label": "N", "at_slo": {"x": 1}}, kept, [{"id": "new"}])
    assert out["chosen"] is None and out["at_slo"] is None and out["suggested"]["chosen"] == "new"


def test_an_old_pin_is_corrected_wherever_the_plan_is_shown(home):
    for r in ({"kind": "phase_done", "phase": "plan", "result": {"chosen": "a", "label": "A", "gpus": 1}},
              {"kind": "phase_start", "phase": "engine"},
              {"kind": "phase_done", "phase": "plan", "result": {  # what main's pin could record
                  "chosen": "b", "label": "B", "deployment": {"candidate": "b", "label": "B"}}}):
        ledger.append(RID, "phases", r)
    v = runs.plan_view(RID)
    assert v["chosen"] == "a" and v["label"] == "A" and v["deployment"]["candidate"] == "a"
    assert v["suggested"]["chosen"] == "b"
    doubt = steering.layout_doubt(RID)  # it was never saved, so the report says it may not match
    assert "may not match" in doubt and doubt in runs.limits(RID) and doubt in v["errata"]


def test_a_saved_layout_and_an_unsteered_run_raise_no_doubt(home):
    plan = {"kind": "phase_done", "phase": "plan", "result": {"chosen": "a"}}
    ledger.append(RID, "phases", plan)
    ledger.append("old", "phases", plan)
    ledger.append("old", "phases", {"kind": "phase_start", "phase": "engine"})
    assert steering.layout_doubt("old") is None  # an older run nobody steered: nothing could have changed it
    ledger.append(RID, "phases", {"kind": "phase_start", "phase": "engine", "deployment": {"chosen": "a"}})
    ledger.append(RID, "phases", plan)
    assert steering.layout_doubt(RID) is None and not any("may not match" in x for x in runs.limits(RID))


def test_a_refused_request_never_reads_the_spec_file_again(home):
    _, token = home
    o = FakeOrch()
    plan_proposal(o)
    ask(token, "edit", proposal_id="plan-1", edit={"conc": [4]})
    ledger.append(RID, "phases", {"kind": "phase_start", "phase": "calibration"})  # it locks before it is applied
    (o.dir / "spec.json").rename(o.dir / "spec.json.aside")
    o.steer.apply_pending()
    assert outcomes()[-1]["kind"] == "steer_refused"


def test_a_failure_after_the_edit_is_recorded_keeps_the_spec_the_ledger_says(home):
    _, token = home

    class NoteFails(FakeOrch):
        def signed_record(self, stream, kind, **kw):
            out = super().signed_record(stream, kind, **kw)
            if kw.get("status") == "edited":
                raise OSError("the anchor's git lock is stuck")  # the record itself is written
            return out

    o = NoteFails()
    plan_proposal(o)
    ask(token, "edit", proposal_id="plan-1", edit={"conc": [4]})
    o.steer.apply_pending()
    assert outcomes()[-1]["partial"] and steering.proposal(RID, "plan-1")["status"] == "edited"
    assert o.spec.workload.conc == [4]  # as a restarted orchestrator would read it, not rolled back
    launched = RunSpec.model_validate_json((o.dir / "spec.json").read_text())
    assert steering.effective_spec(RID, launched).workload.conc == [4]


def test_a_stop_is_never_swallowed_and_a_replaced_plan_file_is_never_a_clean_refusal(home):
    _, token = home

    class Stops(FakeOrch):
        def plan_once(self):
            raise self.STOP("stop")

    o = Stops()
    plan_proposal(o)
    ask(token, "edit", proposal_id="plan-1", edit={"conc": [4]})
    with pytest.raises(FakeOrch.STOP):
        o.steer.apply_pending()
    assert outcomes() == []  # not answered: the resumed run applies it

    class Replaces(FakeOrch):
        def plan_once(self):
            (self.dir / "artifacts").mkdir(exist_ok=True)
            (self.dir / "artifacts" / "plan.json").write_text("{}")
            raise OSError("after the file")

    Replaces().steer.apply_pending()
    assert outcomes()[-1]["partial"] and "plan.json was replaced" in outcomes()[-1]["effect"]


def test_a_partly_applied_record_sets_no_pause_window_or_redirect(home):
    o = FakeOrch()
    for action in ("pause", "window", "redirect"):
        o.signed_record(steering.OUT, "steer_applied", action=action, by="owner", effect="PARTLY APPLIED",
                        request=action, partial=True)
    assert steering.pause_state(RID) is None and steering.window_s(RID, 7.0) == 7.0 and not o.steer.redirect
    assert sum("PARTLY APPLIED" in x for x in report()) == 3

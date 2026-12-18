"""Steering: the operator's hand on a run that otherwise proceeds on its own (docs/api.md, "Steering").

Zero-handholding is the default. At each decision point the orchestrator records a proposal: the deployment plan
(`plan-<n>`), a loop round's lever ranking (`levers-r<n>`), a lane's staffing (`lane-<agent>`) and a round's merge
(`merge-r<n>`). With no operator input inside the run's review window (spec.steering.window_s, default 0 s) it accepts
the proposal itself. At any time an owner may edit, approve or veto a proposal, nudge the run, a lane or an agent
with free text, pause, resume, redirect (a nudge plus a forced re-plan), or change the review window.

  the API (arc/api_steering.py)   checks the operator token and the owner, validates an edit against the proposal's
                                  schema and the run's state, and appends `steer_requested` to the run's `control`
                                  stream, signed with the operator secret (as arc.review.request_acceptance does)
  the orchestrator (Steering)     at its next checkpoint (Orchestrator.check: before every phase and GPU job, at each
                                  loop round, on every poll while agents work) verifies each pending request and
                                  records `steer_applied` with what it changed, or `steer_refused` with why, signed
                                  with its own key, in `steering`: a stream only the orchestrator writes (arc/anchor.py
                                  byte-checks it, so a record appended by anything else halts the run); only applied
                                  requests act
  lane agents (arc/lane_tools.py) read applied direction from the ledger: new direction is printed on stderr of their
                                  next lane-tool call and acknowledged (`seen`, recorded as agents/nudge_seen); while
                                  the run is paused every lane-tool call holds

Proposals and their status changes are the orchestrator's own stream too, `proposals`. Steering never relaxes a gate:
fidelity, accuracy and review judge every change as before, and an edit the run can no longer honour soundly
(concurrency once the bar is being measured, a layout once the engine is deployed) is refused with the reason.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
import time
import traceback
import uuid

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from arc import accounts, ledger, review, signing
from arc.spec import SLO, RunSpec
from arc.spend import _ts

TYPES = ("plan", "levers", "lane", "merge")
ACTIONS = ("edit", "approve", "veto", "nudge", "pause", "resume", "redirect", "window")
LIVE = ("proposed", "accepted", "edited")  # statuses an operator can still steer
SIGNED_FIELDS = ("rid", "action", "proposal", "edit", "text", "target", "window_s", "by", "why", "nonce")
OUT = "steering"  # the orchestrator's own stream for what it did with each request
OUTCOMES = ("steer_applied", "steer_refused")
TOUCHED = ("levers", OUT, "proposals", "phases", "decisions")  # the streams acting on a request may write
NON_LEVER_LANES = ("port", "winner", "integrate")  # lanes whose agents work on no lever of the ranking
MAX_TEXT = 2000
MAX_WINDOW_S = 24 * 3600
LAYOUT_NOTE = "plan recorded; engine layout unchanged in this version (the engine job does not deploy the plan's " \
              "layout yet)"


class NotFound(LookupError):
    """404: no such proposal."""


class Forbidden(PermissionError):
    """403: no operator token, or a name not on the owners list."""


class Invalid(ValueError):
    """422: the request does not validate against the proposal's schema."""


class Conflict(RuntimeError):
    """409: valid, but the run can no longer honour it (superseded, decided, or locked by what the run has done)."""


# ---- edits, one schema per proposal type ----------------------------------------------------------------------------
class _Edit(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PlanEdit(_Edit):
    candidate: str | None = Field(None, max_length=300, description="a candidate id from the proposal's options")
    conc: list[int] | None = Field(None, min_length=1, max_length=16, description="concurrency points, 1..1024")
    slo: SLO | None = None

    @field_validator("conc")
    @classmethod
    def _conc(cls, v: list[int] | None) -> list[int] | None:
        if v is not None and any(c < 1 or c > 1024 for c in v):
            raise ValueError("conc must be 1..1024")
        return v


class LeversEdit(_Edit):
    order: list[str] | None = Field(None, max_length=50, description="lever ids (or names), first first")
    veto: list[str] | None = Field(None, max_length=50, description="the whole set of this ranking's levers that are "
                                                                     "vetoed: ids (or names) in it close, and a "
                                                                     "vetoed lever left out of it reopens")


class LaneEdit(_Edit):
    brief_note: str | None = Field(None, max_length=MAX_TEXT, description="operator direction added to the brief")
    budget_usd: float | None = Field(None, gt=0, allow_inf_nan=False, description="the agent's model-API budget")


class MergeEdit(_Edit):
    veto: list[str] = Field(..., min_length=1, max_length=50, description="lever ids (or names) not to merge")


EDITS: dict[str, type[_Edit]] = {"plan": PlanEdit, "levers": LeversEdit, "lane": LaneEdit, "merge": MergeEdit}


def edit_schema(kind: str) -> dict:
    """The JSON Schema of an edit to a proposal of this type (the app renders its edit form from it)."""
    return EDITS[kind].model_json_schema()


def lever_id(name: str) -> str:
    """A lever's short, stable id (lever names are sentences)."""
    return "L" + hashlib.sha1(str(name).encode()).hexdigest()[:8]


OPEN_LEVER_STATES = {"proposed", "staffed", "testing", "confirmed", "review_blocked"}


def _lever_key(name: str, playbook_id: str | None) -> tuple[set[str], str]:
    # Ignore punctuation, case, whitespace, underscores and word order without changing ledger IDs.
    return set(re.findall(r"[^\W_]+", name.casefold())), str(playbook_id or "").strip().casefold()


def distinct_levers(items: list[dict], states: dict, *, incoming: bool = False) -> list[dict]:
    """Keep the first equivalent proposal. At intake, already queued proposals also take precedence."""
    seen = [_lever_key(name, st.get("playbook_id")) for name, st in states.items()
            if (st.get("status") == "merged" or st.get("status") in OPEN_LEVER_STATES)
            and (incoming or st.get("status") != "proposed")]
    out = []
    for item in items:
        name = item["lever"]
        tokens, book = _lever_key(name, item.get("playbook_id") or (states.get(name) or {}).get("playbook_id"))
        if not tokens or any((book and book == other_book) or len(tokens & other) >= 0.65 * len(tokens | other)
                             for other, other_book in seen):
            continue
        seen.append((tokens, book))
        out.append(item)
    return out


def _diverse_picks(ranked: list[dict], pinned: set[str], k: int) -> list[dict]:
    """Respect pins and the first choice, then maximize new dimensions, breaking ties by rank."""
    remaining = list(ranked)
    picks = []
    seen = set()

    def dimensions(item: dict) -> set:
        return {(key, item[key]) for key in ("lane", "phase", "playbook_id") if item.get(key)}

    while remaining and len(picks) < k:
        best = remaining[0]
        if picks and best["lever"] not in pinned:
            best = max(remaining, key=lambda item: len(dimensions(item) - seen))
        picks.append(best)
        seen.update(dimensions(best))
        remaining.remove(best)
    return picks


# ---- reading the ledger (the API, the orchestrator and the lane tool share these) ------------------------------------
def _control(rid: str) -> list[tuple[str, dict]]:
    return list(zip(review._shas(rid, "control"), ledger.read(rid, "control")))


def outcomes(rid: str) -> list[dict]:
    """What the orchestrator did with each request (`steer_applied`, `steer_refused`), oldest first."""
    return [r for r in ledger.read(rid, OUT) if r.get("kind") in OUTCOMES]


def requests(rid: str) -> list[dict]:
    """Every steering request, oldest first, with its control sha and its outcome (None while pending)."""
    outcome = {r.get("request"): r for r in outcomes(rid) if not r.get("derived")}
    return [{**r, "sha": sha, "outcome": outcome.get(sha)} for sha, r in _control(rid)
            if r.get("kind") == "steer_requested"]


def applied(rid: str, verify: bool = True) -> list[dict]:
    """The orchestrator's `steer_applied` records, partly applied ones left out (they set no pause, window or
    redirect; the report still lists them). verify=False only where the orchestrator's key is out of reach (a
    lane agent's sandbox masks it); those readers rely on the stream being the orchestrator's alone, which the
    anchor checks byte for byte."""
    return [r for r in outcomes(rid) if r.get("kind") == "steer_applied" and not r.get("partial")
            and (not verify or signing.verify(r))]


def pause_state(rid: str, verify: bool = True) -> dict | None:
    """The applied pause in force, or None."""
    st = None
    for r in applied(rid, verify):
        if r.get("action") == "pause" and st is None:
            st = {"since": r.get("t"), "by": r.get("by"), "why": r.get("why"), "request": r.get("request")}
        elif r.get("action") == "resume":
            st = None
    return st


def window_s(rid: str, default: float) -> float:
    w = [r for r in applied(rid) if r.get("action") == "window"]
    return float(w[-1]["window_s"]) if w else float(default)


def nudges(rid: str, verify: bool = True) -> list[dict]:
    """Applied direction (nudges and redirects), oldest first: {id, text, target, by, why, t, redirect, routed_to}."""
    return [{**r["nudge"], "t": r.get("t"), "by": r.get("by"), "why": r.get("why"), "effect": r.get("effect")}
            for r in applied(rid, verify) if r.get("action") in ("nudge", "redirect") and r.get("nudge")]


def reaches(n: dict, agent: dict) -> bool:
    """Whether direction `n` is meant for this agent (its agent_start record): the whole run, its lane, itself, its
    lever, its staffing proposal, the ranking it was staffed from, or the plan."""
    t = n.get("target") or {}
    if not t:
        return True
    lever = agent.get("lever")
    return (t.get("lane") == agent.get("lane") or t.get("agent") == agent.get("agent")
            or (lever is not None and t.get("lever") in (lever, lever_id(lever)))
            or t.get("proposal") in (f"lane-{agent.get('agent')}", f"levers-r{agent.get('round')}")
            or str(t.get("proposal") or "").startswith("plan-"))


def direction_text(items: list[dict]) -> str:
    return "\n".join(f"- [{n['id']}] from {n.get('by')} at {str(n.get('t', ''))[:19]}"
                     + (f" (to {_target_text(n.get('target'))})" if n.get("target") else " (to the whole run)")
                     + ("; a redirect: the run re-plans" if n.get("redirect") else "") + f": {n['text']}"
                     for n in items)


def _target_text(t: dict | None) -> str:
    if not t:
        return "the whole run"
    k, v = next(iter(t.items()))
    return f"{k} {v}"


def proposals(rid: str) -> list[dict]:
    """Every proposal, oldest first, folded from the `proposals` stream: its current status and content, and its
    history (who decided what, when and why, and what it changed)."""
    out: dict[str, dict] = {}
    for r in ledger.read(rid, "proposals"):
        k, pid = r.get("kind"), r.get("id")
        if k == "proposal":
            out[pid] = {"id": pid, "type": r.get("type"), "round": r.get("round"), "status": "proposed",
                        "content": r.get("content"), "options": r.get("options") or {}, "rationale": r.get("rationale"),
                        "window": {"s": r.get("window_s"), "until": r.get("until")}, "created": r.get("t"),
                        "decided": None, "acted": None,
                        "history": [{"status": "proposed", "t": r.get("t"), "by": "orchestrator", "why": None,
                                     "effect": r.get("rationale")}]}
        elif pid in out and k == "proposal_status":
            p = out[pid]
            p["status"] = r.get("status") or p["status"]
            if r.get("content") is not None:
                p["content"] = r["content"]
            entry = {k2: r.get(k2) for k2 in ("status", "t", "by", "why", "effect", "edit", "request", "auto")}
            p["history"].append(entry)
            if r.get("status") != "superseded":
                p["decided"] = {k2: entry[k2] for k2 in ("by", "t", "why", "auto")}
        elif pid in out and k == "proposal_acted":
            out[pid]["acted"] = {"t": r.get("t"), "summary": r.get("summary")}
    return list(out.values())


def proposal(rid: str, pid: str) -> dict:
    for p in proposals(rid):
        if p["id"] == pid:
            return p
    raise NotFound(f"no proposal {pid!r} in run {rid}")


def plan_overlay(rid: str) -> dict:
    """What accepted operator edits change in the run's spec (slo, workload conc, deployment), merged in order."""
    ov: dict = {}
    for r in ledger.read(rid, "proposals"):
        if r.get("kind") == "proposal_status" and r.get("status") == "edited" and r.get("overlay"):
            for k, v in r["overlay"].items():
                ov[k] = {**ov.get(k, {}), **v} if isinstance(v, dict) and isinstance(ov.get(k), dict) else v
    return ov


def apply_overlay(spec: RunSpec, ov: dict) -> RunSpec:
    """The spec the run works to: spec.json (never changed) with the operator's accepted plan edits."""
    if not ov:
        return spec
    d = spec.model_dump()
    if ov.get("slo"):
        d["slo"] = {**(d.get("slo") or {}), **ov["slo"]}
    if ov.get("conc"):
        d["workload"]["conc"] = list(ov["conc"])
    if ov.get("deployment"):
        d["deployment"] = {**(d.get("deployment") or {}), **ov["deployment"]}
    return RunSpec.model_validate(d)


def effective_spec(rid: str, spec: RunSpec) -> RunSpec:
    return apply_overlay(spec, plan_overlay(rid))


def pins(rid: str) -> list[str]:
    """The operator's lever order (names), from the latest ranking edit that set one."""
    out: list[str] = []
    for r in ledger.read(rid, "proposals"):
        if r.get("kind") == "proposal_status" and r.get("status") == "edited" and r.get("order") is not None:
            out = list(r["order"])
    return out


def _phase_started(rid: str, phase: str) -> bool:
    return any(r.get("kind") == "phase_start" and r.get("phase") == phase for r in ledger.read(rid, "phases"))


LAYOUT = ("chosen", "label", "engine", "gpus", "pools", "chosen_by", "extrapolated")  # what names a deployment


def layout_name(layout: dict) -> str:
    return (f"{layout['gpus']}x " if layout.get("gpus") else "") + str(layout.get("label") or layout.get("chosen"))


def layout_in_force(plan: dict | None, spec: RunSpec) -> dict:
    """The deployment a run goes into the engine phase with: the owner's pick (the spec's), else the plan's, else none
    (`chosen` None). The owner's pick counts even when no plan was recorded for it."""
    plan, dep = plan or {}, spec.deployment
    if dep and dep.candidate and dep.candidate != plan.get("chosen"):
        return {"chosen": dep.candidate, "label": dep.label or f"{dep.candidate} (not a layout the plan knows)",
                "engine": dep.engine, "gpus": dep.gpus, "pools": dep.pools,
                "chosen_by": (dep.model_extra or {}).get("chosen_by") or "user", "extrapolated": None}
    return {k: plan.get(k) for k in LAYOUT}


def _engine_start(phases: list[dict]) -> int | None:
    return next((i for i, r in enumerate(phases)
                 if r.get("kind") == "phase_start" and r.get("phase") == "engine"), None)


def _plans(phases: list[dict]) -> list[dict]:
    return [r.get("result") or {} for r in phases if r.get("kind") == "phase_done" and r.get("phase") == "plan"]


def engine_start_facts(rid: str, spec: RunSpec) -> dict:
    """What the engine's first phase_start record carries: the deployment in force, in that one record, so there is no
    moment when the phase has started and its deployment is not saved. A later start (a resume) carries nothing."""
    phases = ledger.read(rid, "phases")
    if _engine_start(phases) is not None:
        return {}
    last = next((p for p in reversed(_plans(phases)) if p.get("chosen")), None)  # a failed re-plan erases nothing
    return {"deployment": layout_in_force(last, spec)}


def layout_switch(rid: str) -> dict | None:
    """The layout the run switched to after it passed the gate (arc/decider.py), or None: never switched, or switched back."""
    last = next((r for r in reversed(ledger.read(rid, "decide")) if r.get("kind") in ("layout_adopted", "layout_rolled_back")), None)
    return last["deployment"] if last and last["kind"] == "layout_adopted" else None


def deployed_plan(rid: str) -> dict | None:
    """The deployment recorded for the engine phase: None before that phase starts, and `chosen` None when it started
    with none. A run from before the phase's first record carried it has the last plan before the phase."""
    phases = ledger.read(rid, "phases")
    start = _engine_start(phases)
    if start is None:
        return None
    switched = layout_switch(rid)
    if switched:
        return switched
    if "deployment" in phases[start]:
        return phases[start]["deployment"]
    last = next((p for p in reversed(_plans(phases[:start])) if p.get("chosen")), None)
    return {k: (last or {}).get(k) for k in LAYOUT}


def layout_doubt(rid: str) -> str | None:
    """Why a run's recorded layout may not be the one its engine phase started with, or None. Runs from before the
    layout was saved at that phase fall back on their plan records, which a re-plan or an owner's pick could belie."""
    phases = ledger.read(rid, "phases")
    start = _engine_start(phases)
    if start is None or "deployment" in phases[start]:
        return None
    try:
        launched = json.loads((ledger.ROOT / "runs" / rid / "spec.json").read_text())
    except (OSError, ValueError):
        launched = {}
    pick = (launched.get("deployment") or {}).get("candidate")
    chosen = (deployed_plan(rid) or {}).get("chosen")
    if len(_plans(phases)) <= 1 and not plan_overlay(rid) and (not pick or pick == chosen):
        return None
    return ("The recorded deployment layout may not match the one the engine phase started with: this run did not save "
            "it then, and its plan was edited or recomputed, or differs from the layout picked at launch.")


def keep_deployed(plan: dict, kept: dict | None, cands: list[dict]) -> dict:
    """A plan as it may be recorded or shown once the engine phase has started: it names the deployment `kept`, and
    what the planner picks now is `suggested`. `cands`: that same plan's candidates. A failed plan predicts nothing."""
    if kept is None:
        return plan
    out, failed = dict(plan), bool(plan.get("error"))
    dep = plan.get("deployment")
    if dep and dep.get("candidate") and dep["candidate"] != kept["chosen"]:  # its other fields stay as given
        out["deployment"] = {**dep, "candidate": kept["chosen"], **{k: kept.get(k) for k in LAYOUT if k != "chosen"}}
    if plan.get("chosen") == kept["chosen"] and not failed:
        return {**out, "chosen_by": kept.get("chosen_by")}
    now = None if failed else next((c for c in cands if c.get("id") == kept["chosen"]), None)
    return {**out, **{k: kept.get(k) for k in LAYOUT}, "at_slo": (now or {}).get("at_slo"), "kept_deployed": True,
            "on_new_list": None if failed or not kept["chosen"] else now is not None,
            "suggested": {k: plan.get(k) for k in ("chosen", "label", "engine", "gpus", "pools", "at_slo")}
            if plan.get("chosen") and not failed else plan.get("suggested")}


def _lever_status(rid: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for r in ledger.read(rid, "levers"):
        name = r.get("lever") or r.get("id")   # lane I-b's records name the lever "id" (Dec 2); a record with neither is skipped
        if r.get("status") and name:
            out[name] = r["status"]
    return out


def merging(rid: str) -> dict[str, str]:
    """Levers a merge is under way for (lever -> its merge proposal): from the merge until its round ends, its
    integration gate decides them, and the owner can no longer veto them."""
    ended = {r.get("round") for r in ledger.read(rid, "loop")
             if r.get("kind") in ("round_done", "integration_aborted")}  # an aborted round's merges were reverted
    return {n: p["id"] for p in proposals(rid) if p["type"] == "merge" and p.get("acted")
            and p.get("round") not in ended for n in _proposal_levers(p)}


def _not_merging(rid: str, names: list[str]) -> None:
    busy = merging(rid)
    for n in names:
        if n in busy:
            raise Conflict(f"lever {lever_id(n)} is being merged ({busy[n]}): its integration gate decides it; steer "
                           f"the next ranking instead")


def view(rid: str, default_window: float = 0.0) -> dict:
    """GET /v1/runs/{id}/proposals: every proposal with its edit schema, the pause, the window, pending requests and
    the direction given. Times are unix seconds, as everywhere in the API."""
    ps = proposals(rid)
    status = _lever_status(rid)
    locked = [f for f, ph in (("conc", "calibration"), ("candidate", "engine")) if _phase_started(rid, ph)]
    for p in ps:
        p["edit_schema"] = edit_schema(p["type"]) if p["type"] in EDITS else None
        c = p["content"] = dict(p["content"] or {})
        if p["type"] in ("levers", "merge"):  # each lever's status now, and the ranking's order and vetoed set
            c["levers"] = [{**x, "status": status.get(x["lever"], x.get("status"))} for x in c.get("levers") or []]
            c["order"] = [x["id"] for x in c["levers"]]
            c["veto"] = [x["id"] for x in c["levers"] if x["status"] == "vetoed"]
        elif p["type"] == "plan":
            c["locked"] = locked
        p["created"] = _ts(p["created"])
        for e in p["history"] + [x for x in (p["decided"], p["acted"]) if x]:
            e["t"] = _ts(e.get("t"))
    pend = [{k: (_ts(r.get(k)) if k == "t" else r.get(k))
             for k in ("sha", "t", "action", "proposal", "edit", "text", "target", "window_s", "by", "why")}
            for r in requests(rid) if r["outcome"] is None]
    seen: dict[str, list[dict]] = {}
    for r in ledger.read(rid, "agents"):
        if r.get("kind") == "nudge_seen":
            for nid in r.get("nudges") or []:
                seen.setdefault(nid, []).append({"agent": r.get("agent"), "t": _ts(r.get("t"))})
    ns = [{**n, "t": _ts(n.get("t")), "seen_by": seen.get(n["id"], [])} for n in nudges(rid)]
    pause = pause_state(rid)
    return {"proposals": ps, "paused": pause is not None, "pause": pause and {**pause, "since": _ts(pause["since"])},
            "window_s": window_s(rid, default_window), "pending": pend, "nudges": ns,
            "refused": [{"request": r.get("request"), "t": _ts(r.get("t")), "why": r.get("why")}
                        for r in outcomes(rid) if r.get("kind") == "steer_refused"]}


def _proposal_levers(p: dict) -> list[str]:
    c = p.get("content") or {}
    if p["type"] in ("levers", "merge"):
        return [x["lever"] for x in c.get("levers") or [] if isinstance(x, dict) and x.get("lever")]
    if p["type"] == "lane" and c.get("lever"):
        return [c["lever"]]
    return []


def resolve_levers(p: dict, refs: list[str]) -> list[str]:
    """Lever names for ids or names, each one in the proposal; otherwise Invalid."""
    names = _proposal_levers(p)
    by_id = {lever_id(n): n for n in names}
    out = []
    for ref in refs:
        n = by_id.get(ref) or (ref if ref in names else None)
        if n is None:
            raise Invalid(f"{ref!r} is not a lever of {p['id']} (its levers: {sorted(by_id)})")
        if n not in out:
            out.append(n)
    return out


# ---- validation (the API before it signs, the orchestrator again before it acts) -----------------------------------
def validate_edit(rid: str, p: dict, edit: dict | None) -> dict:
    """The edit, normalized, if this proposal can take it now. Invalid (422) or Conflict (409) otherwise."""
    if p["status"] not in LIVE:
        raise Conflict(f"{p['id']} is {p['status']}: steer the current proposal instead")
    if p["type"] not in EDITS:
        raise Invalid(f"{p['id']} takes no edits")
    try:
        e = EDITS[p["type"]].model_validate(edit or {})
    except ValidationError as ex:
        raise Invalid("; ".join(f"{'.'.join(map(str, x['loc'])) or 'edit'}: {x['msg']}" for x in ex.errors())) from ex
    out = e.model_dump(exclude_none=True)
    if not out:
        raise Invalid("the edit changes nothing")
    opts = p.get("options") or {}
    if p["type"] == "plan":
        if "candidate" in out and out["candidate"] not in {c.get("id") for c in opts.get("candidates") or []}:
            raise Invalid(f"candidate {out['candidate']!r} is not one of this plan's candidates")
        if "candidate" in out and _phase_started(rid, "engine"):
            raise Conflict("the engine is already deployed and measured on this plan's layout; a new layout now would "
                           "compare gates across layouts: launch a new run with this candidate")
        if "conc" in out and _phase_started(rid, "calibration"):
            raise Conflict("the bar is measured at this run's concurrency points; new points now would compare against "
                           "a bar that was never measured there: launch a new run with them")
        if "slo" in out:
            out["slo"] = e.slo.model_dump()
    elif p["type"] in ("levers", "merge"):
        if p["type"] == "merge" and p.get("acted"):
            raise Conflict(f"{p['id']} has merged already")
        status = _lever_status(rid)
        for key in ("order", "veto"):
            if key in out:
                out[key] = resolve_levers(p, out[key])
        for n in out.get("veto", []):
            if status.get(n) == "merged":
                raise Conflict(f"lever {lever_id(n)} is merged already")
        _not_merging(rid, [n for n in out.get("veto", []) if status.get(n) != "vetoed"])
    elif p["type"] == "lane":
        cap = float((p.get("content") or {}).get("budget_usd") or 0)
        if "budget_usd" in out:
            if p.get("acted"):
                raise Conflict(f"{p['id']}'s agent started with ${cap:g}; its budget is fixed once it runs")
            if out["budget_usd"] > cap:
                raise Invalid(f"budget_usd can lower this lane's budget (at most ${cap:g}); raising it is not "
                              f"supported in this version")
    return out


def validate_veto(rid: str, p: dict) -> None:
    if p["status"] not in LIVE:
        raise Conflict(f"{p['id']} is {p['status']}: steer the current proposal instead")
    if p["type"] == "plan":
        raise Invalid("a plan is not vetoed: edit it (candidate, conc, slo) or redirect the run")
    if p["type"] == "merge" and p.get("acted"):
        raise Conflict(f"{p['id']} has merged already")
    c = p.get("content") or {}
    if p["type"] == "lane":
        if c.get("lane") in NON_LEVER_LANES:
            raise Invalid(f"the {c.get('lane')} lane is not vetoed (the port brings the engine up, the winner pass "
                          f"proposes levers): nudge it, or stop the run")
        _not_merging(rid, [c["lever"]] if c.get("lever") else [])
    if p["type"] == "levers":
        staff = set(c.get("staff") or [])
        _not_merging(rid, [x["lever"] for x in c.get("levers") or [] if x.get("id") in staff])


def lanes() -> tuple[str, ...]:
    """Every lane a run can staff (arc/agents.py LANES). Imported here, not at the top: the lane tool imports this
    module inside agents' sandboxes and needs none of arc.agents."""
    from arc.agents import LANES
    return tuple(LANES)


def validate_target(rid: str, target) -> dict | None:
    if target in (None, {}, "run"):
        return None
    if not isinstance(target, dict) or len(target) != 1:
        raise Invalid('target is one of {"lane": ...}, {"agent": ...}, {"lever": ...}, {"proposal": ...}, or absent '
                      'for the whole run')
    (k, v), = target.items()
    if k not in ("lane", "agent", "lever", "proposal") or not isinstance(v, str) or not v.strip() or len(v) > 300:
        raise Invalid(f"unknown target {target!r}")
    if k == "proposal" and v not in {p["id"] for p in proposals(rid)}:
        raise Invalid(f"no proposal {v!r} in this run")
    if k == "lane" and v not in lanes():
        raise Invalid(f"no lane {v!r} (lanes: {', '.join(lanes())})")
    if k == "agent" and not any(r.get("kind") == "agent_start" and r.get("agent") == v
                                for r in ledger.read(rid, "agents")):
        raise Invalid(f"no agent {v!r} in this run")
    return {k: v.strip()}


# ---- requests (the API side) ------------------------------------------------------------------------------------
def request(rid: str, action: str, *, by: str, why: str = "", token: str = "", proposal_id: str | None = None,
            edit: dict | None = None, text: str | None = None, target=None, window: float | None = None) -> str:
    """An owner's steering request: checked (token, owner, schema, state), signed with the operator secret and
    queued in `control` for the orchestrator. Returns the record's sha."""
    try:  # a signed-in member (the API checked the role), or the operator token and an owner's name
        by = accounts.authorise(token, by, "steering")
    except PermissionError as e:
        raise Forbidden(str(e)) from e
    secret = review.operator_secret()
    if not secret:
        raise Forbidden("the operator secret is missing: steering requests can't be signed")
    if action not in ACTIONS:
        raise Invalid(f"unknown action {action!r}")
    why = str(why or "").strip()[:500]
    if action in ("edit", "approve", "veto"):
        p = proposal(rid, str(proposal_id))
        if action == "edit":
            edit = validate_edit(rid, p, edit)
        elif action == "veto":
            validate_veto(rid, p)
        elif p["status"] not in LIVE:
            raise Conflict(f"{p['id']} is {p['status']}: steer the current proposal instead")
    if action in ("nudge", "redirect"):
        text = str(text or "").strip()
        if not text or len(text) > MAX_TEXT:
            raise Invalid(f"a {action} needs text (at most {MAX_TEXT} characters)")
        target = validate_target(rid, target)
    if action == "window":
        if window is None or not (isinstance(window, (int, float)) and math.isfinite(window)
                                  and 0 <= window <= MAX_WINDOW_S):
            raise Invalid(f"window_s must be 0..{MAX_WINDOW_S} seconds")
        window = float(window)
    body = {"rid": rid, "action": action, "proposal": proposal_id if action in ("edit", "approve", "veto") else None,
            "edit": edit if action == "edit" else None, "text": text if action in ("nudge", "redirect") else None,
            "target": target if action in ("nudge", "redirect") else None,
            "window_s": window if action == "window" else None, "by": by, "why": why, "nonce": uuid.uuid4().hex}
    actor = ledger.ACTOR.get() or {}
    body.update(accounts.signed_actor({"actor": actor}))  # a member actor is signed; a legacy one is only said
    what = {"edit": f"edit {proposal_id}", "approve": f"approve {proposal_id}", "veto": f"veto {proposal_id}",
            "window": f"set the review window to {window:g} s" if window is not None else ""}.get(action, action)
    return ledger.append(rid, "control", {"kind": "steer_requested", **body, "mac": review._mac(secret, body),
                                          **({"actor": actor} if actor and "actor" not in body else {}),
                                          "summary": f"{by} asks to {what}" + (f": {why}" if why else "")})


# ---- the report -------------------------------------------------------------------------------------------------
def intervention_lines(ctl: list[dict], steer: list[dict]) -> list[str]:
    """The report's lines for steering (`ctl`: the control stream, `steer`: the steering stream): every applied act
    (who, when, what it changed, why), every refused request (with why) and every request still pending, in the
    order the orchestrator answered them, citing the records. Direction the run derived from an act (a vetoed agent's
    stop direction, a running lane's brief note) is part of that act's line."""
    out = []
    asked = {r.get("nonce"): i for i, r in enumerate(ctl) if r.get("kind") == "steer_requested"}
    for i, r in enumerate(steer):
        k, cite = r.get("kind"), f"control#{asked.get(r.get('nonce'), '?')}, steering#{i}"
        if k == "steer_applied" and not r.get("derived"):
            what = r.get("action") + (f" {r['proposal']}" if r.get("proposal") else "")
            out.append(f"{str(r.get('t', ''))[:19]} {r.get('by')} {what}: {r.get('effect')}"
                       + f" (why: {r.get('why') or 'not given'}; ledger: {cite}"
                       + ("" if signing.verify(r) else "; NOT signed by the orchestrator") + ")")
        elif k == "steer_refused":
            out.append(f"{str(r.get('t', ''))[:19]} refused a steering request: {r.get('why')} (ledger: {cite})")
    answered = {r.get("nonce") for r in steer if r.get("kind") in OUTCOMES}
    for i, r in enumerate(ctl):
        if r.get("kind") == "steer_requested" and r.get("nonce") not in answered:
            out.append(f"{str(r.get('t', ''))[:19]} pending: {r.get('summary')} (ledger: control#{i}; the "
                       f"orchestrator applies it at its next checkpoint)")
    return out


# ---- the orchestrator's side ------------------------------------------------------------------------------------
class Steering:
    """Applies verified steering at the orchestrator's checkpoints and records the proposals it decides on. Every
    effect goes through the orchestrator's own methods (orch: arc.orchestrator.Orchestrator)."""

    def __init__(self, orch):
        self.o = orch
        self.rid = orch.rid
        self.paused_s = 0.0  # time held by a pause in this process: agents' time limits leave it out
        self.plan_dirty = False  # a plan edit landed inside the plan's own review window
        self.stopped: set[str] = set()  # vetoed agents this process has stopped

    # ---- records ----------------------------------------------------------------------------------------------------
    @property
    def redirect(self) -> bool:
        """A redirect the run has not re-planned for yet (it waits for the next loop round; it survives a restart)."""
        done = [(r.get("result") or {}).get("redirects") or 0 for r in ledger.read(self.rid, "phases")
                if r.get("kind") == "phase_done" and r.get("phase") == "plan"]
        return self.redirects() > max(done or [0])

    def redirects(self) -> int:
        return sum(1 for r in applied(self.rid) if r.get("action") == "redirect")

    def window(self) -> float:
        return window_s(self.rid, self.o.spec.steering.window_s)

    def get(self, pid: str) -> dict:
        return proposal(self.rid, pid)

    def status(self, pid: str, status: str, by: str, why: str, effect: str, **kw) -> None:
        self.o.signed_record("proposals", "proposal_status", id=pid, status=status, by=by, why=why, effect=effect,
                             summary=f"{pid} {status} by {by}: {effect}"[:300], **kw)

    def acted(self, pid: str, summary: str) -> None:
        self.o.signed_record("proposals", "proposal_acted", id=pid, summary=summary[:300])

    def propose(self, items: list[dict]) -> list[dict]:
        """Record proposals ({id, type, round, content, options, rationale}), give the owner the review window on
        all of them at once, and accept those nobody decided. Returns them as decided."""
        w = self.window()
        until = time.time() + w
        for it in items:
            self.o.signed_record("proposals", "proposal", **it, window_s=w, until=until,
                                 summary=f"{it['id']}: {it['rationale']}"[:300])
        ids = [it["id"] for it in items]
        if w:
            self.o.rec("phases", "phase_waiting", phase=self.o.current,
                       summary=f"waiting up to {w:g} s for the owner on {', '.join(ids)[:200]}; then it goes ahead")
        while any(self.get(i)["status"] == "proposed" for i in ids):
            if pause_state(self.rid):  # a pause holds the window open: it runs on after the resume
                t0 = time.time()
                self.hold()
                until += time.time() - t0
                continue
            if not w or time.time() >= until:
                break
            self.o.hold_tick()
            self.apply_pending()
            self.reap_vetoed()
            time.sleep(self.o.poll)
        if w:
            self.o.rec("phases", "phase_running", phase=self.o.current,
                       summary=f"going ahead with {', '.join(ids)}"[:300])
        for i in ids:
            if self.get(i)["status"] == "proposed":
                self.status(i, "accepted", by="orchestrator", auto=True,
                            why=(f"no operator input in the {w:g} s review window" if w else
                                 "zero-handholding default: review window 0 s"), effect="accepted as proposed")
        return [self.get(i) for i in ids]

    # ---- the decision points ----------------------------------------------------------------------------------------
    def propose_plan(self, res: dict, summary: str) -> tuple[dict, str]:
        """The plan as `plan-<n>` (a redirect's re-plan supersedes the last). An edit inside the window re-plans."""
        if not res.get("chosen"):  # the planner failed or nothing fits: nothing to choose between
            return res, summary
        try:
            plan = json.loads((self.o.dir / "artifacts" / "plan.json").read_text())
        except (OSError, ValueError):
            plan = {}
        pid = f"plan-{1 + sum(1 for p in proposals(self.rid) if p['type'] == 'plan')}"
        self.propose([{"id": pid, "type": "plan", "round": None, "content": plan_content(res, self.o.spec),
                       "options": plan_options(plan), "rationale": summary[:600]}])
        self.supersede("plan", pid)
        if self.plan_dirty:
            self.plan_dirty = False
            res, summary = self.o.plan_once()
            summary = f"re-planned on the owner's edit: {summary}"
        return res, summary

    def propose_levers(self, round_no: int, ranked: list[dict], k: int) -> list[dict]:
        """The round's ranking as `levers-r<n>`: the top of it with predicted gains, and the k it staffs. Returns
        the picks as decided (an edit or veto inside the window changes them)."""
        def select(states: dict, order: list[str]) -> tuple[list[dict], list[dict]]:
            eligible = [x for x in reorder(ranked, order) if (states.get(x["lever"]) or {}).get("status") == "proposed"]
            unique = distinct_levers(eligible, states)
            return unique, _diverse_picks(unique, set(order), k)

        states, order = self.o.lever_states(), pins(self.rid)
        unique, picks = select(states, order)
        # A diverse pick may be outside the preview. Always show it so the owner can veto it.
        top = unique[:12] + [x for x in picks if x not in unique[:12]]
        pinned = set(order)
        why = {x["lever"]: str((states.get(x["lever"]) or {}).get("evidence") or "")[:400] or
               f"proposed by {x.get('source')}" for x in top}
        content = {"levers": [{"id": lever_id(x["lever"]), "lever": x["lever"], "lane": x.get("lane"),
                               "phase": x.get("phase"), "regime": x.get("regime"),
                               "expected_gain_pct": x.get("expected_gain_pct"), "why": why[x["lever"]],
                               "priority_score": x.get("priority_score"), "playbook_id": x.get("playbook_id"),
                               "source": x.get("source"), "status": x.get("status"), "pinned": x["lever"] in pinned}
                              for x in top],
                   "staff": [lever_id(x["lever"]) for x in picks], "k": k}
        rationale = (f"round {round_no}: {len(unique)} distinct levers; staffing {len(picks)} by operator order, "
                     "priority and diversity of lane, phase and playbook")
        p = self.propose([{"id": f"levers-r{round_no}", "type": "levers", "round": round_no, "content": content,
                           "options": {}, "rationale": rationale}])[0]
        self.supersede("levers", p["id"])
        if p["status"] == "vetoed":
            return []
        return select(self.o.lever_states(), pins(self.rid))[1]

    def propose_lanes(self, round_no: int, picks: list[tuple[str, dict]]) -> list[tuple[str, dict]]:
        """Each lane's staffing as `lane-<agent>`: its lever, brief and model-API budget. Returns the picks that go
        ahead, with the owner's budget and brief note."""
        items = [{"id": f"lane-{name}", "type": "lane", "round": round_no, "options": {},
                  "content": {"agent": name, "lane": pk["lane"], "lever": pk.get("lever"),
                              "budget_usd": self.o.meter.cap_for(name),
                              "max_iterations": self.o.spec.lanes.max_iterations,
                              "brief_note": pk.get("brief_note")},
                  "rationale": f"staff {name} ({pk['lane']}) on: {str(pk.get('lever'))[:200]}"} for name, pk in picks]
        decided = self.propose(items) if items else []
        out = []
        for (name, pk), p in zip(picks, decided):
            if p["status"] != "vetoed":
                c = p["content"] or {}
                out.append((name, {**pk, "budget_usd": c.get("budget_usd") or pk.get("budget_usd"),
                                   "brief_note": c.get("brief_note") if c.get("brief_note") is not None else pk.get("brief_note")}))
        return out

    def propose_merge(self, round_no: int, confirmed: list[dict], pid: str | None = None) -> list[dict]:
        """The round's merge as `merge-r<n>`: the confirmed, review-clear levers and their commits. Returns those the
        owner did not hold back."""
        content = {"levers": [{"id": lever_id(v["lever"]), "lever": v["lever"], "lane": v.get("lane"),
                               "commit": v.get("commit"), "agent": v.get("agent"), "status": "confirmed",
                               "why": str(v.get("reason") or "")[:300]} for v in confirmed]}
        self.propose([{"id": pid or f"merge-r{round_no}", "type": "merge", "round": round_no, "content": content,
                       "options": {}, "rationale": f"round {round_no}: merge {len(confirmed)} confirmed, review-clear "
                                                   f"lever(s), then gate the combination"}])
        states = self.o.lever_states()
        return [v for v in confirmed if (states.get(v["lever"]) or {}).get("status") != "vetoed"]

    def supersede(self, kind: str, keep: str) -> None:
        for p in proposals(self.rid):
            if p["type"] == kind and p["id"] != keep and p["status"] in LIVE:
                self.status(p["id"], "superseded", by="orchestrator", why=f"superseded by {keep}",
                            effect=f"superseded by {keep}")

    # ---- the checkpoint ---------------------------------------------------------------------------------------------
    def checkpoint(self) -> None:
        """Apply verified steering, stop vetoed agents whose grace is over, and hold while paused."""
        self.apply_pending()
        self.reap_vetoed()
        if pause_state(self.rid):
            self.hold()

    def hold(self) -> None:
        st = pause_state(self.rid) or {}
        t0 = time.time()
        self.o.rec("phases", "phase_waiting", phase=self.o.current,
                   summary=f"paused by {st.get('by')}" + (f" ({st.get('why')})" if st.get("why") else "")
                   + ": nothing new starts; running GPU jobs finish; agents hold at their next lane-tool call")
        self.o.log(f"paused by {st.get('by')}")
        while pause_state(self.rid):
            self.o.hold_tick()
            time.sleep(self.o.poll)
            self.apply_pending()
            self.reap_vetoed()
        self.paused_s += time.time() - t0
        self.o.rec("phases", "phase_running", phase=self.o.current,
                   summary=f"resumed after {(time.time() - t0) / 60:.1f} min paused")
        self.o.log("resumed")

    def apply_pending(self) -> None:
        """Verify and act on every steering request not yet recorded: a request counts only if the operator secret
        signed it for this run, its owner is on the list and its nonce is new."""
        secret, owners = review.operator_secret(), review.owners()
        done = {r.get("request") for r in outcomes(self.rid) if not r.get("derived")}
        nonces: set[str] = set()
        for sha, r in _control(self.rid):
            if r.get("kind") != "steer_requested":
                continue
            body = {**{k: r.get(k) for k in SIGNED_FIELDS}, **accounts.signed_actor(r)}
            nonce = str(body["nonce"] or "")  # anything in a record may be forged: compare as text, never trust types
            if sha in done:
                nonces.add(nonce)
                continue
            why = None
            mac = str(r.get("mac") or "").encode()
            if not secret or not hmac.compare_digest(mac, review._mac(secret, body).encode()):
                why = "the operator signature does not verify (unsigned or forged)"
            elif body["rid"] != self.rid:
                why = f"signed for another run ({body['rid']})"
            elif body["by"] not in owners:
                why = f"{body['by']!r} is not on the owners list"
            elif body.get("actor") and body["actor"].get("name") != body["by"]:
                why = "signed by one member in another's name"
            elif not nonce or nonce in nonces:
                why = "a replay of an earlier request"
            nonces.add(nonce)
            if why is None:
                effect, extra, why = self.attempt(sha, body)
                if effect is not None:
                    what = body["action"] + (f" {body['proposal']}" if body["proposal"] else "")
                    self.o.signed_record(OUT, "steer_applied", request=sha, nonce=nonce,
                                         action=body["action"], proposal=body["proposal"], by=body["by"],
                                         why=body["why"], effect=effect,
                                         summary=f"{body['by']}: {what}: {effect}"[:300], **extra)
                    self.o.log(f"steering applied: {body['action']} by {body['by']}: {effect[:200]}")
                    continue
            self.o.signed_record(OUT, "steer_refused", request=sha, nonce=nonce, why=why,
                                 summary=f"refused a steering request: {why}"[:300])
            self.o.log(f"steering refused: {why}")

    # ---- acting -----------------------------------------------------------------------------------------------------
    def attempt(self, sha: str, b: dict) -> tuple[str | None, dict, str | None]:
        """Act on one verified request; an error in it does not end the run (a stop of the run still does). Returns
        (effect, extra, None) when it applied; (None, {}, why) when it failed having changed nothing, a clean refusal;
        (effect, extra, why) when it failed after changing something that is never undone (a record, the plan file):
        the effect then says it was partly applied and what did take effect. After a failure the spec in memory is
        what the ledger says, never a snapshot that a written edit has overtaken."""
        spec, dirty, plan_file = self.o.spec, self.plan_dirty, self.o.dir / "artifacts" / "plan.json"
        before = plan_file.stat().st_mtime_ns if plan_file.exists() else None
        marks = {stream: len(ledger.read(self.rid, stream)) for stream in TOUCHED}
        try:
            effect, extra = self.apply(sha, b)
            return effect, extra, None
        except (Invalid, Conflict, NotFound) as e:
            why = f"no longer applies: {e}"
        except self.o.STOP:
            raise
        except Exception as e:  # noqa: BLE001 - a request must never take the run down
            why = f"could not be applied: {type(e).__name__}: {e}"[:400]
            self.o.log(f"steering request {sha[:12]} failed: {traceback.format_exc()[-1500:]}")
        wrote = [r for stream, n in marks.items() for r in ledger.read(self.rid, stream)[n:]]
        if self.o.spec is not spec:
            launched = RunSpec.model_validate_json((self.o.dir / "spec.json").read_text())
            self.o.spec = effective_spec(self.rid, launched)
        self.plan_dirty = dirty or (self.o.result("plan") is None and any(r.get("overlay") for r in wrote))
        said = [str(r.get("summary") or (f"lever {lever_id(r['lever'])} {r.get('status')}" if r.get("lever")
                                         else r.get("kind"))) for r in wrote]
        if (plan_file.stat().st_mtime_ns if plan_file.exists() else None) != before:
            said.append("artifacts/plan.json was replaced (the previous one is kept beside it)")
        if not said:
            return None, {}, why
        did = "; ".join(said)
        return f"PARTLY APPLIED, then it {why}. What took effect: {did}"[:1500], {"partial": True}, why

    def apply(self, sha: str, b: dict) -> tuple[str, dict]:
        """Act on one verified request; returns (what it changed, extra fields for the record)."""
        a, by, why = b["action"], b["by"], b["why"] or ""
        if a in ("edit", "approve", "veto"):
            p = self.get(b["proposal"])
            if a == "edit":
                edit = validate_edit(self.rid, p, b["edit"])
                return getattr(self, f"edit_{p['type']}")(p, edit, sha, by, why), {}
            if a == "veto":
                validate_veto(self.rid, p)
                return getattr(self, f"veto_{p['type']}")(p, sha, by, why), {}
            if p["status"] not in LIVE:
                raise Conflict(f"{p['id']} is {p['status']}")
            effect = "approved" + ("; its review window ends" if p["status"] == "proposed" else " (it stands)")
            self.status(p["id"], "accepted" if p["status"] == "proposed" else p["status"], by, why, effect,
                        request=sha)
            return effect, {}
        if a in ("nudge", "redirect"):
            return self.nudge(b, redirect=a == "redirect")
        if a == "pause":
            if pause_state(self.rid):
                return "already paused: no change", {}
            live = self.o.live_agents()
            who = f" ({', '.join(live)})" if live else ""
            return (f"paused at {self.o.where()}: nothing new starts; running GPU jobs finish and are recorded; "
                    f"{len(live)} agent(s) hold at their next lane-tool call{who}"), {}
        if a == "resume":
            st = pause_state(self.rid)
            return ("not paused: no change" if not st else f"resumed (paused since {str(st['since'])[:19]})"), {}
        old = self.window()
        return (f"review window {old:g} s -> {b['window_s']:g} s: later proposals wait that long for the operator "
                f"before they are accepted"), {"window_s": b["window_s"]}

    def nudge(self, b: dict, redirect: bool) -> tuple[str, dict]:
        n = {"id": f"N{len(nudges(self.rid)) + 1}", "text": b["text"], "target": b["target"], "redirect": redirect}
        live = [a for a in self.o.live_agent_records() if reaches(n, a)]
        n["routed_to"] = [a["agent"] for a in live]
        t = b["target"] or {}
        future = {"lane": f"every later {t.get('lane')} agent's brief",
                  "lever": "the brief of any later agent on that lever",
                  "proposal": f"the brief of any later agent {t.get('proposal')} covers"}
        effect = (f"direction {n['id']} goes to {', '.join(n['routed_to'])} at the next lane-tool call" if live
                  else f"direction {n['id']}: no agent it targets is running now")
        if not t:
            effect += "; later, every agent's brief (the next winner pass included)"
        elif next(iter(t)) in future:
            effect += f"; later, {future[next(iter(t))]}"
        if redirect:
            effect += ("; the next loop round re-plans first: the plan is recomputed, a fresh winner pass proposes "
                       "levers with this direction, then the levers are re-ranked")
        elif not t or str(t.get("proposal") or "").startswith("plan-"):
            effect += "; the planner takes structured edits only, so the plan's numbers do not change from text"
        return effect, {"nudge": n}

    # plan --------------------------------------------------------------------------------------------------------
    def edit_plan(self, p: dict, edit: dict, sha: str, by: str, why: str) -> str:
        ov, parts, replanned = {}, [], None
        if "slo" in edit:
            ov["slo"] = {k: v for k, v in edit["slo"].items() if v is not None}
            parts.append("SLO " + ", ".join(f"{k} {v:g}" for k, v in ov["slo"].items()))
        if "conc" in edit:
            ov["conc"] = edit["conc"]
            parts.append(f"concurrency {self.o.spec.workload.conc} -> {edit['conc']} (the bar and every measurement "
                         f"use it)")
        cand = None
        if "candidate" in edit:
            cand = next(c for c in p["options"]["candidates"] if c.get("id") == edit["candidate"])
            ov["deployment"] = {**{k: cand.get(k) for k in ("label", "gpus", "engine", "pd_ratio", "af_ratio",
                                                            "pools")}, "candidate": cand["id"], "chosen_by": "operator"}
            parts.append(f"deployment {cand.get('gpus')}x {cand.get('label')}: " + (
                "the engine phase deploys it" if layout_from_plan() else LAYOUT_NOTE))
        self.o.spec = apply_overlay(self.o.spec, ov)
        if self.o.result("plan") is None:  # inside the plan phase's own review window: p_plan re-plans
            self.plan_dirty = True
            content = {**(p["content"] or {}), **edit,
                       **({k: cand.get(k) for k in ("label", "gpus", "engine", "at_slo")} if cand else {})}
            parts.append("re-planned before the plan phase ends")
        else:
            replanned, summary = self.o.plan_once()
            content = plan_content(replanned, self.o.spec)
            parts.append(f"re-planned: {summary[:240]}")
        effect = "; ".join(parts)
        # the edit first: the plan record must never name a plan whose edit is not on the record
        self.status(p["id"], "edited", by, why, effect, edit=edit, overlay=ov, content=content, request=sha)
        if replanned is not None:
            self.o.rec("phases", "phase_done", phase="plan", result={**replanned, "replanned_by": by, "request": sha},
                       summary=f"re-planned on {by}'s edit: {summary}"[:600])
        return effect

    def veto_plan(self, p: dict, sha: str, by: str, why: str) -> str:  # validate_veto refuses it first
        raise Invalid("a plan is not vetoed")

    # levers ------------------------------------------------------------------------------------------------------
    def edit_levers(self, p: dict, edit: dict, sha: str, by: str, why: str) -> str:
        parts = []
        if "veto" in edit:  # the whole vetoed set of this ranking's levers: new ones close, ones left out reopen
            states = self.o.lever_states()
            new = [n for n in edit["veto"] if (states.get(n) or {}).get("status") != "vetoed"]
            back = [n for n in _proposal_levers(p) if n not in edit["veto"]
                    and (states.get(n) or {}).get("status") == "vetoed"]
            if new:
                parts.append(self.veto_levers_named(new, by, why, sha))
            for n in back:
                self.o.set_lever(n, "proposed", evidence=f"reopened by {by}" + (f": {why}" if why else ""),
                                 request=sha)
            if back:
                parts.append("reopened " + ", ".join(lever_id(n) for n in back) + " (ranked again from the next round)")
            if not new and not back:
                parts.append("vetoes unchanged")
        order = None
        if edit.get("order"):
            order = edit["order"] + [x for x in pins(self.rid) if x not in edit["order"]]
            parts.append("operator order from the next round: " + ", ".join(lever_id(x) for x in edit["order"]))
        effect = "; ".join(parts)
        content = dict(p["content"] or {})
        content["levers"] = reorder(content.get("levers") or [], order or [])
        self.status(p["id"], "edited", by, why, effect, edit=edit, order=order, content=content, request=sha)
        return effect

    def veto_levers(self, p: dict, sha: str, by: str, why: str) -> str:
        names = [x["lever"] for x in (p["content"] or {}).get("levers") or [] if x.get("id") in
                 ((p["content"] or {}).get("staff") or [])]
        effect = "vetoed the round's picks: " + self.veto_levers_named(names, by, why, sha)
        self.status(p["id"], "vetoed", by, why, effect, request=sha)
        return effect

    def veto_levers_named(self, names: list[str], by: str, why: str, sha: str) -> str:
        """Close each lever as `vetoed` and stop the agents working on it gracefully (their work is kept)."""
        states = self.o.lever_states()
        out = []
        for n in names:
            if (states.get(n) or {}).get("status") in ("merged", "vetoed"):
                out.append(f"{lever_id(n)} already {(states.get(n) or {}).get('status')}")
                continue
            self.o.set_lever(n, "vetoed", evidence=f"vetoed by {by}" + (f": {why}" if why else ""), request=sha)
            agents_on = [a["agent"] for a in self.o.live_agent_records() if a.get("lever") == n]
            for a in agents_on:
                self.stop_agent(a, f"the operator vetoed your lever ({by}" + (f": {why}" if why else "") + ")", sha,
                                by)
            out.append(f"{lever_id(n)} vetoed" + (f", stopping {', '.join(agents_on)} gracefully (work kept on its "
                                                  f"branch)" if agents_on else ""))
        return "; ".join(out) or "nothing to veto"

    def order(self, ranked: list[dict]) -> list[dict]:
        """The ranking with the operator's order first (pinned levers that are still open), then the rest by score."""
        return reorder(ranked, pins(self.rid))

    # lane --------------------------------------------------------------------------------------------------------
    def edit_lane(self, p: dict, edit: dict, sha: str, by: str, why: str) -> str:
        content, parts = dict(p["content"] or {}), []
        if "budget_usd" in edit:
            content["budget_usd"] = edit["budget_usd"]
            parts.append(f"model-API budget ${edit['budget_usd']:g}")
        if "brief_note" in edit:
            if p.get("acted"):
                eff, extra = self.nudge({"text": edit["brief_note"], "target": {"agent": content["agent"]}}, False)
                self.o.signed_record(OUT, "steer_applied", request=sha, action="nudge", proposal=p["id"], by=by,
                                     why=why, effect=eff, derived=True,
                                     summary=f"{by}: brief note to {content['agent']}"[:300], **extra)
                parts.append(f"note delivered to the running agent as {extra['nudge']['id']}")
            else:
                content["brief_note"] = edit["brief_note"]
                parts.append("note added to the brief")
        effect = "; ".join(parts)
        self.status(p["id"], "edited", by, why, effect, edit=edit, content=content, request=sha)
        return effect

    def veto_lane(self, p: dict, sha: str, by: str, why: str) -> str:
        c = p["content"] or {}
        if p.get("acted"):
            effect = self.veto_levers_named([c["lever"]], by, why, sha) if c.get("lever") else ""
            if c.get("agent") in self.o.live_agents() and not any(n.get("stop") == c.get("agent")
                                                                  for n in nudges(self.rid)):
                self.stop_agent(c["agent"], f"the operator vetoed your lane ({by})", sha, by)
                effect += f"; stopping {c['agent']} gracefully"
        else:
            effect = (f"{c.get('agent')} is not started; " +
                      (self.veto_levers_named([c["lever"]], by, why, sha) if c.get("lever") else ""))
        self.status(p["id"], "vetoed", by, why, effect, request=sha)
        return effect

    # merge -------------------------------------------------------------------------------------------------------
    def edit_merge(self, p: dict, edit: dict, sha: str, by: str, why: str) -> str:
        effect = "held from the merge: " + self.veto_levers_named(edit["veto"], by, why, sha)
        content = dict(p["content"] or {})
        content["levers"] = [x for x in content.get("levers") or [] if x["lever"] not in edit["veto"]]
        self.status(p["id"], "edited", by, why, effect, edit=edit, content=content, request=sha)
        return effect

    def veto_merge(self, p: dict, sha: str, by: str, why: str) -> str:
        names = [x["lever"] for x in (p["content"] or {}).get("levers") or []]
        effect = "the round merges nothing: " + self.veto_levers_named(names, by, why, sha)
        self.status(p["id"], "vetoed", by, why, effect, request=sha)
        return effect

    # agents ------------------------------------------------------------------------------------------------------
    def stop_agent(self, agent: str, why: str, sha: str, by: str) -> None:
        """A graceful stop: direction to commit and finish now, then SIGTERM after the grace period if it is still
        running. Its clone, branch and gate verdicts are kept; a vetoed lever never merges."""
        n, extra = self.nudge({"text": f"STOP: {why}. Commit what you have now and call `done` with where you got "
                                       f"to; your branch is kept. You will be stopped in "
                                       f"{self.o.veto_grace_s():g} s.", "target": {"agent": agent}}, False)
        extra["nudge"]["stop"] = agent
        self.o.signed_record(OUT, "steer_applied", request=sha, action="nudge", proposal=None, by=by,
                             why=why, effect=n, derived=True, summary=f"{by}: stop direction to {agent}"[:300],
                             **extra)

    def reap_vetoed(self) -> None:
        """Stop each vetoed agent whose grace period is over and is still running (read from the ledger, so a
        restarted orchestrator still stops them)."""
        now = time.time()
        due = {n["stop"] for n in nudges(self.rid) if n.get("stop") and (_ts(n.get("t")) or now) +
               self.o.veto_grace_s() <= now}
        for agent in sorted(due - self.stopped):
            if agent in self.o.live_agents() and self.o.stop_agent(agent):
                self.stopped.add(agent)
                self.o.rec("decisions", "decision", summary=f"stopped {agent}: the owner vetoed its work and its "
                                                            f"grace period ended; its clone and branch are kept")

    def brief_section(self, agent: dict, lt: str) -> str:
        """The owner's direction for a new agent's brief (`agent`: its agent_start record as it will be; `lt`: the
        lane tool's command), and how more arrives while it works."""
        items = [n for n in nudges(self.rid) if reaches(n, agent)]
        note = agent.get("brief_note")
        return ("\n\n## Operator direction\nThe owner can steer this run while you work. Their direction outranks this "
                "brief where the two disagree, but never the gates (fidelity, accuracy, review). New direction "
                "arrives on stderr of any lane-tool call, under `operator direction`; "
                f"`{lt} steering --run {self.rid} --agent {agent['agent']}` prints all of it. If the run is paused, "
                "lane-tool calls hold and then say so: run the same command again.\n"
                + (direction_text(items) if items else "- none yet")
                + (f"\n- the owner's note for this lane: {note}" if note else ""))


def reorder(ranked: list[dict], order: list[str]) -> list[dict]:
    first = [x for name in order for x in ranked if x.get("lever") == name]
    return first + [x for x in ranked if x not in first]


def plan_content(res: dict, spec: RunSpec) -> dict:
    """A plan proposal's content: the chosen deployment, the concurrency points and the SLO the run works to."""
    return {"candidate": res.get("chosen"), "label": res.get("label"), "gpus": res.get("gpus"),
            "engine": res.get("engine"), "at_slo": res.get("at_slo"), "conc": list(spec.workload.conc),
            "slo": res.get("slo") or spec.slo.model_dump(), "chosen_by": res.get("chosen_by")}


def plan_options(plan: dict) -> dict:
    return {"candidates": [{k: c.get(k) for k in ("id", "label", "engine", "gpus", "pd_ratio", "af_ratio", "pools",
                                                  "at_slo", "meets_slo")} for c in plan.get("candidates") or []][:24],
            "picks": plan.get("picks")}


def layout_from_plan() -> bool:
    """Whether the engine job deploys the plan's layout (lane P sets LAYOUT_FROM_PLAN in the registry when it does)."""
    try:
        from infra.launcher import registry
    except ImportError:
        return False
    return bool(getattr(registry, "LAYOUT_FROM_PLAN", False))

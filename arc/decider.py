"""The orchestrator's decision step (docs/decide.md): once per round, before any lane is staffed.

  1. layouts      the GPU splits this hardware allows, predicted; with spec.decide.layout_tries > 0 the closed loop
                  (arc/decide_loop.py) really tries the chosen ones through the engine job
  2. approaches   every open lever, kernel choice and structural cause as a candidate of one approach type
  3. the choice   try, skip or watch, each with its numbers and one reason
  4. the order    the levers the choice wants tried come first; skipped ones go last (they stay on the list)

Everything is written to the ledger stream `decide`, so the turning-points view shows what was chosen and what was left
out. The step only reorders: gates, review and fidelity are unchanged."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from arc import agents, decide, decide_loop, kb, kernel_groups, ledger, steering
from arc.planner import steps

STREAM = "decide"


class Decider:
    def __init__(self, orch):
        self.o = orch

    @property
    def cfg(self):
        return self.o.spec.decide

    def rec(self, kind: str, **kw) -> None:
        self.o.rec(STREAM, kind, **kw)

    def read(self, kind: str) -> list[dict]:
        return [r for r in ledger.read(self.o.rid, STREAM) if r.get("kind") == kind]

    # ---- what the model knows for this run --------------------------------------------------------------------------
    def family(self) -> str | None:
        return (self.o.kb_scope() or {}).get("family")

    def supports_layouts(self) -> str | None:
        """Why layouts cannot be predicted for this run, or None when they can."""
        sp = self.o.spec
        if sp.hardware.count < 2:
            return "one GPU: there is only one layout"
        if self.family() != "deepseek_v41" or sp.hardware.gpu != "H200":
            return ("the step model was fitted on DeepSeek-V4.1 on H200 only; for another model or GPU the layouts stay "
                    "with the planner until one is measured")
        p = ((steering.deployed_plan(self.o.rid) or {}).get("pools") or [{}])[0]
        if p and int(p.get("dp_attention") or 1) * int(p.get("cp") or 1) != sp.hardware.count and not self.planted().get("runner"):
            return (f"the run's layout ({(steering.deployed_plan(self.o.rid) or {}).get('label')}) is one the step model can't "
                    "describe, so nothing can be compared with it")
        return None

    def history(self) -> list[dict]:
        """What worked before, per kind: the knowledge base first, then this run's own results."""
        out = decide.kb_history(kb.query(family=self.family(), hardware=self.o.spec.hardware.gpu))
        for r in self.o.read("levers"):
            if str(r.get("lever") or "").startswith("kernel loop round"):
                continue  # the kernel loop's own task, counted once below
            t = r.get("approach") or kernel_groups.approach_of(r)
            if t and r.get("status") in ("merged", "rejected", "neutral", "failed"):
                out.append({"type": t, "verdict": r["status"]})
        for r in self.o.read("kloop"):
            if r.get("kind") == "task_done" and r.get("approach"):
                out.append({"type": r["approach"], "verdict": r["verdict"]})
        return out

    def shape(self):
        from arc.planner import api
        w, _ = api._workload(self.o.spec.workload)
        return w.at(max(w.concurrency) if self.o.spec.workload.kind != "agentx" else max(self.o.spec.workload.conc)), w

    # ---- candidates -------------------------------------------------------------------------------------------------
    def current(self) -> steps.Layout:
        """The layout the engine runs now, as the engine phase saved it (else one attention copy per GPU)."""
        p = ((steering.deployed_plan(self.o.rid) or {}).get("pools") or [{}])[0]
        n, dp, cp = self.o.spec.hardware.count, int(p.get("dp_attention") or 1), int(p.get("cp") or 1)
        return self.by_pools({**p, "gpus_per_engine": n}) if dp * cp == n else self.current_at_start()

    def layouts(self, hist: list[dict]) -> list[decide.Candidate]:
        conc = max(self.o.spec.workload.conc)
        shape = self.shape()[0]
        return decide.layout_candidates(self.terms(), self.o.spec.hardware.count, shape, conc, self.current(),
                                        measured={r["name"] for r in self.read("layout_result")}, history=hist)

    def terms(self) -> steps.Terms:
        """The fitted numbers: the latest re-fit of this run, else the validated starting fit."""
        done = self.read("terms")
        if done:
            return steps.Terms(**done[-1]["terms"])
        return steps.terms()

    def lever_candidates(self, ranked: list[dict], states: dict, hist: list[dict]) -> list[decide.Candidate]:
        od, out = decide.odds(hist), []
        for x in ranked:
            st = states.get(x["lever"]) or {}
            t = st.get("approach") or kernel_groups.approach_of({**st, "lever": x["lever"], "lane": x.get("lane")}) or "kernel"
            # History supplies the odds below. Never undo a prior by dividing a rounded or capped gain.
            hi = float(x.get("raw_gain_pct", x.get("expected_gain_pct")) or 0.0)
            o = od.get(t, 0.5)
            out.append(decide.Candidate(
                id=f"lever:{x['lever']}", type=t, title=x["lever"], gain_pct=hi * o, low_pct=0.0, high_pct=hi, band_pct=100 * (1 - o),
                odds=o, trusted=x.get("gap_ms") is not None, cost_usd=decide.PROBE_USD, lever=x["lever"],
                why=f"up to {hi:.1f}% of step time; this kind worked {100 * o:.0f}% of the time"
                    + ("" if x.get("gap_ms") is not None else "; no measured gap behind it")))
        return out

    def kernels(self, hist: list[dict]) -> list[decide.Candidate]:
        """The kernel loop's open choices at its last round, when it has one."""
        rounds = [r for r in self.o.read("kloop") if r.get("kind") == "round_start" and r.get("ranked")]
        if not rounds:
            return []
        done = [{"approach": h["type"], "verdict": "merged" if h["verdict"] == "confirmed" else h["verdict"]} for h in hist]
        odds = kernel_groups.track(done)
        arms = [{**a, "odds": odds.get(a["approach"], 0.5)} for a in rounds[-1]["ranked"] if not a.get("why_not")]
        probed = any(r.get("floor_probed") for r in self.o.read("kloop") if r.get("kind") == "profile")
        return decide.kernel_candidates(arms, kar_minutes=self.o.spec.kernel_loop.kar_minutes,
                                        agents=self.o.spec.kernel_loop.agents_per_task, floor_probed=probed)

    def kernel_order(self, round_no: int, prof: dict, arms: list[dict]) -> list[dict]:
        """The kernel loop's open choices in the order the decision step wants them tried (one op alone, a joined kernel, a
        megakernel, a split). Off: the loop's own order. What is too small to matter is left out, unless nothing else is
        left; the loop's own rules for ending a gap are unchanged."""
        if not self.cfg.enabled or not arms:
            return arms
        hist = self.history()
        od = decide.odds(hist)
        arms = [{**a, "odds": round(od.get(a["approach"], a["odds"]), 4)} for a in arms]
        cands = decide.kernel_candidates(arms, kar_minutes=self.o.spec.kernel_loop.kar_minutes, floor_probed=bool(prof.get("floor_probed")))
        out = decide.choose(cands, k=self.o.spec.kernel_loop.max_open, budget_usd=self.cfg.budget_usd, history=hist)
        rank = {"try": 0, "watch": 1, "skip": 2}
        pairs = sorted(zip(cands, arms), key=lambda p: (rank[p[0].decision], -p[0].score, p[1]["site"], p[1]["approach"]))
        keep = [a for c, a in pairs if c.decision != "skip"] or [a for _, a in pairs]
        self.rec("kernel_order", round=round_no, profile=prof.get("id"), hot_spots=decide.hot_spots(cands),
                 **decide.record(out, summary=f"kernel round {round_no}: {decide.summary(out)}"),
                 order=[{"site": a["site"], "approach": a["approach"]} for a in keep])
        return keep

    def structural(self, hist: list[dict]) -> list[decide.Candidate]:
        recs = [r for r in self.o.read("kloop") if r.get("kind") == "structural" and r.get("items")]
        return decide.structural_candidates(recs[-1]["items"], hist) if recs else []

    def measured_layouts(self) -> dict[str, str]:
        """Layouts this run has measured: {candidate id: the result in words}. They are never proposed again."""
        return {f"layout:{r['layout']}": f"already tried: measured {r['measured']['tok_s_gpu']:,.0f} tokens per second per GPU"
                for r in self.read("layout_result")}

    # ---- one round ---------------------------------------------------------------------------------------------------
    def turn(self, round_no: int, ranked: list[dict]) -> list[dict]:
        """The decision for this round. Returns the levers in the order it wants them tried."""
        if not self.cfg.enabled:
            return ranked
        hist = self.history()
        blocked = self.supports_layouts()
        layouts = [] if blocked else self.layouts(hist)
        if layouts and self.cfg.layout_tries and not self.read("layout_choice") and not self.read("loop_stop"):
            self.try_layouts(hist)
            layouts = self.layouts(hist)
        states = self.o.lever_states()
        cands = layouts + self.kernels(hist) + self.structural(hist) + self.lever_candidates(ranked, states, hist)
        out = decide.choose(cands, k=self.cfg.k, budget_usd=self.cfg.budget_usd, history=hist, tried=self.measured_layouts())
        self.rec("round", **decide.record(out, round=round_no, hot_spots=decide.hot_spots(cands), layouts_blocked=blocked,
                                          history=len(hist), summary=f"round {round_no}: {decide.summary(out)}" +
                                          (f" (layouts: {blocked})" if blocked else "")))
        order = {c.lever: (0 if c.decision == "try" else 1 if c.decision == "watch" else 2, -c.score)
                 for c in cands if c.lever}
        return sorted(ranked, key=lambda x: order.get(x["lever"], (1, 0)))

    # ---- really trying layouts ----------------------------------------------------------------------------------------
    def planted(self) -> dict:
        """The dry run's planted engine (ARC_DECIDE_PLAN), or {}."""
        f = os.environ.get("ARC_DECIDE_PLAN")
        return json.loads(Path(f).read_text()) if self.o.dry and f else {}

    def deployment(self, g: steps.Layout) -> dict:
        """The layout as the engine job and the run's records name it (the shape of steering.LAYOUT)."""
        return {"chosen": f"decide:{decide.layout_key(g)}", "label": f"{g.name}, chunk {g.chunk:,}", "engine": "resin",
                "gpus": g.gpus, "pools": [decide.layout_pools(g)], "chosen_by": "decide", "extrapolated": None}

    def refusal(self, g: steps.Layout) -> str | None:
        """Why the engine job can't run this layout, or None. Asked before any GPU is leased."""
        from infra.launcher import layout, named_settings, registry
        lay = self.deployment(g)
        why = layout.why_not(lay["pools"])
        if why:
            return why
        rr = registry.resin_runner(self.o.spec.model, self.o.spec.hardware.gpu, g.gpus)
        if not self.planted().get("runner"):  # a dry run may plant a runner for a model that has none yet
            why = layout.runner_reason(rr)
            if why:
                return why
        try:
            topo = layout.topology(lay, rr.get("topology") or {}, g.gpus)
        except layout.NotDeployable as e:
            return str(e)
        return layout.unsupported(topo, registry.parallel_capabilities(rr.get("family"))) or named_settings.refusal(
            self.o.spec.model, self.o.spec.hardware.gpu, self.o.spec.hardware.count, g.gpus, topo)

    def mocked(self, name: str, params: dict, res: dict) -> dict:
        """Dry runs: the mock engine's speed under the layout the job was given, from the planted engine."""
        plan = self.planted()
        if not plan or name != "resin" or res.get("error") or not str((params.get("layout") or {}).get("chosen") or "").startswith("decide:"):
            return res
        g = self.by_pools(params["layout"]["pools"][0])
        n = len([1 for r in self.o.read("jobs") if str(r.get("tag") or "").startswith("layout-confirm")])
        bad = plan.get("bad") or {}
        if bad.get(g.name) == "crash" or (plan.get("bad_confirm") == "crash" and str(params.get("job_suffix") or "").startswith("layout-confirm")):
            return {"error": "planted: the engine crashed while its graphs were captured", "sim_minutes": res.get("sim_minutes", 0), "mock": True}
        eng, now = self.engine(plan), self.current_at_start()
        x = eng.truth(g) / eng.truth(now)
        if plan.get("bad_confirm") == "slow" and str(params.get("job_suffix") or "").startswith("layout-confirm"):
            x *= 0.5
        pts = [{**p, "tput_per_gpu": round(p["tput_per_gpu"] * x, 1), "p90_intvty": round(p["p90_intvty"] * x, 2)} for p in res.get("points") or []]
        acc = dict(res.get("accuracy") or {})
        if bad.get(g.name) == "wrong" and acc.get("acc") is not None:  # planted: fast, and wrong
            acc["acc"] = round(acc["acc"] - 0.2, 4)
        bench = {k: v for k, v in eng(g).items() if k != "tok_s_gpu"}
        return {**res, "points": pts, "accuracy": acc, "layout_bench": bench, "confirms": n}

    def engine(self, plan: dict) -> decide_loop.MockEngine:
        from dataclasses import replace
        true = replace(steps.terms(), **plan.get("true", {}))
        return decide_loop.MockEngine(true, self.shape()[0], max(self.o.spec.workload.conc), slow=plan.get("slow"),
                                      agentx_x=plan.get("agentx_x", 1.0))

    def by_pools(self, p: dict) -> steps.Layout:
        n, dp, cp = int(p.get("gpus_per_engine") or p["gpus"]), int(p.get("dp_attention") or 1), int(p.get("cp") or 1)
        name = f"ADP{n}" if dp == n else f"CP{n}" if cp == n else f"DP{dp}CP{cp}"
        return steps.Layout(name, n, dp, cp, int(p.get("chunk") or 2048), "lc", p.get("checkpoint"))

    def current_at_start(self) -> steps.Layout:
        n = self.o.spec.hardware.count
        return steps.Layout(f"ADP{n}", n, n, 1, kernels="lc")

    def trial(self, g: steps.Layout) -> dict:
        """One layout through the ordinary engine job and the ordinary gate (fidelity, scores, the targets, speed): a gate verdict
        and a measured point like any other change's. A layout already measured in this run answers from its record."""
        key, title = decide.layout_key(g), f"GPU layout: {g.name}, {g.chunk:,}-token prompt chunks"
        done = next((r for r in self.read("layout_result") if r["layout"] == key), None)
        if done:
            return done["measured"]
        why = self.refusal(g)
        if why:
            raise decide_loop.LayoutFailed(f"refused: {why}")
        tag, (integ, _) = f"layout-{kernel_slug(key)}", self.o.integration()
        if key != decide.layout_key(self.current()) and title not in self.o.lever_states():
            self.o.rec("levers", "lever_proposed", lever=title, lane="layout", phase=None, regime=None, est_gain_pct=None,
                       evidence="the decision step's prediction", status="proposed", source="decide", approach="layout")
        ref, w = self.o.result("reference") or {}, self.o.spec.workload
        is_now = key == decide.layout_key(self.current())
        res = self.o.job("resin", {"oracle_file": ref.get("oracle_file"), "ref_accuracy": ref.get("accuracy"), "conc": w.conc,
                                   "duration_s": w.duration, "resin_src": str(integ), "diagnostic": False, "job_suffix": tag,
                                   "layout": self.deployment(g)}, tag)
        if res.get("error"):
            v = {"verdict": "failed", "reason": str(res["error"])[:400]}
        else:
            v = {"verdict": "neutral", "reason": "the layout running now, measured as the base"} if is_now else self.o.judge(res)
        if not is_now:
            self.o.rec("gate", "gate_verdict", request=tag, agent="orchestrator", lane="layout", lever=title, branch=None,
                       commit=_head(integ), **_verdict(v))
            self.o.set_lever(title, v["verdict"], owner="decide", evidence=v["reason"][:300])
        if res.get("error"):
            raise decide_loop.LayoutFailed(v["reason"])
        self.o.record_points(res, role="candidate", round_no=getattr(self.o, "round_no", 0), tag=tag)
        top = max(res["points"], key=lambda p: p.get("conc") or 0)
        dec1 = next((r.get("wall_ms") for r in (res.get("step") or {}).get("regimes") or [] if r.get("batch") == 1), None)
        m = {"tok_s_gpu": float(top["tput_per_gpu"]), "eligible": v["verdict"] in ("confirmed", "neutral"), "verdict": v["verdict"],
             "why": v["reason"][:300], **({"decode_1_ms": dec1} if dec1 and not res.get("layout_bench") else {}), **(res.get("layout_bench") or {})}
        self.rec("layout_result", name=g.name, layout=key, title=title, mock=bool(self.o.dry), verdict=v["verdict"], measured=m)
        return m

    def try_layouts(self, hist: list[dict]) -> None:
        """The closed loop over layouts on this run's engine, then the switch to the winner."""
        seen = {(r["kind"], r.get("round"), r.get("layout")) for r in ledger.read(self.o.rid, STREAM)}

        def emit(kind: str, **kw) -> None:
            if ("loop_" + kind, kw.get("round"), kw.get("layout")) not in seen:  # after a crash the same steps replay from the records
                self.rec("loop_" + kind, **kw)

        options, refused = [], {}
        cur = self.current()
        for g in decide_loop._one_per_layout(decide.all_layouts(self.o.spec.hardware.count, kernels=cur.kernels)):
            why = None if decide.layout_key(g) == decide.layout_key(cur) else self.refusal(g)
            if why:
                refused[decide.layout_key(g)] = why
            else:
                options.append(g)
        if refused and not self.read("layouts_refused"):
            self.rec("layouts_refused", refused=refused, summary=f"{len(refused)} layouts the engine job can't run: "
                     + "; ".join(sorted(set(refused.values())))[:300])
        if not [g for g in options if decide.layout_key(g) != decide.layout_key(cur)]:
            self.rec("loop_stop", best=None, skipped={}, why_stopped="the engine job can run no other layout",
                     summary="no layout to try: the engine job can run no other layout")
            return
        loop = decide_loop.LayoutLoop(self.terms(), self.o.spec.hardware.count, self.shape()[0], max(self.o.spec.workload.conc), cur,
                                      self.trial, emit=emit, max_tries=self.cfg.layout_tries, budget_usd=self.cfg.layout_budget_usd,
                                      trial_usd=self.o.job_cost("resin"), options=options)
        out = loop.run()
        self.rec("terms", terms=vars(loop.terms), summary="the model's numbers after the layouts were tried")
        self.switch(next(g for g in options if decide.layout_key(g) == out["best"]), out)

    # ---- the switch, and back -------------------------------------------------------------------------------------------
    def switch(self, g: steps.Layout, out: dict) -> None:
        """Run on the winning layout from here on. It passed the gate in its trial; now it is put in force and measured once
        more the way every later job will run it. Anything wrong there puts the old layout back."""
        key, won = decide.layout_key(g), next((r for r in self.read("layout_result") if r["layout"] == decide.layout_key(g)), None)
        gain = 100 * (out["best_tok_s_gpu"] / out["now_tok_s_gpu"] - 1)
        if key == decide.layout_key(self.current()) or won is None or won["verdict"] != "confirmed":
            self.rec("layout_choice", best=key, adopted=False, gain_pct=round(gain, 1), summary=(
                "the layout running now is the best measured one: nothing to switch" if key == decide.layout_key(self.current()) else
                f"{key} measured {gain:+.0f}% but its gate said {won and won['verdict']}: not switched"))
            return
        before, new = steering.deployed_plan(self.o.rid), self.deployment(g)
        integ, _ = self.o.integration()
        lever = won["title"]
        ready = self.o.steer.propose_merge(self.o.round_no, [{"lever": lever, "lane": "layout", "commit": _head(integ), "agent": "orchestrator",
                                                              "reason": won["measured"]["why"]}], pid=f"merge-layout-r{self.o.round_no}")
        if not ready:
            self.rec("layout_choice", best=key, adopted=False, gain_pct=round(gain, 1), summary=f"{key}: the owner held the switch back")
            return
        self.rec("layout_adopted", deployment=new, before=before, best=key, summary=f"switched to {new['label']} after its gate: "
                 f"{gain:+.0f}% measured; it is measured again in force, and the old layout comes back if that fails")
        tag = f"layout-confirm-r{self.o.round_no}"
        try:
            res = self.o.engine_job(integ, tag=tag, diagnostic=True)
            v = self.o.judge(res) if not res.get("error") else {"verdict": "failed", "reason": str(res["error"])[:400]}
        except BaseException as e:  # a stop, the budget, a crash: never keep a layout that was not confirmed
            self.roll_back(before, f"not confirmed: {type(e).__name__}: {e}"[:300], lever)
            raise
        self.o.rec("gate", "gate_verdict", request=tag, agent="orchestrator", lane="integration", lever=f"switch to {new['label']}", branch=None,
                   commit=_head(integ), merged=[lever] if v["verdict"] == "confirmed" else [], reverted=[] if v["verdict"] == "confirmed" else [lever],
                   **_verdict(v))
        if v["verdict"] != "confirmed":
            self.roll_back(before, f"measured again in force: {v['verdict']}: {v['reason']}"[:300], lever)
            return
        self.rec("layout_confirmed", deployment=new, best=key, summary=f"{new['label']} confirmed in force: {v['reason']}"[:300])
        self.o.rec("loop", "layout_baseline", round=self.o.round_no, lever=lever, settings={"layout": new["label"]}, commit=_head(integ),
                   verdict=v["verdict"], reason=v["reason"], result=res, why=f"predicted {_num(won, out)}; {out['why_stopped']}",
                   summary=f"every later change is judged on {new['label']}: {v['reason']}"[:300])
        self.o.record_points(res, role="ours", round_no=self.o.round_no, tag=tag)
        self.o.account(res, round_no=self.o.round_no, tag=tag)
        self.o.set_lever(lever, "merged", owner="decide", approach="layout", evidence=f"in force: {v['reason'][:200]}")
        self.rec("layout_choice", best=key, adopted=True, gain_pct=round(gain, 1), summary=f"the run now runs on {new['label']}")

    def roll_back(self, before: dict | None, why: str, lever: str) -> None:
        self.rec("layout_rolled_back", deployment=before, lever=lever, reason=why, summary=f"the old layout is back: {why}"[:300])
        self.o.set_lever(lever, "failed", owner="decide", evidence=why)
        self.rec("layout_choice", best=None, adopted=False, gain_pct=None, summary=f"the old layout is back: {why}"[:300])

    def settle(self) -> None:
        """After a crash: a switch that was never confirmed is undone before anything is measured on it."""
        last = next((r for r in reversed(ledger.read(self.o.rid, STREAM)) if r.get("kind") in (
            "layout_adopted", "layout_confirmed", "layout_rolled_back")), None)
        if last and last["kind"] == "layout_adopted":
            won = next((r for r in self.read("layout_result") if r["layout"] == last["best"]), {})
            self.roll_back(last.get("before"), "the orchestrator stopped before the switch was confirmed", won.get("title") or last["best"])


def kernel_slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def _num(won: dict, out: dict) -> str:
    t = next((t for t in out["tries"] if t["key"] == won["layout"]), None)
    return f"{t['predicted']:,.0f}, measured {t['measured']:,.0f} tokens per second per GPU" if t else "unknown"


def _verdict(v: dict) -> dict:
    """What the gate stream keeps of a verdict: all of it, except what only the judge itself uses."""
    return {k: x for k, x in v.items() if k not in ("band_info", "blocked", "step_c1_ms")}


def _head(wt) -> str:
    return agents.head(wt)

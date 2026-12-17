"""The autoresearcher's research view of a model (GET /app/research/{slug}; the lead, 2026-12-04 09:1x): what the goal
is, where every load stands against vLLM and how the worst one moved, what is being tested now and by whom, what was
tried (kept, rejected, open), where the step time goes against its floor and which levers are ranked, what needs the
owner, and whether it ships. Every field from a record, with its source; a section that cannot be read is named in
"errors" with why, never guessed.

Sources (all in the canonical home's runs/ and state/):
  loads        runs/fixedbench-<model>-*/ledger/benchmark.jsonl (load_done, valid points; load_stopped: operator acts)
  predictions  runs/fixedbench-<model>-*/ledger/predictions.jsonl (written before a load)
  levers       runs/fixedbench-<model>-*/ledger/levers.jsonl (lever_proposed with est_gain_pct, lever_status)
  inventions   runs/fixedbench-<model>-*/ledger/invent.jsonl (check_queued: predicted, kills_if; check_result)
  KB           state/kb.jsonl (the model's findings: lever_result with its effect's verdict)
  alerts       runs/launch-<model>-*/ledger/alerts.jsonl (quality_alert, quality_alert_resolved)
  headroom     runs/profile-<model>-*/analysis (Inkling: D-b1-1-kernel-cost-fit.json; DeepSeek: comm_accounting_*.json)
  agents       state/gpu_leases.jsonl (live leases and queued wants whose label names the model)
  needs_you    steering proposals awaiting review (arc/steering.py), firing alerts (arc/alerts.py)
  ship         the launch rule's verdict (infra/launcher/launch.py verdict) and the open quality alerts
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from arc import ledger

MODELS = {
    "inkling-2-mini": {"model": "thinkingmachines/Inkling-2-Mini", "short": "Inkling-2-Mini", "kb": ("inkling2",),
                       "lease_words": ("inkling",), "profile": "profile-inkling2-mini-h200x1-*", "runs": "inkling-2-mini",
                       "roofline": "runs/inkling-2-mini-h200x1/analysis/roofline.json", "roofline_doc": "docs/roofline_inkling.md",
                       "gpus": 1},
    "deepseek-v4.1-flash": {"model": "deepseek-ai/DeepSeek-V4.1-Flash", "short": "DeepSeek-V4.1-Flash",
                            "kb": ("dsv41", "deepseek_v41", "deepseek"), "lease_words": ("dsv41", "deepseek", "neon-ds", "neon-tp4", "neon-kernels"),
                            "profile": "profile-dsv41-h200x4-*", "runs": "deepseek-v4-1-flash",
                            "roofline": "runs/dsv41-h200/analysis/roofline.json", "roofline_doc": "docs/roofline.md",
                            "gpus": 4},
}
H200_HBM_TBPS = 4.8  # the H200's HBM bandwidth (NVIDIA's spec), for a bytes floor


def _root() -> Path:
    return ledger.ROOT


def _rows(path: Path) -> list[tuple[int, dict]]:
    """(line number, record) of a ledger stream file."""
    try:
        return [(n, json.loads(ln)["rec"]) for n, ln in enumerate(path.read_text().splitlines(), 1) if ln.strip()]
    except (OSError, ValueError):
        return []


def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(_root()))
    except ValueError:
        return str(p)


def _src(path: Path, line: int | None = None, label: str | None = None) -> dict:
    return {"label": label or _rel(path), "path": _rel(path), **({"line": line} if line else {})}


def _bench_files(slug_runs: str, stream: str) -> list[Path]:
    return sorted((_root() / "runs").glob(f"fixedbench-{slug_runs}-*/ledger/{stream}.jsonl"))


def _epoch(t) -> float:
    from datetime import datetime
    try:
        return datetime.strptime(str(t)[:24], "%Y-%m-%dT%H:%M:%S%z").timestamp()
    except ValueError:
        return 0.0


def _users(r: dict) -> int:
    return int(((r.get("points") or [{}])[0]).get("conc") or r.get("conc") or 0)


# ---- goal -------------------------------------------------------------------------------------------------------
def goal(m: dict) -> dict:
    from arc import quality_app
    from infra.launcher import launch
    loads = list(launch.SWEEP)
    pts = getattr(quality_app, "LIMIT_POINTS", 1.0)
    return {"sentence": f"Beat vLLM at every load from {loads[0]} to {loads[-1]} users: {m['short']}'s total tokens/s "
                        f"per GPU at or above vLLM's on InferenceX AgentX, with every benchmark score at most {pts:g} "
                        "point below vLLM's on the same questions",
            "loads": loads, "quality_rule": f"a benchmark passes when ours is at most {pts:g} point below the reference "
                                            "engine on the same questions; a higher score always passes",
            "launch_rule": "launchable only when the setting's quality gate passed and its loads at every user count of "
                           "the sweep (64 and 128 when present) are at or above vLLM's, both sides valid",
            "sources": [{"label": "the launch rule", "path": "infra/launcher/launch.py", "symbol": "launch_rule, SWEEP"},
                        {"label": "the quality rule", "path": "arc/quality_app.py", "symbol": "LIMIT_POINTS"}]}


# ---- loads ------------------------------------------------------------------------------------------------------
def _valid_loads(m: dict) -> list[tuple[float, dict, dict]]:
    """The loads that count, on both sides, as the sweep counts them (launch.scored_load)."""
    from infra.launcher import launch
    out = []
    for f in _bench_files(m["runs"], "benchmark"):
        for n, r in _rows(f):
            if launch.scored_load(r):
                out.append((_epoch(r.get("t")), r, _src(f, n)))
    return sorted(out, key=lambda x: x[0])


def _row_t(src: dict) -> str | None:
    """The time of the ledger record a source points at."""
    try:
        ln = (_root() / src["path"]).read_text().splitlines()[src["line"] - 1]
        return json.loads(ln)["rec"].get("t")
    except (OSError, ValueError, KeyError, IndexError):
        return None


def pick_published(published: list[dict], gpus: int | None) -> dict | None:
    """The published result a load is compared with: a valid one (a record its recorder marked "valid": false, e.g. a
    load that collapsed, never), vLLM (the goal's reference engine) on our GPU count first (the same deployment as our
    load), then vLLM on any count, then the strongest valid one; None when none is valid."""
    ok = [p for p in published if p.get("valid") is not False]
    for test in (lambda p: p.get("engine") == "vllm" and gpus is not None and int(p.get("gpus") or 0) == int(gpus),
                 lambda p: p.get("engine") == "vllm", lambda p: True):
        hit = sorted([p for p in ok if test(p)], key=lambda p: -p["tok_s_per_gpu"])
        if hit:
            return hit[0]
    return None


def _published(m: dict) -> dict[int, list[dict]]:
    """Published reference results recorded in the fixed-benchmark run (kind reference_published: engine, users,
    tput_per_gpu, the basis it is compared on, source URL and date), per user count; a later record of the same
    config (engine, GPUs, users, config) replaces an earlier one (a correction, e.g. "valid": false)."""
    latest: dict[tuple, dict] = {}
    for f in _bench_files(m["runs"], "benchmark"):
        for n, r in _rows(f):
            if r.get("kind") == "reference_published" and r.get("tput_per_gpu") and r.get("source"):
                u = int(r.get("users") or r.get("conc") or 0)
                latest[(r.get("engine"), r.get("gpus"), u, r.get("config"))] = {
                    "users": u, "kind": "published", "engine": r.get("engine"), "tok_s_per_gpu": float(r["tput_per_gpu"]),
                    "per_user_tok_s": r.get("per_user_tok_s"), "basis": r.get("basis"), "source": r.get("source"),
                    "date": r.get("date"), "config": r.get("config"), "gpus": r.get("gpus"),
                    "valid": r.get("valid") is not False, "invalid_reason": r.get("invalid_reason"),
                    "record": _src(f, n)}
    out: dict[int, list[dict]] = {}
    for p in latest.values():
        out.setdefault(p.pop("users"), []).append(p)
    return out


def loads(m: dict) -> dict:
    from infra.launcher import launch
    want = list(launch.SWEEP)
    best: dict[int, dict] = {}
    ref: dict[int, dict] = {}
    pub_best: dict[int, dict | None] = {}
    seen_pub: dict[int, list[dict]] = {}
    series, last = [], None
    srcs = set()
    events = [(t, "load", r, src) for t, r, src in _valid_loads(m)]
    for u, ps in _published(m).items():
        for p in ps:
            events.append((_epoch(_row_t(p["record"])), "published", {**p, "users": u}, p["record"]))
    for t, what, r, src in sorted(events, key=lambda e: e[0]):
        srcs.add(src["path"])
        if what == "published":
            u = r["users"]
            seen_pub.setdefault(u, []).append(r)
            pub_best[u] = pick_published(seen_pub[u], m.get("gpus"))
        else:
            u, v = _users(r), float(r["points"][0]["tput_per_gpu"])
            entry = {"tok_s_per_gpu": v, "t": r.get("t"), "record": src}
            if r.get("engine") == "vllm":
                ref[u] = entry
            elif v > (best.get(u) or {}).get("tok_s_per_gpu", -1):
                best[u] = {**entry, "setting": (r.get("named_setting") or {}).get("name")}
        refs = {x: (ref.get(x) or pub_best.get(x)) for x in want}
        both = [x for x in want if x in best and refs.get(x)]
        if both:
            w = min(both, key=lambda x: best[x]["tok_s_per_gpu"] / refs[x]["tok_s_per_gpu"])
            worst = round(best[w]["tok_s_per_gpu"] / refs[w]["tok_s_per_gpu"], 3)
            if (worst, w, len(both)) != last:
                series.append({"t": r.get("t") or _row_t(src), "worst_ratio": worst, "users": w, "loads_compared": both})
                last = (worst, w, len(both))
    pub = _published(m)
    rows = []
    for u in sorted(set(want) | set(best) | set(ref) | set(pub)):
        o, v = best.get(u), ref.get(u)
        published = sorted(pub.get(u) or [], key=lambda x: -x["tok_s_per_gpu"])
        ref_engine = (m.get("reference") or "vllm")
        reference = ({"kind": "measured", "engine": ref_engine, **v} if v else pick_published(published, m.get("gpus")))
        ratio = round(o["tok_s_per_gpu"] / reference["tok_s_per_gpu"], 3) if o and reference else None
        rows.append({"users": u, "ours": o, "vllm": v, "reference": reference, "published": published, "ratio": ratio,
                     "ok": None if ratio is None else ratio >= 1.0, "in_sweep": u in want,
                     **({} if reference else {"note": "no valid reference"})})
    compared = [r for r in rows if r["ratio"] is not None and r["in_sweep"]]
    worst = min(compared, key=lambda r: r["ratio"]) if compared else None
    return {"rows": rows, "worst": {"users": worst["users"], "ratio": worst["ratio"]} if worst else None,
            "series": series, "note": "ours: the best valid load of any setting at each user count (its setting named); "
                                      "vLLM: its latest valid load",
            "sources": [{"label": p, "path": p} for p in sorted(srcs)]}


# ---- now testing and experiments ------------------------------------------------------------------------------------
def _levers(m: dict) -> tuple[dict, dict, list]:
    """(latest lever_proposed per lever, latest lever_status per lever, every status record with its source)."""
    prop, status, statuses = {}, {}, []
    for f in _bench_files(m["runs"], "levers"):
        for n, r in _rows(f):
            if r.get("kind") == "lever_proposed":
                prop[r["lever"]] = {**r, "_src": _src(f, n)}
            elif r.get("kind") == "lever_status":
                status[r["lever"]] = {**r, "_src": _src(f, n)}
                statuses.append({**r, "_src": _src(f, n)})
    return prop, status, statuses


def _inventions(m: dict) -> tuple[list, list]:
    queued, results = [], []
    for f in _bench_files(m["runs"], "invent"):
        for n, r in _rows(f):
            if r.get("kind") == "check_queued":
                queued.append({**r, "_src": _src(f, n)})
            elif r.get("kind") == "check_result":
                results.append({**r, "_src": _src(f, n)})
    return queued, results


def _predictions(m: dict) -> list[dict]:
    out = []
    for f in _bench_files(m["runs"], "predictions"):
        for n, r in _rows(f):
            if r.get("kind") == "prediction":
                out.append({**r, "_src": _src(f, n)})
    return out


META = {"t", "kind", "written", "before", "setting", "commit", "doc", "engine", "conc", "benchmark", "how", "wrong_if",
        "_src"}


def _prediction_outcome(p: dict, done: list[tuple[float, dict, dict]]) -> tuple[dict, dict] | None:
    """The first valid load after a prediction that it was about (its setting, or its engine and users)."""
    t0 = _epoch(p.get("t"))
    for t, r, src in done:
        if t < t0:
            continue
        if p.get("setting") and (r.get("named_setting") or {}).get("name") == p["setting"]:
            return r, src
        if not p.get("setting") and p.get("engine") == r.get("engine") and int(p.get("conc") or 16) == _users(r):
            return r, src
    return None


def _wrong(p: dict, r: dict) -> bool | None:
    """Whether a load proved a prediction wrong by its own stated limit ("...; wrong if under X" on tput_per_gpu)."""
    import re
    spec = str(p.get("tput_per_gpu") or "")
    got = float(((r.get("points") or [{}])[0]).get("tput_per_gpu") or 0)
    m_ = re.search(r"wrong if (under|over) ([\d,\.]+)", spec)
    if not m_:
        return None
    x = float(m_.group(2).replace(",", ""))
    return got < x if m_.group(1) == "under" else got > x


def now_testing(m: dict) -> dict:
    prop, status, _ = _levers(m)
    queued, results = _inventions(m)
    done_keys = {(r.get("id"), r.get("lever_index")) for r in results}
    hyps = []
    for q in queued:
        if (q.get("id"), q.get("lever_index")) in done_keys:
            continue
        hyps.append({"id": f"{q.get('id')}:{q.get('lever_index')}", "hypothesis": q.get("lever") or q.get("what"),
                     "prediction": q.get("predicted"), "resolves_when": q.get("kills_if"), "since": q.get("t"),
                     "lane": "invention check", "source": q["_src"]})
    for lever, s in status.items():
        if s.get("status") == "testing":
            p = prop.get(lever) or {}
            hyps.append({"id": f"lever:{lever}", "hypothesis": lever,
                         "prediction": None if p.get("est_gain_pct") is None else f"{p['est_gain_pct']}% (estimated)",
                         "resolves_when": f"its setting {s.get('setting')!r} passes its gate and its sweep",
                         "since": s.get("t"), "lane": s.get("lane"), "source": s["_src"]})
    done = _valid_loads(m)
    for p in _predictions(m):
        if _prediction_outcome(p, done) is None:
            hyps.append({"id": f"prediction:{p['_src']['line']}", "hypothesis": p.get("setting") or
                         f"{p.get('engine')} at {p.get('conc', 16)} users",
                         "prediction": {k: v for k, v in p.items() if k not in META},
                         "resolves_when": f"{p.get('before') or 'its load'}; wrong if: {p.get('wrong_if') or 'as stated'}",
                         "since": p.get("t"), "lane": None, "source": p["_src"]})
    return {"hypotheses": sorted(hyps, key=lambda h: str(h["since"]), reverse=True), "agents": agents(m),
            "sources": [{"label": "fixed-benchmark ledgers (levers, invent, predictions)",
                         "path": f"runs/fixedbench-{m['runs']}-*/ledger"},
                        {"label": "the GPU lease log", "path": "state/gpu_leases.jsonl"}]}


def agents(m: dict) -> list[dict]:
    from arc import gpu_lease
    with open(gpu_lease.LOG) as fh:
        recs = gpu_lease._read(fh)
    words = m["lease_words"]
    out = [{"who": v.get("label"), "on": v.get("label"), "since": v.get("t"), "state": "running",
            "gpus": int(v.get("gpus") or 1)} for v in gpu_lease._active(recs).values()
           if any(w in str(v.get("label")).lower() for w in words)]
    out += [{"who": q.get("label"), "on": q.get("label"), "since": None, "state": "queued", "gpus": q.get("gpus"),
             "waited_s": q.get("waited_s")} for q in gpu_lease.queue(recs)
            if any(w in str(q.get("label")).lower() for w in words)]
    return out


def _kb(m: dict) -> list[tuple[int, dict]]:
    from arc import canonical
    path = canonical.state("kb.jsonl", _root())
    return [(n, r) for n, r in _rows(path) if str(r.get("id", "")).startswith(m["kb"])]


def experiments(m: dict, limit: int = 200) -> dict:
    items = []
    prop, _, statuses = _levers(m)
    for s in statuses:
        verdict = {"rejected": "rejected", "kept": "kept", "adopted": "kept", "passed": "kept"}.get(s.get("status"), "open")
        p = prop.get(s["lever"]) or {}
        items.append({"when": s.get("t"), "hypothesis": s["lever"], "prediction": None if p.get("est_gain_pct") is None
                      else f"{p['est_gain_pct']}% (estimated, rank {p.get('rank')})", "result": s.get("evidence"),
                      "verdict": verdict, "effect": None, "lane": s.get("lane"), "sources": [s["_src"]] +
                      ([p["_src"]] if p.get("_src") else [])})
    queued, results = _inventions(m)
    q_by = {(q.get("id"), q.get("lever_index")): q for q in queued}
    for r in results:
        q = q_by.get((r.get("id"), r.get("lever_index"))) or {}
        items.append({"when": r.get("t"), "hypothesis": r.get("lever"), "prediction": q.get("predicted"),
                      "result": r.get("result"), "verdict": "rejected" if r.get("killed") else "open", "effect": None,
                      "lane": r.get("agent"), "sources": [r["_src"]] + ([q["_src"]] if q.get("_src") else [])})
    done = _valid_loads(m)
    for p in _predictions(m):
        hit = _prediction_outcome(p, done)
        if hit is None:
            continue
        r, src = hit
        wrong = _wrong(p, r)
        got = float(r["points"][0]["tput_per_gpu"])
        items.append({"when": r.get("t"), "hypothesis": p.get("setting") or f"{p.get('engine')} at {p.get('conc', 16)} "
                      "users", "prediction": {k: v for k, v in p.items() if k not in META},
                      "result": f"{got:,} total tok/s/GPU at {_users(r)} users", "verdict":
                      "open" if wrong is None else ("rejected" if wrong else "kept"),
                      "effect": {"tok_s_per_gpu": got}, "lane": None, "sources": [p["_src"], src]})
    for n, k in _kb(m):
        if k.get("kind") != "lever_result":
            continue
        eff = k.get("effect") or {}
        v = str(eff.get("verdict") or "")
        items.append({"when": k.get("t") or k.get("date"), "hypothesis": k.get("id"), "prediction": None,
                      "result": k.get("claim"), "verdict": v if v in ("kept", "rejected") else "open",
                      "effect": eff or None, "lane": k.get("measured_by"), "title_from": k.get("claim"),
                      "sources": [{"label": f"KB {k.get('id')}", "path": "state/kb.jsonl", "line": n}]})
    for f in _bench_files(m["runs"], "benchmark"):
        for n, r in _rows(f):
            if r.get("kind") == "load_stopped":
                items.append({"when": r.get("t"), "hypothesis": f"{r.get('engine')} load at {r.get('conc')} users "
                              f"({(r.get('label') or '')[-60:]})", "prediction": None,
                              "result": f"stopped by the operator: {r.get('why') or r.get('reason') or ''}"[:500],
                              "verdict": "open", "effect": None, "lane": "operator", "operator": True,
                              "sources": [_src(f, n)]})
    for a in quality_alerts(m):
        items.append({"when": a["t"], "hypothesis": a["title"], "prediction": None, "result": a["summary"],
                      "verdict": "open" if a["open"] else "kept", "effect": None, "lane": "quality",
                      "sources": [a["source"]]})
    for it in items:
        it["title"] = title(it.pop("title_from", None) or it["hypothesis"], it["verdict"])
    items.sort(key=lambda x: _epoch(x["when"]) if str(x["when"]).count("T") else 0.0, reverse=True)
    return {"items": items[:limit], "count": len(items),
            "sources": [{"label": "fixed-benchmark ledgers", "path": f"runs/fixedbench-{m['runs']}-*/ledger"},
                        {"label": "the knowledge base", "path": "state/kb.jsonl"},
                        {"label": "quality alerts", "path": f"runs/launch-{m['runs']}-*/ledger/alerts.jsonl"}]}


def title(text, verdict: str | None = None, limit: int = 140) -> str:
    """One plain sentence of at most `limit` characters: the text's first sentence, cut at a word."""
    t = " ".join(str(text or "").split())
    for stop in (". ", "; ", ": "):
        i = t.find(stop)
        if 20 < i < limit:
            t = t[:i]
            break
    if len(t) > limit:
        t = t[:limit - 1].rsplit(" ", 1)[0] + "…"
    return t


def quality_alerts(m: dict) -> list[dict]:
    out = []
    for f in sorted((_root() / "runs").glob(f"launch-{m['runs']}-*/ledger/alerts.jsonl")):
        rows = [(n, json.loads(ln)) for n, ln in enumerate(f.read_text().splitlines(), 1) if ln.strip()]
        resolved = {str(r["rec"].get("resolves"))[:12] for _, r in rows if r["rec"].get("kind") == "quality_alert_resolved"}
        for n, row in rows:
            r = row["rec"]
            if r.get("kind") == "quality_alert":
                out.append({"t": r.get("t"), "sha": row["sha"][:12], "title": r.get("title"), "summary": r.get("summary"),
                            "scope": r.get("scope"), "level": r.get("level"), "open": row["sha"][:12] not in resolved,
                            "source": _src(f, n)})
    return out


# ---- headroom ---------------------------------------------------------------------------------------------------
def headroom(m: dict) -> dict:
    out: dict = {"step": None, "by_cause": [], "sites": [], "levers": [], "comm": None, "sources": []}
    prop, status, _ = _levers(m)
    out["levers"] = sorted([{"lever": k, "predicted_gain_pct": v.get("est_gain_pct"), "rank": v.get("rank"),
                             "status": (status.get(k) or {}).get("status") or v.get("status"), "lane": v.get("lane"),
                             "source": v["_src"]} for k, v in prop.items()],
                           key=lambda x: (x["rank"] is None, x["rank"] or 0, -(x["predicted_gain_pct"] or 0)))
    profs = sorted((_root() / "runs").glob(m["profile"]))
    for prof in profs:
        fit = prof / "analysis" / "D-b1-1-kernel-cost-fit.json"
        if fit.exists():
            d = json.loads(fit.read_text())
            bc = d.get("by_context") or {}
            key = "227000" if "227000" in bc else max(bc, key=lambda k: float(bc[k].get("N") or 0), default=None)
            ctx = (key, bc.get(key)) if key else (None, None)
            if ctx[0]:
                c = ctx[1]
                total = float(c.get("kernel_ms") or 0)
                gb, a_ms, bw = float(c.get("bytes_GB") or 0), float(c.get("N_a_ms") or 0), float(d.get("bw_eff_TBps") or 0)
                floor = roofline_floor(m, int(ctx[0]))  # one floor, one method: the roofline's memory bound of this step
                peak_ms = floor["ms"] if floor else gb / H200_HBM_TBPS
                full_how = (f"the roofline's memory bound for this step ({floor['id']}): {floor['GB']:.2f} GB, the "
                            f"weights and experts as read and the KV cache by layer kind, at the measured "
                            f"{floor['tbps']} TB/s" if floor else
                            f"{gb:.2f} GB at the H200's {H200_HBM_TBPS} TB/s (no roofline row for this step)")
                below_ms = (gb / bw - peak_ms) if bw else 0.0
                causes = [("reading at the hardware's full rate", peak_ms, full_how),
                          ("reading below the full rate", below_ms,
                           f"the step's measured {gb:.2f} GB at the fit's {bw:.2f} TB/s, less the full-rate time"),
                          (f"small-operation latency ({int(c.get('N') or 0):,} kernels)", a_ms,
                           f"{c.get('N'):.0f} kernels x {d.get('a_us', 0):.2f} us"),
                          ("the rest", total - peak_ms - below_ms - a_ms, "the step less the three above (below 0: "
                                                                            "the fit's three exceed the step by this)")]
                floor_s = roofline_floor(m, int(ctx[0]))
                out["step"] = {"context": int(ctx[0]), "kernel_ms": round(total, 3),
                               "launch_floor_ms": round(float(c.get("N_a_ms") or 0), 3),
                               "bytes_floor_ms": round(floor_s["ms"], 3) if floor_s else
                               round(float(c.get("bytes_GB") or 0) / H200_HBM_TBPS, 3),
                               "bytes_floor_from": floor_s["id"] if floor_s else "bytes at the H200's 4.8 TB/s",
                               "launches": c.get("N"), "bytes_GB": c.get("bytes_GB"),
                               "fit": {"a_us": d.get("a_us"), "bw_eff_TBps": d.get("bw_eff_TBps")},
                               "note": f"launch floor: launches x the fitted {d.get('a_us', 0):.2f} us each; bytes floor: "
                                       f"bytes at the H200's {H200_HBM_TBPS} TB/s; the fit's own bandwidth is "
                                       f"{d.get('bw_eff_TBps', 0):.2f} TB/s"}
                out["by_cause"] = [{"cause": k, "ms": round(v, 3), "share": round(v / total, 3) if total else None,
                                    "how": how} for k, v, how in causes]
                out["sites"] = sorted([{"site": k, "ms": s.get("ms"), "launch_ms": s.get("N_a_ms"),
                                        "bytes_ms": s.get("bytes_ms"), "residual_ms": s.get("residual_ms"),
                                        "launches": s.get("launches"), "GB": s.get("GB"),
                                        "share": round(float(s.get("ms") or 0) / total, 3) if total else None}
                                       for k, s in (c.get("sites") or {}).items()], key=lambda x: -(x["ms"] or 0))
                out["sources"].append(_src(fit, label="the kernel-cost fit (D-b1-1)"))
        comm = sorted((prof / "analysis").glob("comm_accounting_*corrected.json")) or sorted(
            (prof / "analysis").glob("comm_accounting_*.json"))
        if comm:
            d = json.loads(comm[-1].read_text())
            scen = []
            for sid, s in d.items():
                cols = (s.get("acc") or {}).get("collectives") or {}
                exposed = sum(sum((c.get("exposed_ms") or {}).values()) / max(1, len(c.get("exposed_ms") or {}))
                              for c in cols.values())
                scen.append({"scenario": sid, "kind": (s.get("scenario") or {}).get("kind"),
                             "batch": (s.get("scenario") or {}).get("batch"), "step_ms_p50": s.get("step_ms_p50"),
                             "comm_exposed_ms": round(exposed, 3),
                             "comm_floor_ms": round(sum(float(c.get("floor_ms") or 0) for c in cols.values()), 3),
                             "skew_ms": round(sum(float(c.get("skew_ms") or 0) for c in cols.values()), 3),
                             "under_bandwidth_ms": round(sum(float(c.get("under_bandwidth_ms") or 0)
                                                             for c in cols.values()), 3)})
            out["comm"] = {"scenarios": scen, "note": "per step, summed over the collectives: exposed time (mean over "
                                                      "ranks), its bandwidth floor, the ranks' skew and the time under "
                                                      "bandwidth"}
            out["sources"].append(_src(comm[-1], label="the collective-communication accounting"))
    for f in _bench_files(m["runs"], "levers")[:1]:
        out["sources"].append(_src(f, label="the ranked levers"))
    return out


# ---- needs you and ship -----------------------------------------------------------------------------------------
def needs_you(m: dict) -> dict:
    items, srcs = [], []
    try:
        from arc import runs, steering
        for rid in [r for r in runs.list_ids() if r.startswith(m["runs"])][-20:]:
            try:
                for p in steering.view(rid, 0.0).get("proposals") or []:
                    if p.get("status") == "proposed":
                        items.append({"kind": "proposal", "title": p.get("title") or p.get("summary") or p.get("id"),
                                      "since": p.get("t") or p.get("created"), "what_to_do": "approve, edit or veto",
                                      "run": rid, "id": p.get("id"), "href": f"/run/{rid}",
                                      "source": {"label": f"run {rid} proposals", "path": f"runs/{rid}/ledger/proposals.jsonl"}})
            except Exception:  # noqa: BLE001 - one unreadable run is not every run's
                continue
        srcs.append({"label": "steering proposals", "path": "runs/<run>/ledger/proposals.jsonl"})
    except Exception:  # noqa: BLE001
        pass
    try:
        from arc import alerts
        for (rule, subject), st in alerts.states().items():
            if st.get("state") == "firing":
                items.append({"kind": "alert", "title": st.get("summary") or f"{st.get('alert')}: {subject}",
                              "since": st.get("t"), "what_to_do": "look at its evidence", "alert": st.get("alert"),
                              "href": "/alerts",
                              "source": {"label": "alert states", "path": "runs/app-alerts/ledger/alerts.jsonl"}})
        srcs.append({"label": "alerts", "path": "runs/app-alerts/ledger/alerts.jsonl"})
    except Exception:  # noqa: BLE001
        pass
    for a in quality_alerts(m):
        if a["open"]:
            items.append({"kind": "decision", "title": a["title"], "since": a["t"], "href": f"/research/{m['slug']}#ship",
                          "what_to_do": "decide what serves while the finding is open", "source": a["source"]})
    return {"items": items, "sources": srcs}


def ship(m: dict) -> dict:
    from infra.launcher import launch
    blockers, srcs = [], [{"label": "the launch rule's verdict", "path": "infra/launcher/launch.py", "symbol": "verdict"}]
    try:
        v = launch.verdict(m["model"])
    except Exception as e:  # noqa: BLE001
        v = {"launchable": False, "why": f"no verdict: {type(e).__name__}: {e}"[:300]}
    for r in v.get("loads") or []:
        if r.get("ok") is False:
            blockers.append({"kind": "load", "what": f"{launch._n([r['users']])}: {r['ratio']:.3f}x of vLLM",
                             "source": (r.get("ours") or {}).get("record")})
        elif r.get("ours") is None or r.get("vllm") is None:
            blockers.append({"kind": "load", "what": f"{launch._n([r['users']])}: not measured"
                             f"{' (ours)' if r.get('ours') is None else ''}{' (vLLM)' if r.get('vllm') is None else ''}",
                             "source": None})
    if v.get("gate") not in (None, "passed"):
        blockers.append({"kind": "quality", "what": f"the setting {v.get('setting')!r}'s quality gate is {v.get('gate')!r}",
                         "source": {"label": "the model's settings", "path": "infra/launcher/"}})
    for a in quality_alerts(m):
        if a["open"]:
            blockers.append({"kind": "quality", "what": a["title"], "source": a["source"]})
    return {"launchable": bool(v.get("launchable")) and not [b for b in blockers if b["kind"] == "quality"],
            "setting": v.get("setting"), "status": v.get("status") or v.get("why"), "blockers": blockers,
            "sources": srcs}


def roofline_floor(m: dict, context: int) -> dict | None:
    """The roofline's memory bound for a 1-user decode step at this context (the row the headroom's floor is), with
    its bytes and the bandwidth it used."""
    try:
        d = json.loads((_root() / m["roofline"]).read_text())
    except (OSError, ValueError, KeyError):
        return None
    tbps = ((d.get("hardware") or {}).get("quantities") or {}).get("hbm_read_tbs", {}).get("value")
    for r in d.get("rows") or []:
        if r.get("phase") == "decode" and r.get("users") == 1 and r.get("context") == context:
            mem = (r.get("bounds_ms") or {}).get("memory") or {}
            return {"id": r["id"], "ms": float(mem.get("value") or 0), "tbps": tbps,
                    "GB": float((mem.get("inputs") or {}).get("memory_GB") or 0)}
    return None


def roofline(m: dict) -> dict:
    """The speed-of-light table (arc/planner/roofline.py, roofline_inkling.py): per step kind and size (decode at the
    goal's loads, prefill of 8k and 100k tokens) and, for DeepSeek, per layout: the memory, compute and network lower
    bounds, the one that binds, the lowest measured step and the gap; with the hardware numbers it used and its
    assumptions. A bound says what cannot be beaten, not what will be reached."""
    from arc.fixed_benchmark import GOAL_LOADS
    f = _root() / m["roofline"]
    d = json.loads(f.read_text())
    rows = []
    for r in d.get("rows") or []:
        size = r.get("users") if r["phase"] == "decode" else r.get("tokens")
        if (r["phase"] == "decode" and size not in GOAL_LOADS) or (r["phase"] == "prefill" and size not in (8192, 100_000)):
            continue
        b, mm = r.get("bounds_ms") or {}, r.get("measured_ms") or {}
        rows.append({"id": r["id"], "layout": r["layout"], "phase": r["phase"], "size": size,
                     "unit": "users" if r["phase"] == "decode" else "tokens", "context": r.get("context"),
                     "memory_ms": (b.get("memory") or {}).get("value"), "compute_ms": (b.get("compute") or {}).get("value"),
                     "network_ms": (b.get("network") or {}).get("value"), "bound_ms": r.get("bound_ms"),
                     "binds": r.get("binds"), "measured_ms": mm.get("value"), "measured_mode": mm.get("mode"),
                     "measured_source": mm.get("source"), "gap_x": r.get("gap_x"),
                     "runs_today": (r.get("runs_today") or {}).get("can"),
                     "inputs": (b.get("memory") or {}).get("inputs")})
    hw = (d.get("hardware") or {}).get("quantities") or {}
    extra_sources = []
    if m.get("model") == "deepseek-ai/DeepSeek-V4.1-Flash":
        neon_dir = _root() / "runs" / "neon-dsv41"
        profs = sorted(neon_dir.glob("neon-tp4-v*-profile-*.json")) if neon_dir.is_dir() else []
        if profs:
            f_prof = max(profs, key=lambda p: (int(re.match(r"^neon-tp4-v(\d+)-", p.name).group(1)) if re.match(r"^neon-tp4-v(\d+)-", p.name) else 0, p.name))
            try:
                pd = json.loads(f_prof.read_text())
                setting = pd.get("setting") or f_prof.stem
                regs = {int(r["batch"]): float(r["wall_ms"]) for r in (((pd.get("result") or {}).get("step") or {}).get("regimes") or []) if r.get("batch") and r.get("wall_ms")}
                if regs:
                    for row in rows:
                        lay = str(row.get("layout") or "")
                        if "(ours)" in lay and "CP4" in lay:
                            row["layout"] = lay.replace(" (ours)", " (Dec 3 baseline)")
                        elif lay.startswith("TP4 + EP4"):
                            row["layout"] = f"TP4 + EP4, {setting} (ours)"
                            if row.get("phase") == "decode" and row.get("size") in regs:
                                val = round(regs[row["size"]], 2)
                                bnd = row.get("bound_ms")
                                row["measured_ms"] = val
                                row["measured_mode"] = f"step wall median ({setting}, 100k ctx)"
                                row["measured_source"] = f"runs/neon-dsv41/{f_prof.name}"
                                row["gap_x"] = round(val / bnd, 2) if bnd else None
                    extra_sources.append(_src(f_prof, label=f"latest TP4+EP4 step profile ({setting})"))
            except (OSError, ValueError):
                pass
    return {"generated": d.get("generated"), "commit": d.get("commit"),
            "hardware": {"gpu": (d.get("hardware") or {}).get("gpu"), "count": (d.get("hardware") or {}).get("count"),
                         "quantities": {k: {"value": v.get("value"), "unit": v.get("unit"), "label": v.get("label"),
                                            "source": v.get("source")} for k, v in hw.items()}},
            "assumptions": d.get("assumptions") or [], "rows": rows, "ops": ops(m, hw),
            "sources": [_src(f, label="the roofline table"), *extra_sources, {"label": "its page", "path": m["roofline_doc"]},
                        {"label": "the bounds' code", "path": "arc/planner/roofline.py, arc/planner/roofline_inkling.py"},
                        {"label": "the measured steps", "path": "arc/planner/fixtures (each row names its file)"}]}


def ops(m: dict, hw: dict) -> dict:
    """Per operation of each profiled step (arc/planner/roofline_ops.py): FLOPs and bytes calculated from the model's
    shapes, the time measured by the profile, and from them the intensity, the achieved TFLOP/s and the share of the roof
    at that intensity. Inkling: D-b1-1, D-gpm-1 and the prompt chunks; DeepSeek: the per-site split of B-1 (rank 0)."""
    from arc.planner import roofline_ops as RO
    out: dict = {"steps": [], "note": None, "sources": []}
    if m["slug"] != "inkling-2-mini":
        return _ds_ops(m, hw, out)
    for prof in sorted((_root() / "runs").glob(m["profile"])):
        for ctx in (8192, 227_000):  # 1 user, 8 verify rows (D-b1-1)
            f = prof / "analysis" / f"D-b1-1-split-{ctx}.json"
            if not f.exists():
                continue
            sp = json.loads(f.read_text())
            sites = sp.get("sites_ms_per_step") or {}
            got = [RO.with_time(o, sites.get(o["site"]), f"{_rel(f)} sites_ms_per_step", hw) for o in RO.decode_ops(1, ctx)]
            out["steps"].append({"id": f"decode-u1-c{ctx}", "kind": "decode", "users": 1, "context": ctx, "verify_rows": 8,
                                 "step_ms": round(float(sp.get("busy_ms_per_step") or 0), 3), "step_ms_label": "measured",
                                 "flops": RO.total(got, "flops"), "bytes": RO.total(got, "bytes"), "ops": got,
                                 "source": _src(f, label=f"D-b1-1, 1 user at {ctx:,} tokens")})
        f16 = prof / "profile" / "D-gpm-1" / "D3-16.json"
        if f16.exists():
            d16 = json.loads(f16.read_text())
            rk = (((d16.get("windows") or [{}])[0].get("recorded") or {}).get("ranks") or [{}])[0]
            names, groups = rk.get("names_ms_per_step") or {}, rk.get("ms_per_step") or {}
            ctx16 = int((d16.get("scenario") or {}).get("prompt_tokens") or 0)
            base = RO.decode_ops(16, ctx16)
            pick = lambda *ns: [o for o in base if o["op"] in ns]  # noqa: E731
            def merged(name, parts, precision):
                return {**parts[0], "op": name, "site": None, "precision": precision,
                        "flops": RO.total(parts, "flops"), "bytes": RO.total(parts, "bytes"),
                        "flops_how": "; ".join(f"{p['op']}: {p['flops_how']}" for p in parts),
                        "bytes_how": "; ".join(f"{p['op']}: {p['bytes_how']}" for p in parts)}
            att_ms = sum(float((names.get(k) or {}).get("ms") or 0) for k in ("_rel_attention_kernel", "_rel_decode_combine_kernel"))
            exp_ms = sum(float(v.get("ms") or 0) for k, v in names.items() if k.startswith("void humming<"))
            got = [RO.with_time(merged("attention (target and drafter)", pick("attention, global (target)", "attention, local (target)",
                                                                                 "attention, drafter"), "bf16"),
                                round(att_ms, 4) or None, "names_ms_per_step: _rel_attention_kernel + _rel_decode_combine_kernel", hw),
                   RO.with_time(pick("experts")[0], round(exp_ms, 4) or None, "names_ms_per_step: the humming kernels", hw),
                   RO.with_time(merged("matmuls (dense, drafter, vocabulary heads)", pick("dense GEMMs (target)", "drafter",
                                                                                         "vocabulary heads"), "bf16"),
                                groups.get("other matmuls (nvjet/cublas)"), "ms_per_step: other matmuls (nvjet/cublas)", hw)]
            out["steps"].append({"id": f"decode-u16-c{ctx16}", "kind": "decode", "users": 16, "context": ctx16, "verify_rows": 128,
                                 "verify_rows_note": "8 a user, as the deploy preset drafts 7 (assumed: this profile has no draft counters)",
                                 "context_note": "the scenario's prompt length; the tokens decoded during the profile add to it",
                                 "step_ms": rk.get("span_ms"), "step_ms_label": "measured", "flops": RO.total(got, "flops"),
                                 "bytes": RO.total(got, "bytes"), "ops": got, "source": _src(f16, label="D-gpm-1, 16 users (nsys)")})
        # the newest profile of a prompt chunk (S-step-N, the highest N): its measured chunks
        for fp in sorted((prof / "profile").glob("S-step-*/P2@b1p*.json"),
                         key=lambda x: int(x.parent.name.rsplit("-", 1)[-1]))[-1:]:
            dp = json.loads(fp.read_text())
            chunk = int((dp.get("scenario") or {}).get("chunk") or 0)
            for w in dp.get("windows") or []:
                if not chunk or not w.get("step_ms"):
                    continue
                off = int(w.get("step_index") or 0) * chunk
                got = [RO.with_time(o, None, None, hw) for o in RO.prefill_ops(chunk, off)]
                ms = float(w["step_ms"][0])
                fl = RO.total(got, "flops")
                out["steps"].append({"id": f"prefill-chunk{chunk}-at{off}", "kind": "prefill", "users": 1, "chunk": chunk,
                                     "context": off, "step_ms": ms, "step_ms_label": "measured",
                                     "flops": fl, "bytes": RO.total(got, "bytes"),
                                     "achieved_tflops": round(fl / (ms / 1e3) / 1e12, 3) if fl and ms else None,
                                     "ops_note": "per-operation time not measured for a prompt chunk: only the chunk's",
                                     "ops": got, "source": _src(fp, label=f"{fp.parent.name}, prompt chunk {w.get('step_index')}")})
    out["sources"] = [s["source"] for s in out["steps"]] + [{"label": "the formulas", "path": "arc/planner/roofline_ops.py"}]
    return out


def _ds_ops(m: dict, hw: dict, out: dict) -> dict:
    """DeepSeek's decode & prefill steps: prefers latest verified TP4+EP4 CUPTI profile in runs/neon-dsv41/
    (covering b=1, 2, 4, 8, 16 @100k + prefill 4096 @0k/32k/98k), falling back to legacy B-1 per-site split."""
    from arc.planner import roofline_ops as RO
    neon_dir = _root() / "runs" / "neon-dsv41"
    profs = sorted(neon_dir.glob("neon-tp4-v*-profile-*.json")) if neon_dir.is_dir() else []
    if profs:
        f_prof = max(profs, key=lambda p: (int(re.match(r"^neon-tp4-v(\d+)-", p.name).group(1)) if re.match(r"^neon-tp4-v(\d+)-", p.name) else 0, p.name))
        try:
            pd = json.loads(f_prof.read_text())
            setting = pd.get("setting") or f_prof.stem
            step_d = (pd.get("result") or {}).get("step") or {}
            regs = step_d.get("regimes") or []
            sizes = []
            for r in regs:
                u = int(r.get("batch") or 0)
                wall = float(r.get("wall_ms") or 0)
                ctx = int(r.get("context_tokens") or 100000)
                if not u or wall <= 0:
                    continue
                sizes.append(u)
                # Map CUPTI kernel durations to the roofline_ops buckets
                by_b = {"experts": 0.0, "dense": 0.0, "attn": 0.0, "net": 0.0, "other": 0.0}
                for k in r.get("kernels") or []:
                    if not isinstance(k, dict):
                        continue
                    ms = float(k.get("us_per_step") or 0) / 1000.0
                    kl = str(k.get("name") or "").lower()
                    if "humming" in kl or "moe" in kl or "align_block" in kl or "epilogue" in kl:
                        by_b["experts"] += ms
                    elif "block32" in kl or "cublas" in kl or "nvjet" in kl or "gemm" in kl or "bmm" in kl or "fp8" in kl:
                        by_b["dense"] += ms
                    elif "_k1_" in kl or "sparse_attn" in kl or "flash" in kl or "paged" in kl or "attn" in kl or "kv" in kl:
                        by_b["attn"] += ms
                    elif "allreduce" in kl or "allgather" in kl or "nccl" in kl or "alltoall" in kl or "mnnvl" in kl:
                        by_b["net"] += ms
                    else:
                        by_b["other"] += ms
                got = []
                for o in RO.ds_decode_ops(u, ctx):
                    op_l = str(o.get("op") or "").lower()
                    if "expert" in op_l:
                        ms_val = round(by_b["experts"], 3) or None
                    elif "dense" in op_l:
                        ms_val = round(by_b["dense"], 3) or None
                    elif "attention" in op_l:
                        ms_val = round(by_b["attn"], 3) or None
                    elif "collective" in op_l or "alltoall" in op_l or "allreduce" in op_l or o.get("net_bytes"):
                        ms_val = round(by_b["net"], 3) or None
                    else:
                        ms_val = None
                    op = RO.with_time(o, ms_val, f"{_rel(f_prof)} {setting} b={u} CUPTI", hw)
                    if op.get("net_bytes") and ms_val:
                        op["achieved_net_GBps"] = round(op["net_bytes"] / (ms_val / 1e3) / 1e9, 1)
                    got.append(op)
                out["steps"].append({
                    "id": f"decode-u{u}-c{ctx}", "kind": "decode", "users": u, "context": ctx,
                    "verify_rows": 6 * u, "draft_rows": 5 * u, "gpu": f"rank 0 of 4 (TP4 + EP4, {setting})",
                    "step_ms": round(wall, 2), "step_ms_label": "measured",
                    "flops": RO.total(got, "flops"), "bytes": RO.total(got, "bytes"), "ops": got,
                    "source": _src(f_prof, label=f"{setting} CUPTI profile, {u} user{'s' if u != 1 else ''}"),
                })
            # Measured 4,096-token prompt chunks at 32k & 98k context depths
            for pf in step_d.get("prefills") or []:
                chunk = int(pf.get("tokens") or 4096)
                depth = int(pf.get("depth") or 0)
                w_ms = float(pf.get("wall_ms") or 0)
                if not chunk or w_ms <= 0:
                    continue
                pgot = [RO.with_time(o, None, None, hw) for o in RO.ds_prefill_ops(chunk, depth)]
                fl = RO.total(pgot, "flops")
                out["steps"].append({
                    "id": f"prefill-chunk{chunk}-at{depth}", "kind": "prefill", "users": 1, "chunk": chunk,
                    "context": depth, "step_ms": round(w_ms, 2), "step_ms_label": "measured",
                    "flops": fl, "bytes": RO.total(pgot, "bytes"),
                    "achieved_tflops": round(fl / (w_ms / 1e3) / 1e12, 2) if fl and w_ms else None,
                    "ops_note": f"measured 4,096-token chunk at {depth:,} cached prefix tokens ({pf.get('gpu_busy_ms', 0):.1f} ms GPU busy)",
                    "ops": pgot, "source": _src(f_prof, label=f"{setting} prefill 4096 @{depth // 1024}k"),
                })
            if sizes:
                out["note"] = f"Live CUPTI profile ({setting}, TP4+EP4) measured across {', '.join(str(u) for u in sorted(sizes))} users @100k context."
                out["sources"] = [s["source"] for s in out["steps"]] + [{"label": "the formulas", "path": "arc/planner/roofline_ops.py"}]
                return out
        except (OSError, ValueError):
            pass
    files = [f for prof in sorted((_root() / "runs").glob(m["profile"])) for f in sorted((prof / "analysis").glob("decode_sites_*.json"))]
    if not files:
        out["note"] = "no per-operation split of a step yet: the profiles split it by collective (headroom.comm)"
        return out
    f = files[-1]
    d = json.loads(f.read_text())
    sizes = []
    for label, sites in d.items():
        mm = re.match(r"(\w+) (\d+) users? @(\d+)k", label)
        if not mm or not isinstance(sites, dict):
            continue
        users, ctx = int(mm.group(2)), int(mm.group(3)) * 1000
        sizes.append(users)
        got = []
        for o in RO.ds_decode_ops(users, ctx):
            names = [n for n in (o["site"] or []) if n in sites]
            ms = round(sum(float(sites[n][0]) for n in names), 4) if names else None
            how = f"{_rel(f)} {label}: " + " + ".join(names) if names else "no site of the split names it"
            op = RO.with_time(o, ms, how, hw)
            if op.get("net_bytes") and ms:
                op["achieved_net_GBps"] = round(op["net_bytes"] / (ms / 1e3) / 1e9, 1)
            got.append(op)
        shown = {n for o in got for n in (o["site"] or [])}
        other = [n for n in sites if not n.startswith("_") and n not in shown]
        out["steps"].append({"id": f"decode-u{users}-c{ctx}", "kind": "decode", "users": users, "context": ctx,
                             "verify_rows": 6 * users, "draft_rows": 5 * users, "gpu": "rank 0 of 4 (CP4 + EP4, frozen-1203)",
                             "step_ms": sites.get("_span_ms_per_step"), "step_ms_label": "measured",
                             "flops": RO.total(got, "flops"), "bytes": RO.total(got, "bytes"), "ops": got,
                             "sites_not_mapped": other, "source": _src(f, label=f"B-1 per-site split, {label}")})
    # Also surface measured DeepSeek prompt chunks from roofline.json so the roofline chart and Prompt reading card show them.
    rf_file = _root() / m["roofline"]
    if rf_file.exists():
        try:
            rf_doc = json.loads(rf_file.read_text())
            for r in rf_doc.get("rows") or []:
                if r.get("phase") != "prefill" or "(ours)" not in str(r.get("layout") or ""):
                    continue
                meas = (r.get("measured_ms") or {}).get("value")
                if not meas:
                    continue
                toks = int(str(r.get("id") or "").rsplit("/", 1)[-1]) if str(r.get("id") or "").rsplit("/", 1)[-1].isdigit() else 0
                if not toks:
                    continue
                chunk = 4096
                n_chunks = max(1.0, toks / chunk)
                chunk_ms = round(float(meas) / n_chunks, 2)
                pgot = [RO.with_time(o, None, None, hw) for o in RO.ds_prefill_ops(chunk, toks // 2)]
                fl = RO.total(pgot, "flops")
                out["steps"].append({"id": f"prefill-chunk{chunk}-at{toks}", "kind": "prefill", "users": 1, "chunk": chunk,
                                     "context": toks, "step_ms": chunk_ms, "step_ms_label": "measured",
                                     "flops": fl, "bytes": RO.total(pgot, "bytes"),
                                     "achieved_tflops": round(fl / (chunk_ms / 1e3) / 1e12, 2) if fl and chunk_ms else None,
                                     "ops_note": f"mean chunk time ({chunk_ms} ms = {meas} ms / {n_chunks:.1f} chunks for a {toks:,}-token prompt)",
                                     "ops": pgot, "source": _src(rf_file, label=f"roofline prefill {toks:,} tok")})
        except (OSError, ValueError):
            pass
    missing = [u for u in (1, 16) if u not in sizes]  # the goal's smallest and largest loads
    out["note"] = (f"profiled at {', '.join(str(u) for u in sorted(sizes))} user{'' if sizes == [1] else 's'} only" +
                   (f"; no {' or '.join(str(u) for u in missing)}-user window exists" if missing else ""))
    out["sources"] = [s["source"] for s in out["steps"]] + [{"label": "the formulas", "path": "arc/planner/roofline_ops.py"}]
    return out


# this module's own sections; research() serves model_research's base for the goal, loads, now testing, experiments,
# needs you and ship, and this module's roofline and headroom
SECTIONS = {"goal": goal, "loads": loads, "now_testing": now_testing, "experiments": experiments,
            "headroom": headroom, "roofline": roofline, "needs_you": needs_you, "ship": ship}


RESEARCH_TTL_S = 15.0  # both routes and every page that opens at once share one computation (as app_api's stages cache)
_research_cache: dict = {}
_research_locks: dict = {}


def research(slug: str) -> dict:
    """The one research view, computed once per RESEARCH_TTL_S for every caller (the Home page asks both routes of
    both models at once); `now` is the time of the answer."""
    import threading
    lock = _research_locks.setdefault(slug, threading.Lock())
    with lock:
        hit = _research_cache.get(slug)
        if hit and time.time() - hit[0] < RESEARCH_TTL_S:
            return {**hit[1], "now": time.time()}
        out = _research(slug)
        _research_cache[slug] = (time.time(), out)
        return out


def _research(slug: str) -> dict:
    """The one research view of a model; both routes serve it (GET /app/research/{slug} and GET
    /app/models/{slug}/research). arc/model_research.py assembles the goal, the standing of one setting at every load,
    what is being tested, the experiment log, the plan, the falloff, correctness, what needs the owner and whether it
    ships (its rows: one setting, model_research.current_setting; other settings behind loads.other_settings); this
    module adds the roofline (bounds and per-operation work) and the headroom against the roofline's floor (with the
    collectives for DeepSeek). A section that cannot be read is said, never guessed."""
    from arc import model_research
    m = {**MODELS[slug], "slug": slug}
    try:
        out: dict = dict(model_research.research(slug))
    except Exception as e:  # noqa: BLE001
        out = {"model": m["model"], "slug": slug, "errors": {"base": f"{type(e).__name__}: {e}"[:400]}}
    out["errors"] = dict(out.get("errors") or {})
    out["now"] = time.time()
    for name, fn in (("roofline", roofline), ("headroom", headroom)):
        try:
            out[name] = fn(m)
        except Exception as e:  # noqa: BLE001
            out[name] = None
            out["errors"][name] = f"{type(e).__name__}: {e}"[:400]
    return out

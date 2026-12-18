"""Spend: `modal billing report` by `arc-*` app (measured), plus a list-price estimate for leased GPU time the bill
has not caught up with yet (billing lags by about an hour).

One cached report is shared by every process (state/billing_cache.json, refreshed at most every REFRESH_S under a
file lock), so the launcher, each orchestrator and the board feed don't each call Modal.
"""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import time
from datetime import datetime, timezone

from arc import canonical, env as arc_env, gpu_lease
from arc.gpu_lease import LOG as LEASE_LOG, ROOT, _alive
from arc.spec import GPUS, app_prefix

MODAL = arc_env.modal_bin()
CACHE = canonical.state("billing_cache.json", ROOT)  # one cache for every checkout
REFRESH_S = 600.0
START = "2026-12-01"
OURS = ("arc-", "lane-")  # the names our Modal apps start with


def _ts(s: str | None) -> float | None:
    if not s:
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S"):
        try:
            d = datetime.strptime(s, fmt)
            if d.tzinfo is None:
                d = d.replace(tzinfo=timezone.utc)  # billing intervals are UTC
            return d.timestamp()
        except ValueError:
            continue
    return None


def billing(max_age_s: float = REFRESH_S, refresh: bool = True) -> dict:
    """{"t": fetched_at, "rows": [...], "error": str|None}; refreshes when older than max_age_s."""
    if os.environ.get("ARC_JOB_MODULE", "").strip() or os.environ.get("ARC_OFFLINE", "").strip() == "1":
        return {"t": 0, "rows": [], "error": None}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    try:
        cur = json.loads(CACHE.read_text())
    except (OSError, json.JSONDecodeError):
        cur = {"t": 0, "rows": [], "error": None}
    if not refresh or time.time() - cur.get("t", 0) < max_age_s:
        return cur
    with open(str(CACHE) + ".lock", "a+") as lk:
        try:
            fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return cur  # someone else is refreshing; use what we have
        try:
            out = subprocess.run([MODAL, "billing", "report", "--start", START, "--resolution", "h", "--json"],
                                 capture_output=True, text=True, timeout=180)
            rows = [r for r in json.loads(out.stdout) if str(r.get("description", "")).startswith(OURS)]
            cur = {"t": time.time(), "rows": rows, "error": None}
        except Exception as e:  # noqa: BLE001
            cur = {**cur, "t": time.time() - max_age_s + 120, "error": f"{type(e).__name__}: {e}"[:200]}
        CACHE.write_text(json.dumps(cur))
    return cur


def lease_rows(prefix: str) -> list[dict]:
    """Leases whose label starts with `prefix`: {id, label, gpus, start, end, active, lost}."""
    rows = []
    if LEASE_LOG.exists():  # under the lease log's shared lock, as arc.gpu_lease reads it: a line being appended by
        with open(LEASE_LOG) as fh:  # another process is never read half-written
            fcntl.flock(fh, fcntl.LOCK_SH)
            rows = gpu_lease.parse(fh.read())
    by: dict[str, dict] = {}
    for r in rows:
        if r["op"] == "acquire" and str(r.get("label", "")).startswith(prefix):
            by[r["id"]] = {"id": r["id"], "label": r["label"], "gpus": r["gpus"], "start": _ts(r["t"]), "end": None,
                           "pid": r.get("pid")}
        elif r["op"] == "release" and r["id"] in by:
            by[r["id"]]["end"] = _ts(r["t"])
    out = []
    for v in by.values():
        live = v["end"] is None and v.get("pid") and _alive(v["pid"])
        v["active"] = bool(live)
        v["lost"] = v["end"] is None and not live
        v.pop("pid", None)
        out.append(v)
    return sorted(out, key=lambda v: v["start"] or 0)


def release_apps(rid: str) -> set[str]:
    """The apps of the releases this run deployed (arc-rel-*, arc/release.py): their cost is the run's. A run that only
    built a release, and another run that deployed the same one, each count their own deploys' leases; the bill names
    the app once, so it counts for the run whose deploy of it is on record."""
    from arc import ledger
    if not (ledger.ROOT / "runs" / rid / "ledger" / "releases.jsonl").exists():
        return set()   # read only: ledger.read would create the run's folder (a run in another home has none here)
    return {str(r["app"]) for r in ledger.read(rid, "releases") if r.get("kind") == "deploy_started" and r.get("app")}


def run_spend(rid: str, gpu: str, budget: float, dry: bool = False, refresh: bool = True) -> dict:
    """Billed spend for the run's apps (arc-run-<rid>-* and the releases it deployed) plus leased GPU-hours after the
    last billed hour at list price. A lost lease (owner died without a release) is counted up to now by its owner's
    absence: not at all."""
    leases = lease_rows(f"run-{rid}-")
    now = time.time()
    gpu_h = sum(v["gpus"] * ((v["end"] or now) - v["start"]) / 3600 for v in leases if v["start"] and not v["lost"])
    if dry:
        return {"budget_usd": budget, "total_usd": 0.0, "billed_usd": 0.0, "estimated_usd": 0.0, "billed_through": None,
                "gpu_hours": 0.0, "by_app": {}, "series": [],
                "rule": "dry run: no Modal apps, no GPU, $0"}
    b = billing(refresh=refresh)
    pre, served = app_prefix(rid), release_apps(rid)
    hourly: dict[float, float] = {}
    by_app: dict[str, float] = {}
    for r in b.get("rows") or []:
        name = str(r.get("description", ""))
        if not name.startswith(pre) and name not in served:
            continue
        c = float(r.get("cost") or 0)
        by_app[name] = by_app.get(name, 0.0) + c
        t = _ts(r.get("interval_start"))
        if t is not None:
            hourly[t] = hourly.get(t, 0.0) + c
    billed_through = max(hourly) + 3600 if hourly else None
    price = (GPUS.get(gpu) or {}).get("usd_per_h")  # no list price: unknown, never another GPU's rate
    est = 0.0
    for v in leases:
        if not v["start"] or v["lost"] or price is None:
            continue
        a, e = max(v["start"], billed_through or 0), v["end"] or now
        if e > a:
            est += v["gpus"] * (e - a) / 3600 * price
    series, acc = [], 0.0
    for t in sorted(hourly):
        acc += hourly[t]
        series.append({"t": t + 3600, "usd": round(acc, 2)})
    billed = sum(by_app.values())
    tail = (f"leased {gpu}-hours after the last billed hour x ${price}/h list price (GPU only)" if price is not None
            else f"leased {gpu}-hours after the last billed hour are not estimated: no list price for {gpu}")
    return {"budget_usd": budget, "billed_usd": round(billed, 2),
            "estimated_usd": round(est, 2) if price is not None else None, "price_known": price is not None,
            "total_usd": round(billed + est, 2), "billed_through": billed_through, "gpu_hours": round(gpu_h, 3),
            "by_app": {k: round(v, 3) for k, v in by_app.items()}, "series": series,
            "rule": f"billed (modal billing report, apps {pre}*" + (f" and {', '.join(sorted(served))}" if served else "")
                    + f") + {tail}",
            "billing_age_s": round(now - b["t"]) if b.get("t") else None, "billing_error": b.get("error")}

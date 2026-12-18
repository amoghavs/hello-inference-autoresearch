"""The merge gate's quality rule (the owner's, Dec 3 2026; docs/fidelity_gate.md): for every benchmark the run requires,
the candidate's score may be at most `accuracy_tol` (0.01: one percentage point; the owner, 2026-12-04 01:54: 'let's loosen the error to -1%. -0.5% is too tight') below the reference's score on the
same questions. Higher has no limit. It is a comparison of the two scores as measured: no statistical band loosens or
tightens it. The benchmarks are GSM8K (unless accuracy_eval is "none") and every eval in spec.fidelity.evals
(docs/evals.md). A benchmark that either side did not measure fails, and so does a run that requires none: quality that
nobody measured never passes.

    ok, why, details = accuracy_check(res, base, ref, spec)
    broken_output(res, ref)   what is wrong with a candidate's outputs whatever its score (NaN, empty, no answers)

res, base and ref are job results (a candidate, the accepted engine, the reference phase): `accuracy` is GSM8K
({eval, n, acc, stderr, no_answer, empty}); `evals` is a list of {eval, n, acc, stderr, empty, grader, correct},
`correct` being 0/1 per row in the reference's row order (infra/launcher/evals.score).
"""
from __future__ import annotations

import math

from infra.launcher import evals, gsm8k

OLD_DEFAULT_N = 200  # GSM8K questions before the size followed the tolerance
RULE = "benchmark-v1"  # the score rule above


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def needs_escalation(check: dict, escalate_n: int | None, min_p: float = .01) -> bool:
    """A paired failure can justify a larger sample, never a looser tolerance."""
    p = check.get("p_value")
    if escalate_n is None or check.get("pass") is not False or p is None:
        return False
    try:
        return (int(check.get("n") or 0) < escalate_n and float(p) > min_p
                and int(check.get("errors") or 0) == 0)
    except (TypeError, ValueError, OverflowError):
        return False


def _score(name: str, said: str, cand: dict | None, ref: dict | None, base: dict | None, tol: float) -> dict:
    """One benchmark: the candidate's score against the reference's on the same questions."""
    cand, ref = cand or {}, ref or {}
    out = {"eval": name, "n": cand.get("n"), "acc": cand.get("acc"), "ref_acc": ref.get("acc"),
           "base_acc": (base or {}).get("acc"), "allowed_drop": tol, "rule": RULE, "pass": False}
    errors = int(cand.get("errors") or 0) + int(ref.get("errors") or 0)
    if errors > 0:
        return {**out, "errors": errors, "why": f"{name}: transport errors invalidate the comparison"}
    if not (_num(ref.get("acc")) and ref.get("n")):
        return {**out, "why": f"{name}: cannot pass: the reference has no score on it to compare with"}
    if not (_num(cand.get("acc")) and cand.get("n")):
        return {**out, "why": f"{name}: not measured on the candidate"}
    n = int(ref["n"])
    if int(cand["n"]) != n:
        return {**out, "why": f"{name}: not the same questions: the candidate answered {cand['n']}, the reference {n}"}
    drop = ref["acc"] - cand["acc"]
    rc, cc = ref.get("correct"), cand.get("correct")
    if rc and cc and len(rc) == len(cc) == n:  # per question, when both sides have it: the exact drop, and the counts
        drop = (sum(rc) - sum(cc)) / n
        out["losses"] = sum(1 for r, c in zip(rc, cc) if r and not c)
        out["wins"] = sum(1 for r, c in zip(rc, cc) if c and not r)
        out["p_value"] = round(evals.sign_p(out["losses"], out["wins"]), 6)  # information only
    out["drop"] = round(drop, 5)
    out["pass"] = drop <= tol + 1e-9
    how = (f"{100 * drop:.2f} points below" if drop > 1e-9 else f"{-100 * drop:.2f} points above" if drop < -1e-9
           else "equal to")
    counts = f" ({out['losses']} lost, {out['wins']} gained)" if "losses" in out else ""
    out["why"] = (f"{said} {cand['acc']} is {how} the reference's {ref['acc']} on the same {n:,} questions{counts}; at "
                  f"most {100 * tol:g} point{'' if 100 * tol == 1 else 's'} below passes")
    return out


def _named(result: dict, name: str) -> dict | None:
    return next((e for e in result.get("evals") or [] if e.get("eval") == name), None)


def eval_sizes(spec, root, gsm8k_measured: int | None = None) -> list[dict]:
    """Before any run, per eval: the chance a harmless change fails it at its size and the user's tolerance, the size
    that keeps that at eval_alpha, and when the eval is smaller, the owner's choice (evals.size_check).
    gsm8k_measured: the questions the reference already answered (a resumed run keeps that size)."""
    f = spec.fidelity
    out = [evals.size_check(es.name, len(es.rows(root)), f.accuracy_tol if es.tol is None else es.tol,
                            f.eval_alpha, es.discord or evals.HARMLESS_DISCORD, es.accept_small, sign_test=False)
           for es in f.evals]
    if f.accuracy_eval == "gsm8k":
        out.insert(0, gsm8k_size(spec, gsm8k_measured))
    return out


def gsm8k_size(spec, measured: int | None = None) -> dict:
    """GSM8K's size in the plan: the questions the run asks (Fidelity.gsm8k_n), its wrong-fail rate, and what they
    cost per measurement (the reference, the engine and every gate each answer them once)."""
    f = spec.fidelity
    n, asked = measured or f.gsm8k_n(), f.accuracy_n
    d = evals.size_check("gsm8k", n, f.accuracy_tol, f.eval_alpha, accepted=f.accuracy_accept_small,
                         add="raise accuracy_n", accept="set accuracy_accept_small", sign_test=False,
                         most=gsm8k.FULL)
    minutes = n * gsm8k.SECONDS_PER_QUESTION / 60
    old = OLD_DEFAULT_N * gsm8k.SECONDS_PER_QUESTION / 60
    usd = spec.usd_per_hour() / 60
    d["cost"] = {"minutes": round(minutes, 2), "usd": round(minutes * usd, 2),
                 "added_minutes": round(minutes - old, 2), "added_usd": round((minutes - old) * usd, 2),
                 "per": "measurement (the reference, the engine and each gate)",
                 "basis": f"{gsm8k.SECONDS_PER_QUESTION} s a question measured at 64 concurrent"}
    d["asked"], d["measured"] = asked, measured
    d["asked_wrong_fail"] = (round(evals.harmless_fail_rate(asked, f.accuracy_tol, 0.0, evals.HARMLESS_DISCORD), 4)
                             if asked is not None else None)  # the rate at the owner's size, for "accept smaller"
    cost = (f"; about {minutes:.1f} min (${minutes * usd:.2f}) on {spec.hardware.count}x {spec.hardware.gpu} per "
            f"measurement, {minutes - old:+.1f} min (${(minutes - old) * usd:+.2f}) against the old fixed "
            f"{OLD_DEFAULT_N}")
    if measured:
        d["text"] = f"gsm8k: the reference measured {measured} questions and the run keeps them. " + d["text"]
    elif asked is not None and asked != n and not f.accuracy_accept_small:
        d["text"] = (f"gsm8k: {n} questions, raised from your {asked}, which is too small for your tolerance "
                     f"{f.accuracy_tol:g} (expect wrong fails up to {d['asked_wrong_fail']:.0%}); "
                     f"set accuracy_accept_small to keep {asked}. " + d["text"].split(": ", 1)[1])
    d["text"] += cost
    return d


def _nonfinite(value, path: str = ""):
    if isinstance(value, dict):
        for k, v in value.items():
            yield from _nonfinite(v, f"{path}.{k}" if path else str(k))
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            yield from _nonfinite(v, f"{path}[{i}]")
    elif isinstance(value, float) and not math.isfinite(value):
        yield path, value


def broken_output(res: dict, ref: dict | None) -> list[str]:
    """What makes a candidate's outputs broken whatever its score: NaN logprobs, answers that are empty where the
    reference's are not, a benchmark it answered nothing on, a load that produced no tokens, a failed leak probe."""
    out, ref = [], ref or {}
    fid = res.get("fidelity") or {}
    if fid.get("nan_positions"):
        out.append(f"NaN logprobs at {fid['nan_positions']} positions the reference scored")
    if fid and fid.get("tokens") == 0:
        out.append("no tokens scored for fidelity")
    for path, value in _nonfinite(fid):
        label = "NaN" if math.isnan(value) else "Infinity"
        out.append(f"{label} in the fidelity numbers ({path})")
    theirs = {e.get("eval"): e for e in [ref.get("accuracy") or {}, *(ref.get("evals") or [])]}
    for e in [res.get("accuracy") or {}, *(res.get("evals") or [])]:
        name, n, empty = e.get("eval") or "gsm8k", int(e.get("n") or 0), e.get("empty") or 0
        before = (theirs.get(e.get("eval")) or {}).get("empty") or 0
        if int(e.get("errors") or 0) > 0:
            out.append(f"{name}: {e['errors']} transport errors")
        if _num(e.get("acc")) is False and e.get("acc") is not None:
            out.append(f"{name}: its score is not a number")
        if n and (e.get("no_answer") == n or empty == n):
            out.append(f"{name}: the engine answered none of the {n:,} questions")
        elif empty > before:
            out.append(f"{name}: {empty} empty answers (the reference has {before})")
    for p in res.get("points") or []:
        if p.get("output_tokens") == 0 or p.get("total_output") == 0:
            out.append(f"no output tokens under load at c{p.get('conc')}")
    probe = res.get("leak_probe")
    if isinstance(probe, dict) and probe.get("pass") is False:
        out.append(f"the leak probe failed: {probe.get('why') or 'a position saw a later token'}")
    return out


def accuracy_check(res: dict, base: dict, ref: dict, spec) -> tuple[bool, str, dict]:
    """Every required benchmark of a candidate (module docstring). ok is True only when there is at least one and all
    pass."""
    f, base, ref = spec.fidelity, base or {}, ref or {}
    details: dict = {"rule": RULE, "gsm8k": None, "evals": []}
    if f.accuracy_eval != "none":
        details["gsm8k"] = _score("gsm8k", "accuracy", res.get("accuracy"), ref.get("accuracy"), base.get("accuracy"),
                                  f.accuracy_tol)
    for es in f.evals:
        tol = f.accuracy_tol if es.tol is None else es.tol
        d = _score(es.name, es.name, _named(res, es.name), _named(ref, es.name), _named(base, es.name), tol)
        if not d["pass"] and d.get("drop") is not None:  # a fail on an eval too small for the tolerance says so
            size = evals.size_check(es.name, d["n"], tol, f.eval_alpha, es.discord or evals.HARMLESS_DISCORD,
                                    es.accept_small, sign_test=False)
            if size["too_small"]:
                d["why"] += f" ({size['text']})"
        details["evals"].append(d)
    checks = ([details["gsm8k"]] if details["gsm8k"] else []) + details["evals"]
    if not checks:
        return False, ("cannot pass: this run requires no benchmark (fidelity.accuracy_eval is none and there are no "
                       "evals), so its quality was not measured"), details
    ok = all(c["pass"] for c in checks)
    shown = checks if ok else [c for c in checks if not c["pass"]]
    return ok, "; ".join(c["why"] for c in shown), details

"""Accuracy evals besides GSM8K: the user's own rows and two small built-ins, scored identically for the reference and
every candidate, and the paired decision rule the merge gate applies to them (stdlib only: it ships to the jobs).

A row (one JSON object per line of the user's file):
    {"id": "q1", "prompt": "..." | "messages": [{"role": ..., "content": ...}], "expected": ...,
     "grader": "exact" | "regex" | "numeric" | "contains" | "tool_call", "tools": [...], "max_tokens": 512, "tol": 0}
`grader` defaults to "exact". `tools` go to the chat template (template_kwargs), as a tool-calling client sends them.
Graders are named functions from GRADERS; a row cannot bring code. Prompts are rendered once, on the reference side;
candidates decode the identical token ids greedily (as for GSM8K, infra/launcher/gsm8k.py).

Decision rule: arc/accuracy.py (the owner's, Dec 3 2026): the candidate's score may be at most the tolerance below the
reference's on the same rows. The paired check below (RULE: net losses, and an exact sign test on the rows that changed)
was the rule before; its counts are reported, and its maths still sizes an eval before a run.
"""
from __future__ import annotations

import functools
import json
import math
import random
import re

try:
    from . import gsm8k
except ImportError:  # in a job the launcher's modules sit flat on sys.path
    import gsm8k

RULE = "paired-sign-v1"
END_TOKENS = ("<|return|>", "<|end|>", "<|im_end|>", "</s>", "<|eot_id|>", "<|endoftext|>", "<｜end▁of▁sentence｜>")


# ---- rows -----------------------------------------------------------------------------------------------------------
def parse_rows(text: str) -> list[dict]:
    """The user's JSONL rows, checked: a prompt or messages, an expected answer, a known grader. Raises ValueError
    naming the line."""
    rows = []
    for i, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"line {i}: not JSON ({e.msg})") from None
        if not isinstance(r, dict):
            raise ValueError(f"line {i}: a row is a JSON object")
        if not (isinstance(r.get("prompt"), str) or isinstance(r.get("messages"), list)):
            raise ValueError(f"line {i}: needs a 'prompt' string or a 'messages' list")
        if "expected" not in r:
            raise ValueError(f"line {i}: needs 'expected'")
        g = r.setdefault("grader", "exact")
        if g not in GRADERS:
            raise ValueError(f"line {i}: unknown grader {g!r}; choose from {', '.join(GRADERS)}")
        if g == "regex":
            try:
                re.compile(r["expected"])
            except (re.error, TypeError) as e:
                raise ValueError(f"line {i}: 'expected' is not a regular expression ({e})") from None
        r.setdefault("id", f"row{len(rows)}")
        rows.append(r)
    if not rows:
        raise ValueError("no rows")
    return rows


def messages(row: dict) -> list[dict]:
    return row.get("messages") or [{"role": "user", "content": row["prompt"]}]


def template_kwargs(row: dict) -> dict:
    return {"tools": row["tools"]} if row.get("tools") else {}


# ---- graders: (raw output text, expected, row) -> correct -------------------------------------------------------
def answer_text(text: str) -> str:
    """The final answer: after any reasoning (</think>, gpt-oss's final channel), without end-of-turn tokens."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    for mk in gsm8k.FINAL_MARKERS:
        if mk in text:
            text = text.rsplit(mk, 1)[1]
    for t in END_TOKENS:
        text = text.replace(t, "")
    return text.strip()


def _norm(s) -> str:
    return " ".join(str(s).casefold().split()).rstrip(".")


def _any(expected) -> list:
    return expected if isinstance(expected, list) else [expected]


def grade_exact(text: str, expected, row: dict) -> bool:
    a = _norm(answer_text(text))
    return any(a == _norm(e) for e in _any(expected))


def grade_contains(text: str, expected, row: dict) -> bool:
    a = _norm(answer_text(text))
    return any(_norm(e) in a for e in _any(expected))


def grade_regex(text: str, expected, row: dict) -> bool:
    return re.search(expected, answer_text(text), re.S) is not None


def grade_numeric(text: str, expected, row: dict) -> bool:
    """The last number of the answer (after '####' when present, as GSM8K) within the row's absolute `tol`."""
    pred = gsm8k.extract(answer_text(text))
    if pred is None:
        return False
    tol = float(row.get("tol", 0) or 0)
    for e in _any(expected):
        try:
            if abs(float(pred) - float(str(e).replace(",", ""))) <= tol + 1e-9 * max(1.0, abs(float(pred))):
                return True
        except ValueError:
            continue
    return False


# a function name (gpt-oss harmony "to=functions.NAME", Kimi "functions.NAME:0", DeepSeek "tool▁sep｜>NAME"), then only
# whitespace, code fences, "json" or special tokens up to its JSON arguments
_NAMED = re.compile(r"(?:functions\.|tool▁sep｜>)([\w.\-]+)(?::\d+)?")
_GAP = re.compile(r"(?:\s|`|json|<\|\w+\|>)*")


def tool_calls(text: str) -> list[tuple[str, dict]]:
    """Every (name, arguments) tool call in raw output: a JSON object with name + arguments/parameters (Hermes, Qwen,
    Llama, Mistral), or a function name followed by a JSON object of arguments (gpt-oss, Kimi, DeepSeek)."""
    dec, calls = json.JSONDecoder(), []
    names = [(m.end(), m.group(1)) for m in _NAMED.finditer(text)]
    i = text.find("{")
    while i >= 0:
        try:
            obj, end = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str) and ("arguments" in obj or "parameters" in obj):
            args = obj.get("arguments", obj.get("parameters"))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = None
            calls.append((obj["name"], args if isinstance(args, dict) else {}))
        elif isinstance(obj, dict):
            named = [n for pos, n in names if pos <= i and _GAP.fullmatch(text, pos, i)]
            if named:
                calls.append((named[-1], obj))
        i = text.find("{", end)
    return calls


def _same(a, b) -> bool:
    if isinstance(b, (int, float)) and not isinstance(b, bool):
        try:
            return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(b)))
        except (TypeError, ValueError):
            return False
    if isinstance(b, str):
        return isinstance(a, str) and _norm(a) == _norm(b)
    return a == b


def grade_tool_call(text: str, expected, row: dict) -> bool:
    """A call to expected["name"] whose arguments include every expected argument (strings compared without case or
    extra spaces, numbers by value); other arguments may be present."""
    want = expected.get("arguments") or {}
    return any(n == expected["name"] and all(k in args and _same(args[k], v) for k, v in want.items())
               for n, args in tool_calls(text))


GRADERS = {"exact": grade_exact, "regex": grade_regex, "numeric": grade_numeric, "contains": grade_contains,
           "tool_call": grade_tool_call}


# ---- scoring ------------------------------------------------------------------------------------------------------
def score(name: str, rows: list[dict], texts: list[str]) -> dict:
    ok = [int(bool(GRADERS[r.get("grader", "exact")](t, r["expected"], r))) for r, t in zip(rows, texts)]
    n = len(ok)
    acc = sum(ok) / n if n else 0.0
    graders = sorted({r.get("grader", "exact") for r in rows})
    stderr = round(math.sqrt(acc * (1 - acc) / n), 4) if n else None
    return {"eval": name, "n": n, "acc": round(acc, 4), "stderr": stderr,
            "rule": RULE, "grader": graders[0] if len(graders) == 1 else "mixed",
            "empty": sum(gsm8k.blank(t) for t in texts), "correct": ok}


# ---- the decision rule ----------------------------------------------------------------------------------------------
def sign_p(losses: int, wins: int) -> float:
    """One-sided exact sign test: P(X >= losses) for X ~ Binomial(losses + wins, 1/2); 1 with no discordant rows."""
    k = losses + wins
    if k == 0:
        return 1.0
    return sum(math.comb(k, j) for j in range(losses, k + 1)) / 2 ** k


def paired_check(ref_correct: list[int], cand_correct: list[int], tol: float, alpha: float) -> dict:
    """RULE on one eval, row by row: pass, the counts, and why. Not the gate's rule since Dec 3 2026 (arc/accuracy.py)."""
    if len(ref_correct) != len(cand_correct) or not ref_correct:
        return {"pass": False, "why": f"rows differ: reference {len(ref_correct)}, candidate {len(cand_correct)}"}
    n = len(ref_correct)
    losses = sum(1 for r, c in zip(ref_correct, cand_correct) if r and not c)
    wins = sum(1 for r, c in zip(ref_correct, cand_correct) if c and not r)
    net = (losses - wins) / n
    allowed_rows = math.floor(tol * n + 1e-9)
    p = sign_p(losses, wins)
    over_tol, significant = net > tol + 1e-12, p <= alpha
    counts = f"{losses} lost, {wins} gained of {n} rows"
    if over_tol and significant:
        why = f"{counts}: net loss {net:.3f} > your tolerance {tol:g}, and the sign test p={p:.3g} <= {alpha:g}"
    elif over_tol:
        why = (f"{counts}: net loss {net:.3f} > your tolerance {tol:g} (at most {allowed_rows} net rows); "
               f"your tolerance is the stricter (sign test p={p:.3g} > {alpha:g})")
    elif significant:
        why = (f"{counts}: the sign test p={p:.3g} <= {alpha:g} is the stricter (net loss {net:.3f} is within your "
               f"tolerance {tol:g})")
    else:
        why = f"{counts}: net loss {net:.3f} within your tolerance {tol:g}; sign test p={p:.3g} > {alpha:g}"
    return {"pass": not (over_tol or significant), "n": n, "losses": losses, "wins": wins, "net_drop": round(net, 4),
            "allowed_drop": tol, "allowed_rows": allowed_rows, "p_value": round(p, 6), "alpha": alpha,
            "bound": "both" if over_tol and significant else "tolerance" if over_tol else "sign test" if significant
            else None, "why": why}


# ---- before any run: is the eval big enough for the user's tolerance? -----------------------------------------------
# A harmless engine still answers some rows differently from the reference (its own numerics, batching): measured GSM8K
# row agreement between Resin and the vLLM reference was 0.92 to 0.975 (runs of 2026-12-01/02), so 8% by default.
HARMLESS_DISCORD = 0.08


def _log_binom(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _half_tail(k: int, lo: int) -> float:
    """P(X >= lo) for X ~ Binomial(k, 1/2), summed in log space from `lo` until the terms vanish."""
    out, j = 0.0, max(lo, 0)
    while j <= k:
        t = math.exp(_log_binom(k, j) - k * math.log(2))
        out += t
        if j > k / 2 and t < 1e-16 * max(out, 1e-300):
            break
        j += 1
    return min(out, 1.0)


@functools.lru_cache(maxsize=65536)
def _sign_reject_from(k: int, alpha: float) -> int:
    """The fewest losses among k discordant rows at which the sign test rejects (p <= alpha); k + 1 if none."""
    if alpha <= 0:  # no sign test (a tolerance-only rule)
        return k + 1
    lo = int(k / 2 + 1.6449 * math.sqrt(k) / 2)  # near the boundary, then step to it
    while lo > 0 and _half_tail(k, lo - 1) <= alpha:
        lo -= 1
    while lo <= k and _half_tail(k, lo) > alpha:
        lo += 1
    return lo


@functools.lru_cache(maxsize=4096)
def harmless_fail_rate(n: int, tol: float, alpha: float, discord: float = HARMLESS_DISCORD) -> float:
    """P(RULE rejects a harmless change) at n rows: each row is discordant with the reference with chance `discord`,
    and a discordant row is as likely lost as won. Exact sums over the binomials (the far tails are dropped)."""
    if n <= 0 or discord <= 0:
        return 0.0
    sd = math.sqrt(n * discord * (1 - discord))
    total = 0.0
    for k in range(max(0, int(n * discord - 7 * sd) - 2), min(n, int(n * discord + 7 * sd) + 3) + 1):
        pk = math.exp(_log_binom(n, k) + k * math.log(discord) + (n - k) * math.log1p(-discord)) if discord < 1 else (
            1.0 if k == n else 0.0)
        by_tol = int((k + n * (tol + 1e-12)) // 2) + 1  # fewest losses with (losses - wins) / n > tol
        total += pk * _half_tail(k, min(by_tol, _sign_reject_from(k, alpha)))
    return min(total, 1.0)


@functools.lru_cache(maxsize=1024)
def min_rows(tol: float, alpha: float, discord: float = HARMLESS_DISCORD, cap: int = 100_000,
             target: float | None = None) -> int | None:
    """About the fewest rows at which a harmless change fails at most `target` (default alpha) of the time under
    RULE at level alpha; None when no size up to `cap` does (a tolerance of 0 fails about half of all harmless
    changes at any n)."""
    target = alpha if target is None else target
    if tol <= 0 or cap < 1:
        return None
    # The rate rises *within* a fixed loss allowance and drops when another loss is
    # allowed. Binary search on n can skip a passing tooth, even at the cap. Start
    # at the usual 16-row pilot (not a spuriously safe one-question benchmark),
    # then visit each new allowance in order. Check both parities for high discord.
    step = tol + 1e-12  # same rounding as by_tol in harmless_fail_rate
    n = min(16, cap)
    while n <= cap:
        if harmless_fail_rate(n, tol, alpha, discord) <= target:
            return n
        if discord > .5 and n < cap and harmless_fail_rate(n + 1, tol, alpha, discord) <= target:
            return n + 1
        n = max(n + 1, math.ceil((math.floor(n * step) + 1) / step))
    return None


def size_check(name: str, n: int, tol: float, alpha: float, discord: float = HARMLESS_DISCORD,
               accepted: bool = False, add: str = "add rows", accept: str = "accept (accept_small)",
               sign_test: bool = True, most: int | None = None) -> dict:
    """What the plan shows for one eval before any run: the wrong-fail rate at its size, the size that keeps it at
    alpha, and, when the eval is smaller, the owner's choice (add rows, or accept). The rule itself never changes.
    `add`/`accept` name the owner's two choices; sign_test=False sizes a tolerance-only rule (GSM8K's); `most` is
    the most rows the eval has (GSM8K's test split)."""
    level = alpha if sign_test else 0.0
    rate = harmless_fail_rate(n, tol, level, discord)
    small = rate > alpha + 1e-9
    if not small:
        text = (f"{name}: {n} rows; a harmless change fails at most {rate:.1%} of the time at your tolerance "
                f"{tol:g} (stated: {alpha:.0%})")
        need = None
    else:
        need = min_rows(tol, level, discord, target=alpha)
        fix = (f"{add} to at least {need:,}" if need and (most is None or need <= most) else
               f"raise your tolerance (it would take about {need:,} rows; the eval has {most:,})" if need else
               "raise your tolerance above 0 (no number of rows is enough)")
        text = (f"{name}: this eval is too small for your tolerance: expect wrong fails up to {rate:.0%} "
                f"({n} rows at tolerance {tol:g}, if a harmless engine answers {discord:.0%} of rows differently); "
                + ("accepted by the owner; the rule is unchanged" if accepted else f"{fix}, or {accept}"))
    return {"eval": name, "n": n, "tol": tol, "alpha": alpha, "discord": discord, "wrong_fail": round(rate, 4),
            "min_rows": need, "too_small": small, "accepted": accepted, "text": text}


# ---- built-in evals: small, deterministic ---------------------------------------------------------------------------
_WORDS = ("the river", "a quiet town", "the old library", "an engineer", "the harbour", "every winter", "the committee",
          "a long report", "the morning train", "the market square", "a careful audit", "the north road")
_VERBS = ("described", "reviewed", "mentioned", "ignored", "measured", "remembered", "recorded", "questioned")
_KEYS = ("Amber", "Basalt", "Cobalt", "Delta", "Ember", "Fjord", "Garnet", "Harbor", "Indigo", "Juniper", "Kestrel",
         "Lumen")


def needle_rows(lengths: list[int], depths: tuple[float, ...] = (0.1, 0.4, 0.7, 0.95), seed: int = 0,
                max_tokens: int = 64) -> list[dict]:
    """Long-context retrieval: one key-value fact hidden at a depth in filler text of about `length` tokens (4
    characters a token); the question asks for the value. The reference skips rows longer than its context."""
    rng, rows = random.Random(seed), []
    for length in lengths:
        for depth in depths:
            sent = []
            while sum(len(s) for s in sent) < 4 * length:
                sent.append(f"{rng.choice(_WORDS).capitalize()} {rng.choice(_VERBS)} {rng.choice(_WORDS)} "
                            f"in {rng.randint(1900, 2024)}.")
            key, value = _KEYS[len(rows) % len(_KEYS)], str(rng.randint(1_000_000, 9_999_999))
            sent.insert(int(depth * len(sent)), f"The access code for vault {key} is {value}.")
            q = f"What is the access code for vault {key}? Reply with the code only."
            rows.append({"id": f"needle-{length}-{depth:g}", "prompt": " ".join(sent) + "\n\n" + q,
                         "expected": value, "grader": "contains", "max_tokens": max_tokens})
    return rows


_TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.",
                                      "parameters": {"type": "object", "properties": {
                                          "city": {"type": "string"}, "unit": {"type": "string",
                                                                               "enum": ["celsius", "fahrenheit"]}},
                                          "required": ["city"]}}},
    {"type": "function", "function": {"name": "convert_currency",
                                      "description": "Convert an amount between currencies.",
                                      "parameters": {"type": "object", "properties": {
                                          "amount": {"type": "number"}, "from_currency": {"type": "string"},
                                          "to_currency": {"type": "string"}},
                                          "required": ["amount", "from_currency", "to_currency"]}}},
    {"type": "function", "function": {"name": "get_stock_price", "description": "Latest price of a stock ticker.",
                                      "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}},
                                                     "required": ["ticker"]}}},
]
_TOOL_ASKS = [
    ("What's the weather in Paris right now?", "get_weather", {"city": "Paris"}),
    ("Is it raining in Tokyo? Use celsius.", "get_weather", {"city": "Tokyo", "unit": "celsius"}),
    ("How hot is it in Phoenix today, in fahrenheit?", "get_weather", {"city": "Phoenix", "unit": "fahrenheit"}),
    ("Check the current weather in Nairobi.", "get_weather", {"city": "Nairobi"}),
    ("Convert 250 US dollars to euros.", "convert_currency",
     {"amount": 250, "from_currency": "USD", "to_currency": "EUR"}),
    ("How many Japanese yen is 40 British pounds?", "convert_currency",
     {"amount": 40, "from_currency": "GBP", "to_currency": "JPY"}),
    ("Change 1200 euros into Swiss francs.", "convert_currency",
     {"amount": 1200, "from_currency": "EUR", "to_currency": "CHF"}),
    ("What is Apple's stock trading at? The ticker is AAPL.", "get_stock_price", {"ticker": "AAPL"}),
    ("Look up the latest price for NVDA.", "get_stock_price", {"ticker": "NVDA"}),
    ("Give me the current share price of MSFT.", "get_stock_price", {"ticker": "MSFT"}),
    ("I'm flying to Oslo tomorrow; what's the weather there?", "get_weather", {"city": "Oslo"}),
    ("Convert 99.5 Canadian dollars to US dollars.", "convert_currency",
     {"amount": 99.5, "from_currency": "CAD", "to_currency": "USD"}),
]


def tool_call_rows(max_tokens: int = 512) -> list[dict]:
    """Tool-call format: three tools in the chat template, a request that needs one; correct when the output holds a
    call to the right tool with the right arguments, in whatever format the model's template uses."""
    return [{"id": f"tool-{i}", "messages": [{"role": "system", "content": "Use the tools when they help."},
                                             {"role": "user", "content": ask}],
             "tools": _TOOLS, "expected": {"name": name, "arguments": args}, "grader": "tool_call",
             "max_tokens": max_tokens} for i, (ask, name, args) in enumerate(_TOOL_ASKS)]

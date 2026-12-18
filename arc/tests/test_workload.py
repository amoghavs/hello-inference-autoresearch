"""The user's workload and SLO drive the run (docs/workload_slo.md): the trace schema check, the arrival modes the load
harness is given, the SLO check at every load point, and the target goal in the stopping rule. CPU only.

    nice /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_workload.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from arc import slo, trace_schema
from arc.spec import RunSpec, Workload
from arc.tests.test_launcher_dry import _launch, _stream, home  # noqa: F401  (home: the clone fixture)


def _jsonl(rows: list) -> str:
    return "\n".join(r if isinstance(r, str) else json.dumps(r) for r in rows) + "\n"


GOOD = [{"session_id": "a", "timestamp": 0, "input_length": 1000, "output_length": 50, "hash_ids": [1, 2]},
        {"session_id": "a", "delay": 2000, "input_length": 1600, "output_length": 40, "hash_ids": [1, 2, 3, 4]},
        {"session_id": "b", "timestamp": 500, "input_length": 300, "output_length": 20},
        {"timestamp": 4000, "text_input": "hi", "output_length": 8}]


# ---- 1. trace schema -----------------------------------------------------------------------------------------------

def test_a_good_trace_is_summarised():
    s = trace_schema.validate(_jsonl(GOOD))
    assert s["rows"] == 4 and s["sessions"] == 3 and s["timestamps"] is True
    assert s["span_s"] == 4.0 and s["output_tokens"] == 118 and s["max_input_tokens"] == 1600
    assert s["input_tokens"] == 2900  # rows given as text have no token count without the tokenizer
    assert s["peak_rps"] == 2.0  # two sessions open in the first second


@pytest.mark.parametrize("row, said", [
    ("{not json", "line 2: not valid JSON"),
    ("[1, 2]", "line 2: not a JSON object"),
    ({"output_length": 5}, "line 2: needs exactly one of input_length, text_input, messages, payload (has none)"),
    ({"input_length": 5, "text_input": "x", "output_length": 5}, "has input_length, text_input"),
    ({"input_length": -5, "output_length": 5}, "line 2: input_length must be a whole number >= 1, got -5"),
    ({"input_length": 5.5, "output_length": 5}, "input_length must be a whole number >= 1, got 5.5"),
    ({"input_length": True, "output_length": 5}, "input_length must be a whole number >= 1, got True"),
    ({"input_length": 5}, "line 2: output_length is required"),
    ({"input_length": 600, "output_length": 5, "hash_ids": [1, 2, 3]}, "3 hash_ids for 600 tokens: at most 2"),
    ({"input_length": 600, "output_length": 5, "hash_ids": [1, "x"]}, "hash_ids must be whole numbers >= 0"),
    ({"text_input": "x", "output_length": 5, "hash_ids": [1]}, "hash_ids are only allowed with input_length"),
    ({"input_length": 5, "output_length": 5, "timestamp": float("nan")}, "timestamp must be a finite number >= 0"),
    ({"input_length": 5, "output_length": 5, "delay": -1}, "delay must be a finite number >= 0 (milliseconds), got -1"),
    ({"input_length": 5, "output_length": 5, "session_id": 7}, "session_id must be a string"),
])
def test_a_bad_row_is_named_by_its_line(row, said):
    text = _jsonl([{"input_length": 5, "output_length": 5}, row])  # json.dumps writes NaN, which json.loads reads
    with pytest.raises(trace_schema.TraceError) as e:
        trace_schema.validate(text)
    assert said in str(e.value)


def test_timestamps_must_cover_every_first_turn_and_never_go_back():
    no_first = [{"session_id": "a", "timestamp": 0, "input_length": 5, "output_length": 5},
                {"session_id": "b", "input_length": 5, "output_length": 5}]
    with pytest.raises(trace_schema.TraceError, match="line 2: session 'b' starts without a timestamp"):
        trace_schema.validate(_jsonl(no_first))
    back = [{"session_id": "a", "timestamp": 900, "input_length": 5, "output_length": 5},
            {"session_id": "a", "timestamp": 100, "input_length": 5, "output_length": 5}]
    with pytest.raises(trace_schema.TraceError, match="line 2: timestamp 100 is before the session's previous 900"):
        trace_schema.validate(_jsonl(back))


def test_an_empty_trace_and_many_errors_are_reported_plainly():
    with pytest.raises(trace_schema.TraceError, match="the trace has no rows"):
        trace_schema.validate("\n\n")
    with pytest.raises(trace_schema.TraceError) as e:
        trace_schema.validate(_jsonl([{"input_length": -1, "output_length": 1}] * 50))
    msg = str(e.value)
    assert msg.startswith("50 problems in the trace") and "line 20:" in msg and "line 21:" not in msg
    assert "and 30 more" in msg


def test_unknown_keys_are_listed_not_refused():
    s = trace_schema.validate(_jsonl([{"input_length": 5, "output_length": 5, "request_id": "r1"}]))
    assert s["unknown_keys"] == ["request_id"]


def test_the_spec_refuses_a_bad_trace_and_keeps_a_good_ones_stats():
    with pytest.raises(ValidationError, match="line 1: output_length is required"):
        Workload(kind="trace", trace_jsonl=_jsonl([{"input_length": 5}]))
    w = Workload(kind="trace", trace_jsonl=_jsonl(GOOD))
    assert w.trace_stats["rows"] == 4
    again = Workload.model_validate(w.model_dump(exclude={"trace_jsonl"}) | {"trace_file": "runs/x/inputs/trace.jsonl"})
    assert again.trace_stats == w.trace_stats  # stored with the spec: a reloaded spec has no trace text to re-read


# ---- 2. arrival modes and length distributions ---------------------------------------------------------------------

def _argv(w: Workload, conc: int | None = None) -> list[str]:
    from infra.launcher import loadgen
    return loadgen.argv(url="http://x", model="m/m", tokenizer="/t", conc=conc or w.conc[0], duration=w.duration,
                        mode=w.mode, workload=w.model_dump(exclude={"trace_jsonl"}), context=None, out_dir="/o",
                        metrics_url=None, trace_file="/t.jsonl")


def _flag(a: list[str], name: str) -> str | None:
    return a[a.index(name) + 1] if name in a else None


# 10 bursts, 30 s apart, of 40 requests 250 ms apart (2,000 prompt and 100 reply tokens): the GPU check's trace
BURSTY = (Path(__file__).parent / "fixtures" / "bursty_trace.jsonl").read_text()


def test_the_bursty_trace_is_what_the_gpu_check_needs():
    assert BURSTY == _jsonl([{"session_id": f"s{i}", "timestamp": 30_000 * (i // 40) + 250 * (i % 40),
                              "input_length": 2000, "output_length": 100} for i in range(400)])
    s = trace_schema.validate(BURSTY)
    assert (s["rows"], s["sessions"], s["span_s"], s["peak_rps"]) == (400, 400, 279.75, 4.0)


def test_reuse_keys_of_earlier_workloads_are_unchanged(monkeypatch, tmp_path):
    """Pin the workload projection, but never accept a key missing execution identity."""
    from arc import reuse
    monkeypatch.delenv("ARC_JOB_MODULE", raising=False)
    want = ("9eb7c47facc10a253bb759c16d2071ff9649a38f22691ce793e9a6e266caae4a",  # computed on main, 2026-12-02
            "146d0181a76663e291db143a037b9a2576490420bece2871ab311ab2ae5b3687",
            "90947bcef3756a13de196a41638e30e9532c835ee6d9b3ffb63597f7065e4165")
    # these earlier workloads were fast mode, the default until 2026-12-03; saved specs keep their mode, so their keys stay
    for w, sha in zip(({"conc": [2, 4], "mode": "fast"}, {"kind": "fixed", "isl": 1000, "osl": 100, "conc": [8], "mode": "fast"},
                       {"kind": "trace", "trace_jsonl": _jsonl([{"timestamp": 0, "input_length": 5,
                                                                  "output_length": 5}]), "conc": [4], "mode": "fast"}),
                      want):
        spec = RunSpec.model_validate({"model": "openai/gpt-oss-20b", "workload": w})
        k = reuse.key("calibration", spec, "r", "img@sha256:" + "f" * 64, tmp_path, {}, [], 131072)
        assert k["reference"] == "vllm" and k["runner_module"] == "infra.launcher.job"
        assert k["setting"] is None and len(k["engine_config_sha256"]) == 64
        identity = {"reference", "runner_module", "setting", "engine_config_sha256"}
        assert reuse.key_sha({field: value for field, value in k.items() if field not in identity}) == sha
        assert reuse.key_sha(k) != sha


def test_a_trace_at_concurrency_ignores_its_timestamps_by_choice():
    """Before: aiperf switched a timestamped trace to its schedule on its own, still capped and cut by --concurrency
    and --benchmark-duration. arrival = concurrency now means a closed loop at each point, stated to aiperf."""
    a = _argv(Workload(kind="trace", trace_jsonl=BURSTY, conc=[8], mode="fast"))
    assert "--no-fixed-schedule" in a and _flag(a, "--concurrency") == "8"
    assert _flag(a, "--benchmark-duration") == "1200" and "--fixed-schedule" not in a
    assert _flag(_argv(Workload(kind="trace", trace_jsonl=BURSTY, conc=[8])), "--benchmark-duration") == "3600"  # default


def test_a_timestamped_trace_replays_its_bursts_with_no_cap_and_no_cut():
    w = Workload(kind="trace", trace_jsonl=BURSTY, arrival="timestamps")
    a = _argv(w)
    assert "--fixed-schedule" in a and "--fixed-schedule-auto-offset" in a and "--no-fixed-schedule" not in a
    assert "--concurrency" not in a and "--benchmark-duration" not in a  # nothing holds back or cuts off a burst
    assert w.conc == [1024] and w.duration == 280 + 300  # the trace's span plus the tail the job is sized for
    capped = Workload(kind="trace", trace_jsonl=BURSTY, arrival="timestamps", max_in_flight=64, duration_s=120)
    a = _argv(capped)
    assert _flag(a, "--concurrency") == "64" and _flag(a, "--benchmark-duration") == "120" and capped.conc == [64]


@pytest.mark.parametrize("w, said", [
    ({"kind": "trace", "trace_jsonl": _jsonl([{"input_length": 5, "output_length": 5}]), "arrival": "timestamps"},
     "the trace has no timestamps"),
    ({"kind": "fixed", "isl": 10, "osl": 10, "arrival": "timestamps"}, "replays an uploaded trace"),
    ({"kind": "trace", "trace_jsonl": BURSTY, "arrival": "timestamps", "conc": [8, 16]}, "one load point"),
    ({"kind": "fixed", "isl": 10, "osl": 10, "max_in_flight": 8}, "max_in_flight caps a timestamp replay"),
    ({"kind": "fixed", "isl": 10, "osl": 10, "rates": [1.0]}, "rates set the load points of arrival = 'rate'"),
    ({"arrival": "rate", "rates": [1.0], "conc": [8]}, "AgentX replays"),
    ({"kind": "fixed", "isl": 10, "osl": 10, "arrival": "rate", "rates": [1.0, 2.0], "conc": [8]},
     "got 2 rates and 1 caps"),
    ({"kind": "fixed", "isl": 10, "osl": 10, "arrival": "rate", "rates": [1.0, 2.0], "conc": [8, 8]}, "distinct"),
    ({"kind": "fixed", "isl": 10, "osl": 10, "arrival": "rate", "rates": [], "conc": [8]}, "needs rates"),
    ({"kind": "fixed", "isl": 10, "osl": 10, "arrival": "rate", "rates": [1.0], "conc": [8], "burstiness": 0.5},
     "burstiness shapes gamma arrivals"),
    ({"kind": "mix", "lengths": [{"isl": 10, "osl": 10, "share": 0.5}]}, "shares sum to 0.5"),
    ({"kind": "mix"}, "a mix needs lengths"),
    ({"kind": "agentx", "isl_std": 5}, "isl_std and osl_std spread a fixed workload"),
])
def test_an_arrival_or_length_setting_that_cannot_run_is_refused(w, said):
    with pytest.raises(ValidationError, match=said):
        Workload.model_validate(w)


def test_a_rate_load_sends_its_rate_with_its_cap():
    w = Workload(kind="fixed", isl=1000, osl=100, arrival="rate", rates=[0.5, 4], conc=[16, 64], pattern="gamma",
                 burstiness=0.5)
    a = _argv(w, 64)
    assert _flag(a, "--request-rate") == "4.0" and _flag(a, "--arrival-pattern") == "gamma"
    assert _flag(a, "--arrival-smoothness") == "0.5" and _flag(a, "--concurrency") == "64"
    assert _flag(_argv(w, 16), "--request-rate") == "0.5"
    t = _argv(Workload(kind="trace", trace_jsonl=BURSTY, arrival="rate", rates=[2], conc=[32]))
    assert "--no-fixed-schedule" in t and _flag(t, "--request-rate") == "2.0"


def test_length_distributions_reach_the_harness():
    a = _argv(Workload(kind="fixed", isl=1000, osl=100, isl_std=50, osl_std=10))
    assert _flag(a, "--synthetic-input-tokens-stddev") == "50.0" and _flag(a, "--prompt-output-tokens-stddev") == "10.0"
    m = Workload(kind="mix", conc=[4], lengths=[{"isl": 1000, "osl": 200, "share": 0.75, "isl_std": 100},
                                                {"isl": 8000, "osl": 500, "share": 0.25}])
    a = _argv(m)
    assert _flag(a, "--sequence-distribution") == "1000|100.0,200|0.0:75.0;8000|0.0,500|0.0:25.0"
    assert _flag(a, "--warmup-request-count") == "4" and "--isl" not in a


def test_the_run_describes_and_plans_the_workload_it_was_given():
    from arc.planner import api as plan_api
    assert Workload(conc=[2, 4], mode="fast").describe() == "AgentX (fast, 1200 s per point) at concurrency 2, 4"
    assert Workload(conc=[2, 4]).describe() == "AgentX (official, 3600 s per point) at concurrency 2, 4"  # the default
    r = Workload(kind="fixed", isl=1000, osl=100, arrival="rate", rates=[0.5, 4], conc=[16, 64])
    assert r.describe() == ("fixed ISL 1000 / OSL 100 at 0.5 req/s (at most 16 in flight), 4 req/s (at most 64 in "
                            "flight), poisson arrivals")
    t = Workload(kind="trace", trace_name="b.jsonl", trace_jsonl=BURSTY, arrival="timestamps")
    assert t.describe() == "uploaded trace b.jsonl on its own timestamps, no cap on requests in flight, the whole trace"
    m = Workload(kind="mix", lengths=[{"isl": 1000, "osl": 200, "share": 0.75},
                                      {"isl": 9000, "osl": 600, "share": 0.25}])
    wl, notes = plan_api._workload(m)
    assert (wl.shapes[1].isl, wl.shapes[1].osl) == (3000, 300) and "mean shape" in notes[0]


def test_feasibility_refuses_a_trace_longer_than_the_models_context():
    from arc import feasibility, mocks
    t = _jsonl([{"input_length": 200_000, "output_length": 1000}])
    spec = RunSpec.model_validate({"model": "openai/gpt-oss-20b", "workload": {"kind": "trace", "trace_jsonl": t}})
    cfg, meta = mocks.config_fixture(spec.model)  # the bundled config: 131,072-token context
    res = feasibility.assess(spec, cfg, meta)
    assert res["fits"] is False and res["verdict"].startswith("the trace's longest request = 201,000 tokens exceeds")


# ---- the arrival check of a timestamp replay (the GPU verification reads it) ----------------------------------------

def _records(starts_ms: list[float], turn0: bool = True) -> str:
    t0 = 1_700_000_000_000_000_000
    return "\n".join(json.dumps({"metadata": {"benchmark_phase": "profiling", "turn_index": 0 if turn0 else None,
                                              "request_start_ns": int(t0 + s * 1e6),
                                              "request_end_ns": int(t0 + s * 1e6 + 3e9)},
                                 "metrics": {"time_to_first_token": {"value": 200.0},
                                             "inter_token_latency": {"value": 20.0},
                                             "input_sequence_length": {"value": 2000},
                                             "output_sequence_length": {"value": 100}}}) for s in starts_ms) + "\n"


def _intended() -> list[float]:
    return sorted(json.loads(ln)["timestamp"] for ln in BURSTY.splitlines())


def _capped(cap: int, service_ms: float) -> list[float]:
    """When each request starts if at most `cap` are in flight and each takes service_ms: the burst is spread out."""
    free, out = [0.0] * cap, []
    for t in _intended():
        i = min(range(cap), key=free.__getitem__)
        s = max(t, free[i])
        free[i] = s + service_ms
        out.append(s)
    return out


def test_the_arrival_check_passes_a_replay_that_keeps_the_bursts(tmp_path):
    from infra.launcher import points
    (tmp_path / "trace.jsonl").write_text(BURSTY)
    (tmp_path / "profile_export.jsonl").write_text(_records([t + 2.0 * (i % 3) for i, t in enumerate(_intended())]))
    pt = points.point(tmp_path, engine="resin", conc=1024, gpus=1, mode="fast", duration_s=580,
                      schedule=tmp_path / "trace.jsonl", arrival_tol=0.01)
    a = pt["arrival"]
    assert a["sent"] == a["scheduled"] == 400 and a["ks"] < 0.01 and a["lag_ms_max"] <= 4.0 and a["ok"] is True
    assert a["peak_rps_scheduled"] == 4.0 and abs(a["peak_rps_sent"] - 4.0) <= 1 and pt["valid"] is True


def test_the_arrival_check_fails_a_replay_whose_cap_spread_the_bursts(tmp_path):
    from infra.launcher import points
    (tmp_path / "trace.jsonl").write_text(BURSTY)
    (tmp_path / "profile_export.jsonl").write_text(_records(_capped(cap=8, service_ms=3000)))
    pt = points.point(tmp_path, engine="resin", conc=8, gpus=1, mode="fast", duration_s=580,
                      schedule=tmp_path / "trace.jsonl", arrival_tol=0.01)
    a = pt["arrival"]
    assert a["ks"] >= 0.03 and a["ok"] is False and a["lag_ms_max"] > 3000  # 8 in flight at 3 s each: 2.7 req/s < 4
    assert pt["valid"] is False and "did not follow the trace's timestamps" in pt["invalid_reason"]


def test_a_diagnostic_window_cuts_a_timestamp_replay_but_nothing_else():
    from infra.launcher import loadgen
    w = Workload(kind="trace", trace_jsonl=BURSTY, arrival="timestamps").model_dump(exclude={"trace_jsonl"})
    assert loadgen.windowed(w, 300)["duration_s"] == 300 and w["duration_s"] is None
    c = Workload(kind="fixed", isl=10, osl=10).model_dump()
    assert loadgen.windowed(c, 300) == c


# ---- 3 and 4. the SLO, and the gate's check of it at every load point -----------------------------------------------


P8 = {"conc": 8, "p90_ttft": 1.5, "p90_intvty": 50.0, "tput_per_gpu": 2000.0}  # ITL 20 ms; H200 $4.99/h: $0.693/Mtok


def test_each_slo_field_is_checked_and_named():
    assert slo.misses(P8, {}, 4.99) == []
    assert slo.misses(P8, {"p90_ttft": 2, "p90_itl_ms": 25, "p90_intvty": 40, "tput_per_gpu": 1500,
                           "usd_per_mtok_all": 0.7}, 4.99) == []
    got = slo.misses(P8, {"p90_ttft": 1.0, "p90_itl_ms": 15, "p90_intvty": 60, "tput_per_gpu": 2500,
                          "usd_per_mtok_all": 0.5}, 4.99)
    assert got == ["p90 TTFT 1.5 s > 1 s", "p90 ITL 20 ms > 15 ms", "p90 interactivity 50 tok/s/user < 60",
                   "throughput 2,000 tok/s/GPU < 2,500", "cost $0.693 per million tokens > $0.5"]
    assert slo.misses({"conc": 8}, {"p90_ttft": 2}, 4.99) == ["p90 TTFT not measured"]


def test_the_spec_takes_every_slo_field_and_refuses_nonsense():
    s = RunSpec.model_validate({"model": "a/b", "slo": {"p90_ttft": 2, "p90_itl_ms": 30, "tput_per_gpu": 1000,
                                                        "usd_per_mtok_all": 0.5}})
    assert s.slo.p90_itl_ms == 30 and s.slo.usd_per_mtok_all == 0.5
    for bad in ({"p90_itl_ms": 0}, {"usd_per_mtok_all": -1}, {"tput_per_gpu": float("inf")},
                {"usd_per_mtok": 0.5}):  # the plan's name for $ per million output tokens: refused, never dropped
        with pytest.raises(ValidationError):
            RunSpec.model_validate({"model": "a/b", "slo": bad})


def test_the_gate_check_compares_each_point_with_the_slo_and_the_baseline():
    base = [P8, {"conc": 64, "p90_ttft": 4.0, "p90_intvty": 30.0, "tput_per_gpu": 6000.0},
            {"conc": 32, "p90_ttft": 2.5, "p90_intvty": 35.0, "tput_per_gpu": 5000.0}]
    cand = [{**P8, "p90_ttft": 2.4, "tput_per_gpu": 3000.0},  # faster, but past the TTFT limit the baseline met
            {"conc": 64, "p90_ttft": 3.5, "p90_intvty": 33.0, "tput_per_gpu": 6600.0},  # still past it, as before
            {"conc": 32, "p90_ttft": 1.9, "p90_intvty": 36.0, "tput_per_gpu": 5100.0}]  # now inside it
    g = slo.gate(cand, base, {"p90_ttft": 2.0}, 4.99)
    assert g["held"] is True and g["broken"] == ["c8: p90 TTFT 2.4 s > 2 s"]
    assert g["still_missed"] == ["c64: p90 TTFT 3.5 s > 2 s"] and g["now_met"] == [32]
    assert [p["met"] for p in g["points"]] == [False, False, True]
    assert slo.gate(cand, base, {}, 4.99) == {"held": False, "broken": [], "still_missed": [], "no_baseline": [],
                                             "now_met": [], "points": []}


def _judge(cand_points: list[dict], base_points: list[dict], slo_spec: dict) -> dict:
    """Orchestrator.judge on a stand-in run: fidelity and accuracy pass, so the verdict is the speed and the SLO."""
    from types import SimpleNamespace
    from arc.orchestrator import Orchestrator
    spec = RunSpec.model_validate({"model": "a/b", "slo": slo_spec})
    fid = {"kl_k3_mean": 1e-7}
    score = {"accuracy": {"eval": "gsm8k", "acc": 0.95, "n": 1319}}  # the same on both sides: a run needs a benchmark
    o = SimpleNamespace(spec=spec, baseline=lambda: {"points": base_points, "fidelity": fid},
                        result=lambda phase: score if phase == "reference" else None, accepted_practical=lambda: None,
                        _phase_gain=lambda base, res, phase: None)
    return Orchestrator.judge(o, {"points": cand_points, "fidelity": fid, **score})


def test_a_faster_candidate_that_breaks_the_slo_is_rejected_with_the_reason():
    base = [{**P8, "p90_ttft": 1.9}]
    fast = [{**P8, "p90_intvty": 60.0, "p90_ttft": 2.05}]  # +20% interactivity, TTFT +8% (inside the 10% band)
    assert _judge(fast, base, {})["verdict"] == "confirmed"  # against the baseline alone it would merge
    v = _judge(fast, base, {"p90_ttft": 2.0})
    assert v["verdict"] == "rejected" and v["reason"].startswith("breaks the SLO at c8: p90 TTFT 2.05 s > 2 s")
    assert v["slo"]["broken"] == ["c8: p90 TTFT 2.05 s > 2 s"]
    v = _judge([{**P8, "p90_intvty": 60.0, "p90_ttft": 1.95}], base, {"p90_ttft": 2.0})
    assert v["verdict"] == "confirmed" and v["slo"]["broken"] == []


def test_a_candidate_that_brings_a_point_inside_the_slo_is_confirmed_for_it():
    base = [{**P8, "p90_ttft": 2.2}]
    v = _judge([{**P8, "p90_ttft": 2.1, "p90_intvty": 50.5}], base, {"p90_ttft": 2.15})
    assert v["verdict"] == "confirmed" and "now meets the SLO at c8" in v["reason"]
    v = _judge([{**P8, "p90_ttft": 2.25, "p90_intvty": 53.0}], base, {"p90_ttft": 2.15})
    assert v["verdict"] == "confirmed" and "still misses the SLO at c8: p90 TTFT 2.25 s > 2.15 s (as the baseline" \
                                           " does)" in v["reason"]


def test_a_load_point_the_candidate_never_measured_rejects_it():
    base = [P8, {**P8, "conc": 16}]
    v = _judge([{**P8, "p90_intvty": 60.0}], base, {"p90_ttft": 2.0})
    assert v["verdict"] == "rejected" and "breaks the SLO at c16: not measured" in v["reason"]


def test_a_miss_where_the_baseline_has_no_point_is_not_blamed_on_the_baseline():
    v = _judge([{**P8, "p90_intvty": 60.0}, {**P8, "conc": 16, "p90_ttft": 3.0}], [P8], {"p90_ttft": 2.0})
    assert v["verdict"] == "confirmed" and v["slo"]["still_missed"] == []
    assert "misses the SLO at c16: p90 TTFT 3 s > 2 s (the baseline has no point there)" in v["reason"]


def test_an_invalid_point_meets_no_slo_and_no_target():
    bad = {**P8, "p90_intvty": 60.0, "valid": False, "invalid_reason": "the replay did not follow the timestamps"}
    v = _judge([bad], [P8], {"p90_ttft": 2.0})
    assert v["verdict"] == "rejected" and "c8: not a valid measurement (the replay did not follow" in v["reason"]
    assert slo.target([bad], {"conc": 8, "tput_per_gpu": 1}, 4.99)["met"] is False


# ---- 5. a target goal: a checkpoint, never a finish line unless the owner says so -----------------------------------

T16 = {"conc": 16, "p90_intvty": 60, "tput_per_gpu": 3000}


def test_a_target_is_met_at_its_load_point_or_at_any_when_it_names_none():
    pts = [{"conc": 8, "p90_ttft": 1.0, "p90_intvty": 70.0, "tput_per_gpu": 3500.0},
           {"conc": 16, "p90_ttft": 1.2, "p90_intvty": 55.0, "tput_per_gpu": 3100.0}]
    t = slo.target(pts, T16, 4.99)
    assert t["met"] is False and t["at"] == [] and t["misses"] == {16: ["p90 interactivity 55 tok/s/user < 60"]}
    assert slo.target(pts, {**T16, "conc": None}, 4.99)["at"] == [8]
    assert slo.target([], T16, 4.99) == {"met": False, "at": [], "misses": {}}
    assert slo.describe(T16) == "p90 interactivity >= 60 tok/s/user, throughput >= 3,000 tok/s/GPU at c16"


def test_a_target_goal_needs_a_target_with_a_limit():
    with pytest.raises(ValidationError, match="a target goal needs a target"):
        RunSpec.model_validate({"model": "a/b", "goal": {"kind": "target"}})
    with pytest.raises(ValidationError, match="a target goal needs a target"):
        RunSpec.model_validate({"model": "a/b", "goal": {"kind": "target", "target": {"conc": 16}}})
    g = RunSpec.model_validate({"model": "a/b", "goal": {"kind": "target", "target": T16}}).goal
    assert g.stop_at_target is False  # the owner's rule: a target is a checkpoint


def _loop_stub(goal: dict, points: list[dict]):
    from types import SimpleNamespace
    from arc.orchestrator import Orchestrator
    spec = RunSpec.model_validate({"model": "a/b", "goal": goal})
    recs: list[dict] = []
    o = SimpleNamespace(spec=spec, round_no=3, baseline=lambda: {"points": points},
                        read=lambda stream: [r for r in recs if r["stream"] == stream],
                        rec=lambda stream, kind, **kw: recs.append({"stream": stream, "kind": kind, **kw}))
    return o, recs, (lambda: Orchestrator.target_checkpoint(o, [{"gap": 1}], [{"lever": "x"}], []))


def test_a_met_target_is_recorded_once_and_the_loop_continues():
    o, recs, check = _loop_stub({"kind": "target", "target": T16}, [{"conc": 16, "p90_intvty": 61.0,
                                                                      "tput_per_gpu": 3200.0}])
    assert check() is None and check() is None  # no stop: the loop goes on to the floor, the budget or the time
    assert [r["kind"] for r in recs] == ["target_met"] and recs[0]["round"] == 3 and recs[0]["at"] == [16]
    assert "the run continues" in recs[0]["summary"]


def test_the_owner_may_stop_at_the_target():
    o, recs, check = _loop_stub({"kind": "target", "target": T16, "stop_at_target": True},
                                [{"conc": 16, "p90_intvty": 61.0, "tput_per_gpu": 3200.0}])
    stop = check()
    assert stop["verdict"] == "target_met" and stop["open_gaps"] == [{"gap": 1}] and stop["open_levers"] == 1
    assert "stop_at_target" in stop["reason"]
    o, recs, check = _loop_stub({"kind": "target", "target": T16, "stop_at_target": True},
                                [{"conc": 16, "p90_intvty": 59.0, "tput_per_gpu": 3200.0}])
    assert check() is None and recs == []  # not met: nothing recorded, no stop
    o, recs, check = _loop_stub({"kind": "pareto"}, [])
    assert check() is None and recs == []


def _report(goal: dict, slo_spec: dict, loop: list[dict]) -> str:
    from types import SimpleNamespace
    from arc.orchestrator import Orchestrator
    spec = RunSpec.model_validate({"model": "a/b", "goal": goal, "slo": slo_spec})
    o = SimpleNamespace(spec=spec, read=lambda stream: loop if stream == "loop" else [], result=lambda phase: None,
                        _served_contexts=lambda: (None, None))
    o._target_cell = lambda p, c: Orchestrator._target_cell(o, p, c)
    bar = [{"conc": 8, "tput_per_gpu": 1000.0, "p90_intvty": 40.0}, {"conc": 16, "tput_per_gpu": 1500.0,
                                                                     "p90_intvty": 30.0}]
    last = {8: {"conc": 8, "tput_per_gpu": 2500.0, "p90_intvty": 70.0, "p90_ttft": 1.0},
            16: {"conc": 16, "tput_per_gpu": 3200.0, "p90_intvty": 61.0, "p90_ttft": 2.5}}
    out = Orchestrator._report_result(o, bar, last, last, {"verdict": "at_floor", "reason": "r"})
    return "\n".join(out + Orchestrator._report_slo(o, last))


def test_the_report_states_the_target_its_checkpoint_and_the_slo_per_point():
    md = _report({"kind": "target", "target": T16}, {"p90_ttft": 2.0},
                 [{"kind": "target_met", "round": 2, "at": [16]}])
    assert ("Goal: the target: p90 interactivity >= 60 tok/s/user, throughput >= 3,000 tok/s/GPU at c16; met in "
            "round 2 at c16 (a checkpoint; the run continued)") in md
    assert "| 16 |" in md and md.split("| 16 |")[1].split("\n")[0].rstrip().endswith("| met |")
    assert md.split("| 8 |")[1].split("\n")[0].rstrip().endswith("| - |")  # not the target's load point
    assert "## SLO at each load point (measured)" in md and "| 16 | missed: p90 TTFT 2.5 s > 2 s |" in md
    assert "| 8 | met |" in md
    md = _report({"kind": "target", "target": {**T16, "p90_ttft": 2.0}}, {}, [])
    assert "; not met" in md and "missed: p90 TTFT 2.5 s > 2 s" in md and "## SLO at each load point" not in md


def test_the_spec_imports_without_the_launcher(tmp_path):
    """Lane sandboxes carry arc and not infra (a mock lane agent imports arc.spec through arc.mocks): the spec, the
    trace check and the SLO check must not need the launcher's code."""
    import shutil
    import subprocess
    import sys
    shutil.copytree(Path(__file__).resolve().parents[1], tmp_path / "arc", ignore=shutil.ignore_patterns("tests"))
    out = subprocess.run([sys.executable, "-I", "-c", "import sys; sys.path.insert(0, sys.argv[1]); "
                          "import arc.spec, arc.slo, arc.trace_schema, arc.mocks", str(tmp_path)],
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-800:]


def test_a_replay_cut_where_the_user_chose_is_checked_up_to_the_cut(tmp_path):
    from infra.launcher import loadgen, points
    (tmp_path / "trace.jsonl").write_text(BURSTY)
    (tmp_path / "profile_export.jsonl").write_text(_records([t for t in _intended() if t < 100_000]))
    w = Workload(kind="trace", trace_jsonl=BURSTY, arrival="timestamps", duration_s=100).model_dump()
    kw = {**loadgen.schedule(w, str(tmp_path / "trace.jsonl")), "schedule": tmp_path / "trace.jsonl"}
    pt = points.point(tmp_path, engine="resin", conc=1024, gpus=1, mode="fast", duration_s=100, **kw)
    assert pt["arrival"]["scheduled"] == pt["arrival"]["sent"] == 160 and pt["arrival"]["ok"] is True
    kw["arrival_cut_s"] = None  # without the cut, 240 requests were due and never sent
    assert points.point(tmp_path, engine="resin", conc=1024, gpus=1, mode="fast", duration_s=100,
                        **kw)["arrival"]["ok"] is False


def test_the_arrival_check_is_linear_in_the_trace(tmp_path):
    import time
    from infra.launcher import points
    n = 50_000
    (tmp_path / "trace.jsonl").write_text(_jsonl([{"timestamp": 20 * i, "input_length": 10, "output_length": 5}
                                                  for i in range(n)]))
    (tmp_path / "profile_export.jsonl").write_text(_records([20.0 * i for i in range(n)]))
    t0 = time.time()
    a = points.arrival(tmp_path / "profile_export.jsonl", tmp_path / "trace.jsonl", 0.01)
    assert a["ok"] is True and a["sent"] == n and time.time() - t0 < 10


# ---- end to end: a dry run holds the SLO in its gates and records the target as a checkpoint ------------------------

def test_a_dry_run_records_the_target_and_carries_on(home):  # noqa: F811
    spec = {"model": "openai/gpt-oss-20b", "dry_run": True, "workload": {"conc": [8]}, "timeline_h": 72,
            "budget_usd": 300, "goal": {"kind": "target", "target": {"conc": 8, "tput_per_gpu": 1}},
            "slo": {"p90_ttft": 1000}}
    rid = _launch(home, spec)
    loop = _stream(home, rid, "loop")
    assert [r["round"] for r in loop if r["kind"] == "target_met"] == [1]
    stop = [r for r in loop if r["kind"] == "stop"][-1]
    assert stop["verdict"] != "target_met" and any(r["kind"] == "round_start" and r["round"] > 1 for r in loop)
    gates = [r for r in _stream(home, rid, "gate") if r["kind"] == "gate_verdict"]
    judged = [g for g in gates if g.get("perf")]
    assert any(g.get("lane") == "integration" for g in judged) and any(g.get("lane") != "integration" for g in judged)
    assert all(g["slo"]["held"] and not g["slo"]["broken"] for g in judged)
    report = (home / "runs" / rid / "report.md").read_text()
    assert "met in round 1 at c8 (a checkpoint; the run continued)" in report and "## SLO at each load point" in report


def test_a_dry_run_the_owner_set_to_stop_at_the_target_stops_there(home):  # noqa: F811
    spec = {"model": "openai/gpt-oss-20b", "dry_run": True, "workload": {"conc": [8]},
            "goal": {"kind": "target", "target": {"conc": 8, "tput_per_gpu": 1}, "stop_at_target": True}}
    rid = _launch(home, spec)
    stop = [r for r in _stream(home, rid, "loop") if r["kind"] == "stop"][-1]
    assert stop["verdict"] == "target_met" and stop["round"] == 1 and "stop_at_target" in stop["reason"]

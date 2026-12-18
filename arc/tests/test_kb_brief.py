"""The knowledge base in agents' briefs and in the plan: general findings reach a model nobody here has run, and findings
about other models, or about features this model lacks, stay out. Also the model-feature reading they rely on, and a
guard that the reading's fix leaves the DeepSeek-V4.1 capability switches (and so the frozen setting) unchanged.
CPU only.

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_kb_brief.py
"""
from __future__ import annotations

from pathlib import Path

import pytest

from arc import kb, ledger
from arc.kb import brief, registry

# The keys that matter, copied from each checkpoint's own config.json (the runs' artifacts/model_config.json)
QWEN3_30B_A3B = {"model_type": "qwen3_moe", "num_attention_heads": 32, "num_key_value_heads": 4, "num_experts": 128,
                 "num_experts_per_tok": 8, "num_hidden_layers": 48, "sliding_window": None,
                 "use_sliding_window": False, "max_window_layers": 48, "torch_dtype": "bfloat16"}
DSV41_REAL = {"model_type": "deepseek_v41", "num_attention_heads": 64, "num_key_value_heads": 1, "head_dim": 512,
              "q_lora_rank": 1280, "o_lora_rank": 1024, "index_topk": 512, "index_n_heads": 64, "sliding_window": 128,
              "compress_ratios": [0, 0, 2, 2, 1, 1, 0], "n_routed_experts": 384, "num_experts_per_tok": 6,
              "num_nextn_predict_layers": 3, "dspark_block_size": 5, "num_hidden_layers": 40}
INKLING2_MINI_TEXT = {"model_type": "inkling2_loop_text", "num_attention_heads": 24, "num_key_value_heads": 8,
                      "sliding_window_size": 1024, "local_layer_ids": [0, 1, 2, 3, 4, 6], "sconv_kernel_size": 4,
                      "n_routed_experts": 128, "num_experts_per_tok": 8, "num_hidden_layers": 24,
                      "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3}}
H200 = {"hardware": "H200", "arch": "hopper", "engine": "resin", "workload": "agentx", "conc": [16]}


@pytest.fixture(autouse=True)
def seed_only(tmp_path, monkeypatch):
    """Briefs read the seed and an empty store, so what a run happened to add can't change these tests."""
    monkeypatch.setattr(ledger, "ROOT", tmp_path)


def _scope(cfg: dict, gpus: int, **kw) -> dict:
    feats = registry.model_features(cfg)
    return {**H200, "family": feats["family"], "features": registry.feature_tags(feats, gpus), **kw}


def _general(**scope) -> set[str]:
    return {f.id for f in kb.load() if f.id.startswith("general/") and f.matches(**scope)}


# ---- reading a model's features --------------------------------------------------------------------------------------
def test_features_of_four_real_configs():
    q, d, i = (registry.model_features(c) for c in (QWEN3_30B_A3B, DSV41_REAL, INKLING2_MINI_TEXT))
    assert registry.feature_tags(q, 1) == ["gqa", "moe", "single_gpu"]
    assert d["attention"] == "sparse_mla" and d["indexer"] and d["prefix_state"] and d["drafter"]
    assert set(registry.feature_tags(d, 4)) == {"moe", "sparse_mla", "sparse_attention", "sliding_window",
                                                "prefix_state", "drafter", "multi_gpu"}
    assert i["family"] == "inkling2_loop" and i["sliding_window"] and i["recurrent_state"] and i["looped"]
    assert "prefix_state" in registry.feature_tags(i, 1)
    assert registry.feature_tags({"family": None}) is None  # unknown model: nothing is filtered on features


def test_deepseek_v41s_attention_is_read_as_sparse_mla_and_its_capability_switches_do_not_change():
    """The guard for the frozen setting: the fixed reading (one KV head behind a low-rank query path is latent attention)
    moves the sparse-MLA capabilities from 'needs attention=sparse_mla' to their proof check, and turns nothing on."""
    feats = registry.model_features(DSV41_REAL)
    old = {**feats, "attention": "gqa"}  # what the reading gave before the fix
    args = dict(arch="hopper", hardware="H200", model="deepseek-ai/DeepSeek-V4.1-Flash", gpus=4)
    new_m, old_m = registry.match(feats, **args), registry.match(old, **args)
    assert new_m["switch"] == old_m["switch"]
    assert [c["capability"] for c in new_m["enabled"]] == [c["capability"] for c in old_m["enabled"]]
    why = {c["capability"]: c["why"] for c in new_m["skipped"]}
    assert not why["attention.decode.k1_native"].startswith("needs attention")


# ---- the features scope ----------------------------------------------------------------------------------------------
def test_a_features_scope_needs_every_entry_and_reads_or_and_not():
    f = kb.Finding(id="t", claim="c", kind="fact", scope={"features": ["moe", "mla|sparse_mla", "!single_gpu"]},
                   evidence=[{"kind": "commit", "commit": "0" * 40}], date="2026-12-03", confidence="low",
                   measured_by="test")
    assert f.matches(features=["moe", "sparse_mla", "multi_gpu"])
    assert not f.matches(features=["moe", "gqa", "multi_gpu"])  # no latent attention
    assert not f.matches(features=["moe", "mla", "single_gpu"])  # one GPU
    assert f.matches(features=None)  # features unknown: not filtered
    assert kb.validate(f) == []
    f.scope["features"] = ["moe", "mixture_of_experts"]
    assert any("unknown tags" in e for e in kb.validate(f))  # a misspelt tag is refused, never silently unmatched


def test_general_findings_are_valid_cite_their_evidence_and_name_no_model_family():
    gen = [f for f in kb.load(include_store=False) if f.id.startswith("general/")]
    assert len(gen) >= 40
    for f in gen:
        assert kb.validate(f) == [], f.id
        assert "family" not in f.scope, f.id
        assert f.condition and f.condition["text"].split()[0] in ("when", "whenever"), f.id  # reads "Holds when ..."
        assert {"failure", "pattern", "benchmark"} & set(f.topics), f.id
        assert f.evidence and all(e.get("quote") for e in f.evidence if e["kind"] == "doc"), f.id


def test_seed_add_checks_like_add_and_refuses_a_repeated_id(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "n.md").write_text("measured: 3.2 ms\n")
    seed = tmp_path / "seed.jsonl"
    f = kb.Finding(id="general/x", claim="c", kind="fact", scope={}, date="2026-12-03", confidence="low",
                   measured_by="test", topics=["failure"], condition={"text": "when x"},
                   evidence=[{"kind": "doc", "path": "docs/n.md", "quote": "3.2 ms"}])
    kb.seed_add(f, path=seed)
    with pytest.raises(ValueError, match="already in the seed"):
        kb.seed_add(f, path=seed)
    bad = kb.Finding(**{**f.__dict__, "id": "general/y", "evidence": [{"kind": "doc", "path": "docs/n.md",
                                                                          "quote": "not there"}]})
    with pytest.raises(ValueError, match="quote not found"):
        kb.seed_add(bad, path=seed)
    assert len(seed.read_text().splitlines()) == 1


# ---- the brief for a model nobody here has run -----------------------------------------------------------------------
def test_a_qwen_brief_carries_the_general_findings_and_none_about_other_models_or_absent_features():
    scope = _scope(QWEN3_30B_A3B, 1)
    text, ids = brief.text("winner", gpus=1, **scope)
    shown = set(ids)
    assert _general(**scope) <= shown  # every general finding that applies (the winner brief has room for all)
    for must in ("general/failure/faulthandler-dump-crashes-starts", "general/failure/agentx-warmup-needs-prefix-cache",
                 "general/benchmark/answer-limit-decides-quality", "general/pattern/moe-time-follows-active-experts",
                 "general/pattern/small-row-gemm-under-bandwidth"):
        assert must in shown, must
    for absent in ("general/failure/prefix-state-snapshots",  # no sliding window, recurrent state or compression
                   "general/pattern/dp-ep-lockstep", "general/pattern/collectives-in-graph-and-counted",  # one GPU
                   "general/pattern/replicated-kv-collapses",  # no latent attention, one GPU
                   "general/pattern/fp4-on-hopper-dequant",  # BF16 checkpoint
                   "general/failure/multiturn-replay-double-counts-history"):  # AgentX, not a captured trace
        assert absent not in shown, absent
    loaded = {f.id: f for f in kb.load()}
    assert not [i for i in ids if loaded[i].scope.get("family") not in (None, "*")]  # nothing family-scoped
    assert "DeepSeek-V4.1's" not in text and "Inkling-2 runner" not in text


def test_the_port_brief_puts_its_own_topics_first_and_stays_bounded():
    scope = _scope(QWEN3_30B_A3B, 1)
    s = brief.sections("port", gpus=1, **scope)
    want = set(brief.LANE_TOPICS["port"])
    for k in ("failure", "pattern", "benchmark"):
        hits = [bool(want & set(f.topics)) for f in s[k]]
        assert hits == sorted(hits, reverse=True), k  # lane topics first
        assert len(s[k]) <= brief.CAPS[k]
    assert "general/failure/faulthandler-dump-crashes-starts" in {f.id for f in s["failure"]}


def test_features_this_model_has_bring_their_findings_in():
    ink = _scope(INKLING2_MINI_TEXT, 1)
    assert "general/failure/prefix-state-snapshots" in brief.text("sched", gpus=1, **ink)[1]
    ds = _scope(DSV41_REAL, 4)
    ids = set(brief.text("winner", gpus=4, **ds)[1])
    assert {"general/pattern/dp-ep-lockstep", "general/pattern/replicated-kv-collapses",
            "general/pattern/collectives-in-graph-and-counted", "general/failure/prefix-state-snapshots"} <= ids
    assert "agentx-dsv41-4xh200-prefill-bound" in ids  # its own family's findings too


def test_an_unknown_lane_is_an_error():
    with pytest.raises(ValueError, match="LANE_TOPICS"):
        brief.sections("nonexistent", **_scope(QWEN3_30B_A3B, 1))


def test_every_brief_template_has_a_lane_entry():
    templates = Path(brief.__file__).resolve().parents[1] / "briefs"
    names = {p.stem for p in templates.glob("*.md")} - {"_common", "review_rubric"}
    assert names and names <= set(brief.LANE_TOPICS)


# ---- the orchestrator and the planner read it ------------------------------------------------------------------------
def test_the_orchestrator_briefs_a_new_model_with_its_features(monkeypatch):
    from arc.orchestrator import Orchestrator
    from arc.spec import RunSpec
    o = Orchestrator.__new__(Orchestrator)
    o.spec = RunSpec.model_validate({"model": "Qwen/Qwen3-30B-A3B-Instruct-2507",
                                     "hardware": {"gpu": "H200", "count": 1}})
    o._cfg_v = QWEN3_30B_A3B
    o.workload_regime = lambda: None
    assert o.kb_features() == ["gqa", "moe", "single_gpu"]
    text, ids = o.kb_brief("port")
    assert "general/failure/faulthandler-dump-crashes-starts" in ids
    assert "general/failure/prefix-state-snapshots" not in ids
    assert "Failure modes seen before" in text and text == o.kb_text("port")


def test_the_plan_carries_general_findings_filtered_by_the_models_features():
    from arc.planner import api
    j = api.plan(api.PlanRequest(model="Qwen/Qwen3-8B", hardware={"gpu": "H200", "count": 1}))
    ids = {k["id"] for k in j["knowledge"]}
    assert "general/failure/faulthandler-dump-crashes-starts" in ids
    assert "general/pattern/moe-time-follows-active-experts" not in ids  # a dense model
    assert "general/pattern/dp-ep-lockstep" not in ids
    assert not [k for k in j["knowledge"] if k["id"].startswith(("agentx-dsv41", "vllm-h200", "resin-inkling2"))]


def test_agent_start_records_the_finding_ids_its_brief_carried(monkeypatch, tmp_path):
    """The ledger's agent_start record names, in `kb`, every finding the agent's brief showed (the run page reads it)."""
    from types import SimpleNamespace

    import arc.orchestrator as om
    from arc.orchestrator import Orchestrator
    from arc.spec import RunSpec
    o = Orchestrator.__new__(Orchestrator)
    o.spec = RunSpec.model_validate({"model": "Qwen/Qwen3-30B-A3B-Instruct-2507",
                                     "hardware": {"gpu": "H200", "count": 1}})
    o._cfg_v, o.rid, o.mock_agents = QWEN3_30B_A3B, "r", True
    o.dir, o.meter = tmp_path, SimpleNamespace(cap_for=lambda name: o.spec.lanes.max_agent_usd)
    o.workload_regime, o.latest_rows, o.read = (lambda: None), (lambda: []), (lambda stream: [])
    o.result, o.gsm8k_n, o.proxy_socket = (lambda phase: None), (lambda: 1319), (lambda name: None)
    o.steer = SimpleNamespace(brief_section=lambda *a, **k: "")
    recs, briefs = [], []
    o.rec = lambda stream, kind, **kw: recs.append((stream, kind, kw))

    def start(rid, name, lane, text, wt, **kw):
        briefs.append(text)
        return {"agent": name, "lane": lane, "pid": 1}
    monkeypatch.setattr(om.agents, "start", start)
    monkeypatch.setattr(om.agents, "head", lambda wt: "0" * 40)
    o.start_agent("port-r0-1", "port", Path("/wt"), "b", {"lever": "port"})
    rec = next(kw for stream, kind, kw in recs if (stream, kind) == ("agents", "agent_start"))
    assert rec["kb"] == o.kb_brief("port")[1]
    assert "general/failure/faulthandler-dump-crashes-starts" in rec["kb"]
    # each recorded id is in the brief the agent got (the hardware line names its probe findings as hw/*)
    assert all(f"[{i};" in briefs[0] for i in rec["kb"] if not i.startswith("hw/"))

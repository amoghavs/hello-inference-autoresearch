"""Bit-exact parity and CUDA-graph safety of UVA pinned CPU RAM PLE offload."""

from __future__ import annotations

import pytest
import torch

from resin_models_cuda.qwen4.ple_uva import PLE_CPU_OFFLOAD_ENV, ple_cpu_offload
from resin_models_cuda.qwen4.config import Qwen4Config
from resin_models_cuda.qwen4.model import Qwen4NGramEmbedding, Qwen4PLELayer
from resin_models_cuda.qwen4.packing import PackedRows


def _tiny_config(*, ple_embed_dim: int = 2048, hidden_size: int = 128, hc_count: int = 4) -> Qwen4Config:
    return Qwen4Config(
        vocab_size=4096,
        hidden_size=hidden_size,
        num_hidden_layers=2,
        layer_types=("linear_attention", "full_attention"),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        rotary_dim=16,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        max_position_embeddings=4096,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        norm_topk_prob=True,
        hc_count=hc_count,
        hc_lowrank=32,
        ple_layer_ids=(2,),
        ple_embed_dim=ple_embed_dim,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=256,
        make_ngram_vocab_size_divisible_by=64,
        seed=1234,
        indexer_n_heads=2,
        indexer_head_dim=32,
        indexer_budget=128,
        indexer_compress_ratio=4,
        eos_token_id=0,
    )


def test_ple_cpu_offload_env_switch(monkeypatch):
    monkeypatch.delenv(PLE_CPU_OFFLOAD_ENV, raising=False)
    assert ple_cpu_offload() is False
    monkeypatch.setenv(PLE_CPU_OFFLOAD_ENV, "0")
    assert ple_cpu_offload() is False
    monkeypatch.setenv(PLE_CPU_OFFLOAD_ENV, "1")
    assert ple_cpu_offload() is True
    monkeypatch.setenv(PLE_CPU_OFFLOAD_ENV, "yes")
    with pytest.raises(ValueError, match=PLE_CPU_OFFLOAD_ENV):
        ple_cpu_offload()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="UVA PLE kernel needs a GPU")
@pytest.mark.parametrize("scale_mode", ["scalar", "block128", "per_row", "bf16"])
@pytest.mark.parametrize("batch,seq", [(1, 1), (16, 1), (16, 3), (1, 1024)])
@torch.inference_mode()
def test_ple_uva_lookup_bit_exact(scale_mode, batch, seq):
    cfg = _tiny_config()
    emb_gpu = Qwen4NGramEmbedding(cfg, ple_index=0).cuda()
    emb_cpu = Qwen4NGramEmbedding(cfg, ple_index=0).cuda()

    g = torch.Generator().manual_seed(42)
    rows_total = emb_gpu.padded_rows
    raw = torch.randn(rows_total, emb_gpu.head_dim, generator=g, dtype=torch.bfloat16)

    if scale_mode == "bf16":
        table_cpu = raw.contiguous().pin_memory()
        scales_cpu = torch.empty(0, dtype=torch.float32)
        rows_per_scale = 0
    else:
        table_cpu = raw.to(torch.float8_e4m3fn).contiguous().pin_memory()
        if scale_mode == "scalar":
            scales_cpu = torch.tensor([0.1875], dtype=torch.float32).pin_memory()
            rows_per_scale = rows_total
        elif scale_mode == "block128":
            n_blocks = -(-rows_total // 128)
            scales_cpu = (torch.rand(n_blocks, generator=g, dtype=torch.float32) + 0.05).pin_memory()
            rows_per_scale = 128
        else:
            scales_cpu = (torch.rand(rows_total, generator=g, dtype=torch.float32) + 0.05).pin_memory()
            rows_per_scale = 1

    emb_gpu.table = table_cpu.cuda()
    emb_gpu.row_scales = scales_cpu.cuda()
    emb_gpu.rows_per_scale = rows_per_scale

    emb_cpu.table = table_cpu
    emb_cpu.row_scales = scales_cpu
    emb_cpu.rows_per_scale = rows_per_scale

    current = torch.randint(0, cfg.vocab_size, (batch, seq), generator=g, dtype=torch.int64).cuda()
    previous = torch.randint(0, cfg.vocab_size, (batch, seq), generator=g, dtype=torch.int64).cuda()
    second = torch.randint(0, cfg.vocab_size, (batch, seq), generator=g, dtype=torch.int64).cuda()

    ref = emb_gpu.lookup(current, previous, second)
    got = emb_cpu.lookup(current, previous, second)
    assert got.device.type == "cuda"
    assert got.dtype == torch.bfloat16
    assert torch.equal(got, ref), f"max abs diff={(got.float() - ref.float()).abs().max().item()}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="UVA PLE kernel needs a GPU")
@torch.inference_mode()
def test_ple_layer_forward_and_cuda_graph_bit_exact():
    cfg = _tiny_config(ple_embed_dim=2048, hidden_size=128, hc_count=4)
    torch.manual_seed(7)
    layer_gpu = Qwen4PLELayer(cfg, ple_index=0).to(device="cuda", dtype=torch.bfloat16)
    layer_cpu = Qwen4PLELayer(cfg, ple_index=0).to(device="cuda", dtype=torch.bfloat16)
    layer_cpu.load_state_dict(layer_gpu.state_dict())

    rows_total = layer_gpu.ple_embedding.padded_rows
    table_cpu = torch.randn(rows_total, layer_gpu.ple_embedding.head_dim, dtype=torch.bfloat16).to(
        torch.float8_e4m3fn
    ).contiguous().pin_memory()
    scales_cpu = torch.tensor([0.125], dtype=torch.float32).pin_memory()

    layer_gpu.ple_embedding.table = table_cpu.cuda()
    layer_gpu.ple_embedding.row_scales = scales_cpu.cuda()
    layer_gpu.ple_embedding.rows_per_scale = rows_total

    layer_cpu.ple_embedding.table = table_cpu
    layer_cpu.ple_embedding.row_scales = scales_cpu
    layer_cpu.ple_embedding.rows_per_scale = rows_total

    # 1. Unpacked decode / verify forward parity
    B, T = 8, 3
    hyper = torch.randn(B, T, cfg.hc_hidden_size, device="cuda", dtype=torch.bfloat16)
    token_ids = torch.randint(0, cfg.vocab_size, (B, T), device="cuda", dtype=torch.int64)
    context = torch.randint(0, cfg.vocab_size, (B, 2), device="cuda", dtype=torch.int64)
    conv_state = torch.randn(B, cfg.hc_hidden_size, cfg.ple_conv_state_length, device="cuda", dtype=torch.bfloat16)

    out_gpu, hist_gpu, st_gpu = layer_gpu(hyper, token_ids, context, conv_state)
    out_cpu, hist_cpu, st_cpu = layer_cpu(hyper, token_ids, context, conv_state)
    assert torch.equal(out_cpu, out_gpu)
    assert torch.equal(hist_cpu, hist_gpu)
    assert torch.equal(st_cpu, st_gpu)

    # 2. Packed prefill forward parity
    packing = PackedRows([(0, 11), (11, 29), (29, 45)], torch.device("cuda"))
    p_hyper = torch.randn(1, 45, cfg.hc_hidden_size, device="cuda", dtype=torch.bfloat16)
    p_toks = torch.randint(0, cfg.vocab_size, (1, 45), device="cuda", dtype=torch.int64)
    p_ctx = torch.randint(0, cfg.vocab_size, (3, 2), device="cuda", dtype=torch.int64)
    p_conv = torch.randn(3, cfg.hc_hidden_size, cfg.ple_conv_state_length, device="cuda", dtype=torch.bfloat16)
    po_gpu, ph_gpu, ps_gpu = layer_gpu(p_hyper, p_toks, p_ctx, p_conv, packing=packing)
    po_cpu, ph_cpu, ps_cpu = layer_cpu(p_hyper, p_toks, p_ctx, p_conv, packing=packing)
    assert torch.equal(po_cpu, po_gpu)
    assert torch.equal(ph_cpu, ph_gpu)
    assert torch.equal(ps_cpu, ps_gpu)

    # 3. CUDA graph capture + replay with mutated inputs (verify zero host sync & exact parity)
    static_hyper = hyper.clone()
    static_toks = token_ids.clone()
    static_ctx = context.clone()
    static_conv = conv_state.clone()
    # Warmup on capture stream
    _ = layer_cpu.verify(static_hyper, static_toks, static_ctx, static_conv)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_out, g_hist, g_win = layer_cpu.verify(static_hyper, static_toks, static_ctx, static_conv)
    for step in range(3):
        static_hyper.copy_(torch.randn_like(static_hyper))
        static_toks.copy_(torch.randint(0, cfg.vocab_size, static_toks.shape, device="cuda", dtype=torch.int64))
        static_ctx.copy_(torch.randint(0, cfg.vocab_size, static_ctx.shape, device="cuda", dtype=torch.int64))
        static_conv.copy_(torch.randn_like(static_conv))
        graph.replay()
        ref_out, ref_hist, ref_win = layer_gpu.verify(static_hyper, static_toks, static_ctx, static_conv)
        assert torch.equal(g_out, ref_out), f"step {step} out mismatch"
        assert torch.equal(g_hist, ref_hist), f"step {step} hist mismatch"
        assert torch.equal(g_win, ref_win), f"step {step} win mismatch"

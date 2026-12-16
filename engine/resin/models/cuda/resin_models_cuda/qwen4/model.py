"""Qwen4 (qwen4_moe) text model for Resin: hyper-connections, PLE, GDN, QSA, FP8 MoE.

Parameter names match the checkpoint (``model.language_model.*``, ``lm_head``) except
the routed experts, which load stacked into ``experts.w13``/``experts.w2``. The math
follows the checkpoint's reference implementation (``modeling_qwen4_exp.py``) op for
op in BF16/FP32 where it rounds; the stand-in kernels each name their origin.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from resin_models_cuda.qwen4 import norms
from resin_models_cuda.qwen4.attention import apply_partial_rotary, rms_norm_one_centered
from resin_models_cuda.qwen4.config import Qwen4Config
from resin_models_cuda.qwen4.conv_prefill import packed_causal_conv1d
from resin_models_cuda.qwen4.hyper import apply_pending, hyper_decode
from resin_models_cuda.qwen4.hyper import counters_for as hyper_counters_for
from resin_models_cuda.qwen4.indexing import ngram_token_shifts
from resin_models_cuda.qwen4.kv_write import write_kv_and_index
from resin_models_cuda.qwen4.moe import fused_experts_fp8
from resin_models_cuda.qwen4.moe_decode import (
    MAX_DECODE_ROWS,
    TOPK,
    block_operands,
    counters_for,
    decode_mode,
    moe_decode,
)
from resin_models_cuda.qwen4.packing import PackedRows
from resin_models_cuda.qwen4.pdl import decode_pdl
from resin_models_cuda.qwen4.ple_uva import ple_uva_lookup

_LOG = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# n-gram hashing (reference: _splitmix64, _build_layer_multipliers, primes)
_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def layer_multipliers(vocab: int, ngram_size: int, ple_index: int, seed: int) -> list[int]:
    multiplier_max = ((1 << 63) - 1) // max(vocab, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_index
    return [
        2 * (_splitmix64((base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64) % half_bound)
        + 1
        for index in range(ngram_size)
    ]


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    return all(value % divisor for divisor in range(3, math.isqrt(value) + 1, 2))


def ngram_head_sizes(config: Qwen4Config, ple_index: int) -> tuple[list[int], list[int]]:
    """Prime vocabulary size and row offset of each hashed head of one PLE module."""
    sizes, offsets, total = [], [], 0
    prime = config.ngram_vocab_size_base - 1
    first = ple_index * config.ngram_heads
    found = 0
    while len(sizes) < config.ngram_heads:
        prime += 1
        while not _is_prime(prime):
            prime += 1
        found += 1
        if found > first:
            sizes.append(prime)
            offsets.append(total)
            total += prime
    return sizes, offsets


class Qwen4RMSNorm(nn.Module):
    """One-centered RMSNorm, optionally per ``group`` features (reference math)."""

    def __init__(self, dim: int, eps: float, group: int | None = None) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = eps
        self.group = group

    def forward(self, x: Tensor) -> Tensor:
        if self.group is None:
            return rms_norm_one_centered(x, self.weight, self.eps)
        grouped = x.float().unflatten(-1, (-1, self.group))
        normalized = grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + self.eps)
        return (normalized.flatten(-2) * (1.0 + self.weight.float())).to(x.dtype)


class Qwen4GatedResidual(nn.Module):
    def __init__(self, config: Qwen4Config, *, use_combine: bool = True) -> None:
        super().__init__()
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        width = config.hc_hidden_size
        self.hc_norm = Qwen4RMSNorm(width, config.rms_norm_eps, group=config.hidden_size)
        self.input_mix_weight_down = nn.Linear(width, config.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(config.hc_lowrank, width, bias=False)
        self.block_inject_weight = (
            nn.Linear(width, config.hc_count, bias=False) if use_combine else None
        )
        self.projection_weight: Tensor | None = None  # set by fuse_projections
        self.pdl = decode_pdl()
        # Down-projection counters shared by every HC of one stream (set by materialize_buffers).
        self.decode_counters: Tensor | None = None

    def forward(self, hyper: Tensor) -> tuple[Tensor, Tensor | None]:
        normed = self.hc_norm(hyper)
        mix = F.silu(self.input_mix_weight_down(normed) / self.hc_count)
        mix = torch.sigmoid(self.input_mix_weight_up(mix))
        streams = (self.hc_count, self.hidden_size)
        mixed = (mix.unflatten(-1, streams) * normed.unflatten(-1, streams)).mean(-2)
        if self.block_inject_weight is None:
            return mixed, None
        inject = 2 * torch.sigmoid(self.block_inject_weight(normed) / self.hc_count)
        return mixed, inject

    def fuse_projections(self) -> None:
        """Store ``[input_mix_weight_down; block_inject_weight]`` as one tensor.

        Both ``Linear`` weights become row views of it (no extra memory), so decode
        reads the down and inject projections with one GEMM.
        """
        parts = [self.input_mix_weight_down.weight.data]
        if self.block_inject_weight is not None:
            parts.append(self.block_inject_weight.weight.data)
        fused = torch.cat(parts)
        lowrank = self.input_mix_weight_down.out_features
        self.input_mix_weight_down.weight.data = fused[:lowrank]
        if self.block_inject_weight is not None:
            self.block_inject_weight.weight.data = fused[lowrank:]
        self.projection_weight = fused

    def decode(
        self, hyper: Tensor, pending: tuple[Tensor, Tensor] | None
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        """``forward`` on [rows, hc * hidden] with the previous block's ``inject`` folded in.

        ``pending`` is ``(output, raw inject logits)`` of the previous block (None
        when nothing is pending). Returns the injected hyper state, the mixed input
        of this block and this block's raw inject logits (None without combine).
        """
        projection = self.projection_weight
        if projection is None:
            raise RuntimeError("Qwen4GatedResidual.decode needs fuse_projections() first")
        if hyper.is_cuda and self.decode_counters is None:
            raise RuntimeError("Qwen4GatedResidual.decode on CUDA needs materialize_buffers() first")
        return hyper_decode(
            hyper,
            pending,
            norm_weight=self.hc_norm.weight,
            eps=self.hc_norm.eps,
            streams=self.hc_count,
            projection=projection,
            up_weight=self.input_mix_weight_up.weight,
            pdl=self.pdl,
            counters=self.decode_counters,
        )


def inject(hyper: Tensor, output: Tensor, weights: Tensor) -> Tensor:
    return hyper + (output.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)


class Qwen4NGramEmbedding(nn.Module):
    """Hashed n-gram rows of the (FP8) table, dequantized to BF16 per row."""

    multipliers: Tensor
    head_sizes: Tensor
    head_offsets: Tensor
    table: Tensor
    row_scales: Tensor

    def __init__(self, config: Qwen4Config, ple_index: int) -> None:
        super().__init__()
        self.config = config
        self.eos = config.eos_token_id
        sizes, offsets = ngram_head_sizes(config, ple_index)
        self.total_rows = sum(sizes)
        multiplier = config.make_ngram_vocab_size_divisible_by
        self.padded_rows = math.ceil(self.total_rows / multiplier) * multiplier
        self.head_dim = config.ple_embed_dim // config.ngram_heads
        self.register_buffer(
            "multipliers",
            torch.tensor(
                layer_multipliers(config.vocab_size, config.ngram_size, ple_index, config.seed),
                dtype=torch.long,
            ),
            persistent=False,
        )
        self.register_buffer("head_sizes", torch.tensor(sizes, dtype=torch.long), persistent=False)
        self.register_buffer(
            "head_offsets", torch.tensor(offsets, dtype=torch.long), persistent=False
        )
        # Filled by the loader: [rows, head_dim] table (E4M3 or BF16), FP32 scale
        # per group of ``rows_per_scale`` rows.
        self.register_buffer("table", torch.empty(0), persistent=False)
        self.register_buffer("row_scales", torch.empty(0), persistent=False)
        self.rows_per_scale = 0

    def row_ids(self, current: Tensor, previous: Tensor, second: Tensor) -> Tensor:
        m = self.multipliers
        per = self.config.heads_per_ngram
        bigram = torch.bitwise_xor(current * m[0], previous * m[1])
        trigram = torch.bitwise_xor(bigram, second * m[2])
        mixed = torch.cat(
            (bigram.unsqueeze(-1).expand(*bigram.shape, per),
             trigram.unsqueeze(-1).expand(*trigram.shape, per)),
            dim=-1,
        )
        return torch.remainder(mixed, self.head_sizes) + self.head_offsets

    def forward(self, token_ids: Tensor, context: Tensor) -> Tensor:
        current, previous, second = ngram_token_shifts(token_ids.long(), context, self.eos)
        return self.lookup(current, previous, second)

    def lookup(self, current: Tensor, previous: Tensor, second: Tensor) -> Tensor:
        """BF16 embeddings [B, T, ple_embed_dim] of each position's n-gram tokens."""
        if self.config.ngram_size != 3:
            raise ValueError("Qwen4 PLE supports ngram_size 3")
        rows = self.row_ids(current, previous, second)  # [B, T, heads]
        if self.table.device.type == "cpu" and rows.is_cuda:
            return ple_uva_lookup(self.table, self.row_scales, rows, self.rows_per_scale)
        values = self.table[rows].float()
        if self.rows_per_scale:
            values = values * self.row_scales[rows // self.rows_per_scale].unsqueeze(-1)
        return values.to(torch.bfloat16).flatten(-2)


class Qwen4PLELayer(nn.Module):
    def __init__(self, config: Qwen4Config, ple_index: int) -> None:
        super().__init__()
        width = config.hc_hidden_size
        self.config = config
        self.hidden_size = config.hidden_size
        self.ple_embedding = Qwen4NGramEmbedding(config, ple_index)
        self.key_proj = nn.Linear(config.ple_embed_dim, width, bias=False)
        self.value_proj = nn.Linear(config.ple_embed_dim, config.hidden_size, bias=False)
        eps = config.rms_norm_eps
        self.norm_key = Qwen4RMSNorm(width, eps, group=config.hidden_size)
        self.norm_query = Qwen4RMSNorm(width, eps, group=config.hidden_size)
        self.norm_conv = Qwen4RMSNorm(width, eps, group=config.hidden_size)
        self.conv1d = nn.Conv1d(
            width,
            width,
            kernel_size=config.ple_conv_kernel_size,
            groups=width,
            dilation=config.ngram_size,
            bias=False,
        )

    def forward(
        self,
        hyper: Tensor,
        token_ids: Tensor,
        context: Tensor,
        conv_state: Tensor,
        packing: PackedRows | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """hyper [B, T, hc*H]; context [B, 2] int64; conv_state [B, hc*H, 9] BF16.

        With ``packing``, B == 1 holds the packed rows and ``context``/``conv_state``
        hold one entry per row (as do the returned history and state).
        """
        if packing is None:
            embeddings = self.ple_embedding(token_ids, context)
            history = torch.cat((context, token_ids.long()), dim=1)[:, -context.shape[1] :]
        else:
            current, previous, second, history = packing.ngram_shifts(
                token_ids.long(), context, self.ple_embedding.eos
            )
            embeddings = self.ple_embedding.lookup(current, previous, second)
        gated, gated_normed = self._gated(hyper, embeddings)
        if packing is None:
            window = torch.cat((conv_state, gated_normed.transpose(1, 2)), dim=-1)
            convolved = F.silu(self.conv1d(window)).transpose(1, 2)
            state = window[..., -conv_state.shape[-1] :]
        else:
            convolved, state = packed_causal_conv1d(
                gated_normed, conv_state, self.conv1d, packing, apply_silu=True
            )
        return gated.flatten(-2) + convolved, history, state

    def _gated(self, hyper: Tensor, embeddings: Tensor) -> tuple[Tensor, Tensor]:
        """The n-gram value gated by key . query per stream, and its conv input."""
        streams = (self.config.hc_count, self.hidden_size)
        key = self.norm_key(self.key_proj(embeddings)).unflatten(-1, streams)
        value = self.value_proj(embeddings)
        query = self.norm_query(hyper).unflatten(-1, streams)
        gate = (key * query).sum(-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = torch.sigmoid(gate) * value.unsqueeze(-2)
        return gated, self.norm_conv(gated.flatten(-2))

    def verify(
        self, hyper: Tensor, token_ids: Tensor, context: Tensor, conv_state: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Unpacked ``forward`` over T verified tokens per row, keeping every
        intermediate state: the token history [B, 2 + T] and the convolution window
        [B, hc*H, 9 + T]. The state after token j is ``history[:, j + 1 : j + 3]``
        and ``window[..., j + 1 : j + 10]`` (``indexing.state_after``)."""
        embeddings = self.ple_embedding(token_ids, context)
        gated, gated_normed = self._gated(hyper, embeddings)
        window = torch.cat((conv_state, gated_normed.transpose(1, 2)), dim=-1)
        convolved = F.silu(self.conv1d(window)).transpose(1, 2)
        history = torch.cat((context, token_ids.long()), dim=1)
        return gated.flatten(-2) + convolved, history, window


class Qwen4GatedRMSNorm(nn.Module):
    """Reference ``Qwen4ExpTextRMSNormGated`` with the sigmoid output gate."""

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor, gate: Tensor) -> Tensor:
        if x.is_cuda:  # one kernel, the same BF16 rounding points as the PyTorch chain below
            return norms.gated_rms_norm(x, gate, self.weight, self.eps)
        dtype = x.dtype
        hidden = x.float()
        hidden = hidden * torch.rsqrt(hidden.square().mean(-1, keepdim=True) + self.eps)
        hidden = self.weight * hidden.to(dtype)
        return (hidden * torch.sigmoid(gate.float())).to(dtype)


class Qwen4GatedDeltaNet(nn.Module):
    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.config = config
        self.conv_dim = config.linear_conv_dim
        hidden = config.hidden_size
        self.in_proj_qkv = nn.Linear(hidden, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(hidden, config.linear_value_dim, bias=False)
        self.in_proj_b = nn.Linear(hidden, config.linear_num_value_heads, bias=False)
        self.in_proj_a = nn.Linear(hidden, config.linear_num_value_heads, bias=False)
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            config.linear_conv_kernel_dim,
            groups=self.conv_dim,
            bias=False,
        )
        self.dt_bias = nn.Parameter(torch.ones(config.linear_num_value_heads))
        self.A_log = nn.Parameter(torch.zeros(config.linear_num_value_heads))
        self.norm = Qwen4GatedRMSNorm(config.linear_value_head_dim, config.rms_norm_eps)
        self.out_proj = nn.Linear(config.linear_value_dim, hidden, bias=False)
        self.in_proj_weight: Tensor | None = None

    def fuse_projections(self) -> None:
        """Store ``[in_proj_qkv; in_proj_z; in_proj_a; in_proj_b]`` as one tensor.

        The four ``Linear`` weights become row views of it (no extra memory), so
        the fused decode reads all four projections with one GEMM.
        """
        parts = (self.in_proj_qkv, self.in_proj_z, self.in_proj_a, self.in_proj_b)
        fused = torch.cat([part.weight.data for part in parts])
        start = 0
        for part in parts:
            part.weight.data = fused[start : start + part.out_features]
            start += part.out_features
        self.in_proj_weight = fused

    def _fused_decode(self, hidden: Tensor, pool: Any, linear_layer: int) -> Tensor:
        from resin_models_cuda.qwen4.gdn_fused import gdn_fused_decode

        if self.in_proj_weight is None:
            raise ValueError("fused Qwen4 GDN decode needs fuse_projections() after loading")
        config = self.config
        batch = hidden.shape[0]
        proj = F.linear(hidden.reshape(batch, -1), self.in_proj_weight)
        core = gdn_fused_decode(
            proj,
            self.conv1d.weight,
            self.A_log,
            self.dt_bias,
            self.norm.weight,
            self.norm.eps,
            pool,
            linear_layer,
            num_key_heads=config.linear_num_key_heads,
            num_value_heads=config.linear_num_value_heads,
            key_dim=config.linear_key_head_dim,
            value_dim=config.linear_value_head_dim,
        )
        return self.out_proj(core).view(batch, 1, -1)

    def _output(self, core: Tensor, hidden: Tensor, gate: Tensor | None = None) -> Tensor:
        batch, tokens = hidden.shape[:2]
        core = core.reshape(-1, self.config.linear_value_head_dim)
        gate = (self.in_proj_z(hidden) if gate is None else gate).reshape_as(core)
        core = self.norm(core, gate).view(batch, tokens, self.config.linear_value_dim)
        return self.out_proj(core)

    def verify(
        self, hidden: Tensor, convolution: Tensor, state_pool: tuple[Any, int]
    ) -> tuple[Tensor, Tensor]:
        """Speculative verification: T tokens per row ([B, T, H]) from the stored state."""
        from resin_models_cuda.qwen3_5.gdn_decode import gdn_decode
        from resin_models_cuda.qwen4.gdn_fused import fused_decode_enabled, gdn_fused_verify

        if self.in_proj_weight is None:
            raise ValueError("Qwen4 GDN verification needs fuse_projections() after loading")
        config = self.config
        batch, tokens = hidden.shape[:2]
        pool, linear_layer = state_pool
        heads = config.linear_num_value_heads
        proj = F.linear(hidden, self.in_proj_weight)
        if hidden.is_cuda and fused_decode_enabled():
            normed_core, window = gdn_fused_verify(
                proj,
                convolution,
                self.conv1d.weight,
                self.A_log,
                self.dt_bias,
                self.norm.weight,
                self.norm.eps,
                pool,
                linear_layer,
                num_key_heads=config.linear_num_key_heads,
                num_value_heads=heads,
                key_dim=config.linear_key_head_dim,
                value_dim=config.linear_value_head_dim,
            )
            return self.out_proj(normed_core), window
        qkv, gate, a, b = proj.split(
            (self.conv_dim, config.linear_value_dim, heads, heads), dim=-1
        )
        window = torch.cat((convolution, qkv.transpose(1, 2)), dim=-1)
        mixed = F.silu(self.conv1d(window)).transpose(1, 2).contiguous()
        core = gdn_decode(
            mixed,
            a.contiguous(),
            b.contiguous(),
            self.A_log,
            self.dt_bias,
            pool,
            linear_layer,
            num_key_heads=config.linear_num_key_heads,
            num_value_heads=heads,
            key_dim=config.linear_key_head_dim,
            value_dim=config.linear_value_head_dim,
        )
        return self._output(core, hidden, gate.contiguous()), window

    def forward(
        self,
        hidden: Tensor,
        recurrent: Tensor | None,
        convolution: Tensor | None,
        state_pool: tuple[Any, int] | None = None,
        packing: PackedRows | None = None,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """Decode (``state_pool``) updates the arena in place; a prompt forward takes
        the packed rows (B == 1), one initial state per row, and returns each row's
        final recurrent [N, H, K, V] and convolution [N, C, kernel - 1] state."""
        config = self.config
        batch, tokens = hidden.shape[:2]
        if state_pool is not None:
            # Decode: GDN state and convolution windows update in the arena
            # (Qwen3.5's Triton decode kernels; identical GDN math).
            from resin_models_cuda.qwen3_5.gdn_decode import conv_decode, gdn_decode
            from resin_models_cuda.qwen4.gdn_fused import fused_decode_enabled

            if tokens != 1:
                raise ValueError("pooled Qwen4 GDN decode takes one token per row")
            pool, linear_layer = state_pool
            if fused_decode_enabled():
                return self._fused_decode(hidden, pool, linear_layer), None, None
            mixed = conv_decode(
                self.in_proj_qkv(hidden).reshape(batch, self.conv_dim),
                self.conv1d.weight,
                pool,
                linear_layer,
            )
            core = gdn_decode(
                mixed[:, None].contiguous(),
                self.in_proj_a(hidden).reshape(batch, tokens, -1),
                self.in_proj_b(hidden).reshape(batch, tokens, -1),
                self.A_log,
                self.dt_bias,
                pool,
                linear_layer,
                num_key_heads=config.linear_num_key_heads,
                num_value_heads=config.linear_num_value_heads,
                key_dim=config.linear_key_head_dim,
                value_dim=config.linear_value_head_dim,
            )
            return self._output(core, hidden), None, None
        if recurrent is None or convolution is None or packing is None:
            raise ValueError("Qwen4 GDN prefill needs packed rows and their initial states")
        if batch != 1 or recurrent.shape[0] != packing.count:
            raise ValueError("Qwen4 GDN prefill takes one packed row of tokens")
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        if self.in_proj_weight is not None:
            heads = config.linear_num_value_heads
            qkv, gate, a_raw, b_raw = F.linear(hidden, self.in_proj_weight).split(
                (self.conv_dim, config.linear_value_dim, heads, heads), dim=-1
            )
        else:
            qkv = self.in_proj_qkv(hidden)
            gate = None
            a_raw = self.in_proj_a(hidden)
            b_raw = self.in_proj_b(hidden)

        mixed, tail = packed_causal_conv1d(
            qkv, convolution, self.conv1d, packing, apply_silu=True
        )
        query, key, value = torch.split(
            mixed, [config.linear_key_dim, config.linear_key_dim, config.linear_value_dim], dim=-1
        )
        query = query.reshape(batch, tokens, config.linear_num_key_heads, -1)
        key = key.reshape(batch, tokens, config.linear_num_key_heads, -1)
        value = value.reshape(batch, tokens, config.linear_num_value_heads, -1)
        beta = b_raw.sigmoid()
        decay = -self.A_log.float().exp() * F.softplus(
            a_raw.float() + self.dt_bias
        )
        core, recurrent = chunk_gated_delta_rule(
            query,
            key,
            value,
            g=decay,
            beta=beta,
            initial_state=recurrent,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=None if packing.count == 1 else packing.cu_seqlens,
        )
        return self._output(core, hidden, gate), recurrent.float(), tail


class Qwen4QSAIndexer(nn.Module):
    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.index_qk_proj = nn.Linear(
            config.hidden_size,
            (config.indexer_n_heads + 1) * config.indexer_head_dim,
            bias=False,
        )
        self.q_layernorm = Qwen4RMSNorm(config.indexer_head_dim, config.rms_norm_eps)
        self.k_layernorm = Qwen4RMSNorm(config.indexer_head_dim, config.rms_norm_eps)


def _norm_rope(norm: Qwen4RMSNorm, x: Tensor, rotary: tuple[Tensor, Tensor]) -> Tensor:
    """Per-head one-centered RMSNorm then the partial rotary (one kernel on CUDA)."""
    if x.is_cuda:
        return norms.rms_norm_rope(x, norm.weight, norm.eps, *rotary)
    return apply_partial_rotary(norm(x), *rotary)


class Qwen4Attention(nn.Module):
    def __init__(self, config: Qwen4Config, cache_layer: int) -> None:
        super().__init__()
        self.config = config
        self.cache_layer = cache_layer
        hidden, heads, kv_heads, dim = (
            config.hidden_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
        )
        self.q_proj = nn.Linear(hidden, heads * dim * 2, bias=False)
        self.k_proj = nn.Linear(hidden, kv_heads * dim, bias=False)
        self.v_proj = nn.Linear(hidden, kv_heads * dim, bias=False)
        self.o_proj = nn.Linear(heads * dim, hidden, bias=False)
        self.q_norm = Qwen4RMSNorm(dim, config.rms_norm_eps)
        self.k_norm = Qwen4RMSNorm(dim, config.rms_norm_eps)
        self.indexer = Qwen4QSAIndexer(config)
        self.qkv_idx_weight: Tensor | None = None

    def fuse_projections(self) -> None:
        """Store ``[q_proj; k_proj; v_proj; indexer.index_qk_proj]`` as one BF16 tensor."""
        parts = (self.q_proj, self.k_proj, self.v_proj, self.indexer.index_qk_proj)
        fused = torch.cat([part.weight.data for part in parts])
        start = 0
        for part in parts:
            part.weight.data = fused[start : start + part.out_features]
            start += part.out_features
        self.qkv_idx_weight = fused

    def forward(self, hidden: Tensor, positions: Tensor, cos: Tensor, sin: Tensor, cache, attention) -> Tensor:
        config = self.config
        batch, tokens = hidden.shape[:2]
        heads, dim = config.num_attention_heads, config.head_dim
        kv_heads = config.num_key_value_heads
        index_dim = config.indexer_head_dim
        if self.qkv_idx_weight is not None:
            q_dim = heads * dim * 2
            kv_dim = kv_heads * dim
            idx_dim = (config.indexer_n_heads + 1) * index_dim
            qg, k_raw, v_raw, projected = F.linear(hidden, self.qkv_idx_weight).split(
                (q_dim, kv_dim, kv_dim, idx_dim), dim=-1
            )
            query, gate = qg.view(batch, tokens, heads, 2 * dim).chunk(2, dim=-1)
            key = k_raw.view(batch, tokens, kv_heads, dim)
            value = v_raw.view(batch, tokens, kv_heads, dim)
        else:
            query, gate = self.q_proj(hidden).view(batch, tokens, heads, 2 * dim).chunk(2, dim=-1)
            key = self.k_proj(hidden).view(batch, tokens, kv_heads, dim)
            value = self.v_proj(hidden).view_as(key)
            projected = self.indexer.index_qk_proj(hidden)
        rotary = (cos[:, :, None], sin[:, :, None])
        query = _norm_rope(self.q_norm, query, rotary)
        key = _norm_rope(self.k_norm, key, rotary)
        index_key = projected[..., config.indexer_n_heads * index_dim :]

        kv_addrs = getattr(attention, "kv_write_addrs", None)
        if kv_addrs is not None and key.is_cuda:
            base_pages, offsets, base_index_rows = kv_addrs(cache, positions)
            write_kv_and_index(
                cache, self.cache_layer, key, value, index_key, base_pages, offsets, base_index_rows
            )
        else:
            pages, offsets = cache.page_locations(
                0, self.cache_layer, cache.geometry.block_units, positions
            )
            cache.keys[pages, offsets] = key
            cache.values[pages, offsets] = value
            cache.index_rows[cache.index_key_rows(self.cache_layer, positions)] = index_key
        if getattr(attention, "dense_sdpa", False):
            output = attention.run_dense_sdpa(query, key, value, gate)
        elif getattr(attention, "is_dense_qsa", False):
            output = attention.run_gated(
                self.cache_layer,
                query,
                gate,
                None,
                self.indexer.k_layernorm.weight,
                config.rms_norm_eps,
            )
        else:
            index_query = projected[..., : config.indexer_n_heads * index_dim].view(
                batch, tokens, config.indexer_n_heads, index_dim
            )
            index_query = _norm_rope(self.indexer.q_layernorm, index_query, rotary)
            output = attention.run_gated(
                self.cache_layer,
                query,
                gate,
                index_query,
                self.indexer.k_layernorm.weight,
                config.rms_norm_eps,
            )
        return self.o_proj(output)


class Qwen4MLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen4Experts(nn.Module):
    """Stacked FP8 block-128 routed experts (loaded from per-expert checkpoint keys)."""

    w13: Tensor
    w13_scale: Tensor
    w2: Tensor
    w2_scale: Tensor

    def __init__(self) -> None:
        super().__init__()
        for name in ("w13", "w13_scale", "w2", "w2_scale"):
            self.register_buffer(name, torch.empty(0), persistent=False)


class Qwen4SparseMoeBlock(nn.Module):
    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.config = config
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = Qwen4Experts()
        self.shared_expert = Qwen4MLP(config.hidden_size, config.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)
        # RESIN_QWEN4_MOE_DECODE=fused: blocks of 1..MAX_DECODE_ROWS rows run moe_decode's three kernels.
        self.fused_decode = decode_mode() == "fused"
        if self.fused_decode and not (config.num_experts_per_tok == TOPK and config.norm_topk_prob):
            raise ValueError(
                f"fused MoE decode implements top-{TOPK} with renormalized weights; config has top-"
                f"{config.num_experts_per_tok}, norm_topk_prob={config.norm_topk_prob}"
            )
        self.pdl = decode_pdl()
        self.decode_counters: Tensor | None = None  # set by Qwen4TextModel.materialize_buffers

    def forward(self, hidden: Tensor) -> Tensor:
        flat = hidden.reshape(-1, hidden.shape[-1])
        if self.fused_decode and 1 <= flat.shape[0] <= MAX_DECODE_ROWS:
            if self.decode_counters is None:
                raise RuntimeError("fused MoE decode needs Qwen4TextModel.materialize_buffers() first")
            return moe_decode(
                flat.contiguous(), *block_operands(self), counters=self.decode_counters, pdl=self.pdl
            ).view_as(hidden)
        shared =torch.sigmoid(self.shared_expert_gate(flat)) * self.shared_expert(flat)
        probabilities = torch.softmax(self.gate(flat), dim=-1, dtype=torch.float32)
        weights, ids = torch.topk(probabilities, self.config.num_experts_per_tok, dim=-1)
        if self.config.norm_topk_prob:
            weights = weights / weights.sum(-1, keepdim=True)
        experts = self.experts
        # SwiGLU + BF16 round + FP8 group quant in the w13 GEMM epilogue; the routed sum and its add to the gated
        # shared expert in one combine kernel (the same BF16 rounding points as routed + shared).
        return fused_experts_fp8(
            flat, experts.w13, experts.w13_scale, experts.w2, experts.w2_scale, weights, ids, shared
        ).view_as(hidden)


class Qwen4DecoderLayer(nn.Module):
    def __init__(
        self,
        config: Qwen4Config,
        layer: int,
        full_index: int | None,
        ple_index: int | None,
        layer_type: str | None = None,
    ) -> None:
        super().__init__()
        self.layer_type = config.layer_types[layer] if layer_type is None else layer_type
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen4GatedDeltaNet(config)
        else:
            if full_index is None:
                raise ValueError("full-attention layer needs its cache index")
            self.self_attn = Qwen4Attention(config, full_index)
        self.mlp = Qwen4SparseMoeBlock(config)
        self.ple = None if ple_index is None else Qwen4PLELayer(config, ple_index)
        self.attn_hyper_connection = Qwen4GatedResidual(config)
        self.mlp_hyper_connection = Qwen4GatedResidual(config)


class Qwen4TextModel(nn.Module):
    inv_freq: Tensor

    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        full = {layer: index for index, layer in enumerate(config.full_layer_ids)}
        ple = {layer: index for index, layer in enumerate(config.ple_layers)}
        self.layers = nn.ModuleList(
            Qwen4DecoderLayer(config, layer, full.get(layer), ple.get(layer))
            for layer in range(config.num_hidden_layers)
        )
        self.hyper_connection_mixer = Qwen4GatedResidual(config, use_combine=False)
        self.register_buffer("inv_freq", torch.empty(0), persistent=False)
        _LOG.info(
            "qwen4 decode kernels: MoE %s (<= %d rows), PDL %s",
            decode_mode(), MAX_DECODE_ROWS, "on" if decode_pdl() else "off",
        )

    def materialize_buffers(self, device: torch.device) -> None:
        dim = self.config.rotary_dim
        self.inv_freq = 1.0 / (
            self.config.rope_theta
            ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
        )
        # One set of fused-MoE-decode counters for all layers: the blocks run one after another on one stream and
        # each call leaves the counters zero.
        counters = counters_for(device)
        for layer in self.layers:
            layer.mlp.decode_counters = counters
        # Likewise one set of HC down-projection counters for every hyper-connection.
        hyper_counters = hyper_counters_for(device)
        for module in self.modules():
            if isinstance(module, Qwen4GatedResidual):
                module.decode_counters = hyper_counters

    def fuse_hyper_projections(self) -> None:
        """Give every hyper-connection, GDN and attention block its merged input projection."""
        for module in self.modules():
            if isinstance(module, (Qwen4GatedResidual, Qwen4GatedDeltaNet, Qwen4Attention)):
                module.fuse_projections()

    def rotary(self, positions: Tensor, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        frequencies = positions.float().unsqueeze(-1) * self.inv_freq
        embedded = torch.cat((frequencies, frequencies), dim=-1)
        return embedded.cos().to(dtype), embedded.sin().to(dtype)

    def forward(
        self,
        token_ids: Tensor,
        positions: Tensor,
        *,
        cache,
        attention,
        recurrent_states: Tensor | None = None,
        convolution_states: Tensor | None = None,
        ple_states: tuple[Tensor, Tensor] | None = None,
        recurrent_pool=None,
        packing: PackedRows | None = None,
    ) -> tuple[
        Tensor, Tensor | None, Tensor | None, tuple[Tensor, Tensor] | None, Tensor | None
    ]:
        """Prefill reads every prompt row in one packed forward (token_ids and
        positions [1, T], ``packing`` the row boundaries), takes one initial state
        per row and returns each row's final states, plus the pre-final-mixer multi
        stream [1, T, hc*H] (the MTP drafter's input); decode (``recurrent_pool``)
        reads and writes every state in the arena."""
        if recurrent_pool is not None:
            hidden = self._decode(token_ids, positions, cache, attention, recurrent_pool)
            return hidden, None, None, None, None
        config = self.config
        if recurrent_states is None or convolution_states is None or ple_states is None:
            raise ValueError("Qwen4 prefill needs explicit recurrent, convolution and PLE states")
        if packing is None or token_ids.shape != (1, packing.tokens):
            raise ValueError("Qwen4 prefill takes the packed rows' tokens as [1, T]")
        hyper = self.embed_tokens(token_ids).repeat(1, 1, config.hc_count)
        cos, sin = self.rotary(positions, hyper.dtype)
        ple_out = None
        recurrent_out, convolution_out = [], []
        linear_index = 0
        fused_hc = (
            hyper.is_cuda
            and self.hyper_connection_mixer.projection_weight is not None
            and self.hyper_connection_mixer.decode_counters is not None
        )
        if fused_hc:
            hyper_flat = hyper[0].contiguous()
            pending: tuple[Tensor, Tensor] | None = None
            time_parts = getattr(self, "_time_next_prefill", False)
            if time_parts:
                import time as _time
                self._time_next_prefill = False
                tp = {"ple": 0.0, "hc": 0.0, "gdn": 0.0, "attn": 0.0, "moe": 0.0}
                dev = hyper.device
                def _tick():
                    torch.cuda.synchronize(dev)
                    return _time.perf_counter()
                t_prev = _tick()
            for layer in self.layers:
                if layer.ple is not None:
                    if pending is not None:
                        hyper_flat = apply_pending(hyper_flat, pending, config.hc_count)
                        pending = None
                    context, conv_state = ple_states
                    added, context, conv_state = layer.ple(
                        hyper_flat[None], token_ids, context, conv_state, packing
                    )
                    hyper_flat = hyper_flat + added[0]
                    ple_out = (context, conv_state)
                    if time_parts:
                        t_now = _tick(); tp["ple"] += (t_now - t_prev) * 1000; t_prev = t_now
                hyper_flat, mixed, logits = layer.attn_hyper_connection.decode(hyper_flat, pending)
                if time_parts:
                    t_now = _tick(); tp["hc"] += (t_now - t_prev) * 1000; t_prev = t_now
                if layer.layer_type == "linear_attention":
                    output, recurrent, convolution = layer.linear_attn(
                        mixed[None],
                        recurrent_states[:, linear_index],
                        convolution_states[:, linear_index],
                        packing=packing,
                    )
                    recurrent_out.append(recurrent)
                    convolution_out.append(convolution)
                    linear_index += 1
                    if time_parts:
                        t_now = _tick(); tp["gdn"] += (t_now - t_prev) * 1000; t_prev = t_now
                else:
                    output = layer.self_attn(mixed[None], positions, cos, sin, cache, attention)
                    if time_parts:
                        t_now = _tick(); tp["attn"] += (t_now - t_prev) * 1000; t_prev = t_now
                assert logits is not None
                pending = (output[0].contiguous(), logits)
                hyper_flat, mixed, logits = layer.mlp_hyper_connection.decode(hyper_flat, pending)
                if time_parts:
                    t_now = _tick(); tp["hc"] += (t_now - t_prev) * 1000; t_prev = t_now
                assert logits is not None
                pending = (layer.mlp(mixed[None])[0].contiguous(), logits)
                if time_parts:
                    t_now = _tick(); tp["moe"] += (t_now - t_prev) * 1000; t_prev = t_now
            multi_flat, hidden_flat, _ = self.hyper_connection_mixer.decode(hyper_flat, pending)
            if time_parts:
                t_now = _tick(); tp["hc"] += (t_now - t_prev) * 1000
                _LOG.warning(
                    "PREFILL_PARTS T=%d rows=%d | ple=%.1f hc=%.1f gdn=%.1f attn=%.1f moe=%.1f ms",
                    packing.tokens, packing.count, tp["ple"], tp["hc"], tp["gdn"], tp["attn"], tp["moe"],
                )
            return (
                hidden_flat[None],
                torch.stack(recurrent_out, dim=1),
                torch.stack(convolution_out, dim=1),
                ple_out,
                multi_flat[None],
            )
        for layer in self.layers:
            if layer.ple is not None:
                context, conv_state = ple_states
                added, context, conv_state = layer.ple(
                    hyper, token_ids, context, conv_state, packing
                )
                hyper = hyper + added
                ple_out = (context, conv_state)
            mixed, weights = layer.attn_hyper_connection(hyper)
            if layer.layer_type == "linear_attention":
                output, recurrent, convolution = layer.linear_attn(
                    mixed,
                    recurrent_states[:, linear_index],
                    convolution_states[:, linear_index],
                    packing=packing,
                )
                recurrent_out.append(recurrent)
                convolution_out.append(convolution)
                linear_index += 1
            else:
                output = layer.self_attn(mixed, positions, cos, sin, cache, attention)
            hyper = inject(hyper, output, weights)
            mixed, weights = layer.mlp_hyper_connection(hyper)
            hyper = inject(hyper, layer.mlp(mixed), weights)
        hidden, _ = self.hyper_connection_mixer(hyper)
        return (
            hidden,
            torch.stack(recurrent_out, dim=1),
            torch.stack(convolution_out, dim=1),
            ple_out,
            hyper,
        )

    def prefill_dense_chunk(
        self,
        token_ids: Tensor,
        positions: Tensor,
        *,
        cache,
        attention,
        packing: PackedRows,
        ple_context: Tensor,
        ple_conv_zero: Tensor,
        gdn_conv_zero: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, tuple[Tensor, Tensor], Tensor]:
        """CUDA-graph-capturable fresh (ctx=0) dense prefill over [B, T] tokens (T <= dense_limit + 1)."""
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        config = self.config
        rows, tokens = token_ids.shape
        flat = rows * tokens
        hyper_flat = self.embed_tokens(token_ids.reshape(flat)).repeat(1, config.hc_count)
        cos, sin = self.rotary(positions, hyper_flat.dtype)
        ple_out: tuple[Tensor, Tensor] | None = None
        recurrent_out: list[Tensor] = []
        convolution_out: list[Tensor] = []
        pending: tuple[Tensor, Tensor] | None = None
        heads = config.linear_num_value_heads
        key_heads = config.linear_num_key_heads
        key_dim_tot = config.linear_key_dim
        val_dim_tot = config.linear_value_dim
        for layer in self.layers:
            if layer.ple is not None:
                if pending is not None:
                    hyper_flat = apply_pending(hyper_flat, pending, config.hc_count)
                    pending = None
                added, ctx_out, conv_out = layer.ple(
                    hyper_flat.view(rows, tokens, -1),
                    token_ids,
                    ple_context,
                    ple_conv_zero,
                    packing=None,
                )
                hyper_flat = hyper_flat + added.reshape(flat, -1)
                ple_out = (ctx_out, conv_out)
            hyper_flat, mixed, logits = layer.attn_hyper_connection.decode(hyper_flat, pending)
            if layer.layer_type == "linear_attention":
                la = layer.linear_attn
                assert la.in_proj_weight is not None
                mixed_bt = mixed.view(rows, tokens, -1)
                qkv, gate, a_raw, b_raw = F.linear(mixed_bt, la.in_proj_weight).split(
                    (la.conv_dim, val_dim_tot, heads, heads), dim=-1
                )
                mixed_conv, tail = packed_causal_conv1d(
                    qkv.reshape(1, flat, -1), gdn_conv_zero, la.conv1d, packing, apply_silu=True
                )
                q, k, v = torch.split(
                    mixed_conv.view(rows, tokens, -1),
                    [key_dim_tot, key_dim_tot, val_dim_tot],
                    dim=-1,
                )
                q = q.reshape(rows, tokens, key_heads, -1).contiguous()
                k = k.reshape(rows, tokens, key_heads, -1).contiguous()
                v = v.reshape(rows, tokens, heads, -1).contiguous()
                beta = b_raw.sigmoid().contiguous()
                decay = (-la.A_log.float().exp() * F.softplus(a_raw.float() + la.dt_bias)).contiguous()
                core, rec = chunk_gated_delta_rule(
                    q,
                    k,
                    v,
                    g=decay,
                    beta=beta,
                    initial_state=None,
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=True,
                    cu_seqlens=None,
                )
                output = la._output(core, mixed_bt, gate.contiguous())
                recurrent_out.append(rec.float())
                convolution_out.append(tail)
            else:
                output = layer.self_attn(
                    mixed.view(rows, tokens, -1), positions, cos, sin, cache, attention
                )
            assert logits is not None
            pending = (output.reshape(flat, -1).contiguous(), logits)
            hyper_flat, mixed, logits = layer.mlp_hyper_connection.decode(hyper_flat, pending)
            assert logits is not None
            pending = (layer.mlp(mixed[:, None]).reshape(flat, -1).contiguous(), logits)
        multi_flat, hidden_flat, _ = self.hyper_connection_mixer.decode(hyper_flat, pending)
        assert ple_out is not None
        return (
            hidden_flat.view(rows, tokens, -1),
            torch.stack(recurrent_out, dim=1),
            torch.stack(convolution_out, dim=1),
            ple_out,
            multi_flat.view(rows, tokens, -1),
        )

    def verify(
        self,
        token_ids: Tensor,
        positions: Tensor,
        cache,
        attention,
        recurrent_pool,
    ) -> tuple[Tensor, Tensor, Tensor, tuple[Tensor, Tensor]]:
        """Speculative verification: T tokens per row ([B, T] ids and positions).

        ``_decode``'s kernels on B * T rows (fused hyper-connections, MoE, QSA with
        one query per verified token), the GDN recurrence through the pool's pending
        buffer, and no per-row state written besides the GDN state after token one:
        the caller commits the accepted prefix. Returns the final hidden [B, T, H],
        the multi stream [B, T, hc*H], the GDN convolution windows [B, L, C, 3 + T]
        and the PLE (token history [B, 2 + T], convolution window [B, hc*H, 9 + T]).
        """
        config = self.config
        rows, tokens = token_ids.shape
        flat = rows * tokens
        hyper = self.embed_tokens(token_ids.reshape(flat)).repeat(1, config.hc_count)
        cos, sin = self.rotary(positions, hyper.dtype)
        read = cache.state_slots((positions[:, 0] - 1).clamp_min(0))
        convolution = cache.convolution_states[read]
        pending: tuple[Tensor, Tensor] | None = None
        ple_state: tuple[Tensor, Tensor] | None = None
        windows = []
        linear_index = 0
        for layer in self.layers:
            if layer.ple is not None:
                if pending is not None:
                    hyper = apply_pending(hyper, pending, config.hc_count)
                    pending = None
                added, history, window = layer.ple.verify(
                    hyper.view(rows, tokens, -1),
                    token_ids,
                    cache.ngram_context[read],
                    cache.ple_conv_states[read][:, 0],
                )
                hyper = hyper + added.reshape(flat, -1)
                ple_state = (history, window)
            hyper, mixed, logits = layer.attn_hyper_connection.decode(hyper, pending)
            if layer.layer_type == "linear_attention":
                output, window = layer.linear_attn.verify(
                    mixed.view(rows, tokens, -1),
                    convolution[:, linear_index],
                    (recurrent_pool, linear_index),
                )
                windows.append(window)
                linear_index += 1
            else:
                output = layer.self_attn(
                    mixed.view(rows, tokens, -1), positions, cos, sin, cache, attention
                )
            assert logits is not None
            pending = (output.reshape(flat, -1), logits)
            hyper, mixed, logits = layer.mlp_hyper_connection.decode(hyper, pending)
            assert logits is not None
            pending = (layer.mlp(mixed[:, None]).reshape(flat, -1), logits)
        multi, hidden, _ = self.hyper_connection_mixer.decode(hyper, pending)
        if ple_state is None:
            raise RuntimeError("Qwen4 verification needs the PLE layer's state")
        return (
            hidden.view(rows, tokens, -1),
            multi.view(rows, tokens, -1),
            torch.stack(windows, dim=1),
            ple_state,
        )

    def _decode(self, token_ids: Tensor, positions: Tensor, cache, attention, recurrent_pool) -> Tensor:
        """One token per row; every state is read from and written to the arena.

        Same math as the prompt path, with each hyper-connection fused
        (``Qwen4GatedResidual.decode``): a block's gated residual add is carried as
        ``pending`` and applied by the next hyper-connection's norm kernel.
        Returns the final hidden state [rows, 1, hidden].
        """
        config = self.config
        rows, tokens = token_ids.shape
        if tokens != 1:
            raise ValueError("Qwen4 decode takes one token per row")
        hyper = self.embed_tokens(token_ids[:, 0]).repeat(1, config.hc_count)
        cos, sin = self.rotary(positions, hyper.dtype)
        read = cache.state_slots((positions[:, 0] - 1).clamp_min(0))
        write = cache.state_slots(positions[:, 0])
        pending: tuple[Tensor, Tensor] | None = None
        linear_index = 0
        for layer in self.layers:
            if layer.ple is not None:
                if pending is not None:
                    hyper = apply_pending(hyper, pending, config.hc_count)
                    pending = None
                context = cache.ngram_context[read]
                conv_state = cache.ple_conv_states[read][:, 0]
                added, context, conv_state = layer.ple(
                    hyper[:, None], token_ids, context, conv_state
                )
                hyper = hyper + added[:, 0]
                cache.ngram_context[write] = context
                cache.ple_conv_states[write] = conv_state[:, None]
            hyper, mixed, logits = layer.attn_hyper_connection.decode(hyper, pending)
            if layer.layer_type == "linear_attention":
                output, _, _ = layer.linear_attn(
                    mixed[:, None], None, None, (recurrent_pool, linear_index)
                )
                linear_index += 1
            else:
                output = layer.self_attn(mixed[:, None], positions, cos, sin, cache, attention)
            assert logits is not None
            pending = (output.reshape(rows, -1), logits)
            hyper, mixed, logits = layer.mlp_hyper_connection.decode(hyper, pending)
            assert logits is not None
            pending = (layer.mlp(mixed[:, None]).reshape(rows, -1), logits)
        _, hidden, _ = self.hyper_connection_mixer.decode(hyper, pending)
        return hidden[:, None]


class Qwen4MTP(nn.Module):
    """The checkpoint's multi-token predictor (``mtp.*``), as the speculative drafter.

    Reference: vLLM ``Qwen4ExpMultiTokenPredictor`` (residual_linear_shared fusion).
    ``fc_embedding(norm(embedding))`` is added to every stream of
    ``fc_hidden(norm(multi))`` (the norm over the whole hc*H width, ``fc_hidden``
    shared by the streams), then one QSA full-attention decoder layer with MoE and
    hyper-connections (no PLE), then the final mixer. Returns the mixed hidden
    [B, T, H] for the shared LM head and the pre-mixer multi stream [B, T, hc*H]
    that seeds the next draft step. Its KV lives in cache full layer ``cache_layer``.
    """

    def __init__(self, config: Qwen4Config, cache_layer: int) -> None:
        super().__init__()
        hidden, width, eps = config.hidden_size, config.hc_hidden_size, config.rms_norm_eps
        self.config = config
        self.fc_embedding = nn.Linear(hidden, hidden, bias=False)
        self.fc_hidden = nn.Linear(hidden, hidden, bias=False)
        self.pre_fc_norm_embedding = Qwen4RMSNorm(hidden, eps)
        self.pre_fc_norm_hidden = Qwen4RMSNorm(width, eps)
        self.layers = nn.ModuleList(
            [Qwen4DecoderLayer(config, 0, cache_layer, None, layer_type="full_attention")]
        )
        self.hyper_connection_mixer = Qwen4GatedResidual(config, use_combine=False)

    def fuse_hyper_projections(self) -> None:
        for module in self.modules():
            if isinstance(module, (Qwen4GatedResidual, Qwen4Attention)):
                module.fuse_projections()

    def share_decode_counters(self, target: Qwen4TextModel) -> None:
        """Use the target's fused-MoE-decode and HC down-projection counters (after its ``materialize_buffers``):
        the drafter's MoE runs on the same stream between target blocks, and every
        call leaves the counters zero."""
        counters = target.layers[0].mlp.decode_counters
        for layer in self.layers:
            layer.mlp.decode_counters = counters
        hyper_counters = target.hyper_connection_mixer.decode_counters
        for module in self.modules():
            if isinstance(module, Qwen4GatedResidual):
                module.decode_counters = hyper_counters

    def forward(
        self,
        embeddings: Tensor,
        multi: Tensor,
        positions: Tensor,
        cos: Tensor,
        sin: Tensor,
        cache,
        attention,
    ) -> tuple[Tensor, Tensor]:
        """embeddings [B, T, H] of the next tokens; multi [B, T, hc*H] at ``positions`` [B, T]."""
        config = self.config
        rows, tokens = positions.shape
        flat = rows * tokens
        streams = (config.hc_count, config.hidden_size)
        embedded = self.fc_embedding(self.pre_fc_norm_embedding(embeddings))
        branches = self.fc_hidden(self.pre_fc_norm_hidden(multi).unflatten(-1, streams))
        hyper = (embedded.unsqueeze(-2) + branches).reshape(flat, -1)
        layer = self.layers[0]
        hyper, mixed, logits = layer.attn_hyper_connection.decode(hyper, None)
        output = layer.self_attn(
            mixed.view(rows, tokens, -1), positions, cos, sin, cache, attention
        )
        assert logits is not None
        pending = (output.reshape(flat, -1), logits)
        hyper, mixed, logits = layer.mlp_hyper_connection.decode(hyper, pending)
        assert logits is not None
        pending = (layer.mlp(mixed[:, None]).reshape(flat, -1), logits)
        multi_out, hidden, _ = self.hyper_connection_mixer.decode(hyper, pending)
        return hidden.view(rows, tokens, -1), multi_out.view(rows, tokens, -1)


class _Backbone(nn.Module):
    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.language_model = Qwen4TextModel(config)


class Qwen4ForCausalLM(nn.Module):
    def __init__(self, config: Qwen4Config, *, include_mtp: bool = False) -> None:
        super().__init__()
        self.config = config
        self.model = _Backbone(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        # Checkpoint keys ``mtp.*`` land here; its KV is the cache's last full layer.
        self.mtp = Qwen4MTP(config, config.full_layer_count) if include_mtp else None

    @property
    def language_model(self) -> Qwen4TextModel:
        return self.model.language_model

    def logits(self, hidden: Tensor) -> Tensor:
        return self.lm_head(hidden)


__all__ = [
    "Qwen4ForCausalLM",
    "Qwen4MTP",
    "Qwen4TextModel",
    "layer_multipliers",
    "ngram_head_sizes",
    "ngram_token_shifts",
]

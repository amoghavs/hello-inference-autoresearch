"""Qwen4 (qwen4_moe) CUDA runner: hyper-connections, PLE, GDN, QSA, FP8 MoE.

Reuses Qwen3.5's runner plumbing (plan validation, sampling, graph replay and
device continuations) with Qwen4's own model, cache atom and attention. No vision.
KV cache is BF16; weights keep the checkpoint's numerics.

A prompt step reads every row in one forward over the packed tokens (``packing``:
varlen GDN scan, per-row conv/n-gram state, per-token page tables) instead of one
forward per row.

Speculative decoding (``speculative_draft_tokens`` = k > 0) drafts with the
checkpoint's own MTP head as a chain. Draft j (j = 0..k-1) is sampled at the same
sampling offset as the target's column j (the offset of its absolute position), so
exact-match verification couples the two draws: every emitted token is the target's
own sample at its position (lossless; the same tokens as ``draft_tokens=0`` given
the same logits). One CUDA graph runs the whole step: k draft samples (k - 1 chained
MTP passes), one T = k + 1 token target verify (GDN through the deferred-commit
kernels, QSA one query per verified token), the acceptance, the commit of the
accepted prefix's state, and one MTP pass over the verified block that rewrites the
drafter's KV with the target's streams and seeds the next step. The host reads the
committed count through the device continuation, one step behind.

Draft length per load: a decode batch drafts only while it has at most
``speculative_max_batch`` rows and every row has drafted since its prompt began at
position 0 (its drafter KV, stored streams and seed are complete). Any other decode
batch takes the ordinary one-token graphs, and its rows never draft again; a prompt
whose first step starts past position 0 (a prefix-cache hit) never drafts. So the
drafter never reads a KV entry it did not write. Larger batches verify k + 1 rows
per sequence through MoE and attention that are not faster per row.

Attention: every prompt query that keeps every block (position <=
``(budget/4 + 1) * 4 - 2``) joins one ragged FlashInfer dense causal paged prefill
over the rows' heads. Every other query (all decode steps, prompt tails past the
limit) takes the QSA sparse path, which is the same code eagerly and inside CUDA
graphs; a prompt forward plans its QSA queries once from host positions.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from resin import BatchPhase, RunnerConfig
from resin.backend.capacity import plan_cache_capacity
from resin.backend.cuda.completion import CudaContinuation, DeviceAcceptance
from resin.backend.cuda.graphs import (
    CudaGraphMode,
    CudaGraphStep,
    GraphShape,
    resolve_decode_graph_shapes,
)
from resin.backend.cuda.metrics import observe_execution
from resin.backend.cuda.runner import (
    CudaRunner,
    capture_sampling_inputs,
    forward_paged,
    graph_sample,
    pad_sampling_inputs,
)
from resin.backend.cuda.scoring import format_output, prompt_scores, score_completion
from resin.backend.cuda.slab import graph_scratch_parent_count
from resin.backend.cuda.staging import TensorStager
from resin.backend.cuda.state import execute_state
from resin.backend.speculative import SpeculativeStats
from resin_models_cuda.qwen3_5.attention import PagedAttentionRuntime
from resin_models_cuda.qwen3_5.cuda import Qwen3_5CudaRunner, _Completion, _Feedback
from resin_models_cuda.qwen4.attention import (
    QsaGeometry,
    QsaPromptPart,
    QsaPromptRun,
    QsaSparseRun,
    eager_decode_wrapper,
    graph_buffers,
    sigmoid_gate,
)
from resin_models_cuda.qwen4.cache import (
    PAGE_TOKENS,
    STATE_GROUP,
    TARGET_GROUP,
    Qwen4CacheArena,
    Qwen4CacheGeometry,
    Qwen4DeviceCache,
    packed_cache,
    select_rows,
)
from resin_models_cuda.qwen4.checkpoint import (
    DEFAULT_MODEL,
    load_model,
    ple_cpu_offload,
    resolve_model_path,
)
from resin_models_cuda.qwen4.indexing import dense_head_length, state_after
from resin_models_cuda.qwen4.packing import PackedRows, draft_prefill_plan
from resin_models_cuda.qwen4.pdl import decode_pdl
from resin_models_cuda.qwen4.qsa_decode import decode_mode as qsa_decode_mode
from resin_models_cuda.qwen4.qsa_decode import split_max_rows as qsa_split_max_rows

if TYPE_CHECKING:
    from resin import BatchPlan, ForwardOutput

_LOG = logging.getLogger(__name__)
_CACHE_WORKSPACE_BYTES = 512 * 1024**2
_ACTIVATION_RESERVE_BYTES = 12 * 1024**3
_PLE_OFFLOAD_ACTIVATION_RESERVE_BYTES = 6 * 1024**3
_QSA_WORKSPACE_BYTES = 128 * 1024**2
_QSA_SPLIT_GRAPH_WORKSPACE_BYTES = 8 * 1024**2
_DENSE_GRAPH_WIDTH = 2048
_COMPACT_GRAPH_WIDTH = 2560
_SHORT_GRAPH_WIDTH = 4096
_SHORT_PREFILL_TOKENS = 16
_SHORT_PREFILL_BATCHES = (1, 2, 4, 8, 16)
_CHUNK_PREFILL_TOKENS = 2048
_CHUNK_PREFILL_BATCHES = (1, 2, 3, 4)
SPEC_MAX_BATCH_ENV = "RESIN_QWEN4_SPEC_MAX_BATCH"


class _SubGroupPlan:
    def __init__(self, group, indices: list[int]) -> None:
        self._group = group
        self._indices = indices
        self.block_table_start_indices = np.asarray(
            [group.block_table_start_indices[i] for i in indices], dtype=np.uint32
        )

    def block_slabs(self, row: int):
        return self._group.block_slabs(self._indices[row])

    def block_slots(self, row: int):
        return self._group.block_slots(self._indices[row])


class _SubCachePlan:
    def __init__(self, cache_plan, indices: list[int]) -> None:
        self.rows = len(indices)
        self.groups = tuple(_SubGroupPlan(g, indices) for g in cache_plan.groups)


def _subset_sampling_inputs(
    sampler, plan: BatchPlan, vocab_size: int, indices: list[int], padding: int
) -> dict[str, tuple]:
    all_inputs = sampler.host_inputs(plan, vocab_size)
    defaults = (1.0, 1.0, vocab_size, 0, 0, False)
    return {
        name: tuple(values[i] for i in indices) + ((default,) * padding)
        for (name, values), default in zip(all_inputs.items(), defaults, strict=True)
    }


def speculative_max_batch_from_env(draft_tokens: int) -> int | None:
    """The largest decode batch that drafts (``RESIN_QWEN4_SPEC_MAX_BATCH``).

    Required (a positive integer) when ``draft_tokens`` > 0 and refused otherwise:
    there is no silent default for which loads speculate."""
    text = os.environ.get(SPEC_MAX_BATCH_ENV)
    if not draft_tokens:
        if text is not None:
            raise ValueError(f"{SPEC_MAX_BATCH_ENV} is set but draft_tokens is 0")
        return None
    if text is None:
        raise ValueError(f"draft_tokens={draft_tokens} needs {SPEC_MAX_BATCH_ENV}")
    try:
        value = int(text)
    except ValueError:
        raise ValueError(f"{SPEC_MAX_BATCH_ENV}={text!r} is not an integer") from None
    if value <= 0:
        raise ValueError(f"{SPEC_MAX_BATCH_ENV}={text!r} must be positive")
    return value


@dataclass(slots=True)
class _DraftStep:
    drafts: torch.Tensor  # [B, k]
    targets: torch.Tensor  # [B, k + 1]
    logits: torch.Tensor  # [B, k + 1, V]
    acceptance: DeviceAcceptance
    next_seed: torch.Tensor  # [B, H + hc * H]: MTP mixed hidden, then multi stream


def _no_prefill_graph(shape: GraphShape):
    raise RuntimeError(f"Qwen4 captures no prompt CUDA graphs (asked for shape {shape})")


class _DenseCausalAttention:
    """Dense causal SDPA attention for CUDA-graphed ctx=0 prefill chunks (T <= dense_limit + 1)."""

    dense_sdpa = True

    def __init__(self, softmax_scale: float) -> None:
        self.softmax_scale = softmax_scale
        self._kv_write_cache: dict[
            tuple[int, tuple[int, ...]], tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}

    def kv_write_addrs(
        self, cache, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (positions.data_ptr(), tuple(positions.shape))
        cached = self._kv_write_cache.get(key)
        if cached is None:
            base_pages, offsets = cache.page_locations(0, 0, cache.geometry.block_units, positions)
            base_index_rows = cache.index_key_rows(0, positions)
            cached = (
                base_pages.reshape(-1).contiguous(),
                offsets.reshape(-1).contiguous(),
                base_index_rows.reshape(-1).contiguous(),
            )
            self._kv_write_cache[key] = cached
        return cached

    def run_dense_sdpa(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, gate: torch.Tensor
    ) -> torch.Tensor:
        out = torch.nn.functional.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            is_causal=True,
            scale=self.softmax_scale,
            enable_gqa=True,
        ).transpose(1, 2)
        return sigmoid_gate(out, gate)


class _Attention:
    """What a Qwen4 attention layer calls for QSA: one sparse run and its block rotary."""

    def __init__(
        self,
        *,
        sparse: QsaSparseRun,
        rotary,
        split: bool,
        split_rows: int | None,
        pdl: bool,
        write_mask: torch.Tensor | None = None,
    ):
        self.sparse, self.rotary = sparse, rotary
        self.split, self.split_rows, self.pdl = split, split_rows, pdl
        self.is_dense_qsa = sparse.is_dense_qsa
        self.write_mask = write_mask
        self._kv_write_cache: dict[tuple[int, tuple[int, ...]], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def kv_write_addrs(
        self, cache, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (positions.data_ptr(), tuple(positions.shape))
        cached = self._kv_write_cache.get(key)
        if cached is None:
            base_pages, offsets = cache.page_locations(0, 0, cache.geometry.block_units, positions)
            base_index_rows = cache.index_key_rows(0, positions)
            flat_pages = base_pages.reshape(-1).contiguous()
            if self.write_mask is not None:
                flat_pages = torch.where(self.write_mask, flat_pages, -1)
            cached = (
                flat_pages,
                offsets.reshape(-1).contiguous(),
                base_index_rows.reshape(-1).contiguous(),
            )
            self._kv_write_cache[key] = cached
        return cached

    def run_gated(self, layer, query, gate, index_query, norm_weight, eps):
        """``attention(query) * sigmoid(gate)`` as [B, T, H * D]: the split-KV kernels
        (RESIN_QWEN4_QSA_DECODE=split, up to RESIN_QWEN4_QSA_SPLIT_MAX_ROWS query rows) or
        FlashInfer then the PyTorch gate."""
        batch, tokens, heads, dim = query.shape
        if not self.split or (self.split_rows is not None and batch * tokens > self.split_rows):
            return sigmoid_gate(self.run(layer, query, index_query, norm_weight, eps), gate)
        flat_index_query = (
            None
            if index_query is None
            else index_query.reshape(batch * tokens, *index_query.shape[2:])
        )
        output = self.sparse.decode_gated(
            layer,
            query.reshape(batch * tokens, heads, dim),
            gate.reshape(batch * tokens, heads, dim),
            flat_index_query,
            norm_weight,
            eps,
            *self.rotary,
            pdl=self.pdl,
        )
        return output.view(batch, tokens, heads * dim)

    def run(self, layer, query, index_query, norm_weight, eps):
        batch, tokens, heads, dim = query.shape
        cos, sin = self.rotary
        flat_index_query = (
            None
            if index_query is None
            else index_query.reshape(batch * tokens, *index_query.shape[2:])
        )
        output = self.sparse.run(
            layer,
            query.reshape(batch * tokens, heads, dim),
            flat_index_query,
            norm_weight,
            eps,
            cos,
            sin,
        )
        return output.view(batch, tokens, heads, dim)


class _PackedAttention:
    """Attention of one packed prompt forward ([1, T] queries over many rows).

    ``dense`` is one ragged FlashInfer prefill over every row's dense head
    (``dense_tokens``, or None when every token is dense); ``sparse`` is
    (token indices, ``QsaPromptRun``) over every remaining query, or None.
    """

    def __init__(self, dense, dense_tokens: torch.Tensor | None, sparse) -> None:
        if dense is None and sparse is None:
            raise ValueError("packed attention has no rows")
        if dense is None and dense_tokens is not None:
            raise ValueError("dense token indices without a dense plan")
        self.dense, self.dense_tokens, self.sparse = dense, dense_tokens, sparse
        self._kv_write_cache: dict[tuple[int, tuple[int, ...]], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def kv_write_addrs(
        self, cache, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (positions.data_ptr(), tuple(positions.shape))
        cached = self._kv_write_cache.get(key)
        if cached is None:
            base_pages, offsets = cache.page_locations(0, 0, cache.geometry.block_units, positions)
            base_index_rows = cache.index_key_rows(0, positions)
            cached = (
                base_pages.reshape(-1).contiguous(),
                offsets.reshape(-1).contiguous(),
                base_index_rows.reshape(-1).contiguous(),
            )
            self._kv_write_cache[key] = cached
        return cached

    def run_gated(self, layer, query, gate, index_query, norm_weight, eps):
        return sigmoid_gate(self.run(layer, query, index_query, norm_weight, eps), gate)

    def run(self, layer, query, index_query, norm_weight, eps):
        if self.dense is not None and self.dense_tokens is None and self.sparse is None:
            return self.dense.run(query, layer)
        output = torch.empty_like(query[0])
        if self.dense is not None:
            selected = query[0].index_select(0, self.dense_tokens)[None]
            output.index_copy_(0, self.dense_tokens, self.dense.run(selected, layer)[0])
        if self.sparse is not None:
            tokens, sparse = self.sparse
            part = sparse.run(
                layer,
                query[0].index_select(0, tokens),
                index_query[0].index_select(0, tokens),
                norm_weight,
                eps,
            )
            output.index_copy_(0, tokens, part)
        return output[None]


class Qwen4CudaRunner(Qwen3_5CudaRunner):
    """Qwen4-35B-A3B text runner (single GPU)."""

    page_size = PAGE_TOKENS

    def __init__(
        self,
        model: str | Path = DEFAULT_MODEL,
        *,
        revision: str | None = None,
        max_seq_len: int | None = None,
        max_batch_size: int = 16,
        prefill_chunk_size: int = 8192,
        speculative_draft_tokens: int = 0,
        speculative_max_batch: int | None = None,
        device: str | torch.device,
        gpu_memory_utilization: float = 0.85,
        cache_slab_capacity: int | None = None,
        cuda_graph_prefill: str = "disabled",
        cuda_graph_decode: str = "full",
        cuda_graph_decode_shapes: object | None = None,
    ) -> None:
        if type(max_batch_size) is not int or max_batch_size <= 0:
            raise ValueError("max_batch_size must be a positive integer")
        if type(prefill_chunk_size) is not int or prefill_chunk_size <= 0:
            raise ValueError("prefill_chunk_size must be a positive integer")
        if not 0.0 < gpu_memory_utilization < 1.0:
            raise ValueError("gpu_memory_utilization must be between zero and one")
        if cuda_graph_prefill != "disabled":
            raise ValueError("Qwen4 runs prompt chunks eagerly (cuda_graph_prefill='disabled')")
        if type(speculative_draft_tokens) is not int or speculative_draft_tokens < 0:
            raise ValueError("speculative_draft_tokens must be a non-negative integer")
        drafting = speculative_draft_tokens > 0
        if drafting != (speculative_max_batch is not None):
            raise ValueError("speculative_max_batch is required exactly when drafting")
        if drafting and (
            type(speculative_max_batch) is not int
            or not 0 < speculative_max_batch <= max_batch_size
        ):
            raise ValueError("speculative_max_batch must be in [1, max_batch_size]")
        CudaRunner.__init__(
            self,
            device=device,
            label="Qwen4",
            kv_cache_dtype="bfloat16",
            cuda_graph_prefill=cuda_graph_prefill,
            cuda_graph_decode=cuda_graph_decode,
        )
        torch.cuda.set_device(self.device)
        if torch.cuda.get_device_capability(self.device)[0] < 9:
            raise RuntimeError("Qwen4CudaRunner requires Hopper or newer CUDA")
        self.parallel_groups = None
        self.prefill_chunk_size = prefill_chunk_size
        self.model_path = resolve_model_path(model, revision)
        self._ple_cpu_offload = ple_cpu_offload()
        self._model, self.config, self.raw_config = load_model(
            self.model_path, device=self.device, include_mtp=drafting
        )
        self._configure_parallel_graphs(self._model, None)
        config = self.config
        self.attention_config = config
        self.speculative_draft_tokens = speculative_draft_tokens
        self.speculative_max_batch = speculative_max_batch
        # Per-sequence drafter seed: MTP mixed hidden [H] then multi stream [hc * H].
        self._seed_width = config.hidden_size + config.hc_hidden_size
        # Sequences whose drafter KV and stored target streams cover every position
        # so far: their first prompt step started at position 0 and every step since
        # drafted. A sequence that takes a step without the drafter (an ordinary
        # decode step, a prompt step without the drafter pass) or whose first prompt
        # step starts past position 0 (a prefix-cache hit on pages the drafter may
        # never have written) is not in it, and never drafts.
        self._drafting: set[int] = set()
        self.fp8_weights = None
        self.weight_quantization = "checkpoint-fp8-routed-experts"
        self.nvfp4_backend = None
        selected = config.max_position_embeddings if max_seq_len is None else max_seq_len
        if type(selected) is not int or selected <= 0:
            raise ValueError("max_seq_len must be a positive integer")
        if selected > config.max_position_embeddings:
            raise ValueError("max_seq_len exceeds the checkpoint context length")
        self.max_seq_len = selected
        self.max_batch_size = max_batch_size
        self.vocab_size = config.vocab_size
        self.eos_token_id = config.eos_token_id
        self._speculation = SpeculativeStats(speculative_draft_tokens)
        self._media_features = {}
        self._drafts, self._draft_hidden = {}, {}
        # GDN deferred-commit buffer of the verify block (drafting batches only).
        self._pending = (
            torch.empty(
                (
                    config.linear_layer_count,
                    speculative_max_batch,
                    speculative_draft_tokens,
                    config.linear_num_value_heads,
                    config.linear_key_head_dim + config.linear_value_head_dim + 2,
                ),
                dtype=torch.float32,
                device=self.device,
            )
            if drafting
            else None
        )
        # GDN deferred-commit buffer for short-prefill CUDA graphs (rows <= 4, T <= 16).
        self._short_prefill_pending = (
            torch.empty(
                (
                    config.linear_layer_count,
                    min(max_batch_size, max(_SHORT_PREFILL_BATCHES)),
                    _SHORT_PREFILL_TOKENS - 1,
                    config.linear_num_value_heads,
                    config.linear_key_head_dim + config.linear_value_head_dim + 2,
                ),
                dtype=torch.float32,
                device=self.device,
            )
            if self.cuda_graph_decode != "disabled"
            else None
        )
        self._verify_offsets = torch.arange(speculative_draft_tokens + 1, device=self.device)
        self._graph_device_caches: dict[GraphShape, Qwen4DeviceCache] = {}
        self._graph_attention = {}
        # Per-shape graph outputs, ordinary decode ("decode") and drafting steps
        # ("speculative") apart: both modes can hold the same shape.
        self._graph_acceptance: dict[GraphShape, DeviceAcceptance] = {}
        self._graph_logits: dict[GraphShape, torch.Tensor] = {}
        self._graph_next_hidden = {}
        self._feedback_graph_inputs = {}
        self._spec_acceptance: dict[GraphShape, DeviceAcceptance] = {}
        self._spec_logits: dict[GraphShape, torch.Tensor] = {}
        self._spec_next_seed: dict[GraphShape, torch.Tensor] = {}
        self._spec_feedback_inputs: dict[GraphShape, dict[str, object]] = {}
        self._short_prefill_logits: dict[GraphShape, torch.Tensor] = {}
        self._short_prefill_next_seed: dict[GraphShape, torch.Tensor] = {}
        self._chunk_prefill_logits: dict[GraphShape, torch.Tensor] = {}
        self._chunk_prefill_next_seed: dict[GraphShape, torch.Tensor] = {}
        self._graph_rotary = {}
        self._continuation = CudaContinuation()
        # Interior state checkpoints materialized directly during prefill waves.
        self._materialized_state_slots: set[tuple[int, int]] | None = None
        self._prefill_timing_left = 12 if os.environ.get("RESIN_QWEN4_PREFILL_TIMING") == "1" else 0
        self._short_prefill_timing_left = 6 if os.environ.get("RESIN_QWEN4_PREFILL_TIMING") == "1" else 0
        self._chunk_prefill_timing_left = 6 if os.environ.get("RESIN_QWEN4_PREFILL_TIMING") == "1" else 0

        self.cache_geometry = Qwen4CacheGeometry.from_config(config, include_mtp=drafting)
        torch.cuda.synchronize(self.device)
        free_memory, total_memory = torch.cuda.mem_get_info(self.device)
        reserved = 1 + graph_scratch_parent_count(self.cache_geometry.packings, max_batch_size)
        activation_reserve = (
            _PLE_OFFLOAD_ACTIVATION_RESERVE_BYTES
            if self._ple_cpu_offload
            else _ACTIVATION_RESERVE_BYTES
        )
        capacity = plan_cache_capacity(
            total_memory,
            free_memory,
            gpu_memory_utilization,
            self.cache_geometry.slab_bytes,
            reserved_parent_count=reserved,
            overhead_bytes=_CACHE_WORKSPACE_BYTES + activation_reserve,
        )
        slab_capacity = capacity.parent_capacity
        if cache_slab_capacity is not None:
            slab_capacity = min(slab_capacity, cache_slab_capacity)
        self.cache_capacity_plan = replace(
            capacity,
            parent_capacity=slab_capacity,
            allocation_bytes=(slab_capacity + capacity.reserved_parent_count)
            * capacity.bytes_per_parent,
        )
        self.cache_layout = self.cache_geometry.layout(slab_capacity)
        self._cache = Qwen4CacheArena(
            self.device, self.cache_layout, self.cache_geometry, max_batch_size=max_batch_size
        )
        self._configure_cache_binding(self._cache.binding)
        self.softmax_scale = config.head_dim**-0.5
        self._attention = PagedAttentionRuntime(
            self.device,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            workspace_bytes=_CACHE_WORKSPACE_BYTES,
        )
        block = config.indexer_compress_ratio
        self.qsa = QsaGeometry(
            block=block,
            top_blocks=config.indexer_budget // block,
            index_dim=config.indexer_head_dim,
            softmax_scale=self.softmax_scale,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            # A KV unit is 128 tokens of keys then 128 of values: 64 strides of
            # one 4-token page (kv_page_views); keys and values share indices.
            pages_per_unit=self.cache_geometry.unit_elements
            // (block * config.num_key_value_heads * config.head_dim),
        )
        if self.qsa.pages_per_unit != 2 * PAGE_TOKENS // block:
            raise ValueError("Qwen4 KV unit is not keys-then-values of 128 tokens")
        self._qsa_workspace = torch.empty(
            _QSA_WORKSPACE_BYTES, dtype=torch.uint8, device=self.device
        )
        self._qsa_eager = eager_decode_wrapper(self._qsa_workspace)
        # Decode-step QSA attention (every query is one per cache row there): FlashInfer
        # or the split-KV kernels of qsa_decode.py; prompt steps always take FlashInfer.
        self._qsa_split = qsa_decode_mode() == "split"
        self._qsa_split_rows = qsa_split_max_rows()
        self._qsa_pdl = decode_pdl()
        _LOG.info(
            "qwen4 QSA decode attention: %s (rows <= %s; PDL %s)",
            "split-KV" if self._qsa_split else "flashinfer",
            "any" if self._qsa_split_rows is None else self._qsa_split_rows,
            "on" if self._qsa_pdl else "off",
        )
        decode_graph_shapes = resolve_decode_graph_shapes(
            cuda_graph_decode_shapes,
            policy=self.cuda_graph_decode,
            width=self.max_seq_len,
            speculative=False,
            max_batch_size=max_batch_size,
        )
        if any(shape[0] > max_batch_size for shape in decode_graph_shapes):
            raise ValueError("Qwen4 CUDA graph batch capacity exceeds max_batch_size")
        if any(shape[1] > self.max_seq_len for shape in decode_graph_shapes):
            raise ValueError("Qwen4 CUDA graph sequence capacity exceeds max_seq_len")
        speculative_shapes = (
            resolve_decode_graph_shapes(
                None,
                policy=self.cuda_graph_decode,
                width=self.max_seq_len,
                speculative=True,
                max_batch_size=speculative_max_batch,
            )
            if drafting and self.cuda_graph_decode != "disabled"
            else ()
        )
        # Add dense 2048-token (QSA indexer bypass) and compact 2560/4096-token graph width
        # buckets alongside max_seq_len so contexts <= 2048 skip block scoring/top-k completely
        # and contexts <= 2.5K / <= 4K score only 640 / 1,024 blocks.
        if self.cuda_graph_decode != "disabled":
            compact_widths = tuple(
                w
                for w in (_DENSE_GRAPH_WIDTH, _COMPACT_GRAPH_WIDTH, _SHORT_GRAPH_WIDTH)
                if self.max_seq_len > w
            )
            if compact_widths:
                short_decode = tuple(
                    (batch, w)
                    for w in compact_widths
                    for batch, _ in decode_graph_shapes
                    if batch in (1, 2, 4, 8, 12, 16) or batch == max_batch_size
                )
                decode_graph_shapes = tuple(sorted(set(decode_graph_shapes) | set(short_decode)))
                if speculative_shapes:
                    short_spec = tuple(
                        (batch, w)
                        for w in compact_widths
                        for batch, _ in speculative_shapes
                    )
                    speculative_shapes = tuple(sorted(set(speculative_shapes) | set(short_spec)))
        if any(shape[1] <= speculative_draft_tokens + 1 for shape in speculative_shapes):
            raise ValueError("Qwen4 CUDA graph sequence capacity is too small to verify")
        short_prefill_shapes: tuple[GraphShape, ...] = ()
        chunk_prefill_shapes: tuple[GraphShape, ...] = ()
        if self.cuda_graph_decode != "disabled":
            sp_batches = tuple(b for b in _SHORT_PREFILL_BATCHES if b <= max_batch_size)
            sp_width = min(self.max_seq_len, _COMPACT_GRAPH_WIDTH)
            sp_set = {(b, sp_width) for b in sp_batches}
            if self.max_seq_len >= _DENSE_GRAPH_WIDTH and sp_width > _DENSE_GRAPH_WIDTH:
                sp_set.update((b, _DENSE_GRAPH_WIDTH) for b in sp_batches)
            if self.max_seq_len > _SHORT_GRAPH_WIDTH and 1 in sp_batches:
                sp_set.add((1, _SHORT_GRAPH_WIDTH))
            short_prefill_shapes = tuple(sorted(sp_set))
            if (
                self.max_seq_len >= _CHUNK_PREFILL_TOKENS
                and self.prefill_chunk_size >= _CHUNK_PREFILL_TOKENS
                and _CHUNK_PREFILL_TOKENS <= self.qsa.dense_limit() + 1
            ):
                chunk_prefill_shapes = tuple(
                    (b, _CHUNK_PREFILL_TOKENS)
                    for b in _CHUNK_PREFILL_BATCHES
                    if b <= max_batch_size and b * _CHUNK_PREFILL_TOKENS <= self.prefill_chunk_size
                )
        self._configure_cuda_graphs(
            {
                "decode": CudaGraphMode(
                    decode_graph_shapes,
                    self._new_decode_graph_step,
                    self._decode_graph_capture_inputs,
                ),
                "speculative": CudaGraphMode(
                    speculative_shapes,
                    self._new_speculative_graph_step,
                    self._speculative_graph_capture_inputs,
                ),
                "prefill_short": CudaGraphMode(
                    short_prefill_shapes,
                    self._new_short_prefill_graph_step,
                    self._short_prefill_graph_capture_inputs,
                ),
                "prefill_chunk": CudaGraphMode(
                    chunk_prefill_shapes,
                    self._new_chunk_prefill_graph_step,
                    self._chunk_prefill_graph_capture_inputs,
                ),
                # Other prompt chunks run eagerly, and CudaRunner._check_cuda_graphs looks
                # up the "prefill" mode before every prompt step; it has no shapes,
                # so nothing is captured or replayed (Qwen3.5 with prompt graphs
                # disabled ends up with the same empty mode).
                "prefill": CudaGraphMode((), _no_prefill_graph, _no_prefill_graph),
            }
        )
        self.runner_config = RunnerConfig(
            max_batch_tokens=self.prefill_chunk_size,
            prefill_chunk_size=self.prefill_chunk_size,
            continuation_prefill=True,
            max_accepted_per_step=speculative_draft_tokens + 1,
            cache_layout=self.cache_layout,
        )
        # Read-back of what this runner serves (the engine log keeps it).
        _LOG.warning(
            "Qwen4 runner: draft_tokens=%d (drafter: %s), drafting decode batches <= %s, "
            "ple_cpu_offload=%s (activation_reserve=%.1f GiB), "
            "speculative graph shapes %s, short_prefill shapes %s, chunk_prefill shapes %s",
            speculative_draft_tokens,
            "checkpoint MTP head" if drafting else "none",
            speculative_max_batch,
            self._ple_cpu_offload,
            activation_reserve / 2**30,
            speculative_shapes,
            short_prefill_shapes,
            chunk_prefill_shapes,
        )

    # ------------------------------------------------------------------ helpers
    def _block_rotary(self, num_blocks: int) -> tuple[torch.Tensor, torch.Tensor]:
        starts = torch.arange(num_blocks, device=self.device) * self.qsa.block
        return self._model.language_model.rotary(starts, torch.bfloat16)

    def _sparse(
        self,
        cache,
        positions,
        num_blocks,
        *,
        graph=None,
        rotary=None,
        queries_per_row=None,
        write_mask=None,
    ):
        run = QsaSparseRun(
            cache,
            self.qsa,
            positions,
            num_blocks,
            eager_wrapper=None if graph is not None else self._qsa_eager,
            graph=graph,
            queries_per_row=queries_per_row,
        )
        return _Attention(
            sparse=run,
            rotary=self._block_rotary(num_blocks) if rotary is None else rotary,
            split=self._qsa_split,
            split_rows=self._qsa_split_rows,
            pdl=self._qsa_pdl,
            write_mask=write_mask,
        )

    def _draft_forward(self, cache, token_ids, multi, positions, attention):
        """The MTP head on [B, T] next tokens and multi streams at ``positions``."""
        language = self._model.language_model
        embeddings = language.embed_tokens(token_ids)
        cos, sin = language.rotary(positions, embeddings.dtype)
        return self._model.mtp(embeddings, multi, positions, cos, sin, cache, attention)

    def _initial_state(self, cache: Qwen4DeviceCache, contexts: torch.Tensor):
        """Each row's saved states before its chunk ([N] contexts); fresh rows
        (context 0) start from zeros and an EOS n-gram context."""
        index = cache.state_slots((contexts - 1).clamp_min(0))
        fresh = contexts == 0
        recurrent = cache.recurrent_states[index]
        convolution = cache.convolution_states[index]
        ngram = cache.ngram_context[index]
        ple = cache.ple_conv_states[index][:, 0]
        recurrent.masked_fill_(fresh[:, None, None, None, None], 0)
        convolution.masked_fill_(fresh[:, None, None, None], 0)
        ngram.masked_fill_(fresh[:, None], self.config.eos_token_id)
        ple.masked_fill_(fresh[:, None, None], 0)
        return recurrent, convolution, (ngram, ple)

    def _store_state(self, cache, positions, recurrent, convolution, ple) -> None:
        index = cache.state_slots(positions)
        cache.recurrent_states[index] = recurrent
        cache.convolution_states[index] = convolution
        context, conv_state = ple
        cache.ngram_context[index] = context
        cache.ple_conv_states[index] = conv_state[:, None]

    def _store_state_at_slot(
        self,
        cache: Qwen4DeviceCache,
        slab: int,
        slot: int,
        recurrent: torch.Tensor,
        convolution: torch.Tensor,
        ngram: torch.Tensor,
        ple_conv: torch.Tensor,
        target_hidden: torch.Tensor | None,
    ) -> None:
        """Write one row's complete STATE atom directly into an immutable snapshot slot."""
        cache.recurrent_states[slab, slot] = recurrent
        cache.convolution_states[slab, slot] = convolution
        cache.ngram_context[slab, slot] = ngram
        cache.ple_conv_states[slab, slot, 0] = ple_conv
        if target_hidden is not None:
            cache.target_hidden_states[slab, slot] = target_hidden

    def _copy_state_checkpoints(self, storage, addresses, *, candidates, ends):
        """Confirm checkpoints materialized directly in prefill waves, and copy exact endpoints."""
        from resin.backend.cuda.state_triton import copy_state

        materialized = self._materialized_state_slots
        self._materialized_state_slots = None
        flags = copy_state(storage, addresses, candidates=candidates, ends=ends)
        if materialized:
            pairs = candidates.tolist()
            matched = [
                idx for idx, (row, prefix) in enumerate(pairs) if (int(row), int(prefix)) in materialized
            ]
            if matched:
                flags[matched] = True
        return flags

    def _qsa_part(self, cache, positions, host_positions, last) -> QsaPromptPart:
        num_blocks = (last + 1) // self.qsa.block
        run = QsaSparseRun(
            cache, self.qsa, positions, num_blocks, eager_wrapper=self._qsa_eager
        )
        return QsaPromptPart(run, tuple(host_positions), self._block_rotary(num_blocks))

    def _packed_attention(self, cache, packing: PackedRows, contexts, positions):
        """Each row's head (queries that keep every block, position <= dense limit)
        joins one ragged dense causal prefill; every later query joins one QSA run
        planned once for the forward (rows whose tail is one query share a
        decode-style selector, longer tails select per row)."""
        dense_limit = self.qsa.dense_limit()
        dense, dense_lengths, single, multi = [], [], [], []
        for row, (start, end) in enumerate(zip(packing.starts, packing.ends, strict=True)):
            head = dense_head_length(contexts[row], end - start, dense_limit)
            if head:
                dense.append(row)
                dense_lengths.append(head)
            if end - start - head == 1:
                single.append(row)
            elif end - start > head:
                multi.append((row, start + head))
        device = self.device

        def long_tensor(values):
            return torch.tensor(values, dtype=torch.long, device=device)

        prepared = dense_tokens = None
        if dense:
            lengths = tuple(dense_lengths)
            prepared = self._attention.prepare(
                cache if len(dense) == packing.count else select_rows(cache, long_tensor(dense)),
                group_index=TARGET_GROUP,
                layer_count=self.cache_geometry.block_units,
                sequence_lengths=long_tensor(
                    [contexts[row] + length for row, length in zip(dense, lengths, strict=True)]
                ),
                tokens=sum(lengths),
                softmax_scale=self.softmax_scale,
                query_lengths=lengths,
            )
            if sum(lengths) != packing.tokens:
                dense_tokens = long_tensor(
                    [
                        token
                        for row, length in zip(dense, lengths, strict=True)
                        for token in range(packing.starts[row], packing.starts[row] + length)
                    ]
                )
        parts, sparse_tokens = [], []

        def position_of(row, token):
            return contexts[row] + token - packing.starts[row]

        if single:
            tokens = [packing.ends[row] - 1 for row in single]
            host = [position_of(row, token) for row, token in zip(single, tokens, strict=True)]
            parts.append(
                self._qsa_part(
                    select_rows(cache, long_tensor(single)),
                    positions.index_select(0, long_tensor(tokens)),
                    host,
                    max(host),
                )
            )
            sparse_tokens.extend(tokens)
        for row, first in multi:
            tokens = list(range(first, packing.ends[row]))
            host = [position_of(row, token) for token in tokens]
            parts.append(
                self._qsa_part(
                    cache.row(row),
                    positions.index_select(0, long_tensor(tokens)),
                    host,
                    host[-1],
                )
            )
            sparse_tokens.extend(tokens)
        sparse = None
        if parts:
            sparse = (long_tensor(sparse_tokens), QsaPromptRun(parts, self.qsa, self._qsa_eager))
        return _PackedAttention(prepared, dense_tokens, sparse)

    # ------------------------------------------------------------------ eager
    def _prefill(self, plan, rows, cache, token_ids, positions) -> ForwardOutput:
        """Every prompt row in one forward over the packed ``[1, T]`` tokens.

        When the plan reserves interior STATE prefix-cache checkpoints (``ctx < prefix < end``),
        rows step together in packed waves stopping at each checkpoint boundary so the exact
        coupled GDN + Conv1d + PLE + target-stream state is written into the immutable snapshot
        slot before advancing.
        """
        self._materialized_state_slots = None
        packing = PackedRows(rows, self.device)
        context_list = [int(context) for context in plan.context_lengths]
        if len(context_list) != packing.count:
            raise ValueError("Qwen4 prefill plan's context lengths disagree with its rows")
        do_time = self._prefill_timing_left > 0 and (
            packing.tokens >= 1024 or any(c >= 1024 for c in context_list)
        )
        if do_time:
            torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()
        contexts = torch.tensor(context_list, dtype=torch.long, device=self.device)
        recurrent, convolution, ple = self._initial_state(cache, contexts)
        prior_drafting = set(self._drafting)
        drafting = self._may_draft(plan)
        cache_hit_rows = {
            row
            for row, ctx in enumerate(context_list)
            if ctx > 0 and int(plan.sequence_ids[row]) not in prior_drafting
        }
        # Each row's target stream before its chunk (the drafter's first pair);
        # read before this forward stores the rows' new states.
        previous_multi = (
            cache.target_hidden_states[cache.state_slots((contexts - 1).clamp_min(0))]
            if drafting
            else None
        )

        # Collect strictly interior STATE checkpoints (endpoints are handled by copy_state).
        interior_by_row: dict[int, list[tuple[int, int, int]]] = {}
        state_plan = (
            plan.cache_groups[STATE_GROUP].state
            if hasattr(plan, "cache_groups") and len(plan.cache_groups) > STATE_GROUP
            else None
        )
        if state_plan is not None and state_plan.checkpoint_slots:
            for _, row_idx, prefix, dest_slab, dest_slot in state_plan.checkpoint_slots:
                r = int(row_idx)
                ctx = context_list[r]
                row_len = rows[r][1] - rows[r][0]
                p = int(prefix)
                if ctx < p < ctx + row_len:
                    interior_by_row.setdefault(r, []).append((p, int(dest_slab), int(dest_slot)))
            for slots in interior_by_row.values():
                slots.sort(key=lambda item: item[0])

        used_waves = bool(interior_by_row)
        attention = None
        if do_time:
            torch.cuda.synchronize(self.device)
            t_init = (time.perf_counter() - t0) * 1000
            t1 = time.perf_counter()
        if not used_waves:
            attention = self._packed_attention(cache, packing, context_list, positions)
            if do_time:
                torch.cuda.synchronize(self.device)
                t_attn_plan = (time.perf_counter() - t1) * 1000
                t2 = time.perf_counter()
                if self._prefill_timing_left in (10, 6):
                    self._model.language_model._time_next_prefill = True
            hidden, recurrent, convolution, ple, multi = self._model.language_model(
                token_ids[None],
                positions[None],
                cache=packed_cache(cache, packing.token_rows),
                attention=attention,
                recurrent_states=recurrent,
                convolution_states=convolution,
                ple_states=ple,
                packing=packing,
            )
            if do_time:
                torch.cuda.synchronize(self.device)
                t_model = (time.perf_counter() - t2) * 1000
            last_hidden = hidden[0].index_select(0, packing.last_tokens)
            full_hidden = hidden[0] if plan.needs_prompt_logprobs else None
            full_multi = multi[0] if multi is not None else None
        else:
            t_attn_plan = 0.0
            t_model = 0.0
            num_rows = packing.count
            row_lens = [end - start for start, end in rows]
            cursors = [0] * num_rows
            ckpt_ptrs = [0] * num_rows
            ple_ctx, ple_conv = ple
            last_hidden = torch.empty(
                (num_rows, self.config.hidden_size), dtype=torch.bfloat16, device=self.device
            )
            full_hidden = (
                torch.empty(
                    (packing.tokens, self.config.hidden_size),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                if plan.needs_prompt_logprobs
                else None
            )
            full_multi = (
                torch.empty(
                    (packing.tokens, self.config.hc_hidden_size),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                if drafting
                else None
            )
            materialized: set[tuple[int, int]] = set()
            while True:
                active = [r for r in range(num_rows) if cursors[r] < row_lens[r]]
                if not active:
                    break
                wave_spans: list[tuple[int, int]] = []
                wave_contexts: list[int] = []
                wave_indices_parts: list[torch.Tensor] = []
                wave_hit_ckpts: list[tuple[int, int, int, int, int]] = []  # (i, r, prefix, slab, slot)
                wave_finished: list[tuple[int, int]] = []  # (i, r)
                offset_acc = 0
                for i, r in enumerate(active):
                    cur = cursors[r]
                    r_ckpts = interior_by_row.get(r)
                    hit_slot = None
                    if r_ckpts is not None and ckpt_ptrs[r] < len(r_ckpts):
                        p, slab, slot = r_ckpts[ckpt_ptrs[r]]
                        next_cur = p - context_list[r]
                        hit_slot = (p, slab, slot)
                        ckpt_ptrs[r] += 1
                    else:
                        next_cur = row_lens[r]
                    seg_len = next_cur - cur
                    g_start = rows[r][0] + cur
                    wave_indices_parts.append(
                        torch.arange(g_start, g_start + seg_len, dtype=torch.long, device=self.device)
                    )
                    wave_spans.append((offset_acc, offset_acc + seg_len))
                    wave_contexts.append(context_list[r] + cur)
                    offset_acc += seg_len
                    cursors[r] = next_cur
                    if hit_slot is not None:
                        wave_hit_ckpts.append((i, r, hit_slot[0], hit_slot[1], hit_slot[2]))
                    if next_cur == row_lens[r]:
                        wave_finished.append((i, r))
                wave_idx = torch.cat(wave_indices_parts)
                wave_ids = token_ids.index_select(0, wave_idx)
                wave_pos = positions.index_select(0, wave_idx)
                wave_packing = PackedRows(wave_spans, self.device)
                if len(active) == num_rows:
                    active_tensor = None
                    wave_cache = cache
                    w_rec, w_conv = recurrent, convolution
                    w_ple = (ple_ctx, ple_conv)
                else:
                    active_tensor = torch.tensor(active, dtype=torch.long, device=self.device)
                    wave_cache = select_rows(cache, active_tensor)
                    w_rec = recurrent.index_select(0, active_tensor)
                    w_conv = convolution.index_select(0, active_tensor)
                    w_ple = (
                        ple_ctx.index_select(0, active_tensor),
                        ple_conv.index_select(0, active_tensor),
                    )
                wave_attn = self._packed_attention(
                    wave_cache, wave_packing, wave_contexts, wave_pos
                )
                w_hidden, w_rec, w_conv, w_ple_out, w_multi = self._model.language_model(
                    wave_ids[None],
                    wave_pos[None],
                    cache=packed_cache(wave_cache, wave_packing.token_rows),
                    attention=wave_attn,
                    recurrent_states=w_rec,
                    convolution_states=w_conv,
                    ple_states=w_ple,
                    packing=wave_packing,
                )
                assert w_rec is not None and w_conv is not None and w_ple_out is not None
                w_ple_ctx, w_ple_conv = w_ple_out
                if active_tensor is None:
                    recurrent, convolution = w_rec, w_conv
                    ple_ctx, ple_conv = w_ple_ctx, w_ple_conv
                else:
                    recurrent[active_tensor] = w_rec
                    convolution[active_tensor] = w_conv
                    ple_ctx[active_tensor] = w_ple_ctx
                    ple_conv[active_tensor] = w_ple_conv
                if full_hidden is not None:
                    full_hidden.index_copy_(0, wave_idx, w_hidden[0])
                if full_multi is not None:
                    assert w_multi is not None
                    full_multi.index_copy_(0, wave_idx, w_multi[0])
                for i, r in wave_finished:
                    last_hidden[r] = w_hidden[0, wave_spans[i][1] - 1]
                for i, r, prefix, slab, slot in wave_hit_ckpts:
                    tok_end = wave_spans[i][1] - 1
                    snap_hidden = (
                        w_multi[0, tok_end]
                        if self.cache_geometry.include_mtp and w_multi is not None
                        else w_hidden[0, tok_end]
                    )
                    self._store_state_at_slot(
                        cache,
                        slab,
                        slot,
                        w_rec[i],
                        w_conv[i],
                        w_ple_ctx[i],
                        w_ple_conv[i],
                        snap_hidden,
                    )
                    materialized.add((r, prefix))
            ple = (ple_ctx, ple_conv)
            if materialized:
                self._materialized_state_slots = materialized

        if do_time:
            torch.cuda.synchronize(self.device)
            t3 = time.perf_counter()
        logits = self._model.logits(last_hidden)
        scores = (
            prompt_scores(plan, full_hidden, self._model.logits)
            if plan.needs_prompt_logprobs and full_hidden is not None
            else None
        )
        last_positions = positions.index_select(0, packing.last_tokens)
        if previous_multi is not None:
            assert full_multi is not None
            cache.target_hidden_states[cache.state_slots(last_positions)] = full_multi.index_select(
                0, packing.last_tokens
            )
        self._store_state(cache, last_positions, recurrent, convolution, ple)
        sampled = self._sample(logits, plan)
        # The first token reaches the host before the drafter's prompt pass is
        # enqueued, so that pass stays off the time to first token.
        output = format_output(logits, sampled, plan, prompt_logprobs=scores)
        if do_time:
            torch.cuda.synchronize(self.device)
            t_post = (time.perf_counter() - t3) * 1000
            t4 = time.perf_counter()
        if previous_multi is not None:
            assert full_multi is not None
            self._prefill_draft(
                plan, cache, packing, context_list, token_ids, positions, attention,
                sampled, full_multi, previous_multi,
                reuse_attention=not used_waves,
                skip_prev_rows=cache_hit_rows,
            )
        if do_time:
            torch.cuda.synchronize(self.device)
            t_draft = (time.perf_counter() - t4) * 1000
            t_tot = (time.perf_counter() - t0) * 1000
            self._prefill_timing_left -= 1
            _LOG.warning(
                "PREFILL_TIMING T=%d rows=%d ctx=%s waves=%s hit=%s | tot=%.1fms (init=%.1f attn_plan=%.1f model=%.1f post=%.1f draft=%.1f)",
                packing.tokens, packing.count, context_list[:4], used_waves, sorted(cache_hit_rows),
                t_tot, t_init, t_attn_plan, t_model, t_post, t_draft,
            )
        return output

    def _may_draft(self, plan) -> bool:
        """Whether this step's rows draft: at most ``speculative_max_batch`` rows, each
        covered by the drafter. When ``speculative_max_batch == max_batch_size``, every
        prompt populates the drafter's KV alongside target KV so prefix-cache hits also
        draft safely (writing drafter KV only into private pages >= context)."""
        if not self.speculative_draft_tokens:
            return False
        sequences = [int(sequence) for sequence in plan.sequence_ids]
        assert self.speculative_max_batch is not None
        if plan.phase == BatchPhase.PREFILL:
            if self.speculative_max_batch == self.max_batch_size:
                covered = True
            else:
                covered = all(
                    int(context) == 0 or sequence in self._drafting
                    for sequence, context in zip(sequences, plan.context_lengths, strict=True)
                )
        else:
            covered = self._drafting.issuperset(sequences)
        if covered and len(sequences) <= self.speculative_max_batch:
            self._drafting.update(sequences)
            return True
        for sequence in sequences:
            self._drafting.discard(sequence)
            self._draft_hidden.pop(sequence, None)
        return False

    def _prefill_draft(
        self, plan, cache, packing, contexts, token_ids, positions, attention, anchors, multi,
        previous_multi, *, reuse_attention: bool = True, skip_prev_rows: set[int] = frozenset(),
    ) -> None:
        """Write the MTP drafter's KV over every packed prompt row and seed each
        row's first draft."""
        draft = draft_prefill_plan(
            packing.starts, packing.ends, contexts, skip_prev_rows=skip_prev_rows
        )
        device = self.device

        def long_tensor(values):
            return torch.tensor(values, dtype=torch.long, device=device)

        ids = torch.cat((token_ids, anchors.to(token_ids.dtype))).index_select(
            0, long_tensor(draft.ids)
        )
        streams = torch.cat((previous_multi, multi)).index_select(0, long_tensor(draft.streams))
        if reuse_attention and attention is not None and all(context == 0 for context in contexts):
            # Same rows, spans and positions as the target forward.
            draft_positions, draft_packing = positions, packing
        else:
            draft_positions = long_tensor(draft.positions)
            draft_packing = PackedRows(draft.spans, device)
            attention = self._packed_attention(
                cache, draft_packing, list(draft.firsts), draft_positions
            )
        hidden, draft_multi = self._draft_forward(
            packed_cache(cache, draft_packing.token_rows),
            ids[None],
            streams[None],
            draft_positions[None],
            attention,
        )
        seeds = long_tensor(draft.seeds)
        seed = torch.cat(
            (hidden[0].index_select(0, seeds), draft_multi[0].index_select(0, seeds)), dim=-1
        )
        for row, sequence in enumerate(plan.sequence_ids):
            self._draft_hidden[int(sequence)] = seed[row]

    def _decode_hidden(self, cache, token_ids, positions, attention):
        previous = (positions - 1).clamp_min(0)
        hidden, _, _, _, _ = self._model.language_model(
            token_ids[:, None],
            positions[:, None],
            cache=cache,
            attention=attention,
            recurrent_pool=cache.recurrent_pool(previous, positions),
        )
        return hidden[:, -1]

    def _ordinary_decode(self, plan, cache, anchors, positions) -> ForwardOutput:
        num_blocks = max(1, (int(positions.max()) + 1) // self.qsa.block)
        attention = self._sparse(cache, positions, num_blocks)
        logits = self._model.logits(self._decode_hidden(cache, anchors, positions, attention))
        return format_output(logits, self._sample(logits, plan), plan)

    def _eager_forward(self, plan, rows, cache, token_ids, positions):
        if plan.phase == BatchPhase.PREFILL:
            return self._prefill(plan, rows, cache, token_ids, positions)
        if self._may_draft(plan):
            return self._speculative_decode(plan, cache, token_ids, positions)
        return self._ordinary_decode(plan, cache, token_ids, positions)

    # ------------------------------------------------------------ speculation
    @torch.inference_mode()
    def _initialize_drafts(self, plan, cache, anchors, positions):
        """Seed drafting sequences that have none: the MTP head on (anchor, target
        multi stream at P - 1) at P - 1. A prompt step's drafter pass seeds its rows;
        this covers a row whose seed was never harvested (its last prompt chunk)."""
        sequence_ids = tuple(map(int, plan.sequence_ids))
        missing = [row for row, sequence in enumerate(sequence_ids) if sequence not in self._draft_hidden]
        if not missing:
            return
        previous = (positions - 1).clamp_min(0)
        multi = cache.target_hidden_states[cache.state_slots(previous)]
        attention = self._sparse(
            cache, previous, max(1, (int(previous.max()) + 1) // self.qsa.block)
        )
        hidden, multi = self._draft_forward(
            cache, anchors[:, None], multi[:, None], previous[:, None], attention
        )
        seed = torch.cat((hidden[:, 0], multi[:, 0]), dim=-1)
        for row in missing:
            self._draft_hidden[sequence_ids[row]] = seed[row].clone()

    def _persistent_draft_hidden(self, sequence_ids, capacity):
        seed = torch.zeros(
            (capacity, self._seed_width), dtype=torch.bfloat16, device=self.device
        )
        for row, sequence in enumerate(sequence_ids):
            stored = self._draft_hidden.get(sequence)
            if stored is None:
                raise RuntimeError(f"sequence {sequence} has no drafter seed")
            seed[row].copy_(stored)
        return seed

    def _commit_draft_state(self, cache, pool, positions, multi, windows, ple, accepted):
        """Store the state after each row's last accepted token at its position."""
        from resin_models_cuda.qwen3_5.gdn_decode import gdn_commit

        config, geometry = self.config, self.cache_geometry
        committed = positions + accepted
        gdn_commit(
            pool,
            config.linear_layer_count,
            pool.destination,
            cache.state_offsets(committed),
            accepted,
            num_value_heads=config.linear_num_value_heads,
            key_dim=config.linear_key_head_dim,
            value_dim=config.linear_value_head_dim,
        )
        slots = cache.state_slots(committed)
        cache.convolution_states[slots] = state_after(
            windows, accepted, geometry.conv_state_length
        )
        history, ple_window = ple
        cache.ngram_context[slots] = state_after(history, accepted, geometry.ngram_context)
        cache.ple_conv_states[slots] = state_after(
            ple_window, accepted, geometry.ple_state_length
        )[:, None]
        if getattr(geometry, "include_mtp", self.speculative_draft_tokens > 0):
            cache.target_hidden_states[slots] = multi.gather(
                1, accepted[:, None, None].expand(-1, 1, multi.shape[-1])
            ).squeeze(1)

    def _draft_step(self, cache, anchors, positions, seed, sample, attention) -> _DraftStep:
        """Draft k tokens, verify them with the target, commit, reseed.

        ``attention(kind, query_positions)`` gives the QSA run for one query per row
        (kind "draft") or the verify block's k + 1 queries per row ("verify").
        Draft j and the target's column j sample at the same offset (step j)."""
        k = self.speculative_draft_tokens
        hidden, multi = seed[:, : self.config.hidden_size], seed[:, self.config.hidden_size :]
        columns = []
        for step in range(k):
            if step:
                draft_positions = positions + step - 1
                hidden, multi = self._draft_forward(
                    cache,
                    columns[-1][:, None],
                    multi[:, None],
                    draft_positions[:, None],
                    attention("draft", draft_positions),
                )
                hidden, multi = hidden[:, 0], multi[:, 0]
            columns.append(sample(self._model.logits(hidden), step))
        drafts = torch.stack(columns, dim=1)
        verify_ids = torch.cat((anchors[:, None], drafts), dim=1)
        verify_positions = positions[:, None] + self._verify_offsets
        previous = (positions - 1).clamp_min(0)
        assert self._pending is not None
        pool = replace(
            cache.recurrent_pool(previous, positions), pending=self._pending[:, : len(positions)]
        )
        verify_attention = attention("verify", verify_positions.reshape(-1))
        target_hidden, target_multi, windows, ple = self._model.language_model.verify(
            verify_ids, verify_positions, cache, verify_attention, pool
        )
        logits = self._model.logits(target_hidden)
        targets = sample(logits, 0)
        acceptance = DeviceAcceptance.from_samples(drafts, targets, positions)
        accepted = acceptance.accepted_drafts
        self._commit_draft_state(cache, pool, positions, target_multi, windows, ple, accepted)
        # Rewrite the drafter's KV over the block from the target's streams; the
        # output at the last accepted token seeds the next step. Columns past it
        # are rewritten by a later step before anything reads them.
        repaired, repaired_multi = self._draft_forward(
            cache, acceptance.tokens, target_multi, verify_positions, verify_attention
        )
        index = accepted[:, None, None]
        next_seed = torch.cat(
            (
                repaired.gather(1, index.expand(-1, 1, repaired.shape[-1])).squeeze(1),
                repaired_multi.gather(1, index.expand(-1, 1, repaired_multi.shape[-1])).squeeze(1),
            ),
            dim=-1,
        )
        return _DraftStep(drafts, targets, logits, acceptance, next_seed)

    def _speculative_decode(self, plan, cache, anchors, positions) -> ForwardOutput:
        k = self.speculative_draft_tokens
        sequence_ids = tuple(map(int, plan.sequence_ids))
        self._initialize_drafts(plan, cache, anchors, positions)
        seed = self._persistent_draft_hidden(sequence_ids, len(sequence_ids))
        num_blocks = max(1, (int(positions.max()) + k + 1) // self.qsa.block)
        rotary = self._block_rotary(num_blocks)

        def attention(kind, query_positions):
            return self._sparse(
                cache,
                query_positions,
                num_blocks,
                rotary=rotary,
                queries_per_row=k + 1 if kind == "verify" else None,
            )

        result = self._draft_step(
            cache,
            anchors,
            positions,
            seed,
            lambda logits, step: self._sample(logits, plan, step),
            attention,
        )
        acceptance = result.acceptance
        return _Completion(
            self,
            sequence_ids,
            None,
            acceptance.tokens,
            acceptance.counts,
            acceptance.feedback(),
            rows=plan.num_sequences,
            stats=self._speculation,
            device=self.device,
            plan=plan,
            scores=score_completion(result.logits, acceptance, plan),
            next_hidden=result.next_seed,
        ).result()

    # ------------------------------------------------------------------ graphs
    def _decode_graph_capture_inputs(self, shape: GraphShape) -> dict[str, object]:
        batch_size, _ = shape
        inputs: dict[str, object] = {
            "token_ids": (0,) * batch_size,
            "positions": (1,) * batch_size,
            **capture_sampling_inputs(batch_size, self.vocab_size, unique_seeds=True),
        }
        inputs.update(self._cache.graph_shape_capture_inputs(*shape))
        return inputs

    def _speculative_graph_capture_inputs(self, shape: GraphShape) -> dict[str, object]:
        inputs = self._decode_graph_capture_inputs(shape)
        inputs["draft_hidden"] = torch.zeros(
            (shape[0], self._seed_width), dtype=torch.bfloat16, device=self.device
        )
        return inputs

    def _graph_attention_for(self, shape: GraphShape, queries: int | None = None):
        """QSA graph buffers of ``shape`` for ``queries`` queries (default one per row);
        each query count has its own planned wrapper and workspace. Ordinary decode
        and a drafting step's drafter passes of one shape share one set: their graphs
        never run at once and every replay rewrites them."""
        queries = shape[0] if queries is None else queries
        buffers = self._graph_attention.get((shape, queries))
        if buffers is None:
            cache = self._graph_device_caches.get(shape)
            if cache is None:
                cache = self._cache.graph_cache(*shape)
                self._graph_device_caches[shape] = cache
            num_blocks = shape[1] // self.qsa.block
            ws_bytes = (
                _QSA_SPLIT_GRAPH_WORKSPACE_BYTES
                if self._qsa_split and (self._qsa_split_rows is None or queries <= self._qsa_split_rows)
                else _QSA_WORKSPACE_BYTES
            )
            workspace = torch.empty(ws_bytes, dtype=torch.uint8, device=self.device)
            buffers = graph_buffers(queries, num_blocks, self.qsa, workspace)
            self._graph_attention[(shape, queries)] = buffers
            if shape not in self._graph_rotary:
                self._graph_rotary[shape] = self._block_rotary(num_blocks)
        return buffers

    def _new_speculative_graph_step(self, shape: GraphShape) -> CudaGraphStep:
        """One CUDA graph for a whole drafting step (see ``_draft_step``)."""
        batch_size, width = shape
        k = self.speculative_draft_tokens
        verify_buffers = self._graph_attention_for(shape, batch_size * (k + 1))
        draft_buffers = self._graph_attention_for(shape)
        cache = self._graph_device_caches[shape]
        rotary = self._graph_rotary[shape]
        num_blocks = width // self.qsa.block
        token_ids = torch.empty(batch_size, dtype=torch.long, device=self.device)
        positions = torch.empty(batch_size, dtype=torch.long, device=self.device)
        seed = torch.empty(
            (batch_size, self._seed_width), dtype=torch.bfloat16, device=self.device
        )
        sampling = self._sampler.empty(batch_size, self.device)
        output_ids = torch.empty((batch_size, 2 * k + 1), dtype=torch.long, device=self.device)

        def attention(kind, query_positions):
            if kind == "verify":
                return self._sparse(
                    cache, query_positions, num_blocks,
                    graph=verify_buffers, rotary=rotary, queries_per_row=k + 1,
                )
            return self._sparse(
                cache, query_positions, num_blocks, graph=draft_buffers, rotary=rotary
            )

        def sample(logits, step):
            if logits.ndim == 3:
                return self._sampler.sample_block(logits, sampling, start_step=step)
            return graph_sample(self._sampler, logits, sampling, step)

        def launch() -> None:
            result = self._draft_step(cache, token_ids, positions, seed, sample, attention)
            self._spec_logits[shape] = result.logits
            self._spec_acceptance[shape] = result.acceptance
            self._spec_next_seed[shape] = result.next_seed
            output_ids[:, :k].copy_(result.drafts)
            output_ids[:, k:].copy_(result.targets)

        inputs = {"token_ids": token_ids, "positions": positions, "draft_hidden": seed}
        inputs.update(self._cache.graph_device_inputs(cache))
        inputs.update(self._sampler.graph_inputs(sampling))
        self._spec_feedback_inputs[shape] = inputs
        return CudaGraphStep(
            inputs=inputs,
            output=output_ids,
            launch=launch,
            phase_timing=None,
            prepare=self._cache.reset_null,
        )

    def _new_decode_graph_step(self, shape: GraphShape) -> CudaGraphStep:
        batch_size, width = shape
        buffers = self._graph_attention_for(shape)
        cache = self._graph_device_caches[shape]
        rotary = self._graph_rotary[shape]
        num_blocks = width // self.qsa.block
        token_ids = torch.empty(batch_size, dtype=torch.long, device=self.device)
        positions = torch.empty(batch_size, dtype=torch.long, device=self.device)
        sampling = self._sampler.empty(batch_size, self.device)
        output_ids = torch.empty((batch_size, 1), dtype=torch.long, device=self.device)

        def launch() -> None:
            attention = self._sparse(
                cache, positions, num_blocks, graph=buffers, rotary=rotary
            )
            logits = self._model.logits(
                self._decode_hidden(cache, token_ids, positions, attention)
            )
            self._graph_logits[shape] = logits
            output_ids[:, 0].copy_(graph_sample(self._sampler, logits, sampling, 0))
            self._graph_acceptance[shape] = DeviceAcceptance.from_samples(
                output_ids[:, :0], output_ids, positions
            )

        inputs = {"token_ids": token_ids, "positions": positions}
        inputs.update(self._cache.graph_device_inputs(cache))
        inputs.update(self._sampler.graph_inputs(sampling))
        self._feedback_graph_inputs[shape] = inputs
        return CudaGraphStep(
            inputs=inputs,
            output=output_ids,
            launch=launch,
            phase_timing=None,
            prepare=self._cache.reset_null,
        )

    def _graph_forward(self, plan, cache_plan, *, enqueue=False, feedback=None):
        batch_size = plan.num_sequences
        speculative = self._may_draft(plan)
        history_pages = int(np.diff(cache_plan.groups[TARGET_GROUP].block_indptr).max())
        required_length = int(np.max(plan.positions)) + 1
        if speculative:
            required_length += self.speculative_draft_tokens
        shape = self._select_cuda_graph(
            "speculative" if speculative else "decode",
            match=lambda candidate: (
                candidate[0] >= batch_size
                and candidate[1] >= required_length
                and (candidate[1] + PAGE_TOKENS - 1) // PAGE_TOKENS >= history_pages
            ),
        )
        if shape is None:
            return None
        padding = shape[0] - batch_size
        inputs: dict[str, object] = {
            "token_ids": np.pad(plan.token_ids, (0, padding)),
            "positions": np.pad(plan.positions, (0, padding), constant_values=1),
        }
        inputs.update(
            self._cache.graph_plan_inputs(self._graph_device_caches[shape], cache_plan)
        )
        inputs.update(pad_sampling_inputs(self._sampler, plan, self.vocab_size, padding))
        if speculative:
            sequence_ids = [int(sequence) for sequence in plan.sequence_ids]
            if any(sequence not in self._draft_hidden for sequence in sequence_ids):
                staging = TensorStager(self.device)
                self._initialize_drafts(
                    plan,
                    self._cache.tensorize(cache_plan, staging),
                    staging.device("initial_anchors", plan.token_ids, torch.long),
                    staging.device("initial_positions", plan.positions, torch.long),
                )
            inputs["draft_hidden"] = self._persistent_draft_hidden(sequence_ids, shape[0])
        completion = self._enqueue_graph_output(
            plan, shape, inputs, feedback=feedback, asynchronous=enqueue, speculative=speculative
        )
        return completion if enqueue else completion.result()

    def _enqueue_graph_output(
        self, plan, shape, inputs, *, feedback=None, asynchronous=True, speculative=None
    ):
        """Replay one decode graph and wrap its device outputs in a completion.

        ``speculative`` picks the drafting graph; a device continuation (``feedback``)
        stays in the mode it began in: drafting feedback carries the drafter seed."""
        if feedback is not None:
            mode_of_feedback = feedback.draft_hidden is not None
            if speculative is not None and speculative != mode_of_feedback:
                raise RuntimeError("a device continuation cannot change decode mode")
            speculative = mode_of_feedback
        if speculative is None:
            raise RuntimeError("Qwen4 graph output needs its decode mode")
        sequence_ids = tuple(map(int, plan.sequence_ids))
        if feedback is not None:
            inputs.update(feedback.inputs())
        if speculative:
            self._run_cuda_graph("speculative", shape, inputs)
            acceptance = self._spec_acceptance[shape]
            logits = self._spec_logits[shape]
            next_seed = self._spec_next_seed[shape].clone()
            graph_inputs = self._spec_feedback_inputs[shape]
        else:
            self._run_cuda_graph("decode", shape, inputs)
            acceptance = self._graph_acceptance[shape]
            logits = self._graph_logits[shape]
            next_seed = None
            graph_inputs = self._feedback_graph_inputs[shape]
        base = acceptance.feedback()
        state = (
            feedback.continuation
            if feedback is not None
            else self._continuation.begin(sequence_ids, shape, graph_inputs)
        )
        completion = _Completion(
            self,
            sequence_ids,
            None,
            acceptance.tokens,
            acceptance.counts,
            _Feedback(base.token_ids, base.positions, state, None, next_seed),
            rows=plan.num_sequences,
            device=self.device,
            stats=self._speculation if speculative else None,
            next_hidden=next_seed,
            plan=plan,
            scores=score_completion(logits, acceptance, plan),
        )
        # A later conservative plan can advance by the Engine's maximum output
        # width: drain before it could exceed this graph's token capacity.
        maximum = self.runner_config.max_accepted_per_step
        if np.any(
            np.asarray(plan.positions, dtype=np.int64)
            + 2 * maximum
            + self.cache_layout.decode_write_extra_tokens
            > shape[1]
        ):
            completion.feedback = None
            self._continuation.drain(state)
        if asynchronous:
            self._async_enqueues = getattr(self, "_async_enqueues", 0) + 1
            self._async_continuations = getattr(self, "_async_continuations", 0) + int(
                feedback is not None
            )
        return completion

    def _short_prefill_graph_capture_inputs(self, shape: GraphShape) -> dict[str, object]:
        batch_size, _ = shape
        pos = np.full((batch_size, _SHORT_PREFILL_TOKENS), -1, dtype=np.int64)
        pos[:, :10] = np.arange(1, 11, dtype=np.int64)
        inputs: dict[str, object] = {
            "token_ids": np.zeros((batch_size, _SHORT_PREFILL_TOKENS), dtype=np.int64),
            "positions": pos,
            "start_positions": np.ones(batch_size, dtype=np.int64),
            "accepted": np.full(batch_size, 9, dtype=np.int64),
            **capture_sampling_inputs(batch_size, self.vocab_size, unique_seeds=True),
        }
        if self.speculative_draft_tokens > 0:
            inputs["use_prev"] = np.zeros(batch_size, dtype=np.bool_)
            inputs["draft_positions"] = pos.copy()
        inputs.update(self._cache.graph_shape_capture_inputs(*shape))
        return inputs

    def _new_short_prefill_graph_step(self, shape: GraphShape) -> CudaGraphStep:
        """One CUDA graph for short continuation/cache-hit prefills (1..16 tokens/row)."""
        batch_size, width = shape
        drafting = self.speculative_draft_tokens > 0
        buffers = self._graph_attention_for(shape, batch_size * _SHORT_PREFILL_TOKENS)
        cache = self._graph_device_caches[shape]
        rotary = self._graph_rotary[shape]
        num_blocks = width // self.qsa.block
        token_ids = torch.empty((batch_size, _SHORT_PREFILL_TOKENS), dtype=torch.long, device=self.device)
        positions = torch.empty((batch_size, _SHORT_PREFILL_TOKENS), dtype=torch.long, device=self.device)
        start_positions = torch.empty(batch_size, dtype=torch.long, device=self.device)
        accepted = torch.empty(batch_size, dtype=torch.long, device=self.device)
        use_prev = torch.empty(batch_size, dtype=torch.bool, device=self.device) if drafting else None
        draft_positions = (
            torch.empty((batch_size, _SHORT_PREFILL_TOKENS), dtype=torch.long, device=self.device)
            if drafting
            else None
        )
        sampling = self._sampler.empty(batch_size, self.device)
        output_ids = torch.empty(batch_size, dtype=torch.long, device=self.device)
        row_idx = torch.arange(batch_size, device=self.device)
        cols_plus_one = torch.arange(_SHORT_PREFILL_TOKENS + 1, device=self.device)[None, :]

        def launch() -> None:
            safe_positions = positions.clamp_min(0)
            previous = (start_positions - 1).clamp_min(0)
            prev_multi = (
                cache.target_hidden_states[cache.state_slots(previous)].clone()
                if drafting
                else None
            )
            assert self._short_prefill_pending is not None
            pool = replace(
                cache.recurrent_pool(previous, start_positions),
                pending=self._short_prefill_pending[:, :batch_size],
            )
            verify_attention = self._sparse(
                cache,
                safe_positions.reshape(-1),
                num_blocks,
                graph=buffers,
                rotary=rotary,
                queries_per_row=_SHORT_PREFILL_TOKENS,
                write_mask=(positions >= 0).reshape(-1),
            )
            target_hidden, target_multi, windows, ple = self._model.language_model.verify(
                token_ids, safe_positions, cache, verify_attention, pool
            )
            self._commit_draft_state(
                cache, pool, start_positions, target_multi, windows, ple, accepted
            )
            last_hidden = target_hidden[row_idx, accepted]
            logits = self._model.logits(last_hidden)
            sampled = graph_sample(self._sampler, logits, sampling, 0)
            self._short_prefill_logits[shape] = logits
            output_ids.copy_(sampled)
            if drafting:
                assert prev_multi is not None and use_prev is not None and draft_positions is not None
                all_ids = torch.where(
                    cols_plus_one == (accepted + 1)[:, None],
                    sampled[:, None],
                    torch.cat((token_ids, sampled[:, None]), dim=1),
                )
                draft_ids = torch.where(use_prev[:, None], all_ids[:, :-1], all_ids[:, 1:])
                draft_streams = torch.where(
                    use_prev[:, None, None],
                    torch.cat((prev_multi[:, None], target_multi[:, :-1]), dim=1),
                    target_multi,
                )
                safe_draft_pos = draft_positions.clamp_min(0)
                draft_attention = self._sparse(
                    cache,
                    safe_draft_pos.reshape(-1),
                    num_blocks,
                    graph=buffers,
                    rotary=rotary,
                    queries_per_row=_SHORT_PREFILL_TOKENS,
                    write_mask=(draft_positions >= 0).reshape(-1),
                )
                d_hidden, d_multi = self._draft_forward(
                    cache, draft_ids, draft_streams, safe_draft_pos, draft_attention
                )
                seed_idx = accepted + use_prev.long()
                self._short_prefill_next_seed[shape] = torch.cat(
                    (d_hidden[row_idx, seed_idx], d_multi[row_idx, seed_idx]), dim=-1
                )

        inputs: dict[str, object] = {
            "token_ids": token_ids,
            "positions": positions,
            "start_positions": start_positions,
            "accepted": accepted,
        }
        if drafting:
            assert use_prev is not None and draft_positions is not None
            inputs["use_prev"] = use_prev
            inputs["draft_positions"] = draft_positions
        inputs.update(self._cache.graph_device_inputs(cache))
        inputs.update(self._sampler.graph_inputs(sampling))
        return CudaGraphStep(
            inputs=inputs,
            output=output_ids,
            launch=launch,
            phase_timing=None,
            prepare=self._cache.reset_null,
        )

    def _short_prefill_graph_forward(
        self, plan: BatchPlan, rows: tuple[tuple[int, int], ...], cache_plan
    ) -> ForwardOutput | None:
        if (
            plan.needs_prompt_logprobs
            or not self._cuda_graph_mode_enabled("prefill_short")
            or self._require_cuda_graph_executor().mode("prefill_short")._pending_captures > 0
        ):
            return None
        batch_size = len(rows)
        if batch_size == 0 or batch_size > max(_SHORT_PREFILL_BATCHES):
            return None
        context_list = [int(c) for c in plan.context_lengths]
        if any(c <= 0 for c in context_list):
            return None
        # Reject if any row has a strictly interior STATE checkpoint (handled by eager waves).
        state_plan = (
            plan.cache_groups[STATE_GROUP].state
            if hasattr(plan, "cache_groups") and len(plan.cache_groups) > STATE_GROUP
            else None
        )
        if state_plan is not None and state_plan.checkpoint_slots:
            for _, row_idx, prefix, _, _ in state_plan.checkpoint_slots:
                r = int(row_idx)
                ctx = context_list[r]
                row_len = rows[r][1] - rows[r][0]
                if ctx < int(prefix) < ctx + row_len:
                    return None
        # Check draft compatibility without mutating self._drafting yet.
        want_draft = self.speculative_draft_tokens > 0
        sequences = [int(seq) for seq in plan.sequence_ids]
        if want_draft:
            assert self.speculative_max_batch is not None
            covered = (
                self.speculative_max_batch == self.max_batch_size
                or all(seq in self._drafting for seq in sequences)
            )
            if not (covered and batch_size <= self.speculative_max_batch):
                return None
        use_prev_list = [want_draft and (seq in self._drafting) for seq in sequences]
        row_lens = [end - start for start, end in rows]
        for r, L in enumerate(row_lens):
            limit = _SHORT_PREFILL_TOKENS - 1 if use_prev_list[r] else _SHORT_PREFILL_TOKENS
            if L <= 0 or L > limit:
                return None
        history_pages = int(np.diff(cache_plan.groups[TARGET_GROUP].block_indptr).max())
        required_length = max(ctx + L for ctx, L in zip(context_list, row_lens, strict=True))
        shape = self._select_cuda_graph(
            "prefill_short",
            match=lambda candidate: (
                candidate[0] >= batch_size
                and candidate[1] >= required_length
                and (candidate[1] + PAGE_TOKENS - 1) // PAGE_TOKENS >= history_pages
            ),
        )
        if shape is None:
            return None

        self._materialized_state_slots = None
        drafting = self._may_draft(plan)
        do_time = self._short_prefill_timing_left > 0
        if do_time:
            torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()

        cap = shape[0]
        padding = cap - batch_size
        tok_mat = np.zeros((cap, _SHORT_PREFILL_TOKENS), dtype=np.int64)
        pos_mat = np.full((cap, _SHORT_PREFILL_TOKENS), -1, dtype=np.int64)
        start_pos = np.ones(cap, dtype=np.int64)
        acc_arr = np.zeros(cap, dtype=np.int64)
        use_prev_arr = np.zeros(cap, dtype=np.bool_)
        draft_pos_mat = np.full((cap, _SHORT_PREFILL_TOKENS), -1, dtype=np.int64)
        plan_toks = np.asarray(plan.token_ids, dtype=np.int64)
        for r, (start, end) in enumerate(rows):
            L = end - start
            ctx = context_list[r]
            tok_mat[r, :L] = plan_toks[start:end]
            pos_mat[r, :L] = np.arange(ctx, ctx + L, dtype=np.int64)
            start_pos[r] = ctx
            acc_arr[r] = L - 1
            if drafting:
                up = use_prev_list[r]
                use_prev_arr[r] = up
                if up:
                    draft_pos_mat[r, : L + 1] = np.arange(ctx - 1, ctx + L, dtype=np.int64)
                else:
                    draft_pos_mat[r, :L] = np.arange(ctx, ctx + L, dtype=np.int64)

        inputs: dict[str, object] = {
            "token_ids": tok_mat,
            "positions": pos_mat,
            "start_positions": start_pos,
            "accepted": acc_arr,
        }
        if drafting:
            inputs["use_prev"] = use_prev_arr
            inputs["draft_positions"] = draft_pos_mat
        inputs.update(
            self._cache.graph_plan_inputs(self._graph_device_caches[shape], cache_plan)
        )
        inputs.update(pad_sampling_inputs(self._sampler, plan, self.vocab_size, padding))

        sampled_all = self._run_cuda_graph("prefill_short", shape, inputs)
        logits = self._short_prefill_logits[shape][:batch_size]
        sampled = sampled_all[:batch_size]
        if drafting:
            next_seed = self._short_prefill_next_seed[shape][:batch_size]
            for r, seq in enumerate(sequences):
                self._draft_hidden[seq] = next_seed[r].clone()
        output = format_output(logits, sampled, plan, prompt_logprobs=None)
        if do_time:
            torch.cuda.synchronize(self.device)
            dt = (time.perf_counter() - t0) * 1000
            self._short_prefill_timing_left -= 1
            _LOG.warning(
                "PREFILL_SHORT_GRAPH shape=%s rows=%d lens=%s ctx=%s use_prev=%s | tot=%.2fms",
                shape, batch_size, row_lens, context_list, use_prev_list, dt,
            )
        return output

    def _chunk_prefill_graph_capture_inputs(self, shape: GraphShape) -> dict[str, object]:
        batch_size, tokens = shape
        inputs: dict[str, object] = {
            "token_ids": np.zeros((batch_size, tokens), dtype=np.int64),
            **capture_sampling_inputs(batch_size, self.vocab_size, unique_seeds=True),
        }
        inputs.update(self._cache.graph_shape_capture_inputs(*shape))
        return inputs

    def _new_chunk_prefill_graph_step(self, shape: GraphShape) -> CudaGraphStep:
        """One CUDA graph for fresh (ctx=0) dense prefill chunks [B, 2048] + state store + MTP."""
        batch_size, tokens = shape
        drafting = self.speculative_draft_tokens > 0
        cache = self._graph_device_caches.get(shape)
        if cache is None:
            cache = self._cache.graph_cache(*shape)
            self._graph_device_caches[shape] = cache
        token_ids = torch.empty((batch_size, tokens), dtype=torch.long, device=self.device)
        positions = (
            torch.arange(tokens, dtype=torch.long, device=self.device)[None, :]
            .expand(batch_size, tokens)
            .contiguous()
        )
        last_positions = torch.full((batch_size,), tokens - 1, dtype=torch.long, device=self.device)
        packing = PackedRows([(r * tokens, (r + 1) * tokens) for r in range(batch_size)], self.device)
        ple_context = torch.full(
            (batch_size, self.config.ngram_size - 1),
            self.config.eos_token_id,
            dtype=torch.long,
            device=self.device,
        )
        ple_conv_zero = torch.zeros(
            (batch_size, self.config.hc_hidden_size, self.config.ple_conv_state_length),
            dtype=torch.bfloat16,
            device=self.device,
        )
        gdn_conv_zero = torch.zeros(
            (batch_size, self.config.linear_conv_dim, self.config.linear_conv_kernel_dim - 1),
            dtype=torch.bfloat16,
            device=self.device,
        )
        sampling = self._sampler.empty(batch_size, self.device)
        output_ids = torch.empty(batch_size, dtype=torch.long, device=self.device)

        def launch() -> None:
            dense_attention = _DenseCausalAttention(self.softmax_scale)
            hidden, recurrent, convolution, ple, multi = self._model.language_model.prefill_dense_chunk(
                token_ids,
                positions,
                cache=cache,
                attention=dense_attention,
                packing=packing,
                ple_context=ple_context,
                ple_conv_zero=ple_conv_zero,
                gdn_conv_zero=gdn_conv_zero,
            )
            self._store_state(cache, last_positions, recurrent, convolution, ple)
            if drafting:
                cache.target_hidden_states[cache.state_slots(last_positions)] = multi[:, -1]
            logits = self._model.logits(hidden[:, -1])
            sampled = graph_sample(self._sampler, logits, sampling, 0)
            self._chunk_prefill_logits[shape] = logits
            output_ids.copy_(sampled)
            if drafting:
                draft_ids = torch.cat((token_ids[:, 1:], sampled[:, None]), dim=1)
                d_hidden, d_multi = self._draft_forward(
                    cache, draft_ids, multi, positions, dense_attention
                )
                self._chunk_prefill_next_seed[shape] = torch.cat(
                    (d_hidden[:, -1], d_multi[:, -1]), dim=-1
                )

        inputs: dict[str, object] = {"token_ids": token_ids}
        inputs.update(self._cache.graph_device_inputs(cache))
        inputs.update(self._sampler.graph_inputs(sampling))
        return CudaGraphStep(
            inputs=inputs,
            output=output_ids,
            launch=launch,
            phase_timing=None,
            prepare=self._cache.reset_null,
        )

    def _chunk_prefill_graph_forward(
        self, plan: BatchPlan, rows: tuple[tuple[int, int], ...], cache_plan
    ) -> ForwardOutput | None:
        if (
            plan.needs_prompt_logprobs
            or not self._cuda_graph_mode_enabled("prefill_chunk")
            or self._require_cuda_graph_executor().mode("prefill_chunk")._pending_captures > 0
        ):
            return None
        batch_size = len(rows)
        if batch_size not in _CHUNK_PREFILL_BATCHES:
            return None
        context_list = [int(c) for c in plan.context_lengths]
        if any(c != 0 for c in context_list):
            return None
        if any(end - start != _CHUNK_PREFILL_TOKENS for start, end in rows):
            return None
        state_plan = (
            plan.cache_groups[STATE_GROUP].state
            if hasattr(plan, "cache_groups") and len(plan.cache_groups) > STATE_GROUP
            else None
        )
        if state_plan is not None and state_plan.checkpoint_slots:
            for _, _, prefix, _, _ in state_plan.checkpoint_slots:
                if 0 < int(prefix) < _CHUNK_PREFILL_TOKENS:
                    return None
        want_draft = self.speculative_draft_tokens > 0
        if want_draft:
            assert self.speculative_max_batch is not None
            if batch_size > self.speculative_max_batch:
                return None
        history_pages = int(np.diff(cache_plan.groups[TARGET_GROUP].block_indptr).max())
        if history_pages > _CHUNK_PREFILL_TOKENS // PAGE_TOKENS:
            return None
        shape = self._select_cuda_graph(
            "prefill_chunk",
            match=lambda candidate: (
                candidate[0] == batch_size and candidate[1] == _CHUNK_PREFILL_TOKENS
            ),
        )
        if shape is None:
            return None

        self._materialized_state_slots = None
        drafting = self._may_draft(plan)
        do_time = self._chunk_prefill_timing_left > 0
        if do_time:
            torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()

        tok_mat = np.asarray(plan.token_ids, dtype=np.int64).reshape(
            batch_size, _CHUNK_PREFILL_TOKENS
        )
        inputs: dict[str, object] = {"token_ids": tok_mat}
        inputs.update(
            self._cache.graph_plan_inputs(self._graph_device_caches[shape], cache_plan)
        )
        inputs.update(pad_sampling_inputs(self._sampler, plan, self.vocab_size, 0))

        sampled = self._run_cuda_graph("prefill_chunk", shape, inputs)
        logits = self._chunk_prefill_logits[shape]
        if drafting:
            next_seed = self._chunk_prefill_next_seed[shape]
            for r, seq in enumerate(plan.sequence_ids):
                self._draft_hidden[int(seq)] = next_seed[r].clone()
        output = format_output(logits, sampled, plan, prompt_logprobs=None)
        if do_time:
            torch.cuda.synchronize(self.device)
            dt = (time.perf_counter() - t0) * 1000
            self._chunk_prefill_timing_left -= 1
            _LOG.warning(
                "PREFILL_CHUNK_GRAPH shape=%s rows=%d | tot=%.2fms",
                shape, batch_size, dt,
            )
        return output

    def _partitioned_prefill_graph_forward(
        self, plan: BatchPlan, rows: tuple[tuple[int, int], ...], cache_plan
    ) -> ForwardOutput | None:
        """Replay mixed (2048-chunk + short-tail) prefill batches via two CUDA graphs."""
        batch_size = len(rows)
        if (
            batch_size <= 1
            or plan.needs_prompt_logprobs
            or not self._cuda_graph_mode_enabled("prefill_short")
            or not self._cuda_graph_mode_enabled("prefill_chunk")
            or self._require_cuda_graph_executor().mode("prefill_short")._pending_captures > 0
            or self._require_cuda_graph_executor().mode("prefill_chunk")._pending_captures > 0
        ):
            return None
        context_list = [int(c) for c in plan.context_lengths]
        row_lens = [end - start for start, end in rows]
        state_plan = (
            plan.cache_groups[STATE_GROUP].state
            if hasattr(plan, "cache_groups") and len(plan.cache_groups) > STATE_GROUP
            else None
        )
        if state_plan is not None and state_plan.checkpoint_slots:
            for _, row_idx, prefix, _, _ in state_plan.checkpoint_slots:
                r = int(row_idx)
                ctx = context_list[r]
                if ctx < int(prefix) < ctx + row_lens[r]:
                    return None
        want_draft = self.speculative_draft_tokens > 0
        sequences = [int(seq) for seq in plan.sequence_ids]
        if want_draft:
            assert self.speculative_max_batch is not None
            covered = (
                self.speculative_max_batch == self.max_batch_size
                or all(seq in self._drafting for seq in sequences)
            )
            if not (covered and batch_size <= self.speculative_max_batch):
                return None
        use_prev_list = [want_draft and (seq in self._drafting) for seq in sequences]

        chunk_idxs: list[int] = []
        short_idxs: list[int] = []
        for r, (ctx, L) in enumerate(zip(context_list, row_lens, strict=True)):
            if ctx == 0 and L == _CHUNK_PREFILL_TOKENS:
                chunk_idxs.append(r)
            elif ctx > 0:
                limit = _SHORT_PREFILL_TOKENS - 1 if use_prev_list[r] else _SHORT_PREFILL_TOKENS
                if 0 < L <= limit:
                    short_idxs.append(r)
                else:
                    return None
            else:
                return None
        if not chunk_idxs or not short_idxs:
            return None
        if len(chunk_idxs) not in _CHUNK_PREFILL_BATCHES:
            return None
        target_group = cache_plan.groups[TARGET_GROUP]
        chunk_history = max(len(target_group.block_slabs(r)) for r in chunk_idxs)
        if chunk_history > _CHUNK_PREFILL_TOKENS // PAGE_TOKENS:
            return None
        short_history = max(len(target_group.block_slabs(r)) for r in short_idxs)
        short_req_len = max(context_list[r] + row_lens[r] for r in short_idxs)
        chunk_shape = self._select_cuda_graph(
            "prefill_chunk",
            match=lambda candidate: (
                candidate[0] == len(chunk_idxs) and candidate[1] == _CHUNK_PREFILL_TOKENS
            ),
        )
        short_shape = self._select_cuda_graph(
            "prefill_short",
            match=lambda candidate: (
                candidate[0] >= len(short_idxs)
                and candidate[1] >= short_req_len
                and (candidate[1] + PAGE_TOKENS - 1) // PAGE_TOKENS >= short_history
            ),
        )
        if chunk_shape is None or short_shape is None:
            return None

        self._materialized_state_slots = None
        drafting = self._may_draft(plan)
        plan_toks = np.asarray(plan.token_ids, dtype=np.int64)

        # 1. Replay dense 2048-chunk graph on chunk_idxs
        chunk_tok_mat = np.stack(
            [plan_toks[rows[r][0] : rows[r][1]] for r in chunk_idxs], axis=0
        )
        chunk_inputs: dict[str, object] = {"token_ids": chunk_tok_mat}
        chunk_inputs.update(
            self._cache.graph_plan_inputs(
                self._graph_device_caches[chunk_shape], _SubCachePlan(cache_plan, chunk_idxs)
            )
        )
        chunk_inputs.update(
            _subset_sampling_inputs(self._sampler, plan, self.vocab_size, chunk_idxs, 0)
        )
        chunk_sampled = self._run_cuda_graph("prefill_chunk", chunk_shape, chunk_inputs).clone()
        chunk_logits = self._chunk_prefill_logits[chunk_shape].clone()
        if drafting:
            c_seed = self._chunk_prefill_next_seed[chunk_shape]
            for j, r in enumerate(chunk_idxs):
                self._draft_hidden[sequences[r]] = c_seed[j].clone()

        # 2. Replay short-tail graph on short_idxs
        cap = short_shape[0]
        short_pad = cap - len(short_idxs)
        tok_mat = np.zeros((cap, _SHORT_PREFILL_TOKENS), dtype=np.int64)
        pos_mat = np.full((cap, _SHORT_PREFILL_TOKENS), -1, dtype=np.int64)
        start_pos = np.ones(cap, dtype=np.int64)
        acc_arr = np.zeros(cap, dtype=np.int64)
        use_prev_arr = np.zeros(cap, dtype=np.bool_)
        draft_pos_mat = np.full((cap, _SHORT_PREFILL_TOKENS), -1, dtype=np.int64)
        for j, r in enumerate(short_idxs):
            start, end = rows[r]
            L = end - start
            ctx = context_list[r]
            tok_mat[j, :L] = plan_toks[start:end]
            pos_mat[j, :L] = np.arange(ctx, ctx + L, dtype=np.int64)
            start_pos[j] = ctx
            acc_arr[j] = L - 1
            if drafting:
                up = use_prev_list[r]
                use_prev_arr[j] = up
                if up:
                    draft_pos_mat[j, : L + 1] = np.arange(ctx - 1, ctx + L, dtype=np.int64)
                else:
                    draft_pos_mat[j, :L] = np.arange(ctx, ctx + L, dtype=np.int64)
        short_inputs: dict[str, object] = {
            "token_ids": tok_mat,
            "positions": pos_mat,
            "start_positions": start_pos,
            "accepted": acc_arr,
        }
        if drafting:
            short_inputs["use_prev"] = use_prev_arr
            short_inputs["draft_positions"] = draft_pos_mat
        short_inputs.update(
            self._cache.graph_plan_inputs(
                self._graph_device_caches[short_shape], _SubCachePlan(cache_plan, short_idxs)
            )
        )
        short_inputs.update(
            _subset_sampling_inputs(self._sampler, plan, self.vocab_size, short_idxs, short_pad)
        )
        short_sampled = self._run_cuda_graph("prefill_short", short_shape, short_inputs)[: len(short_idxs)].clone()
        short_logits = self._short_prefill_logits[short_shape][: len(short_idxs)].clone()
        if drafting:
            s_seed = self._short_prefill_next_seed[short_shape][: len(short_idxs)]
            for j, r in enumerate(short_idxs):
                self._draft_hidden[sequences[r]] = s_seed[j].clone()

        # 3. Reassemble combined logits & sampled tokens in original row order
        logits = torch.empty(
            (batch_size, chunk_logits.shape[-1]),
            dtype=chunk_logits.dtype,
            device=chunk_logits.device,
        )
        sampled = torch.empty(
            (batch_size,), dtype=chunk_sampled.dtype, device=chunk_sampled.device
        )
        for j, r in enumerate(chunk_idxs):
            logits[r] = chunk_logits[j]
            sampled[r] = chunk_sampled[j]
        for j, r in enumerate(short_idxs):
            logits[r] = short_logits[j]
            sampled[r] = short_sampled[j]
        return format_output(logits, sampled, plan, prompt_logprobs=None)

    @observe_execution
    @execute_state
    def forward(self, plan: BatchPlan) -> ForwardOutput:
        self._check_cuda_graphs(plan.phase)
        self._continuation.drain()
        rows, cache_plan = self._prepare_batch(plan)
        if plan.phase == BatchPhase.PREFILL:
            with self._cuda_failure, torch.inference_mode():
                short_out = self._short_prefill_graph_forward(plan, rows, cache_plan)
                if short_out is not None:
                    return short_out
                chunk_out = self._chunk_prefill_graph_forward(plan, rows, cache_plan)
                if chunk_out is not None:
                    return chunk_out
                part_out = self._partitioned_prefill_graph_forward(plan, rows, cache_plan)
                if part_out is not None:
                    return part_out
        return forward_paged(self, plan, rows, cache_plan)

    def release(self, sequence_ids: list[int]) -> None:
        super().release(sequence_ids)
        self._drafting.difference_update(sequence_ids)


__all__ = ["Qwen4CudaRunner"]

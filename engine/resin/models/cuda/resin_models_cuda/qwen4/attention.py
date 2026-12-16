"""Qwen4 QSA (query-selected block-sparse) attention over Resin's paged KV.

Reference semantics (``Qwen4ExpTextQSAIndexer``): for a query at position p the
visible tokens 0..p form ``nb = (p + 1) // 4`` complete 4-token blocks and a tail of
``(p + 1) % 4`` tokens. Each block's key is the FP32 mean of its four raw index keys
(rounded to BF16), RMS-normalized, then rotated at the block's first position. The
block score is ``sum_h relu(q_h . k_block) / sqrt(d)``; the top ``budget / 4`` blocks
plus the tail are attended. With ``nb <= budget / 4`` every visible token is kept, so
the result is ordinary causal attention.

Stand-in: the selected blocks become 4-token pages of the same KV arena (a 128-token
page is 64 consecutive 4-token pages, keys and values at their usual offsets), and
FlashInfer's FA2 paged decode kernel (tensor-core GQA path, no split-KV) attends one
query per "request" over its own page list. Block scoring and top-k are torch.
Prompt chunks whose queries all keep every block use FlashInfer's dense causal
paged prefill instead (identical math).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from resin_models_cuda.qwen4.cache import Qwen4DeviceCache
from resin_models_cuda.qwen4.indexing import (
    QsaGeometry,
    select_blocks,
    sparse_pages,
    sparse_pages_to_csr_triton,
    stack_page_lists,
    verify_rows,
)
from resin_models_cuda.qwen4.qsa_decode import qsa_decode, unit_rows
from resin_models_cuda.qwen4.qsa_scores import (
    block_keys_triton,
    block_scores,
    block_scores_prefill_triton,
    index_page_rows,
    select_from_scores,
)

_PREFILL_SCORE_CHUNK_ELEMS = 64 * 1024 * 1024  # 256 MiB FP32 score buffer cap per chunk
_FUSED_TAIL_QUERIES = 8  # <= 8 queries on one row stay on single-kernel fused decode scoring


def sigmoid_gate(output: Tensor, gate: Tensor) -> Tensor:
    """The attention output [B, T, H, D] times ``sigmoid(gate)``, flattened to [B, T, H * D] (BF16 ops)."""
    batch, tokens = output.shape[:2]
    return output.reshape(batch, tokens, -1) * torch.sigmoid(gate.reshape(batch, tokens, -1))


def rotate_half(x: Tensor) -> Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def apply_partial_rotary(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate the leading ``cos.shape[-1]`` features (NeoX halves), keep the rest.

    ``cos``/``sin`` broadcast against ``x[..., :rotary]`` (BF16 math, as the reference).
    """
    rotary = cos.shape[-1]
    head, rest = x[..., :rotary], x[..., rotary:]
    return torch.cat((head * cos + rotate_half(head) * sin, rest), dim=-1)


def rms_norm_one_centered(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
    return (normalized * (1.0 + weight.float())).to(x.dtype)


def block_keys(
    cache: Qwen4DeviceCache,
    layer: int,
    num_blocks: int,
    norm_weight: Tensor,
    eps: float,
    cos: Tensor,
    sin: Tensor,
    block: int,
) -> Tensor:
    """[R, num_blocks, d] BF16 pooled, normalized, rotated block keys per cache row.

    ``cos``/``sin`` are [num_blocks, rotary] at the blocks' first positions. Blocks a
    row has not completed read whatever its page table points at; callers mask them.
    """
    rows = cache.groups[0].slab_ids.shape[0]
    if (
        cache.index_rows.is_cuda
        and cache.index_rows.dtype == torch.bfloat16
        and cos.dtype == torch.bfloat16
        and sin.dtype == torch.bfloat16
    ):
        page_rows = index_page_rows(cache, rows, num_blocks, block)
        return block_keys_triton(
            cache.index_rows, page_rows, layer, num_blocks, norm_weight, eps, cos, sin, block
        )
    positions = torch.arange(num_blocks * block, device=cos.device).expand(rows, -1)
    raw = cache.index_rows[cache.index_key_rows(layer, positions)]
    pooled = raw.view(rows, num_blocks, block, -1).float().mean(2).to(raw.dtype)
    normed = rms_norm_one_centered(pooled, norm_weight, eps)
    return apply_partial_rotary(normed, cos, sin)


def kv_page_views(cache: Qwen4DeviceCache, block: int) -> tuple[Tensor, Tensor]:
    """The arena's keys/values as 4-token pages with the same element addresses."""
    keys, values = cache.keys, cache.values
    _, page, heads, dim = keys.shape
    unit_stride = keys.stride(0)
    if unit_stride % (block * heads * dim):
        raise ValueError("KV unit stride is not a whole number of QSA pages")
    # Page index u * (unit_stride / page) + j addresses unit u's keys (j < 128 / block)
    # in the keys view and its values in the values view. The values view starts half
    # a unit in, so the last unit's second half lies past the arena: leave it out.
    page_elements = block * heads * dim
    total = keys.shape[0] * unit_stride // page_elements - page // block
    if (values.storage_offset() - keys.storage_offset()) != page * heads * dim:
        raise ValueError("Qwen4 KV unit is not keys then values")
    shape = (total, block, heads, dim)
    stride = (block * heads * dim, heads * dim, dim, 1)
    return (
        torch.as_strided(keys, shape, stride, storage_offset=keys.storage_offset()),
        torch.as_strided(values, shape, stride, storage_offset=values.storage_offset()),
    )


def eager_decode_wrapper(workspace: Tensor):
    return _decode_wrapper(workspace, None)


def _decode_wrapper(workspace: Tensor, buffers: tuple[Tensor, Tensor, Tensor] | None):
    from flashinfer import BatchDecodeWithPagedKVCacheWrapper

    if buffers is None:
        return BatchDecodeWithPagedKVCacheWrapper(
            workspace, "NHD", use_tensor_cores=True, backend="fa2"
        )
    indptr, indices, last = buffers
    return BatchDecodeWithPagedKVCacheWrapper(
        workspace,
        "NHD",
        use_cuda_graph=True,
        use_tensor_cores=True,
        paged_kv_indptr_buffer=indptr,
        paged_kv_indices_buffer=indices,
        paged_kv_last_page_len_buffer=last,
        backend="fa2",
    )


def _plan(wrapper, indptr, indices, last, geometry: QsaGeometry, **extra) -> None:
    wrapper.plan(
        indptr,
        indices,
        last,
        geometry.num_heads,
        geometry.num_kv_heads,
        geometry.head_dim,
        geometry.block,
        pos_encoding_mode="NONE",
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        o_data_type=torch.bfloat16,
        sm_scale=geometry.softmax_scale,
        disable_split_kv=True,
        **extra,
    )


class QsaSparseRun:
    """One forward's sparse attention: per layer, select, lay out pages, attend."""

    def __init__(
        self,
        cache: Qwen4DeviceCache,
        geometry: QsaGeometry,
        positions: Tensor,
        num_blocks: int,
        *,
        eager_wrapper: Any = None,
        graph: _GraphBuffers | None = None,
        queries_per_row: int | None = None,
    ) -> None:
        if (eager_wrapper is None) == (graph is None):
            raise ValueError("QSA attention runs either eagerly or from graph buffers")
        rows = cache.groups[0].slab_ids.shape[0]
        if queries_per_row is not None and positions.shape != (rows * queries_per_row,):
            raise ValueError("verification positions must be [rows * queries_per_row]")
        self.cache = cache
        self.geometry = geometry
        self.positions = positions
        self.num_blocks = num_blocks
        self.is_dense_qsa = num_blocks <= geometry.top_blocks
        # Speculative verification: each cache row's T queries (row-major) score and
        # attend like decode queries, each against its own row's page table.
        self.queries_per_row = queries_per_row
        self.eager_wrapper = eager_wrapper
        self.graph = graph
        self.keys4, self.values4 = kv_page_views(cache, geometry.block)
        self.page_rows: Tensor | None = None  # decode: built on the first layer's call
        self.units: Tensor | None = None  # split decode: KV units per page, built on the first layer's call

    @property
    def decode_queries(self) -> int:
        """Queries of a decode/verify run: one per cache row, or T per row when verifying."""
        rows = self.cache.groups[0].slab_ids.shape[0]
        return rows * (self.queries_per_row or 1)

    def _per_query(self, table: Tensor) -> Tensor:
        """[rows, ...] per-row table -> one row per decode/verify query (row-major)."""
        if self.queries_per_row is None:
            return table
        return verify_rows(table, self.queries_per_row)

    @property
    def top(self) -> int:
        """Selection width: block ids per query returned by :meth:`select`."""
        return min(self.geometry.top_blocks, self.num_blocks)

    def select(
        self,
        layer: int,
        index_query: Tensor,
        norm_weight: Tensor,
        eps: float,
        block_cos: Tensor,
        block_sin: Tensor,
        *,
        sorted: bool = True,
    ) -> tuple[Tensor, Tensor]:
        """Top blocks per query: (block ids [N, top] best first, valid counts [N]).

        One query per cache row (decode/verify) or a tiny single-row tail (<= 8 queries)
        scores blocks in one fused kernel; longer single-row prompt parts materialize
        block keys once via ``block_keys_triton`` and score queries with the tiled BF16
        Tensor-Core kernel ``block_scores_prefill_triton``.
        """
        geometry = self.geometry
        rows = self.cache.groups[0].slab_ids.shape[0]
        queries = index_query.shape[0]
        if (
            self.queries_per_row is not None
            or rows == queries
            or (rows == 1 and queries <= _FUSED_TAIL_QUERIES)
        ):
            if self.page_rows is None:
                base_pages = index_page_rows(self.cache, rows, self.num_blocks, geometry.block)
                if self.queries_per_row is not None:
                    self.page_rows = self._per_query(base_pages)
                elif rows == 1 and queries > 1:
                    self.page_rows = base_pages.expand(queries, -1).contiguous()
                else:
                    self.page_rows = base_pages
            scores = block_scores(
                self.cache.index_rows, self.page_rows, layer, index_query, self.positions,
                norm_weight, eps, block_cos, block_sin, geometry.block,
            )
            return select_from_scores(
                scores, self.positions, geometry.block, geometry.top_blocks, sorted=sorted
            )
        if self.page_rows is None:
            self.page_rows = index_page_rows(self.cache, rows, self.num_blocks, geometry.block)
        keys = block_keys_triton(
            self.cache.index_rows,
            self.page_rows,
            layer,
            self.num_blocks,
            norm_weight,
            eps,
            block_cos,
            block_sin,
            geometry.block,
        )
        if rows == 1:
            scale = 1.0 / math.sqrt(keys.shape[-1])
            top = min(geometry.top_blocks, self.num_blocks)
            step = (
                queries
                if self.num_blocks == 0
                else max(64, (_PREFILL_SCORE_CHUNK_ELEMS // self.num_blocks) // 64 * 64)
            )
            if queries <= step:
                scores = block_scores_prefill_triton(
                    index_query, keys, self.positions, geometry.block, scale
                )
                return select_from_scores(
                    scores, self.positions, geometry.block, geometry.top_blocks, sorted=sorted
                )
            chunks = []
            for start in range(0, queries, step):
                end = min(queries, start + step)
                scores = block_scores_prefill_triton(
                    index_query[start:end], keys, self.positions[start:end], geometry.block, scale
                )
                chunks.append(torch.topk(scores, top, dim=-1, sorted=sorted).indices)
            complete = torch.div(self.positions + 1, geometry.block, rounding_mode="floor")
            return torch.cat(chunks), torch.clamp(complete, max=top)
        return select_blocks(index_query, keys, self.positions, geometry)

    def run(
        self,
        layer: int,
        query: Tensor,
        index_query: Tensor | None,
        norm_weight: Tensor,
        eps: float,
        block_cos: Tensor,
        block_sin: Tensor,
    ) -> Tensor:
        """query [N, H, D]; index_query [N, H_idx, d] (or None when dense). Returns [N, H, D]."""
        geometry = self.geometry
        if self.is_dense_qsa:
            selected = (
                torch.arange(self.top, device=query.device)
                .unsqueeze(0)
                .expand(query.shape[0], -1)
            )
            counts = torch.div(
                self.positions + 1, geometry.block, rounding_mode="floor"
            ).clamp(max=self.top)
        else:
            assert index_query is not None
            selected, counts = self.select(
                layer, index_query, norm_weight, eps, block_cos, block_sin
            )
        layer_pages = layer * geometry.pages_per_unit
        if self.graph is None:
            indptr, base, last = sparse_pages(
                self.cache, selected, counts, self.positions, geometry
            )
            pages = base + layer_pages
            wrapper = self.eager_wrapper
            _plan(wrapper, indptr, pages, last, geometry)
        else:
            buffers = self.graph
            sparse_pages(
                self.cache, selected, counts, self.positions, geometry,
                out_indptr=buffers.indptr,
                out_indices=buffers.base,
                out_last=buffers.last,
            )
            torch.add(buffers.base, layer_pages, out=buffers.pages)
            wrapper = buffers.wrapper
        return wrapper.run(query, (self.keys4, self.values4))

    def decode_gated(
        self,
        layer: int,
        query: Tensor,
        gate: Tensor,
        index_query: Tensor | None,
        norm_weight: Tensor,
        eps: float,
        block_cos: Tensor,
        block_sin: Tensor,
        *,
        pdl: bool,
    ) -> Tensor:
        """Split-KV decode (qsa_decode.py), one query per cache row (T per row when verifying):
        query and gate [N, H, D] give ``attention(query) * sigmoid(gate)`` [N, H * D]. Reads the
        selected blocks straight from the 128-token KV units: no per-layer page list and no
        FlashInfer plan. A verify query reads its own row's units up to its own position."""
        geometry = self.geometry
        rows = self.cache.groups[0].slab_ids.shape[0]
        if query.shape[0] != self.decode_queries:
            raise ValueError("split QSA decode takes one query per cache row (T when verifying)")
        if self.is_dense_qsa:
            selected = None
        else:
            assert index_query is not None
            selected, _ = self.select(
                layer, index_query, norm_weight, eps, block_cos, block_sin, sorted=False
            )
        if self.units is None:
            self.units = self._per_query(
                unit_rows(self.cache, rows, self.num_blocks, geometry.block)
            ).contiguous()
        return qsa_decode(
            query,
            gate,
            self.cache.keys,
            self.cache.values,
            self.units,
            layer,
            selected,
            self.positions,
            scale=geometry.softmax_scale,
            block=geometry.block,
            pdl=pdl,
            dense=self.is_dense_qsa,
            top=self.top,
        )


@dataclass(frozen=True, slots=True)
class QsaPromptPart:
    """One selector of a prompt forward's sparse queries: its run (cache rows and
    device positions), the same positions on the host, and its block rotary."""

    run: QsaSparseRun
    host_positions: tuple[int, ...]
    rotary: tuple[Tensor, Tensor]


class QsaPromptRun:
    """Every QSA query of one packed prompt forward under one FlashInfer plan.

    The parts' queries are laid end to end in part order. A query's page-list length
    depends only on its position, so the CSR is computed on the host
    (:func:`stack_page_lists`) and planned once per forward. Each layer selects
    blocks per part and rewrites the page ids in place (as the dense prefill plan
    does), so no layer copies anything from the device to the host.
    """

    def __init__(self, parts: list[QsaPromptPart], geometry: QsaGeometry, wrapper: Any) -> None:
        if not parts:
            raise ValueError("a QSA prompt run needs at least one part")
        if any(part.run.positions.numel() != len(part.host_positions) for part in parts):
            raise ValueError("QSA part's host and device positions disagree")
        self.parts, self.geometry, self.wrapper = parts, geometry, wrapper
        self.lists = stack_page_lists(
            [(part.host_positions, part.run.top) for part in parts], geometry.block
        )
        device = parts[0].run.positions.device
        self.pages = torch.empty(self.lists.entries, dtype=torch.int32, device=device)
        self.indptr_device = self.lists.indptr.to(device=device)
        _plan(wrapper, self.lists.indptr, self.pages, self.lists.last, geometry)
        self.keys4, self.values4 = parts[0].run.keys4, parts[0].run.values4

    def run(
        self, layer: int, query: Tensor, index_query: Tensor, norm_weight: Tensor, eps: float
    ) -> Tensor:
        """query [N, H, D]; index_query [N, H_idx, d] in part order. Returns [N, H, D]."""
        lists = self.lists
        if query.shape[0] != lists.queries:
            raise ValueError("QSA prompt queries disagree with the planned parts")
        geometry = self.geometry
        layer_pages = layer * geometry.pages_per_unit
        for part, (first, stop) in zip(self.parts, lists.query_spans, strict=True):
            run = part.run
            selected, _ = run.select(
                layer, index_query[first:stop], norm_weight, eps, *part.rotary
            )
            if run.units is None:
                rows = run.cache.groups[0].slab_ids.shape[0]
                run.units = unit_rows(run.cache, rows, run.num_blocks, geometry.block)
            sparse_pages_to_csr_triton(
                self.pages,
                self.indptr_device,
                selected,
                run.positions,
                run.units,
                layer_pages,
                geometry.block,
                geometry.pages_per_unit,
                query_offset=first,
            )
        return self.wrapper.run(query, (self.keys4, self.values4))


@dataclass(slots=True)
class _GraphBuffers:
    wrapper: Any
    indptr: Tensor
    base: Tensor
    pages: Tensor
    last: Tensor


def graph_buffers(
    batch: int, num_blocks: int, geometry: QsaGeometry, workspace: Tensor
) -> _GraphBuffers:
    """Fixed CSR buffers and a once-planned no-split FA2 decode wrapper."""
    device = workspace.device
    top = min(geometry.top_blocks, num_blocks)
    capacity = batch * (top + 1) + 1
    indptr = torch.arange(batch + 1, dtype=torch.int32, device=device)
    base = torch.zeros(capacity, dtype=torch.int32, device=device)
    pages = torch.zeros_like(base)
    last = torch.ones(batch, dtype=torch.int32, device=device)
    wrapper = _decode_wrapper(workspace, (indptr, pages, last))
    _plan(wrapper, indptr, pages, last, geometry, non_blocking=False)
    return _GraphBuffers(wrapper, indptr, base, pages, last)


__all__ = [
    "QsaGeometry",
    "QsaPromptPart",
    "QsaPromptRun",
    "QsaSparseRun",
    "apply_partial_rotary",
    "block_keys",
    "graph_buffers",
    "kv_page_views",
    "rms_norm_one_centered",
    "select_blocks",
    "sigmoid_gate",
    "sparse_pages",
]

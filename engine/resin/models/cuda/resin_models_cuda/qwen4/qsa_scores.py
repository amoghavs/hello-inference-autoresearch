"""Fused QSA block scores for decode (one query per cache row).

``attention.block_keys`` + ``indexing.select_blocks`` build every block key of the
whole graph width with ~25 PyTorch ops over [rows, width / 4, 128] tensors: gather
the four index keys of each block, FP32 mean, one-centered RMSNorm, partial rotary,
then a batched matmul with the index queries. Decode graphs are captured at the
context limit (40,960 tokens), so each full-attention layer reads and rewrites
10,240 blocks per row whatever the row's real length.

``block_scores`` does the same math in one kernel per (block tile, row): it reads
the four raw keys of each *complete* block (tiles past the row's complete blocks
only write -inf), rounds to BF16 where the reference rounds (pooled key, normed key,
both rotary products and their sum), and scores ``sum_h relu(q_h . k) / sqrt(d)``
in FP32. ``torch.topk`` then picks the blocks exactly as ``select_blocks`` does.

Index keys of one 128-token page sit in consecutive rows of ``index_rows``:
``index_key_rows(layer, t) == page_rows[t // 128] + layer * 128 + t % 128``, where
``page_rows`` holds ``index_key_rows(0, page start)`` (``index_page_rows``).

On CPU tensors the same math runs as PyTorch ops (``block_scores_reference``); the
CUDA runner always takes the Triton kernel.
"""

# No `from __future__ import annotations`: Triton's constexpr parser evaluates annotations.
import math
from typing import Any

import torch
import triton
import triton.language as tl
from torch import Tensor

PAGE_TOKENS = 128
_TILE = 16  # blocks per program
_PREFILL_BLOCK_Q = 64
_PREFILL_BLOCK_NB = 64


@triton.jit
def _block_scores_kernel(
    index_rows,
    page_rows,
    page_rows_stride,
    layer_rows,
    queries,
    positions,
    norm_weight,
    cos,
    sin,
    scores,
    num_blocks,
    eps,
    scale,
    BLOCK: tl.constexpr,
    PAGE: tl.constexpr,
    DIM: tl.constexpr,
    ROTARY: tl.constexpr,
    HEADS: tl.constexpr,
    TILE: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tl.program_id(1)
    blocks = tile * TILE + tl.arange(0, TILE)
    complete = (tl.load(positions + row) + 1) // BLOCK
    live = blocks < complete
    result = tl.full([TILE], float("-inf"), dtype=tl.float32)
    if tile * TILE < complete:
        dims = tl.arange(0, DIM)
        half = ROTARY // 2
        partner = tl.where(dims < half, dims + half, tl.where(dims < ROTARY, dims - half, dims))
        sign = tl.where(dims < half, -1.0, 1.0)
        pooled = tl.zeros([TILE, DIM], dtype=tl.float32)
        pooled_partner = tl.zeros([TILE, DIM], dtype=tl.float32)
        for offset in tl.static_range(BLOCK):
            token = blocks * BLOCK + offset
            base = tl.load(page_rows + row * page_rows_stride + token // PAGE, mask=live, other=0)
            address = index_rows + (base + layer_rows + token % PAGE)[:, None] * DIM
            pooled += tl.load(address + dims[None, :], mask=live[:, None], other=0.0).to(
                tl.float32
            )
            pooled_partner += tl.load(
                address + partner[None, :], mask=live[:, None], other=0.0
            ).to(tl.float32)
        pooled = (pooled / BLOCK).to(tl.bfloat16).to(tl.float32)
        pooled_partner = (pooled_partner / BLOCK).to(tl.bfloat16).to(tl.float32)
        inverse = tl.rsqrt(tl.sum(pooled * pooled, axis=1) / DIM + eps)
        weight = 1.0 + tl.load(norm_weight + dims).to(tl.float32)
        weight_partner = 1.0 + tl.load(norm_weight + partner).to(tl.float32)
        normed = (pooled * inverse[:, None] * weight[None, :]).to(tl.bfloat16).to(tl.float32)
        normed_partner = (
            (pooled_partner * inverse[:, None] * weight_partner[None, :])
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        rotated_dims = dims < ROTARY
        angle_mask = live[:, None] & rotated_dims[None, :]
        angle = blocks[:, None] * ROTARY + dims[None, :]
        c = tl.load(cos + angle, mask=angle_mask, other=0.0).to(tl.float32)
        s = tl.load(sin + angle, mask=angle_mask, other=0.0).to(tl.float32)
        first = (normed * c).to(tl.bfloat16).to(tl.float32)
        second = (sign[None, :] * normed_partner * s).to(tl.bfloat16).to(tl.float32)
        rotated = (first + second).to(tl.bfloat16).to(tl.float32)
        key = tl.where(rotated_dims[None, :], rotated, normed)
        total = tl.zeros([TILE], dtype=tl.float32)
        for head in tl.static_range(HEADS):
            query = tl.load(queries + (row * HEADS + head) * DIM + dims).to(tl.float32)
            total += tl.maximum(tl.sum(key * query[None, :], axis=1), 0.0)
        result = tl.where(live, total * scale, float("-inf"))
    tl.store(scores + row * num_blocks + blocks, result, mask=blocks < num_blocks)


def index_page_rows(cache: Any, rows: int, num_blocks: int, block: int) -> Tensor:
    """[rows, pages] first ``index_rows`` row of layer 0's keys in each 128-token page."""
    pages = -(-num_blocks * block // PAGE_TOKENS)
    device = cache.index_rows.device
    starts = torch.arange(pages, device=device) * PAGE_TOKENS
    return cache.index_key_rows(0, starts.expand(rows, -1)).contiguous()


def block_scores_reference(
    index_rows: Tensor,
    page_rows: Tensor,
    layer: int,
    queries: Tensor,
    positions: Tensor,
    norm_weight: Tensor,
    eps: float,
    cos: Tensor,
    sin: Tensor,
    block: int,
) -> Tensor:
    """PyTorch form of ``block_scores`` (``block_keys`` + ``select_blocks`` math)."""
    rows = queries.shape[0]
    num_blocks, rotary = cos.shape
    tokens = torch.arange(num_blocks * block, device=queries.device)
    address = page_rows[:, tokens // PAGE_TOKENS] + layer * PAGE_TOKENS + tokens % PAGE_TOKENS
    raw = index_rows[address]
    pooled = raw.view(rows, num_blocks, block, -1).float().mean(2).to(raw.dtype)
    normalized = pooled.float() * torch.rsqrt(pooled.float().square().mean(-1, keepdim=True) + eps)
    normed = (normalized * (1.0 + norm_weight.float())).to(pooled.dtype)
    head, rest = normed[..., :rotary], normed[..., rotary:]
    first, second = head.chunk(2, dim=-1)
    turned = torch.cat((-second, first), dim=-1)
    keys = torch.cat((head * cos + turned * sin, rest), dim=-1)
    scores = torch.bmm(queries.float(), keys.float().transpose(1, 2))
    scores = torch.relu(scores).sum(1) * (1.0 / math.sqrt(keys.shape[-1]))
    complete = torch.div(positions + 1, block, rounding_mode="floor")
    valid = torch.arange(num_blocks, device=queries.device) < complete[:, None]
    return torch.where(valid, scores, float("-inf"))


def block_scores(
    index_rows: Tensor,
    page_rows: Tensor,
    layer: int,
    queries: Tensor,
    positions: Tensor,
    norm_weight: Tensor,
    eps: float,
    cos: Tensor,
    sin: Tensor,
    block: int,
) -> Tensor:
    """[rows, num_blocks] FP32 block scores, -inf past each row's complete blocks.

    ``queries`` [rows, heads, dim] normalized, rotated index queries (one per cache
    row); ``positions`` [rows]; ``cos``/``sin`` [num_blocks, rotary] at block starts.
    """
    if not queries.is_cuda:
        return block_scores_reference(
            index_rows, page_rows, layer, queries, positions, norm_weight, eps, cos, sin, block
        )
    rows, heads, dim = queries.shape
    num_blocks, rotary = cos.shape
    if PAGE_TOKENS % block or dim & (dim - 1) or rotary % 2 or rotary > dim:
        raise ValueError(f"unsupported QSA geometry block={block} dim={dim} rotary={rotary}")
    if index_rows.shape[-1] != dim or norm_weight.numel() != dim:
        raise ValueError("index rows, queries and norm weight disagree on the index dim")
    for name, tensor in (("queries", queries), ("cos", cos), ("sin", sin)):
        if tensor.dtype != torch.bfloat16 or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous BF16")
    if page_rows.shape[0] != rows or page_rows.stride(-1) != 1:
        raise ValueError("page_rows must be [rows, pages] with unit column stride")
    if page_rows.shape[1] * PAGE_TOKENS < num_blocks * block:
        raise ValueError("page_rows does not cover the block range")
    if positions.shape != (rows,):
        raise ValueError("one position per query row")
    scores = torch.empty((rows, num_blocks), dtype=torch.float32, device=queries.device)
    grid = (triton.cdiv(num_blocks, _TILE), rows)
    _block_scores_kernel[grid](
        index_rows,
        page_rows,
        page_rows.stride(0),
        layer * PAGE_TOKENS,
        queries,
        positions,
        norm_weight,
        cos,
        sin,
        scores,
        num_blocks,
        eps,
        1.0 / math.sqrt(dim),
        BLOCK=block,
        PAGE=PAGE_TOKENS,
        DIM=dim,
        ROTARY=rotary,
        HEADS=heads,
        TILE=_TILE,
        num_warps=4,
    )
    return scores


def select_from_scores(
    scores: Tensor, positions: Tensor, block: int, top_blocks: int, *, sorted: bool = True
) -> tuple[Tensor, Tensor]:
    """``select_blocks``'s top-k on precomputed scores: (block ids [N, k], counts [N])."""
    top = min(top_blocks, scores.shape[1])
    complete = torch.div(positions + 1, block, rounding_mode="floor")
    return torch.topk(scores, top, dim=-1, sorted=sorted).indices, torch.clamp(complete, max=top)


@triton.jit
def _block_keys_kernel(
    index_rows,
    page_rows,
    page_rows_stride,
    layer_rows,
    norm_weight,
    cos,
    cos_stride,
    sin,
    sin_stride,
    out,
    num_blocks,
    eps,
    BLOCK: tl.constexpr,
    PAGE: tl.constexpr,
    DIM: tl.constexpr,
    ROTARY: tl.constexpr,
    TILE: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tl.program_id(1)
    blocks = tile * TILE + tl.arange(0, TILE)
    live = blocks < num_blocks
    dims = tl.arange(0, DIM)
    half = ROTARY // 2
    partner = tl.where(dims < half, dims + half, tl.where(dims < ROTARY, dims - half, dims))
    sign = tl.where(dims < half, -1.0, 1.0)
    pooled = tl.zeros([TILE, DIM], dtype=tl.float32)
    pooled_partner = tl.zeros([TILE, DIM], dtype=tl.float32)
    for offset in tl.static_range(BLOCK):
        token = blocks * BLOCK + offset
        base = tl.load(
            page_rows + row.to(tl.int64) * page_rows_stride + token // PAGE,
            mask=live,
            other=0,
        ).to(tl.int64)
        address = index_rows + (base + layer_rows + token % PAGE)[:, None] * DIM
        pooled += tl.load(address + dims[None, :], mask=live[:, None], other=0.0).to(tl.float32)
        pooled_partner += tl.load(address + partner[None, :], mask=live[:, None], other=0.0).to(
            tl.float32
        )
    pooled = (pooled / BLOCK).to(tl.bfloat16).to(tl.float32)
    pooled_partner = (pooled_partner / BLOCK).to(tl.bfloat16).to(tl.float32)
    inverse = tl.rsqrt(tl.sum(pooled * pooled, axis=1) / DIM + eps)
    weight = 1.0 + tl.load(norm_weight + dims).to(tl.float32)
    weight_partner = 1.0 + tl.load(norm_weight + partner).to(tl.float32)
    normed = (pooled * inverse[:, None] * weight[None, :]).to(tl.bfloat16).to(tl.float32)
    normed_partner = (
        (pooled_partner * inverse[:, None] * weight_partner[None, :]).to(tl.bfloat16).to(tl.float32)
    )
    rotated_dims = dims < ROTARY
    angle_mask = live[:, None] & rotated_dims[None, :]
    blocks_i64 = blocks.to(tl.int64)
    c = tl.load(
        cos + blocks_i64[:, None] * cos_stride + dims[None, :], mask=angle_mask, other=0.0
    ).to(tl.float32)
    s = tl.load(
        sin + blocks_i64[:, None] * sin_stride + dims[None, :], mask=angle_mask, other=0.0
    ).to(tl.float32)
    first = (normed * c).to(tl.bfloat16).to(tl.float32)
    second = (sign[None, :] * normed_partner * s).to(tl.bfloat16).to(tl.float32)
    rotated = (first + second).to(tl.bfloat16).to(tl.float32)
    key = tl.where(rotated_dims[None, :], rotated, normed).to(tl.bfloat16)
    out_offset = (row.to(tl.int64) * num_blocks + blocks_i64)[:, None] * DIM + dims[None, :]
    tl.store(out + out_offset, key, mask=live[:, None])


def block_keys_reference(
    index_rows: Tensor,
    page_rows: Tensor,
    layer: int,
    num_blocks: int,
    norm_weight: Tensor,
    eps: float,
    cos: Tensor,
    sin: Tensor,
    block: int,
) -> Tensor:
    """PyTorch reference for ``block_keys_triton`` (exact ``attention.block_keys`` math)."""
    rows = page_rows.shape[0]
    dim = index_rows.shape[-1]
    if rows == 0 or num_blocks == 0:
        return torch.empty((rows, num_blocks, dim), dtype=index_rows.dtype, device=index_rows.device)
    rotary = cos.shape[-1]
    tokens = torch.arange(num_blocks * block, device=index_rows.device)
    address = page_rows[:, tokens // PAGE_TOKENS] + layer * PAGE_TOKENS + tokens % PAGE_TOKENS
    raw = index_rows[address]
    pooled = raw.view(rows, num_blocks, block, dim).float().mean(2).to(raw.dtype)
    normalized = pooled.float() * torch.rsqrt(
        pooled.float().square().mean(-1, keepdim=True) + eps
    )
    normed = (normalized * (1.0 + norm_weight.float())).to(pooled.dtype)
    head, rest = normed[..., :rotary], normed[..., rotary:]
    first, second = head.chunk(2, dim=-1)
    turned = torch.cat((-second, first), dim=-1)
    c, s = cos[:num_blocks], sin[:num_blocks]
    return torch.cat((head * c + turned * s, rest), dim=-1)


def block_keys_triton(
    index_rows: Tensor,
    page_rows: Tensor,
    layer: int,
    num_blocks: int,
    norm_weight: Tensor,
    eps: float,
    cos: Tensor,
    sin: Tensor,
    block: int,
) -> Tensor:
    """[rows, num_blocks, dim] BF16 pooled, RMS-normalized, partial-RoPE block keys."""
    if num_blocks < 0:
        raise ValueError(f"num_blocks must be non-negative, got {num_blocks}")
    rows = page_rows.shape[0]
    dim = index_rows.shape[-1]
    if rows == 0 or num_blocks == 0:
        return torch.empty((rows, num_blocks, dim), dtype=index_rows.dtype, device=index_rows.device)
    if not index_rows.is_cuda:
        return block_keys_reference(
            index_rows, page_rows, layer, num_blocks, norm_weight, eps, cos, sin, block
        )
    rotary = cos.shape[-1]
    if PAGE_TOKENS % block or dim & (dim - 1) or rotary % 2 or rotary > dim:
        raise ValueError(f"unsupported QSA geometry block={block} dim={dim} rotary={rotary}")
    if norm_weight.numel() != dim:
        raise ValueError("index rows and norm weight disagree on the index dim")
    if (
        index_rows.dtype != torch.bfloat16
        or index_rows.stride(-1) != 1
        or index_rows.stride(0) != dim
    ):
        raise ValueError("index_rows must be contiguous BF16 [N, dim]")
    if cos.dtype != torch.bfloat16 or sin.dtype != torch.bfloat16:
        raise ValueError("cos and sin must be BF16")
    if cos.shape[0] < num_blocks or sin.shape[0] < num_blocks or sin.shape[-1] != rotary:
        raise ValueError("cos and sin must cover [num_blocks, rotary]")
    if cos.stride(-1) != 1:
        cos = cos.contiguous()
    if sin.stride(-1) != 1:
        sin = sin.contiguous()
    if not norm_weight.is_contiguous():
        norm_weight = norm_weight.contiguous()
    if page_rows.ndim != 2 or page_rows.stride(-1) != 1:
        raise ValueError("page_rows must be [rows, pages] with unit column stride")
    if page_rows.shape[1] * PAGE_TOKENS < num_blocks * block:
        raise ValueError("page_rows does not cover the block range")
    out = torch.empty((rows, num_blocks, dim), dtype=torch.bfloat16, device=index_rows.device)
    grid = (triton.cdiv(num_blocks, _TILE), rows)
    _block_keys_kernel[grid](
        index_rows,
        page_rows,
        page_rows.stride(0),
        layer * PAGE_TOKENS,
        norm_weight,
        cos,
        cos.stride(0),
        sin,
        sin.stride(0),
        out,
        num_blocks,
        eps,
        BLOCK=block,
        PAGE=PAGE_TOKENS,
        DIM=dim,
        ROTARY=rotary,
        TILE=_TILE,
        num_warps=4,
    )
    return out


@triton.jit
def _block_scores_prefill_kernel(
    queries,
    stride_qq,
    stride_qh,
    block_keys,
    stride_kb,
    positions,
    scores,
    num_queries,
    num_blocks,
    scale,
    BLOCK: tl.constexpr,
    DIM: tl.constexpr,
    HEADS: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_NB: tl.constexpr,
):
    pid_q = tl.program_id(0)
    pid_nb = tl.program_id(1)
    q_offs = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    nb_offs = pid_nb * BLOCK_NB + tl.arange(0, BLOCK_NB)
    q_mask = q_offs < num_queries
    nb_mask = nb_offs < num_blocks

    pos = tl.load(positions + q_offs, mask=q_mask, other=0).to(tl.int32)
    complete = tl.where(q_mask, (pos + 1) // BLOCK, 0)
    max_complete = tl.max(complete, axis=0)
    nb_start = pid_nb * BLOCK_NB
    out_ptrs = scores + q_offs.to(tl.int64)[:, None] * num_blocks + nb_offs.to(tl.int64)[None, :]
    out_mask = q_mask[:, None] & nb_mask[None, :]
    if nb_start < max_complete:
        d_offs = tl.arange(0, DIM)
        k = tl.load(
            block_keys + nb_offs.to(tl.int64)[:, None] * stride_kb + d_offs[None, :],
            mask=nb_mask[:, None],
            other=0.0,
        )
        k_t = tl.trans(k)
        acc = tl.zeros([BLOCK_Q, BLOCK_NB], dtype=tl.float32)
        q_base = queries + q_offs.to(tl.int64)[:, None] * stride_qq + d_offs[None, :]
        for head in tl.static_range(HEADS):
            q_h = tl.load(q_base + head * stride_qh, mask=q_mask[:, None], other=0.0)
            dot = tl.dot(q_h, k_t, out_dtype=tl.float32)
            acc += tl.maximum(dot, 0.0)
        valid = nb_offs[None, :] < complete[:, None]
        result = tl.where(valid, acc * scale, float("-inf"))
        tl.store(out_ptrs, result, mask=out_mask)
    else:
        tl.store(
            out_ptrs,
            tl.full([BLOCK_Q, BLOCK_NB], float("-inf"), dtype=tl.float32),
            mask=out_mask,
        )


def block_scores_prefill_reference(
    queries: Tensor,
    block_keys: Tensor,
    positions: Tensor,
    block: int,
    scale: float | None = None,
) -> Tensor:
    """PyTorch reference for ``block_scores_prefill_triton`` (single cache row)."""
    keys_2d = block_keys[0] if block_keys.ndim == 3 else block_keys
    num_queries, _, dim = queries.shape
    num_blocks = keys_2d.shape[0]
    if scale is None:
        scale = 1.0 / math.sqrt(dim)
    if num_queries == 0 or num_blocks == 0:
        return torch.empty((num_queries, num_blocks), dtype=torch.float32, device=queries.device)
    scores = torch.matmul(queries.float(), keys_2d.float().t())
    scores = torch.relu(scores).sum(1) * scale
    complete = torch.div(positions.long() + 1, block, rounding_mode="floor")
    valid = torch.arange(num_blocks, device=queries.device) < complete[:, None]
    return torch.where(valid, scores, float("-inf"))


def block_scores_prefill_triton(
    queries: Tensor,
    block_keys: Tensor,
    positions: Tensor,
    block: int,
    scale: float | None = None,
) -> Tensor:
    """[Q, NB] FP32 block scores for a single-row prompt part using BF16 Tensor Cores.

    ``queries`` [Q, H_idx, D] BF16; ``block_keys`` [1, NB, D] or [NB, D] BF16;
    ``positions`` [Q]. Fuses ReLU, head summation, scaling and causal masking in
    registers without materializing the [Q, H_idx, NB] FP32 intermediate.
    """
    if block_keys.ndim == 3:
        if block_keys.shape[0] != 1:
            raise ValueError("block_scores_prefill_triton expects rows == 1 (keys [1, NB, D] or [NB, D])")
        keys_2d = block_keys[0]
    elif block_keys.ndim == 2:
        keys_2d = block_keys
    else:
        raise ValueError("block_keys must be [1, NB, D] or [NB, D]")
    if queries.ndim != 3:
        raise ValueError("queries must be [Q, H_idx, D]")
    num_queries, heads, dim = queries.shape
    num_blocks, key_dim = keys_2d.shape
    if key_dim != dim:
        raise ValueError("queries and block_keys disagree on the index dim")
    if positions.shape != (num_queries,):
        raise ValueError("one position per query")
    if scale is None:
        scale = 1.0 / math.sqrt(dim)
    if num_queries == 0 or num_blocks == 0:
        return torch.empty((num_queries, num_blocks), dtype=torch.float32, device=queries.device)
    if (
        not queries.is_cuda
        or queries.dtype != torch.bfloat16
        or keys_2d.dtype != torch.bfloat16
        or dim < 16
        or (dim & (dim - 1)) != 0
    ):
        return block_scores_prefill_reference(queries, keys_2d, positions, block, scale)
    if queries.stride(-1) != 1:
        queries = queries.contiguous()
    if keys_2d.stride(-1) != 1:
        keys_2d = keys_2d.contiguous()
    if not positions.is_contiguous():
        positions = positions.contiguous()
    scores = torch.empty((num_queries, num_blocks), dtype=torch.float32, device=queries.device)
    grid = (
        triton.cdiv(num_queries, _PREFILL_BLOCK_Q),
        triton.cdiv(num_blocks, _PREFILL_BLOCK_NB),
    )
    _block_scores_prefill_kernel[grid](
        queries,
        queries.stride(0),
        queries.stride(1),
        keys_2d,
        keys_2d.stride(0),
        positions,
        scores,
        num_queries,
        num_blocks,
        scale,
        BLOCK=block,
        DIM=dim,
        HEADS=heads,
        BLOCK_Q=_PREFILL_BLOCK_Q,
        BLOCK_NB=_PREFILL_BLOCK_NB,
        num_warps=4,
    )
    return scores


__all__ = [
    "PAGE_TOKENS",
    "block_keys_reference",
    "block_keys_triton",
    "block_scores",
    "block_scores_prefill_reference",
    "block_scores_prefill_triton",
    "block_scores_reference",
    "index_page_rows",
    "select_from_scores",
]

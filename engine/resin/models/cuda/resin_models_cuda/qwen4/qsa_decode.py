"""Split-KV QSA decode attention with the sigmoid output gate (RESIN_QWEN4_QSA_DECODE=split).

The FlashInfer path (``attention.QsaSparseRun.run``) turns each layer's selected block
ids into a CSR of 4-token pages (``indexing.sparse_pages``: about 15 PyTorch launches
per layer), then runs FA2's paged decode with split-KV disabled (the decode graph plans
once, so it cannot re-split per step): one program per (row, KV head), 2 programs at
batch 1 on 132 SMs. The model then multiplies by ``sigmoid(gate)`` in two more launches.

Here two kernels do the same per layer:

1. ``_qsa_split_kernel``, one program per (row, KV head, split): the row's entries are
   its selected blocks (the first ``min(complete, top)`` ids of ``selected``) then the
   tail block of ``(position + 1) % 4`` tokens; each program reads ``split_entries`` of
   them straight from the 128-token KV units through ``units`` (layer 0's unit of each
   page; the layer adds its index, as ``sparse_pages`` does), scores the 8 query heads
   of its KV head (Q.K^T in FP32, BF16 operands), and keeps an online softmax in FP32
   with P rounded to the KV dtype for the P.V product (as FA2). It writes the split's
   normalized FP32 output and its log-sum-exp.
2. ``_qsa_merge_kernel``, one program per (row, head, 32 dims): merges the splits by
   log-sum-exp in FP32, rounds the attention output to BF16 (FlashInfer's output
   dtype), multiplies by the BF16-rounded ``sigmoid(gate)`` and rounds once more,
   exactly the model's ``output * torch.sigmoid(gate)`` on BF16 tensors.

The split count depends only on the batch, the KV heads and the selection width, so a
CUDA graph captures one launch configuration per shape. Kernel sources take no
postponed annotations: Triton's interpreter reads constexpr parameters from evaluated
annotations (tests run them on the CPU).
"""

import os

import torch
import triton
import triton.language as tl
from torch import Tensor

MODE_ENV = "RESIN_QWEN4_QSA_DECODE"
MODES = ("flashinfer", "split")
PAGE_TOKENS = 128
ENTRIES = 8  # 4-token entries per inner step: 32 tokens, the N of each tl.dot
QUERY_ROWS = 16  # tl.dot needs 16 rows; a KV head's 8 query heads are padded by masking
TARGET_PROGRAMS = 264  # two per SM on an H200 (132 SMs)
# Split kernel (num_warps, pipelined gather stages) by batch: one step per program at small batches, several at large.
SMALL_BATCH = 2
SMALL_BATCH_CONFIG = (8, 1)
LARGE_BATCH_CONFIG = (4, 2)
MERGE_SLICE = 32  # head dims per merge program: [<=128 splits, 32] FP32 partials, <= 64 registers at 2 warps
# Kernels launched with PDL, each with the names it may load before its gdc_wait (weights only; qwen4/pdl.py).
PDL_KERNELS = {"_qsa_split_kernel": (), "_qsa_merge_kernel": ()}


def decode_mode() -> str:
    """The QSA decode attention chosen by RESIN_QWEN4_QSA_DECODE (unset: "flashinfer"); unknown values are errors."""
    mode = os.environ.get(MODE_ENV, "flashinfer")
    if mode not in MODES:
        raise ValueError(f"{MODE_ENV}={mode!r}: expected one of {MODES}")
    return mode


MAX_ROWS_ENV = "RESIN_QWEN4_QSA_SPLIT_MAX_ROWS"


def split_max_rows() -> int | None:
    """The largest decode batch the split kernels take (larger ones use FlashInfer); None (unset) = every batch.
    A value that is not a positive integer is an error."""
    raw = os.environ.get(MAX_ROWS_ENV)
    if raw is None:
        return None
    if not raw.isdigit() or int(raw) < 1:
        raise ValueError(f"{MAX_ROWS_ENV}={raw!r}: expected a positive integer")
    return int(raw)


@triton.jit
def _qsa_split_kernel(
    query,
    keys,
    values,
    units,
    units_stride,
    selected,
    selected_stride,
    positions,
    part_out,
    part_lse,
    layer,
    scale,
    unit_stride,
    token_stride,
    HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    PAGE: tl.constexpr,
    TOP: tl.constexpr,
    SPLITS: tl.constexpr,
    SPLIT_ENTRIES: tl.constexpr,
    ENTRIES: tl.constexpr,
    QUERY_ROWS: tl.constexpr,
    STAGES: tl.constexpr,
    USE_PDL: tl.constexpr,
    DENSE: tl.constexpr,
):
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split = tl.program_id(2)
    group = HEADS // KV_HEADS
    heads = tl.arange(0, QUERY_ROWS)
    head_ok = heads < group
    dims = tl.arange(0, DIM)
    lanes = tl.arange(0, ENTRIES * BLOCK)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    reach = tl.load(positions + row) + 1
    complete = reach // BLOCK
    tail = reach % BLOCK
    count = tl.minimum(complete, TOP)
    entries = count + (tail > 0).to(count.dtype)
    first = split * SPLIT_ENTRIES
    stop = tl.minimum(first + SPLIT_ENTRIES, entries)
    token_stop = tl.minimum(reach, stop * BLOCK)
    query_rows = row * HEADS + kv_head * group + heads
    q = tl.load(query + query_rows[:, None] * DIM + dims[None, :], mask=head_ok[:, None], other=0.0)
    m_i = tl.full([QUERY_ROWS], float("-inf"), tl.float32)
    l_i = tl.zeros([QUERY_ROWS], tl.float32)
    acc = tl.zeros([QUERY_ROWS, DIM], tl.float32)
    # Every step starts below `stop`, so its entry `start` holds at least one token and m_new is finite. A loop
    # without branches lets Triton pipeline the gathers over STAGES steps.
    for start in tl.range(first, stop, ENTRIES, num_stages=STAGES):
        if DENSE:
            # ENTRIES * BLOCK (32) contiguous tokens sit inside one PAGE (128)-token KV unit:
            # one scalar unit load per step and 100% coalesced sequential KV reads.
            base_token = start * BLOCK
            token = base_token + lanes
            valid = token < token_stop
            unit = tl.load(units + row * units_stride + base_token // PAGE) + layer
            address = unit.to(tl.int64) * unit_stride + (base_token % PAGE + lanes) * token_stride + kv_head * DIM
        else:
            entry = start + lanes // BLOCK
            offset = lanes % BLOCK
            chosen = entry < count
            block = tl.load(selected + row * selected_stride + entry, mask=chosen, other=0)
            block = tl.where(chosen, block, complete)  # the entry after the selected ones is the tail
            valid = (entry < stop) & (chosen | (offset < tail))
            token = block * BLOCK + offset
            unit = tl.load(units + row * units_stride + token // PAGE, mask=valid, other=0) + layer
            address = unit.to(tl.int64) * unit_stride + (token % PAGE) * token_stride + kv_head * DIM
        k = tl.load(keys + address[:, None] + dims[None, :], mask=valid[:, None], other=0.0)
        v = tl.load(values + address[:, None] + dims[None, :], mask=valid[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        s = tl.where(valid[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    has = stop > first
    lse = tl.where(has, m_i + tl.log(l_i), float("-inf"))
    slot = (row * HEADS + kv_head * group + heads) * SPLITS + split
    tl.store(part_lse + slot, lse, mask=head_ok)
    tl.store(
        part_out + slot[:, None] * DIM + dims[None, :],
        acc / l_i[:, None],
        mask=head_ok[:, None] & has,
    )


@triton.jit
def _qsa_merge_kernel(
    part_out,
    part_lse,
    gate,
    gate_row_stride,
    gate_head_stride,
    out,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    SPLITS: tl.constexpr,
    SPLITS_POW2: tl.constexpr,
    SLICE: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    # One program per (row, head, SLICE dims): every split's partial is read at once, no serial loop.
    program = tl.program_id(0)
    row = program // HEADS
    head = program % HEADS
    dims = tl.program_id(1) * SLICE + tl.arange(0, SLICE)
    splits = tl.arange(0, SPLITS_POW2)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    lse = tl.load(part_lse + program * SPLITS + splits, mask=splits < SPLITS, other=float("-inf"))
    live = lse > float("-inf")  # empty splits wrote no output
    top = tl.max(lse, axis=0)
    weight = tl.where(live, tl.exp(lse - top), 0.0)
    partial = tl.load(
        part_out + (program * SPLITS + splits)[:, None] * DIM + dims[None, :], mask=live[:, None], other=0.0
    )
    acc = tl.sum(weight[:, None] * partial, axis=0) / tl.sum(weight, axis=0)
    raw = tl.load(gate + row * gate_row_stride + head * gate_head_stride + dims)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    # The output's dtype is the gate's (qsa_decode checks): round where the model's BF16 ops round.
    attended = acc.to(raw.dtype).to(tl.float32)
    sigmoid = (1.0 / (1.0 + tl.exp(-raw.to(tl.float32)))).to(raw.dtype).to(tl.float32)
    tl.store(out + program * DIM + dims, (attended * sigmoid).to(raw.dtype))


def split_plan(rows: int, kv_heads: int, top: int) -> tuple[int, int]:
    """(entries per split, splits) for ``rows`` queries over at most ``top + 1`` entries (selected blocks + tail):
    about TARGET_PROGRAMS programs, each a whole number of ENTRIES steps."""
    entries = top + 1
    wanted = max(1, TARGET_PROGRAMS // (rows * kv_heads))
    split_entries = triton.cdiv(triton.cdiv(entries, wanted), ENTRIES) * ENTRIES
    return split_entries, triton.cdiv(entries, split_entries)


def launch_config(rows: int) -> tuple[int, int]:
    """(num_warps, pipeline stages) of the split kernel for a batch of ``rows`` (fixed per CUDA graph shape)."""
    return SMALL_BATCH_CONFIG if rows <= SMALL_BATCH else LARGE_BATCH_CONFIG


def unit_rows(cache, rows: int, num_blocks: int, block: int) -> Tensor:
    """[rows, pages] layer 0's KV unit of each 128-token page, covering the tail block after ``num_blocks``
    complete blocks (columns past a row's page table resolve to unit 0 and are never read)."""
    pages = triton.cdiv((num_blocks + 1) * block, PAGE_TOKENS)
    starts = torch.arange(pages, device=cache.keys.device) * PAGE_TOKENS
    return cache.kv_unit_pages(starts.expand(rows, -1), 0).contiguous()


def qsa_decode(
    query: Tensor,
    gate: Tensor,
    keys: Tensor,
    values: Tensor,
    units: Tensor,
    layer: int,
    selected: Tensor | None,
    positions: Tensor,
    *,
    scale: float,
    block: int,
    pdl: bool,
    dense: bool = False,
    top: int | None = None,
) -> Tensor:
    """Gated QSA decode attention: [rows, heads * dim] = attention(query) * sigmoid(gate), in query's dtype.

    query [rows, heads, dim] (normed, rotated); gate [rows, heads, dim] (unit stride on dim); keys / values
    [units, PAGE, kv_heads, dim] views of the KV arena with equal strides; units [rows, pages] layer 0's unit per
    page (``unit_rows``); selected [rows, top] block ids (or None when ``dense=True``), best first, of which the
    first min(complete, top) are read; positions [rows] each query's position.
    """
    rows, heads, dim = query.shape
    _, page, kv_heads, key_dim = keys.shape
    if key_dim != dim or dim & (dim - 1) or dim < MERGE_SLICE or heads % kv_heads or heads // kv_heads > QUERY_ROWS:
        raise ValueError(f"unsupported QSA decode geometry heads={heads} kv_heads={kv_heads} dim={dim}")
    if page != PAGE_TOKENS or PAGE_TOKENS % block:
        raise ValueError(f"QSA decode needs {PAGE_TOKENS}-token pages of whole {block}-token blocks")
    if dense and PAGE_TOKENS % (ENTRIES * block):
        raise ValueError(f"dense QSA decode needs {PAGE_TOKENS}-token pages divisible by {ENTRIES * block}")
    if values.shape != keys.shape or values.stride() != keys.stride():
        raise ValueError("keys and values views disagree")
    if keys.stride(3) != 1 or keys.stride(2) != dim:
        raise ValueError("KV heads must be contiguous rows of the head dim")
    if not query.is_contiguous() or gate.shape != query.shape or gate.stride(2) != 1:
        raise ValueError("query must be contiguous and gate [rows, heads, dim] with unit dim stride")
    if query.dtype != keys.dtype or gate.dtype != query.dtype or values.dtype != keys.dtype:
        raise ValueError("query, gate, keys and values must share one dtype")
    if units.shape[0] != rows or units.stride(1) != 1:
        raise ValueError("units and selected must be [rows, ...] with unit column stride")
    if positions.shape != (rows,):
        raise ValueError("one position per query row")
    if dense:
        if selected is None:
            if top is None or top < 1:
                raise ValueError("dense QSA decode needs top >= 1 when selected is None")
            selected_arg, selected_stride, resolved_top = positions, 0, top
        else:
            if selected.shape[0] != rows or selected.stride(1) != 1:
                raise ValueError("units and selected must be [rows, ...] with unit column stride")
            selected_arg, selected_stride = selected, selected.stride(0)
            resolved_top = selected.shape[1] if top is None else top
    else:
        if selected is None or selected.shape[0] != rows or selected.stride(1) != 1:
            raise ValueError("units and selected must be [rows, ...] with unit column stride")
        selected_arg, selected_stride, resolved_top = selected, selected.stride(0), selected.shape[1]
    split_entries, splits = split_plan(rows, kv_heads, resolved_top)
    warps, stages = launch_config(rows)
    part_out = torch.empty((rows, heads, splits, dim), dtype=torch.float32, device=query.device)
    part_lse = torch.empty((rows, heads, splits), dtype=torch.float32, device=query.device)
    out = torch.empty((rows, heads * dim), dtype=query.dtype, device=query.device)
    launch = {"launch_pdl": True} if pdl else {}
    _qsa_split_kernel[(rows, kv_heads, splits)](
        query,
        keys,
        values,
        units,
        units.stride(0),
        selected_arg,
        selected_stride,
        positions,
        part_out,
        part_lse,
        layer,
        scale,
        keys.stride(0),
        keys.stride(1),
        HEADS=heads,
        KV_HEADS=kv_heads,
        DIM=dim,
        BLOCK=block,
        PAGE=PAGE_TOKENS,
        TOP=resolved_top,
        SPLITS=splits,
        SPLIT_ENTRIES=split_entries,
        ENTRIES=ENTRIES,
        QUERY_ROWS=QUERY_ROWS,
        STAGES=stages,
        USE_PDL=pdl,
        DENSE=dense,
        num_warps=warps,
        **launch,
    )
    _qsa_merge_kernel[(rows * heads, dim // MERGE_SLICE)](
        part_out,
        part_lse,
        gate,
        gate.stride(0),
        gate.stride(1),
        out,
        HEADS=heads,
        DIM=dim,
        SPLITS=splits,
        SPLITS_POW2=triton.next_power_of_2(splits),
        SLICE=MERGE_SLICE,
        USE_PDL=pdl,
        num_warps=2,
        **launch,
    )
    return out


__all__ = [
    "MAX_ROWS_ENV",
    "MODES",
    "MODE_ENV",
    "PDL_KERNELS",
    "decode_mode",
    "launch_config",
    "qsa_decode",
    "split_max_rows",
    "split_plan",
    "unit_rows",
]

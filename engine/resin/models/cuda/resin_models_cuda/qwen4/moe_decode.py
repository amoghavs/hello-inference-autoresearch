"""Qwen4 MoE block at decode sizes in three Triton launches (origin: ours, lane kernels-r7-2).

Replaces ~30 launches of ``Qwen4SparseMoeBlock.forward`` (cuBLAS router and shared expert, torch softmax / top-k,
argsort route alignment, per-token-group quant, vLLM-port fused_moe twice, torch SwiGLU and combine) for few rows:

1. ``_router_kernel``: router GEMV (+ the shared-expert gate row) over all 256 experts with FP32 accumulation,
   per-token-group(128) FP8 quantization of x; the last program to finish (device counter) runs softmax, top-8,
   renormalization and the route bucketing: live experts compacted in id order, each with its route list, and the
   work items (live expert, 16-route chunk). No argsort, no host sync, shapes depend only on the row count.
2. ``_w13_kernel``: one program per (work item, 32-column tile) pair (dead items exit at once) plus the shared
   expert's gate/up tiles; FP8 x FP8 MMA promoted into FP32 per 128-K block with both block scales; SwiGLU and the
   BF16 rounding of ``a`` in the epilogue.
3. ``_w2_kernel``: one program per (work item, 32/64-column tile) pair plus the shared expert's down tiles. The
   prologue quantizes ``a`` per 128 columns to FP8 (amax / 448, as ``per_token_group_quant_fp8``), the epilogue
   applies the routing weight in FP32 and rounds each route to BF16; the last program of each output tile sums the
   token's 8 routes in a fixed order and adds the gated shared expert (deterministic, no float atomics).

Numerics are the engine reference's, rounding for rounding: BF16 router logits into an FP32 softmax, BF16 h, BF16 a,
FP8 activations with FP32 scales, BF16 per-route outputs summed in FP32, the shared expert's BF16 roundings.

PDL (``pdl=True``, see qwen4/pdl.py): each kernel waits on its predecessor (``gdc_wait``) before its first read of
step data and triggers its dependents after its main loop; the router loads its weight tile before the wait, so the
load overlaps the previous kernel's tail.
"""

from __future__ import annotations

import os
from typing import Any, cast

import torch
import triton
import triton.language as tl
from torch import Tensor

HIDDEN, EXPERTS, INTER, TOPK, GROUP = 2048, 256, 512, 8, 128
# Launch shapes (chosen by H200 measurement: kar/bench/qwen4_moe_decode_check.py, lane kernels-r7-2).
ROUTER_BN = 16          # router rows per program; one extra tile carries the shared-expert gate row
ROUTER_KSPLIT = 8       # K slices per router tile: 17 x 8 programs of one 256-wide step each
ROUTER_BK = 256
ROUTER_WARPS = 8
ROUTER_TILES = EXPERTS // ROUTER_BN + 1
W13_BN = 32             # gate rows (and as many up rows) per w13 program (rows < W13_PREQUANT_MIN_ROWS)
W13_PREQUANT_BN = GROUP # 128: one quant group per w13 program with fused FP8 epilogue (rows >= 6)
W13_PREQUANT_MIN_ROWS = 6
W13_WARPS = 4
W13_STAGES = 4
W13_PREQUANT_STAGES = 3
SHARED_BN = 16          # shared-expert gate/up rows per program
W2_BN_FEW = 32          # output rows per w2 program (= one combine tile) for up to W2_FEW_ROWS rows
W2_BN = 64              # ... and above
W2_FEW_ROWS = 2
W2_WARPS = 4
W2_STAGES = 3
# Block heights (MAX_T): a block of T rows takes the smallest that holds it (16 rows / 128 routes up to 16 rows;
# 32 / 256 up to 32; 64 / 512 up to 64, which covers a speculative verify of 16 sequences x 3 tokens = 48 rows).
# No tile a program multiplies or reduces is taller than EXPERT_TILE_ROWS (16) at any height: the expert programs
# take one work item per (live expert, 16-route chunk); the shared expert and the routing program's top-k walk the
# block 16 rows at a time and the w2 combine COMBINE_ROWS_BY_TILE tokens at a time, in runtime loops over the
# block's rows. So each kernel keeps (about) the 16-row block's registers and MMA shapes: MAX_T-row tiles measured
# 1.5-2.7x slower per layer at 24-48 rows and rounded differently (j-specdec-r18-2-1, -3), and a 16-token combine
# chunk held w2 at 236 registers against 80 at 4 tokens (j-specdec-r18-2-6, with bit-identical outputs). At
# <= 16 rows every live expert is one item and every walk is one chunk: the 16-row kernels' arithmetic. Larger
# blocks take the reference path. The GPU tests check 1..64 rows (also skewed routing, up to 4 items per expert)
# against the engine reference and the PDL graph chain at 1/8/16/24/48 rows.
TILE_ROWS = (16, 32, 64)
EXPERT_TILE_ROWS = 16
COMBINE_ROWS_BY_TILE = {16: 16, 32: 4, 64: 4}
MAX_DECODE_ROWS = TILE_ROWS[-1]
MODE_ENV = "RESIN_QWEN4_MOE_DECODE"
MODES = ("reference", "fused")
# Kernels launched with PDL, each with the names it may load before its gdc_wait (weights only; qwen4/pdl.py).
PDL_KERNELS = {"_router_kernel": ("w_rows",), "_w13_kernel": (), "_w2_kernel": ()}


def tile_rows(rows: int) -> int:
    """The tile height (rows per expert tile, ``MAX_T``) of a block of ``rows`` rows: the smallest of TILE_ROWS
    that holds it; rows outside 1..MAX_DECODE_ROWS are an error."""
    if not 1 <= rows <= MAX_DECODE_ROWS:
        raise ValueError(f"moe_decode takes 1..{MAX_DECODE_ROWS} rows, got {rows}")
    return next(tile for tile in TILE_ROWS if rows <= tile)


def max_work_items(rows: int) -> int:
    """An upper bound on the expert kernels' work items for ``rows`` rows (the item tables' length and the grids).

    Items are sum over live experts of ceil(count / EXPERT_TILE_ROWS) with sum(count) = rows * TOPK: each live expert
    takes one item plus one per further 16 routes, so items <= live + rows * TOPK // 16 (and <= rows * TOPK, one
    route per item at most). At <= 16 rows this is min(rows * TOPK, EXPERTS), the 16-row kernel's live slots."""
    routes = rows * TOPK
    return min(routes, min(routes, EXPERTS) + routes // EXPERT_TILE_ROWS)


def decode_mode() -> str:
    """The MoE decode path chosen by RESIN_QWEN4_MOE_DECODE (unset: "reference"); an unknown value is an error."""
    mode = os.environ.get(MODE_ENV, "reference")
    if mode not in MODES:
        raise ValueError(f"{MODE_ENV}={mode!r}: expected one of {MODES}")
    return mode


def block_operands(block: Any) -> tuple[Tensor, ...]:
    """A Qwen4SparseMoeBlock's weights in moe_decode's argument order."""
    shared, experts = block.shared_expert, block.experts
    return (
        block.gate.weight,
        block.shared_expert_gate.weight,
        shared.gate_proj.weight,
        shared.up_proj.weight,
        shared.down_proj.weight,
        experts.w13,
        experts.w13_scale,
        experts.w2,
        experts.w2_scale,
    )


@triton.jit
def _router_kernel(
    x_ptr, gate_w_ptr, shared_gate_w_ptr, partial_ptr, logits_ptr, xq_ptr, xs_ptr, topk_w_ptr, topk_id_ptr,
    slot_expert_ptr, slot_count_ptr, slot_routes_ptr, item_slot_ptr, item_chunk_ptr, num_items_ptr, scratch_ptr,
    counter_ptr, tile_counter_ptr, T,
    MAX_T: tl.constexpr, TM: tl.constexpr, H: tl.constexpr, E: tl.constexpr, K_TOP: tl.constexpr, BN: tl.constexpr,
    BK: tl.constexpr, KSPLIT: tl.constexpr, LOGW: tl.constexpr, NUM_TILES: tl.constexpr, G: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    # Program (tile, split): BN router rows over one BK-wide K slice (H == KSPLIT * BK). The last split of a tile to
    # finish sums the tile's KSPLIT partials in split order (deterministic) into BF16-rounded logits; the last tile to
    # finish routes.
    pid = tl.program_id(0)
    split = tl.program_id(1)
    rows = tl.arange(0, MAX_T)
    tmask = rows < T
    offs_n = pid * BN + tl.arange(0, BN)
    # Tiles 0 .. NUM_TILES-2 are router rows; the last tile's first row is the shared-expert gate (logit column E).
    if pid == NUM_TILES - 1:
        w_rows = shared_gate_w_ptr
        valid_rows = 1
    else:
        w_rows = gate_w_ptr + pid * BN * H
        valid_rows = BN
    row_ok = tl.arange(0, BN) < valid_rows
    offs_k = split * BK + tl.arange(0, BK)
    # Weights only: loaded before the grid-dependency wait.
    w = tl.load(w_rows + tl.arange(0, BN)[None, :] * H + offs_k[:, None], mask=row_ok[None, :], other=0.0)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    xt = tl.load(x_ptr + rows[:, None] * H + offs_k[None, :], mask=tmask[:, None], other=0.0)
    acc = tl.dot(xt, w)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    tile = rows[:, None] * LOGW + offs_n[None, :]
    tl.store(partial_ptr + split * (MAX_T * LOGW) + tile, acc)

    if split == 0 and pid < H // G:
        cols = pid * G + tl.arange(0, G)
        xg = tl.load(x_ptr + rows[:, None] * H + cols[None, :], mask=tmask[:, None], other=0.0).to(tl.float32)
        scale = tl.maximum(tl.max(tl.abs(xg), 1), 1e-10) / 448.0
        xq = tl.clamp(xg / scale[:, None], -448.0, 448.0)
        tl.store(xq_ptr + rows[:, None] * H + cols[None, :], xq.to(xq_ptr.dtype.element_ty), mask=tmask[:, None])
        tl.store(xs_ptr + rows * (H // G) + pid, scale, mask=tmask)

    tl.debug_barrier()
    done = tl.full([], -1, tl.int32)
    if tl.atomic_add(tile_counter_ptr + pid, 1, sem="acq_rel", scope="gpu") == KSPLIT - 1:
        total = tl.zeros((MAX_T, BN), dtype=tl.float32)
        for s in tl.static_range(KSPLIT):
            total += tl.load(partial_ptr + s * (MAX_T * LOGW) + tile, cache_modifier=".cg")
        # The engine's router is a BF16 linear: FP32 accumulation, BF16 logits.
        tl.store(logits_ptr + tile, total.to(tl.bfloat16).to(tl.float32))
        tl.store(tile_counter_ptr + pid, 0)
        tl.debug_barrier()
        done = tl.atomic_add(counter_ptr, 1, sem="acq_rel", scope="gpu")
    if done == NUM_TILES - 1:
        experts = tl.arange(0, E)
        slots = tl.arange(0, K_TOP)
        # Softmax, top-8 and renormalization TM rows at a time (the 16-row block's register footprint at every
        # height; a runtime loop, so the code is not duplicated per chunk). Expert ids go through topk_id for the
        # bucketing.
        for c in range(0, tl.cdiv(T, TM)):
            crows = c * TM + tl.arange(0, TM)
            lg = tl.load(logits_ptr + crows[:, None] * LOGW + experts[None, :], cache_modifier=".cg")
            peak = tl.max(lg, 1)
            p = tl.exp(lg - peak[:, None])
            p = p / tl.sum(p, 1)[:, None]
            top_w = tl.zeros((TM, K_TOP), dtype=tl.float32)
            top_id = tl.zeros((TM, K_TOP), dtype=tl.int32)
            for i in tl.static_range(K_TOP):
                best = tl.max(p, 1)
                pick = tl.min(tl.where(p == best[:, None], experts[None, :], E), 1)
                top_w = tl.where(slots[None, :] == i, best[:, None], top_w)
                top_id = tl.where(slots[None, :] == i, pick[:, None], top_id)
                p = tl.where(experts[None, :] == pick[:, None], -1.0, p)
            top_w = top_w / tl.sum(top_w, 1)[:, None]
            tl.store(topk_w_ptr + crows[:, None] * K_TOP + slots[None, :], top_w, mask=(crows < T)[:, None])
            tl.store(topk_id_ptr + crows[:, None] * K_TOP + slots[None, :], top_id)
        tl.debug_barrier()

        # Route bucketing: a histogram over the experts gives each live expert its slot (live experts in id order);
        # sorting the (expert, route) keys puts each expert's routes together in route order, so a route's rank in
        # its expert is its sorted position minus the expert's first position. Two per-expert tables go through
        # scratch memory to be gathered by expert id.
        R: tl.constexpr = MAX_T * K_TOP
        route = tl.arange(0, R)
        route_ok = route < T * K_TOP
        route_e = tl.load(topk_id_ptr + route, mask=route_ok, other=0)
        count = tl.histogram(route_e, E) - tl.where(experts == 0, R - T * K_TOP, 0)
        live = count > 0
        position = tl.cumsum(live.to(tl.int32), 0) - 1
        first = tl.cumsum(count, 0) - count
        tl.store(slot_expert_ptr + position, experts, mask=live)
        tl.store(slot_count_ptr + position, count, mask=live)
        # Work items of the expert kernels: one per (live slot, TM-route chunk), in slot order. With MAX_T == TM
        # every live slot is one item, item == slot.
        chunks = (count + TM - 1) // TM
        item_first = tl.cumsum(chunks, 0) - chunks
        tl.store(num_items_ptr, tl.sum(chunks, 0))
        for j in tl.static_range(MAX_T // TM):
            item_ok = j < chunks
            tl.store(item_slot_ptr + item_first + j, position, mask=item_ok)
            tl.store(item_chunk_ptr + item_first + j, tl.full([E], j, tl.int32), mask=item_ok)
        tl.store(scratch_ptr + experts, position)
        tl.store(scratch_ptr + E + experts, first)
        tl.debug_barrier()
        keys = tl.sort(tl.where(route_ok, route_e * R + route, E * R + route))
        key_e = keys // R
        key_route = keys % R
        key_ok = key_e < E
        slot = tl.load(scratch_ptr + key_e, mask=key_ok, other=0)
        rank = route - tl.load(scratch_ptr + E + key_e, mask=key_ok, other=0)
        tl.store(slot_routes_ptr + slot * MAX_T + rank, key_route, mask=key_ok)
        tl.store(counter_ptr, 0)


@triton.jit
def _w13_kernel(
    x_ptr, xq_ptr, xs_ptr, w13_ptr, w13_scale_ptr, shared_gate_ptr, shared_up_ptr,
    slot_expert_ptr, slot_count_ptr, slot_routes_ptr, item_slot_ptr, item_chunk_ptr, num_items_ptr, a_ptr,
    a_scale_ptr, shared_a_ptr, T,
    MAX_T: tl.constexpr, TM: tl.constexpr, H: tl.constexpr, I: tl.constexpr, K_TOP: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr, SBN: tl.constexpr, NT_SHARED: tl.constexpr, USE_PDL: tl.constexpr,
    PREQUANT: tl.constexpr,
):
    pid = tl.program_id(0)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    if pid < NT_SHARED:
        # The shared expert TM rows at a time, in a runtime loop (one copy of the pipelined K loop): every program of
        # this kernel keeps the 16-row footprint (MAX_T-row or unrolled shared tiles lowered the occupancy of the
        # routed programs too: j-specdec-r18-2-3, -4).
        offs_n = pid * SBN + tl.arange(0, SBN)
        for c in range(0, tl.cdiv(T, TM)):
            rows = c * TM + tl.arange(0, TM)
            tmask = rows < T
            acc_g = tl.zeros((TM, SBN), dtype=tl.float32)
            acc_u = tl.zeros((TM, SBN), dtype=tl.float32)
            for k0 in range(0, H, BK):
                offs_k = k0 + tl.arange(0, BK)
                xt = tl.load(x_ptr + rows[:, None] * H + offs_k[None, :], mask=tmask[:, None], other=0.0)
                wg = tl.load(shared_gate_ptr + offs_n[None, :] * H + offs_k[:, None])
                wu = tl.load(shared_up_ptr + offs_n[None, :] * H + offs_k[:, None])
                acc_g += tl.dot(xt, wg)
                acc_u += tl.dot(xt, wu)
            g = acc_g.to(tl.bfloat16).to(tl.float32)
            u = acc_u.to(tl.bfloat16).to(tl.float32)
            act = (g / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)
            tl.store(shared_a_ptr + rows[:, None] * I + offs_n[None, :], (act * u).to(tl.bfloat16),
                     mask=tmask[:, None])
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
    else:
        NT: tl.constexpr = I // BN
        q = pid - NT_SHARED
        item = q // NT
        n = q % NT
        if item < tl.load(num_items_ptr):
            slot = tl.load(item_slot_ptr + item)
            ranks = tl.load(item_chunk_ptr + item) * TM + tl.arange(0, TM)
            e = tl.load(slot_expert_ptr + slot).to(tl.int64)
            rmask = ranks < tl.load(slot_count_ptr + slot)
            route = tl.load(slot_routes_ptr + slot * MAX_T + ranks, mask=rmask, other=0)
            token = route // K_TOP
            offs_n = n * BN + tl.arange(0, BN)
            w_base = w13_ptr + e * (2 * I * H)
            s_base = w13_scale_ptr + e * ((2 * I // BK) * (H // BK))
            gate_scale_row = (n * BN) // BK
            up_scale_row = (I + n * BN) // BK
            acc_g = tl.zeros((TM, BN), dtype=tl.float32)
            acc_u = tl.zeros((TM, BN), dtype=tl.float32)
            for kb in range(0, H // BK):
                offs_k = kb * BK + tl.arange(0, BK)
                xt = tl.load(xq_ptr + token[:, None] * H + offs_k[None, :], mask=rmask[:, None], other=0.0)
                xs = tl.load(xs_ptr + token * (H // BK) + kb, mask=rmask, other=0.0)
                wg = tl.load(w_base + offs_n[None, :] * H + offs_k[:, None])
                wu = tl.load(w_base + (I + offs_n)[None, :] * H + offs_k[:, None])
                sg = tl.load(s_base + gate_scale_row * (H // BK) + kb)
                su = tl.load(s_base + up_scale_row * (H // BK) + kb)
                acc_g += tl.dot(xt, wg) * xs[:, None] * sg
                acc_u += tl.dot(xt, wu) * xs[:, None] * su
            if USE_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            g = acc_g.to(tl.bfloat16).to(tl.float32)
            u = acc_u.to(tl.bfloat16).to(tl.float32)
            act = (g / (1.0 + tl.exp(-g)) * u).to(tl.bfloat16)
            if PREQUANT:
                act_f = act.to(tl.float32)
                a_scale = tl.maximum(tl.max(tl.abs(act_f), 1), 1e-10) / 448.0
                aq = tl.clamp(act_f / a_scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
                tl.store(a_ptr + route[:, None] * I + offs_n[None, :], aq, mask=rmask[:, None])
                tl.store(a_scale_ptr + route * (I // BK) + n, a_scale, mask=rmask)
            else:
                tl.store(a_ptr + route[:, None] * I + offs_n[None, :], act, mask=rmask[:, None])


@triton.jit
def _quant_dot(a, w, w_scale):
    """FP8 per-row quantization of one 128-column group of a (amax / 448) times an FP8 weight block, in FP32."""
    a = a.to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(a), 1), 1e-10) / 448.0
    q = tl.clamp(a / scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
    return tl.dot(q, w) * scale[:, None] * w_scale


@triton.jit
def _combine_tokens(c, partial_ptr, shared_out_ptr, out_ptr, offs_n, T, H: tl.constexpr, K_TOP: tl.constexpr,
                    BN: tl.constexpr, CT: tl.constexpr):
    """Tokens c*CT .. c*CT+CT-1 of one output tile: each token's K_TOP BF16 routes summed in FP32 in a fixed order,
    rounded to BF16, plus the gated shared expert."""
    CR: tl.constexpr = CT * K_TOP
    route_all = c * CR + tl.arange(0, CR)
    part = tl.load(partial_ptr + route_all[:, None] * H + offs_n[None, :],
                   mask=(route_all < T * K_TOP)[:, None], other=0.0, cache_modifier=".cg")
    routed = tl.sum(tl.reshape(part.to(tl.float32), (CT, K_TOP, BN)), 1)
    routed = routed.to(tl.bfloat16).to(tl.float32)
    tokens = c * CT + tl.arange(0, CT)
    tmask = tokens < T
    shared = tl.load(shared_out_ptr + tokens[:, None] * H + offs_n[None, :], mask=tmask[:, None],
                     other=0.0, cache_modifier=".cg").to(tl.float32)
    tl.store(out_ptr + tokens[:, None] * H + offs_n[None, :], (routed + shared).to(tl.bfloat16), mask=tmask[:, None])


@triton.jit
def _w2_kernel(
    a_ptr, a_scale_ptr, shared_a_ptr, w2_ptr, w2_scale_ptr, shared_down_ptr, logits_ptr, topk_w_ptr,
    slot_expert_ptr, slot_count_ptr, slot_routes_ptr, item_slot_ptr, item_chunk_ptr, num_items_ptr, partial_ptr,
    shared_out_ptr, out_ptr, counter_ptr, T,
    MAX_T: tl.constexpr, TM: tl.constexpr, H: tl.constexpr, I: tl.constexpr, E: tl.constexpr,
    K_TOP: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, LOGW: tl.constexpr, CT: tl.constexpr,
    USE_PDL: tl.constexpr, PREQUANT: tl.constexpr,
):
    pid = tl.program_id(0)
    NT: tl.constexpr = H // BN
    n = pid % NT
    item = pid // NT - 1                      # -1: the shared expert's down projection
    offs_n = n * BN + tl.arange(0, BN)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    num_items = tl.load(num_items_ptr)
    if item < num_items:
        if item < 0:
            # TM rows at a time in a runtime loop, as in _w13_kernel's shared programs.
            for c in range(0, tl.cdiv(T, TM)):
                rows = c * TM + tl.arange(0, TM)
                tmask = rows < T
                acc = tl.zeros((TM, BN), dtype=tl.float32)
                for k0 in range(0, I, BK):
                    offs_k = k0 + tl.arange(0, BK)
                    at = tl.load(shared_a_ptr + rows[:, None] * I + offs_k[None, :], mask=tmask[:, None], other=0.0)
                    wd = tl.load(shared_down_ptr + offs_n[None, :] * I + offs_k[:, None])
                    acc += tl.dot(at, wd)
                down = acc.to(tl.bfloat16).to(tl.float32)
                gate_logit = tl.load(logits_ptr + rows * LOGW + E)
                gate = (1.0 / (1.0 + tl.exp(-gate_logit))).to(tl.bfloat16).to(tl.float32)
                tl.store(shared_out_ptr + rows[:, None] * H + offs_n[None, :],
                         (gate[:, None] * down).to(tl.bfloat16), mask=tmask[:, None])
            if USE_PDL:
                tl.extra.cuda.gdc_launch_dependents()
        else:
            slot = tl.load(item_slot_ptr + item)
            ranks = tl.load(item_chunk_ptr + item) * TM + tl.arange(0, TM)
            e = tl.load(slot_expert_ptr + slot).to(tl.int64)
            rmask = ranks < tl.load(slot_count_ptr + slot)
            route = tl.load(slot_routes_ptr + slot * MAX_T + ranks, mask=rmask, other=0)
            w_ptrs = w2_ptr + e * (H * I) + offs_n[None, :] * I + tl.arange(0, BK)[:, None]
            s_ptr = w2_scale_ptr + e * ((H // BK) * (I // BK)) + ((n * BN) // BK) * (I // BK)
            a_ptrs = a_ptr + route[:, None] * I + tl.arange(0, BK)[None, :]
            # Own names: values defined in both branches of this if must agree in shape (TM vs MAX_T rows).
            route_acc = tl.zeros((TM, BN), dtype=tl.float32)
            for kb in range(0, I // BK):
                if PREQUANT:
                    route_a = tl.load(a_ptrs + kb * BK, mask=rmask[:, None], other=0.0)
                    route_as = tl.load(a_scale_ptr + route * (I // BK) + kb, mask=rmask, other=0.0)
                    route_acc += (
                        tl.dot(route_a, tl.load(w_ptrs + kb * BK))
                        * route_as[:, None]
                        * tl.load(s_ptr + kb)
                    )
                else:
                    route_a = tl.load(a_ptrs + kb * BK, mask=rmask[:, None], other=0.0)
                    route_acc += _quant_dot(route_a, tl.load(w_ptrs + kb * BK), tl.load(s_ptr + kb))
            if USE_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            weight = tl.load(topk_w_ptr + route, mask=rmask, other=0.0)
            tl.store(partial_ptr + route[:, None] * H + offs_n[None, :],
                     (route_acc * weight[:, None]).to(tl.bfloat16), mask=rmask[:, None])
        tl.debug_barrier()
        done = tl.atomic_add(counter_ptr + n, 1, sem="acq_rel", scope="gpu")
        if done == num_items:                 # num_items expert programs + 1 shared program per tile
            # Every program of the kernel may run the combine, so its tile sets the kernel's registers: one CT-token
            # chunk at 16 rows (the 16-row kernel), a runtime loop of small chunks above (j-specdec-r18-2-6).
            if CT == MAX_T:
                _combine_tokens(0, partial_ptr, shared_out_ptr, out_ptr, offs_n, T, H=H, K_TOP=K_TOP, BN=BN, CT=CT)
            else:
                for c in range(0, tl.cdiv(T, CT)):
                    _combine_tokens(c, partial_ptr, shared_out_ptr, out_ptr, offs_n, T, H=H, K_TOP=K_TOP, BN=BN,
                                    CT=CT)
            tl.store(counter_ptr + n, 0)


def _check(name: str, tensor: Tensor, shape: tuple[int, ...], dtype: torch.dtype) -> None:
    if tuple(tensor.shape) != shape or tensor.dtype != dtype or not tensor.is_contiguous():
        raise ValueError(
            f"moe_decode: {name} must be contiguous {dtype} {shape}, got {tensor.dtype} {tuple(tensor.shape)}"
        )


def counters_for(device: torch.device | str) -> Tensor:
    """Zeroed device counters for one stream of moe_decode calls (each call leaves them zero again): the router's,
    one per router tile, and one per w2 output tile at the narrowest tile."""
    return torch.zeros(_counter_count(), dtype=torch.int32, device=device)


def _counter_count() -> int:
    return 1 + ROUTER_TILES + HIDDEN // min(W2_BN_FEW, W2_BN)


def moe_decode(
    hidden: Tensor,
    gate_w: Tensor,
    shared_gate_w: Tensor,
    sh_gate_w: Tensor,
    sh_up_w: Tensor,
    sh_down_w: Tensor,
    w13: Tensor,
    w13_scale: Tensor,
    w2: Tensor,
    w2_scale: Tensor,
    *,
    counters: Tensor | None = None,
    pdl: bool = False,
) -> Tensor:
    """Qwen4 MoE block output (routed top-8 experts + gated shared expert), BF16 [T, 2048], for 1 <= T <= MAX_DECODE_ROWS rows.

    ``counters`` (from ``counters_for``) may be reused by calls on one stream; without it each call allocates and
    zeroes its own (safe across concurrent streams). ``pdl`` launches the three kernels with programmatic dependent
    launch (qwen4/pdl.py).
    """
    if hidden.ndim != 2 or hidden.shape[1] != HIDDEN:
        raise ValueError(f"moe_decode: hidden must be [T, {HIDDEN}], got {tuple(hidden.shape)}")
    rows = hidden.shape[0]
    max_t = tile_rows(rows)
    bf16, fp8 = torch.bfloat16, torch.float8_e4m3fn
    _check("hidden", hidden, (rows, HIDDEN), bf16)
    _check("gate_w", gate_w, (EXPERTS, HIDDEN), bf16)
    _check("shared_gate_w", shared_gate_w, (1, HIDDEN), bf16)
    _check("sh_gate_w", sh_gate_w, (INTER, HIDDEN), bf16)
    _check("sh_up_w", sh_up_w, (INTER, HIDDEN), bf16)
    _check("sh_down_w", sh_down_w, (HIDDEN, INTER), bf16)
    _check("w13", w13, (EXPERTS, 2 * INTER, HIDDEN), fp8)
    _check("w13_scale", w13_scale, (EXPERTS, 2 * INTER // GROUP, HIDDEN // GROUP), torch.float32)
    _check("w2", w2, (EXPERTS, HIDDEN, INTER), fp8)
    _check("w2_scale", w2_scale, (EXPERTS, HIDDEN // GROUP, INTER // GROUP), torch.float32)
    device = hidden.device
    if counters is None:
        counters = counters_for(device)
    _check("counters", counters, (_counter_count(),), torch.int32)

    routes = max_t * TOPK
    max_live = min(rows * TOPK, EXPERTS)
    max_items = max_work_items(rows)
    prequant = rows >= W13_PREQUANT_MIN_ROWS
    w13_bn = W13_PREQUANT_BN if prequant else W13_BN
    w13_stages = W13_PREQUANT_STAGES if prequant else W13_STAGES
    w2_bn = W2_BN_FEW if rows <= W2_FEW_ROWS else W2_BN
    router_tiles = ROUTER_TILES
    if router_tiles < HIDDEN // GROUP:
        raise ValueError("moe_decode: the router grid must cover every 128-column group of x for its quantization")
    if HIDDEN != ROUTER_KSPLIT * ROUTER_BK:
        raise ValueError("moe_decode: each router program takes exactly one ROUTER_BK-wide K slice")
    if GROUP % w13_bn or GROUP % w2_bn:
        raise ValueError("moe_decode: an expert tile must sit inside one 128-row weight-scale block")
    if prequant and w13_bn != GROUP:
        raise ValueError("moe_decode: fused FP8 epilogue requires W13 BN == GROUP")
    logw = router_tiles * ROUTER_BN
    f32, i32 = torch.float32, torch.int32
    router_partial = torch.empty((ROUTER_KSPLIT, max_t, logw), dtype=f32, device=device)
    logits = torch.empty((max_t, logw), dtype=f32, device=device)
    xq = torch.empty((max_t, HIDDEN), dtype=fp8, device=device)
    xs = torch.empty((max_t, HIDDEN // GROUP), dtype=f32, device=device)
    topk_w = torch.empty((routes,), dtype=f32, device=device)
    topk_id = torch.empty((routes,), dtype=i32, device=device)
    slot_expert = torch.empty((max_live,), dtype=i32, device=device)
    slot_count = torch.empty((max_live,), dtype=i32, device=device)
    slot_routes = torch.empty((max_live, max_t), dtype=i32, device=device)
    item_slot = torch.empty((max_items,), dtype=i32, device=device)
    item_chunk = torch.empty((max_items,), dtype=i32, device=device)
    num_items = torch.empty((1,), dtype=i32, device=device)
    scratch = torch.empty((2 * EXPERTS,), dtype=i32, device=device)
    act = torch.empty((routes, INTER), dtype=fp8 if prequant else bf16, device=device)
    act_scale = (
        torch.empty((routes, INTER // GROUP), dtype=f32, device=device) if prequant else xs
    )
    shared_act = torch.empty((max_t, INTER), dtype=bf16, device=device)
    partial = torch.empty((routes, HIDDEN), dtype=bf16, device=device)
    shared_out = torch.empty((max_t, HIDDEN), dtype=bf16, device=device)
    out = torch.empty((rows, HIDDEN), dtype=bf16, device=device)
    extra: dict[str, Any] = {"launch_pdl": True} if pdl else {}

    cast(Any, _router_kernel)[(router_tiles, ROUTER_KSPLIT)](
        hidden, gate_w, shared_gate_w, router_partial, logits, xq, xs, topk_w, topk_id,
        slot_expert, slot_count, slot_routes, item_slot, item_chunk, num_items, scratch, counters[:1],
        counters[1:1 + router_tiles], rows,
        MAX_T=max_t, TM=EXPERT_TILE_ROWS, H=HIDDEN, E=EXPERTS, K_TOP=TOPK, BN=ROUTER_BN, BK=ROUTER_BK,
        KSPLIT=ROUTER_KSPLIT, LOGW=logw, NUM_TILES=router_tiles, G=GROUP, USE_PDL=pdl,
        num_warps=ROUTER_WARPS, num_stages=3, **extra,
    )
    nt_shared = INTER // SHARED_BN
    cast(Any, _w13_kernel)[(nt_shared + max_items * (INTER // w13_bn),)](
        hidden, xq, xs, w13, w13_scale, sh_gate_w, sh_up_w,
        slot_expert, slot_count, slot_routes, item_slot, item_chunk, num_items, act, act_scale, shared_act, rows,
        MAX_T=max_t, TM=EXPERT_TILE_ROWS, H=HIDDEN, I=INTER, K_TOP=TOPK, BN=w13_bn, BK=GROUP, SBN=SHARED_BN,
        NT_SHARED=nt_shared, USE_PDL=pdl, PREQUANT=prequant, num_warps=W13_WARPS, num_stages=w13_stages, **extra,
    )
    cast(Any, _w2_kernel)[((max_items + 1) * (HIDDEN // w2_bn),)](
        act, act_scale, shared_act, w2, w2_scale, sh_down_w, logits, topk_w,
        slot_expert, slot_count, slot_routes, item_slot, item_chunk, num_items, partial, shared_out, out,
        counters[1 + router_tiles:], rows,
        MAX_T=max_t, TM=EXPERT_TILE_ROWS, H=HIDDEN, I=INTER, E=EXPERTS, K_TOP=TOPK, BN=w2_bn, BK=GROUP, LOGW=logw,
        CT=COMBINE_ROWS_BY_TILE[max_t], USE_PDL=pdl, PREQUANT=prequant, num_warps=W2_WARPS, num_stages=W2_STAGES,
        **extra,
    )
    return out


__all__ = [
    "MAX_DECODE_ROWS",
    "MODES",
    "MODE_ENV",
    "PDL_KERNELS",
    "EXPERT_TILE_ROWS",
    "TILE_ROWS",
    "block_operands",
    "counters_for",
    "decode_mode",
    "max_work_items",
    "moe_decode",
    "tile_rows",
]

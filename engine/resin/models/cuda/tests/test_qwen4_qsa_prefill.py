"""Parity and inference_mode checks for Qwen4's fused QSA prefill kernels:

* ``qsa_scores.block_keys_triton`` vs ``qsa_scores.block_keys_reference``
* ``qsa_scores.block_scores_prefill_triton`` vs ``qsa_scores.block_scores_prefill_reference``
* ``indexing.sparse_pages_to_csr_triton`` vs ``indexing.sparse_pages`` + ``place_part_pages``

Covers non-aligned lengths (1, 4, 17, 32, 33, 64, 65, 513, 2049, 4096), full 131K
logical context addressing (up to 32,768 blocks), multi-part stacked CSRs, and
``torch.inference_mode()`` safety.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[1] / "resin_models_cuda" / "qwen4"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(
        f"qwen4_prefill_{name}_under_test", _ROOT / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


scores_ops = _load("qsa_scores")
indexing = _load("indexing")

PAGE, BLOCK, EPS = 128, 4, 1e-6
PER_PAGE = PAGE // BLOCK  # 32
PER_UNIT = 64  # 4-token page strides per 128-token KV unit
UNITS_PER_BLOCK = 12
ROWS_PER_UNIT = 1024  # index rows per unit (room for 8 full layers)
HEADS, DIM, ROTARY, TOP_BLOCKS = 4, 128, 64, 512


class _FakeCache:
    """Shuffled page table mapping logical pages (up to 131K tokens) into a compact pool."""

    def __init__(self, table: torch.Tensor, index_rows: torch.Tensor) -> None:
        self.table = table
        self.index_rows = index_rows
        self.groups = (
            SimpleNamespace(slab_ids=torch.zeros(table.shape[0], 1, device=table.device)),
        )

    def index_key_rows(self, layer: int, positions: torch.Tensor) -> torch.Tensor:
        page_idx = torch.div(positions, PAGE, rounding_mode="floor")
        pages = torch.gather(self.table, 1, page_idx)
        return pages * ROWS_PER_UNIT + layer * PAGE + torch.remainder(positions, PAGE)

    def kv_unit_pages(self, positions: torch.Tensor, layer: int) -> torch.Tensor:
        page_idx = torch.div(positions, PAGE, rounding_mode="floor")
        pages = torch.gather(self.table, 1, page_idx)
        return pages * UNITS_PER_BLOCK + layer


def _make_rotary(num_blocks: int, rotary: int, generator: torch.Generator, device: str):
    angles = (
        torch.arange(num_blocks, dtype=torch.float32)[:, None]
        * BLOCK
        * torch.rand(rotary // 2, generator=generator)
    )
    angles = torch.cat((angles, angles), dim=-1)
    return (
        angles.cos().to(torch.bfloat16).to(device),
        angles.sin().to(torch.bfloat16).to(device),
    )


def _make_cache(rows: int, num_blocks: int, dim: int, device: str, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    pages = max(1, -(-((num_blocks + 1) * BLOCK) // PAGE))
    physical_pages = 32
    table = torch.randint(0, physical_pages, (rows, pages), generator=g)
    index_rows = torch.randn(physical_pages * ROWS_PER_UNIT, dim, generator=g).to(torch.bfloat16)
    weight = (torch.randn(dim, generator=g) * 0.1).to(torch.bfloat16)
    cos, sin = _make_rotary(num_blocks, ROTARY if dim >= ROTARY else dim // 2, g, device)
    cache = _FakeCache(table.to(device), index_rows.to(device))
    return cache, weight.to(device), cos, sin


def _unit_rows_from_cache(cache: _FakeCache, rows: int, num_blocks: int) -> torch.Tensor:
    pages = -(-((num_blocks + 1) * BLOCK) // PAGE)
    starts = torch.arange(pages, device=cache.table.device) * PAGE
    return cache.kv_unit_pages(starts.expand(rows, -1), 0).contiguous()


def _chunked_prefill_ref(
    queries: torch.Tensor,
    block_keys: torch.Tensor,
    positions: torch.Tensor,
    block: int,
    scale: float,
    chunk: int = 512,
) -> torch.Tensor:
    parts = [
        scores_ops.block_scores_prefill_reference(
            queries[s : s + chunk], block_keys, positions[s : s + chunk], block, scale
        )
        for s in range(0, queries.shape[0], chunk)
    ]
    return torch.cat(parts, dim=0)


# ------------------------------------------------------------------ CPU tests
@pytest.mark.parametrize("num_blocks", [0, 1, 4, 17, 32, 33, 64, 65])
def test_block_keys_triton_cpu_exact(num_blocks):
    cache, weight, cos, sin = _make_cache(2, num_blocks, 32, device="cpu", seed=num_blocks)
    page_rows = scores_ops.index_page_rows(cache, 2, num_blocks, BLOCK)
    got = scores_ops.block_keys_triton(
        cache.index_rows, page_rows, 2, num_blocks, weight, EPS, cos, sin, BLOCK
    )
    want = scores_ops.block_keys_reference(
        cache.index_rows, page_rows, 2, num_blocks, weight, EPS, cos, sin, BLOCK
    )
    assert torch.equal(got, want)


@pytest.mark.parametrize("length", [1, 4, 17, 32, 33, 64, 65])
def test_block_scores_prefill_cpu_exact(length):
    g = torch.Generator().manual_seed(length)
    positions = torch.arange(20, 20 + length)
    num_blocks = (int(positions.max()) + 1) // BLOCK
    queries = torch.randn(length, 2, 16, generator=g).to(torch.bfloat16)
    keys = torch.randn(1, num_blocks, 16, generator=g).to(torch.bfloat16)
    scale = 1.0 / math.sqrt(16)
    got = scores_ops.block_scores_prefill_triton(queries, keys, positions, BLOCK, scale)
    want = scores_ops.block_scores_prefill_reference(queries, keys, positions, BLOCK, scale)
    assert torch.equal(got, want)


def test_sparse_pages_to_csr_cpu_matches_reference():
    g = torch.Generator().manual_seed(11)
    geometry = indexing.QsaGeometry(BLOCK, 10, 16, 1.0, 4, 1, 16, PER_UNIT)
    parts = [
        (torch.tensor([0, 3, 45, 127, 128, 300]), 6),
        (torch.arange(43, 60), 1),
        (torch.arange(200, 233), 1),
    ]
    part_data = []
    for idx, (positions, rows) in enumerate(parts):
        num_blocks = (int(positions.max()) + 1) // BLOCK
        top = min(geometry.top_blocks, num_blocks)
        cache, _, _, _ = _make_cache(rows, num_blocks, 16, device="cpu", seed=100 + idx)
        selected = torch.zeros((len(positions), top), dtype=torch.long)
        selected_bogus = torch.full((len(positions), top), 10**6, dtype=torch.long)
        for q, pos in enumerate(positions.tolist()):
            complete = (pos + 1) // BLOCK
            c = min(complete, top)
            if c > 0:
                chosen = torch.randperm(complete, generator=g)[:c]
                selected[q, :c] = chosen
                selected_bogus[q, :c] = chosen
        counts = torch.div(positions + 1, BLOCK, rounding_mode="floor").clamp(max=top)
        part_data.append((cache, positions, selected, selected_bogus, counts, num_blocks, top, rows))

    lists = indexing.stack_page_lists(
        [(pos.tolist(), top) for _, pos, _, _, _, _, top, _ in part_data], BLOCK
    )
    layer_pages = 3 * PER_UNIT
    want = torch.full((lists.entries,), -1, dtype=torch.int32)
    got = torch.full((lists.entries,), -1, dtype=torch.int32)
    for (cache, positions, selected, selected_bogus, counts, num_blocks, _, rows), span, (first, _) in zip(
        part_data, lists.spans, lists.query_spans, strict=True
    ):
        _, base, _ = indexing.sparse_pages(cache, selected, counts, positions, geometry)
        indexing.place_part_pages(want, base, span, layer_pages)
        units = _unit_rows_from_cache(cache, rows, num_blocks)
        indexing.sparse_pages_to_csr_triton(
            got, lists.indptr, selected_bogus, positions, units, layer_pages, BLOCK, PER_UNIT, query_offset=first
        )
    assert torch.equal(got, want)


# ----------------------------------------------------------------- CUDA tests
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels need a GPU")
@pytest.mark.parametrize(
    ("num_blocks", "rows", "layer"),
    [
        (0, 1, 0),
        (1, 1, 0),
        (4, 1, 1),
        (17, 1, 2),
        (32, 1, 3),
        (33, 1, 0),
        (64, 1, 2),
        (65, 1, 1),
        (513, 1, 3),
        (2049, 1, 0),
        (4096, 1, 2),
        (32768, 1, 1),  # full 131K context
        (33, 4, 2),
    ],
)
def test_block_keys_triton_cuda(num_blocks, rows, layer):
    cache, weight, cos, sin = _make_cache(rows, num_blocks, DIM, device="cuda", seed=num_blocks + rows)
    page_rows = scores_ops.index_page_rows(cache, rows, num_blocks, BLOCK)
    got = scores_ops.block_keys_triton(
        cache.index_rows, page_rows, layer, num_blocks, weight, EPS, cos, sin, BLOCK
    )
    want = scores_ops.block_keys_reference(
        cache.index_rows, page_rows, layer, num_blocks, weight, EPS, cos, sin, BLOCK
    )
    assert got.shape == (rows, num_blocks, DIM)
    assert got.dtype == torch.bfloat16
    if num_blocks > 0:
        cos_sim = F.cosine_similarity(
            got.float().reshape(-1), want.float().reshape(-1), dim=0
        ).item()
        assert cos_sim > 0.9999, f"cos_sim={cos_sim}"
        torch.testing.assert_close(got.float(), want.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels need a GPU")
@pytest.mark.parametrize(
    ("ctx", "length"),
    [
        (0, 1),
        (0, 4),
        (0, 17),
        (0, 32),
        (0, 33),
        (0, 64),
        (0, 65),
        (0, 513),
        (2048, 17),
        (2048, 65),
        (2048, 2049),
        (126976, 65),
        (126976, 4096),  # full 131K context, 4096 queries x 32768 blocks
    ],
)
def test_block_scores_prefill_triton_cuda(ctx, length):
    g = torch.Generator().manual_seed(ctx + length)
    positions = torch.arange(ctx, ctx + length, device="cuda", dtype=torch.long)
    num_blocks = (ctx + length) // BLOCK
    queries = torch.randn(length, HEADS, DIM, generator=g).to(torch.bfloat16).cuda()
    keys = torch.randn(1, num_blocks, DIM, generator=g).to(torch.bfloat16).cuda()
    scale = 1.0 / math.sqrt(DIM)
    got = scores_ops.block_scores_prefill_triton(queries, keys, positions, BLOCK, scale)
    want = _chunked_prefill_ref(queries, keys, positions, BLOCK, scale)
    assert got.shape == (length, num_blocks)
    assert got.dtype == torch.float32
    assert torch.equal(torch.isinf(got), torch.isinf(want))
    finite = torch.isfinite(want)
    if finite.any():
        torch.testing.assert_close(got[finite], want[finite], atol=2e-2, rtol=1e-2)
    # Also verify 2D block_keys [NB, D] input shape when small
    if length <= 65:
        got_2d = scores_ops.block_scores_prefill_triton(queries, keys[0], positions, BLOCK, scale)
        assert torch.equal(got, got_2d)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels need a GPU")
def test_block_scores_prefill_triton_unsorted_and_topk_cuda():
    g = torch.Generator().manual_seed(77)
    positions = torch.tensor(
        [0, 1, 2, 3, 4, 127, 128, 300, 17, 2051, 513, 64, 65, 2052, 4095, 2049, 1024],
        device="cuda",
    )
    num_blocks = (int(positions.max()) + 1) // BLOCK
    queries = (torch.rand(len(positions), HEADS, DIM, generator=g) + 0.1).to(torch.bfloat16).cuda()
    keys = (torch.rand(1, num_blocks, DIM, generator=g) + 0.1).to(torch.bfloat16).cuda()
    scale = 1.0 / math.sqrt(DIM)
    got = scores_ops.block_scores_prefill_triton(queries, keys, positions, BLOCK, scale)
    want = scores_ops.block_scores_prefill_reference(queries, keys, positions, BLOCK, scale)
    assert torch.equal(torch.isinf(got), torch.isinf(want))
    finite = torch.isfinite(want)
    torch.testing.assert_close(got[finite], want[finite], atol=2e-2, rtol=1e-2)

    got_sel, got_cnt = scores_ops.select_from_scores(got, positions, BLOCK, 32)
    want_sel, want_cnt = scores_ops.select_from_scores(want, positions, BLOCK, 32)
    assert torch.equal(got_cnt, want_cnt)
    for row in range(len(positions)):
        c = int(want_cnt[row])
        if c == 0:
            continue
        got_set = set(got_sel[row, :c].tolist())
        want_set = set(want_sel[row, :c].tolist())
        if got_set != want_set:
            got_sum = want[row, got_sel[row, :c]].sum().item()
            want_sum = want[row, want_sel[row, :c]].sum().item()
            assert abs(got_sum - want_sum) < 1e-3, (row, got_set ^ want_set, got_sum, want_sum)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels need a GPU")
@pytest.mark.parametrize(
    ("ctx", "length"),
    [
        (0, 1),
        (0, 4),
        (0, 17),
        (0, 32),
        (0, 33),
        (0, 64),
        (0, 65),
        (0, 513),
        (2048, 2049),
        (126976, 4096),  # full 131K context
    ],
)
def test_sparse_pages_to_csr_triton_single_row_cuda(ctx, length):
    g = torch.Generator().manual_seed(ctx + length)
    geometry = indexing.QsaGeometry(BLOCK, TOP_BLOCKS, DIM, 1.0, 16, 2, DIM, PER_UNIT)
    positions = torch.arange(ctx, ctx + length, device="cuda", dtype=torch.long)
    num_blocks = (ctx + length) // BLOCK
    top = min(TOP_BLOCKS, num_blocks)
    cache, _, _, _ = _make_cache(1, num_blocks, DIM, device="cuda", seed=ctx + length)
    selected = torch.zeros((length, top), dtype=torch.long)
    selected_bogus = torch.full((length, top), 10**6, dtype=torch.long)
    for q in range(length):
        complete = (ctx + q + 1) // BLOCK
        c = min(complete, top)
        if c > 0:
            chosen = torch.randint(0, complete, (c,), generator=g)
            selected[q, :c] = chosen
            selected_bogus[q, :c] = chosen
    selected = selected.cuda()
    selected_bogus = selected_bogus.cuda()
    counts = torch.div(positions + 1, BLOCK, rounding_mode="floor").clamp(max=top)
    indptr_cpu, _ = indexing.host_page_lengths(positions.tolist(), BLOCK, top)
    entries = int(indptr_cpu[-1])
    layer_pages = 5 * PER_UNIT

    _, base, _ = indexing.sparse_pages(cache, selected, counts, positions, geometry)
    want = torch.full((entries,), -1, dtype=torch.int32, device="cuda")
    indexing.place_part_pages(want, base, (0, entries), layer_pages)

    got = torch.full((entries,), -1, dtype=torch.int32, device="cuda")
    units = _unit_rows_from_cache(cache, 1, num_blocks)
    indexing.sparse_pages_to_csr_triton(
        got, indptr_cpu.cuda(), selected_bogus, positions, units, layer_pages, BLOCK, PER_UNIT
    )
    assert torch.equal(got, want)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels need a GPU")
def test_sparse_pages_to_csr_triton_multipart_cuda():
    g = torch.Generator().manual_seed(2026)
    geometry = indexing.QsaGeometry(BLOCK, TOP_BLOCKS, DIM, 1.0, 16, 2, DIM, PER_UNIT)
    parts = [
        (torch.tensor([0, 3, 127, 128, 2051, 8195], device="cuda"), 6),  # single-query-per-row part
        (torch.arange(2051, 2051 + 33, device="cuda"), 1),  # multi part 1
        (torch.arange(16380, 16380 + 65, device="cuda"), 1),  # multi part 2
    ]
    part_data = []
    for idx, (positions, rows) in enumerate(parts):
        num_blocks = (int(positions.max()) + 1) // BLOCK
        top = min(TOP_BLOCKS, num_blocks)
        cache, _, _, _ = _make_cache(rows, num_blocks, DIM, device="cuda", seed=300 + idx)
        selected = torch.zeros((len(positions), top), dtype=torch.long)
        selected_bogus = torch.full((len(positions), top), 10**6, dtype=torch.long)
        for q, pos in enumerate(positions.tolist()):
            complete = (pos + 1) // BLOCK
            c = min(complete, top)
            if c > 0:
                chosen = torch.randint(0, complete, (c,), generator=g)
                selected[q, :c] = chosen
                selected_bogus[q, :c] = chosen
        selected = selected.cuda()
        selected_bogus = selected_bogus.cuda()
        counts = torch.div(positions + 1, BLOCK, rounding_mode="floor").clamp(max=top)
        part_data.append((cache, positions, selected, selected_bogus, counts, num_blocks, top, rows))

    lists = indexing.stack_page_lists(
        [(pos.tolist(), top) for _, pos, _, _, _, _, top, _ in part_data], BLOCK
    )
    indptr_dev = lists.indptr.cuda()
    layer_pages = 7 * PER_UNIT
    want = torch.full((lists.entries,), -1, dtype=torch.int32, device="cuda")
    got = torch.full((lists.entries,), -1, dtype=torch.int32, device="cuda")
    for (cache, positions, selected, selected_bogus, counts, num_blocks, _, rows), span, (first, _) in zip(
        part_data, lists.spans, lists.query_spans, strict=True
    ):
        _, base, _ = indexing.sparse_pages(cache, selected, counts, positions, geometry)
        indexing.place_part_pages(want, base, span, layer_pages)
        units = _unit_rows_from_cache(cache, rows, num_blocks)
        indexing.sparse_pages_to_csr_triton(
            got,
            indptr_dev,
            selected_bogus,
            positions,
            units,
            layer_pages,
            BLOCK,
            PER_UNIT,
            query_offset=first,
        )
    assert torch.equal(got, want)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels need a GPU")
def test_qsa_prefill_kernels_inference_mode_safety_cuda():
    ctx, length = 2048, 129
    num_blocks = (ctx + length) // BLOCK
    cache, weight, cos, sin = _make_cache(1, num_blocks, DIM, device="cuda", seed=99)
    page_rows = scores_ops.index_page_rows(cache, 1, num_blocks, BLOCK)
    units = _unit_rows_from_cache(cache, 1, num_blocks)
    g = torch.Generator().manual_seed(99)
    queries = (torch.rand(length, HEADS, DIM, generator=g) + 0.1).to(torch.bfloat16).cuda()
    positions = torch.arange(ctx, ctx + length, device="cuda", dtype=torch.long)
    top = min(TOP_BLOCKS, num_blocks)
    indptr_cpu, _ = indexing.host_page_lengths(positions.tolist(), BLOCK, top)
    indptr_dev = indptr_cpu.cuda()
    entries = int(indptr_cpu[-1])
    scale = 1.0 / math.sqrt(DIM)
    layer_pages = 2 * PER_UNIT

    # Baseline outside inference_mode
    keys_ref = scores_ops.block_keys_triton(
        cache.index_rows, page_rows, 2, num_blocks, weight, EPS, cos, sin, BLOCK
    )
    scores_ref = scores_ops.block_scores_prefill_triton(queries, keys_ref, positions, BLOCK, scale)
    sel_ref, cnt_ref = scores_ops.select_from_scores(scores_ref, positions, BLOCK, TOP_BLOCKS)
    pages_ref = torch.empty((entries,), dtype=torch.int32, device="cuda")
    indexing.sparse_pages_to_csr_triton(
        pages_ref, indptr_dev, sel_ref, positions, units, layer_pages, BLOCK, PER_UNIT
    )

    # Inside inference_mode (both pre-allocated normal buffer and fresh inference buffer)
    pages_prealloc = torch.empty((entries,), dtype=torch.int32, device="cuda")
    with torch.inference_mode():
        keys_inf = scores_ops.block_keys_triton(
            cache.index_rows, page_rows, 2, num_blocks, weight, EPS, cos, sin, BLOCK
        )
        scores_inf = scores_ops.block_scores_prefill_triton(queries, keys_inf, positions, BLOCK, scale)
        sel_inf, cnt_inf = scores_ops.select_from_scores(scores_inf, positions, BLOCK, TOP_BLOCKS)
        pages_fresh = torch.empty((entries,), dtype=torch.int32, device="cuda")
        indexing.sparse_pages_to_csr_triton(
            pages_prealloc, indptr_dev, sel_inf, positions, units, layer_pages, BLOCK, PER_UNIT
        )
        indexing.sparse_pages_to_csr_triton(
            pages_fresh, indptr_dev, sel_inf, positions, units, layer_pages, BLOCK, PER_UNIT
        )

    assert torch.equal(keys_inf, keys_ref)
    assert torch.equal(scores_inf, scores_ref)
    assert torch.equal(sel_inf, sel_ref)
    assert torch.equal(cnt_inf, cnt_ref)
    assert torch.equal(pages_prealloc, pages_ref)
    assert torch.equal(pages_fresh, pages_ref)

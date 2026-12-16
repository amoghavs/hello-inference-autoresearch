"""UVA zero-copy pinned host CPU memory lookup for Qwen4 PLE n-gram tables.

Reads only the indexed rows directly from a pinned host table (FP8 E4M3 or BF16) and
pinned host FP32 scale tensor over PCIe via CUDA Unified Virtual Addressing (UVA).
Zero host synchronization and fully safe under ``torch.cuda.CUDAGraph`` capture/replay
and ``torch.inference_mode()``.
"""

# No `from __future__ import annotations`: Triton's constexpr parser evaluates annotations.
import os
from typing import Any, cast

import torch
import triton
import triton.language as tl
from torch import Tensor

PLE_CPU_OFFLOAD_ENV = "RESIN_QWEN4_PLE_CPU_OFFLOAD"
_PLE_CPU_OFFLOAD_VALUES = ("0", "1")


def ple_cpu_offload() -> bool:
    """Whether to keep Qwen4 PLE n-gram tables in pinned CPU RAM for UVA zero-copy lookup."""
    value = os.environ.get(PLE_CPU_OFFLOAD_ENV, "0")
    if value not in _PLE_CPU_OFFLOAD_VALUES:
        raise ValueError(
            f"{PLE_CPU_OFFLOAD_ENV}={value!r}: expected one of {_PLE_CPU_OFFLOAD_VALUES}"
        )
    return value == "1"


@triton.jit
def _ple_uva_lookup_kernel(
    table_ptr_i64,
    scales_ptr_i64,
    rows_ptr,
    out_ptr,
    n_rows,
    rows_per_scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    MASK_D: tl.constexpr,
    IS_FP8: tl.constexpr,
    HAS_SCALE: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= n_rows:
        return
    row_id = tl.load(rows_ptr + pid).to(tl.int64)
    offs = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = offs < HEAD_DIM if MASK_D else None
    row_off = row_id * HEAD_DIM + offs
    if IS_FP8:
        t_ptr = tl.cast(table_ptr_i64, tl.pointer_type(tl.float8e4nv))
        vals = tl.load(t_ptr + row_off, mask=mask).to(tl.float32)
    else:
        t_ptr = tl.cast(table_ptr_i64, tl.pointer_type(tl.bfloat16))
        vals = tl.load(t_ptr + row_off, mask=mask).to(tl.float32)
    if HAS_SCALE:
        s_ptr = tl.cast(scales_ptr_i64, tl.pointer_type(tl.float32))
        scale = tl.load(s_ptr + row_id // rows_per_scale)
        vals = vals * scale
    out_off = pid.to(tl.int64) * HEAD_DIM + offs
    tl.store(out_ptr + out_off, vals.to(tl.bfloat16), mask=mask)


def ple_uva_lookup(
    table: Tensor,
    row_scales: Tensor,
    rows: Tensor,
    rows_per_scale: int,
) -> Tensor:
    """Gather ``rows`` [..., heads] from a pinned host PLE table into CUDA BF16 [..., heads * head_dim]."""
    if not rows.is_cuda:
        raise ValueError("ple_uva_lookup requires CUDA row indices")
    if table.ndim != 2 or not table.is_contiguous():
        raise ValueError("PLE table must be a contiguous 2D tensor")
    if table.device.type == "cpu" and not table.is_pinned():
        raise RuntimeError(
            "CPU PLE table must be pinned (pin_memory=True) for UVA zero-copy lookup"
        )
    if table.dtype == torch.float8_e4m3fn:
        is_fp8 = True
    elif table.dtype == torch.bfloat16:
        is_fp8 = False
    else:
        raise ValueError(f"unsupported PLE table dtype {table.dtype}")

    has_scale = bool(rows_per_scale)
    if has_scale:
        if row_scales.dtype != torch.float32 or not row_scales.is_contiguous():
            raise ValueError("PLE row_scales must be contiguous float32")
        if row_scales.device.type == "cpu" and not row_scales.is_pinned():
            raise RuntimeError(
                "CPU PLE row_scales must be pinned (pin_memory=True) for UVA zero-copy lookup"
            )

    head_dim = table.shape[1]
    out_shape = (*rows.shape[:-1], rows.shape[-1] * head_dim)
    rows_flat = rows.contiguous().reshape(-1)
    n_rows = rows_flat.numel()
    out = torch.empty(out_shape, dtype=torch.bfloat16, device=rows.device)
    if n_rows == 0:
        return out

    block_d = triton.next_power_of_2(head_dim)
    num_warps = 1 if block_d <= 128 else (2 if block_d <= 256 else 4)
    scales_ptr = row_scales.data_ptr() if has_scale else 0
    rps = int(rows_per_scale) if has_scale else 1
    cast(Any, _ple_uva_lookup_kernel)[(n_rows,)](
        table.data_ptr(),
        scales_ptr,
        rows_flat,
        out,
        n_rows,
        rps,
        HEAD_DIM=head_dim,
        BLOCK_D=block_d,
        MASK_D=block_d != head_dim,
        IS_FP8=is_fp8,
        HAS_SCALE=has_scale,
        num_warps=num_warps,
    )
    return out


__all__ = ["PLE_CPU_OFFLOAD_ENV", "ple_cpu_offload", "ple_uva_lookup"]

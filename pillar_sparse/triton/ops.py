"""PillarSparse 的 Triton 算子接口。

五个算子，全部作用在同一份 PillarCSR 上（**不需要重新格式化**）：

===========  ==========================================  ====================
算子          语义                                        输出
===========  ==========================================  ====================
``spmm``     ``C = A @ D``（D 稠密 ``(N,K)``）            稠密 ``(M,K)``
``spmv``     ``y = A @ x``（x 向量 ``(N,)``）             向量 ``(M,)``
``sddmm``    ``按 A 的结构采样点积，可选乘权``                       与 A 同稀疏模式
``softmax``  ``Softmax(x_i) = e^{x_i} / Σ_j e^{x_j}``      与 A 同稀疏模式
``log_softmax``  同上取 log                              与 A 同稀疏模式
===========  ==========================================  ====================

后三者的**输出下标公式与读 ``pcsr_values`` 的公式完全相同**（输出与输入同稀疏
模式），所以它们只是"在同一批 value 槽位上做逐元素/分段运算"，不需要任何位置
映射表 —— 这是 PillarCSR 的结构红利。

``softmax`` 的 ``dim`` 语义与 ``torch.sparse.softmax`` 一致：
``dim=1`` 按行 —— 一行完整落在它所属的行块内，所以一个 CTA 就够（Triton，扫 3 遍）；
``dim=0`` 按列 —— pillar = (行块, 列)，**一列的非零会散落在多个行块**里，
是跨块的分段归约，用 torch 的 ``scatter_*`` 实现（见 ``_softmax_dim0_torch``）。
"""
from __future__ import annotations

import torch
import triton

from ..pcsrmat import PillarCSRMatrix, offset_mask, value_offset_bits
from .configs import spmm_batches, spmm_config
from .grouped import grouped_spmm_kernel
from .kernels import (spmm_kernel, spmv_kernel, sddmm_kernel,
                      softmax_dim1_kernel, to_tl_dtype)

__all__ = ["spmm", "spmv", "sddmm", "softmax", "log_softmax"]


def _layout(pcsr):
    rows = pcsr.block_rows
    return dict(BR=max(16, triton.next_power_of_2(rows)),
                VOB=value_offset_bits(rows), LOWMASK=offset_mask(rows))


def _check_tiles(block_cols, block_dim):
    for n in (block_cols, block_dim):
        if n < 16 or n & (n - 1):
            raise ValueError("block_cols / block_dim 必须是至少为 16 的 2 的幂")


def _block_arrays(pcsr):
    return (pcsr.pcsr_block_offsets.contiguous(),
            pcsr.pcsr_pillar_metadata.contiguous(),
            pcsr.pcsr_values.contiguous())


def _check_device(pcsr, *inputs, devices=("cuda",)):
    device = pcsr.pcsr_values.device
    arrays = (pcsr.pcsr_block_offsets, pcsr.pcsr_pillar_metadata, *inputs)
    if device.type not in devices or any(t.device != device for t in arrays):
        raise ValueError("PillarCSR 与算子输入和输出必须位于同一受支持的设备")


def _resolve_precision(precision, in_dtype):
    if in_dtype != torch.float32:
        return ""
    if getattr(torch.version, "maca", None):
        # MetaX 3.8.2 lowers tf32x3 to an unsupported PTX conversion.
        if precision == "tf32x3":
            raise ValueError("MACA 上的 fp32 请使用 precision='ieee'")
        return precision or "ieee"
    if torch.version.hip:
        if precision == "tf32x3":
            raise ValueError("ROCm 上的 fp32 请使用 precision='ieee'")
        return precision or "ieee"
    return precision or "tf32x3"


def _num_blocks(pcsr):
    return pcsr.pcsr_block_offsets.shape[0] - 1


# --------------------------------------------------------------------------- #
# SpMM
# --------------------------------------------------------------------------- #
def spmm(pcsr: PillarCSRMatrix, dense: torch.Tensor, *,
         block_cols: int | None = None, block_dim: int = 128, num_warps: int | None = None,
         group_size: int | None = None,
         accum_dtype: torch.dtype = torch.float32, precision: str | None = None,
         out_dtype: torch.dtype = torch.float32,
         out: torch.Tensor | None = None) -> torch.Tensor:
    """``out = A @ dense``。

    Args:
        dense: ``(N, K)`` 稠密矩阵；它的 dtype 就是 mma 的输入 dtype。
        block_cols: 一次处理的 pillar 数，显式指定时须为至少 16 的 2 的幂。
            SM89 上 8 行 PCSR、宽度 256 的标准 FP32 配置默认用 16，通用内核其他配置用 32。
        group_size: None 自动选择，0 强制原版，1/2/4/8 指定每组行块数。
            分组内核要求 PCSR16、BF16 权值与输入、宽度 128 和 FP32 累加与连续输出。
            显式指定 block_cols 或 num_warps 时，需同时指定正的 group_size 才启用分组。
        block_dim: 每个 CTA 的输出列数（= gemm 的 N 维）。
        accum_dtype: mma 累积 dtype，**只能 fp32 或 fp16**（bf16 会编译失败）。
        precision: fp32 输入在 NVIDIA 上默认使用 "tf32x3"，ROCm 和 MACA 上使用 "ieee"。
        out_dtype: 输出 dtype（与累积 dtype 解耦）。
    """
    cols = 32 if block_cols is None else block_cols
    _check_tiles(cols, block_dim)
    M, N = pcsr.shape
    if dense.ndim != 2 or dense.shape[0] != N:
        raise ValueError(f"dense 的形状 {tuple(dense.shape)} 与 A 的列数 {N} 不符")
    K = dense.shape[1]
    out = (torch.empty(M, K, device=dense.device, dtype=out_dtype)
           if out is None else out)
    if out.shape != (M, K):
        raise ValueError(f"out 的形状应为 {(M, K)}")
    _check_device(pcsr, dense, out, devices=("cuda", "mlu", "musa"))
    group, cols, num_warps = spmm_config(
        pcsr, dense, out, accum_dtype, group_size, block_cols, block_dim, num_warps)
    if out.numel() == 0:
        return out
    offsets, meta, vals = _block_arrays(pcsr)
    dn = dense.contiguous()
    prec = (_resolve_precision(precision, dense.dtype) if dense.device.type == "cuda"
            else (precision or "ieee") if dense.dtype == torch.float32 else "")
    if (dense.device.type == "cuda" and block_cols is None and (pcsr.block_rows, K, block_dim, num_warps) == (8, 256, 128, 4)
            and vals.dtype == dense.dtype == accum_dtype == out.dtype == torch.float32
            and prec == "tf32x3" and torch.version.hip is None
            and torch.cuda.get_device_capability(dense.device) == (8, 9)):
        cols = 16
    width_tiles = triton.cdiv(K, block_dim)
    with getattr(torch, dense.device.type).device(dense.device):
        for start, count in spmm_batches(dense.device, _num_blocks(pcsr), group, width_tiles, num_warps):
            row = start * pcsr.block_rows
            off = offsets[start:] if start else offsets
            dst = out[row:] if row else out
            if group:
                grouped_spmm_kernel[(triton.cdiv(count, group),)](
                    off, meta, vals, dn, dst, M - row, count,
                    G=group, C=cols, num_warps=num_warps)
            else:
                spmm_kernel[(count, width_tiles)](
                    off, meta, vals, dn, dst, M - row, N,
                    dn.stride(0), dn.stride(1), out.stride(0), out.stride(1),
                    **_layout(pcsr), BC=cols, BD=block_dim, WIDTH=K,
                    IN_DTYPE=to_tl_dtype(dense.dtype), OUT_DTYPE=to_tl_dtype(accum_dtype),
                    PREC=prec, num_warps=num_warps)
    return out


# --------------------------------------------------------------------------- #
# SpMV
# --------------------------------------------------------------------------- #
def spmv(pcsr: PillarCSRMatrix, x: torch.Tensor, *,
         block_cols: int = 64, num_warps: int = 4,
         out: torch.Tensor | None = None) -> torch.Tensor:
    """``y = A @ x``（``x`` 是 ``(N,)`` 向量，输出 ``(M,)``）。

    输入与 PCSR 共用设备，默认返回 FP32 向量。
    """
    M, N = pcsr.shape
    if x.shape != (N,):
        raise ValueError(f"x 的形状应为 {(N,)}")
    out = (torch.empty(M, device=x.device, dtype=torch.float32)
           if out is None else out)
    if out.shape != (M,) or not out.is_contiguous():
        raise ValueError(f"out 应为形状 {(M,)} 的连续向量")
    _check_device(pcsr, x, out)
    if M == 0:
        return out
    offsets, meta, vals = _block_arrays(pcsr)
    xc = x.contiguous()
    with torch.cuda.device(x.device):
        spmv_kernel[(_num_blocks(pcsr),)](
            offsets, meta, vals, xc, out, M,
            **_layout(pcsr), BC=block_cols,
            ACC_DTYPE=to_tl_dtype(torch.float32), num_warps=num_warps)
    return out


# --------------------------------------------------------------------------- #
# SDDMM
# --------------------------------------------------------------------------- #
def sddmm(pcsr: PillarCSRMatrix, d1: torch.Tensor, d2: torch.Tensor, *,
          block_cols: int = 32, block_dim: int = 64, num_warps: int | None = None,
          accum_dtype: torch.dtype = torch.float32, precision: str | None = None,
          out_dtype: torch.dtype | None = None,
          out: torch.Tensor | None = None, weighted: bool = False) -> torch.Tensor:
    """以 PCSR values 顺序返回 d1[i] 与 d2[j] 的点积。

    weighted=True 在写回前乘以 A[i,j]，与原版 PillarSparse 的 SDDMM 一致。
    默认按存储位置采样，包括显式存储的零，与原有 TriPillar 调用兼容。
    """
    _check_tiles(block_cols, block_dim)
    if num_warps is None:
        # C500 with MACA 3.8.2.2 intermittently faults on repeated weighted
        # launches at 4 warps. Keep explicit tuning overrides and other backends.
        single_warp = (weighted and getattr(torch.version, "maca", None) == "3.8.2.2"
                       and d1.is_cuda and "C500" in torch.cuda.get_device_name(d1.device))
        num_warps = 1 if single_warp else 4
    M, N = pcsr.shape
    if d1.ndim != 2 or d1.shape[0] != M:
        raise ValueError(f"d1 应为 {M} 行的二维张量")
    K = d1.shape[1]
    if d2.shape != (N, K):
        raise ValueError(f"d2 的形状 {tuple(d2.shape)} 应为 {(N, K)}")
    out_dtype = out_dtype or d1.dtype
    out = (torch.empty(pcsr.nnz, device=d1.device, dtype=out_dtype)
           if out is None else out)
    if out.shape != (pcsr.nnz,) or not out.is_contiguous():
        raise ValueError(f"out 应为形状 {(pcsr.nnz,)} 的连续向量")
    _check_device(pcsr, d1, d2, out)
    if pcsr.nnz == 0:
        return out
    offsets, meta, vals = _block_arrays(pcsr)
    d1c, d2c = d1.contiguous(), d2.contiguous()
    prec = _resolve_precision(precision, d1.dtype)
    with torch.cuda.device(d1.device):
        sddmm_kernel[(_num_blocks(pcsr),)](
            offsets, meta, d1c, d2c, out, K, d1c.stride(0), d2c.stride(0),
            **_layout(pcsr), BC=block_cols, BD=block_dim, M=M,
            weights_ptr=vals if weighted else None,
            IN_DTYPE=to_tl_dtype(d1.dtype), OUT_DTYPE=to_tl_dtype(accum_dtype),
            PREC=prec, num_warps=num_warps)
    return out


# --------------------------------------------------------------------------- #
# softmax / log_softmax
# --------------------------------------------------------------------------- #
def _popcount32(x: torch.Tensor) -> torch.Tensor:
    """对 int64 张量的低 32 位做 popcount（torch 没有原语，用 SWAR 位技巧）。"""
    x = x & 0xFFFFFFFF
    x = x - ((x >> 1) & 0x55555555)
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F
    return ((x * 0x01010101) >> 24) & 0x3F


def _values_column_index(pcsr) -> torch.Tensor:
    """``[nnz]``：每个 value 在 values 数组里的**全局列号**。

    顺序天然对齐 —— ``pcsr_values`` 是逐 pillar、pillar 内按 bitmap 升序存的，
    所以 ``repeat_interleave(列号, 每个 pillar 的非零数)`` 就是逐 value 的列号。
    """
    meta = pcsr.pcsr_pillar_metadata
    packed = meta[:, 1].to(torch.int64)
    sizes = _popcount32(packed >> value_offset_bits(pcsr.block_rows))      # 每个 pillar 的非零数
    cols = meta[:, 0].to(torch.int64)
    return torch.repeat_interleave(cols, sizes)


def _softmax_dim0_torch(pcsr, is_log, out_dtype):
    """``dim=0``（按列）。

    ⚠️ 这里**不能用「一个 CTA 一个行块」的写法**：pillar = (行块, 列)，所以
    **一列的非零会散落在多个行块**里 —— 按列归一化是一个跨块的分段归约。
    实现就退化成"按列 scatter 求 max / sum"（对 ``nnz`` 是 O(n) 的访存密集算子，
    正是 ``scatter_reduce_`` / ``scatter_add_`` 擅长的事，Triton 在这里没有优势）。
    """
    vals = pcsr.pcsr_values
    dev = vals.device
    x = vals.float()
    col_of_value = _values_column_index(pcsr)
    N = pcsr.shape[1]

    cmax = torch.full((N,), float("-inf"), device=dev, dtype=torch.float32)
    cmax.scatter_reduce_(0, col_of_value, x, reduce="amax", include_self=True)
    e = torch.exp(x - cmax[col_of_value])
    csum = torch.zeros(N, device=dev, dtype=torch.float32)
    csum.scatter_add_(0, col_of_value, e)

    if is_log:
        y = (x - cmax[col_of_value]) - torch.log(csum[col_of_value])
    else:
        y = e / csum[col_of_value]
    return y.to(out_dtype)


def _softmax_impl(pcsr: PillarCSRMatrix, dim: int, is_log: bool,
                  block_cols: int, num_warps: int,
                  out_dtype: torch.dtype | None) -> PillarCSRMatrix:
    if dim not in (0, 1):
        raise ValueError("dim 只能是 0（按列）或 1（按行）")
    offsets, meta, vals = _block_arrays(pcsr)
    out_dtype = out_dtype or vals.dtype

    if dim == 0:
        new_vals = _softmax_dim0_torch(pcsr, is_log, out_dtype)
    else:
        new_vals = torch.empty_like(vals, dtype=out_dtype)
        src = vals if vals.dtype == torch.float32 else vals.float()
        if pcsr.nnz:
            _check_device(pcsr)
            with torch.cuda.device(src.device):
                softmax_dim1_kernel[(_num_blocks(pcsr),)](
                    offsets, meta, src, new_vals,
                    **_layout(pcsr), BC=block_cols, IS_LOG=is_log,
                    num_warps=num_warps)
    return PillarCSRMatrix(
        shape=pcsr.shape, nnz=pcsr.nnz, block_rows=pcsr.block_rows,
        device=pcsr.device, dtype=out_dtype,
        pcsr_block_offsets=pcsr.pcsr_block_offsets,
        pcsr_pillar_metadata=pcsr.pcsr_pillar_metadata,
        pcsr_values=new_vals)


def softmax(pcsr: PillarCSRMatrix, dim: int = 1, *, block_cols: int = 64,
            num_warps: int = 4,
            out_dtype: torch.dtype | None = None) -> PillarCSRMatrix:
    """``Softmax(x_i) = e^{x_i} / Σ_j e^{x_j}``，只在该切片**已指定的非零**上归一
    （未指定的项视为 ``-inf``，与 ``torch.sparse.softmax`` 一致）。

    ``dim=1`` 按行（一行可跨该行块的多个 pillar，kernel 里扫 3 遍：
    max → Σexp → 写回）；``dim=0`` 按列（跨行块归约）。
    """
    return _softmax_impl(pcsr, dim, False, block_cols, num_warps, out_dtype)


def log_softmax(pcsr: PillarCSRMatrix, dim: int = 1, *, block_cols: int = 64,
                num_warps: int = 4,
                out_dtype: torch.dtype | None = None) -> PillarCSRMatrix:
    """``log(Softmax(...))``，数值上等价于 ``(x - max) - log(Σ e^{x-max})``。"""
    return _softmax_impl(pcsr, dim, True, block_cols, num_warps, out_dtype)

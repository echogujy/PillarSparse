"""CSR -> PillarCSR 的 **GPU 转换器**。

先按 (行块, 列) 稳定排序，合并重复坐标，再对 pillar 边界做前缀和。
行块内排序不会改变块的起止位置，因此可以直接从 CSR 行指针得到
每个块的 value 边界，并在这些位置读取累计 pillar 数。
Triton 将列号、块内偏移和行位图直接写入最终的 metadata。

``backend="torch"`` 走等价的 ``scatter_add_`` / ``scatter_reduce_``（不需要
写 kernel，作为对照与兜底），两者结果**逐位一致**（有测试覆盖）。
"""
from __future__ import annotations

import time

import torch
import triton
import triton.language as tl

from ..pcsrmat import PillarCSRMatrix, value_offset_bits, BLOCK_ROWS, _check_block_rows

_INT32_MAX = (1 << 31) - 1

__all__ = ["csr_to_pcsr", "from_torch_csr_fast"]


# --------------------------------------------------------------------- #
# Triton 原子编码
# --------------------------------------------------------------------- #
@triton.jit
def _expand_rows(indptr, out, rows, nnz, BLOCK: tl.constexpr, STEPS: tl.constexpr):
    """Find the first CSR row end greater than each edge index."""
    edge = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    lo = tl.full([BLOCK], 0, tl.int32)
    hi = tl.full([BLOCK], rows, tl.int32)
    for _ in range(STEPS):
        mid = lo + (hi - lo) // 2
        end = tl.load(indptr + mid + 1, mask=mid < rows, other=2147483647)
        lo = tl.where(end <= edge, mid + 1, lo)
        hi = tl.where(end <= edge, hi, mid)
    tl.store(out + edge, lo, mask=edge < nnz)


@triton.jit
def _atomic_encode_kernel(
    col_ptr, lr_ptr, blk_ptr, pid_ptr, start_ptr, meta_ptr, max_ptr, nnz,
    VOB: tl.constexpr, CHECK: tl.constexpr, THREADS: tl.constexpr, BASE: tl.constexpr = 0,
):
    """首元素写列号和低位偏移，每个非零元贡献一个互不重叠的高位。"""
    program = BASE + tl.program_id(0)
    off = program * THREADS + tl.arange(0, THREADS)
    m = off < nnz
    lr = tl.load(lr_ptr + off, mask=m, other=0)
    pid = tl.load(pid_ptr + off, mask=m, other=0)
    # 前一个元素可能位于另一个 program 中，必须按全局位置判断。
    prev = tl.load(pid_ptr + off - 1, mask=m & (off > 0), other=-1)
    first = m & (pid != prev)
    blk = tl.load(blk_ptr + off, mask=first, other=0)
    start = tl.load(start_ptr + blk, mask=first, other=0)
    local = tl.where(first, off - start, 0)
    if CHECK:
        tl.store(max_ptr + program, tl.max(local, axis=0))
    dest = meta_ptr + pid.to(tl.int64) * 2
    col = tl.load(col_ptr + off, mask=first, other=0)
    tl.store(dest, col, mask=first)
    bits = tl.full([THREADS], 1, tl.int32) << (lr + VOB)
    # 去重保证每个位只出现一次，低位偏移只由首元素贡献。
    tl.atomic_add(dest + 1, bits | local, mask=m)


def _encode_triton(col_s, lr_s, blk_s, pillar_id, num_pillars, starts, vob,
                   threads: int = 256):
    dev = col_s.device
    nnz = lr_s.numel()
    metadata = torch.zeros((num_pillars, 2), device=dev, dtype=torch.int32)
    grid = (triton.cdiv(nnz, threads),)
    check = nnz > (1 << vob)
    maxima = torch.empty(grid[0] if check else 1, device=dev, dtype=torch.int32)
    with getattr(torch, dev.type).device(dev):
        # Keep global indices across launches, including a pillar spanning the split.
        limit = 65532 // 4 if dev.type == "mlu" else grid[0]
        for base in range(0, grid[0], limit):
            batch = (min(grid[0] - base, limit),)
            _atomic_encode_kernel[batch](
                col_s, lr_s, blk_s, pillar_id, starts, metadata, maxima, nnz,
                VOB=vob, CHECK=check, THREADS=threads, BASE=base)
    if check and maxima.max().item() >= (1 << vob):
        raise ValueError(f"行块内的 pillar 起始偏移超出 {vob} 位可表示范围")
    return metadata.view(torch.uint32)


def _encode_torch(col_s, lr_s, blk_s, pillar_id, num_pillars, num_blocks, vob):
    """等价的 torch 实现（scatter_add_ / scatter_reduce_），作对照与兜底。"""
    dev = col_s.device
    idx = torch.arange(col_s.numel(), device=dev, dtype=torch.int32)
    bit = torch.bitwise_left_shift(torch.ones_like(lr_s), lr_s).to(torch.int32)

    bitmap = torch.zeros(num_pillars, device=dev, dtype=torch.int32)
    bitmap.scatter_add_(0, pillar_id.long(), bit)

    first = torch.full((num_pillars,), _INT32_MAX, device=dev, dtype=torch.int32)
    first.scatter_reduce_(0, pillar_id.long(), idx, reduce="amin")

    blk_first = torch.full((num_blocks,), _INT32_MAX, device=dev, dtype=torch.int32)
    blk_first.scatter_reduce_(0, blk_s.long(), idx, reduce="amin")

    return _assemble(col_s, blk_s, first, blk_first, bitmap, vob), bitmap


def _assemble(col_s, blk_s, first, blk_first, bitmap, vob):
    """把 (col, bitmap, 块内 value 偏移) 打包成 ``metadata[p, 2]``。

    ⚠️ 必须按位重解释成 **uint32**：``bitmap << vob`` 会超出 int32 的正数范围
    （bitmap 最大 0xFFFF -> 0xFFFF0000），在 int32 下是负数。若下游用
    ``.to(torch.int64)`` 读它会**符号扩展**，``>> vob`` 解出的 bitmap 就全错了；
    uint32 是零扩展，正确。
    """
    f = first.long()
    blk_of_pillar = blk_s[f]
    local_offset = first - blk_first[blk_of_pillar.long()]
    if col_s.numel() > (1 << vob) and local_offset.max().item() >= (1 << vob):
        raise ValueError(f"行块内的 pillar 起始偏移超出 {vob} 位可表示范围")
    packed = ((bitmap << vob) | local_offset).to(torch.int32)
    col_i32 = col_s[f].to(torch.int32)
    return torch.stack([col_i32, packed], dim=1).contiguous().view(torch.uint32)


# --------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------- #
def csr_to_pcsr(indptr, indices, values, num_rows, num_cols,
                block_rows: int = BLOCK_ROWS, device="cuda:0",
                backend: str = "triton"):
    """CSR -> ``(block_offsets, metadata, values, stats)``。

    Args:
        backend: ``"triton"``（默认）/ ``"torch"``，两者结果逐位一致。
    """
    dev = torch.device(device)
    _check_block_rows(block_rows)
    if backend not in ("triton", "torch"):
        raise ValueError(f"未知的转换 backend {backend!r}")
    if values.numel() > _INT32_MAX or num_cols > (1 << 31):
        raise ValueError("GPU 转换器的游标和列索引须在 int32 范围内")
    vob = value_offset_bits(block_rows)
    num_blocks = (num_rows + block_rows - 1) // block_rows
    t0 = time.time()

    indptr = indptr.to(dev).to(torch.int64)
    col32 = indices.to(dev).to(torch.int32)          # 4B/nnz，不用 int64
    values = values.to(dev)

    counts = indptr[1:] - indptr[:-1]
    nnz = indices.numel()
    if values.numel() != nnz or indptr.numel() != num_rows + 1:
        raise ValueError("CSR 行指针、列索引或值的长度不匹配")
    stats = {"nnz": nnz, "num_blocks": num_blocks, "num_pillars": 0,
             "dedup_removed": 0}
    if nnz == 0:
        stats["t_total_ms"] = 0.0
        return (torch.zeros(num_blocks + 1, 2, device=dev, dtype=torch.int32),
                torch.empty((0, 2), device=dev, dtype=torch.uint32),
                values[:0].contiguous(), stats)

    # 1) 按块展开。指定输出长度，避免为获取长度而同步 GPU。
    boundaries = indptr[::block_rows]
    if num_rows % block_rows:
        boundaries = torch.cat((boundaries, indptr[-1:]))
    if dev.type == "mlu":
        # Coincident starts count empty rows. The extra slot absorbs trailing ones.
        marks = torch.zeros(nnz + 1, dtype=torch.int32, device=dev)
        marks.index_add_(0, indptr[:-1], torch.ones(num_rows, dtype=torch.int32, device=dev))
        row = marks[:-1].cumsum(0, dtype=torch.int32) - 1
        blk = row // block_rows
        del marks
    elif dev.type == "musa" and backend == "triton":
        # Avoid two slow repeat_interleave calls on MUSA.
        row = torch.empty(nnz, device=dev, dtype=torch.int32)
        with torch.musa.device(dev):
            _expand_rows[(triton.cdiv(nnz, 256),)](
                indptr.contiguous(), row, num_rows, nnz, BLOCK=256, STEPS=num_rows.bit_length())
        blk = row // block_rows
    else:
        blk_counts = boundaries[1:] - boundaries[:-1]
        blk = torch.repeat_interleave(
            torch.arange(num_blocks, device=dev, dtype=torch.int32), blk_counts, output_size=nnz)

    # 2) 一次稳定排序，键只要 (blk, col)：CSR 是行主序，同一个 (blk, col) 组内
    #    的元素天然按 local_row 升序，稳定排序会保住它 —— 所以 lr 不必进键，
    #    键可以压到 int32（需要 num_blocks*num_cols < 2^31）。
    key32_ok = num_blocks * num_cols < (1 << 31)
    if key32_ok:
        key = blk * num_cols + col32
    else:
        key = blk.to(torch.int64) * num_cols + col32.to(torch.int64)
    stats["key_dtype"] = "int32" if key32_ok else "int64"

    key_s, order = torch.sort(key, stable=True)
    del key
    # lr 刻意放到排序之后再构造（实测峰值就在排序那一步）
    if dev.type == "mlu" or (dev.type == "musa" and backend == "triton"):
        lr = row % block_rows
        del row
    else:
        lr = torch.repeat_interleave(
            (torch.arange(num_rows, device=dev, dtype=torch.int32) % block_rows), counts, output_size=nnz)
    lr_s_all = lr[order]
    val_s_all = values[order]

    # 3) 去重：同一个 (blk, col, lr) 只留一个，保证 bitmap 的 add == or。
    #    键相同的元素相邻且组内 lr 升序 ⇒ 相等的 lr 也相邻，只比相邻两项。
    keep = torch.ones(nnz, device=dev, dtype=torch.bool)
    keep[1:] = ~((key_s[1:] == key_s[:-1]) & (lr_s_all[1:] == lr_s_all[:-1]))
    n_kept = int(keep.sum().item())
    stats["dedup_removed"] = nnz - n_kept
    t_sort = time.time()

    # 稳定排序只改变块内次序，blk 已按块排序。
    if n_kept == nnz:
        key_kept, lr_s, val_s = key_s, lr_s_all, val_s_all
        blk_s = blk
    else:
        key_kept = key_s[keep].contiguous()
        lr_s = lr_s_all[keep].contiguous()
        blk_s = blk[keep]
        order = order[keep]
        # 将原始块边界映射到去重后的坐标，重复项的值相加。
        prefix = torch.cat((indptr.new_zeros(1), keep.cumsum(0)))
        boundaries = prefix[boundaries]
        group = prefix[1:] - 1
        val_s = values.new_zeros(n_kept).index_add_(0, group, val_s_all)
        del prefix, group
    col_s = col32[order]
    del key_s, lr_s_all, val_s_all, keep, order, blk, lr

    # 4) pillar 边界：block 或 col 变化处
    # 前缀长度多一位，令 prefix[0] = 0，空块也可直接读取。
    starts = torch.empty(n_kept + 1, device=dev, dtype=torch.int32)
    starts[0] = 0
    starts[1] = 1
    starts[2:] = key_kept[1:] != key_kept[:-1]
    pillar_prefix = torch.cumsum(starts, 0, dtype=torch.int32)
    pillar_id = pillar_prefix[1:] - 1
    num_pillars = int(pillar_prefix[-1].item())
    stats["num_pillars"] = num_pillars
    del key_kept, starts
    value_offsets = boundaries.int().contiguous()

    # 5) 编码
    t_enc0 = time.time()
    if backend == "torch":
        metadata, _ = _encode_torch(col_s, lr_s, blk_s, pillar_id,
                                    num_pillars, num_blocks, vob)
    else:
        metadata = _encode_triton(col_s, lr_s, blk_s, pillar_id,
                                  num_pillars, value_offsets, vob)
    t_enc = time.time()

    # 6) block_offsets：(累计 pillar 数, 累计 value 数)
    block_offsets = torch.stack((pillar_prefix[boundaries], value_offsets), dim=1)

    stats["t_sort_ms"] = (t_sort - t0) * 1000
    stats["t_encode_ms"] = (t_enc - t_enc0) * 1000
    stats["t_total_ms"] = (time.time() - t0) * 1000
    return block_offsets.contiguous(), metadata, val_s, stats


def from_torch_csr_fast(matrix, block_rows: int = BLOCK_ROWS, device=None,
                        backend: str = "triton"):
    """``torch.sparse`` COO/CSR -> ``(PillarCSRMatrix, stats)``（全 GPU 转换）。"""
    csr = matrix.to_sparse_csr()
    dev = device or matrix.device
    offsets, metadata, values, stats = csr_to_pcsr(
        csr.crow_indices(), csr.col_indices(), csr.values(),
        csr.shape[0], csr.shape[1], block_rows=block_rows, device=dev,
        backend=backend)
    mat = PillarCSRMatrix(
        shape=tuple(csr.shape), nnz=int(values.numel()), block_rows=block_rows,
        device=dev, dtype=values.dtype,
        pcsr_block_offsets=offsets, pcsr_pillar_metadata=metadata,
        pcsr_values=values)
    return mat, stats

"""CSR -> PillarCSR 的 **GPU 转换器**。

三步，前两步在 torch 上、第 2 步的核心在 Triton：

1. **展开 + 排序（torch）**：CSR 本身已经按行块分好组了（第 b 块 =
   ``indptr[R*b : R*(b+1)]`` 连续区间），所以"按 block 分组"不需要排序；
   只剩"块内按列"，一次 ``torch.sort``（CUB radix）解决。键只要 ``(blk, col)``
   —— 稳定排序会保住 CSR 天然的 ``local_row`` 升序，所以键能压到 **int32**。
2. **原子编码（Triton）**：一趟扫描同时产出
   * ``bitmap``：``atomic_add(bitmap[pid], 1 << lr)``（同 pillar 内每个 bit 只置
     一次，所以 add ≡ or；Triton 也没有 ``atomic_or``，但有 ``atomic_add``/``min``）
   * ``first``：``atomic_min(first[pid], idx)``
   * ``blk_first``：``atomic_min(blk_first[blk], idx)``
3. **组装**：``block_offsets`` / ``metadata`` / ``values``。

**为什么第 1 步不放进 kernel**：分组其实不需要排序（CSR 天然有序），只有"块内按列"
要排 —— 而这是个 CUB radix sort 能一次做完的活。用 Triton 手写分段排序没有收益。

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
def _atomic_encode_kernel(
    lr_ptr, blk_ptr, pid_ptr, bitmap_ptr, first_ptr, blk_first_ptr, nnz,
    THREADS: tl.constexpr,
):
    """一趟扫描产出 bitmap 与 pillar/block 的首个排序下标。

    三个输出需由调用方预先初始化：bitmap=0、first=INT32_MAX、blk_first=INT32_MAX。
    """
    off = tl.program_id(0) * THREADS + tl.arange(0, THREADS)
    m = off < nnz
    lr = tl.load(lr_ptr + off, mask=m, other=0)
    blk = tl.load(blk_ptr + off, mask=m, other=0)
    pid = tl.load(pid_ptr + off, mask=m, other=0)
    one = tl.full([THREADS], 1, tl.int32)
    tl.atomic_add(bitmap_ptr + pid, one << lr, mask=m)
    tl.atomic_min(first_ptr + pid, off, mask=m)
    tl.atomic_min(blk_first_ptr + blk, off, mask=m)


def _encode_triton(col_s, lr_s, blk_s, pillar_id, num_pillars, num_blocks, vob,
                   threads: int = 256):
    dev = col_s.device
    bitmap = torch.zeros(num_pillars, device=dev, dtype=torch.int32)
    first = torch.full((num_pillars,), _INT32_MAX, device=dev, dtype=torch.int32)
    blk_first = torch.full((num_blocks,), _INT32_MAX, device=dev, dtype=torch.int32)
    nnz = int(lr_s.numel())
    if nnz:
        grid = (triton.cdiv(nnz, threads),)
        with torch.cuda.device(dev):
            _atomic_encode_kernel[grid](
                lr_s.contiguous(), blk_s.contiguous(), pillar_id.contiguous(),
                bitmap, first, blk_first, nnz, THREADS=threads)
    return _assemble(col_s, blk_s, first, blk_first, bitmap, vob), bitmap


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
    if col_s.numel() > (1 << vob) and torch.any(local_offset >= (1 << vob)):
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
    nnz = int(counts.sum().item())
    stats = {"nnz": nnz, "num_blocks": num_blocks, "num_pillars": 0,
             "dedup_removed": 0}
    if nnz == 0:
        stats["t_total_ms"] = 0.0
        return (torch.zeros(num_blocks + 1, 2, device=dev, dtype=torch.int32),
                torch.empty((0, 2), device=dev, dtype=torch.uint32),
                values[:0].contiguous(), stats)

    # 1) 展开 (blk, lr)。只展开**短的**源数组：blk 从 num_blocks 长的 arange 展开，
    #    lr 从 num_rows 长的模式展开 —— 全程 int32，没有 nnz 长的 int64。
    row_starts = torch.arange(num_blocks, device=dev, dtype=torch.int64) * block_rows
    row_ends = torch.clamp(row_starts + block_rows, max=num_rows)
    blk_counts = indptr[row_ends] - indptr[row_starts]

    blk = torch.repeat_interleave(
        torch.arange(num_blocks, device=dev, dtype=torch.int32), blk_counts)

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
    lr = torch.repeat_interleave(
        (torch.arange(num_rows, device=dev, dtype=torch.int32) % block_rows), counts)
    lr_s_all = lr[order]
    val_s_all = values[order]

    # 3) 去重：同一个 (blk, col, lr) 只留一个，保证 bitmap 的 add == or。
    #    键相同的元素相邻且组内 lr 升序 ⇒ 相等的 lr 也相邻，只比相邻两项。
    keep = torch.ones(nnz, device=dev, dtype=torch.bool)
    keep[1:] = ~((key_s[1:] == key_s[:-1]) & (lr_s_all[1:] == lr_s_all[:-1]))
    n_kept = int(keep.sum().item())
    stats["dedup_removed"] = nnz - n_kept
    t_sort = time.time()

    skip_copy = (n_kept == nnz)          # 输入本来没有重复元：完全不用拷贝
    if skip_copy:
        key_kept, lr_s, val_s = key_s, lr_s_all, val_s_all
    else:
        key_kept = key_s[keep].contiguous()
        lr_s = lr_s_all[keep].contiguous()
        # CSR permits repeated coordinates. Sum their weights before bitmap packing.
        group = keep.cumsum(0) - 1
        val_s = values.new_zeros(n_kept).index_add_(0, group, val_s_all)
    del key_s, lr_s_all, val_s_all, keep, order, blk, lr

    # blk / col 直接从键回推，省掉两次 gather
    blk_s = (key_kept // num_cols).to(torch.int32).contiguous()
    col_s = (key_kept - blk_s.to(key_kept.dtype) * num_cols).to(torch.int32).contiguous()

    # 4) pillar 边界：block 或 col 变化处
    new_p = torch.ones(n_kept, device=dev, dtype=torch.bool)
    new_p[1:] = (blk_s[1:] != blk_s[:-1]) | (col_s[1:] != col_s[:-1])
    pillar_id = (torch.cumsum(new_p.to(torch.int32), 0) - 1).to(torch.int32).contiguous()
    num_pillars = int(pillar_id[-1].item()) + 1
    stats["num_pillars"] = num_pillars

    # 5) 编码
    t_enc0 = time.time()
    if backend == "torch":
        metadata, _ = _encode_torch(col_s, lr_s, blk_s, pillar_id,
                                    num_pillars, num_blocks, vob)
    else:
        metadata, _ = _encode_triton(col_s, lr_s, blk_s, pillar_id,
                                     num_pillars, num_blocks, vob)
    t_enc = time.time()

    # 6) block_offsets：(累计 pillar 数, 累计 value 数)
    kept_per_block = torch.bincount(blk_s.long(), minlength=num_blocks)
    value_end = torch.cumsum(kept_per_block, 0).to(torch.int32)
    pil_per_block = torch.bincount(blk_s[new_p].long(), minlength=num_blocks)
    pillar_end = torch.cumsum(pil_per_block, 0).to(torch.int32)
    block_offsets = torch.zeros(num_blocks + 1, 2, device=dev, dtype=torch.int32)
    block_offsets[1:, 0] = pillar_end
    block_offsets[1:, 1] = value_end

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

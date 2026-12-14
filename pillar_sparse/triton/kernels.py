"""PillarSparse 的 Triton kernels（纯 block/tile 级，不碰线程 / shared / swizzle）。

五个算子共用同一套 PillarCSR 解码：

    col, packed = 一次连续读 metadata[p]（int2）再 tl.split
    bitmap = uint32(packed) >> VOB         # 该 pillar 在块内哪几行有非零
    voff   =  packed & LOWMASK             # 该 pillar 在块内 value 段的起点偏移
    # 行 i 的 value 下标 = value_s + voff + popcount(bitmap 的前 i 位)
    #                   = value_s + voff + cumsum(bit)[i] - bit[i]
    bit = (bitmap[None, :] >> i) & 1                 # [BR, BC]

关键结构事实（决定了哪些算子天然适配）：

* **SDDMM / 按行 softmax** 的输出下标公式与读 ``pcsr_values`` 的公式**完全相同**
  —— 因为它们的输出与输入同稀疏模式。所以不需要任何位置映射表。
* **SpMV** 计算每个非零只用一次乘法，metadata 的占比较高。

mma 精度是编译期 ``tl.constexpr``：``IN_DTYPE`` / ``OUT_DTYPE`` /
``PREC``（仅 fp32 输入时用 ``"tf32"`` / ``"tf32x3"`` / ``"ieee"``）。
"""
import torch
import triton
import triton.language as tl

__all__ = [
    "spmm_kernel", "spmv_kernel", "sddmm_kernel", "softmax_dim1_kernel",
]

_TL_DTYPE = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
}


def to_tl_dtype(dtype: torch.dtype):
    if dtype not in _TL_DTYPE:
        raise TypeError(f"不支持的 dtype {dtype}，可选 fp16 / bf16 / fp32")
    return _TL_DTYPE[dtype]


@triton.jit
def _block_span(offsets_ptr, bx):
    """块 bx 的 pillar 区间 [start, end) 与 value 起点。

    ``offsets`` 是**完整的** ``pcsr_block_offsets``（带首行 [0,0]），所以
    ``offsets[bx]`` 是块 bx 的开头、``offsets[bx+1]`` 是结尾 —— 永远在界内、
    不需要 ``bx == 0`` 分支。只需 3 个值（value 区间的 end 用不到：每个 pillar
    的 value 靠 ``voff + popcount(前缀)`` 定位，再配 mask，天然不越界）。
    """
    brick_s = tl.load(offsets_ptr + bx * 2 + 0)
    value_s = tl.load(offsets_ptr + bx * 2 + 1)
    brick_e = tl.load(offsets_ptr + bx * 2 + 2)
    return brick_s, value_s, brick_e


@triton.jit
def _decode(meta_ptr, start, j, valid, i, BR: tl.constexpr,
            VOB: tl.constexpr, LOWMASK: tl.constexpr):
    """解码一个 pillar chunk，返回列号、位图展开、前缀计数和块内 value 偏移。

    * ``col``  : [BC]   该 chunk 各 pillar 的全局列号
    * ``bit``  : [BR,BC] bitmap 逐位展开（该 (行, pillar) 是否有非零）
    * ``pc``   : [BR,BC] ``popcount(bitmap 的前 i 位)`` = 组内 value 序号
    """
    m = tl.load(meta_ptr + (start.to(tl.int64) + j)[:, None] * 2 + tl.arange(0, 2)[None, :],
                mask=valid[:, None], other=0)      # 一次连续读 int2，完全合并
    col, packed = tl.split(m)
    bitmap = packed.to(tl.uint32) >> VOB
    voff = packed & LOWMASK
    bit = (bitmap[None, :] >> i) & 1
    pc = tl.cumsum(bit, axis=0) - bit              # = popcount(bitmap & ((1<<i)-1))
    return col.to(tl.int64), bit, pc, voff


# --------------------------------------------------------------------------- #
# 1) SpMM:  out = A @ dense
# --------------------------------------------------------------------------- #
@triton.jit
def spmm_kernel(
    offsets_ptr, meta_ptr, values_ptr, dense_ptr, out_ptr,
    M, N, stride_dn, stride_dk, stride_om, stride_ok,
    BR: tl.constexpr, BC: tl.constexpr, BD: tl.constexpr,
    VOB: tl.constexpr, LOWMASK: tl.constexpr,
    IN_DTYPE: tl.constexpr, OUT_DTYPE: tl.constexpr, PREC: tl.constexpr,
    WIDTH=None,
):
    bx = tl.program_id(0)
    by = tl.program_id(1)

    pillar_s, value_s, pillar_e = _block_span(offsets_ptr, bx)

    i = tl.arange(0, BR)[:, None]
    j = tl.arange(0, BC)
    jj = tl.arange(0, BD)[None, :]
    ok = by * BD + jj
    valid_k = tl.full((1, BD), True, tl.int1) if WIDTH is None else ok < WIDTH
    acc = tl.zeros([BR, BD], dtype=OUT_DTYPE)

    for k in range(0, tl.cdiv(pillar_e - pillar_s, BC)):
        start = pillar_s + k * BC
        valid = (start + j) < pillar_e

        col, bit, pc, voff = _decode(meta_ptr, start, j, valid, i, BR, VOB, LOWMASK)
        # sp_shared：只 load bitmap 置位的那些（masked gather，不访存越界）
        sp = tl.load(values_ptr + value_s + voff[None, :] + pc,
                     mask=(bit != 0) & valid[None, :], other=0).to(IN_DTYPE)
        # dense 行 gather：内维连续 -> 可向量化
        dn = tl.load(dense_ptr + col[:, None] * stride_dn + ok * stride_dk,
                     mask=valid[:, None] & valid_k, other=0).to(IN_DTYPE)
        if PREC == "":
            acc = tl.dot(sp, dn, acc, out_dtype=OUT_DTYPE)
        else:
            acc = tl.dot(sp, dn, acc, out_dtype=OUT_DTYPE, input_precision=PREC)

    # BR is the compute tile height. The PCSR row stride is the bitmap width.
    om = bx.to(tl.int64) * (32 - VOB) + i
    tl.store(out_ptr + om * stride_om + ok * stride_ok,
             acc.to(out_ptr.dtype.element_ty), mask=(om < M) & (i < 32 - VOB) & valid_k)


# --------------------------------------------------------------------------- #
# 2) SpMV:  y = A @ x       （x 是向量）
# --------------------------------------------------------------------------- #
@triton.jit
def spmv_kernel(
    offsets_ptr, meta_ptr, values_ptr, x_ptr, y_ptr, M,
    BR: tl.constexpr, BC: tl.constexpr,
    VOB: tl.constexpr, LOWMASK: tl.constexpr, ACC_DTYPE: tl.constexpr,
):
    bx = tl.program_id(0)
    pillar_s, value_s, pillar_e = _block_span(offsets_ptr, bx)

    i = tl.arange(0, BR)[:, None]
    j = tl.arange(0, BC)
    acc = tl.zeros([BR], dtype=ACC_DTYPE)

    for k in range(0, tl.cdiv(pillar_e - pillar_s, BC)):
        start = pillar_s + k * BC
        valid = (start + j) < pillar_e
        col, bit, pc, voff = _decode(meta_ptr, start, j, valid, i, BR, VOB, LOWMASK)
        sp = tl.load(values_ptr + value_s + voff[None, :] + pc,
                     mask=(bit != 0) & valid[None, :], other=0).to(ACC_DTYPE)
        xv = tl.load(x_ptr + col, mask=valid, other=0).to(ACC_DTYPE)
        acc += tl.sum(sp * xv[None, :], axis=1)      # 逐行内积后归约到 [BR]

    local_rows = tl.arange(0, BR)
    rows = bx.to(tl.int64) * (32 - VOB) + local_rows
    tl.store(y_ptr + rows, acc, mask=(local_rows < 32 - VOB) & (rows < M))


# --------------------------------------------------------------------------- #
# 3) SDDMM:  C = A ⊙ (d1 @ d2ᵀ)   （输出与 A 同稀疏模式）
# --------------------------------------------------------------------------- #
@triton.jit
def sddmm_kernel(
    offsets_ptr, meta_ptr, d1_ptr, d2_ptr, outv_ptr,
    K, stride_d1k, stride_d2k,
    BR: tl.constexpr, BC: tl.constexpr, BD: tl.constexpr,
    VOB: tl.constexpr, LOWMASK: tl.constexpr,
    IN_DTYPE: tl.constexpr, OUT_DTYPE: tl.constexpr, PREC: tl.constexpr,
    M=None, weights_ptr=None,
):
    bx = tl.program_id(0)
    pillar_s, value_s, pillar_e = _block_span(offsets_ptr, bx)

    i = tl.arange(0, BR)[:, None]
    j = tl.arange(0, BC)
    # d1 的这 BR 行（稠密，每行 K 个）
    rows = bx.to(tl.int64) * (32 - VOB) + i
    valid_rows = i < 32 - VOB
    if M is not None:
        valid_rows = valid_rows & (rows < M)
    d1_rows = d1_ptr + rows * stride_d1k + tl.arange(0, BD)[None, :]
    n_ktile = tl.cdiv(K, BD)

    for c in range(0, tl.cdiv(pillar_e - pillar_s, BC)):
        start = pillar_s + c * BC
        valid = (start + j) < pillar_e
        col, bit, pc, voff = _decode(meta_ptr, start, j, valid, i, BR, VOB, LOWMASK)

        # 沿 K 分块做 gemm：[BR, BD] @ [BD, BC] -> [BR, BC]
        # 注意这里 gemm 的 N 维是 **block 内的 pillar**（输出宽度），与 SpMM 相反
        acc = tl.zeros([BR, BC], dtype=OUT_DTYPE)
        for kt in range(0, n_ktile):
            kmask = (kt * BD + tl.arange(0, BD))[None, :] < K
            lhs = tl.load(d1_rows + kt * BD, mask=valid_rows & kmask, other=0).to(IN_DTYPE)
            rhs = tl.load(d2_ptr + col[:, None] * stride_d2k
                          + (kt * BD + tl.arange(0, BD))[None, :],
                          mask=valid[:, None] & kmask, other=0).to(IN_DTYPE)
            if PREC == "":
                acc = tl.dot(lhs, tl.trans(rhs), acc, out_dtype=OUT_DTYPE)
            else:
                acc = tl.dot(lhs, tl.trans(rhs), acc, out_dtype=OUT_DTYPE,
                             input_precision=PREC)

        # 带 mask 的 scatter：写回下标与 SpMM 读 values 的公式**完全相同**
        pos = value_s + voff[None, :] + pc
        present = (bit != 0) & valid[None, :]
        if weights_ptr is not None:
            acc = acc * tl.load(weights_ptr + pos, mask=present, other=0).to(OUT_DTYPE)
        tl.store(outv_ptr + pos, acc.to(outv_ptr.dtype.element_ty), mask=present)


# --------------------------------------------------------------------------- #
# 4) softmax / log_softmax
#    dim=1（按行）-> 一个 CTA 覆盖它的行块就够（一行完整落在它所属的行块内）
#    dim=0（按列）-> **跨行块**，单个 CTA 覆盖不了，见 ops.py
# --------------------------------------------------------------------------- #
@triton.jit
def softmax_dim1_kernel(
    offsets_ptr, meta_ptr, values_ptr, outv_ptr,
    BR: tl.constexpr, BC: tl.constexpr, VOB: tl.constexpr, LOWMASK: tl.constexpr,
    IS_LOG: tl.constexpr,
):
    """按行 softmax。一行可以跨该行块里的**很多** pillar，所以要扫 3 遍：

    ① 求每行的 max（数值稳定）② 求每行 Σexp(x-max) ③ 写回。
    （一行完整落在它所属的行块内 —— 这正 ``block_rows`` 切分保证的。）

    **零元处直接填 ``-inf``**（``other=-inf``），这样：

    * ② 里 ``exp(-inf - rmax) == 0``，所以"masked -> 0"那个 ``tl.where``
      **可以省掉** —— 实测 BC=64/w2 快 **12.8%**、BC=32/w2 快 8.4%，
      默认配置（BC=64/warps=4）上约 1~3%（那一档本来就不缺 lane 填充）；
    * 但 ① 里 ``tl.where(mask, x, -inf)`` **必须留着**：直接对
      "``other=-inf`` 的 masked load" 结果做 ``tl.max(x, axis=1)``
      会撞 Triton 的 ``TritonGPUOptimizeThreadLocality`` pass 失败
      （BC=16/32/64/128 全部必现；实测过 4 种组合，只有"省 ② 不省 ①"能编译）。
    """
    bx = tl.program_id(0)
    pillar_s, value_s, pillar_e = _block_span(offsets_ptr, bx)
    i = tl.arange(0, BR)[:, None]
    j = tl.arange(0, BC)
    n_iter = tl.cdiv(pillar_e - pillar_s, BC)
    NEG = float("-inf")

    # ① 每行的 max
    rmax = tl.full([BR], NEG, dtype=tl.float32)
    for k in range(0, n_iter):
        start = pillar_s + k * BC
        valid = (start + j) < pillar_e
        col, bit, pc, voff = _decode(meta_ptr, start, j, valid, i, BR, VOB, LOWMASK)
        mask = (bit != 0) & valid[None, :]
        x = tl.load(values_ptr + value_s + voff[None, :] + pc,
                    mask=mask, other=NEG).to(tl.float32)
        rmax = tl.maximum(rmax, tl.max(tl.where(mask, x, NEG), axis=1))

    # ② 每行的 Σexp(x - max)
    rsum = tl.zeros([BR], dtype=tl.float32)
    for k in range(0, n_iter):
        start = pillar_s + k * BC
        valid = (start + j) < pillar_e
        col, bit, pc, voff = _decode(meta_ptr, start, j, valid, i, BR, VOB, LOWMASK)
        mask = (bit != 0) & valid[None, :]
        x = tl.load(values_ptr + value_s + voff[None, :] + pc,
                    mask=mask, other=NEG).to(tl.float32)
        # 不需要 tl.where：零元处是 -inf，exp(-inf - rmax) == 0
        rsum += tl.sum(tl.exp(x - rmax[:, None]), axis=1)

    # ③ 写回（下标公式与 SpMM 读 values 的完全相同）
    for k in range(0, n_iter):
        start = pillar_s + k * BC
        valid = (start + j) < pillar_e
        col, bit, pc, voff = _decode(meta_ptr, start, j, valid, i, BR, VOB, LOWMASK)
        mask = (bit != 0) & valid[None, :]
        x = tl.load(values_ptr + value_s + voff[None, :] + pc,
                    mask=mask, other=NEG).to(tl.float32)
        if IS_LOG:
            y = tl.where(mask, (x - rmax[:, None]) - tl.log(rsum[:, None]), 0.0)
        else:
            y = tl.where(mask, tl.exp(x - rmax[:, None]) / rsum[:, None], 0.0)
        tl.store(outv_ptr + value_s + voff[None, :] + pc,
                 y.to(outv_ptr.dtype.element_ty), mask=mask)

"""Grouped PCSR16 SpMM, BF16 inputs and FP32 output at feature width 128."""

import triton
import triton.language as tl


@triton.jit
def grouped_spmm_kernel(Off, Meta, Val, Y, Z, M, NB, G: tl.constexpr, C: tl.constexpr):
    b = tl.program_id(0) * G
    first = tl.load(Off + b * 2)
    last = tl.load(Off + tl.minimum(b + G, NB) * 2)
    # Prefix ends locate the owner of each pillar, also when whole blocks are empty.
    if G > 1:
        ends = tl.load(Off + 2 * tl.minimum(b + 1 + tl.arange(0, G), NB))
    i = tl.arange(0, 16 * G)
    j = tl.arange(0, C)
    h = tl.arange(0, 128)
    acc = tl.zeros((16 * G, 128), tl.float32)
    for t in range(0, tl.cdiv(last - first, C)):
        p = first + t * C + j
        ok = p < last
        # Number of blocks already finished at this pillar. Padding never loads values.
        if G > 1:
            tag = tl.sum((p[None, :] >= ends[:, None]).to(tl.int32), axis=0)
        pair = tl.load(
            Meta + 2 * p[:, None] + tl.arange(0, 2)[None, :], mask=ok[:, None], other=0
        )
        col, packed = tl.split(pair)
        mask = packed.to(tl.uint32) >> 16
        # Decode the 16 bitmap lanes once per pillar, before expanding to G blocks.
        local = tl.arange(0, 16)
        bits = ((mask[None, :] >> local[:, None]) & 1).to(tl.int32)
        if G == 1:
            vbase = tl.load(Off + b * 2 + 1)
        else:
            vbase = tl.load(Off + (b + tag) * 2 + 1, mask=ok, other=0)
        # Within each pillar, values are packed in ascending local-row order.
        idx = (
            (vbase + (packed & 65535).to(tl.int32))[None, :]
            + tl.cumsum(bits, axis=0)
            - bits
        )
        wt = tl.load(Val + idx.to(tl.int32), mask=bits != 0, other=0.0)
        if G == 1:
            w = wt
        else:
            lanes = tl.arange(0, G)
            # Keep the weights in the matching block only. No persistent row/col arrays.
            w = tl.reshape(
                tl.where(
                    lanes[:, None, None] == tag[None, None, :], wt[None, :, :], 0.0
                ),
                (G * 16, C),
            ).to(tl.bfloat16)
        feat = tl.load(
            Y + col.to(tl.int32)[:, None] * 128 + h[None, :],
            mask=ok[:, None],
            other=0.0,
        )
        acc = tl.dot(w, feat, acc, out_dtype=tl.float32)
    row = b * 16 + i
    tl.store(Z + row[:, None] * 128 + h[None, :], acc, mask=row[:, None] < M)

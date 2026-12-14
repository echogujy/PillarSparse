"""PillarSparse Triton 五个算子的基准：vs torch / cuSPARSE。

用法::

    python benchmarks/bench_ops.py                    # Oregon-1
    python benchmarks/bench_ops.py --synthetic 8192 32
"""
import argparse
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from _util import DEFAULT_MTX, bench_stats, load_mtx, soak
from pillar_sparse.triton import PillarCSRMatrix, spmm, spmv, sddmm, softmax, log_softmax

DEV = "cuda:0"


def to_torch_csr(m, dtype=torch.float32):
    return torch.sparse_csr_tensor(
        torch.from_numpy(m.indptr.astype(np.int64)).to(DEV),
        torch.from_numpy(m.indices.astype(np.int64)).to(DEV),
        torch.from_numpy(m.data).to(DEV).to(dtype), size=m.shape)


def to_torch_coo(m, dtype=torch.float32):
    coo = m.tocoo()
    idx = torch.from_numpy(np.stack([coo.row, coo.col]).astype(np.int64)).to(DEV)
    return torch.sparse_coo_tensor(
        idx, torch.from_numpy(coo.data).to(DEV).to(dtype), m.shape).coalesce()


def make_synthetic(M, N, npr, seed=0):
    rng = np.random.default_rng(seed)
    rows = np.repeat(np.arange(M), npr)
    cols = rng.integers(0, N, size=M * npr)
    vals = rng.standard_normal(M * npr).astype(np.float32)
    o = np.lexsort((cols, rows))
    return sp.csr_matrix((vals[o], (rows[o], cols[o])), shape=(M, N))


def t_of(fn, warmup=15, repeat=60, rounds=4):
    return bench_stats(fn, warmup=warmup, repeat=repeat, rounds=rounds)["mean"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mtx", nargs="?", default=None)
    ap.add_argument("K", nargs="?", type=int, default=256)
    ap.add_argument("--synthetic", nargs=2, type=int, metavar=("M", "NPR"))
    args = ap.parse_args()

    torch.manual_seed(0)
    if args.synthetic:
        M, npr = args.synthetic
        m, tag, K = make_synthetic(M, M, npr), f"synth {M}² npr={npr}", 256
    else:
        m, path = load_mtx(args.mtx or DEFAULT_MTX)
        tag, K = Path(path).name, args.K
    M, N = m.shape

    pcsr, t_conv = PillarCSRMatrix.from_scipy(m, block_rows=16, device=DEV)
    print(f"\n[{tag}]  M={M} N={N} nnz={m.nnz} K={K}")
    print(f"  CPU 编码: {t_conv:.2f} ms    pillars="
          f"{pcsr.pcsr_pillar_metadata.shape[0]}")

    # ---------------- SpMM ----------------
    B16 = torch.randn(N, K, device=DEV, dtype=torch.float16)
    B32 = torch.randn(N, K, device=DEV, dtype=torch.float32)
    rows = []

    # ⚠️ 参照张量必须**建在计时循环外** —— 把 to_torch_csr() 写进计时的 lambda
    # 会把"建 CSR + H2D"算进去，cuSPARSE 基线虚高好几倍（这是老坑，第一版又犯了一次）。
    csr16 = to_torch_csr(m, torch.float16)
    csr32 = to_torch_csr(m)
    for name, fn in [
        ("PillarSparse Triton fp16", lambda: spmm(pcsr, B16, block_cols=32, block_dim=128, out_dtype=torch.float16)),
        ("PillarSparse Triton fp32", lambda: spmm(pcsr, B32, block_cols=32, block_dim=128)),
        ("torch CSR fp16", lambda: torch.sparse.mm(csr16, B16)),
        ("torch CSR fp32", lambda: torch.sparse.mm(csr32, B32)),
    ]:
        soak(fn, 1.0)
        rows.append((name, t_of(fn)))

    print(f"\n  SpMM  (C = A @ D, K={K})")
    for name, t in rows:
        print(f"    {name:24} {t:.4f} ms")

    # ---------------- SpMV ----------------
    x = torch.randn(N, device=DEV)
    fn = lambda: spmv(pcsr, x)                                       # noqa: E731
    soak(fn, 1.0)
    t_spmv = t_of(fn)
    fn2 = lambda: torch.sparse.mm(csr32, x.unsqueeze(1))               # noqa: E731
    soak(fn2, 1.0)
    t_cs = t_of(fn2)
    print(f"\n  SpMV  (y = A @ x)")
    print(f"    {'PillarSparse Triton':24} {t_spmv:.4f} ms")
    print(f"    {'torch CSR':24} {t_cs:.4f} ms   -> {t_spmv / t_cs:.2f}x")

    # ---------------- SDDMM ----------------
    d1 = torch.randn(M, K, device=DEV)
    d2 = torch.randn(N, K, device=DEV)
    fn = lambda: sddmm(pcsr, d1, d2, block_cols=32, block_dim=64)     # noqa: E731
    soak(fn, 1.0)
    t_sd = t_of(fn)
    mat2 = d2.t().contiguous()
    fn3 = lambda: torch.sparse.sampled_addmm(csr32, d1, mat2, beta=0.0)  # noqa: E731
    soak(fn3, 1.0)
    t_th = t_of(fn3)
    print(f"\n  SDDMM (sampled dot products, fp32)")
    print(f"    {'PillarSparse Triton':24} {t_sd:.4f} ms")
    print(f"    {'torch sampled_addmm':24} {t_th:.4f} ms   -> {t_sd / t_th:.2f}x")
    d1_half, d2_half = d1.half(), d2.half()
    fn4 = lambda: sddmm(pcsr, d1_half, d2_half, block_cols=32, block_dim=64)
    soak(fn4, 1.0)
    print(f"    {'PillarSparse Triton fp16':24} {t_of(fn4):.4f} ms   "
          f"(torch 不支持 fp16)")

    # ---------------- softmax ----------------
    print(f"\n  softmax / log_softmax")
    coo = to_torch_coo(m)                    # 同样：建在计时循环外
    for dim in (0, 1):
        for log, name in ((False, "softmax"), (True, "log_softmax")):
            mine = lambda log=log, dim=dim: (                       # noqa: E731
                log_softmax(pcsr, dim=dim) if log else softmax(pcsr, dim=dim))
            soak(mine, 1.0)
            tm = t_of(mine)
            fn_t = (lambda log=log, dim=dim: torch.sparse.log_softmax(
                coo, dim) if log else torch.sparse.softmax(coo, dim))
            soak(fn_t, 1.0)
            tt = t_of(fn_t)
            print(f"    dim={dim} {name:12} PillarSparse Triton {tm:.4f} ms | "
                  f"torch(COO) {tt:.4f} ms  -> {tm / tt:.2f}x")


if __name__ == "__main__":
    main()

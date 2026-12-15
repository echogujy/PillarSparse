"""Check and time the two PillarSparse forward operators on one Matrix Market matrix."""
import argparse
import time
from functools import partial
from itertools import product

import numpy as np
import torch
import triton

from _util import DEFAULT_MTX, bench_stats, load_mtx
from pillar_sparse.triton import PillarCSRMatrix, sddmm, spmm


def scaled_error(actual, expected):
    # Cancellations on real weighted inputs can make a single element's relative
    # error uninformative. Also report the largest error relative to the output scale.
    scale = expected.abs().max().item() if expected.numel() else 0.
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6 * max(scale, 1.))
    error = (actual - expected).abs().max().item() if actual.numel() else 0.
    return error / max(scale, 1e-30)


def compare(name, pillar_op, torch_op, order=None):
    expected = torch_op()
    if order is not None:
        expected = expected[order]
    actual = pillar_op()
    error = scaled_error(actual, expected)
    pillar_ms, torch_ms = (bench_stats(op, soak_seconds=1., repeat=60)["median"]
                           for op in (pillar_op, torch_op))
    print(f"{name:16} {pillar_ms:10.4f} {torch_ms:10.4f} {torch_ms/pillar_ms:9.2f}x"
          f" {error:11.2e}")


def sweep_tiles(a, pillar_op, expected, configs):
    lengths = np.diff(a.pcsr_block_offsets[:, 0].cpu().numpy().astype(np.int64))
    if lengths.size:
        p50, p95 = np.percentile(lengths, [50, 95])
        print(f"pillars/block: median={p50:g} p95={p95:g} max={lengths.max()}")
    print("block_cols block_dim num_warps pillar_slots median(ms) min(ms) scaled_error")
    for cols, dim, warps in configs:
        op = partial(pillar_op, block_cols=cols, block_dim=dim, num_warps=warps)
        error = scaled_error(op(), expected)
        slots = ((lengths + cols - 1) // cols).sum() * cols
        stats = bench_stats(op, soak_seconds=1., repeat=60)
        print(f"{cols:10} {dim:9} {warps:9} {slots:12} {stats['median']:10.4f}"
              f" {stats['min']:7.4f} {error:12.2e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mtx", nargs="?", default=DEFAULT_MTX)
    ap.add_argument("--features", type=int, default=256)
    ap.add_argument("--block-rows", type=int, default=8)
    tuning = ap.add_mutually_exclusive_group()
    tuning.add_argument("--sweep-spmm", action="store_true",
                        help="check and time 18 SpMM tile and warp configurations")
    tuning.add_argument("--spmm-config", action="append", nargs=3, type=int,
                        metavar=("BLOCK_COLS", "BLOCK_DIM", "NUM_WARPS"),
                        help="check and time a SpMM configuration (repeatable, in order)")
    tuning.add_argument("--sddmm-config", action="append", nargs=3, type=int,
                        metavar=("BLOCK_COLS", "BLOCK_DIM", "NUM_WARPS"),
                        help="check and time a weighted SDDMM configuration (repeatable, in order)")
    args = ap.parse_args()
    m, path = load_mtx(args.mtx)
    m.sum_duplicates()
    m.sort_indices()
    csr = torch.sparse_csr_tensor(m.indptr, m.indices, m.data, size=m.shape, device="cuda")
    torch.manual_seed(0)
    x = torch.randn(m.shape[0], args.features, device="cuda")
    y = torch.randn(m.shape[1], args.features, device="cuda")
    yt = y.t().contiguous()

    # Warm the encoder once. Report synchronized conversion apart from steady-state ops.
    PillarCSRMatrix.from_torch_sparse(csr, block_rows=args.block_rows)
    torch.cuda.synchronize()
    start = time.perf_counter()
    a, _ = PillarCSRMatrix.from_torch_sparse(csr, block_rows=args.block_rows)
    torch.cuda.synchronize()
    convert_ms = (time.perf_counter() - start) * 1000
    coo = m.tocoo()
    order = torch.from_numpy(np.lexsort((coo.row, coo.col, coo.row // args.block_rows))).cuda()

    target = triton.runtime.driver.active.get_current_target()
    print(f"{torch.cuda.get_device_name()} {target.backend}/{target.arch}  torch={torch.__version__}"
          f" triton={triton.__version__}")
    print(f"{path}  shape={m.shape} nnz={m.nnz} K={args.features} fp32"
          f" block_rows={a.block_rows} pillars={len(a.pcsr_pillar_metadata)}"
          f" CSR->PCSR={convert_ms:.2f} ms")
    print("operator           PCSR(ms)  torch(ms) torch/PCSR  scaled_error")
    compare("SpMM", lambda: spmm(a, y), lambda: torch.sparse.mm(csr, y))
    weighted_sddmm = partial(sddmm, a, x, y, weighted=True)

    def torch_weighted_sddmm():
        return torch.sparse.sampled_addmm(csr, x, yt, beta=0).values() * csr.values()

    compare("weighted SDDMM", weighted_sddmm, torch_weighted_sddmm, order)
    if args.sweep_spmm or args.spmm_config:
        configs = args.spmm_config or product((16, 32, 64), (32, 64, 128), (4, 8))
        sweep_tiles(a, partial(spmm, a, y), torch.sparse.mm(csr, y), configs)
    if args.sddmm_config:
        sweep_tiles(a, weighted_sddmm, torch_weighted_sddmm()[order], args.sddmm_config)


if __name__ == "__main__":
    main()

"""Check and time the two PillarSparse forward operators on one Matrix Market matrix."""
import argparse
import time

import numpy as np
import torch
import triton

from _util import DEFAULT_MTX, bench_stats, load_mtx
from pillar_sparse.triton import PillarCSRMatrix, sddmm, spmm


def compare(name, pillar_op, torch_op, order=None):
    expected = torch_op()
    if order is not None:
        expected = expected[order]
    actual = pillar_op()
    # Cancellations on real weighted inputs can make a single element's relative
    # error uninformative. Also report the largest error relative to the output scale.
    scale = expected.abs().max().item() if expected.numel() else 0.
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6 * max(scale, 1.))
    error = (actual - expected).abs().max().item() if actual.numel() else 0.
    pillar_ms, torch_ms = (bench_stats(op, soak_seconds=1., repeat=60)["median"]
                           for op in (pillar_op, torch_op))
    print(f"{name:16} {pillar_ms:10.4f} {torch_ms:10.4f} {torch_ms/pillar_ms:9.2f}x"
          f" {error/max(scale, 1e-30):11.2e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mtx", nargs="?", default=DEFAULT_MTX)
    ap.add_argument("--features", type=int, default=256)
    ap.add_argument("--block-rows", type=int, default=8)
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
    print("operator           PCSR(ms)  torch(ms) torch/PCSR  max_rel_err")
    compare("SpMM", lambda: spmm(a, y), lambda: torch.sparse.mm(csr, y))
    compare("weighted SDDMM", lambda: sddmm(a, x, y, weighted=True),
            lambda: torch.sparse.sampled_addmm(csr, x, yt, beta=0).values() * csr.values(), order)


if __name__ == "__main__":
    main()

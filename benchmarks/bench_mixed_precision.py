"""Cross-check PillarSparse mixed precision with a CPU FP64 oracle.

Run from the repository root with PYTHONPATH=. and one GPU visible.
Modes describe dense input and PCSR value storage, respectively. SpMM rounds
weights to the dot dtype. Weighted SDDMM applies stored weights after the dot.
"""
import argparse
import csv
import hashlib
import json
import math
import random
from functools import partial
from pathlib import Path
from statistics import median

import numpy as np
import torch
import triton
from scipy.io import mmread

from pillar_sparse.triton import PillarCSRMatrix, sddmm, spmm

F32, BF16, F16 = torch.float32, torch.bfloat16, torch.float16
MODES = {"fp32": (F32, F32), "bf16_w32": (BF16, F32),
         "bf16": (BF16, BF16), "fp16": (F16, F16)}


def quantize(a, dtype):
    return torch.from_numpy(a).to(dtype).float().numpy()


def errors(actual, expected):
    delta = actual - expected
    scale = max(float(np.abs(expected).max()), 1e-30)
    return float(np.abs(delta).max()) / scale, float(
        np.linalg.norm(delta.ravel()) / max(np.linalg.norm(expected.ravel()), 1e-30))


def sampled_dot(coo, x, y):
    # Bound peak host memory even for large feature widths.
    out = np.empty(coo.nnz, dtype=np.float64)
    for first in range(0, coo.nnz, 4096):
        sl = slice(first, first + 4096)
        out[sl] = np.einsum("ij,ij->i", x[coo.row[sl]], y[coo.col[sl]],
                            dtype=np.float64)
    return out


def encode(m, rows):
    csr = torch.sparse_csr_tensor(m.indptr, m.indices, m.data, size=m.shape, device="cuda")
    a, _ = PillarCSRMatrix.from_torch_sparse(csr, block_rows=rows, backend="triton")
    host, _ = PillarCSRMatrix.from_scipy(m, block_rows=rows)
    for name in ("pcsr_block_offsets", "pcsr_pillar_metadata", "pcsr_values"):
        if not torch.equal(getattr(a, name).cpu(), getattr(host, name)):
            raise ValueError(f"GPU encoder mismatch: {name}")
    return a


def with_storage(a, dtype):
    return PillarCSRMatrix(shape=a.shape, nnz=a.nnz, block_rows=a.block_rows,
                           pcsr_block_offsets=a.pcsr_block_offsets,
                           pcsr_pillar_metadata=a.pcsr_pillar_metadata,
                           pcsr_values=a.pcsr_values.to(dtype))


def measure(cases, args):
    if not args.repeat:
        return
    rng = random.Random(args.seed)
    for row, fn, snapshot in cases:
        for _ in range(args.warmup):
            fn()
    torch.cuda.synchronize()
    # Shuffle the paired variants within each round to reduce clock-order bias.
    for _ in range(args.rounds):
        rng.shuffle(cases)
        for row, fn, snapshot in cases:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(args.repeat):
                fn()
            end.record()
            try:
                end.synchronize()
            except RuntimeError:
                print("Synchronization failed", row, flush=True)
                raise
            ms = start.elapsed_time(end) / args.repeat
            if not (ms > 0 and math.isfinite(ms)):
                raise RuntimeError(f"Bad event time {ms}")
            row["samples_ms"].append(ms)
    for row, fn, snapshot in cases:
        # Catch intermittent errors even when the initial launch was correct.
        if not np.array_equal(fn.keywords["out"].cpu().numpy(), snapshot):
            raise AssertionError(f"Result changed after timing: {row}")
        t = row["samples_ms"]
        row.update(median_ms=median(t), min_ms=min(t), max_ms=max(t),
                   logical_GBps=row["logical_bytes"] / median(t) / 1e6)


def run_matrix(path, args, emit):
    m = mmread(path).tocsr().astype(np.float32)
    m.sum_duplicates()
    m.sort_indices()
    if not m.nnz or not np.isfinite(m.data).all():
        raise ValueError("Expected a nonempty matrix with finite values")
    coo = m.tocoo()
    fp64 = m.astype(np.float64)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    print(path, m.shape, m.nnz, "sha256", sha, flush=True)
    encoded = {r: encode(m, r) for r in args.rows}
    order = {r: np.lexsort((coo.row, coo.col, coo.row // r)) for r in args.rows}
    for width in args.widths:
        rng = np.random.default_rng(args.seed)
        x = rng.standard_normal((m.shape[0], width), dtype=np.float32)
        y = rng.standard_normal((m.shape[1], width), dtype=np.float32)
        ref32 = {"spmm": fp64 @ y, "wsddmm": sampled_dot(coo, x, y) * m.data}
        cases, records = [], []
        for mode in args.modes:
            dt, wt = MODES[mode]
            aq = quantize(m.data, dt)
            wq = quantize(m.data, wt)
            xq, yq = quantize(x, dt), quantize(y, dt)
            dot = sampled_dot(coo, xq, yq)
            tx, ty = (torch.from_numpy(z).to(device="cuda", dtype=dt) for z in (xq, yq))
            qmat = fp64.copy()
            qmat.data = aq.astype(np.float64)
            for r, base in encoded.items():
                a = with_storage(base, wt)
                common = dict(accum_dtype=F32, out_dtype=F32, precision="ieee" if dt == F32 else None,
                              block_cols=32)
                for op in ("spmm", "wsddmm"):
                    common["num_warps"] = 4 if op == "spmm" else args.sddmm_warps
                    row = dict(matrix=path.stem, sha256=sha, nnz=m.nnz, width=width, rows=r,
                               mode=mode, op=op, warps=common["num_warps"], pillars=len(a.pcsr_pillar_metadata),
                               samples_ms=[], status="pending")
                    records.append(row)
                    weights = aq if op == "spmm" else wq
                    bad = int((~np.isfinite(weights)).sum())
                    if bad:
                        row.update(status="input_overflow", nonfinite_weights=bad)
                        continue
                    # Logical bytes count each input and output once, not HBM traffic.
                    size = sum(v.numel() * v.element_size() for v in
                               (a.pcsr_values, a.pcsr_pillar_metadata, a.pcsr_block_offsets))
                    size += ty.numel() * ty.element_size()
                    if op == "spmm":
                        size += 4 * m.shape[0] * width
                        expected, original = qmat @ yq, ref32[op]
                        out = torch.empty((m.shape[0], width), device="cuda", dtype=F32)
                        fn = partial(spmm, a, ty, block_dim=128, out=out, **common)
                    else:
                        size += tx.numel() * tx.element_size() + 4 * m.nnz
                        expected, original = (dot * wq)[order[r]], ref32[op][order[r]]
                        out = torch.empty(m.nnz, device="cuda", dtype=F32)
                        fn = partial(sddmm, a, tx, ty, weighted=True, block_dim=64, out=out, **common)
                    out.fill_(float("nan"))
                    got = fn()
                    assert got.dtype == F32 and got.is_cuda
                    v = got.cpu().numpy().astype(np.float64)
                    kernel, l2 = errors(v, expected)
                    total, total_l2 = errors(v, original)
                    quant, _ = errors(expected, original)
                    row.update(logical_bytes=size, kernel_max=kernel, kernel_l2=l2,
                               total_max=total, total_l2=total_l2, rounding_max=quant)
                    if not np.isfinite(v).all() or kernel > 1e-5 or l2 > 1e-5:
                        row["status"] = "failed"
                        print("FAIL", row, flush=True)
                        continue
                    row["status"] = "pass"
                    cases.append((row, fn, v))
        measure(cases, args)
        for row in records:
            emit(row)
        print(path.stem, width, len(cases), "passed of", len(records), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("matrices", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--modes", choices=list(MODES), nargs="+", default=list(MODES))
    p.add_argument("--rows", type=int, nargs="+", default=[8, 16])
    p.add_argument("--widths", type=int, nargs="+", default=[64, 128, 256, 512])
    p.add_argument("--sddmm-warps", type=int, choices=[1, 2, 4, 8], default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--repeat", type=int, default=20, help="0 for correctness only")
    args = p.parse_args()
    if len(set(args.modes)) != len(args.modes):
        p.error("Duplicate modes")
    if min(*args.rows, *args.widths, args.rounds) < 1 or min(args.repeat, args.warmup) < 0:
        p.error("Invalid benchmark sizes")
    if torch.cuda.device_count() != 1:
        p.error("Select exactly one GPU")
    print(torch.cuda.get_device_name(0), torch.__version__, triton.__version__,
          triton.runtime.driver.active.get_current_target(), vars(args), flush=True)
    fields = ("matrix sha256 nnz width rows mode op warps pillars status nonfinite_weights "
              "kernel_max kernel_l2 total_max total_l2 rounding_max logical_bytes "
              "median_ms min_ms max_ms logical_GBps samples_ms").split()
    failures = []
    with args.out.open("x", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()

        def emit(row):
            writer.writerow(dict(row, samples_ms=json.dumps(row["samples_ms"])))
            f.flush()
            if row["status"] == "failed" or (row["status"] != "pass" and row["mode"] != "fp16"):
                failures.append(row)

        for path in args.matrices:
            run_matrix(path, args, emit)
    print("peak torch MiB", torch.cuda.max_memory_allocated() / 2**20)
    if failures:
        raise SystemExit(f"{len(failures)} unexpected failures")


if __name__ == "__main__":
    main()

"""Independent single-invocation SpMM timing with host synchronization."""

import csv
import os
import random
import time
from pathlib import Path
from statistics import median

import numpy as np
import torch
from bench_mixed_precision import BF16, F32, PillarCSRMatrix, spmm, with_storage
from native import Native
from scipy.sparse import load_npz

root = Path(os.environ["DATA"])
sync = torch.cuda.synchronize


@torch.inference_mode()
def check(info, writer):
    m = load_npz(root / info["csr"])
    n = m.shape[0]
    assert m.shape == (n, n) and m.nnz == int(info["nnz"])
    rng = np.random.default_rng(43)
    y = torch.from_numpy(rng.standard_normal((n, 128), dtype=np.float32)).to(BF16)
    ref = m.astype(np.float64) @ y.float().numpy()
    y = y.cuda()
    rp, ci, v = [
        torch.as_tensor(t, device="cuda") for t in (m.indptr, m.indices, m.data)
    ]
    csr = torch.sparse_csr_tensor(rp, ci, v, size=m.shape, device="cuda")
    a = with_storage(
        PillarCSRMatrix.from_torch_sparse(csr, block_rows=16, backend="triton")[0], BF16
    )
    b = v.bfloat16()
    sparse = torch.sparse_csr_tensor(rp, ci, b, size=m.shape, device="cuda")
    out1, out2 = [torch.zeros_like(y, dtype=F32) for _ in range(2)]
    y32 = y.float()
    calls = {
        "pillar16": lambda: spmm(
            a,
            y,
            block_cols=32,
            block_dim=128,
            num_warps=4,
            out=out1,
            accum_dtype=F32,
            out_dtype=F32,
        ),
        "torch_mm": lambda: torch.mm(sparse, y, out=out2),
        "mc_default": Native(rp, ci, b, y, y, "spmm", F32),
        "mc_col": Native(rp, ci, b, y, y, "spmm", F32, layout=1),
        "mc_bt": Native(rp, ci, b, y, y, "spmm", F32, layout=2),
        "mc_fp32": Native(rp, ci, v, y32, y32, "spmm", F32),
    }
    rng = random.Random(43)
    samples = {k: [] for k in calls}
    wall = {k: [] for k in calls}
    final = {}
    ev1, ev2 = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for fn in calls.values():
        fn()
    sync()
    for _ in range(5):
        seq = list(calls)
        rng.shuffle(seq)
        for key in seq:
            sync()
            t = time.perf_counter_ns()
            ev1.record()
            out = calls[key]()
            ev2.record()
            sync()
            wall[key].append((time.perf_counter_ns() - t) / 1e6)
            samples[key].append(ev1.elapsed_time(ev2))
            final[key] = out
    for k, z in final.items():
        actual = z.cpu().numpy()
        diff = np.max(np.abs(actual - ref)) / np.max(np.abs(ref))
        assert np.isfinite(diff) and diff <= 1e-5, (info["name"], k, diff)
        writer.writerow(
            [
                info["name"],
                k,
                median(samples[k]),
                median(wall[k]),
                diff,
                samples[k],
                wall[k],
            ]
        )
        print(
            info["name"],
            k,
            round(median(samples[k]), 4),
            round(median(wall[k]), 4),
            diff,
        )
    for fn in calls.values():
        if isinstance(fn, Native):
            fn.close()


assert torch.cuda.device_count() == 1
with open(root / "manifest.csv") as f:
    graphs = [r for r in csv.DictReader(f) if r["group"] in ("I", "II")]
with Path("single.csv").open("x", newline="") as out:
    writer = csv.writer(out)
    writer.writerow(
        "matrix backend event_ms wall_ms max_normalized events wall".split()
    )
    for graph in graphs:
        torch.cuda.empty_cache()
        check(graph, writer)
        out.flush()

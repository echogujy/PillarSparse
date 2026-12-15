"""From the PillarSparse root with the benchmarks directory on PYTHONPATH."""

import argparse
import csv
import hashlib
import math
import os
import random
import time
from functools import partial
from pathlib import Path
from statistics import median

import numpy as np
import torch
import triton
from bench_mixed_precision import (
    BF16,
    F32,
    PillarCSRMatrix,
    quantize,
    sampled_dot,
    sddmm,
    spmm,
    with_storage,
)
from native import Native
from scipy.sparse import load_npz

sync = torch.cuda.synchronize


def timed_setup(f):
    sync()
    t = time.perf_counter()
    v = f()
    sync()
    return v, (time.perf_counter() - t) * 1000


def case(m, name, width, encoded, cfg, write):
    coo = m.tocoo()
    rng = np.random.default_rng(42)
    xq, yq = [
        quantize(rng.standard_normal((dim, width), dtype=np.float32), BF16)
        for dim in m.shape
    ]
    aq = quantize(m.data, BF16)
    mat = m.astype(np.float64)
    mat.data = aq.astype(np.float64)
    print("reference", name, flush=True)
    dots = sampled_dot(coo, xq, yq)
    refs = dict(spmm=mat @ yq, sddmm=dots)
    tx, ty, v = [
        torch.from_numpy(t).to(device="cuda", dtype=BF16) for t in (xq, yq, aq)
    ]
    rp, ci = [
        torch.as_tensor(t, dtype=torch.int32, device="cuda")
        for t in (m.indptr, m.indices)
    ]
    rows, cols = [
        torch.as_tensor(t, dtype=torch.long, device="cuda") for t in (coo.row, coo.col)
    ]
    csr = torch.sparse_csr_tensor(rp, ci, v, size=m.shape, device="cuda")
    order = {r: np.lexsort((coo.row, coo.col, coo.row // r)) for r in encoded}
    records, jobs, plans = [], [], []
    print("validating", name, flush=True)

    def register(op, label, fn, *, od=F32, rows=0, setup=None, workspace=None):
        row = dict(
            matrix=name,
            nnz=m.nnz,
            K=width,
            op=op,
            backend=label,
            out=str(od).split(".")[-1],
            setup_ms=setup,
            workspace=workspace,
            status="pending",
            samples_us=[],
        )
        records.append(row)
        ref = refs[op]
        if rows and op != "spmm":
            ref = ref[order[rows]]

        def validate(out):
            assert out.dtype == od and out.is_cuda and tuple(out.shape) == ref.shape
            a = out.cpu().float().numpy().reshape(-1)
            b = ref.reshape(-1)
            if not np.isfinite(a).all():
                row.update(detail="non-finite output")
                return False
            err = sig = absmax = scale = 0.0
            for i in range(0, len(a), 2**20):
                sl = slice(i, i + 2**20)
                diff = a[sl] - b[sl]
                err += float(diff @ diff)
                sig += float(b[sl] @ b[sl])
                absmax = max(absmax, float(np.abs(diff).max()))
                scale = max(scale, float(np.abs(b[sl]).max()))
            mx, l2 = absmax / max(scale, 1e-30), math.sqrt(err / max(sig, 1e-60))
            row.update(max_normalized=mx, rel_l2=l2, max_abs=absmax)
            return max(mx, l2) <= 1e-5

        try:
            got = fn()
        except RuntimeError as e:
            if "not implemented" not in str(e) and "Expected mat1" not in str(e):
                raise
            row.update(status="rejected", detail=str(e).splitlines()[0][:200])
            return
        if not validate(got):
            row.update(status="incorrect")
            return
        row.update(status="pass")
        jobs.append((row, fn, validate))
        print("ok", op, label, round(row["rel_l2"], 10), flush=True)

    def native(op, label, inputs, alg=0, with_copy=False, layout=0):
        obj, setup = timed_setup(
            lambda: Native(rp, ci, *inputs, op, F32, alg=alg, layout=layout)
        )
        plans.append(obj)

        def call():
            if with_copy:
                inputs[1].copy_(tx)
                inputs[2].copy_(ty)
            return obj()

        register(op, label, call, setup=setup, workspace=obj.size)

    for alg, label in zip((0, 4, 6, 12), ("default", "csr1", "csr2", "csr3")):
        native("spmm", "mc_" + label, (v, tx, ty), alg=alg)
    native("spmm", "mc_col", (v, tx, ty), layout=1)
    native("spmm", "mc_bt", (v, tx, ty), layout=2)
    dense = torch.zeros_like(tx, dtype=F32)
    register("spmm", "torch_mm", lambda: torch.mm(csr, ty, out=dense))
    native("sddmm", "mc_default", (v, tx, ty))
    mask = torch.sparse_csr_tensor(rp, ci, v.float(), size=m.shape, device="cuda")
    for mask_tensor, od in [(mask, F32)]:
        register(
            "sddmm",
            "torch_sampled",
            lambda a=mask_tensor: torch.sparse.sampled_addmm(
                a, tx, ty.T, beta=0
            ).values(),
            od=od,
        )
    # Control: identical BF16-rounded operands, presented to mcSPARSE as FP32.
    native("sddmm", "mc_fp32", (v.float(), tx.float(), ty.float()))
    native("sddmm", "mc_cast_fp32", (v.float(), tx.float(), ty.float()), with_copy=True)

    def edges():
        return torch.bmm(
            torch.index_select(tx, 0, rows).unsqueeze(1),
            torch.index_select(ty, 0, cols).unsqueeze(2),
            out_dtype=F32,
        ).view(-1)

    register("sddmm", "torch_gather_bmm", edges)

    def gather_sum():
        a = torch.index_select(tx, 0, rows).float()
        b = torch.index_select(ty, 0, cols).float()
        return (a * b).sum(dim=1)

    register("sddmm", "torch_gather_sum", gather_sum)
    for r, (a, setup) in encoded.items():
        for op in refs:
            sp = op == "spmm"
            out = torch.full(refs[op].shape, float("nan"), dtype=F32, device="cuda")
            common = dict(accum_dtype=F32, out_dtype=F32, out=out, block_cols=32)
            fn = (
                partial(spmm, a, ty, block_dim=128, num_warps=4, **common)
                if sp
                else partial(
                    sddmm,
                    a,
                    tx,
                    ty,
                    weighted=op == "wsddmm",
                    block_dim=64,
                    num_warps=1,
                    **common,
                )
            )
            register(op, "pillar" + str(r), fn, rows=r, setup=setup)
    for row, fn, check in jobs:
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        fn()
        start.record()
        fn()
        end.record()
        end.synchronize()
        row["repeat"] = max(
            1, min(cfg.repeat, math.ceil(12 / max(0.01, start.elapsed_time(end))))
        )
    sync()
    rng = random.Random(42)
    print(
        "timing",
        name,
        "peak MiB",
        int(torch.cuda.max_memory_allocated() / 2**20),
        flush=True,
    )
    for rd in range(cfg.rounds):
        rng.shuffle(jobs)
        for row, fn, check in jobs:
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            for _ in range(row["repeat"]):
                got = fn()
            end.record()
            end.synchronize()
            us = start.elapsed_time(end) * 1000 / row["repeat"]
            assert us > 0 and np.isfinite(us)
            row["samples_us"].append(us)
            if rd == cfg.rounds - 1:
                row["_last"] = got
        print("round", rd + 1, flush=True)
    for row, fn, check in jobs:
        if not check(row.pop("_last")):
            row.update(status="incorrect_after_timing")
        else:
            row["us"] = median(row["samples_us"])
    sync()
    for p in plans:
        p.close()
    for row in records:
        write(row)
    print(
        name,
        width,
        "passed",
        sum(t["status"] == "pass" for t in records),
        "/",
        len(records),
        [
            (t["backend"], t["op"], t["status"])
            for t in records
            if t["status"] != "pass"
        ],
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", nargs="+", type=int, default=[128])
    parser.add_argument("--repeat", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("paths", type=Path, nargs="+")
    cfg = parser.parse_args()
    if min(cfg.rounds, cfg.repeat, *cfg.widths) < 1:
        parser.error("Use positive widths, repeat and rounds")
    assert torch.cuda.device_count() == 1
    print(
        torch.__version__,
        torch.cuda.get_device_name(),
        torch.version.maca,
        triton.__version__,
        cfg,
    )
    fields = "matrix nnz K op backend out status repeat max_normalized rel_l2 max_abs us samples_us setup_ms workspace detail"
    with (Path(os.environ["DATA"]) / "manifest.csv").open() as f:
        meta = {r["name"]: r for r in csv.DictReader(f)}
    with cfg.csv.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields.split())
        w.writeheader()
        for path in cfg.paths:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            info = meta[path.stem]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256_csr"]
            m = load_npz(path)
            assert m.nnz == int(info["nnz"]) and m.shape == (int(info["n"]),) * 2
            assert m.has_canonical_format and np.all(m.data == 1)
            print(path, m.shape, m.nnz, info["sha256_csr"])
            csr = torch.sparse_csr_tensor(
                m.indptr, m.indices, m.data, size=m.shape, device="cuda"
            )
            encoded = {}
            for r in (8, 16):

                def pack():
                    z, _ = PillarCSRMatrix.from_torch_sparse(
                        csr, block_rows=r, backend="triton"
                    )
                    return with_storage(z, BF16)

                a = pack()
                assert len(a.pcsr_pillar_metadata) == int(info["pillars" + str(r)])
                encoded[r] = (a, median(timed_setup(pack)[1] for _ in range(5)))
            for k in cfg.widths:
                case(m, path.stem, k, encoded, cfg, w.writerow)
                f.flush()
                print(
                    "complete",
                    path.stem,
                    "peak MiB",
                    int(torch.cuda.max_memory_allocated() / 2**20),
                    flush=True,
                )


if __name__ == "__main__":
    main()

"""Compare grouped SpMM with the general kernel on the DAC graph set."""

import argparse
import csv
import hashlib
import importlib
import json
import random
import statistics
import time
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz
import torch
import triton
from pillar_sparse.triton import PillarCSRMatrix, csr_to_pcsr, spmm
from pillar_sparse.triton.configs import spmm_config


def check(out, ref):
    # Bound the temporary host memory even on large graphs.
    result = out.cpu().numpy()
    peak = norm = sq = scale = 0.0
    for i in range(0, len(result), 8192):
        r = ref[i : i + 8192]
        diff = result[i : i + len(r)] - r
        if not np.isfinite(diff).all():
            raise ValueError("nonfinite output")
        peak = max(peak, float(np.abs(diff).max()))
        scale = max(scale, float(np.abs(r).max()))
        sq += float(np.sum(diff**2))
        norm += float(np.sum(r**2))
    err = [peak / max(scale, 1e-25), (sq / max(norm, 1e-50)) ** 0.5]
    if max(err) > 1.0e-5:
        raise ValueError(f"error {err}")
    return err


@torch.no_grad()
def run(opts, row, mod, log):
    path = opts.data / row["csr"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256_csr"]:
        raise ValueError(path)
    a = load_npz(path)
    print("start", row["name"], a.shape, a.nnz, flush=True)
    dev = opts.device
    rp, ci, v = [torch.from_numpy(t).to(dev) for t in (a.indptr, a.indices, a.data)]
    off, meta, val, _ = csr_to_pcsr(
        rp, ci, v, *a.shape, block_rows=16, device=rp.device
    )
    assert len(meta) == int(row["pillars16"]) and len(val) == a.nnz
    pc = PillarCSRMatrix(
        shape=a.shape,
        nnz=a.nnz,
        block_rows=16,
        pcsr_block_offsets=off,
        pcsr_pillar_metadata=meta,
        pcsr_values=val.bfloat16(),
    )
    rng = np.random.default_rng(42)
    host = torch.from_numpy(
        rng.standard_normal((a.shape[1], 128), dtype=np.float32)
    ).bfloat16()
    ref = a.astype("d") @ host.float().numpy()
    x = host.to(dev)
    out = torch.empty((a.shape[0], 128), device=dev, dtype=torch.float32)
    configs = {"legacy": dict(group_size=0), "auto": {}}
    for g in () if opts.defaults_only else (1, 2, 4, 8):
        for c in (32, 64, 128, 256):
            configs[f"g{g}c{c}"] = dict(group_size=g, block_cols=c)
    records = {}

    def call(key):
        return spmm(pc, x, out=out, **configs[key])

    for key, kw in configs.items():
        cfg = spmm_config(
            pc,
            x,
            out,
            torch.float32,
            kw.get("group_size"),
            kw.get("block_cols"),
            128,
            None,
        )
        rec = dict(
            graph=row["name"], device=mod.get_device_name(0), variant=key, config=cfg
        )
        try:
            out.fill_(float("nan"))
            err = check(call(key), ref)
            call(key)
            mod.synchronize()
        except Exception as exc:
            if key in ("legacy", "auto") or type(exc).__name__ != "OutOfResources":
                raise
            mod.synchronize()
            rec.update(error=type(exc).__name__ + ": " + str(exc)[-240:])
            print("failed", key, rec["error"], flush=True)
            print(json.dumps(rec), file=log, flush=True)
            continue
        records[key] = dict(**rec, max_norm=err[0], rel_l2=err[1], samples_ms=[])
        print("pass", key, cfg, err, flush=True)
    keys = list(records)
    shuffle = random.Random(42)
    for _ in range(opts.rounds):
        shuffle.shuffle(keys)
        for key in keys:
            mod.synchronize()
            start = time.perf_counter()
            call(key)
            mod.synchronize()
            records[key]["samples_ms"].append(1000 * (time.perf_counter() - start))
    for key, rec in records.items():
        rec["ms"] = statistics.median(rec["samples_ms"])
        print(json.dumps(rec), file=log, flush=True)
    winner = min(records, key=lambda key: records[key]["ms"])
    print("done", row["name"], winner, records[winner]["ms"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", required=True, choices=["cuda", "mlu", "musa"])
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument(
        "--defaults-only", action="store_true", help="only run legacy and auto"
    )
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument(
        "--graphs",
        nargs="+",
        default="DD Yeast OVCAR-8H com-amazon roadNet-CA web-BerkStan".split(),
    )
    opts = p.parse_args()
    if opts.device != "cuda":
        importlib.import_module("torch_" + opts.device)
    mod = getattr(torch, opts.device)
    if mod.device_count() != 1 or opts.rounds < 1:
        p.error("select one device and a positive round count")
    print(mod.get_device_name(0), torch.__version__, triton.__version__)
    with (opts.data / "manifest.csv").open() as f:
        rows = [
            r for r in csv.DictReader(f) if not opts.graphs or r["name"] in opts.graphs
        ]
    if not rows or (opts.graphs and set(opts.graphs) != {r["name"] for r in rows}):
        p.error("unknown or missing graphs")
    with opts.output.open("x") as log:
        for row in rows:
            run(opts, row, mod, log)


if __name__ == "__main__":
    main()

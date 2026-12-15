"""Check exact PCSR equality and benchmark the complete FP32 CSR -> BF16 PCSR call."""

import argparse
import csv
import importlib.util
import os
import random
import sys
import time
from pathlib import Path
from statistics import median

import torch
from bench_mixed_precision import PillarCSRMatrix, with_storage
from scipy.sparse import load_npz

import pillar_sparse.triton.convert as live

data = Path(os.environ["DATA"])


def module(name, path):
    if name == "live":
        return live
    spec = importlib.util.spec_from_file_location("pillar_sparse.triton." + name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def same(a, b):
    for k in ("pcsr_block_offsets", "pcsr_pillar_metadata", "pcsr_values"):
        assert torch.equal(
            getattr(a, k).cpu().view(torch.uint8), getattr(b, k).cpu().view(torch.uint8)
        ), k


def pack(csr, r, fn):
    live.csr_to_pcsr = fn
    result, _ = PillarCSRMatrix.from_torch_sparse(csr, block_rows=r, backend="triton")
    return with_storage(result, torch.bfloat16)


@torch.inference_mode()
def run(args):
    assert torch.cuda.device_count() == 1
    print(torch.__version__, torch.cuda.get_device_name(), args)
    funcs = {
        name: module(name, args.baseline).csr_to_pcsr for name in ("baseline", "live")
    }
    rng = random.Random(42)
    with open(data / "manifest.csv") as f:
        matrices = [d for d in csv.DictReader(f) if d["group"] in ["I", "II"]]
    with open(args.csv, "x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["graph", "rows", "version", "ms", "speedup", "samples_ms"])
        for info in matrices:
            name = info["name"]
            a = load_npz(data / info["csr"])
            csr = torch.sparse_csr_tensor(
                a.indptr, a.indices, a.data, size=a.shape, device="cuda"
            )
            for r in [16, 8]:
                ref = pack(csr, r, funcs["baseline"])
                assert len(ref.pcsr_pillar_metadata) == int(info["pillars" + str(r)])
                for ver, fn in funcs.items():
                    for _ in range(3):
                        z = pack(csr, r, fn)
                    same(ref, z)
                timing = {k: [] for k in funcs}
                for it in range(args.rounds):
                    seq = list(funcs)
                    rng.shuffle(seq)
                    for k in seq:
                        torch.cuda.synchronize()
                        start = time.perf_counter_ns()
                        z = pack(csr, r, funcs[k])
                        torch.cuda.synchronize()
                        timing[k].append((time.perf_counter_ns() - start) / 1e6)
                        if it == args.rounds - 1:
                            same(ref, z)
                for ver, times in timing.items():
                    w.writerow(
                        [
                            name,
                            r,
                            ver,
                            median(times),
                            median(timing["baseline"]) / median(times),
                            times,
                        ]
                    )
                f.flush()
                print(
                    name,
                    r,
                    "bitwise OK",
                    [(v, round(median(t), 3)) for v, t in timing.items()],
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path, help="Path to the original convert.py")
    parser.add_argument("--rounds", type=int, default=21)
    parser.add_argument("--csv", default="compare.csv")
    run(parser.parse_args())

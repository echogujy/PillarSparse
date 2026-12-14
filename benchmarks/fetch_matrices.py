"""下载一批测试用的稀疏矩阵（SuiteSparse Matrix Collection）到 data/extra/。

用法::

    python benchmarks/fetch_matrices.py              # 下载清单里还没下载的
    python benchmarks/fetch_matrices.py --list       # 只列清单和已有状态
    python benchmarks/fetch_matrices.py --stats      # 只对已有矩阵算统计（不下载）

清单是按"测试覆盖面"挑的，不是随机挑的：

* **结构化 / FEM（预期 `r` 较大）**：`HB/bcsstk*` 是有限元刚度矩阵，带状 ——
  同一个列会出现在多个连续行里，所以 nnz/pillar 高。这是 PillarCSR 的主场。
* **真实图（预期 `r≈1`）**：`SNAP/*`、`Newman/*` 是社交/引文/网页图，列索引基本随机。
* **电路 / 其他**：覆盖不同的行长分布。

打印的 `r` = nnz / pillar 数（`block_rows=16`），是判断"用不用 PillarCSR"的关键指标。
"""
from __future__ import annotations

import argparse
import os
import subprocess
import shutil
import tempfile
import tarfile
import time

import numpy as np
import scipy.io

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "extra")
BASE = "https://sparse.tamu.edu/MM"

# (group, name, 类型说明)
MATRICES = [
    # ---- 结构化 / FEM：预期 r 较大 ----
    ("HB", "ash292", "结构（小，7.6 nnz/行）"),
    ("HB", "bcsstk09", "FEM 刚度（小）"),
    ("HB", "bcsstk13", "FEM 刚度"),
    ("HB", "bcsstk14", "FEM 刚度（带状）"),
    ("HB", "bcsstk16", "FEM 刚度"),
    ("HB", "bcsstk17", "FEM 刚度（大，密度高）"),
    ("HB", "bcsstk18", "FEM 刚度"),
    ("HB", "bcsstk25", "FEM 刚度"),
    ("HB", "bcsstk29", "FEM 刚度"),
    ("HB", "lshp1270", "有限元（12.5 nnz/行）"),
    ("Boeing", "pwtk", "风力发电机结构（~53 nnz/行，长行）"),
    # ---- 真实图：预期 r≈1 ----
    ("Newman", "cond-mat-2003", "合著图"),
    ("SNAP", "amazon0312", "商品共购图（GNN 常用）"),
    ("SNAP", "p2p-Gnutella31", "P2P 图"),
    ("SNAP", "ca-AstroPh", "合著图"),
    # ---- 电路 / 其他 ----
    ("AMD", "G3_circuit", "电路（长行）"),
    ("GHS_psdef", "wathen100", "FEM（三维）"),
    ("GHS_psdef", "wathen120", "FEM（三维）"),
]


def tarball_url(group, name):
    return f"{BASE}/{group}/{name}.tar.gz"


def fetch(group, name, timeout=600):
    """下载并解包到 DATA/<group>_<name>.mtx，返回路径（已存在则直接返回）。"""
    os.makedirs(DATA, exist_ok=True)
    out = os.path.join(DATA, f"{group}_{name}.mtx")
    if os.path.exists(out):
        return out, "已存在"
    url = tarball_url(group, name)
    try:
        with tempfile.TemporaryDirectory(dir=DATA) as work:
            archive = os.path.join(work, "matrix.tar.gz")
            subprocess.run(["curl", "-fsSL", "--max-time", str(timeout), "-o", archive, url],
                           check=True, capture_output=True)
            with tarfile.open(archive, "r:gz") as tf:
                member = next((m for m in tf if m.isfile() and
                               os.path.basename(m.name) == f"{name}.mtx"), None)
                if member is None:
                    return None, "包内没有对应矩阵"
                partial = os.path.join(work, "matrix.mtx")
                with tf.extractfile(member) as src, open(partial, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            os.replace(partial, out)
        return out, "已下载"
    except Exception as ex:                                  # noqa: BLE001
        return None, f"失败：{type(ex).__name__}"


def stats(path, block_rows=16):
    """(M, N, nnz, nnz/行, r=nnz/pillar)。"""
    m = scipy.io.mmread(path)
    m = m.tocsr()
    m.sum_duplicates()
    mm = m.copy()
    mm.data = np.abs(mm.data)
    mm.data[:] = 1.0                                        # 只留模式，去掉显式零
    mm.eliminate_zeros()
    M, N = mm.shape
    nnz = int(mm.nnz)
    if nnz == 0:
        return M, N, 0, 0.0, 0.0
    # pillar 数：每个 16 行块内「列去重后」的个数之和
    nb = (M + block_rows - 1) // block_rows
    indptr = mm.indptr
    n_pil = 0
    for b in range(nb):
        r0, r1 = b * block_rows, min((b + 1) * block_rows, M)
        seg = mm.indices[indptr[r0]:indptr[r1]]
        n_pil += np.unique(seg).size
    return M, N, nnz, nnz / M, nnz / max(n_pil, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="只列清单")
    ap.add_argument("--stats", action="store_true", help="不下载，只统计已有矩阵")
    args = ap.parse_args()

    if args.list:
        for g, n, desc in MATRICES:
            p = os.path.join(DATA, f"{g}_{n}.mtx")
            print(f"  {'✓' if os.path.exists(p) else ' '} {g}/{n:16} {desc}")
        return

    if not args.stats:
        print(f"下载到 {DATA}\n")
        for g, n, desc in MATRICES:
            t0 = time.time()
            path, msg = fetch(g, n)
            size = (f"{os.path.getsize(path) / 1e6:.1f} MB"
                    if path else "—")
            print(f"  {g}/{n:16} {msg:16} {size:>9}  ({time.time() - t0:.1f}s)")
        print()

    files = sorted(f for f in os.listdir(DATA) if f.endswith(".mtx")) \
        if os.path.isdir(DATA) else []
    if not files:
        print("  （data/extra 里还没有矩阵）")
        return

    print(f"  {'矩阵':26} {'M':>9} {'N':>9} {'nnz':>10} "
          f"{'nnz/行':>7} {'r=nnz/pillar':>12}")
    print("  " + "-" * 82)
    rows = []
    for f in files:
        try:
            M, N, nnz, npr, r = stats(os.path.join(DATA, f))
        except Exception as ex:                              # noqa: BLE001
            print(f"  {f[:-4]:26} 解析失败：{type(ex).__name__}")
            continue
        rows.append((f[:-4], M, N, nnz, npr, r))
    for name, M, N, nnz, npr, r in sorted(rows, key=lambda t: t[5]):
        print(f"  {name:26} {M:9d} {N:9d} {nnz:10d} {npr:7.2f} {r:12.2f}")
    if rows:
        rs = np.array([t[5] for t in rows])
        print(f"\n  r 的范围：{rs.min():.2f} ~ {rs.max():.2f}"
              f"（中位 {np.median(rs):.2f}）  —— 覆盖了稀疏到结构化的各种情况")


if __name__ == "__main__":
    main()

"""Prepare the six DAC 2026 operator graphs. Optional OGB downloads keep only edges.

Run with --list for names. A networked machine can use --download-only, then
copy raw/ to the compute host and run the same selection with --offline.
"""

import argparse
import csv
import hashlib
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import zipfile

DEFAULT = Path(__file__).resolve().parent / "data" / "dac2026"
# Table 1. Pin the raw files used for the published C500 measurements.
GRAPHS = {
    "DD": ("I", 334925, 1686092),
    "Yeast": ("I", 1710902, 3636546),
    "OVCAR-8H": ("I", 1889542, 3946402),
    "com-amazon": ("II", 334863, 1851744),
    "roadNet-CA": ("II", 1971281, 5533214),
    "web-BerkStan": ("II", 685230, 7600595),
    "ogbn-arxiv": ("IV", 169343, 1166243),
    "ogbn-products": ("IV", 2449029, 61859140),
}
HASHES = {
    "ogbn-arxiv.csv.gz": "47629e986116407d27eff4c9d2e923f06bf5da5c85cbae93b660f530bc9355df",
    "OVCAR-8H.zip": "8c70009c91dbbb26e0684a34b909948534dcbe883665532b8a4f9408a81de6f0",
    "ssstats.csv": "9bc797ab989331afbc9e0e51236d9145c2ac7f76c0913e9677ae07c4913a2aad",
    "ogbn-products.csv.gz": "a012950cc853f8262d5bbc9d93ca393e978e1e8f34bcf639125585dc3b515341",
    "com-Amazon.tar.gz": "a4b3150474339971e29365a556ad56b99685f2310af50a74114a1f720787ed82",
    "roadNet-CA.tar.gz": "bef16f62a5d6b7cdbf34e869c99ae32a56b3070c0bfe3a8d554435b27dd634f6",
    "web-BerkStan.tar.gz": "caec6a835861065c108efd4086f15720a3866b6a067c5ba4e64e04cd76fb54eb",
    "DD.zip": "d033d7aeb1a48c4b2b47cf0390e7fc9671de70d98c8df5b11e458d2ec5515cd2",
    "Yeast.zip": "e38bed7675f9a755ae41ec35699f0d7d220a941b6a6850bdc86581b34499d5f5",
}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def source(name):
    if name == "ssstats":
        return "ssstats.csv", "https://sparse.tamu.edu/files/ssstats.csv"
    group = GRAPHS[name][0]
    if group == "I":
        return name + ".zip", f"https://www.chrsmrrs.com/graphkerneldatasets/{name}.zip"
    if group == "II":
        tag = "com-Amazon" if name == "com-amazon" else name
        return tag + ".tar.gz", f"https://sparse.tamu.edu/MM/SNAP/{tag}.tar.gz"
    return (
        name + ".csv.gz",
        f"https://snap.stanford.edu/ogb/data/nodeproppred/{name[5:]}.zip",
    )


def verify_raw(path):
    if sha(path) != HASHES[path.name]:
        raise ValueError(
            f"SHA-256 mismatch for {path}. Check the source version or remove a damaged cache entry."
        )


def fetch(name, raw, offline):
    filename, url = source(name)
    path = raw / filename
    if path.exists() or offline:
        if not path.is_file():
            raise FileNotFoundError(f"Offline cache missing {path}")
        verify_raw(path)
        print("Verified", path, flush=True)
        return path
    print("Downloading", url, flush=True)
    with tempfile.TemporaryDirectory(dir=raw) as tmp:
        target = Path(tmp) / filename
        ogb = name.startswith("ogbn-")
        archive = Path(tmp) / "ogb.zip" if ogb else target
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "--connect-timeout",
                "20",
                "--proto",
                "=https",
                "-o",
                str(archive),
                url,
            ],
            check=True,
        )
        if ogb:
            with (
                zipfile.ZipFile(archive) as z,
                z.open(name[5:] + "/raw/edge.csv.gz") as f,
                target.open("wb") as dst,
            ):
                shutil.copyfileobj(f, dst)
        verify_raw(target)
        target.replace(path)
    return path


LABELS = {
    "DD": "DD",
    "Yeast": "YS",
    "OVCAR-8H": "OH",
    "com-amazon": "CM",
    "roadNet-CA": "RA",
    "web-BerkStan": "WB",
    "ogbn-arxiv": "AR",
    "ogbn-products": "PD",
}


def check(a, n, nnz):
    import numpy as np

    if a.shape != (n, n) or a.nnz != nnz:
        raise ValueError(f"Expected {(n, n)}, {nnz} entries, got {a.shape}, {a.nnz}")
    if not (a.has_canonical_format and a.data.min() == 1 and a.data.max() == 1):
        raise ValueError(
            "Invalid graph: expected a.has_canonical_format and a.data.min()==1 and a.data.max()==1"
        )
    if not (a.indices.dtype == np.int32 and a.indptr.dtype == np.int32):
        raise ValueError(
            "Invalid graph: expected a.indices.dtype==np.int32 and a.indptr.dtype==np.int32"
        )


def pillars(a, r):
    import numpy as np

    count = 0
    for start in range(0, a.shape[0], 65536):
        end = min(start + 65536, a.shape[0])
        offsets = a.indptr[start : end + 1 : r]
        if end % r:
            offsets = np.append(offsets, a.indptr[end])
        key = np.repeat(np.arange(len(offsets) - 1, dtype="int64"), np.diff(offsets))
        key *= a.shape[1]
        key += a.indices[a.indptr[start] : a.indptr[end]]
        count += len(np.unique(key))
    return count


def one(root, name):
    import numpy as np
    import scipy.sparse as sp
    from scipy.io import mmread, mmwrite

    group, n, nnz = GRAPHS[name]
    abbr = LABELS[name]
    raw = root / "raw"
    filename, url = source(name)
    archive = raw / filename
    print("building", name, flush=True)
    mtx = root / "mtx" / (name + ".mtx")
    csr = root / "csr" / (name + ".npz")
    mapping = root / "maps" / (name + ".npy")
    raw_n = n
    if group == "II":
        tag = "com-Amazon" if name == "com-amazon" else name

        with tarfile.open(archive) as f:
            with mtx.open("wb") as out:
                shutil.copyfileobj(f.extractfile(tag + "/" + tag + ".mtx"), out)
            if abbr == "CM":
                node = mmread(f.extractfile(tag + "/" + tag + "_nodeid.mtx"))
                np.save(mapping, np.asarray(node).reshape(-1).astype(np.int64))
        a = mmread(mtx).tocsr().astype("f")
        if abbr == "RA":
            np.save(mapping, np.arange(n, dtype=np.int32))
        if abbr == "WB":
            np.save(mapping, np.arange(1, n + 1, dtype=np.int32))
    else:
        if group == "I":
            with zipfile.ZipFile(archive) as z:
                base = name + "/" + name + "_"
                v = np.loadtxt(z.open(base + "A.txt"), delimiter=",", dtype=np.int32)
                raw_n = len(z.read(base + "graph_indicator.txt").splitlines())
            # Drop isolated TU nodes and compact the rest in ascending source-ID order.
            used = np.zeros(raw_n + 1, dtype=bool)
            if not (v.min() >= 1 and v.max() <= raw_n):
                raise ValueError(
                    "Invalid graph: expected v.min()>=1 and v.max()<=raw_n"
                )
            used[v] = True
            ids = np.flatnonzero(used).astype(np.int32)
            if not (len(ids) == n):
                raise ValueError("Invalid graph: expected len(ids)==n")
            v = (used.cumsum(dtype=np.int32) - 1)[v]
            np.save(mapping, ids)
        else:
            v = np.loadtxt(archive, delimiter=",", dtype=np.int32)
            np.save(mapping, np.arange(n, dtype=np.int32))
        if not (v.shape == (nnz, 2)):
            raise ValueError("Invalid graph: expected v.shape==(nnz,2)")
        a = sp.csr_matrix((np.ones(nnz, dtype="f"), v.T), shape=(n, n))
        del v
        check(a, n, nnz)
        mmwrite(mtx, a, field="pattern", symmetry="general")
    check(a, n, nnz)
    ids = np.load(mapping, allow_pickle=False)
    if not (len(np.unique(ids)) == len(ids) == n):
        raise ValueError("Invalid graph: expected len(np.unique(ids))==len(ids)==n")
    sp.save_npz(csr, a, compressed=True)
    counts = np.diff(a.indptr)
    p8, p16 = [pillars(a, r) for r in (8, 16)]
    info = dict(
        group=group,
        table1=abbr,
        table2={"RA": "RC", "CM": "CA"}.get(abbr, abbr if group != "IV" else ""),
        name=name,
        raw_nodes=raw_n,
        n=n,
        nnz=nnz,
        empty_rows=int((counts == 0).sum()),
        max_row=int(counts.max()),
        mean_row=round(nnz / n, 6),
        p99_row=int(np.percentile(counts, 99)),
        self_loops=int((a.diagonal() != 0).sum()),
        symmetric=int((a != a.T).nnz == 0),
        pillars8=p8,
        pillars16=p16,
        r8=round(nnz / p8, 6),
        r16=round(nnz / p16, 6),
        mtx=str(mtx.relative_to(root)),
        csr=str(csr.relative_to(root)),
        raw=str(archive.relative_to(root)),
        url=url,
        sha256_raw=sha(archive),
        sha256_mtx=sha(mtx),
        sha256_csr=sha(csr),
        sha256_ids=sha(mapping),
    )
    print(name, n, nnz, "r16", info["r16"], "empty", info["empty_rows"], flush=True)
    report = root / "manifests" / (name + ".csv")
    with report.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=info.keys())
        w.writeheader()
        w.writerow(info)


def summary(root):
    records = []
    for k in GRAPHS:
        src = root / "manifests" / (k + ".csv")
        if not src.is_file():
            continue
        with src.open() as f:
            records.append(next(csv.DictReader(f)))
    if records:
        with (root / "manifest.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=records[0].keys())
            w.writeheader()
            w.writerows(records)
    for group, filename in [(["I", "II"], "operators.txt"), (["IV"], "ogb.txt")]:
        (root / filename).write_text(
            "".join(r["mtx"] + "\n" for r in records if r["group"] in group)
        )


def index_ss(root):
    """Filter by Table 1 bounds. Baseline failures are unknown."""
    with (root / "raw/ssstats.csv").open() as f:
        lines = csv.reader(f)
        size = int(next(lines)[0])
        version = next(lines)[0]
        all_rows = list(lines)
    if len(all_rows) != size:
        raise ValueError("Truncated SuiteSparse index")
    items = []
    for index, r in enumerate(all_rows, 1):
        m, n, nnz = map(int, r[2:5])
        if nnz <= 1_000_000:
            continue
        match = (
            3557 <= m <= 2063494
            and 3557 <= n <= 2063494
            and 1002396 <= nnz <= 283073458
        )
        group, name = r[:2]
        items.append(
            dict(
                id=index,
                group=group,
                name=name,
                m=m,
                n=n,
                nnz=nnz,
                is_real=r[5],
                square=int(m == n),
                within_table1_range=int(match),
                kind=r[11],
                url=f"https://sparse.tamu.edu/MM/{group}/{name}.tar.gz",
            )
        )
    candidates = [r for r in items if r["within_table1_range"]]
    for file, rows in [("ss_over_1m.csv", items), ("ss_candidates.csv", candidates)]:
        with (root / file).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(items[0]))
            w.writeheader()
            w.writerows(rows)
    print(
        "SuiteSparse index",
        version,
        size,
        "over 1M",
        len(items),
        "in range",
        len(candidates),
        "square in range",
        sum(r["square"] for r in candidates),
    )


def build(root, names, ss_index):
    from threadpoolctl import threadpool_limits

    for subdir in ("mtx", "csr", "maps", "manifests"):
        (root / subdir).mkdir(exist_ok=True)
    import scipy.io  # noqa: F401 -- load the Matrix Market thread pool before limiting it

    with threadpool_limits(limits=6):
        for name in names:
            one(root, name)
        summary(root)
    if ss_index:
        index_ss(root)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "graphs",
        nargs="*",
        metavar="GRAPH",
        help="Names from --list. Default: six operator graphs.",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=DEFAULT,
        help="Root containing raw/, mtx/, csr/, maps/",
    )
    p.add_argument("--list", action="store_true", help="List graphs and source URLs")
    p.add_argument(
        "--all",
        action="store_true",
        help="Include both OGB graphs, approximately 1.56 GB extra network traffic",
    )
    p.add_argument(
        "--ss-index",
        action="store_true",
        help="Also build the SuiteSparse index without downloading its candidate matrices",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--download-only",
        action="store_true",
        help="Populate raw/ without importing SciPy",
    )
    mode.add_argument("--offline", action="store_true", help="Use cached files only")
    args = p.parse_args()
    if args.list:
        for name, (group, n, nnz) in GRAPHS.items():
            print(group, name, n, nnz, source(name)[1])
        return
    if args.graphs and args.all:
        p.error("Use explicit graph names or --all")
    for name in args.graphs:
        if name not in GRAPHS:
            p.error(f"Unknown graph {name!r}. See --list.")
    names = list(dict.fromkeys(args.graphs)) or [
        k for k, (group, _, _) in GRAPHS.items() if args.all or group != "IV"
    ]
    raw = args.out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for name in names:
        fetch(name, raw, args.offline)
    if args.ss_index:
        fetch("ssstats", raw, args.offline)
    if not args.download_only:
        build(args.out, names, args.ss_index)


if __name__ == "__main__":
    main()

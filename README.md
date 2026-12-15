# PillarSparse

PillarSparse stores unstructured sparse matrices in PillarCSR (PCSR). This branch integrates the Triton backend into the original PillarSparse Python package. Both backends use the same `pillar_sparse.PillarCSRMatrix` and checkpoint format.

| Backend | Entry point | Use |
|---|---|---|
| Triton | `pillar_sparse.triton` | SpMM, sampled or weighted SDDMM, SpMV, sparse softmax and log-softmax |
| Native SM90 | `pillar_sparse.pillar_spmm`, `pillar_sparse.pillar_sddmm` and the original autograd interfaces | CUDA implementation from the paper, including FP64 and training on symmetric inputs |

## Install and test

Use Python 3.10+ with the PyTorch and Triton builds for your GPU. On ROCm, use the Triton supplied for that PyTorch distribution. The default installation builds a Python package and uses Triton at runtime.

```bash
python -m pip install -e '.[test]'
python -m pytest -q
python benchmarks/bench_pillarsparse.py
```

For an NVIDIA PyTorch environment that also needs upstream Triton, the installation extra is `.[triton,test]`. To include the original CUDA extensions, use `PILLARSPARSE_BUILD_CUDA=1 python -m pip install --no-build-isolation -e '.[test]'` with the CUDA toolkit and PyTorch already installed. [Native SM90 build and API](docs/native-sm90.md)

## DAC 2026 matrices and C500 benchmarks

[fetch_dac2026.py](benchmarks/fetch_dac2026.py) prepares the six operator graphs from the [PillarSparse paper](https://dl.acm.org/doi/10.1145/3770743.3804342). It needs Python 3.10+, curl and a CPU. Run from the repository root.

```bash
python -m pip install numpy scipy threadpoolctl
python benchmarks/fetch_dac2026.py --list
python benchmarks/fetch_dac2026.py DD com-amazon   # selected graphs
python benchmarks/fetch_dac2026.py                 # all six operator graphs
```

The default root is `benchmarks/data/dac2026`. Use `--out DIR` to override it. Files in `raw/` are checked against pinned SHA-256 hashes before conversion. For an offline machine, run with `--download-only`, transfer `raw/` and repeat the same selection with `--offline`. A download-only run needs only Python and curl.

- `mtx/` contains Matrix Market files. `csr/` contains SciPy CSR files with FP32 unit weights. Use `scipy.sparse.load_npz` to read them. TU graphs omit isolated nodes and retain ascending source IDs. Matrix Market symmetry is expanded when reading CSR.
- `maps/` maps compact row indices to source IDs. `manifest.csv` records sources, dimensions, NNZ, pillar counts and checksums. `operators.txt` and `ogb.txt` list relative Matrix Market paths.
- `--all` adds ogbn-arxiv and ogbn-products (about 1.56 GB extra download). The cache keeps only their directed edge lists. `--ss-index` also filters SuiteSparse metadata by the paper's size ranges. The resulting candidate list cannot account for baseline failures and does not download those matrices.

With one visible GPU, run SpMM and weighted SDDMM against a CPU FP64 reference. Select a new output filename each time.

```bash
PYTHONPATH=. python benchmarks/bench_mixed_precision.py benchmarks/data/dac2026/mtx/DD.mtx \
    --widths 128 --rows 16 --modes bf16 --out dd-bf16.csv
```

For C500, install the vendor PyTorch and Triton builds and a MACA SDK with mcSPARSE. The FP32 default on MACA is IEEE. Weighted SDDMM defaults to one warp on C500 with `torch.version.maca == "3.8.2.2"`. To compare against mcSPARSE and PyTorch, prepare the six graphs above and run the following in Bash with one C500 visible.

```bash
export DATA="$PWD/benchmarks/data/dac2026"
export PYTHONPATH="$PWD:$PWD/benchmarks"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
bash benchmarks/c500/build.sh
scripts="$PWD/benchmarks/c500"
out=$(mktemp -d)
git show 5ee6864:pillar_sparse/triton/convert.py > "$out/baseline.py"
(
    set -e
    cd "$out"
    python "$scripts/bench_dac.py" --csv all.csv \
        "$DATA"/csr/{DD,Yeast,OVCAR-8H,com-amazon,roadNet-CA,web-BerkStan}.npz
    python "$scripts/check_spmm.py"
    python "$scripts/summarize_dac.py"
    python "$scripts/compare.py" baseline.py --rounds 21
)
echo "$out"
```

The summary expects the six graphs at width 128 and five rounds. Inspect `status` in `all.csv` for unsupported or incorrect paths, which are excluded from speedups. The separate conversion comparison requires the original converter from commit `5ee6864`. Use a checkout with that commit available.

## Use the Triton backend

```python
from scipy.io import mmread
import torch

from pillar_sparse import PillarCSRMatrix
from pillar_sparse.triton import spmm, sddmm

m = mmread("tests/1138_bus/1138_bus.mtx").tocsr().astype("float32")
a, _ = PillarCSRMatrix.from_scipy(m, device="cuda")
x = torch.randn(m.shape[0], 37, device="cuda")
y = torch.randn(m.shape[1], 37, device="cuda")

out = spmm(a, y)                          # [M, 37]
scores = sddmm(a, x, y, weighted=True)   # A[i,j] * dot(x[i], y[j]), in PCSR values order
```

For a PyTorch sparse matrix on GPU, use `PillarCSRMatrix.from_torch_sparse(tensor)`. To reuse an existing PCSR checkpoint, use `PillarCSRMatrix.load(path, device="cuda")`. CUDA and ROCm PyTorch both use the `"cuda"` device name.

The default storage block height is **8**, as in the paper implementation. To reproduce TriPillar's 16-row encoding, pass `block_rows=16` when creating a new matrix. Loading a checkpoint keeps its stored block height. The native kernels require 8-row PCSR. Triton selects its compute tile separately from the storage height.

For callers migrating from `tri_pillar`, the operator import path is now `pillar_sparse.triton`. Calling `sddmm(a, x, y)` samples the dot product at each stored position. Pass `weighted=True` for the paper's weighted operator. The output in both cases follows the order of `a.pcsr_values`.

## Development and verification

| Location | Contents |
|---|---|
| `pillar_sparse/pcsrmat.py` | Shared storage, conversion entry points, validation and serialization |
| `pillar_sparse/triton/` | PCSR conversion and Triton operators |
| `pillar_sparse/csrc/`, `pillar_sparse/sparse_funs.py` | Original SM90 extensions and native autograd wrappers |
| `tests/` | Operator and interoperability tests, including an 8-row checkpoint saved by commit `9690ab5` |
| `benchmarks/` | PCSR benchmarks against PyTorch and the Oregon-1 input matrix |
| `tools/compile_smoke.py` | Offline compilation for SM89, SM90, gfx942 and gfx1100 |

The Triton path has been run on an NVIDIA RTX 500 Ada Laptop (SM89) with PyTorch 2.8 and Triton 3.4. The encoder, SpMM and weighted SDDMM have also been compiled offline for SM90, gfx942 and gfx1100. Numerical and timing comparisons on those devices are pending. [PCSR design, measurements and development plan](docs/triton.md)

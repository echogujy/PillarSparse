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

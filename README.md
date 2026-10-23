# PillarSparse

Paper: [PillarSparse: Rethinking Unstructured Sparse Formats for Tensor Cores](https://dl.acm.org/doi/10.1145/3770743.3804342) (DAC 2026)

PillarSparse is a high-performance PyTorch extension implementing sparse matrix-matrix multiplication (SpMM) and sampled dense-dense matrix multiplication (SDDMM) customized for GPUs supporting Tensor Cores (NVIDIA SM90+) with fast format convertor (on GPU). It features an autograd-supported GNN training interface, enabling backward pass gradient computations w.r.t both dense features and sparse values. 

---

## Directory Structure

```text
PillarSparse/
├── README.md               # Project documentation
├── setup.py                # Build configuration
├── pillar_sparse/          # Core Python package
│   ├── __init__.py         # Package exports
│   ├── pcsrmat.py          # PillarCSRMatrix format definition
│   ├── sparse_funs.py      # Autograd-compatible GNN training functions
│   └── csrc/               # CUDA and pybind11 sources
│       ├── launcher.h
│       ├── utils.cuh
│       ├── pcsr_converter.cu
│       ├── pillar_sparse_kernels.cu
│       ├── pillar_sparse_wrapper.cpp
│       ├── spmm_kernels_m16n8k4.cuh
│       └── sddmm_kernels_m16n8k4.cuh
└── tests/                  # Verification tests
    ├── 1138_bus/           # Test dataset folder
    └── test_ops.py         # Pytest verification suite
```

---

## Installation

### Prerequisites

- Linux
- NVIDIA GPU supporting SM90+ (e.g. H100, H20, GH200)
- CUDA Toolkit 12.0+
- PyTorch 2.0+ (install the wheel matching your CUDA)

### Manual build

```bash
# Set CUDA architecture (example: H100 -> 9.0)
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-9.0}
# If CUDA is not in the default location, set CUDA_HOME
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}

# Install
pip install --no-build-isolation .
```

### Troubleshooting

- If the build cannot find CUDA headers or libraries, verify `CUDA_HOME` and ensure `nvcc` is on PATH.
- Ensure the installed `torch` build is compatible with your system CUDA version.

### Run tests

```bash
pytest tests
```

---

## Exposed Python APIs

### 1. Sparse Matrix Representation: `PillarCSRMatrix`

The class `PillarCSRMatrix` stores sparse matrices in a custom Block-Pillar CSR format optimized for Tensor Core MMA operations.

```python
from pillar_sparse import PillarCSRMatrix

# Convert from a SciPy CSR matrix (on CPU or CUDA)
pcsr_mat, ms = PillarCSRMatrix.from_scipy(scipy_matrix, block_rows=8, device="cuda:0")

# Convert from a native PyTorch Sparse CSR/COO tensor (utilizes high-performance CUDA converter)
pcsr_mat, ms = PillarCSRMatrix.from_torch_sparse(torch_sparse_tensor, block_rows=8)

# Convert back to a SciPy COO matrix (useful for validation)
scipy_coo = pcsr_mat.to_scipy_coo()

# Save/Load matrix components to file
pcsr_mat.save("matrix.pt")
pcsr_mat = PillarCSRMatrix.load("matrix.pt", device="cuda:0")
```

---

### 2. Autograd GNN Training APIs

These APIs are designed for GNN forward and backward training passes. They inherit from `torch.autograd.Function` and support backpropagation.

#### `pillar_sparse_spmm(pillar_csr, dense_x)`

Computes standard Sparse Matrix-Matrix Multiplication ($Y = A \cdot X$).

- **Arguments:**
  - `pillar_csr` (`PillarCSRMatrix`): Sparse matrix $A$.
  - `dense_x` (`torch.Tensor`): Dense matrix $X$ of shape `[M, K]`.
- **Gradients:** Supports backward gradients w.r.t the dense tensor `dense_x`.

```python
from pillar_sparse import pillar_sparse_spmm

# Forward pass
out = pillar_sparse_spmm(pcsr_mat, dense_x)

# Backward pass (computes gradient w.r.t dense_x)
out.backward(grad_output)
```

#### `pillar_sparse_spmm_spgrad(pillar_csr, dense_x)`

Computes Sparse Matrix-Matrix Multiplication ($Y = A \cdot X$) with support for sparse value gradients.

- **Arguments:** Same as `pillar_sparse_spmm`.
- **Gradients:** Supports backward gradients w.r.t **both** the dense input `dense_x` and the sparse matrix values (`pillar_csr.pcsr_values`). Useful when sparse edge weights are learnable GNN parameters.

```python
from pillar_sparse import pillar_sparse_spmm_spgrad

pcsr_mat.pcsr_values.requires_grad_(True)

# Forward pass
out = pillar_sparse_spmm_spgrad(pcsr_mat, dense_x)

# Backward pass
out.backward(grad_output)

# Access gradients
print(pcsr_mat.pcsr_values.grad)
```

#### `pillar_sparse_sddmm(pillar_csr, dense_x, dense_y)`

Computes Sampled Dense-Dense Matrix Multiplication ($Z = (X \cdot Y^T) \odot A$) at the sparsity pattern defined by $A$.

- **Arguments:**
  - `pillar_csr` (`PillarCSRMatrix`): Sparse matrix $A$.
  - `dense_x` (`torch.Tensor`): Dense matrix $X$ of shape `[M, K]`.
  - `dense_y` (`torch.Tensor`): Dense matrix $Y$ of shape `[M, K]` (if shape is `[K, M]`, it is transposed automatically).
- **Gradients:** Supports backward gradients w.r.t the dense inputs `dense_x`, `dense_y`, and the sparse values `pcsr_values`.

```python
from pillar_sparse import pillar_sparse_sddmm

# Forward pass
out_values = pillar_sparse_sddmm(pcsr_mat, dense_x, dense_y)

# Backward pass
out_values.backward(grad_output_values)
```

---

### 3. Raw C++/CUDA Extension Operators

If you do not need Autograd, you can invoke the underlying C++/CUDA operators directly for maximum inference performance:

```python
import pillar_sparse

# Raw SPMM
out = pillar_sparse.pillar_spmm(
    pcsr_mat.pcsr_block_offsets,
    pcsr_mat.pcsr_pillar_metadata,
    pcsr_mat.pcsr_values,
    dense_x
)

# Raw SDDMM
out_values = pillar_sparse.pillar_sddmm(
    pcsr_mat.pcsr_block_offsets,
    pcsr_mat.pcsr_pillar_metadata,
    pcsr_mat.pcsr_values,
    dense_x,
    dense_y
)

# Raw SPMV (Implicit ones vector, i.e., computes row sums)
out_vector = torch.zeros(M, 1, device=device)
pillar_sparse.pillar_spmv_one(
    pcsr_mat.pcsr_block_offsets,
    pcsr_mat.pcsr_pillar_metadata,
    pcsr_mat.pcsr_values,
    out_vector
)
```

---

## Running Tests

Run the self-contained test suite via `pytest`:

```bash
pytest tests/test_ops.py
```

## Citation

Paper link: https://dl.acm.org/doi/10.1145/3770743.3804342

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{10.1145/3770743.3804342,
  author = {Gu, Junyu and Wang, Jue and Xin, Zhikuang and Liang, Zhiqiang and Wang, Zongguo and Gao, Hongyu and Di, Peng and Wang, Yangang},
  title = {PillarSparse: Rethinking Unstructured Sparse Formats for Tensor Cores},
  year = {2026},
  isbn = {9798400722547},
  publisher = {Association for Computing Machinery},
  address = {New York, NY, USA},
  url = {https://doi.org/10.1145/3770743.3804342},
  doi = {10.1145/3770743.3804342},
  abstract = {Accelerating SpMM and SDDMM on Tensor Cores is vital for GNNs and HPC. Current methods suffer from severe bottlenecks, including multi-level pointer chasing, lack of metadata coalescing for vectorization, and high format conversion overhead. We propose PillarSparse with the Pillar CSR format. It organizes non-zeros into "Pillar" (non-zero column) units and uses metadata coalescing to pack all metadata into two integers. This design removes a pointer-chasing level, enables a single vectorized load, and allows a high-speed conversion algorithm using parallel primitives. The co-designed SpMM and SDDMM kernels use warp specialization producer-consumer pipeline and tensor memory accelerator for efficient execution. Experiments show competitive performance.},
  booktitle = {Proceedings of the 63rd ACM/IEEE Design Automation Conference},
  articleno = {575},
  numpages = {7},
  keywords = {GPU parallel algorithm, tensor cores, SpMM, SDDMM},
  location = {Long Beach, CA, USA},
  series = {DAC '26}
}

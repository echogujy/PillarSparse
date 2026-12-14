import os
import pytest
import numpy as np
import torch
import scipy.sparse as sp
import scipy.io
import warnings

# Suppress PyTorch Sparse CSR beta warning in pytest
pytestmark = pytest.mark.filterwarnings("ignore:Sparse CSR tensor support is in beta state")

from importlib.util import find_spec

import pillar_sparse as ps
from pillar_sparse import PillarCSRMatrix

requires_native = pytest.mark.skipif(
    find_spec("pillar_sparse.mm_kernel") is None or not torch.version.cuda
    or not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="requires the native SM90 extension and an SM90 GPU",
)

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Helper function to get test matrix
def get_test_matrix(device='cpu', dtype=torch.float32):
    # Generate a random symmetric sparse matrix (size 128x128, density 0.05)
    # with perfectly symmetric arbitrary weights to satisfy autograd transpose assumptions.
    num_nodes = 128
    density = 0.05
    np_dtype = np.float32 if dtype == torch.float32 else np.float64
    
    # Generate random matrix, extract strictly upper triangle, assign random weights,
    # and reflect it to create a perfectly symmetric matrix.
    scipy_matrix = sp.rand(num_nodes, num_nodes, density=density/2, format='csr')
    scipy_matrix = sp.triu(scipy_matrix, k=1)
    scipy_matrix.data = (np.random.rand(scipy_matrix.data.shape[0]) * 1.0 + 0.1).astype(np_dtype)
    scipy_matrix = scipy_matrix + scipy_matrix.T
    
    # Add symmetric diagonal self-loops
    diag_data = (np.random.rand(num_nodes) * 1.0 + 0.1).astype(np_dtype)
    scipy_matrix = scipy_matrix + sp.diags(diag_data, format='csr')
    return scipy_matrix.tocsr()

# Helper to create PyTorch Sparse CSR tensor from SciPy CSR
def to_torch_sparse_csr(scipy_matrix, device='cpu', dtype=torch.float32):
    row_offset = torch.from_numpy(scipy_matrix.indptr).to(torch.int64)
    col_ind = torch.from_numpy(scipy_matrix.indices).to(torch.int64)
    values = torch.from_numpy(scipy_matrix.data).to(dtype)
    return torch.sparse_csr_tensor(
        row_offset, col_ind, values, 
        size=scipy_matrix.shape, 
        device=device
    )

def extract_pcsr_values_from_dense(pcsr_mat, dense_mat):
    device = pcsr_mat.device
    dtype = pcsr_mat.dtype
    values = []
    cpu_block_offsets = pcsr_mat.pcsr_block_offsets.cpu()
    cpu_pillar_metadata = pcsr_mat.pcsr_pillar_metadata.cpu()
    value_offset_bits = 32 - pcsr_mat.block_rows
    
    dense_cpu = dense_mat.cpu()
    for i in range(pcsr_mat.num_row_blocks):
        global_start_row = i * pcsr_mat.block_rows
        pillar_meta_start, val_start = cpu_block_offsets[i]
        pillar_meta_end, val_end = cpu_block_offsets[i+1]
        if pillar_meta_start == pillar_meta_end: continue

        block_pillar_metadata = cpu_pillar_metadata[pillar_meta_start:pillar_meta_end]

        for j in range(block_pillar_metadata.shape[0]):
            col_idx = block_pillar_metadata[j, 0].item()
            packed_info = block_pillar_metadata[j, 1].item()
            bitmap = packed_info >> value_offset_bits

            for local_row in range(pcsr_mat.block_rows):
                if (bitmap >> local_row) & 1:
                    global_row = global_start_row + local_row
                    values.append(dense_cpu[global_row, col_idx].item())
    return torch.tensor(values, device=device, dtype=dtype)

def test_pcsr_matrix_conversion():
    """Verify that PillarCSRMatrix converts to and from scipy/torch formats correctly."""
    devices = ['cpu']
    if torch.cuda.is_available():
        devices.append('cuda:0')

    for device in devices:
        scipy_mat = get_test_matrix(device=device, dtype=torch.float32)
        
        # Test conversion from scipy
        pcsr_mat, _ = PillarCSRMatrix.from_scipy(scipy_mat, block_rows=8, device=device)
        assert pcsr_mat.nnz == scipy_mat.nnz
        assert pcsr_mat.shape == scipy_mat.shape
        
        # Test conversion back to scipy COO
        reconverted_coo = pcsr_mat.to_scipy_coo()
        diff = scipy_mat - reconverted_coo
        assert np.allclose(diff.data, 0, atol=1e-5)

        # Test conversion from torch sparse
        torch_sp_mat = to_torch_sparse_csr(scipy_mat, device=device, dtype=torch.float32)
        pcsr_mat_torch, _ = PillarCSRMatrix.from_torch_sparse(torch_sp_mat, block_rows=8)
        
        # Check components match between scipy path and torch path
        assert torch.equal(pcsr_mat.pcsr_block_offsets, pcsr_mat_torch.pcsr_block_offsets)
        assert torch.equal(pcsr_mat.pcsr_pillar_metadata, pcsr_mat_torch.pcsr_pillar_metadata)
        assert torch.allclose(pcsr_mat.pcsr_values, pcsr_mat_torch.pcsr_values, atol=1e-5)

@requires_native
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_pillar_spmm(dtype):
    """Verify raw CUDA SPMM operator against PyTorch's native sparse MM."""
    device = torch.device('cuda:0')
    scipy_mat = get_test_matrix(device=device, dtype=dtype)
    pcsr_mat, _ = PillarCSRMatrix.from_scipy(scipy_mat, block_rows=8, device=device)
    torch_sp_mat = to_torch_sparse_csr(scipy_mat, device=device, dtype=dtype)

    M = pcsr_mat.shape[0]
    K = 128
    dense_x = torch.randn(M, K, device=device, dtype=dtype)

    # Reference PyTorch SpMM
    ref_out = torch.sparse.mm(torch_sp_mat, dense_x)

    # Pillar SPMM
    pillar_out = ps.pillar_spmm(
        pcsr_mat.pcsr_block_offsets,
        pcsr_mat.pcsr_pillar_metadata,
        pcsr_mat.pcsr_values,
        dense_x
    )

    atol = 1e-2 if dtype == torch.float32 else 1e-10
    rtol = 1e-2 if dtype == torch.float32 else 1e-10
    assert torch.allclose(pillar_out, ref_out, rtol=rtol, atol=atol)

@requires_native
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_pillar_sddmm(dtype):
    """Verify raw CUDA SDDMM operator against dense matrix reference."""
    device = torch.device('cuda:0')
    scipy_mat = get_test_matrix(device=device, dtype=dtype)
    pcsr_mat, _ = PillarCSRMatrix.from_scipy(scipy_mat, block_rows=8, device=device)

    M = pcsr_mat.shape[0]
    K = 128
    dense_x = torch.randn(M, K, device=device, dtype=dtype)
    dense_y = torch.randn(M, K, device=device, dtype=dtype)

    # Reference SDDMM computed via dense operations: A_values * (X @ Y.t())
    dense_a_ref = torch.from_numpy(scipy_mat.toarray()).to(device).to(dtype)
    ref_out_dense = torch.mm(dense_x, dense_y.t()) * dense_a_ref
    
    # Convert reference to PCSR to compare values in block-pillar order
    ref_out_sparse = to_torch_sparse_csr(sp.csr_matrix(ref_out_dense.cpu().numpy()), device=device, dtype=dtype)
    ref_pcsr_mat, _ = PillarCSRMatrix.from_torch_sparse(ref_out_sparse, block_rows=8)

    # Pillar SDDMM
    pillar_out_values = ps.pillar_sddmm(
        pcsr_mat.pcsr_block_offsets,
        pcsr_mat.pcsr_pillar_metadata,
        pcsr_mat.pcsr_values,
        dense_x,
        dense_y
    )

    atol = 1e-2 if dtype == torch.float32 else 1e-10
    rtol = 1e-2 if dtype == torch.float32 else 1e-10
    assert torch.allclose(pillar_out_values, ref_pcsr_mat.pcsr_values, rtol=rtol, atol=atol)

@requires_native
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_pillar_spmv_one(dtype):
    """Verify raw CUDA SPMV operator (with implicit ones vector) against row sums."""
    device = torch.device('cuda:0')
    scipy_mat = get_test_matrix(device=device, dtype=dtype)
    pcsr_mat, _ = PillarCSRMatrix.from_scipy(scipy_mat, block_rows=8, device=device)
    torch_sp_mat = to_torch_sparse_csr(scipy_mat, device=device, dtype=dtype)

    M = pcsr_mat.shape[0]
    ones_vector = torch.ones(M, 1, device=device, dtype=dtype)

    # Reference row sums
    ref_out = torch.sparse.mm(torch_sp_mat, ones_vector)

    # Pillar SPMV One
    pillar_out = torch.zeros(M, 1, device=device, dtype=dtype)
    ps.pillar_spmv_one(
        pcsr_mat.pcsr_block_offsets,
        pcsr_mat.pcsr_pillar_metadata,
        pcsr_mat.pcsr_values,
        pillar_out
    )

    atol = 1e-2 if dtype == torch.float32 else 1e-10
    rtol = 1e-2 if dtype == torch.float32 else 1e-10
    assert torch.allclose(pillar_out, ref_out, rtol=rtol, atol=atol)

@requires_native
def test_gnn_autograd_spmm():
    """Test PyTorch autograd-supported GNN SPMM function (forward & backward passes)."""
    device = torch.device('cuda:0')
    dtype = torch.float32
    scipy_mat = get_test_matrix(device=device, dtype=dtype)
    
    # 1. Build inputs for Pillar SPMM
    pcsr_mat, _ = PillarCSRMatrix.from_scipy(scipy_mat, block_rows=8, device=device)
    M = pcsr_mat.shape[0]
    K = 128
    dense_x_pillar = torch.randn(M, K, device=device, dtype=dtype, requires_grad=True)

    # 2. Build inputs for Reference PyTorch Sparse MM
    # We construct a CSR matrix where only the dense features require grad
    torch_sp_mat = to_torch_sparse_csr(scipy_mat, device=device, dtype=dtype)
    dense_x_ref = dense_x_pillar.clone().detach().requires_grad_(True)

    # 3. Forward Pass
    out_pillar = ps.pillar_sparse_spmm(pcsr_mat, dense_x_pillar)
    out_ref = torch.sparse.mm(torch_sp_mat, dense_x_ref)
    assert torch.allclose(out_pillar, out_ref, rtol=1e-2, atol=1e-2)

    # 4. Backward Pass
    grad_out = torch.randn_like(out_pillar)
    out_pillar.backward(grad_out)
    out_ref.backward(grad_out)

    assert torch.allclose(dense_x_pillar.grad, dense_x_ref.grad, rtol=1e-2, atol=1e-2)

@requires_native
def test_gnn_autograd_spmm_spgrad():
    """Test PyTorch autograd-supported GNN SPMM with sparse gradients (forward & backward)."""
    device = torch.device('cuda:0')
    dtype = torch.float32
    scipy_mat = get_test_matrix(device=device, dtype=dtype)

    pcsr_mat, _ = PillarCSRMatrix.from_scipy(scipy_mat, block_rows=8, device=device)
    # We want gradients w.r.t the sparse matrix values
    pcsr_mat.pcsr_values.requires_grad_(True)
    
    M = pcsr_mat.shape[0]
    K = 128
    dense_x_pillar = torch.randn(M, K, device=device, dtype=dtype, requires_grad=True)

    # Reference PyTorch implementation using a dense matrix to check gradients
    # since PyTorch's standard sparse tensor does not fully support backprop w.r.t values in all layouts
    dense_a_ref = torch.from_numpy(scipy_mat.toarray()).to(device).to(dtype).requires_grad_(True)
    dense_x_ref = dense_x_pillar.clone().detach().requires_grad_(True)

    # Forward Pass
    out_pillar = ps.pillar_sparse_spmm_spgrad(pcsr_mat, dense_x_pillar)
    out_ref = torch.mm(dense_a_ref, dense_x_ref)
    assert torch.allclose(out_pillar, out_ref, rtol=1e-2, atol=1e-2)

    # Backward Pass
    grad_out = torch.randn_like(out_pillar)
    out_pillar.backward(grad_out)
    out_ref.backward(grad_out)

    # Check dense_x gradient
    assert torch.allclose(dense_x_pillar.grad, dense_x_ref.grad, rtol=1e-2, atol=1e-2)

    # Check sparse values gradient
    ref_grad_values_tensor = extract_pcsr_values_from_dense(pcsr_mat, dense_a_ref.grad)
    assert torch.allclose(pcsr_mat.pcsr_values.grad, ref_grad_values_tensor, rtol=1e-2, atol=1e-2)

@requires_native
def test_gnn_autograd_sddmm():
    """Test PyTorch autograd-supported GNN SDDMM function (forward & backward passes)."""
    device = torch.device('cuda:0')
    dtype = torch.float32
    scipy_mat = get_test_matrix(device=device, dtype=dtype)

    pcsr_mat, _ = PillarCSRMatrix.from_scipy(scipy_mat, block_rows=8, device=device)
    pcsr_mat.pcsr_values.requires_grad_(True)

    M = pcsr_mat.shape[0]
    K = 128
    dense_x_pillar = torch.randn(M, K, device=device, dtype=dtype, requires_grad=True)
    dense_y_pillar = torch.randn(M, K, device=device, dtype=dtype, requires_grad=True)

    # Reference using dense matrices
    dense_a_ref = torch.from_numpy(scipy_mat.toarray()).to(device).to(dtype).requires_grad_(True)
    dense_x_ref = dense_x_pillar.clone().detach().requires_grad_(True)
    dense_y_ref = dense_y_pillar.clone().detach().requires_grad_(True)

    # Forward
    out_pillar_values = ps.pillar_sparse_sddmm(pcsr_mat, dense_x_pillar, dense_y_pillar)
    out_ref_dense = torch.mm(dense_x_ref, dense_y_ref.t()) * dense_a_ref

    # Map output pillar values back to dense for easy comparison
    out_pcsr_mat = PillarCSRMatrix(
        shape=pcsr_mat.shape,
        nnz=pcsr_mat.nnz,
        block_rows=pcsr_mat.block_rows,
        device=device,
        dtype=dtype,
        pcsr_block_offsets=pcsr_mat.pcsr_block_offsets,
        pcsr_pillar_metadata=pcsr_mat.pcsr_pillar_metadata,
        pcsr_values=out_pillar_values
    )
    out_pillar_dense = torch.from_numpy(out_pcsr_mat.to_scipy_coo().toarray()).to(device).to(dtype)
    assert torch.allclose(out_pillar_dense, out_ref_dense, rtol=1e-2, atol=1e-2)

    # Backward
    # Map a symmetric random dense matrix to pcsr values for consistent gradient backprop
    grad_out_dense_sym = torch.randn(M, M, device=device, dtype=dtype)
    grad_out_dense_sym = grad_out_dense_sym + grad_out_dense_sym.t()
    grad_out_values = extract_pcsr_values_from_dense(pcsr_mat, grad_out_dense_sym)
    
    # Map grad_out_values to a dense grad_out for the dense reference
    grad_pcsr_mat = PillarCSRMatrix(
        shape=pcsr_mat.shape,
        nnz=pcsr_mat.nnz,
        block_rows=pcsr_mat.block_rows,
        device=device,
        dtype=dtype,
        pcsr_block_offsets=pcsr_mat.pcsr_block_offsets,
        pcsr_pillar_metadata=pcsr_mat.pcsr_pillar_metadata,
        pcsr_values=grad_out_values
    )
    grad_out_dense = torch.from_numpy(grad_pcsr_mat.to_scipy_coo().toarray()).to(device).to(dtype)

    out_pillar_values.backward(grad_out_values)
    out_ref_dense.backward(grad_out_dense)

    # Check dense_x and dense_y gradients
    assert torch.allclose(dense_x_pillar.grad, dense_x_ref.grad, rtol=1e-2, atol=1e-2)
    assert torch.allclose(dense_y_pillar.grad, dense_y_ref.grad, rtol=1e-2, atol=1e-2)

    # Check sparse values gradient
    ref_grad_values_tensor = extract_pcsr_values_from_dense(pcsr_mat, dense_a_ref.grad)
    assert torch.allclose(pcsr_mat.pcsr_values.grad, ref_grad_values_tensor, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(find_spec("pillar_sparse.converter") is None, reason="requires the native converter")
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=requires_native)])
def test_native_converter(device):
    m = get_test_matrix()
    csr = to_torch_sparse_csr(m, device=device)
    native, _ = PillarCSRMatrix.from_torch_sparse(csr, backend="native")
    expected, _ = PillarCSRMatrix.from_scipy(m, device=device)
    for field in ("pcsr_block_offsets", "pcsr_pillar_metadata", "pcsr_values"):
        assert torch.equal(getattr(native, field), getattr(expected, field))

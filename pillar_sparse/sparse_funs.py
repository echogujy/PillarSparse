import torch
from torch.autograd import Function
from pillar_sparse.mm_kernel import pillar_spmm, pillar_sddmm

from .pcsrmat import PillarCSRMatrix

# Only dense grads supported
class PillarSparseSPMM(Function):
    @staticmethod
    def forward(ctx, pillar_offsets: torch.Tensor, pillar_metadata: torch.Tensor, pillar_values: torch.Tensor, dense_x: torch.Tensor):
        dense_out = pillar_spmm(pillar_offsets,
                                pillar_metadata,
                                pillar_values,
                                dense_x)

        ctx.save_for_backward(pillar_offsets, pillar_metadata, pillar_values)
        return dense_out

    @staticmethod
    def backward(ctx, grad_output):
        # Assumes the matrix has been transposed, i.e., spmat_instance is symmetric
        pillar_offsets, pillar_metadata, pillar_values = ctx.saved_tensors

        # A^T * grad_output
        grad_dense_x = pillar_spmm(pillar_offsets,pillar_metadata,
                                   pillar_values, grad_output)


        return None,None,None, grad_dense_x
    
# Both dense and sparse grads supported
class PillarSparseSPMM_FULL(Function):
    @staticmethod
    def forward(ctx,  pillar_offsets: torch.Tensor, pillar_metadata: torch.Tensor, pillar_values: torch.Tensor, dense_x: torch.Tensor):
        dense_out = pillar_spmm(pillar_offsets,
                                pillar_metadata,
                                pillar_values,
                                dense_x)

        ctx.save_for_backward(pillar_offsets, pillar_metadata, pillar_values,dense_x)
        return dense_out

    @staticmethod
    def backward(ctx, grad_output):
        # Assumes the matrix has been transposed, i.e., spmat_instance is symmetric
        pillar_offsets, pillar_metadata, pillar_values,dense_x= ctx.saved_tensors

        # A^T * grad_output
        grad_dense_x = pillar_spmm(pillar_offsets,pillar_metadata,
                                    pillar_values, grad_output)
        # (grad_output * dense_x)
        grad_sparse_a = pillar_sddmm(pillar_offsets,pillar_metadata,
                                    torch.ones_like(pillar_values), grad_output, dense_x) 
        return None,None,grad_sparse_a, grad_dense_x

class PillarSparseSDDMM(Function):
    @staticmethod
    def forward(ctx, pillar_offsets: torch.Tensor, pillar_metadata: torch.Tensor, pillar_values: torch.Tensor, 
                dense_x: torch.Tensor, dense_y: torch.Tensor):

        sparse_out = pillar_sddmm(pillar_offsets,pillar_metadata,pillar_values, dense_x, dense_y)
        ctx.save_for_backward(pillar_offsets,pillar_metadata, pillar_values, dense_x, dense_y)
        return sparse_out

    @staticmethod
    def backward(ctx, grad_sp_output):
        # Assumes the matrix has been transposed, i.e., spmat_instance is symmetric
        pillar_offsets,pillar_metadata, pillar_values, dense_x, dense_y = ctx.saved_tensors

        grad_A_values = pillar_sddmm(pillar_offsets,pillar_metadata,
                                    grad_sp_output, dense_x, dense_y)

        pillar_values = pillar_values * grad_sp_output

        grad_dense_x = pillar_spmm(pillar_offsets,pillar_metadata,
                                    pillar_values, dense_y)
        grad_dense_y = pillar_spmm(pillar_offsets,pillar_metadata,
                                    pillar_values, dense_x)
        
        return None,None,grad_A_values, grad_dense_x, grad_dense_y



def _check_native_block_rows(matrix):
    if matrix.block_rows != 8:
        raise ValueError("Native SM90 operators require PCSR with block_rows=8")


def pillar_sparse_spmm(pillar_csr: PillarCSRMatrix, dense_x: torch.Tensor):
    """
        Autograd supported SPMM with PillarCSRMatrix
    """
    _check_native_block_rows(pillar_csr)
    assert pillar_csr.device == dense_x.device, "Device mismatch between sparse matrix and dense tensor"
    pillar_offsets = pillar_csr.pcsr_block_offsets
    pillar_metadata = pillar_csr.pcsr_pillar_metadata
    pillar_values = pillar_csr.pcsr_values

    return PillarSparseSPMM.apply(pillar_offsets, pillar_metadata, pillar_values, dense_x)

def pillar_sparse_spmm_spgrad(pillar_csr: PillarCSRMatrix, dense_x: torch.Tensor):
    """
        Autograd supported SPMM (with sparse grads) with PillarCSRMatrix
    """
    _check_native_block_rows(pillar_csr)
    assert pillar_csr.device == dense_x.device, "Device mismatch between sparse matrix and dense tensor"
    pillar_offsets = pillar_csr.pcsr_block_offsets
    pillar_metadata = pillar_csr.pcsr_pillar_metadata
    pillar_values = pillar_csr.pcsr_values

    return PillarSparseSPMM_FULL.apply(pillar_offsets, pillar_metadata, pillar_values, dense_x)

def pillar_sparse_sddmm(pillar_csr: PillarCSRMatrix, dense_x: torch.Tensor, dense_y: torch.Tensor):
    """
        Autograd supported SDDMM with PillarCSRMatrix
    """
    _check_native_block_rows(pillar_csr)
    assert pillar_csr.device == dense_x.device == dense_y.device, "Device mismatch between sparse matrix and dense tensor"
    pillar_offsets = pillar_csr.pcsr_block_offsets
    pillar_metadata = pillar_csr.pcsr_pillar_metadata
    pillar_values = pillar_csr.pcsr_values
    if dense_x.shape[1] != dense_y.shape[1]:
        dense_y = dense_y.t().contiguous()

    return PillarSparseSDDMM.apply(pillar_offsets, pillar_metadata, pillar_values, dense_x, dense_y)
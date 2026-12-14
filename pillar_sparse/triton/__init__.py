"""PillarSparse 的 Triton 前向算子，在同一份 PCSR 上执行。

spmm(a, y) 计算稀疏乘稠密。sddmm(a, x, y, weighted=True) 计算原版的
带权采样点积；省略 weighted 时返回存储位置上的点积。两种 SDDMM 均按
pcsr_values 顺序写回。
"""

from ..pcsrmat import (PillarCSRMatrix, value_offset_bits, offset_mask,
                       BLOCK_ROWS, VALUE_OFFSET_BITS, MAX_VALUES_PER_BLOCK)
from .ops import spmm, spmv, sddmm, softmax, log_softmax
from .kernels import (spmm_kernel, spmv_kernel, sddmm_kernel,
                      softmax_dim1_kernel)
from .convert import csr_to_pcsr, from_torch_csr_fast

__all__ = [
    "PillarCSRMatrix",
    "value_offset_bits",
    "offset_mask",
    "BLOCK_ROWS",
    "VALUE_OFFSET_BITS",
    "MAX_VALUES_PER_BLOCK",
    "spmm",
    "spmv",
    "sddmm",
    "softmax",
    "log_softmax",
    "spmm_kernel",
    "spmv_kernel",
    "sddmm_kernel",
    "softmax_dim1_kernel",
    "csr_to_pcsr",
    "from_torch_csr_fast",
]

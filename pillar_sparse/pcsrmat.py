"""
PillarCSR (PCSR) —— 一种面向 Tensor Core 的非结构化稀疏矩阵格式。

设计目标
--------
把矩阵按 ``block_rows`` 行切分为大小固定的 *row block*（行块），块内再按列
把非零元聚合为 *pillar*（柱）。每个 pillar 用一个 32-bit 位图描述"该列在块内
哪几行有非零"，从而在 kernel 里可以用 popcount 前缀和直接定位数值，不需要
逐行扫描。

数据布局
--------
``pcsr_block_offsets``  shape ``(num_row_blocks + 1, 2)``, dtype int32/int64
    CSR 风格的 ``num_row_blocks + 1`` 前缀和。第 ``i`` 行是**第 i 个行块开始时**
    的累计游标::

        [0] = 此前各行块累计的 pillar 数（索引 pcsr_pillar_metadata）
        [1] = 此前各行块累计的非零元数（索引 pcsr_values）

    规定 ``pcsr_block_offsets[0] == [0, 0]``。

``pcsr_pillar_metadata`` shape ``(num_pillars, 2)``, dtype uint32
    第 ``j`` 行描述第 ``j`` 个 pillar::

        [0] = col_idx        —— 该 pillar 对应的全局列号
        [1] = packed_info    —— (bitmap << value_offset_bits) | value_offset

    其中 ``value_offset_bits = 32 - block_rows``::

        高 block_rows 位 : bitmap，bit ``i`` = 块内第 i 行在该列上有非零
        低 value_offset_bits 位 : value_offset = 该 pillar 在本行块内
                                  ``pcsr_values`` 的起始偏移（块内相对）

``pcsr_values`` shape ``(nnz,)``, dtype 与源矩阵一致
    按 ``(行块 → 列升序 → 块内行号升序)`` 排列。

Kernel 中定位第 ``i`` 行、第 ``j`` 个 pillar 的数值::

    bitmap   = packed_info >> value_offset_bits
    if bitmap & (1 << i):
        idx = block_value_offset                 # 该行块之前的所有值
              + (packed_info & offset_mask)      # 该 pillar 在块内的起始偏移
              + popcount(bitmap & ((1 << i) - 1))# 该 pillar 内前面有几个非零
        value = pcsr_values[idx]

存储行高与计算 tile
-------------------
PillarSparse 默认 8 行，Triton 算子也可使用 16 行 PCSR。PCSR 在编码字中
保留 block_rows 个位图位，其余位表示块内起始偏移。两种转换器均检查偏移
是否可表示。Triton 可以补齐计算 tile 的行数，解码始终使用存储行高。
GPU 转换器使用 int32 累计游标，SciPy 转换器还支持 int64 游标。
"""

from __future__ import annotations

from importlib.util import find_spec
import time
import warnings

import numpy as np
import scipy.sparse as sp
import torch

warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state")

_MIN_BLOCK_ROWS = 1
_MAX_BLOCK_ROWS = 31

#: 与原版 SM90 内核使用的存储行高一致。
BLOCK_ROWS = 8
#: 规范的行块大小下，留给 value offset 的位数
VALUE_OFFSET_BITS = 32 - BLOCK_ROWS
#: 默认行高可表示的块内起始偏移数
MAX_VALUES_PER_BLOCK = 1 << VALUE_OFFSET_BITS
#: int32 offsets 能表示的最大累计值数
INT32_MAX = (1 << 31) - 1


def value_offset_bits(block_rows: int) -> int:
    """bitmap 之外留给 value offset 的位数。"""
    return 32 - block_rows


def offset_mask(block_rows: int) -> int:
    """低位 value offset 的掩码。"""
    return (1 << value_offset_bits(block_rows)) - 1


class PillarCSRMatrix:
    """PillarCSR 格式的稀疏矩阵容器（仅存元数据，不含 dense 特征）。

    Attributes:
        shape: ``(rows, cols)``
        nnz: 非零元个数
        block_rows: 每个行块的行数
        num_row_blocks: 行块个数
        dtype: ``pcsr_values`` 的 dtype
        device: 元数据所在设备
        pcsr_block_offsets: ``(num_row_blocks + 1, 2)``
        pcsr_pillar_metadata: ``(num_pillars, 2)`` uint32
        pcsr_values: ``(nnz,)``
    """

    def __init__(self, shape=(0, 0), nnz=0, block_rows=BLOCK_ROWS, dtype=torch.float32,
                 device="cpu", pinned=False,
                 pcsr_block_offsets=None, pcsr_pillar_metadata=None, pcsr_values=None):
        self.shape = tuple(shape)
        self.nnz = int(nnz)
        _check_block_rows(block_rows)
        self.block_rows = int(block_rows)
        self.num_row_blocks = (self.shape[0] + self.block_rows - 1) // self.block_rows
        self.device = pcsr_values.device if pcsr_values is not None else torch.device(device)
        self.pinned = pinned

        self.pcsr_block_offsets = pcsr_block_offsets
        self.pcsr_pillar_metadata = pcsr_pillar_metadata
        self.pcsr_values = pcsr_values
        self.dtype = pcsr_values.dtype if pcsr_values is not None else dtype
        self._values_cache: dict = {}

    # ------------------------------------------------------------------ #
    # 值转换（带缓存）
    # ------------------------------------------------------------------ #
    def values_as(self, dtype: torch.dtype, device=None) -> torch.Tensor:
        """返回转换到 ``dtype`` 的 ``pcsr_values``。

        Kernel 要求稀疏值与稠密矩阵的 dtype 一致；转换开销是 O(nnz)，因此在
        反复 benchmark 时按 ``(dtype, device, 数据指针, 版本号)`` 缓存结果。
        如果原地修改过 ``pcsr_values``，缓存会自动失效。
        """
        v = self.pcsr_values
        if v is None:
            return None
        if device is not None:
            v = v.to(device)
        if v.dtype == dtype:
            return v
        key = (dtype, v.device, v.data_ptr(), getattr(v, "_version", None))
        cached = self._values_cache
        if cached.get("key") == key:
            return cached["val"]
        converted = v.to(dtype)
        self._values_cache = {"key": key, "val": converted}
        return converted

    # ------------------------------------------------------------------ #
    # 构造
    # ------------------------------------------------------------------ #
    @classmethod
    def from_scipy(cls, matrix: sp.spmatrix, block_rows: int = BLOCK_ROWS, device="cpu",
                   offsets_dtype=torch.int32):
        """由 SciPy 稀疏矩阵构造（CPU，纯 Python，复杂度 O(nnz)）。

        Args:
            block_rows: 默认 8（与原版 SM90 编码一致）。
            offsets_dtype: ``pcsr_block_offsets`` 的 dtype。**规范值 int32**；
                仅当 nnz > 2^31 - 1 时才需要 int64（会自动校验，越界时报错）。

        Returns:
            ``(PillarCSRMatrix, elapsed_ms)``
        """
        _check_block_rows(block_rows)
        if offsets_dtype == torch.int32 and matrix.nnz > INT32_MAX:
            raise ValueError(
                f"nnz={matrix.nnz} 超过 int32 能表示的范围（{INT32_MAX}），"
                f"请使用 offsets_dtype=torch.int64")
        if offsets_dtype not in (torch.int32, torch.int64):
            raise ValueError("offsets_dtype 必须是 int32 或 int64")
        t0 = time.time()
        matrix_csr = matrix if isinstance(matrix, sp.csr_matrix) else matrix.tocsr()
        if not matrix_csr.has_canonical_format:
            matrix_csr = matrix_csr.copy()
            matrix_csr.sum_duplicates()
        vob = value_offset_bits(block_rows)
        max_value_offset = 1 << vob
        num_row_blocks = (matrix.shape[0] + block_rows - 1) // block_rows

        block_offsets = [[0, 0]]
        pillar_metadata: list[list[int]] = []
        values: list = []

        indptr, indices, data = matrix_csr.indptr, matrix_csr.indices, matrix_csr.data

        for blk in range(num_row_blocks):
            start_row = blk * block_rows
            end_row = min(start_row + block_rows, matrix.shape[0])

            # 列 -> [(块内行号, 值)]，用 dict 聚合；按列排序后即为 pillar 顺序
            pillars: dict[int, list] = {}
            for r in range(start_row, end_row):
                p0, p1 = indptr[r], indptr[r + 1]
                if p0 == p1:
                    continue
                local_row = r - start_row
                for c, v in zip(indices[p0:p1], data[p0:p1]):
                    pillars.setdefault(int(c), []).append((local_row, v))

            block_values: list = []
            for col_idx in sorted(pillars):
                val_start = len(block_values)
                if val_start >= max_value_offset:
                    raise ValueError(
                        f"行块 {blk} 的非零元偏移 {val_start} 超出 {vob} 位可表示范围"
                        f"（block_rows={block_rows} 时上限 {max_value_offset}）。"
                        f"请减小 nnz/行 或调小 block_rows。"
                    )
                bitmap = 0
                for local_row, v in sorted(pillars[col_idx], key=lambda x: x[0]):
                    bitmap |= 1 << local_row
                    block_values.append(v)
                pillar_metadata.append([col_idx, (bitmap << vob) | val_start])

            values.extend(block_values)
            block_offsets.append([len(pillar_metadata), len(values)])

        t1 = time.time()
        return cls(
            shape=matrix.shape,
            nnz=len(values),
            block_rows=block_rows,
            device=device,
            dtype=torch.from_numpy(np.asarray(values, dtype=matrix_csr.dtype)).dtype,
            pcsr_block_offsets=torch.tensor(block_offsets, dtype=offsets_dtype, device=device),
            pcsr_pillar_metadata=torch.tensor(
                np.asarray(pillar_metadata, dtype=np.uint32).reshape(-1, 2),
                dtype=torch.uint32, device=device),
            pcsr_values=torch.tensor(np.asarray(values, dtype=matrix_csr.dtype), device=device),
        ), (t1 - t0) * 1000.0

    @classmethod
    def from_torch_sparse(cls, matrix: torch.Tensor, block_rows: int = BLOCK_ROWS,
                          backend: str = "auto"):
        """Encode a PyTorch sparse matrix and return (matrix, elapsed_ms).

        auto uses SciPy on CPU and Triton on GPU. With only the original CUDA
        extension installed it can also use the native GPU converter.
        native selects the original compiled converter explicitly.
        """
        _check_block_rows(block_rows)
        csr = matrix.to_sparse_csr()
        if backend == "auto":
            if csr.device.type == "cpu":
                backend = "scipy"
            elif find_spec("triton") is None and find_spec("pillar_sparse.converter") is not None:
                backend = "native"
            else:
                backend = "triton"

        if backend == "scipy":
            data = csr.values().detach().cpu()
            # SciPy needs a supported NumPy dtype to build and canonicalize CSR.
            if data.dtype in (torch.float16, torch.bfloat16):
                data = data.float()
            host = sp.csr_matrix((data.numpy(), csr.col_indices().cpu().numpy(),
                                  csr.crow_indices().cpu().numpy()), shape=tuple(csr.shape))
            result, ms = cls.from_scipy(host, block_rows=block_rows)
            result.pcsr_values = result.pcsr_values.to(csr.dtype)
            result.dtype = csr.dtype
            return result, ms

        if backend == "native":
            from .converter import pcsr_from_torch_csr
            offsets, metadata, values, ms = pcsr_from_torch_csr(
                csr.crow_indices(), csr.col_indices(), csr.values(), block_rows)
            elapsed_ms = ms.item()
        elif backend in ("triton", "torch"):
            if csr.device.type != "cuda":
                raise ValueError(f"backend='{backend}' 需要 CUDA 张量（包括 ROCm）")
            from .triton.convert import csr_to_pcsr
            t0 = time.perf_counter()
            offsets, metadata, values, _ = csr_to_pcsr(
                csr.crow_indices(), csr.col_indices(), csr.values(), *csr.shape,
                block_rows=block_rows, device=csr.device, backend=backend)
            elapsed_ms = (time.perf_counter() - t0) * 1000.
        else:
            raise ValueError(f"未知的转换 backend {backend!r}")

        return cls(shape=tuple(csr.shape), nnz=values.numel(), block_rows=block_rows,
                   device=csr.device, pcsr_block_offsets=offsets,
                   pcsr_pillar_metadata=metadata, pcsr_values=values), elapsed_ms

    # ------------------------------------------------------------------ #
    # 导出 / 校验
    # ------------------------------------------------------------------ #
    @property
    def kernel_offsets(self) -> torch.Tensor:
        """历史内核使用的块末尾游标视图。Triton 主线读取含首行的完整 offsets。"""
        return self.pcsr_block_offsets[1:]

    def to_scipy_coo(self) -> sp.coo_matrix:
        """还原为 SciPy COO（用于和源矩阵逐位校验）。"""
        if self.nnz == 0:
            return sp.coo_matrix(self.shape, dtype=_torch_to_np(self.dtype))

        offsets = self.pcsr_block_offsets.cpu()
        metadata = self.pcsr_pillar_metadata.cpu()
        values = self.pcsr_values.cpu()
        off_mask = offset_mask(self.block_rows)
        vob = value_offset_bits(self.block_rows)

        rows, cols, data = [], [], []
        for blk in range(self.num_row_blocks):
            base_row = blk * self.block_rows
            p_start, v_start = offsets[blk]
            p_end, _ = offsets[blk + 1]
            if p_start == p_end:
                continue
            for j in range(p_start, p_end):
                col_idx = int(metadata[j, 0])
                packed = int(metadata[j, 1])
                val_off = packed & off_mask
                bitmap = packed >> vob
                cursor = 0
                for local_row in range(self.block_rows):
                    if (bitmap >> local_row) & 1:
                        gr = base_row + local_row
                        if gr < self.shape[0]:
                            rows.append(gr)
                            cols.append(col_idx)
                            data.append(values[v_start + val_off + cursor].item())
                            cursor += 1
        return sp.coo_matrix((data, (rows, cols)), shape=self.shape)

    def to_dense(self, device=None) -> torch.Tensor:
        """还原为稠密张量（仅用于小规模校验）。

        设备规则：``device`` 显式给了就用它，否则跟 **values 所在的设备**
        （不要再固定落到 CPU —— 早先版本在这里算出了正确设备却又被
        CPU 上构造的 COO 覆盖掉，``device=`` 参数实际失效）。
        """
        n = self.pcsr_values
        dev = device if device is not None else (
            n.device if n is not None else "cpu")
        coo = self.to_scipy_coo()
        t = torch.sparse_coo_tensor(
            torch.from_numpy(np.stack([coo.row, coo.col])).long(),
            torch.from_numpy(coo.data), self.shape, device=dev)
        return t.to_dense().to(dtype=self.dtype)

    def validate(self) -> None:
        """对元数据做一致性自检（形状、单调性、位图-popcount 一致性）。"""
        off = self.pcsr_block_offsets
        assert off.shape == (self.num_row_blocks + 1, 2), \
            f"block_offsets 形状应为 {(self.num_row_blocks + 1, 2)}，实际 {tuple(off.shape)}"
        assert int(off[0, 0]) == 0 and int(off[0, 1]) == 0, "block_offsets[0] 必须为 [0, 0]"
        assert off[-1, 0].item() == self.pcsr_pillar_metadata.shape[0], "pillar 游标不自洽"
        assert off[-1, 1].item() == self.pcsr_values.shape[0], "value 游标不自洽"
        assert torch.all(off[1:, 0] >= off[:-1, 0]) and torch.all(off[1:, 1] >= off[:-1, 1]), \
            "block_offsets 不是单调递增"
        vob = value_offset_bits(self.block_rows)
        # 注意: torch 的 uint32 不支持 rshift/位统计，先提升到 int64
        # MACA cannot copy a strided uint32 column. Copy the packed pairs first.
        metadata = self.pcsr_pillar_metadata
        if getattr(torch.version, "maca", None) and metadata.is_cuda:
            metadata = metadata.cpu()
        packed = metadata[:, 1].cpu().to(torch.int64)
        bitmap = packed >> vob
        popcnt = torch.tensor([bin(int(b)).count("1") for b in bitmap], dtype=torch.long)
        per_block = (off[1:, 1] - off[:-1, 1]).cpu()
        # 每个行块内 pillar 的 popcount 之和应等于该块的值个数
        cursor = 0
        for blk in range(self.num_row_blocks):
            p_start, p_end = int(off[blk, 0]), int(off[blk + 1, 0])
            s = int(popcnt[p_start:p_end].sum()) if p_end > p_start else 0
            assert s == int(per_block[blk]), \
                f"行块 {blk} popcount 合计 {s} != 值个数 {int(per_block[blk])}"

    # ------------------------------------------------------------------ #
    # 序列化 / 设备
    # ------------------------------------------------------------------ #
    def save(self, path: str) -> None:
        torch.save({
            "shape": self.shape,
            "nnz": self.nnz,
            "block_rows": self.block_rows,
            "dtype": self.dtype,
            "pcsr_block_offsets": self.pcsr_block_offsets,
            "pcsr_pillar_metadata": self.pcsr_pillar_metadata,
            "pcsr_values": self.pcsr_values,
        }, path)

    @classmethod
    def load(cls, path: str, device="cpu") -> "PillarCSRMatrix":
        d = torch.load(path, map_location=device)
        metadata = d["pcsr_pillar_metadata"]
        # The original SciPy encoder stored empty metadata as a length-zero vector.
        if metadata.shape == (0,):
            metadata = metadata.reshape(0, 2)
        return cls(
            shape=d["shape"], nnz=d["nnz"], block_rows=d["block_rows"], dtype=d["dtype"],
            device=device,
            pcsr_block_offsets=d["pcsr_block_offsets"].to(device),
            pcsr_pillar_metadata=metadata.to(device),
            pcsr_values=d["pcsr_values"].to(device),
        )

    def to(self, device) -> "PillarCSRMatrix":
        target = torch.device(device)
        if self.device == target:
            return self
        return PillarCSRMatrix(
            self.shape, self.nnz, self.block_rows, dtype=self.dtype,
            device=target, pinned=False,
            pcsr_block_offsets=self.pcsr_block_offsets.to(target),
            pcsr_pillar_metadata=self.pcsr_pillar_metadata.to(target),
            pcsr_values=self.pcsr_values.to(target),
        )

    def pin_memory(self) -> "PillarCSRMatrix":
        if self.device.type != "cpu" or self.pinned:
            return self
        return PillarCSRMatrix(
            self.shape, self.nnz, self.block_rows, dtype=self.dtype,
            device=self.device, pinned=True,
            pcsr_block_offsets=self.pcsr_block_offsets.pin_memory(),
            pcsr_pillar_metadata=self.pcsr_pillar_metadata.pin_memory(),
            pcsr_values=self.pcsr_values.pin_memory(),
        )

    def __repr__(self) -> str:
        return (f"<PillarCSRMatrix shape={self.shape} nnz={self.nnz} "
                f"block_rows={self.block_rows} "
                f"dtype={self.dtype} device={self.device}"
                f"{', pinned' if self.pinned else ''}>")


def _check_block_rows(block_rows: int) -> None:
    if not _MIN_BLOCK_ROWS <= block_rows <= _MAX_BLOCK_ROWS:
        raise ValueError(f"block_rows 必须在 [{_MIN_BLOCK_ROWS}, {_MAX_BLOCK_ROWS}] 内，"
                         f"实际 {block_rows}")


def _torch_to_np(dtype: torch.dtype):
    return torch.empty(0, dtype=dtype).numpy().dtype

"""TriPillar 的正确性测试：五个算子都对 torch / cuSPARSE 的基线。

约定：所有**数值**对比都在 FP64 或 FP32 口径下比（不用 fp16 当基准），
fp16 只用来验证"能跑且误差在预期量级"。
"""
from unittest.mock import patch

import numpy as np
import pytest
import scipy.sparse as sp
import torch

pytest.importorskip("triton", exc_type=ModuleNotFoundError)

from pillar_sparse.triton import (PillarCSRMatrix, spmm, spmv, sddmm, softmax,
                        log_softmax, csr_to_pcsr, from_torch_csr_fast)

DEV = "cuda:0"
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA or ROCm GPU")


def make_matrix(M, N, npr, seed=0, dtype=np.float32):
    """每行恰好 npr 个非零的随机 CSR（列随机 -> pillar 多为单非零）。"""
    rng = np.random.default_rng(seed)
    rows = np.repeat(np.arange(M), npr)
    cols = rng.integers(0, N, size=M * npr)
    vals = rng.standard_normal(M * npr).astype(dtype)
    o = np.lexsort((cols, rows))
    return sp.csr_matrix((vals[o], (rows[o], cols[o])), shape=(M, N))


def to_torch_csr(m, dtype=torch.float32, device=DEV):
    return torch.sparse_csr_tensor(
        torch.from_numpy(m.indptr.astype(np.int64)).to(device),
        torch.from_numpy(m.indices.astype(np.int64)).to(device),
        torch.from_numpy(m.data).to(device).to(dtype), size=m.shape)


def _spmm_reference(m, dense, dtype):
    # MACA 3.8.2 GPU CSR mm can return NaNs even for finite FP64 inputs.
    # Round the sparse values to the input precision, then accumulate on CPU.
    if getattr(torch.version, "maca", None):
        csr = to_torch_csr(m, dtype=dtype, device="cpu").double()
        return torch.sparse.mm(csr, dense.cpu().double()).to(dense.device)
    return torch.sparse.mm(to_torch_csr(m, dtype=dtype), dense.to(dtype))


def rel(a, b):
    return ((a.double() - b.double()).abs().max()
            / b.abs().max().clamp_min(1e-9)).item()


# --------------------------------------------------------------------------- #
# 格式 / 转换器
# --------------------------------------------------------------------------- #
def test_format_roundtrip():
    m = make_matrix(256, 256, 6, seed=1)
    pcsr, _ = PillarCSRMatrix.from_scipy(m, block_rows=16, device="cpu")
    pcsr.validate()
    assert pcsr.nnz == m.nnz
    assert np.allclose(pcsr.to_scipy_coo().toarray(), m.toarray())


@gpu
def test_converter_triton_matches_torch_backend():
    """两个 backend 必须逐位一致（Triton 原子编码 vs torch scatter）。"""
    m = make_matrix(512, 384, 8, seed=2)
    indptr = torch.from_numpy(m.indptr.astype(np.int64)).to(DEV)
    indices = torch.from_numpy(m.indices.astype(np.int64)).to(DEV)
    values = torch.from_numpy(m.data).to(DEV)
    o1, md1, v1, _ = csr_to_pcsr(indptr, indices, values, *m.shape,
                                 block_rows=16, device=DEV, backend="triton")
    o2, md2, v2, _ = csr_to_pcsr(indptr, indices, values, *m.shape,
                                 block_rows=16, device=DEV, backend="torch")
    assert torch.equal(o1, o2)
    assert torch.equal(md1, md2)
    assert torch.equal(v1, v2)


def test_converter_dedup_and_duplicates():
    """有重复元时也要对（bitmap 用 add 累加，重复时必须先去重）。"""
    rows = np.array([0, 0, 0, 1, 16, 16])
    cols = np.array([5, 5, 7, 5, 3, 3])          # (0,5) 与 (16,3) 各重复一次
    vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float32)
    m = sp.csr_matrix((vals, (rows, cols)), shape=(32, 32))
    pcsr, _ = PillarCSRMatrix.from_scipy(m, block_rows=16, device="cpu")
    pcsr.validate()
    assert pcsr.nnz == 4                          # 去重后
    assert np.allclose(pcsr.to_scipy_coo().toarray(), m.toarray())


# --------------------------------------------------------------------------- #
# SpMM
# --------------------------------------------------------------------------- #
@gpu
def test_spmm_default_and_explicit_tiles():
    m = make_matrix(23, 97, 12)
    a, _ = PillarCSRMatrix.from_scipy(m, block_rows=8, device=DEV)
    y = torch.randn(97, 256, device=DEV)
    sm89 = torch.version.hip is None and torch.cuda.get_device_capability(y.device) == (8, 9)
    # Numerical comparisons alone cannot tell which tile reached the kernel.
    with patch("pillar_sparse.triton.ops.spmm_kernel") as kernel:
        launch = kernel.__getitem__.return_value
        spmm(a, y)
        assert launch.call_args.kwargs["BC"] == (16 if sm89 else 32)
        spmm(a, y, block_cols=64)
        assert launch.call_args.kwargs["BC"] == 64
        spmm(a, y[:, :64])
        assert launch.call_args.kwargs["BC"] == 32
        spmm(a, y, block_dim=64)
        assert launch.call_args.kwargs["BC"] == 32
        spmm(a, y.half())
        assert launch.call_args.kwargs["BC"] == 32
        a16, _ = PillarCSRMatrix.from_scipy(m, block_rows=16, device=DEV)
        spmm(a16, y)
        assert launch.call_args.kwargs["BC"] == 32
        with patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)):
            spmm(a, y)
            assert launch.call_args.kwargs["BC"] == 32


@pytest.mark.parametrize("dt", [torch.float16, torch.float32])
@gpu
def test_spmm_vs_torch(dt):
    m = make_matrix(512, 512, 8, seed=3)
    pcsr, _ = PillarCSRMatrix.from_scipy(m, block_rows=16, device=DEV)
    K = 128
    B = torch.randn(512, K, device=DEV, dtype=dt)
    out = spmm(pcsr, B, block_cols=32, block_dim=64)
    ref = _spmm_reference(m, B, dt)
    tol = 5e-2 if dt == torch.float16 else 1e-4
    assert rel(out, ref) < tol


@gpu
def test_spmm_fp32_default_accuracy():
    """fp32 输入时**默认不能走 tf32**（只有 ~10 位尾数，误差 ~1e-3）。

    我们实测 tf32x3 只慢约 1% 就拿到 ≈fp32 精度，所以把它设成 fp32 的默认值。
    """
    m = make_matrix(512, 512, 8, seed=4)
    pcsr, _ = PillarCSRMatrix.from_scipy(m, block_rows=16, device=DEV)
    B = torch.randn(512, 128, device=DEV)
    ref = _spmm_reference(m, B, torch.float64)

    default = spmm(pcsr, B, block_cols=32, block_dim=64)
    assert rel(default, ref) < 1e-5
    if getattr(torch.version, "maca", None):
        with pytest.raises(ValueError, match="MACA"):
            spmm(pcsr, B, precision="tf32x3")
    elif torch.version.hip:
        with pytest.raises(ValueError, match="ROCm"):
            spmm(pcsr, B, precision="tf32x3")
    else:
        fast = spmm(pcsr, B, block_cols=32, block_dim=64, precision="tf32")
        assert rel(fast, ref) > 1e-5



# --------------------------------------------------------------------------- #
# SpMV
# --------------------------------------------------------------------------- #
@gpu
def test_spmv_vs_torch():
    m = make_matrix(512, 512, 8, seed=5)
    pcsr, _ = PillarCSRMatrix.from_scipy(m, block_rows=16, device=DEV)
    x = torch.randn(512, device=DEV)
    y = spmv(pcsr, x)
    ref = torch.sparse.mm(to_torch_csr(m), x.unsqueeze(1)).squeeze(1)
    assert rel(y, ref) < 1e-4


# --------------------------------------------------------------------------- #
# SDDMM
# --------------------------------------------------------------------------- #
@gpu
def test_sddmm_matches_sampled_addmm():
    """与 torch.sparse.sampled_addmm 的 dense 结果逐元素一致。"""
    M, N, K = 256, 320, 64
    m = make_matrix(M, N, 6, seed=6)
    pcsr, _ = PillarCSRMatrix.from_scipy(m, block_rows=16, device=DEV)
    d1 = torch.randn(M, K, device=DEV)
    d2 = torch.randn(N, K, device=DEV)
    vals = sddmm(pcsr, d1, d2, block_cols=32, block_dim=64)

    # 把 values 按 pcsr 顺序摊回 dense
    rows, cols = _pcsr_rows_cols(pcsr)
    mine = torch.zeros(M, N, device=DEV)
    mine[rows, cols] = vals
    # Keep the MACA sparse reference independent of the device sparse library.
    if getattr(torch.version, "maca", None):
        ref = torch.sparse.sampled_addmm(
            to_torch_csr(m, torch.float64, "cpu"), d1.cpu().double(),
            d2.cpu().double().t().contiguous(), beta=0.0).to_dense().to(DEV)
    else:
        ref = torch.sparse.sampled_addmm(
            to_torch_csr(m), d1, d2.t().contiguous(), beta=0.0).to_dense()
    assert rel(mine, ref) < 1e-4


def _pcsr_rows_cols(pcsr):
    m = pcsr.to_scipy_coo().tocsr()
    out = pcsr.to_scipy_coo().tocoo()
    off = pcsr.pcsr_block_offsets
    nb = off.shape[0] - 1
    cnt = (off[1:, 0] - off[:-1, 0]).cpu().numpy()
    blk = np.repeat(np.arange(nb), cnt)
    packed = pcsr.pcsr_pillar_metadata[:, 1].to(torch.int64).cpu().numpy()
    colp = pcsr.pcsr_pillar_metadata[:, 0].to(torch.int64).cpu().numpy()
    bitmap = (packed >> 16) & 0xFFFF
    rows, cols = [], []
    for p in range(len(bitmap)):
        bm = int(bitmap[p])
        for i2 in range(16):
            if bm & (1 << i2):
                rows.append(int(blk[p]) * 16 + i2)
                cols.append(int(colp[p]))
    del out, m
    return torch.tensor(rows, device=DEV), torch.tensor(cols, device=DEV)


# --------------------------------------------------------------------------- #
# softmax / log_softmax
# --------------------------------------------------------------------------- #
def _torch_sparse_softmax_ref(m, dim, log=False):
    """torch 的参考值。

    ⚠️ ``torch.sparse.softmax`` 只注册在 **COO**（`SparseCPU` / `SparseCUDA`）上，
    **CSR 不行** —— 传 CSR 会报 ``aten::_sparse_softmax`` 对 ``SparseCsrCUDA``
    未实现，报错里能看到的可用后端是 ``[Meta, SparseCPU, SparseCUDA, ...]``。
    所以参考值用 COO 构造（CUDA 上是能跑的，实测 dim=0/1 均可）。
    """
    if not hasattr(torch.sparse, "softmax"):
        pytest.skip("本机 torch 没有 torch.sparse.softmax")
    coo = m.tocoo()
    idx = torch.from_numpy(
        np.stack([coo.row, coo.col]).astype(np.int64)).to(DEV)
    vals = torch.from_numpy(coo.data.astype(np.float32)).to(DEV)
    t = torch.sparse_coo_tensor(idx, vals, coo.shape, device=DEV).coalesce()
    fn = torch.sparse.log_softmax if log else torch.sparse.softmax
    try:
        return fn(t, dim).to_dense()
    except Exception as e:                                  # pragma: no cover
        pytest.skip(f"torch.sparse.softmax 不支持该用例: {e}")


@pytest.mark.parametrize("dim", [0, 1])
@gpu
def test_softmax_matches_torch(dim):
    m = make_matrix(128, 128, 6, seed=7)
    pcsr, _ = PillarCSRMatrix.from_scipy(m, block_rows=16, device=DEV)
    got = softmax(pcsr, dim=dim).to_dense()
    ref = _torch_sparse_softmax_ref(m, dim)
    assert rel(got, ref) < 1e-5


@pytest.mark.parametrize("dim", [0, 1])
@gpu
def test_log_softmax_matches_torch(dim):
    m = make_matrix(128, 128, 6, seed=8)
    pcsr, _ = PillarCSRMatrix.from_scipy(m, block_rows=16, device=DEV)
    got = log_softmax(pcsr, dim=dim).to_dense()
    ref = _torch_sparse_softmax_ref(m, dim, log=True)
    assert rel(got, ref) < 1e-4


@gpu
def test_softmax_rows_sum_to_one():
    """按行 softmax 后，每行的非零项之和应为 1。"""
    m = make_matrix(256, 256, 8, seed=9)
    pcsr, _ = PillarCSRMatrix.from_scipy(m, block_rows=16, device=DEV)
    sm = softmax(pcsr, dim=1)
    d = sm.to_dense()
    sums = d.sum(dim=1)
    nonzero_rows = d.abs().sum(dim=1) > 0
    assert torch.allclose(sums[nonzero_rows], torch.ones_like(sums[nonzero_rows]),
                          atol=1e-5)
    # 稀疏模式必须不变
    assert sm.nnz == pcsr.nnz


@gpu
def test_log_softmax_is_log_of_softmax():
    m = make_matrix(128, 128, 6, seed=10)
    pcsr, _ = PillarCSRMatrix.from_scipy(m, block_rows=16, device=DEV)
    a = softmax(pcsr, dim=1).to_dense()
    b = log_softmax(pcsr, dim=1).to_dense()
    mask = a > 0
    assert rel(torch.log(a[mask]), b[mask]) < 1e-5


# --------------------------------------------------------------------------- #
# 生产路径 / 边界
# --------------------------------------------------------------------------- #
@gpu
def test_from_torch_sparse_path():
    m = make_matrix(256, 256, 6, seed=11)
    mat, stats = from_torch_csr_fast(to_torch_csr(m), block_rows=16)
    mat.validate()
    assert mat.nnz == m.nnz
    assert stats["num_pillars"] > 0


@pytest.mark.parametrize("backend", ["auto", "triton", "torch"])
@gpu
def test_from_torch_sparse_all_gpu_backends(backend):
    """三个 GPU backend 必须都能用，且结果一致（`format.py` 里的映射）。"""
    m = make_matrix(256, 256, 6, seed=12)
    mat, ms = PillarCSRMatrix.from_torch_sparse(
        to_torch_csr(m), block_rows=16, backend=backend)
    mat.validate()
    assert mat.nnz == m.nnz
    assert ms >= 0
    assert np.allclose(mat.to_dense().cpu().numpy(), m.toarray(), atol=1e-5)


def test_explicit_triton_converter_requires_gpu():
    """CPU 张量走 GPU backend 应明确报错，而不是算错。"""
    m = make_matrix(64, 64, 4, seed=13)
    with pytest.raises(ValueError, match="需要 CUDA 张量"):
        PillarCSRMatrix.from_torch_sparse(to_torch_csr(m, device="cpu"),
                                          block_rows=16, backend="triton")


@gpu
def test_edge_cases():
    """空矩阵、单行、M 不是 16 的倍数。"""
    for M, N, npr in [(1, 32, 3), (17, 32, 2), (64, 64, 1)]:
        m = make_matrix(M, N, npr, seed=M)
        pcsr, _ = PillarCSRMatrix.from_scipy(m, block_rows=16, device=DEV)
        pcsr.validate()
        B = torch.randn(N, 32, device=DEV, dtype=torch.float16)
        out = spmm(pcsr, B, block_cols=32, block_dim=32)
        ref = _spmm_reference(m, B, torch.float16)
        assert rel(out, ref) < 5e-2


@gpu
def test_empty_matrix():
    m = sp.csr_matrix((64, 64), dtype=np.float32)
    pcsr, _ = PillarCSRMatrix.from_scipy(m, block_rows=16, device=DEV)
    B = torch.randn(64, 32, device=DEV, dtype=torch.float16)
    out = spmm(pcsr, B, block_cols=32, block_dim=32)
    assert float(out.abs().max()) == 0.0

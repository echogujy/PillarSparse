"""PillarSparse PCSR interoperability and forward operators, independent of its CUDA extension."""
import numpy as np
import pytest
import scipy.sparse as sp
import torch

pytest.importorskip("triton", exc_type=ModuleNotFoundError)

from pillar_sparse.triton import PillarCSRMatrix, sddmm, softmax, spmm, spmv


gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA or ROCm GPU")


@pytest.mark.parametrize("rows", [8, 16])
def test_original_checkpoint(tmp_path, rows):
    # First block has one two-value pillar and one singleton. The middle block is empty.
    # Spell out the original packed words independently of the encoder under test.
    words = {8: [0x81000000, 0x02000002, 0x01000000],
             16: [0x80010000, 0x00020002, 0x00010000]}[rows]
    state = dict(shape=(2 * rows + 1, 5), nnz=4, block_rows=rows, dtype=torch.float32,
                 pcsr_block_offsets=torch.tensor([[0, 0], [2, 3], [2, 3], [3, 4]], dtype=torch.int32),
                 pcsr_pillar_metadata=torch.tensor(list(zip([1, 4, 2], words)), dtype=torch.uint32),
                 pcsr_values=torch.tensor([2., -3., 0., 4.]))
    file = tmp_path / "original.pt"
    torch.save(state, file)
    loaded = PillarCSRMatrix.load(file)
    loaded.validate()
    m = sp.csr_matrix(([2., -3., 0., 4.], ([0, rows-1, 1, 2*rows], [1, 1, 4, 2])),
                      shape=state["shape"], dtype=np.float32)
    encoded, _ = PillarCSRMatrix.from_scipy(m, block_rows=rows)
    for field in ("pcsr_block_offsets", "pcsr_pillar_metadata", "pcsr_values"):
        assert torch.equal(getattr(loaded, field), getattr(encoded, field))
    np.testing.assert_array_equal(loaded.to_scipy_coo().toarray(), m.toarray())


@gpu
@pytest.mark.parametrize("rows", [7, 8, 16, 17])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_weighted_pillar_ops(rows, dtype):
    # Values in PCSR order, including a stored zero, a shared column, a high bitmap
    # bit and an nnz in the last partial block. Empty rows must produce zeros in SpMM.
    M, N, K = 2 * rows + 1, 11, 35
    r = [0, rows - 1, 1, 2 * rows]
    c = [1, 1, 4, 2]
    w = [2., -3., 0., 4.]
    m = sp.csr_matrix((w, (r, c)), shape=(M, N), dtype=np.float32)
    sparse = torch.sparse_csr_tensor(m.indptr, m.indices, m.data, size=m.shape, device="cuda")
    a, _ = PillarCSRMatrix.from_torch_sparse(sparse, block_rows=rows)
    a.validate()
    generator = torch.Generator(device="cuda").manual_seed(341)
    x = torch.randn(M, K, device="cuda", dtype=dtype, generator=generator)
    y = torch.randn(K, N, device="cuda", dtype=dtype, generator=generator).t()
    ref_a = torch.as_tensor(m.toarray(), device="cuda").double()
    # Leave sentinel columns after row ends so an unmasked feature tile is observable.
    guarded = torch.full((M, K + 128), 123., device="cuda")
    actual = spmm(a, y, out=guarded[:, :K])
    torch.testing.assert_close(actual.double(), ref_a @ y.double(), rtol=1e-5, atol=1e-5)
    assert (guarded[:, K:] == 123.).all()
    dots = (x[r].double() * y[c].double()).sum(1).float()
    samples = sddmm(a, x, y, out_dtype=torch.float32)
    torch.testing.assert_close(samples, dots, rtol=1e-5, atol=1e-5)
    scores = sddmm(a, x, y, weighted=True, out_dtype=torch.float32)
    torch.testing.assert_close(scores, dots * a.pcsr_values, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(spmv(a, y[:, 0]), actual[:, 0])
    for dim, groups in [(0, c), (1, r)]:
        expected = torch.empty_like(a.pcsr_values)
        for group in set(groups):
            indices = [i for i, g in enumerate(groups) if g == group]
            expected[indices] = a.pcsr_values[indices].softmax(0)
        torch.testing.assert_close(softmax(a, dim=dim).pcsr_values, expected)


@gpu
@pytest.mark.parametrize("shape,k", [((0, 5), 3), ((7, 0), 9), ((3, 4), 0)])
def test_empty_dimensions(shape, k):
    m = sp.eye(*shape, dtype=np.float32, format="csr")
    a, _ = PillarCSRMatrix.from_scipy(m, block_rows=8, device="cuda")
    x, y = (torch.empty(n, k, device="cuda") for n in shape)
    out = spmm(a, y)
    assert out.shape == (shape[0], k)
    assert (out == 0).all()
    vals = sddmm(a, x, y, weighted=True)
    assert vals.shape == (a.nnz,)
    assert (vals == 0).all()


@gpu
def test_duplicate_weights_and_packed_offset_limit():
    # Construct raw CSR so SciPy does not pre-coalesce the repeated coordinate.
    m = sp.csr_matrix(([1., -1., 3.], [2, 2, 0], [0, 3]), shape=(1, 3), dtype=np.float32)
    host, _ = PillarCSRMatrix.from_scipy(m, block_rows=8)
    a = torch.sparse_csr_tensor(m.indptr, m.indices, m.data, size=m.shape, device="cuda")
    for backend in ("torch", "triton"):
        packed, _ = PillarCSRMatrix.from_torch_sparse(a, block_rows=8, backend=backend)
        assert packed.nnz == host.nnz == 2
        for field in ("pcsr_block_offsets", "pcsr_pillar_metadata", "pcsr_values"):
            assert torch.equal(getattr(host, field), getattr(packed, field).cpu())

    # For 30-row blocks the low two bits allow pillar starts through 3.
    fits = torch.ones(1, 4, device="cuda").to_sparse_csr()
    PillarCSRMatrix.from_torch_sparse(fits, block_rows=30)[0].validate()
    overflow = torch.ones(1, 5, device="cuda").to_sparse_csr()
    with pytest.raises(ValueError, match="偏移"):
        PillarCSRMatrix.from_torch_sparse(overflow, block_rows=30)


@gpu
def test_original_1138_bus_checkpoint():
    """Fixture saved by the original CPU encoder at commit 9690ab5."""
    from pathlib import Path
    from scipy.io import mmread

    data = Path(__file__).parent / "1138_bus"
    m = mmread(data / "1138_bus.mtx").tocsr().astype(np.float32)
    a = PillarCSRMatrix.load(data / "pcsr8-9690ab5.pt", device="cuda")
    csr = torch.sparse_csr_tensor(m.indptr, m.indices, m.data, size=m.shape, device="cuda")
    encoded, _ = PillarCSRMatrix.from_torch_sparse(csr)
    assert a.block_rows == encoded.block_rows == 8
    for field in ("pcsr_block_offsets", "pcsr_pillar_metadata", "pcsr_values"):
        assert torch.equal(getattr(a, field), getattr(encoded, field))

    # Build the reference in source coordinates, then permute its samples to PCSR order.
    coo = m.tocoo()
    order = np.lexsort((coo.row, coo.col, coo.row // 8))
    x = np.random.default_rng(4).standard_normal((m.shape[1], 37)).astype(np.float32)
    features = torch.from_numpy(x).cuda()
    ref = m.astype(np.float64) @ x
    actual = spmm(a, features).cpu().numpy()
    np.testing.assert_allclose(actual, ref, atol=1e-6 * np.abs(ref).max(), rtol=1e-5)
    scores = (x[coo.row].astype(np.float64) * x[coo.col]).sum(1) * coo.data
    actual_scores = sddmm(a, features, features, weighted=True).cpu().numpy()
    np.testing.assert_allclose(actual_scores, scores[order], atol=1e-6 * np.abs(scores).max(), rtol=1e-5)

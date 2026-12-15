"""PCSR conversion regression tests for block and pillar boundaries."""
import numpy as np
import pytest
import scipy.sparse as sp
import torch

pytest.importorskip("triton")
from pillar_sparse.triton import PillarCSRMatrix, csr_to_pcsr

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


@pytest.mark.parametrize("backend", ["triton", "torch"])
@pytest.mark.parametrize("rows", [8, 16])
@pytest.mark.parametrize("tail", [0, 3])
def test_block_offsets_and_duplicates(rows, tail, backend):
    # Empty first, middle and last blocks. The first populated block has
    # unsorted duplicates, a high bitmap bit, and one pillar spanning lanes 255/256.
    m = rows * 5 + tail
    counts = np.zeros(m, dtype=np.int32)
    counts[rows] = 258
    counts[2 * rows - 1] = 1
    counts[3 * rows] = 3
    ptr = np.r_[0, counts.cumsum()]
    col = np.r_[255, np.arange(256), 0, 255, 5, 2, 5].astype(np.int32)
    val = np.arange(len(col), dtype=np.float32) - 30
    a = sp.csr_matrix((val, col, ptr), shape=(m, 300))
    args = [torch.as_tensor(x, device="cuda") for x in (ptr, col, val)]
    out, meta, values, stats = csr_to_pcsr(*args, *a.shape, block_rows=rows,
                                            device="cuda", backend=backend)
    ref, _ = PillarCSRMatrix.from_scipy(a, block_rows=rows)
    assert stats["dedup_removed"] == 3
    assert torch.equal(out.cpu(), ref.pcsr_block_offsets)
    assert torch.equal(meta.cpu(), ref.pcsr_pillar_metadata)
    assert torch.equal(values.cpu(), ref.pcsr_values)


@pytest.mark.parametrize("backend", ["triton", "torch"])
def test_pillar_offset_limit(backend):
    # 30 rows => 2 offset bits. A pillar may begin at 3 but not at 4.
    def convert(last):
        ptr = torch.tensor([0, 4] + [5] * 29, device="cuda")
        col = torch.tensor([0, 1, 2, 3, last], device="cuda")
        val = torch.ones(5, device="cuda")
        return csr_to_pcsr(ptr, col, val, 30, 5, block_rows=30, device="cuda", backend=backend)
    assert convert(3)[1].shape == (4, 2)
    with pytest.raises(ValueError, match="偏移"):
        convert(4)

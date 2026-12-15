"""Run with PILLAR_TEST_DEVICE=cuda, mlu or musa. Also works with unittest."""

import importlib
import os
import unittest

import numpy as np
import scipy.sparse as sp
import torch

try:
    import triton  # noqa: F401
except ImportError as e:
    raise unittest.SkipTest("requires Triton") from e

from pillar_sparse.triton import PillarCSRMatrix, csr_to_pcsr, spmm
from pillar_sparse.triton.configs import spmm_batches, spmm_config


class LaunchLimits(unittest.TestCase):
    def test_mlu_slices(self):
        from types import SimpleNamespace

        mlu = SimpleNamespace(type="mlu")
        self.assertEqual(
            list(spmm_batches(mlu, 65533, 1, 1, 1)), [(0, 65532), (65532, 1)]
        )
        self.assertEqual(
            list(spmm_batches(mlu, 65533, 8, 2, 4)), [(0, 65528), (65528, 5)]
        )
        self.assertEqual(
            list(spmm_batches(mlu, 16385, 0, 1, 4)), [(0, 16383), (16383, 2)]
        )


class GroupedSpMM(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = os.environ.get("PILLAR_TEST_DEVICE", "cuda")
        if cls.dev != "cuda":
            importlib.import_module("torch_" + cls.dev)
        cls.mod = getattr(torch, cls.dev)
        if not cls.mod.is_available():
            raise unittest.SkipTest("requires accelerator")
        if (
            cls.dev == "cuda"
            and not getattr(torch.version, "maca", None)
            and not torch.cuda.is_bf16_supported()
        ):
            raise unittest.SkipTest("requires BF16")

    def pack(self, a):
        src = [torch.from_numpy(t).to(self.dev) for t in (a.indptr, a.indices, a.data)]
        off, meta, val, _ = csr_to_pcsr(
            *src, *a.shape, block_rows=16, device=src[0].device
        )
        host, _ = PillarCSRMatrix.from_scipy(a, block_rows=16)
        self.assertTrue(torch.equal(host.pcsr_block_offsets, off.cpu()))
        self.assertTrue(
            torch.equal(
                host.pcsr_pillar_metadata.view(torch.int32),
                meta.view(torch.int32).cpu(),
            )
        )
        self.assertTrue(torch.equal(host.pcsr_values, val.cpu()))
        return PillarCSRMatrix(
            shape=a.shape,
            nnz=a.nnz,
            block_rows=16,
            pcsr_block_offsets=off,
            pcsr_pillar_metadata=meta,
            pcsr_values=val.bfloat16(),
        )

    def test_edges(self):
        rng = np.random.default_rng(24)
        for m, n in [(1, 1), (16, 32), (129, 33), (257, 257), (319, 531), (382, 71)]:
            vals = rng.standard_normal((m, n), dtype=np.float32)
            if m > 129:
                vals[rng.random((m, n)) > 0.07] = 0
                vals[:128] = 0
                vals[144:176] = 0
                vals[-1, :] = 1
            if m == 382:
                vals.fill(0)
            a = sp.csr_matrix(torch.from_numpy(vals).bfloat16().float().numpy())
            pc = self.pack(a)
            host = torch.from_numpy(
                rng.standard_normal((n, 128), dtype=np.float32)
            ).bfloat16()
            y = host.to(self.dev)
            ref = a.astype("d") @ host.float().numpy()
            out = torch.empty((m, 128), device=self.dev)
            for g in (None, 0, 1, 2, 4, 8):
                with self.subTest(shape=a.shape, group=g):
                    out.fill_(float("nan"))
                    self.assertIs(spmm(pc, y, group_size=g, out=out), out)
                    z = out.cpu().numpy()
                    self.assertTrue(np.isfinite(z).all())
                    self.assertLess(
                        np.abs(z - ref).max() / max(1.0, np.abs(ref).max()), 1e-5
                    )

    def test_dispatch_and_fallback(self):
        a = self.pack(sp.eye(19, format="csr", dtype=np.float32))
        y = torch.ones((19, 128), device=self.dev, dtype=torch.bfloat16)
        z = torch.empty_like(y, dtype=torch.float32)

        def policy(group=None, cols=None, warps=None):
            return spmm_config(a, y, z, torch.float32, group, cols, 128, warps)

        expect = self.dev == "mlu" and "MLU590" in self.mod.get_device_name(0)
        self.assertEqual(policy(), (8, 256, 1) if expect else (0, 32, 4))
        self.assertEqual(policy(0), (0, 32, 4))
        self.assertEqual(policy(cols=64), (0, 64, 4))
        self.assertEqual(policy(warps=2), (0, 32, 2))
        self.assertEqual(policy(2, 64, 2), (2, 64, 2))
        for g in (-1, 3, 16, True):
            with self.assertRaises(ValueError):
                spmm(a, y, group_size=g)
        with self.assertRaises(ValueError):
            spmm(a, y[:, :64], group_size=2)
        with self.assertRaises(ValueError):
            spmm(a, y.float(), group_size=2)
        with self.assertRaises(ValueError):
            spmm(a, y, out=z.t().contiguous().t(), group_size=2)
        np.testing.assert_array_equal(
            spmm(a, y[:, :64]).cpu().numpy(), np.ones((19, 64))
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)

import ctypes as c
from pathlib import Path

import torch

lib = c.CDLL(str(Path(__file__).resolve().with_name("mc_bridge.so")))
P = c.c_void_p
lib.plan_new.argtypes = [c.c_int] * 9 + [P] * 6
lib.plan_new.restype = P
lib.mc_problem.restype = c.c_char_p
for method in ("prep", "run", "size", "free"):
    getattr(lib, "plan_" + method).argtypes = [P]
lib.plan_free.restype = None
lib.plan_size.restype = c.c_size_t


class APIError(RuntimeError):
    pass


class Native:
    handle = None

    def __init__(
        self, rp, ci, v, x, y, op, out_dtype, layout=0, alg=0, preprocess=True
    ):
        sampled = op == "sddmm"
        m, k = x.shape
        n = y.shape[0]
        assert x.dtype == y.dtype == v.dtype and v.dtype in (
            torch.float32,
            torch.bfloat16,
        )
        assert out_dtype in (torch.float32, torch.bfloat16) and y.shape[1] == k
        assert (
            rp.dtype == ci.dtype == torch.int32
            and len(rp) == m + 1
            and len(ci) == len(v)
        )
        assert all(
            t.is_contiguous() and t.is_cuda and t.device == x.device
            for t in (rp, ci, v, x, y)
        )
        if sampled:
            out = torch.empty_like(v, dtype=out_dtype)
            buffers = (rp, ci, out, x, y.T.contiguous() if layout == 2 else y)
        else:
            out = torch.empty(
                (k, m) if layout == 1 else (m, k), device=x.device, dtype=out_dtype
            )
            buffers = (rp, ci, v, y.T.contiguous() if layout else y, out)
            if layout == 1:
                out = out.T
        if sampled and layout == 3:
            buffers = (rp, ci, out, x.T.contiguous(), y.T.contiguous())
        self.padding = []
        if sampled and v.dtype == torch.bfloat16:
            # Check for out-of-range writes and reserve a zero tail for halfword inputs.
            def padded(t):
                if t.dtype != torch.bfloat16:
                    return t
                base = torch.zeros(2 * t.numel() + 256, device=t.device, dtype=t.dtype)
                view = base[: t.numel()].view_as(t)
                view.copy_(t)
                self.padding.append(base[t.numel() :])
                return view

            buffers = (rp, ci, *(padded(t) for t in buffers[2:]))
            out = buffers[2]
        self.buffers = buffers
        self.out = out.zero_()
        self.handle = lib.plan_new(
            int(sampled),
            m,
            n,
            k,
            v.numel(),
            int(v.dtype == torch.bfloat16),
            int(out_dtype == torch.bfloat16),
            layout,
            alg,
            *(t.data_ptr() for t in buffers),
            torch.cuda.current_stream().cuda_stream,
        )
        if not self.handle:
            raise APIError(lib.mc_problem().decode())
        self.size = lib.plan_size(self.handle)
        if preprocess and lib.plan_prep(self.handle):
            raise APIError(lib.mc_problem().decode())

    def __call__(self):
        if lib.plan_run(self.handle):
            raise APIError(lib.mc_problem().decode())
        return self.out

    def close(self):
        if self.handle:
            lib.plan_free(self.handle)
            self.handle = None

    def __del__(self):
        self.close()

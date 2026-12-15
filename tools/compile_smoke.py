"""Compile the PCSR encoder, SpMM and weighted SDDMM for a target without launching them."""
import argparse

from triton import compile as triton_compile
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
import triton.language as tl

from pillar_sparse.triton.convert import _atomic_encode_kernel
from pillar_sparse.triton.kernels import sddmm_kernel, spmm_kernel


def build(kernel, pointers, constants, target):
    signature = {arg: "i32" for arg in kernel.arg_names}
    signature.update(pointers)
    signature.update({arg: "constexpr" for arg in constants})
    src = ASTSource(kernel, signature, constexprs=constants)
    triton_compile(src, target=target)
    print(f"{target.arch} {kernel.__name__} OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    targets = {"sm89": GPUTarget("cuda", 89, 32), "sm90": GPUTarget("cuda", 90, 32),
               "gfx942": GPUTarget("hip", "gfx942", 64), "gfx1100": GPUTarget("hip", "gfx1100", 32)}
    ap.add_argument("target", choices=targets)
    target = targets[ap.parse_args().target]
    build(_atomic_encode_kernel,
          {arg: "*i32" for arg in _atomic_encode_kernel.arg_names if arg.endswith("_ptr")},
          {"VOB": 16, "CHECK": True, "THREADS": 256}, target)
    structure = dict(offsets_ptr="*i32", meta_ptr="*u32")
    fp32_precision = "tf32x3" if target.backend == "cuda" else "ieee"
    for dtype, ptr, precision in [(tl.float16, "*fp16", ""), (tl.float32, "*fp32", fp32_precision)]:
        for rows in (8, 16):
            print(f"  block_rows={rows} dtype={dtype} precision={precision}")
            offset_bits = 32 - rows
            layout = dict(BR=16, BC=32, VOB=offset_bits, LOWMASK=(1 << offset_bits) - 1,
                          IN_DTYPE=dtype, OUT_DTYPE=tl.float32, PREC=precision)
            build(spmm_kernel, dict(structure, values_ptr=ptr, dense_ptr=ptr, out_ptr="*fp32"),
                  dict(layout, BD=128), target)
            build(sddmm_kernel, dict(structure, weights_ptr=ptr, d1_ptr=ptr, d2_ptr=ptr, outv_ptr="*fp32"),
                  dict(layout, BD=64), target)


if __name__ == "__main__":
    main()

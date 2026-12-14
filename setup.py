"""Set PILLARSPARSE_BUILD_CUDA=1 to build the original SM90 extensions."""
import os

from setuptools import setup


def native_extensions():
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0")
    csrc = "pillar_sparse/csrc"
    cxx = ["-g", "-O2", "-std=c++17", "-Wall"]
    nvcc = ["-O2", "-std=c++17"]
    modules = [
        CUDAExtension(
            "pillar_sparse.mm_kernel",
            [f"{csrc}/pillar_sparse_wrapper.cpp", f"{csrc}/pillar_sparse_kernels.cu"],
            extra_compile_args={"cxx": cxx, "nvcc": [*nvcc, "-lineinfo", "--ptxas-options=-v"]},
        ),
        CUDAExtension(
            "pillar_sparse.converter",
            [f"{csrc}/pcsr_converter.cu"],
            extra_compile_args={"cxx": cxx, "nvcc": [*nvcc, "--extended-lambda"]},
        ),
    ]
    return {"ext_modules": modules, "cmdclass": {"build_ext": BuildExtension}}


setup(**(native_extensions() if os.environ.get("PILLARSPARSE_BUILD_CUDA") == "1" else {}))

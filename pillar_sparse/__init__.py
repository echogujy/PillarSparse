"""PillarCSR storage, Triton forward operators, and optional native SM90 APIs."""
from importlib import import_module
from importlib.util import find_spec

from .pcsrmat import PillarCSRMatrix

_NATIVE_MODULES = {
    "pillar_spmm": ".mm_kernel",
    "pillar_sddmm": ".mm_kernel",
    "pillar_spmv_one": ".mm_kernel",
    "pillar_sparse_spmm": ".sparse_funs",
    "pillar_sparse_sddmm": ".sparse_funs",
    "pillar_sparse_spmm_spgrad": ".sparse_funs",
}

__all__ = ["PillarCSRMatrix"]
if find_spec(__name__ + ".mm_kernel") is not None:
    __all__.extend(_NATIVE_MODULES)


def __getattr__(name):
    if name == "triton":
        return import_module(".triton", __name__)
    if name not in _NATIVE_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        value = getattr(import_module(_NATIVE_MODULES[name], __name__), name)
    except ModuleNotFoundError as exc:
        if exc.name != "pillar_sparse.mm_kernel":
            raise
        raise ImportError(
            f"{name} requires the native SM90 extension. Build with "
            "PILLARSPARSE_BUILD_CUDA=1 python -m pip install --no-build-isolation ."
        ) from exc
    globals()[name] = value
    return value

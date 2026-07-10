from setuptools import setup, find_packages
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
import os
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0'  # Set CUDA architectures (9.0 for H100)
# os.environ.setdefault('MAX_JOBS', '8')  # Parallel build jobs
# os.environ.setdefault('CMAKE_GENERATOR', 'Ninja')  # Use Ninja generator
# CUDA installation path (can be overridden with CUDA_HOME or CUDA_PATH)
cuda_home = os.environ.get('CUDA_HOME') or os.environ.get('CUDA_PATH') or '/usr/local/cuda'

setup(
    name='PillarSparse',
    version='0.1.0',
    packages=find_packages(),
    ext_modules=[
        CUDAExtension(
            name='pillar_sparse.mm_kernel',
            sources=[
                'pillar_sparse/csrc/pillar_sparse_wrapper.cpp',
                'pillar_sparse/csrc/pillar_sparse_kernels.cu'
            ],
            include_dirs=['csrc', os.path.join(cuda_home, 'include')],
            library_dirs=[os.path.join(cuda_home, 'lib64')],
            libraries=['cudart'],
            extra_compile_args={
                'cxx': ['-g', '-O2', '-std=c++17', '-Wall'], 
                'nvcc': ['-O2', '-std=c++17', '-lineinfo', '--ptxas-options=-v'] 
            }
        ),

        #  CSR2PCSR
        CUDAExtension(
            name='pillar_sparse.converter',
            sources=["pillar_sparse/csrc/pcsr_converter.cu"],
            extra_compile_args={
                'cxx': ['-g', '-O2', '-std=c++17', '-Wall'],
                'nvcc':['-O2', '-std=c++17', '--extended-lambda']
            }
        ),
    ],
    cmdclass={'build_ext': BuildExtension},
    zip_safe=False,
)

# pip uninstall csrbspmm -y; rm -rf build/ *.egg-info/ dist/;pip install --no-cache-dir --force-reinstall .
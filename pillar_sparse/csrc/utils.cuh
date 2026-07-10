#pragma once

#if defined(__CUDA_MINIMUM_ARCH__) && __CUDA_MINIMUM_ARCH__ < 900
static_assert(false, "Device code is being compiled with older architectures that are incompatible with TMA.");
#endif // __CUDA_MINIMUM_ARCH__

#include <cooperative_groups.h>
#include <stdio.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <mma.h>
#include <cuda/barrier>
#include <cuda/std/utility> // For cuda::std::move
#include <cuda_pipeline.h> // for memcpy_async
#include <cuda/ptx>
#include <type_traits>

using barrier = cuda::barrier<cuda::thread_scope_block>;
namespace cde = cuda::device::experimental;

#ifndef warpSize
constexpr int warpSize = 32;
#endif

#ifndef mmaTileM
constexpr int mmaTileM = 16;
#endif

#ifndef mmaTileN
constexpr int mmaTileN = 8;
#endif

#ifndef mmaTileK4
constexpr int mmaTileK4 = 4;
#endif

#ifndef mmaTileK8
constexpr int mmaTileK8 = 8;
#endif

#ifndef buffer_size
constexpr int buffer_size = 2;
#endif

template<typename T>
struct GetVector2Type {
    using type = T;  // Default: return the same type (for non-scalar types)
};

// Specialization for float
template<>
struct GetVector2Type<float> {
    using type = float2;  // float → float2
};

// Specialization for double
template<>
struct GetVector2Type<double> {
    using type = double2;  // double → double2
};

template<typename T>
struct GetVector4Type {
    using type = T;  // Default: return the same type (for non-scalar types)
};

// Specialization for float
template<>
struct GetVector4Type<float> {
    using type = float4;  // float → float4
};

// Specialization for double
template<>
struct GetVector4Type<double> {
    using type = double4;  // double → double4
};

template <typename CopyType> 
__device__ __forceinline__ void tma_g2s_align(
    CopyType* dst_smem_ptr,
    const CopyType* src_gmem_ptr,
    size_t elements_to_copy,
    barrier& bar)
{
    uint32_t elements_to_copy_aligned_in_byte = elements_to_copy * sizeof(CopyType);
    asm volatile(
        "{\n\t"
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
        "[%0], [%1], %2, [%3];\n\t"
        "mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%3], %2;\n\t"
        "}" ::  
        "l"(__cvta_generic_to_shared(dst_smem_ptr)), 
        "l"(__cvta_generic_to_global(src_gmem_ptr)), 
        "r"(elements_to_copy_aligned_in_byte),
        "l"(__cvta_generic_to_shared(&bar)));
}

template <typename CopyType>
__device__ __forceinline__ void tma_s2g_align(
    CopyType* dst_gmem_ptr,
    CopyType* src_smem_ptr,
    size_t elements_to_copy)
{
    cde::cp_async_bulk_shared_to_global(
            dst_gmem_ptr,
            src_smem_ptr,
            sizeof(CopyType) * elements_to_copy);
            cde::cp_async_bulk_commit_group();
            cde::cp_async_bulk_wait_group_read<0>();
}

template<typename floatT>
__device__ __forceinline__ void mma_m16n8k4(floatT *MatA, floatT *MatB, floatT *MatC) 
{
    floatT *C = MatC;
    if constexpr (std::is_same_v<floatT, float>) {
        int const *A = reinterpret_cast<int const *>(MatA);
        int const *B = reinterpret_cast<int const *>(MatB);
        int a0 = A[0], a1 = A[1], b0 = B[0];
        asm volatile(
            "cvt.rna.tf32.f32 %4, %4;\n"
            "cvt.rna.tf32.f32 %5, %5;\n"
            "cvt.rna.tf32.f32 %6, %6;\n"
            "mma.sync.aligned.m16n8k4.row.col.f32.tf32.tf32.f32"
            "{%0, %1, %2, %3},"
            "{%4, %5},"
            "{%6},"
            "{%0, %1, %2, %3};\n"
            : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+r"(a0), "+r"(a1), "+r"(b0)
        );
    } else if constexpr (std::is_same_v<floatT, double>) {
        double const *A = MatA;
        double const *B = MatB;
        asm volatile(
            "mma.sync.aligned.m16n8k4.row.col.f64.f64.f64.f64"
            "{%0, %1, %2, %3},"
            "{%4, %5},"
            "{%6},"
            "{%0, %1, %2, %3};\n"
            : "+d"(C[0]), "+d"(C[1]), "+d"(C[2]), "+d"(C[3])
            : "d"(A[0]), "d"(A[1]), "d"(B[0]));
    }
}

template<typename floatT>
__device__ __forceinline__ void mma_m16n8k8(floatT *MatA, floatT *MatB, floatT *MatC) 
{
    floatT *C = MatC;
    if constexpr (std::is_same_v<floatT, float>) {
        int const *A = reinterpret_cast<int const *>(MatA);
        int const *B = reinterpret_cast<int const *>(MatB);
        int a0 = A[0], a1 = A[1], a2 = A[2], a3 = A[3], b0 = B[0], b1 = B[1];
        asm volatile(
            "cvt.rna.tf32.f32 %4, %4;\n"
            "cvt.rna.tf32.f32 %5, %5;\n"
            "cvt.rna.tf32.f32 %6, %6;\n"
            "cvt.rna.tf32.f32 %7, %7;\n"
            "cvt.rna.tf32.f32 %8, %8;\n"
            "cvt.rna.tf32.f32 %9, %9;\n"
            "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32"
            "{%0, %1, %2, %3},"
            "{%4, %5, %6, %7},"
            "{%8, %9},"
            "{%0, %1, %2, %3};\n"
            :"+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]),
             "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3), "+r"(b0), "+r"(b1)
        );
    } else if constexpr (std::is_same_v<floatT, double>) {
        double const *A = MatA;
        double const *B = MatB;
        asm volatile(
            "mma.sync.aligned.m16n8k8.row.col.f64.f64.f64.f64"
            "{%0, %1, %2, %3},"
            "{%4, %5, %6, %7},"
            "{%8, %9},"
            "{%0, %1, %2, %3};\n"
            :"+d"(C[0]), "+d"(C[1]), "+d"(C[2]), "+d"(C[3])      // output
            :"d"(A[0]), "d"(A[1]), "d"(A[2]), "d"(A[3]),
            "d"(B[0]), "d"(B[1])
        );
    }
}

template <typename floatT, int mmablocks>
using SpmmKernelFunc = void (*)(const int *__restrict__,
                               const u_int32_t *__restrict__,
                               const floatT *__restrict__,
                               const floatT *__restrict__,
                               floatT *__restrict__,
                               const int, const int);

template <typename floatT, int mmablocks>
using SddmmKernelFunc = void (*)(const int *__restrict__,
                               const u_int32_t *__restrict__,
                               const floatT *__restrict__,
                               const floatT *__restrict__,
                               const floatT *__restrict__,
                               floatT *__restrict__,
                               const int, const int);

template <typename floatT, int mmablocks, int warp_num>
using SpmmKernelBlockFunc = void (*)(const int *__restrict__,
                               const u_int32_t *__restrict__,
                               const floatT *__restrict__,
                               const floatT *__restrict__,
                               floatT *__restrict__,
                               const int, const int);



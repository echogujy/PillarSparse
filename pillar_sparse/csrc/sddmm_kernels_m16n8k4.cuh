#pragma once
#include "utils.cuh"

template <typename floatT, int mmablocks>
__device__ void pcsr_sddmm_producer_k4_1_tma3_pad(
    barrier ready[], barrier filled[],
    floatT bufferB_L[], floatT bufferB_R[],
    uint pillar_info[buffer_size][mmaTileM],
    int2 &offset_start, int2 &offset_end, 
    const int &iter_num, const int &N_B_shift,
    const u_int32_t *__restrict__ pcsr_pillar_metadata,
    const floatT *__restrict__ pcsr_values,
    const floatT *__restrict__ mat_B_l,    // Dense Matrix B left
    const floatT *__restrict__ mat_B_r,                       // Dense Matrix B right
    floatT *pcsr_values_ouput,                       // Output Matrix 
    const int &M, const int &N_dim      // Matrix dimensions
)
{
    int &col_idx = offset_start.x;
    if (threadIdx.x < mmaTileN)
    {
        int row_local = blockIdx.x * mmaTileN + threadIdx.x;
        if (row_local < M)
        {
            tma_g2s_align(&bufferB_L[threadIdx.x * N_B_shift], &mat_B_l[row_local * N_dim], N_dim, filled[0]);
        }
    }
    const uint2 *__restrict__ col_int2 = reinterpret_cast<const uint2 *>(pcsr_pillar_metadata);
    for (int i = 0; i < iter_num; i++)
    {
        ready[ i % buffer_size].arrive_and_wait(); 
        if ( threadIdx.x < mmaTileM)
        {
            uint2 col_pillar_info = (col_idx + threadIdx.x < offset_end.x) ? col_int2[col_idx + threadIdx.x] : make_uint2(0, 0);
            pillar_info[i % buffer_size][threadIdx.x] = col_pillar_info.y;
            int buff_idx_shift = (i % buffer_size) * mmaTileM * N_B_shift + threadIdx.x * N_B_shift;
            tma_g2s_align(&bufferB_R[buff_idx_shift], &mat_B_r[col_pillar_info.x * N_dim], N_dim, filled[ i % buffer_size]);
        }
        col_idx += mmaTileM;
        (void)filled[ i % buffer_size].arrive();
    }
}

template <typename floatT, int mmablocks>
__device__ void pcsr_sddmm_consumer_k4_1_tma3_pad(
    barrier ready[], barrier filled[],
    floatT bufferB_L[], floatT bufferB_R[],
    uint pillar_info[buffer_size][mmaTileM],
    const int &iter_num, const int &N_B_shift,
    const int &value_offset,
    const floatT *__restrict__ pcsr_values,
    floatT *pcsr_values_ouput,                       // Output Matrix 
    const int &M, const int &N_dim      // Matrix dimensions
)
{
    constexpr int warpTileTN_N = mmaTileK4 * mmablocks; 
    
    for (int i = 0; i < min(buffer_size, iter_num); ++i)
    {
        (void)ready[i].arrive();
    }

    const int groupID = threadIdx.x >> 2; // MMA row group (0-7)
    const int threadID_in_group = threadIdx.x % 4;

    floatT fragB_L[mmablocks][1] = {{static_cast<floatT>(0.0)}};
    floatT fragB_R[mmablocks][2] = {{static_cast<floatT>(0.0)}};

    for (int i = 0; i < iter_num; ++i)
    {
        filled[i % buffer_size].arrive_and_wait();
        floatT fragA[4] = {static_cast<floatT>(0.0)};
        if (i == 0)
        {
            int buff_idx = groupID * N_B_shift + threadIdx.y * warpTileTN_N  + threadID_in_group;
            for (int j = 0; j < mmablocks; j++)
            {
                fragB_L[j][0] = bufferB_L[buff_idx + j * mmaTileK4];
            }
        }

        int buff_idx_shift = (i % buffer_size) * mmaTileM * N_B_shift + groupID * N_B_shift + threadIdx.y * warpTileTN_N + threadID_in_group;
        #pragma unroll mmablocks
        for (int j = 0; j < mmablocks; j++)
        {
            fragB_R[j][0] = bufferB_R[buff_idx_shift + j * mmaTileK4];
            fragB_R[j][1] = bufferB_R[buff_idx_shift + j * mmaTileK4 + 8 * N_B_shift];
            mma_m16n8k4<floatT>(fragB_R[j], fragB_L[j], fragA);
        }
        uint col_bitmap_1 = pillar_info[i % buffer_size][groupID];
        uint col_bitmap_2 = pillar_info[i % buffer_size][groupID + 8];
        const int pos_bits_1 = col_bitmap_1 >> 24;
        const int pos_bits_2 = col_bitmap_2 >> 24;
        if (pos_bits_1 & (1 << (2 * threadID_in_group)))
        {
            int offset_i = value_offset + (col_bitmap_1 & 0x00FFFFFF) + __popc(pos_bits_1 & ((1 << (2 * threadID_in_group)) - 1));
            atomicAdd(&pcsr_values_ouput[offset_i], fragA[0] * pcsr_values[offset_i]);
        }
        if (pos_bits_1 & (1 << (2 * threadID_in_group + 1)))
        {
            int offset_i = value_offset + (col_bitmap_1 & 0x00FFFFFF) + __popc(pos_bits_1 & ((1 << (2 * threadID_in_group + 1)) - 1));
            atomicAdd(&pcsr_values_ouput[offset_i], fragA[1] * pcsr_values[offset_i]);
        }
        if (pos_bits_2 & (1 << (2 * threadID_in_group)))
        {
            int offset_i = value_offset + (col_bitmap_2 & 0x00FFFFFF) + __popc(pos_bits_2 & ((1 << (2 * threadID_in_group)) - 1));
            atomicAdd(&pcsr_values_ouput[offset_i], fragA[2] * pcsr_values[offset_i]);
        }
        if (pos_bits_2 & (1 << (2 * threadID_in_group + 1)))
        {
            int offset_i = value_offset + (col_bitmap_2 & 0x00FFFFFF) + __popc(pos_bits_2 & ((1 << (2 * threadID_in_group + 1)) - 1));
            atomicAdd(&pcsr_values_ouput[offset_i], fragA[3] * pcsr_values[offset_i]);
        }
        (void)ready[i % buffer_size].arrive();
    }
}

template <typename floatT, int mmablocks>
__global__ void sddmm_pcsr_kernel_m16n8k4_ws_basic_padN(
    const int *__restrict__ pcsr_block_offsets,
    const u_int32_t *__restrict__ pcsr_pillar_metadata,
    const floatT *__restrict__ pcsr_values,
    const floatT *__restrict__ mat_B_l,    // Dense Matrix B left
    const floatT *__restrict__ mat_B_r,                       // Dense Matrix B right
    floatT *pcsr_values_ouput,                       // Output Matrix 
    const int M, const int N_dim    // Matrix dimensions
)
{
    constexpr int warpTileTN_N = mmaTileK4 * mmablocks; 
    const int numConsumerWarps = blockDim.y - 1;
    const int N_B_shift = (numConsumerWarps * warpTileTN_N + mmaTileN);
    extern __shared__  float4 shared_mem[]; // alignas(16)

    //  [2][mmaTileM][numConsumerWarps * warpTileTN_N / N_B_shift]
    floatT *shared_B_right_tile = reinterpret_cast<floatT *>(shared_mem);  

    //  [mmaTileN][numConsumerWarps * warpTileTN_N / Ndims]  // This does not require a double buffer; single use is sufficient
    floatT *shared_B_left_tile = shared_B_right_tile + buffer_size * mmaTileM * N_B_shift;  

    __shared__ uint pillar_info[buffer_size][mmaTileM];

    // barrier
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ barrier bar_list[2 * buffer_size];
    if (threadIdx.x < 2 * buffer_size && threadIdx.y == 0)
    {
        init(bar_list + threadIdx.x, blockDim.x * blockDim.y * blockDim.z);
    }
    __syncthreads();

    int2 offset_start = reinterpret_cast<const int2 *>(pcsr_block_offsets)[blockIdx.x];
    int2 offset_end = reinterpret_cast<const int2 *>(pcsr_block_offsets)[blockIdx.x + 1];
    const int iter_num = (offset_end.x - offset_start.x + mmaTileM - 1) / mmaTileM;
    if (threadIdx.y == blockDim.y - 1) // Producer
    {
        pcsr_sddmm_producer_k4_1_tma3_pad<floatT, mmablocks>(bar_list, bar_list + buffer_size, shared_B_left_tile, shared_B_right_tile, 
            pillar_info, offset_start, offset_end, iter_num, N_B_shift, pcsr_pillar_metadata, pcsr_values, mat_B_l, mat_B_r, pcsr_values_ouput, M, N_dim);
    }
    else    // Consumer
    {
        pcsr_sddmm_consumer_k4_1_tma3_pad<floatT, mmablocks>(bar_list, bar_list + buffer_size, shared_B_left_tile, shared_B_right_tile,
            pillar_info, iter_num, N_B_shift, offset_start.y, pcsr_values, pcsr_values_ouput, M, N_dim);
    }
}

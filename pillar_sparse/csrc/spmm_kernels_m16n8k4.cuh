#pragma once
#include "utils.cuh"






template <typename floatT, int mmablocks>
__device__ void pcsr_producer_k4_tma_shfl(
    barrier ready[], barrier filled[],
    floatT bufferA[][mmaTileN][mmaTileK4], floatT bufferB[],
    int2 &offset_start, int2 &offset_end, 
    const int &iter_num, const int &N_B_shift,
    const u_int32_t *__restrict__ pcsr_pillar_metadata,
    const floatT *__restrict__ pcsr_values,
    const floatT *__restrict__ mat_B, // Dense Matrix B
    const int &M, const int &N_dim      // Matrix dimensions
)
{

    const int groupID = threadIdx.x >> 2; // MMA row group (0-7)
    const int threadID_in_group = threadIdx.x % 4;
    int &col_idx = offset_start.x;
    int &value_offset = offset_start.y;

    const uint2 *__restrict__ col_int2 = reinterpret_cast<const uint2 *>(pcsr_pillar_metadata);
    uint2 pcsr_info_store = (col_idx + threadIdx.x < offset_end.x) ? col_int2[col_idx + threadIdx.x] : make_uint2(0, 0);
    col_idx += min(blockDim.x, offset_end.x - col_idx);


    for (int i = 0; i < iter_num; i++)
    {
        ready[ i % buffer_size].arrive_and_wait(); 

        u_int32_t pcsr_info_y = __shfl_sync(0xffffffff, pcsr_info_store.y, ( i % 8) * 4 + threadID_in_group);

        const int pos_bits = pcsr_info_y >> 24;
        const int offset_nnz = value_offset + (pcsr_info_y & 0x00FFFFFF);
        __pipeline_memcpy_async(&bufferA[i % buffer_size][groupID][threadID_in_group],
            &pcsr_values[offset_nnz + __popc(pos_bits & ((1 << groupID) - 1))],
            sizeof(floatT), (pos_bits & (1 << groupID)) ? 0 : sizeof(floatT));
        __pipeline_arrive_on(reinterpret_cast<uint64_t *>(&filled[i % buffer_size]));

        if (groupID == i % 8 && pcsr_info_y != 0)
        {
            tma_g2s_align(
                &bufferB[(i % buffer_size) * mmaTileK4 * N_B_shift + threadID_in_group * N_B_shift],
                &mat_B[pcsr_info_store.x * N_dim],
                N_dim,
                filled[i % buffer_size]);
        }

        if ((i+1) % 8 == 0)
        {
            pcsr_info_store = (col_idx + threadIdx.x   < offset_end.x) ? col_int2[col_idx +  threadIdx.x] : make_uint2(0, 0);
            col_idx += min(blockDim.x, offset_end.x - col_idx);
        }
        (void)filled[ i % buffer_size].arrive();
    }
}



template <typename floatT, int mmablocks>
__device__ void pcsr_consumer_k4_ilp(
    barrier ready[], barrier filled[],
    floatT bufferA[][mmaTileN][mmaTileK4], floatT bufferB[], 
    const int &iter_num, const int &N_B_shift,
    floatT *__restrict__ mat_C, // Dense Matrix C
    const int &M, const int &N_dim      // Matrix dimensions
)
{
    constexpr int warpTileTN_N = mmablocks * mmaTileM;
    
 
    for (int i = 0; i < min(buffer_size, iter_num); ++i)
    {
        (void)ready[i].arrive();
    }

    const int groupID = threadIdx.x >> 2; // MMA row group (0-7)
    const int threadID_in_group = threadIdx.x % 4;

    floatT TfragC[mmablocks][4] = {{static_cast<floatT>(0.0)}};
    floatT TfragB[2][2] = {{static_cast<floatT>(0.0)}};
    floatT TfragA[1] = {static_cast<floatT>(0.0)};

    for (int i = 0; i < iter_num; ++i)
    {
        filled[i % buffer_size].arrive_and_wait();

        TfragA[0] = bufferA[i % buffer_size][groupID][threadID_in_group];

        int buff_idx_shift = (i % buffer_size) * mmaTileK4 * N_B_shift + threadID_in_group * N_B_shift + threadIdx.y * warpTileTN_N + groupID;

        TfragB[0][0] = bufferB[buff_idx_shift]; TfragB[0][1] = bufferB[buff_idx_shift + 8];
        #pragma unroll mmablocks - 1
        for (int j = 0; j < mmablocks -1; j++)
        {
            TfragB[(j + 1) % 2][0] = bufferB[buff_idx_shift + (j + 1) * mmaTileM];
            TfragB[(j + 1) % 2][1] = bufferB[buff_idx_shift + (j + 1) * mmaTileM + 8];
            mma_m16n8k4<floatT>(TfragB[j % 2], TfragA, TfragC[j]);
        }
        mma_m16n8k4<floatT>(TfragB[(mmablocks - 1) % 2], TfragA, TfragC[mmablocks - 1]);
        (void)ready[i % buffer_size].arrive();
    }

    int row_local = blockIdx.x * mmaTileN + threadID_in_group * 2;
    
    #pragma unroll mmablocks
    for (int i = 0; i < mmablocks; i++)
    {
        int col_local = threadIdx.y * warpTileTN_N + i * mmaTileM + groupID; 
        if (row_local < M && col_local < N_dim)
        {
            mat_C[row_local * N_dim + col_local] = TfragC[i][0];

            if (col_local + 8 < N_dim)
                mat_C[row_local * N_dim + col_local + 8] = TfragC[i][2];
        }
        if (row_local + 1 < M && col_local < N_dim)
        {
            mat_C[(row_local + 1) * N_dim + col_local] = TfragC[i][1];
            if (col_local + 8 < N_dim)
                mat_C[(row_local + 1) * N_dim + col_local + 8] = TfragC[i][3];
        }
    }
}

template <typename floatT, int mmablocks>
__global__ void spmm_pcsr_kernel_m16n8k4_ws_tma_padN_shfl_ilp(
    const int *__restrict__ pcsr_block_offsets,
    const u_int32_t *__restrict__ pcsr_pillar_metadata,
    const floatT *__restrict__ pcsr_values,
    const floatT *__restrict__ mat_B,    // Dense Matrix B
    floatT *mat_C,                       // Output Matrix C
    const int M, const int N_dim    // Matrix dimensions
)
{
    extern __shared__  float4 shared_mem[]; // alignas(16)
    floatT *shared_B_tile = reinterpret_cast<floatT *>(shared_mem);  //  [2][mmaTileK4][numConsumerWarps * warpTileTN_N]
    __shared__ alignas(16) floatT shared_A_tile[buffer_size][mmaTileN][mmaTileK4];

    // barrier
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ barrier bar_list[2 * buffer_size];
    if (threadIdx.x < 2 * buffer_size && threadIdx.y == 0)
    {
        init(bar_list + threadIdx.x, blockDim.x * blockDim.y * blockDim.z);
    }
    __syncthreads();

    // constexpr int warpTileTN_N = mmablocks * mmaTileM;
    const int N_B_shift = (blockDim.y - 1) * mmablocks * mmaTileM + mmaTileN;
    int2 offset_start = reinterpret_cast<const int2 *>(pcsr_block_offsets)[blockIdx.x];
    int2 offset_end = reinterpret_cast<const int2 *>(pcsr_block_offsets)[blockIdx.x + 1];
    const int iter_num = (offset_end.x - offset_start.x + mmaTileK4 - 1) / mmaTileK4;
    if (threadIdx.y == blockDim.y - 1) // Producer
    {
        pcsr_producer_k4_tma_shfl<floatT, mmablocks>(bar_list, bar_list + buffer_size, shared_A_tile, shared_B_tile, 
            offset_start, offset_end, iter_num, N_B_shift, pcsr_pillar_metadata, pcsr_values, mat_B, M, N_dim);
    }
    else    // Consumer
    {
        pcsr_consumer_k4_ilp<floatT, mmablocks>(bar_list, bar_list + buffer_size, shared_A_tile, shared_B_tile,
            iter_num, N_B_shift, mat_C, M, N_dim);
    }
}


// spmv for softmax (stable by minus max)
template <typename floatT>
__global__ void spmv_pcsr_kernel_m16n8k4_minus(
    const int *__restrict__ pcsr_block_offsets,
    const u_int32_t *__restrict__ pcsr_pillar_metadata,
    const floatT *__restrict__ pcsr_values,
    floatT * out_values,
    bool minus,
    const floatT *__restrict__ value_minus,    // Dense Matrix B
    const int M   // Matrix dimensions
)
{
    // --- Thread and Block Identification ---
    const int block_row_idx = blockIdx.x;
    // const int warp_id = threadIdx.y;
    // const int warp_num = blockDim.y;
    const int lane_id = threadIdx.x % warpSize;
    const int groupID = lane_id >> 2; // MMA row group (0-7)
    const int threadID_in_group = lane_id % 4;

    floatT TfragC[4] = {static_cast<floatT>(0.0)};
    floatT fragB_one[2] = {static_cast<floatT>(1.0)};
    floatT TfragA[1] = {{static_cast<floatT>(0.0)}};

    floatT A_edge_max = static_cast<floatT>(0.0);
    // if minus
    if (minus)
    {
        A_edge_max = value_minus[block_row_idx * mmaTileN + groupID];
    }

    // --- Data Pointers and Offsets ---
    const int2 *__restrict__ offset2 = reinterpret_cast<const int2 *>(pcsr_block_offsets);
    const uint2 *__restrict__ col_int2 = reinterpret_cast<const uint2 *>(pcsr_pillar_metadata);
    int2 offset_start = offset2[block_row_idx];
    const int2 offset_end = offset2[block_row_idx + 1];
    int &col_idx = offset_start.x;
    int &value_offset = offset_start.y;

    while (col_idx < offset_end.x)
    {
        uint2 pcsr_info = (col_idx + threadID_in_group < offset_end.x) ? col_int2[col_idx + threadID_in_group] : make_uint2(0, 0);
        const int pos_bits = pcsr_info.y >> 24;
        const int offset_nnz = value_offset + (pcsr_info.y & 0x00FFFFFF);
        TfragA[0] = (pos_bits & (1 << groupID)) ? pcsr_values[offset_nnz + __popc(pos_bits & ((1 << groupID) - 1))] : static_cast<floatT>(0.0);
        TfragA[0] = TfragA[0] - A_edge_max; // minus
        mma_m16n8k4<floatT>(fragB_one, TfragA, TfragC);
        col_idx += mmaTileK4;
    }
    int row_local = block_row_idx * mmaTileN + threadID_in_group * 2;
    if (groupID == 0)
    {
        if (row_local < M)  
        {
            out_values[row_local] = TfragC[0];
        }
        if (row_local + 1 < M)  
        {
            out_values[row_local + 1] = TfragC[1];
        }
    }
}
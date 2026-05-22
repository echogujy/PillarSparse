#include "utils.cuh"
#include "spmm_kernels_m16n8k4.cuh"
#include "sddmm_kernels_m16n8k4.cuh"
#include "launcher.h"
#include <vector>
#include <numeric>
#include <cuda_runtime.h>
#include <ATen/Dispatch.h>

torch::Tensor pillar_spmm(
    torch::Tensor &d_pcsr_block_offsets,
    torch::Tensor &d_pcsr_pillar_metadata,
    torch::Tensor &d_pcsr_values,
    torch::Tensor &dense_mat_input,
    torch::optional<torch::Tensor> dense_mat_output)
{
    // Get matrix properties
    int num_nodes = dense_mat_input.size(0);
    int feature_dim = dense_mat_input.size(1);
    int numBlocks = d_pcsr_block_offsets.size(0) - 1;

    // Create output tensor if not provided
    torch::Tensor output;
    if (dense_mat_output.has_value()) {
        output = dense_mat_output.value();
    } else {
        output = torch::empty({num_nodes, feature_dim}, dense_mat_input.options());
    }

    // Kernel launch configurations
    constexpr int mmablocks = 4;
    int warpTileTN_N = mmaTileM * mmablocks; 
    int numConsumerWarp = (feature_dim + warpTileTN_N - 1) / warpTileTN_N;
    dim3 grid_size(numBlocks, 1, 1);
    dim3 block_size(warpSize, numConsumerWarp+1, 1);
    
    AT_DISPATCH_FLOATING_TYPES(dense_mat_input.scalar_type(), "pillar_spmm", [&] {
        // Inside this lambda, `scalar_t` will be either `float` or `double`
        // based on dense_mat_input's dtype.
        int shared_mem_size = buffer_size * mmaTileK4 * (numConsumerWarp * warpTileTN_N + mmaTileM) * sizeof(scalar_t);
        // for large feat dim
        CHECK_CUDA_ERROR(cudaFuncSetAttribute(
            spmm_pcsr_kernel_m16n8k4_ws_tma_padN_shfl_ilp<scalar_t, mmablocks>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            shared_mem_size
        ));
        spmm_pcsr_kernel_m16n8k4_ws_tma_padN_shfl_ilp<scalar_t, mmablocks><<<grid_size, block_size, shared_mem_size>>>
                   (d_pcsr_block_offsets.data_ptr<int>(),
                    d_pcsr_pillar_metadata.data_ptr<uint32_t>(),
                    d_pcsr_values.data_ptr<scalar_t>(),
                    dense_mat_input.data_ptr<scalar_t>(),
                    output.data_ptr<scalar_t>(),
                    num_nodes,
                    feature_dim);
    });
    return output;
}

torch::Tensor pillar_sddmm(
    torch::Tensor &d_pcsr_block_offsets,
    torch::Tensor &d_pcsr_pillar_metadata,
    torch::Tensor &d_pcsr_values,
    torch::Tensor &dense_mat_input_1,
    torch::Tensor &dense_mat_input_2,
    torch::optional<torch::Tensor> d_pcsr_values_output)
{
    // Get matrix properties
    int num_nodes = dense_mat_input_1.size(0);
    int feature_dim = dense_mat_input_1.size(1);
    int numBlocks = d_pcsr_block_offsets.size(0) - 1;

    torch::Tensor output;
    if (d_pcsr_values_output.has_value()) {
        output = d_pcsr_values_output.value();
        // fill with 0
        output.fill_(0);
    } else {
        output = torch::zeros_like(d_pcsr_values);
    }

    // Kernel launch configurations
    constexpr int mmablocks = 16;
    constexpr int warpTileTN_N = mmaTileK4 * mmablocks; 
    int numConsumerWarp = (feature_dim + warpTileTN_N - 1) / warpTileTN_N;
    
    dim3 grid_size(numBlocks, 1, 1);
    dim3 block_size(warpSize, numConsumerWarp+1, 1);

    AT_DISPATCH_FLOATING_TYPES(dense_mat_input_1.scalar_type(), "pillar_sddmm", [&] {
        // Inside this lambda, `scalar_t` will be either `float` or `double`
        // based on dense_mat_input's dtype.
        int shared_mem_size = (mmaTileN + buffer_size * mmaTileM) * (numConsumerWarp * warpTileTN_N + mmaTileN) * sizeof(scalar_t);
       
        CHECK_CUDA_ERROR(cudaFuncSetAttribute(
                sddmm_pcsr_kernel_m16n8k4_ws_basic_padN<scalar_t, mmablocks>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                shared_mem_size
            ));
        sddmm_pcsr_kernel_m16n8k4_ws_basic_padN<scalar_t, mmablocks><<<grid_size, block_size, shared_mem_size>>>(
            d_pcsr_block_offsets.data_ptr<int>(),
            d_pcsr_pillar_metadata.data_ptr<uint32_t>(),
            d_pcsr_values.data_ptr<scalar_t>(),
            dense_mat_input_1.data_ptr<scalar_t>(),
            dense_mat_input_2.data_ptr<scalar_t>(),
            output.data_ptr<scalar_t>(),
            num_nodes,
            feature_dim
        );
    });
    return output;
}

torch::Tensor pillar_spmv_one(
    torch::Tensor &d_pcsr_block_offsets,
    torch::Tensor &d_pcsr_pillar_metadata,
    torch::Tensor &d_pcsr_values,
    torch::Tensor &output)
{
    // Get matrix properties
    int num_nodes = output.size(0);
    int numBlocks = d_pcsr_block_offsets.size(0) - 1;

    // Kernel launch configurations
    dim3 grid_size(numBlocks, 1, 1);
    dim3 block_size(warpSize, 1, 1);

    AT_DISPATCH_FLOATING_TYPES(output.scalar_type(), "pillar_spmv_one", [&] {
        spmv_pcsr_kernel_m16n8k4_minus<scalar_t><<<grid_size, block_size>>>(
            d_pcsr_block_offsets.data_ptr<int>(),
            d_pcsr_pillar_metadata.data_ptr<uint32_t>(),
            d_pcsr_values.data_ptr<scalar_t>(),
            output.data_ptr<scalar_t>(),
            false, nullptr, num_nodes);
    });
    return output;
}

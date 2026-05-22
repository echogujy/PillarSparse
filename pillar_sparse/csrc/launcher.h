#pragma once
#include <torch/extension.h>
#include <torch/torch.h>
#include <ATen/cuda/CUDAContext.h>
#define CHECK_CUDA(x) TORCH_CHECK(x.is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x)
#define CHECK_CUDA_ERROR(x) TORCH_CHECK(x == cudaSuccess, "CUDA error: " #x)
#define CHECK_CUDA_LAST_ERROR() CHECK_CUDA_ERROR(cudaGetLastError())

torch::Tensor pillar_spmm(
    torch::Tensor &d_pcsr_block_offsets,
    torch::Tensor &d_pcsr_pillar_metadata,
    torch::Tensor &d_pcsr_values,
    torch::Tensor &dense_mat_input,
    torch::optional<torch::Tensor> dense_mat_output);

torch::Tensor pillar_sddmm(
    torch::Tensor &d_pcsr_block_offsets,
    torch::Tensor &d_pcsr_pillar_metadata,
    torch::Tensor &d_pcsr_values,
    torch::Tensor &dense_mat_input_1,
    torch::Tensor &dense_mat_input_2,
    torch::optional<torch::Tensor> d_pcsr_values_output);

torch::Tensor pillar_spmv_one(
    torch::Tensor &d_pcsr_block_offsets,
    torch::Tensor &d_pcsr_pillar_metadata,
    torch::Tensor &d_pcsr_values,
    torch::Tensor &dense_output);
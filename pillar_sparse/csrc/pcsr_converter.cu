/*
 * =================================================================
 * PCSR (Pillar CSR) Sparse Format Converter
 *
 * PyTorch C++ / CUDA Extension
 *
 * Implements the 'csr_to_pcsr' converter function which:
 * 1. Accepts PyTorch CSR tensors (crow_indices, col_indices, values).
 * 2. Auto-detects whether tensors live on CPU or CUDA.
 * 3. Dispatches to the corresponding C++ (CPU) or CUDA (GPU) implementation.
 * 4. Returns three tensors representing the PCSR format
 *    (block_offsets, pillar_metadata, values).
 * =================================================================
 */

#include <torch/extension.h> // Core for PyTorch C++ extensions
#include <vector>             // std::vector for CPU paths
#include <map>                // std::map for CPU paths
#include <algorithm>          // std::min, std::sort
#include <stdexcept>          // std::runtime_error
#include <chrono>             // std::chrono::high_resolution_clock
// --- CUDA and Thrust (GPU) headers ---
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/functional.h> // For thrust::equal_to, thrust::bit_or
#include <thrust/transform.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/iterator/discard_iterator.h>
#include <cmath>   // For log2
#include <cassert> // For assert



template <typename T_val, typename T_ind>
std::vector<torch::Tensor> pcsr_converter_cpu_template(
    int num_rows,
    const torch::Tensor& crow_indices,
    const torch::Tensor& col_indices,
    const torch::Tensor& values,
    int block_rows) {
    

    // record time
    
    auto start = std::chrono::high_resolution_clock::now();

    // Get pointers to underlying data
    const auto* crow_indices_ptr = crow_indices.data_ptr<T_ind>();
    const auto* col_indices_ptr = col_indices.data_ptr<T_ind>();
    const auto* values_ptr = values.data_ptr<T_val>();

    // Prepare data structures for building PCSR format.
    int64_t num_row_blocks = (num_rows + block_rows - 1) / block_rows;
    uint32_t value_offset_bits = 32 - block_rows;
    uint32_t max_value_offset = (1 << value_offset_bits);

    std::vector<int32_t> block_offsets_flat;
    block_offsets_flat.reserve((num_row_blocks + 1) * 2);
    block_offsets_flat.push_back(0);
    block_offsets_flat.push_back(0);
    
    std::vector<uint32_t> pillar_metadata_flat;
    std::vector<T_val> values_list;

    // Process each block one by one
    for (int block_id = 0; block_id < num_row_blocks; ++block_id) {
        int64_t start_row = (int64_t)block_id * block_rows;
        int64_t end_row = std::min(start_row + block_rows, (int64_t)num_rows);

        // A map to store pillars for the current block.
        std::map<T_ind, std::vector<std::pair<int, T_val>>> pillars_in_block;
        
        // 1. Gather all non-zeros for the current block
        for (int64_t r_global = start_row; r_global < end_row; ++r_global) {
            int local_row = r_global % block_rows;
            T_ind row_start_ptr = crow_indices_ptr[r_global];
            T_ind row_end_ptr = crow_indices_ptr[r_global + 1];

            for (T_ind ptr = row_start_ptr; ptr < row_end_ptr; ++ptr) {
                T_ind col = col_indices_ptr[ptr];
                T_val val = values_ptr[ptr];
                pillars_in_block[col].push_back({local_row, val});
            }
        }

        // 2. Process the gathered pillars for the current block
        std::vector<T_val> values_in_block; // Temp storage for this block's values
        
        for (auto const& [col_idx, nnz_in_pillar_unsorted] : pillars_in_block) {
            uint32_t val_start_offset_in_block = values_in_block.size();

            if (val_start_offset_in_block >= max_value_offset) {
                throw std::runtime_error("Value offset overflow in block. Consider using a smaller block_rows value.");
            }

            uint32_t bitmap = 0;
            auto nnz_in_pillar = nnz_in_pillar_unsorted; // Make a mutable copy
            std::sort(nnz_in_pillar.begin(), nnz_in_pillar.end());

            for (const auto& pair : nnz_in_pillar) {
                int local_row = pair.first;
                T_val value = pair.second;
                bitmap |= (1 << local_row);
                values_in_block.push_back(value);
            }

            uint32_t packed_info = (bitmap << value_offset_bits) | val_start_offset_in_block;
            pillar_metadata_flat.push_back(static_cast<uint32_t>(col_idx));
            pillar_metadata_flat.push_back(packed_info);
        }
        
        values_list.insert(values_list.end(), values_in_block.begin(), values_in_block.end());
        block_offsets_flat.push_back((int32_t)(pillar_metadata_flat.size() / 2));
        block_offsets_flat.push_back((int32_t)values_list.size());
    }
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed_seconds = end - start;
    float time_used = elapsed_seconds.count() * 1000;
    // 3. Convert C++ vectors to torch::Tensors using from_blob and clone
    auto options_offsets = torch::TensorOptions().dtype(torch::kInt32).device(values.device());
    auto options_metadata = torch::TensorOptions().dtype(torch::kUInt32).device(values.device());
    auto options_values = torch::TensorOptions().dtype(values.dtype()).device(values.device());

    torch::Tensor pcsr_block_offsets = torch::from_blob(block_offsets_flat.data(), {(long)block_offsets_flat.size() / 2, 2}, options_offsets).clone();
    torch::Tensor pcsr_pillar_metadata = torch::from_blob(pillar_metadata_flat.data(), {(long)pillar_metadata_flat.size() / 2, 2}, options_metadata).clone();
    torch::Tensor pcsr_values = torch::from_blob(values_list.data(), {(long)values_list.size()}, options_values).clone();
    
    torch::Tensor time_ms = torch::zeros({1}, torch::TensorOptions().dtype(torch::kFloat32));
    time_ms[0] = time_used;

    return {pcsr_block_offsets, pcsr_pillar_metadata, pcsr_values, time_ms};
}



// --- GPU Kernel 1: create_nnz_keys_kernel ---
template <typename IndexType>
__global__ void create_nnz_keys_kernel(
    uint64_t* d_keys,
    const IndexType* d_crow_indices,
    const IndexType* d_col_indices,
    int num_rows,
    int k,
    int block_rows) 
{
    int r_global = blockIdx.x * blockDim.x + threadIdx.x;
    if (r_global >= num_rows) return;

    const uint64_t local_row_mask = (1ULL << k) - 1; 
    const uint64_t block_id = static_cast<uint64_t>(r_global >> k);
    const uint64_t local_row = static_cast<uint64_t>(r_global) & local_row_mask;
    const uint64_t col_shift = static_cast<uint64_t>(k);
    const uint64_t block_shift = static_cast<uint64_t>(k + 32);

    const IndexType row_start = d_crow_indices[r_global];
    const IndexType row_end = d_crow_indices[r_global + 1];

    for (IndexType i = row_start; i < row_end; ++i) {
        const uint64_t col = static_cast<uint64_t>(d_col_indices[i]);
        d_keys[i] = (block_id << block_shift) | (col << col_shift) | local_row;
    }
}

// --- GPU Kernel 2: pack_pillar_metadata_kernel ---
template <typename IndexType>
__global__ void pack_pillar_metadata_kernel(
    uint32_t* d_pillar_metadata_o,
    const uint64_t* d_unique_pillar_keys, // (Block, Col, 0) keys
    const uint32_t* d_pillar_bitmaps,       // corresponding bitmap
    const int* d_pillar_nnz_exc_scan,      // *block-local* NNZ offset
    int64_t num_pillar,
    int k,
    int block_rows)
{
    int mv_shift = 32 - block_rows;
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_pillar) return;

    uint64_t key = d_unique_pillar_keys[i];
    
    // Extract col from key
    uint64_t col_shift = static_cast<uint64_t>(k);
    uint32_t uniq_col = static_cast<uint32_t>((key >> col_shift) & 0xFFFFFFFF);

    uint32_t bit_map = d_pillar_bitmaps[i];
    uint32_t value_offset = static_cast<uint32_t>(d_pillar_nnz_exc_scan[i]);

    // Pack as: (value_offset) | (bitmap << mv_shift)
    uint32_t packed_info = value_offset | (bit_map << mv_shift);
    
    // Store as uint2 for vectorized memory access
    uint2 * d_pillar_metadata_v2 = (uint2*)d_pillar_metadata_o;
    d_pillar_metadata_v2[i] = make_uint2(uniq_col, packed_info);
}


// --- GPU Kernel 3: pack_block_offsets_kernel ---
template <typename IndexType>
__global__ void pack_block_offsets_kernel(
    int* d_pillar_offset_o,
    const IndexType* d_crow_indices,
    const int* d_offset_pillar_per_windows, // inclusive scan result
    int num_row_windows,
    int num_rows,
    int block_rows)
{
    int block_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (block_id >= num_row_windows) return;

    int2 * d_pillar_offset_v2 = (int2*)d_pillar_offset_o;

    int pillar_end_offset = d_offset_pillar_per_windows[block_id];

    int nnz_end = d_crow_indices[min((block_id + 1) * block_rows, num_rows)];
    
    // 3. Write offset (N+1) layout
    d_pillar_offset_v2[block_id + 1] = make_int2(pillar_end_offset, nnz_end);

    // 4. Block 0 writes the first entry
    if (block_id == 0)
    {
        d_pillar_offset_v2[0] = make_int2(0, 0);
    }
}

__host__ __device__ inline int my_popc(uint32_t x) {
#if defined(__CUDA_ARCH__)
    // Device implementation
    return __popc(x);
#else
    // Host implementation (compiler will optimize this)
    // This is needed so the host-side of the lambda compiles
    int count = 0;
    for (int i = 0; i < 32; ++i) {
        if ((x >> i) & 1) count++;
    }
    return count;
#endif
}

// --- Main GPU Thrust Implementation (from Canvas) ---
// Note: This is the internal implementation. It is *not* called by PyTorch directly.
// It uses cudaMalloc and raw pointers, as designed.

// --- Main GPU Thrust Implementation (from Canvas) ---
// (MODIFIED: Only empty-block fix applied)
template<typename ValueType, typename IndexType>
void csr_to_pcsr_cuda_internal(
    int num_rows,
    int64_t nnz, // Added nnz
    int block_rows,
    thrust::device_vector<IndexType> &d_crow_indices,
    thrust::device_vector<IndexType> &d_col_indices,
    thrust::device_vector<ValueType> &d_values,

    thrust::device_vector<int> &d_pillar_offset, // Output param
    thrust::device_vector<uint32_t> &d_pillar_metadata, // Output param
    int& num_pillar, int& num_row_windows
)
{
    // --- 0. Setup ---
    int k = static_cast<int>(log2(block_rows));
    const uint64_t local_row_mask = (1ULL << k) - 1;
    const uint64_t pillar_key_mask = ~local_row_mask; // (B,C,0)
    // const uint64_t block_key_mask = ~((1ULL << (k + 32)) - 1); // (B,0,0) // Not needed for scatter fix
    
    num_row_windows = (num_rows + block_rows - 1) / block_rows;


    // --- 1. 准备 Values ---
    // (No changes, per user request)


    // --- 2. 准备 Keys ---
    thrust::device_vector<uint64_t> d_keys(nnz);
    
    create_nnz_keys_kernel<<<(num_rows + 255) / 256, 256>>>(
        thrust::raw_pointer_cast(d_keys.data()),
        thrust::raw_pointer_cast(d_crow_indices.data()),
        thrust::raw_pointer_cast(d_col_indices.data()),
        num_rows, k, block_rows
    );

    // --- 3. 排序 ---
    thrust::sort_by_key(d_keys.begin(), d_keys.end(), d_values.begin());

    // --- 4. 创建 Pillar Keys & Bits ---
    thrust::device_vector<uint64_t> d_pillar_keys(nnz);
    thrust::device_vector<uint32_t> d_local_bits(nnz);
    
    thrust::transform(d_keys.begin(), d_keys.end(), d_pillar_keys.begin(), 
        [=] __host__ __device__ (uint64_t x) { return x & pillar_key_mask; });
    
    thrust::transform(d_keys.begin(), d_keys.end(), d_local_bits.begin(), 
        [=] __host__ __device__ (uint64_t x) { return 1U << (static_cast<uint32_t>(x & local_row_mask)); });


    // --- 5. Pillar Bitmap 归约 ---
    thrust::device_vector<uint64_t> d_unique_pillar_keys(nnz);
    thrust::device_vector<uint32_t> d_pillar_bitmaps(nnz);    
    
    auto unique_end = thrust::reduce_by_key(
        d_pillar_keys.begin(), d_pillar_keys.end(),
        d_local_bits.begin(),
        d_unique_pillar_keys.begin(),
        d_pillar_bitmaps.begin(),
        thrust::equal_to<uint64_t>(),
        thrust::bit_or<uint32_t>()
    );

    num_pillar = unique_end.first - d_unique_pillar_keys.begin();


    // --- 6. Pillar-per-Block 归约 (Robust handling of empty blocks) ---
    // *** MODIFIED: Replaced faulty reduce_by_key with scatter logic ***
        
    // 6.a: Extract integer block IDs (0, 1, 2, ...) from pillar keys
    thrust::device_vector<int> d_pillar_block_ids(num_pillar);
    const uint64_t block_shift = static_cast<uint64_t>(k + 32);
    
    thrust::transform(d_unique_pillar_keys.begin(), d_unique_pillar_keys.begin() + num_pillar,
                    d_pillar_block_ids.begin(),
                    [=] __host__ __device__ (uint64_t x) { 
                        return static_cast<int>(x >> block_shift); 
                    });

    // 6.b: Reduce by the integer block ID to get *sparse* counts
    // We need temporary storage for the sparse results
    thrust::device_vector<int> d_unique_block_ids(num_row_windows); // Max possible size
    thrust::device_vector<int> d_pillar_counts_sparse(num_row_windows); // Max possible size

    auto new_end = thrust::reduce_by_key(
        d_pillar_block_ids.begin(), d_pillar_block_ids.end(), // Use .end() (which is .begin() + num_pillar)
        thrust::make_constant_iterator(1),
        d_unique_block_ids.begin(),
        d_pillar_counts_sparse.begin()
    );
    int num_active_blocks = new_end.first - d_unique_block_ids.begin();
    
    // 6.c: Scatter the sparse counts into the final dense array
    // This array is correctly sized and initialized with zeros
    thrust::device_vector<int> d_num_pillar_per_windows(num_row_windows, 0); 
    
    thrust::scatter(
        d_pillar_counts_sparse.begin(), d_pillar_counts_sparse.begin() + num_active_blocks, // Source: the sparse counts
        d_unique_block_ids.begin(),                                                         // Map: the block IDs (indices)
        d_num_pillar_per_windows.begin()                                                    // Destination: the full array
    );
    // *** END OF MODIFICATION FOR STEP 6 ***


    // --- 7. Block Pillar 偏移量扫描 ---
    thrust::inclusive_scan(d_num_pillar_per_windows.begin(), d_num_pillar_per_windows.begin() + num_row_windows, 
        d_num_pillar_per_windows.begin()); // In-place


    // --- 8. Pillar NNZ 偏移量扫描 ---
    thrust::device_vector<int> d_pillar_nnz(num_pillar);
    
    thrust::transform(d_pillar_bitmaps.begin(), d_pillar_bitmaps.begin() + num_pillar, 
        d_pillar_nnz.begin(), [] __host__ __device__ (uint32_t x) { return my_popc(x); });

    // *** MODIFIED: Use d_pillar_block_ids from step 6.a as key ***
    thrust::exclusive_scan_by_key(
        d_pillar_block_ids.begin(), d_pillar_block_ids.end(), // Use .end()
        d_pillar_nnz.begin(),
        d_pillar_nnz.begin(), // In-place
        0
    );
    
    // --- 9. 最后的 Unpack 和内存分配 ---
    // *** MODIFIED: Resize output vectors (RAII) instead of cudaMalloc ***
    d_pillar_offset.resize(2 * (num_row_windows + 1));
    d_pillar_metadata.resize(2 * num_pillar);

    pack_pillar_metadata_kernel<IndexType><<< (num_pillar + 255) / 256, 256 >>>(
        // *** MODIFIED: Pass raw pointer from resized vector ***
        thrust::raw_pointer_cast(d_pillar_metadata.data()),
        thrust::raw_pointer_cast(d_unique_pillar_keys.data()),
        thrust::raw_pointer_cast(d_pillar_bitmaps.data()),
        thrust::raw_pointer_cast(d_pillar_nnz.data()),
        num_pillar, k, block_rows
    );
    
    pack_block_offsets_kernel<IndexType><<< (num_row_windows + 255) / 256, 256 >>>(
        // *** MODIFIED: Pass raw pointer from resized vector ***
        thrust::raw_pointer_cast(d_pillar_offset.data()),
        thrust::raw_pointer_cast(d_crow_indices.data()),
        thrust::raw_pointer_cast(d_num_pillar_per_windows.data()),
        num_row_windows, num_rows, block_rows
    );

    // device_vectors will be auto-freed by their destructors.
}



// --- GPU Wrapper (NEW) ---
/*
 * This is the "glue" function. It has the same signature as the CPU template
 * and bridges the gap between PyTorch Tensors and the internal Thrust logic.
 */
template<typename ValueType, typename IndexType>
std::vector<torch::Tensor> pcsr_converter_cuda_template(
    int num_rows,
    const torch::Tensor& crow_indices,
    const torch::Tensor& col_indices,
    const torch::Tensor& values,
    int block_rows)
{
    int64_t nnz = values.numel();
    auto device = values.device();

    // 1. Convert PyTorch Tensors to temporary device_vectors
    // (This involves a copy, but makes plumbing into the existing logic easy)
    thrust::device_vector<IndexType> d_crow_indices(num_rows + 1);
    thrust::device_vector<IndexType> d_col_indices(nnz);
    thrust::device_vector<ValueType> d_values(nnz);

    cudaMemcpy(thrust::raw_pointer_cast(d_crow_indices.data()), crow_indices.data_ptr<IndexType>(), (num_rows + 1) * sizeof(IndexType), cudaMemcpyDeviceToDevice);
    cudaMemcpy(thrust::raw_pointer_cast(d_col_indices.data()), col_indices.data_ptr<IndexType>(), nnz * sizeof(IndexType), cudaMemcpyDeviceToDevice);
    cudaMemcpy(thrust::raw_pointer_cast(d_values.data()), values.data_ptr<ValueType>(), nnz * sizeof(ValueType), cudaMemcpyDeviceToDevice);

    // 2. Prepare output pointers
    // int* d_pillar_offset_ptr = nullptr;
    // uint32_t* d_pillar_metadata_ptr = nullptr;
    thrust::device_vector<int> d_pillar_offset_out;
    thrust::device_vector<uint32_t> d_pillar_metadata_out;
    int num_pillar = 0;
    int num_row_windows = 0;

    // record time 
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, 0);

    // 3. Call the internal GPU implementation
    csr_to_pcsr_cuda_internal<ValueType, IndexType>(
        num_rows, nnz, block_rows,
        d_crow_indices, d_col_indices, d_values,
        d_pillar_offset_out, d_pillar_metadata_out,
        num_pillar, num_row_windows
    );

    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    
    // 3. Call the internal GPU implementation
 

    // 4. Wrap the raw pointers (from cudaMalloc) into Tensors
    // We use from_blob and then clone() to make PyTorch take ownership.
    auto options_offset = torch::TensorOptions().dtype(torch::kInt32).device(device);
    auto options_metadata = torch::TensorOptions().dtype(torch::kUInt32).device(device);
    auto options_values = torch::TensorOptions().dtype(values.dtype()).device(device);

    torch::Tensor pillar_offset = torch::from_blob(
        thrust::raw_pointer_cast(d_pillar_offset_out.data()), 
        {(long)num_row_windows + 1, 2}, 
        options_offset
    ).clone();

    torch::Tensor pillar_metadata = torch::from_blob(
        thrust::raw_pointer_cast(d_pillar_metadata_out.data()), 
        {(long)num_pillar, 2}, 
        options_metadata
    ).clone();

    torch::Tensor pillar_values = torch::from_blob(
        thrust::raw_pointer_cast(d_values.data()), 
        {(long)nnz}, 
        options_values
    ).clone();

    torch::Tensor time_ms = torch::zeros({1}, torch::TensorOptions().dtype(torch::kFloat32));
    time_ms[0] = milliseconds;

    return {pillar_offset, pillar_metadata, pillar_values, time_ms};
}


// =================================================================
//
//                 PYTORCH DISPATCHER (FROM PROMPT)
//
// =================================================================

// --- Dispatcher ---
// This is the main C++ function called from Python.
// It checks if Tensors are on CPU or CUDA and calls the correct template.
std::vector<torch::Tensor> csr_to_pcsr(
    const torch::Tensor& crow_indices,
    const torch::Tensor& col_indices,
    const torch::Tensor& values,
    int block_rows) {
    
    int num_rows = crow_indices.numel() - 1;
    // --- Input Validation ---
    TORCH_CHECK(crow_indices.dim() == 1, "crow_indices must be 1D");
    TORCH_CHECK(col_indices.dim() == 1, "col_indices must be 1D");
    TORCH_CHECK(values.dim() == 1, "values must be 1D");
    TORCH_CHECK(block_rows > 0 && block_rows < 32, "block_rows must be between 1 and 31");
    TORCH_CHECK(col_indices.numel() == values.numel(), "col_indices and values must have the same size (nnz)");
    TORCH_CHECK(col_indices.device() == crow_indices.device() && values.device() == crow_indices.device(), "All tensors must be on the same device");

    // --- Dispatcher Logic ---
    if (values.is_cuda()) 
    {
        return AT_DISPATCH_FLOATING_TYPES(values.scalar_type(), "pcsr_converter_cuda_val", ([&] {
            return AT_DISPATCH_INDEX_TYPES(crow_indices.scalar_type(), "pcsr_converter_cuda_ind", ([&] {
                // Call the new GPU wrapper template
                return pcsr_converter_cuda_template<scalar_t, index_t>(num_rows, crow_indices, col_indices, values, block_rows);
            }));
        }));
    } 
    else 
    {
        return AT_DISPATCH_FLOATING_TYPES(values.scalar_type(), "pcsr_converter_cpu_val", ([&] {
            return AT_DISPATCH_INDEX_TYPES(crow_indices.scalar_type(), "pcsr_converter_cpu_ind", ([&] {
                // Call the CPU template
                return pcsr_converter_cpu_template<scalar_t, index_t>(num_rows, crow_indices, col_indices, values, block_rows);
            }));
        }));
    }
}


// =================================================================
//
//                 PYBIND11 MODULE (PYTHON BINDING)
//
// =================================================================

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pcsr_from_torch_csr", &csr_to_pcsr, "Convert a CSR matrix (on CPU or CUDA) to PCSR format",  // Docstring
          py::arg("crow_indices"), py::arg("col_indices"), py::arg("values"), py::arg("block_rows")); 
}

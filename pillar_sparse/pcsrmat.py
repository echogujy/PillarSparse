import torch
import numpy as np
import scipy.sparse as sp
import os
import time
import warnings
warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state")

cpp_extension_loaded = False
try:
    import pillar_sparse.converter
    from pillar_sparse.converter import pcsr_from_torch_csr
    cpp_extension_loaded = True
except:
    pass

class PillarCSRMatrix:
    """
    Pillar CSR (PCSR) Matrix Format.
    
    This format is designed for efficient sparse matrix operations on hardware
    accelerators like GPUs with Tensor Cores. It partitions the matrix into
    horizontal row blocks (stripes) and, within each block, organizes non-zero
    elements by their columns (pillars).
    
    Attributes:
        shape (tuple): The dimensions of the matrix (rows, cols).
        nnz (int): The number of non-zero elements.
        block_rows (int): The number of rows in each block (e.g., 8, 16).
        dtype (torch.dtype): The data type of the non-zero values.
        num_row_blocks (int): The total number of row blocks.
        device (torch.device): The device where the tensors are stored.
        pinned (bool): If True, the tensors are in pinned memory.
        pcsr_block_offsets (torch.Tensor): A tensor of shape (num_row_blocks + 1, 2).
        pcsr_pillar_metadata (torch.Tensor): A tensor of shape (total_pillars, 2).
        pcsr_values (torch.Tensor): A 1D tensor of all non-zero values.
    """

    def __init__(self, shape=(0,0), nnz=0, block_rows=8, dtype=torch.float32, 
                 device='cpu', pinned=False,
                 pcsr_block_offsets=None, pcsr_pillar_metadata=None, pcsr_values=None):

        self.shape = shape
        self.nnz = nnz
        self.block_rows = block_rows
        self.num_row_blocks = (self.shape[0] + self.block_rows - 1) // self.block_rows
        self.device = torch.device(device)
        self.pinned = pinned

        self.pcsr_block_offsets = pcsr_block_offsets
        self.pcsr_pillar_metadata = pcsr_pillar_metadata
        self.pcsr_values = pcsr_values
        if self.pcsr_values is not None:
            self.dtype = self.pcsr_values.dtype
        else:
            self.dtype = dtype

    @classmethod
    def from_torch_sparse(cls, matrix: torch.Tensor, block_rows: int = 8):
        """
        Converts a torch.sparse tensor (COO or CSR) to the PillarCSRMatrix format
        using the high-performance C++/CUDA backend.
        """
        
        if not cpp_extension_loaded:
            raise ImportError("The C++ extension 'pcsr_converter' is required for this method but is not loaded.")
        if not 1 <= block_rows <= 31:
            raise ValueError("block_rows must be between 1 and 31.")

        # If the input is COO, convert it to CSR first.
        # This leverages PyTorch's highly optimized conversion.
        # if matrix.layout == torch.sparse_coo:
        #     matrix_csr = matrix.to_sparse_csr()
        # else:
        #     matrix_csr = matrix
        matrix_csr = matrix.to_sparse_csr()
        # Pass the CSR components to the C++ extension
        num_rows, _ = matrix_csr.shape
        
        pcsr_block_offsets, pcsr_pillar_metadata, pcsr_values, t_ms = \
            pcsr_from_torch_csr(
                matrix_csr.crow_indices(),
                matrix_csr.col_indices(),
                matrix_csr.values(),
                block_rows
            )

        return cls(
            shape=matrix.shape,
            nnz=matrix_csr._nnz(),
            block_rows=block_rows,
            device=matrix.device,
            dtype=pcsr_values.dtype,
            pcsr_block_offsets=pcsr_block_offsets,
            pcsr_pillar_metadata=pcsr_pillar_metadata,
            pcsr_values=pcsr_values,
        ), t_ms.item()

    @classmethod
    def from_scipy(cls, matrix: sp.spmatrix, block_rows: int = 8, device: str = 'cpu'):
        """
        Converts a SciPy sparse matrix to the PillarCSRMatrix format.
        """
        if not 1 <= block_rows <= 31:
            raise ValueError("block_rows must be between 1 and 31.")
        t0 = time.time()
        matrix_csr = matrix.tocsr() if not isinstance(matrix, sp.csr_matrix) else matrix
        numpy_dtype = matrix_csr.dtype
        
        num_row_blocks = (matrix.shape[0] + block_rows - 1) // block_rows
        value_offset_bits = 32 - block_rows
        max_value_offset = (1 << value_offset_bits)

        pcsr_block_offsets_list = [[0, 0]]
        pcsr_pillar_metadata_list = []
        pcsr_values_list = []

        for i in range(num_row_blocks):
            start_row = i * block_rows
            end_row = min((i + 1) * block_rows, matrix.shape[0])

            pillars_in_block = {}
            for r_global in range(start_row, end_row):
                row_start_ptr, row_end_ptr = matrix_csr.indptr[r_global], matrix_csr.indptr[r_global + 1]
                if row_start_ptr == row_end_ptr: continue

                local_row = r_global % block_rows
                row_cols = matrix_csr.indices[row_start_ptr:row_end_ptr]
                row_data = matrix_csr.data[row_start_ptr:row_end_ptr]

                for col, value in zip(row_cols, row_data):
                    if col not in pillars_in_block:
                        pillars_in_block[col] = []
                    pillars_in_block[col].append((local_row, value))

            values_in_block = []
            pillar_metadata_in_block = []

            for col_idx in sorted(pillars_in_block.keys()):
                val_start_offset_in_block = len(values_in_block)
                # if val_start_offset_in_block >= max_value_offset:
                #     raise ValueError(f"Value offset overflow in block {i}. Consider using a smaller block_rows value.")

                bitmap = 0
                nnz_in_pillar = sorted(pillars_in_block[col_idx], key=lambda x: x[0])

                for local_row, value in nnz_in_pillar:
                    bitmap |= (1 << local_row)
                    values_in_block.append(value)

                packed_info = (bitmap << value_offset_bits) | val_start_offset_in_block
                pillar_metadata_in_block.append([col_idx, packed_info])

            pcsr_pillar_metadata_list.extend(pillar_metadata_in_block)
            pcsr_values_list.extend(values_in_block)
            pcsr_block_offsets_list.append([len(pcsr_pillar_metadata_list), len(pcsr_values_list)])

        numpy_values_array = np.array(pcsr_values_list, dtype=numpy_dtype)
        pcsr_values_tensor = torch.tensor(numpy_values_array, device=device)
        t1 = time.time()

        return cls(
            shape=matrix.shape, nnz=matrix.nnz, block_rows=block_rows, 
            device=device, dtype=pcsr_values_tensor.dtype,
            pcsr_block_offsets=torch.tensor(pcsr_block_offsets_list, dtype=torch.int32, device=device),
            pcsr_pillar_metadata=torch.tensor(pcsr_pillar_metadata_list, dtype=torch.uint32, device=device),
            pcsr_values=pcsr_values_tensor,
        ), (t1 - t0) * 1000

    def to_scipy_coo(self) -> sp.coo_matrix:
        """
        Converts the PillarCSRMatrix back to a SciPy COO matrix for verification.
        """
        if self.nnz == 0:
            numpy_dtype = torch.tensor([], dtype=self.dtype).numpy().dtype
            return sp.coo_matrix(self.shape, dtype=numpy_dtype)

        rows, cols, data = [], [], []
        
        cpu_block_offsets = self.pcsr_block_offsets.cpu()
        cpu_pillar_metadata = self.pcsr_pillar_metadata.cpu()
        cpu_values = self.pcsr_values.cpu()

        value_offset_bits = 32 - self.block_rows
        offset_mask = (1 << value_offset_bits) - 1

        for i in range(self.num_row_blocks):
            global_start_row = i * self.block_rows
            pillar_meta_start, val_start = cpu_block_offsets[i]
            pillar_meta_end, val_end = cpu_block_offsets[i+1]
            if pillar_meta_start == pillar_meta_end: continue

            block_pillar_metadata = cpu_pillar_metadata[pillar_meta_start:pillar_meta_end]
            block_values = cpu_values[val_start:val_end]

            for j in range(block_pillar_metadata.shape[0]):
                col_idx = block_pillar_metadata[j, 0].item()
                packed_info = block_pillar_metadata[j, 1].item()
                val_offset_in_block = packed_info & offset_mask
                bitmap = packed_info >> value_offset_bits

                value_cursor = 0
                for local_row in range(self.block_rows):
                    if (bitmap >> local_row) & 1:
                        global_row = global_start_row + local_row
                        if global_row < self.shape[0]:
                            rows.append(global_row)
                            cols.append(col_idx)
                            value = block_values[val_offset_in_block + value_cursor]
                            data.append(value.item())
                            value_cursor += 1
        
        return sp.coo_matrix((data, (rows, cols)), shape=self.shape)

    def save(self, path: str):
        """Saves the PillarCSRMatrix to a file using torch.save."""
        torch.save({
            'shape': self.shape,
            'nnz': self.nnz,
            'block_rows': self.block_rows,
            'dtype': self.dtype, 
            'pcsr_block_offsets': self.pcsr_block_offsets,
            'pcsr_pillar_metadata': self.pcsr_pillar_metadata,
            'pcsr_values': self.pcsr_values
        }, path)

    @classmethod
    def load(cls, path: str, device: str = 'cpu'):
        """Loads a PillarCSRMatrix from a file."""
        data = torch.load(path, map_location=device)
        return cls(
            shape=data['shape'],
            nnz=data['nnz'],
            block_rows=data['block_rows'],
            dtype=data['dtype'],
            device=device,
            pcsr_block_offsets=data['pcsr_block_offsets'].to(device),
            pcsr_pillar_metadata=data['pcsr_pillar_metadata'].to(device),
            pcsr_values=data['pcsr_values'].to(device)
        )

    def to(self, device):
        """Moves the matrix data to a specified device."""
        target_device = torch.device(device)
        if self.device == target_device: return self

        return PillarCSRMatrix(
            self.shape, self.nnz, self.block_rows,
            dtype=self.dtype, device=target_device, pinned=False,
            pcsr_block_offsets=self.pcsr_block_offsets.to(target_device),
            pcsr_pillar_metadata=self.pcsr_pillar_metadata.to(target_device),
            pcsr_values=self.pcsr_values.to(target_device)
        )

    def pin_memory(self):
        """Copies the matrix to pinned (page-locked) memory."""
        if not self.device.type == 'cpu' or self.pinned: return self

        return PillarCSRMatrix(
            self.shape, self.nnz, self.block_rows,
            dtype=self.dtype, device=self.device, pinned=True,
            pcsr_block_offsets=self.pcsr_block_offsets.pin_memory(),
            pcsr_pillar_metadata=self.pcsr_pillar_metadata.pin_memory(),
            pcsr_values=self.pcsr_values.pin_memory()
        )

    def __repr__(self):
        """Provides a string representation of the PillarCSRMatrix object."""
        pinned_str = ", pinned=True" if self.pinned else ""
        return (f"<PillarCSRMatrix with shape={self.shape}, nnz={self.nnz}, "
                f"block_rows={self.block_rows}, dtype={self.dtype}, "
                f"device='{self.device}'{pinned_str}>")

def run_python_test_suite(numpy_dtype, block_rows, device='cpu'):
    """Runs a full test suite for the Python implementation."""
    
    torch_dtype = torch.from_numpy(np.array(0, dtype=numpy_dtype)).dtype
    print(f"\n\n--- Python Test Case: dtype = {numpy_dtype.__name__}, block_rows = {block_rows} ---")
    
    shape = (50, 100)
    density = 0.1
    np.random.seed(42)
    scipy_matrix = sp.rand(shape[0], shape[1], density=density, format='coo', dtype=numpy_dtype)

    scipy_matrix_lil = scipy_matrix.tolil()
    scipy_matrix_lil[block_rows:2*block_rows, :] = 0 
    scipy_matrix = scipy_matrix_lil.tocsr()
    print(f"Original SciPy Matrix created with shape={scipy_matrix.shape}, nnz={scipy_matrix.nnz}, dtype={scipy_matrix.dtype}")

    test_file_path = f"test_pcsr_matrix_br{block_rows}_{numpy_dtype.__name__}.pt"
    try:
        print("\n--- Testing from_scipy conversion ---")
        pcsr_matrix = PillarCSRMatrix.from_scipy(scipy_matrix, block_rows=block_rows, device=device)[0]
        print("Conversion to PillarCSRMatrix successful.")
        print(f"Resulting PCSR Matrix: {pcsr_matrix}")
        assert pcsr_matrix.nnz == scipy_matrix.nnz
        assert pcsr_matrix.shape == scipy_matrix.shape
        assert pcsr_matrix.block_rows == block_rows
        assert pcsr_matrix.dtype == torch_dtype
        print("NNZ, shape, block_rows, and dtype match. OK.")

        print("\n--- Testing to_scipy_coo conversion ---")
        reconverted_matrix_coo = pcsr_matrix.to_scipy_coo()
        print("Conversion back to SciPy COO successful.")
        diff = scipy_matrix - reconverted_matrix_coo
        assert np.allclose(diff.data, 0)
        print("Verification successful: Original and reconverted matrices are identical. OK.")

        print("\n--- Testing save and load functionality ---")
        pcsr_matrix.save(test_file_path)
        print(f"Matrix saved to {test_file_path}.")
        loaded_matrix = PillarCSRMatrix.load(test_file_path, device=device)
        print(f"Matrix loaded successfully: {loaded_matrix}")
        assert loaded_matrix.shape == pcsr_matrix.shape
        assert loaded_matrix.nnz == pcsr_matrix.nnz
        assert loaded_matrix.block_rows == pcsr_matrix.block_rows
        assert loaded_matrix.dtype == pcsr_matrix.dtype
        assert torch.equal(loaded_matrix.pcsr_block_offsets, pcsr_matrix.pcsr_block_offsets)
        assert torch.equal(loaded_matrix.pcsr_pillar_metadata, pcsr_matrix.pcsr_pillar_metadata)
        assert torch.equal(loaded_matrix.pcsr_values, pcsr_matrix.pcsr_values)
        print("Verification successful: Original and loaded matrices are identical. OK.")
        return pcsr_matrix

    except Exception as e:
        print(f"Test Case failed with dtype={numpy_dtype.__name__}, block_rows={block_rows}: {e}")
        import traceback
        traceback.print_exc()
        return None
    finally:
        if os.path.exists(test_file_path):
            os.remove(test_file_path)
            print(f"Cleaned up {test_file_path}.")

def run_cpp_test_suite():
    """Runs a test suite for the C++ extension."""
    if not cpp_extension_loaded:
        print("\n\n--- Skipping C++ Test Suite (extension not loaded) ---")
        return
    
    print("\n\n--- C++ Extension Test Suite ---")
    
    # 1. Create a sample sparse tensor on CPU
    print("\n--- Testing on CPU ---")
    # indices_cpu = torch.tensor([[0, 0, 1, 8, 9, 15], [1, 2, 3, 4, 5, 9]], dtype=torch.int64)
    # values_cpu = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=torch.float32)
    # shape_cpu = (16, 10)

    shape = (50, 100)
    density = 0.1
    np.random.seed(42)
    scipy_matrix = sp.rand(shape[0], shape[1], density=density, format='coo', dtype=np.float32)
    indices_cpu = torch.tensor(scipy_matrix.nonzero(), dtype=torch.int64)
    values_cpu = torch.tensor(scipy_matrix.data, dtype=torch.float32)
    shape_cpu = shape

    sparse_tensor_cpu = torch.sparse_coo_tensor(indices_cpu, values_cpu, shape_cpu)

    # Test C++ path
    pcsr_matrix_cpu_cpp = PillarCSRMatrix.from_torch_sparse(sparse_tensor_cpu, block_rows=8)[0]
    print("Conversion from torch.sparse (CPU C++ path) successful.")
    print(pcsr_matrix_cpu_cpp)

    # Test Python path for comparison
    print("\n--- Comparing with Python implementation ---")
    scipy_matrix = sp.coo_matrix((values_cpu.numpy(), (indices_cpu[0].numpy(), indices_cpu[1].numpy())), shape=shape_cpu)
    pcsr_matrix_cpu_py = PillarCSRMatrix.from_scipy(scipy_matrix, block_rows=8)[0]
    print("Conversion from scipy (Python path) successful.")
    
    assert torch.equal(pcsr_matrix_cpu_cpp.pcsr_block_offsets, pcsr_matrix_cpu_py.pcsr_block_offsets)
    assert torch.equal(pcsr_matrix_cpu_cpp.pcsr_pillar_metadata, pcsr_matrix_cpu_py.pcsr_pillar_metadata)
    assert torch.allclose(pcsr_matrix_cpu_cpp.pcsr_values, pcsr_matrix_cpu_py.pcsr_values)
    print("CPU C++ and Python implementations produce identical results. OK.")


    # 2. Test on CUDA if available
    if torch.cuda.is_available():
        print("\n\n--- Testing on CUDA ---")
        try:
            sparse_tensor_cuda = sparse_tensor_cpu.to('cuda')
            
            pcsr_matrix_cuda = PillarCSRMatrix.from_torch_sparse(sparse_tensor_cuda, block_rows=8)[0]
            print("Conversion from torch.sparse (CUDA) successful.")
            print(pcsr_matrix_cuda)
            print("\n--- Comparing with Python implementation ---")
            pcsr_matrix_cuda_py = PillarCSRMatrix.from_scipy(scipy_matrix, block_rows=8,device=sparse_tensor_cuda.device)[0]
            print("Conversion from scipy (Python path) successful.")

            assert torch.equal(pcsr_matrix_cuda.pcsr_block_offsets, pcsr_matrix_cuda_py.pcsr_block_offsets)
            assert torch.equal(pcsr_matrix_cuda.pcsr_pillar_metadata, pcsr_matrix_cuda_py.pcsr_pillar_metadata)
            assert torch.allclose(pcsr_matrix_cuda.pcsr_values, pcsr_matrix_cuda_py.pcsr_values)
            print("CUDA and Python implementations produce identical results. OK.")
        except RuntimeError as e:
            print(f"CUDA test failed. This is expected if the CUDA part of the C++ extension is a stub.")
            print(f"Error: {e}")
    else:
        print("\n\nCUDA not available. Skipping CUDA test.")


if __name__ == '__main__':
    print("--- Running PillarCSRMatrix Full Test Suite ---")
    
    # Run the original Python test suite
    pcsr_matrix_f32 = run_python_test_suite(numpy_dtype=np.float32, block_rows=8)
    run_python_test_suite(numpy_dtype=np.float32, block_rows=16)
    run_python_test_suite(numpy_dtype=np.float64, block_rows=8)

    # Test device transfer
    # if torch.cuda.is_available() and pcsr_matrix_f32:
    #     print("\n\n--- Testing .to('cuda') functionality ---")
    #     try:
    #         pcsr_matrix_gpu = pcsr_matrix_f32.to('cuda')
    #         print(f"Matrix moved to GPU: {pcsr_matrix_gpu}")
    #         assert pcsr_matrix_gpu.device.type == 'cuda'
            
    #         pcsr_matrix_cpu_again = pcsr_matrix_gpu.to('cpu')
    #         print(f"Matrix moved back to CPU: {pcsr_matrix_cpu_again}")
    #         assert pcsr_matrix_cpu_again.device.type == 'cpu'
    #         print("Device transfer test successful. OK.")
    #     except Exception as e:
    #         print(f"Device transfer test failed: {e}")
    # else:
    #     print("\n\n--- Skipping device transfer test (CUDA not available or base matrix creation failed) ---")

    # Run the new C++ extension test suite
    run_cpp_test_suite()

    print("\n--- All tests finished ---")
#include "launcher.h"
#include <torch/extension.h>
#include <pybind11/stl.h>
#include <vector>
#include <numeric>
#include <random>
#include <algorithm>
#include <chrono>
#include <omp.h>
#include <map>
#include <iostream>

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
      m.def("pillar_spmm", &pillar_spmm, "Pillar Sparse SPMM",
            py::arg("d_pcsr_block_offsets"), py::arg("d_pcsr_pillar_metadata"), py::arg("d_pcsr_values"), 
            py::arg("dense_mat_input"), py::arg("dense_mat_output") = torch::nullopt
      );
      m.def("pillar_sddmm", &pillar_sddmm, "Pillar Sparse SDDMM",
            py::arg("d_pcsr_block_offsets"), py::arg("d_pcsr_pillar_metadata"), py::arg("d_pcsr_values"), 
            py::arg("dense_mat_input_1"), py::arg("dense_mat_input_2"), py::arg("d_pcsr_values_output") = torch::nullopt
      );
      m.def("pillar_spmv_one", &pillar_spmv_one, "Pillar Sparse SPMV ",
            py::arg("d_pcsr_block_offsets"), py::arg("d_pcsr_pillar_metadata"), py::arg("d_pcsr_values"),
            py::arg("dense_mat_output")
      );
}

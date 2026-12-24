<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# ops-gnn

English | [简体中文](README.md)

ops-gnn is an operator library for Graph Neural Networks (GNNs) in the Huawei Ascend ecosystem, designed to accelerate GNN computation on NPUs.

## Project Structure

```text
ops-gnn/
├── csrc/                       # C++/AscendC source code directory
│   ├── pybind.cpp              # PyTorch binding code
│   └── npu/                    # NPU-related code (organized by operator)
├── docs/                       # Docs (API reference: docs/*/api_reference.md)
├── python/                     # Python source directory
│   └── ops_gnn/                # Python package directory
├── test/                       # Tests organized by <operator>/<arch>
├── scripts/                    # Build scripts directory
│   └── build.sh                # Unified build script
├── cmake/                      # CMake configuration
│   └── OpsGNNConfig.cmake.in
├── CMakeLists.txt              # CMake build configuration
├── setup.py                    # Python installer (setuptools + CMake)
├── setup.cfg                   # setuptools configuration
├── pyproject.toml              # Modern Python project configuration
├── MANIFEST.in                 # Packaging manifest
└── LICENSE                     # CANN License
```

Each operator directory under `csrc/npu` contains `op_host` and `op_kernel/<arch>`. Each operator directory under `test` contains `golden.py`, a functional test file, and a performance test file. Here, `<arch>` is the directory name for the target architecture.

## Requirements

- Python 3.9+
- CMake 3.18+
- CANN 9.1.0 or later + HDK (driver/firmware) 25.7.rc1 or later
- PyTorch 2.7+
- A torch_npu build matched to PyTorch and CANN
- CANN Toolkit (AscendC compiler)
- C++17 or later compiler
- Supported platform: Ascend 950 (arch35) and A2/A3 (arch22); other platforms are not supported
- glibc 2.41 is not supported

### CANN Environment Setup

```bash
# Activate CANN environment
source /usr/local/Ascend/cann/set_env.sh
```

If CANN is installed in a custom path, run:

```bash
source ${install_path}/cann/set_env.sh
```

## Installation

### Method 1: Install via pip

```bash
# Install in development mode
python3 -m pip install --no-build-isolation --no-deps -e .
```

### Method 2: Using the build script

```bash
cd scripts

# Build Python package
./build.sh python
cd ..
```

To reduce peak memory usage, the build script's `cpp` stage runs up to 4 jobs in parallel by default and the Python package builds its native extensions with 4 parallel jobs by default. Set `CMAKE_BUILD_PARALLEL_LEVEL` to override either default, for example `CMAKE_BUILD_PARALLEL_LEVEL=4 bash scripts/build.sh cpp` or `CMAKE_BUILD_PARALLEL_LEVEL=4 bash scripts/build.sh python` from the repository root.

### Method 3: Using CMake (Linux)

```bash
mkdir -p build_cmake
cd build_cmake
cmake ..
cmake --build .
cd ..
```

### Build Outputs and Target Devices

Running `bash scripts/build.sh python` automatically generates a version in the
format `0.1.0.dev<YYYYMMDD in Beijing time>` without a build tag by default.
Set `OPSGNN_BUILD_VERSION` to specify a version explicitly, and set
`OPSGNN_BUILD_TAG` or pass `--build-tag` (e.g., `1`, `2`) to add a PEP 427
wheel build tag (`ops_gnn-<version>-<build_tag>-<tags>.whl`) for rebuilds of
the same version. The wheel filename, package metadata, and installed
`ops_gnn.__version__` use the same version, so uploads require no renaming.

All three methods save distributable wheels to `output/whl/`. Methods 1 and 2 also install in
development mode; Method 3 packages the wheel after building shared libraries.
The wheel has a device-neutral version.
By default it builds arch22 for A2/A3 and arch35 for 950, bundling
`libopsgnn_npu_kernel-A2-A3.so` (shared by A2/A3) and
`libopsgnn_npu_kernel-950.so`. On import, `ops_gnn` detects the local device
with `npu-smi` and loads the matching native extension and kernel. Set
`CANN_TARGET=a2/a3/950` to select a target explicitly. A2/A3 share the native
extension and kernel in `python/ops_gnn/A2-A3/`; 950 uses `python/ops_gnn/950/`.
A wheel built for either a2 or a3 supports both A2 and A3.

For a single-device build, set `CANN_TARGET` with Method 1, pass
`--cann-target a2/a3/950` with Method 2, or pass
`-DCANN_TARGET=a2/a3/950` with Method 3. `NPU_ARCH=dav-2201` builds
both A2 and A3; `NPU_ARCH=dav-3510` builds 950 only.

## Functional Tests

On Ascend 950, torch_sparse SpMM is built and installed with `ops_gnn`. After
installing `torch_sparse`, run `from ops_gnn import torch_sparse_spmm` before
importing its frontend functions. See the [SpMM API reference](docs/en/api_reference.md#torch_sparse_spmm)
for interfaces and the [development guide](docs/en/development_guide.md#torch_sparse_spmm)
for dependencies, build commands and reproduction steps.


```bash
# Install test dependencies
pip install pytest pytest-cov scipy

# Quick start: run the import tests for the current architecture (arch35 on 950, arch22 on A2/A3)
pytest test/common/test_import.py -v

# Run all functional tests for the local chip model (950→arch35, A2/A3→arch22)
pytest test/ -v
```

Run the functional tests for one operator:

```bash
NPU_DEVICE_ID=<device_id> python3 -m pytest test/<op>/<arch>/test_<op>.py -v
```

Here, `<arch>` is `arch35` (950) or `arch22` (A2/A3) according to the chip model, `<op>` is the operator name, and `<device_id>` is the device ID.

## Performance Tests

Run the performance tests for one operator:

```bash
NPU_DEVICE_ID=<device_id> python3 test/<op>/<arch>/benchmark_<op>.py
```

Here, `<arch>` is `arch35` (950) or `arch22` (A2/A3) according to the chip model, `<op>` is the operator name, and `<device_id>` is the device ID.

## Usage Examples

```python
import torch
import ops_gnn

# CSR segment max operation
src = torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=torch.float32, device='npu')
indptr = torch.tensor([0, 2, 4], dtype=torch.int32, device='npu')
result = ops_gnn.segment_max_csr(src, indptr)
print(result)  # output: tensor([[3, 4], [7, 8]], device='npu:0')

# torch_sparse compatibility: row indices <-> CSR rowptr
row = torch.tensor([2, 2, 4, 5, 5, 6], dtype=torch.long, device='npu')
rowptr = ops_gnn.ind2ptr(row, 8)          # replaces torch.ops.torch_sparse.ind2ptr(row, 8)
row2 = ops_gnn.ptr2ind(rowptr, 6)         # replaces torch.ops.torch_sparse.ptr2ind(rowptr, 6)

# COO row expansion; index must be sorted int64
src = torch.arange(20, dtype=torch.float32, device='npu').reshape(5, 4)
index = torch.tensor([0, 1, 1, 4], dtype=torch.int64, device='npu')
result = ops_gnn.gather_coo(src, index)
print(result.shape)  # output: torch.Size([4, 4])

# Expand segment features using CSR pointers
src = torch.tensor([[1, 2], [3, 4]], dtype=torch.float16, device='npu')
indptr = torch.tensor([0, 2, 5], dtype=torch.int64, device='npu')
result = ops_gnn.gather_csr(src, indptr)
print(result.shape)  # torch.Size([5, 2])

# torch_scatter-compatible indexed reduction
src = torch.randn(10, 6, 64, dtype=torch.float32, device='npu')
index = torch.randint(0, 4, (10,), dtype=torch.long, device='npu')
result = ops_gnn.scatter(src, index, dim=0, dim_size=4, reduce='sum')
print(result.shape)  # torch.Size([4, 6, 64])
```

## Operator List

| Operator | Description | Device Support | API Reference |
|----------|-------------|----------------|---------------|
| `gather_coo` | Expand source rows by sorted COO indices | NPU (A2/A3, 950) | [gather_coo — COO Row Expansion](docs/en/api_reference.md#gather_coo--coo-row-expansion) |
| `gather_csr` | Expands segment features using CSR pointers | NPU | [gather_csr - CSR Segment Expansion](docs/en/api_reference.md#gather_csr---csr-segment-expansion) |
| `index_select` / `index_select_scalar` | Gather elements of a flat tensor by index (DGL `aten::IndexSelect` parity) | NPU (A2/A3 arch22, 950 arch35) | [index_select — Gather a Flat Tensor by Index](docs/en/api_reference.md#index_select--gather-a-flat-tensor-by-index) |
| `segment_mm` | Segmented matmul: row blocks of `a` times the matching `b[r]` | NPU (A2/A3, arch22) | [segment_mm — Segmented Matmul](docs/en/api_reference.md#segment_mm--segmented-matmul) |
| `gather_mm_scatter` | Gather matmul accumulated into `idx_c` targets | NPU (A2/A3, arch22) | [gather_mm_scatter — Gather Matmul with Scatter Accumulation](docs/en/api_reference.md#gather_mm_scatter--gather-matmul-with-scatter-accumulation) |
| `disjoint_union_coo` | Concatenate COO matrices with cumulative offsets (DGL `DisjointUnionCoo` parity) | NPU (A2/A3 arch22, 950 arch35) | [disjoint_union_coo — COO concatenation](docs/en/api_reference.md) |
| `fps` | torch_cluster-compatible farthest point sampling | NPU (A2/A3 arch22, 950 arch35) | [fps — Farthest Point Sampling](docs/en/api_reference.md#fps--farthest-point-sampling) |
| `random_walk` | Uniform or node2vec-biased random walks on COO graphs | NPU | [random_walk — NPU Random Walk](docs/en/api_reference.md#random_walk--npu-random-walk) |
| `sample` | Uniform with-replacement CSR neighbor sampling (torch_sparse.sample parity) | NPU (A2/A3 arch22, 950 arch35) | [sample — CSR Neighbor Sampling](docs/en/api_reference.md#sample--csr-neighbor-sampling-torch_sparsesample-parity) |
| `subgraph` | Induced subgraph of a CSR graph on a node subset (nodes-order relabelling, optional original edge ids) | NPU (A2/A3 arch22, 950 arch35) | [subgraph — CSR Induced Subgraph](docs/en/api_reference.md#subgraph--csr-induced-subgraph) |
| `sample_adj` | Sample CSR neighbors and build a local adjacency (torch_sparse / pyg_lib `sample_adj` parity: `rowptr/col/n_id/e_id`) | NPU (A2/A3 arch22, 950 arch35) | [sample_adj — CSR Adjacency Sampling](docs/en/api_reference.md#sample_adj--csr-adjacency-sampling) |
| `segment_max_csr` | Segmented max reduction on CSR format | NPU | [segment_max_csr — CSR Segmented Max](docs/en/api_reference.md#segment_max_csr--csr-segmented-max) |
| `segment_csr` / `segment_*_csr` | int64 CSR segment reduction family (sum/add/mean/min/max) | NPU (A2/A3, 950) | [segment_csr — int64 CSR Segment Reductions](docs/en/api_reference.md#segment_csr--int64-csr-segment-reductions) |
| `segment_coo` / `segment_*_coo` | Sorted COO segment reduction family (sum/add/mean/min/max) | NPU (A2/A3, 950) | [segment_coo — Sorted COO segment reductions](docs/en/api_reference.md#segment_coo--sorted-coo-segment-reductions) |
| `segment_logsumexp` | Numerically stable segmented log-sum-exp on CSR format | NPU (A2/A3, 950) | [segment_logsumexp — CSR Segment Log-Sum-Exp](docs/en/api_reference.md#segment_logsumexp--csr-segment-log-sum-exp) |
| `segment_mm_backward_b` | Right-operand gradient of the segmented matmul: stacked `a_seg^T @ d_c_seg` | NPU (A2/A3, arch22) | [segment_mm_backward_b — Segmented Right-Operand Gradient](docs/en/api_reference.md#segment_mm_backward_b--segmented-right-operand-gradient) |
| `scatter_softmax` | Grouped softmax over an index (torch_scatter compatible, differentiable) | NPU (A2/A3, 950) | [scatter_softmax — Grouped Softmax](docs/en/api_reference.md#scatter_softmax--grouped-softmax) |
| `scatter_log_softmax` | Grouped log-softmax over an index (torch_scatter compatible, differentiable) | NPU (A2/A3, 950) | [scatter_log_softmax — Grouped Log-Softmax](docs/en/api_reference.md#scatter_log_softmax--grouped-log-softmax) |
| `scatter_logsumexp` | Grouped log-sum-exp over an index (torch_scatter compatible, differentiable) | NPU (A2/A3, 950) | [scatter_logsumexp — Grouped Log-Sum-Exp](docs/en/api_reference.md#scatter_logsumexp--grouped-log-sum-exp) |
| `scatter_std` | Grouped standard deviation over an index (torch_scatter compatible, differentiable) | NPU (A2/A3, 950) | [scatter_std — Grouped Standard Deviation](docs/en/api_reference.md#scatter_std--grouped-standard-deviation) |
| `edge_softmax` | Edge softmax over every CSR segment (DGL compatible, differentiable) | NPU (A2/A3, 950) | [edge_softmax — CSR Edge Softmax](docs/en/api_reference.md#edge_softmax--csr-edge-softmax) |
| `radius` / `radius_graph` | Radius neighbor search (torch_cluster compatible, Ascend 950PR) | NPU | [radius / radius_graph — Radius Neighbor Search](docs/en/api_reference.md#radius--radius_graph--radius-neighbor-search) |
| `knn` / `knn_graph` | Exact neighbor search and graph construction (Ascend 950PR) | NPU | [knn / knn_graph — Exact Neighbor Search](docs/en/api_reference.md#knn--knn_graph--exact-neighbor-search) |
| `nearest` | Global index of the nearest y point in the same batch | NPU (A2/A3, 950) | [nearest](docs/en/api_reference.md) |
| `grid_cluster` | Map point coordinates to linear int64 regular-grid IDs (torch_cluster compatible) | NPU (950, arch35) | [grid_cluster — Regular Grid Clustering](docs/en/api_reference.md) |
| `matrix_exp` | Compute the matrix exponential of batched square matrices | NPU (Ascend 950, arch35) | [matrix_exp — Matrix Exponential](docs/en/api_reference.md#matrix_exp--matrix-exponential) |
| `graclus_cluster` | Greedy graph clustering | NPU (A2/A3, 950) / CPU fallback for float64 | [graclus_cluster — Greedy Graph Clustering](docs/en/api_reference.md#graclus_cluster--greedy-graph-clustering) |
| `ind2ptr` | Sorted row indices to CSR row pointer (torch_sparse-aligned) | NPU | [ind2ptr — Sorted Row Indices to CSR Row Pointer](docs/en/api_reference.md#ind2ptr--sorted-row-indices-to-csr-row-pointer) |
| `coo_get_data` | Look up the first matching COO edge for each (row, col) query (DGL `COOGetData` parity) | NPU (A2/A3, arch22) | [coo_get_data — COO Edge-Pair Lookup](docs/en/api_reference.md#coo_get_data--coo-edge-pair-lookup) |
| `coo_get_data_and_indices` | Return every matching COO edge as (row, col, data) for each query (DGL `COOGetDataAndIndices` parity) | NPU (A2/A3, arch22) | [coo_get_data_and_indices — COO Multi-Edge Lookup](docs/en/api_reference.md#coo_get_data_and_indices--coo-multi-edge-lookup) |
| `ptr2ind` | CSR row pointer to row indices (torch_sparse-aligned) | NPU | [ptr2ind — CSR Row Pointer to Row Indices](docs/en/api_reference.md#ptr2ind--csr-row-pointer-to-row-indices) |
| `csr_transpose` | CSR structure to CSC (the structure half of torch_sparse `transpose`) | NPU (A2/A3, 950) | [csr_transpose — CSR Structural Transpose](docs/en/api_reference.md#csr_transpose--csr-structural-transpose) |
| `csr_to_coo` | CSR to COO: expand row ids and optionally reorder by `data_as_order` (aligned with DGL `CSRToCOO`) | NPU (950, arch35) | [csr_to_coo — CSR to COO](docs/en/api_reference.md#csr_to_coo--csr-to-coo) |
| `csr_get_row_nnz` | Per-row entry counts of a CSR matrix (in-degrees / row lengths) | NPU (A2/A3 arch22; 950 arch35) | [csr_get_row_nnz — CSR Row Entry Counts](docs/en/api_reference.md#csr_get_row_nnz--csr-row-entry-counts) |
| `csr_slice_rows` | Slice CSR rows by a row list or a contiguous range, returning CSR | NPU (A2/A3, arch22) | [csr_slice_rows — CSR Row Slicing](docs/en/api_reference.md#csr_slice_rows--csr-row-slicing) |
| `csr_get_data` | Per-pair CSR lookup returning the first matching entry value (aligned with DGL `CSRGetData`) | NPU (A2/A3 arch22; 950 arch35) | [csr_get_data — CSR Pair Lookup](docs/en/api_reference.md#csr_get_data--csr-pair-lookup) |
| `csr_get_data_and_indices` | Per-pair CSR lookup returning all matching edge ids and values (ops_gnn extension, not the DGL triple) | NPU (A2/A3 arch22; 950 arch35) | [csr_get_data_and_indices — CSR Full-Match Lookup](docs/en/api_reference.md#csr_get_data_and_indices--csr-full-match-lookup) |
| `csr_get_row_data` | Per-row CSR gather concatenating every entry value of the requested rows (aligned with DGL `CSRGetRowData`) | NPU (A2/A3 arch22; 950 arch35) | [csr_get_row_data — CSR Row Gather](docs/en/api_reference.md#csr_get_row_data--csr-row-gather) |
| `index_sort` | Stable index sort returning the sorted keys and the permutation (PyG-aligned) | NPU (A2/A3, 950) | [index_sort — Stable Index Sort](docs/en/api_reference.md#index_sort--stable-index-sort) |
| `sort_edge_index` | COO edge list sorted by source or destination node, with edge attributes moved (PyG-aligned) | NPU (A2/A3, 950) | [sort_edge_index — COO Edge List Sort](docs/en/api_reference.md#sort_edge_index--coo-edge-list-sort) |
| `neighbor_sampler` / `neighbor_sample` | Multi-hop uniform/weighted/temporal neighbor sampling with local subgraph mapping (PyG `neighbor_sample` parity) | NPU (A2/A3, arch22) | [neighbor_sampler — PyG Neighbor Sampling](docs/en/api_reference.md#neighbor_sampler--pyg-neighbor-sampling) |
| `scatter` / `scatter_*` | torch_scatter-compatible indexed reductions | NPU / CPU fallback for float64 and int64 | [scatter — Scatter Reductions](docs/en/api_reference.md#scatter--scatter-reductions) |
| `spmm` | CSR copy/binary messages with sum/max/min/mean aggregation | NPU (A2/A3 arch22; 950 arch35) | [spmm — Rank-1 and Rank-2 CSR Aggregation](docs/en/api_reference.md#spmm--general-csr-aggregation) |
| `bspmm` | Rank-3-and-higher CSR copy/binary message aggregation | NPU (A2/A3 arch22; 950 arch35) | [bspmm — Higher-Rank CSR Aggregation](docs/en/api_reference.md#bspmm--general-batched-csr-aggregation) |
| `spmm_csr_hetero` | Segmented heterogeneous CSR aggregation in one launch | NPU (A2/A3 arch22; 950 arch35) | [spmm_csr_hetero — Heterogeneous CSR Aggregation](docs/en/api_reference.md#spmm_csr_hetero--heterogeneous-csr-aggregation) |
| `sddmm_csr` | Generalized CSR SDDMM | NPU (A2/A3, arch22) | [sddmm_csr — Generalized CSR SDDMM](docs/en/api_reference.md#sddmm_csr--generalized-csr-sddmm) |
| `sddmm_coo` | Generalized COO SDDMM | NPU (A2/A3, arch22) | [sddmm_coo — Generalized COO SDDMM](docs/en/api_reference.md#sddmm_coo--generalized-coo-sddmm) |
| `coo_row_wise_topk` | COO row-wise top-k selection (assembler) | NPU (A2/A3, arch22) | [coo_row_wise_topk — COO Row-wise Top-k Selection](docs/en/api_reference.md#coo_row_wise_topk--coo-row-wise-top-k-selection) |
| `coo_row_wise_sampling_uniform` | Uniform COO row sampling (assembler) | NPU (A2/A3, arch22) | [coo_row_wise_sampling_uniform — Uniform COO Row Sampling](docs/en/api_reference.md#coo_row_wise_sampling_uniform--uniform-coo-row-sampling) |
| `csr_row_wise_sampling_biased` | Tag-bucketed biased CSR row sampling | NPU (A2/A3, arch22) | [csr_row_wise_sampling_biased — Tag-bucketed Biased CSR Row Sampling](docs/en/api_reference.md#csr_row_wise_sampling_biased--tag-bucketed-biased-csr-row-sampling) |
| `csr_row_wise_topk` | CSR row-wise top-k selection | NPU (A2/A3, arch22) | [csr_row_wise_topk — CSR Row-wise Top-k Selection](docs/en/api_reference.md#csr_row_wise_topk--csr-row-wise-top-k-selection) |
| `csr_row_wise_per_etype_sampling_uniform` | Per-edge-type uniform COO row-wise sampling | NPU (A2/A3, arch22) | [csr_row_wise_per_etype_sampling_uniform — Per-Edge-Type Uniform COO Sampling](docs/en/api_reference.md#csr_row_wise_per_etype_sampling_uniform--per-edge-type-uniform-coo-sampling) |
| `coo_row_wise_sampling` | Probability/mask-weighted COO row sampling (assembler) | NPU (A2/A3, arch22) | [coo_row_wise_sampling — Probability/Mask-Weighted COO Row Sampling](docs/en/api_reference.md#coo_row_wise_sampling--probabilitymask-weighted-coo-row-sampling) |
| `csr_row_wise_sampling_uniform` | Uniform CSR row-wise neighbor sampling | NPU (A2/A3, arch22) | [csr_row_wise_sampling_uniform — Uniform CSR Row-wise Sampling](docs/en/api_reference.md#csr_row_wise_sampling_uniform--uniform-csr-row-wise-neighbor-sampling) |
| `coo_row_wise_per_etype_sampling` | Per-edge-type weighted COO row sampling (assembler) | NPU (A2/A3, arch22) | [coo_row_wise_per_etype_sampling — Per-edge-type Weighted COO Row Sampling](docs/en/api_reference.md#coo_row_wise_per_etype_sampling--per-edge-type-weighted-coo-row-sampling) |
| `csr_row_wise_sampling` | Probability/mask-weighted CSR row sampling | NPU (A2/A3, arch22) | [csr_row_wise_sampling — Probability/Mask-Weighted CSR Row Sampling](docs/en/api_reference.md#csr_row_wise_sampling--probabilitymask-weighted-csr-row-sampling) |
| `coalesce` | PyG edge coalescing: sort + segment reduction, aligned with `torch_geometric.utils.coalesce` | NPU (950 / A2 / A3) | [coalesce — PyG Edge Coalescing](docs/en/api_reference.md#coalesce--pyg-edge-coalescing) |
| `coo_to_csr` | Stable row-wise COO edge list to CSR (aligned with DGL `COOToCSR`) | NPU (A2/A3 arch22; 950 arch35) | [coo_to_csr — COO Edge List to CSR](docs/en/api_reference.md#coo_to_csr--coo-edge-list-to-csr) |
| `coo_is_nonzero` | Check whether each (row, col) COO edge exists (DGL `COOIsNonZero` parity) | NPU (A2/A3, arch22) | [coo_is_nonzero — COO Edge Presence Check](docs/en/api_reference.md#coo_is_nonzero--coo-edge-presence-check) |
| `csr_row_wise_sampling_uniform_fused` | Uniform CSR sampling fused with seed mapping | NPU (A2/A3, arch22) | [csr_row_wise_sampling_uniform_fused — Uniform CSR Sampling Fused with Seed Mapping](docs/en/api_reference.md#csr_row_wise_sampling_uniform_fused--uniform-csr-sampling-fused-with-seed-mapping) |
| `spspmm` | Sparse x sparse matmul aligned with `torch_sparse.spspmm`, row-major coalesced COO output | NPU (950 / A2 / A3) | [spspmm — Sparse x Sparse Matmul](docs/en/api_reference.md#spspmm--sparse-x-sparse-matmul) |
| `spadd` | Sparse matrix addition aligned with `torch_sparse.spadd`, `alpha`-weighted, row-major coalesced COO output | NPU (950 / A2 / A3) | [spadd — Sparse Matrix Addition](docs/en/api_reference.md#spadd--sparse-matrix-addition) |

## Experimental Operators

Experimental operators live in `experimental/<op>/` and share the regular build
infrastructure. They are enabled by default. Disable them with
`scripts/build.sh python --no-experimental`, `OPSGNN_BUILD_EXPERIMENTAL=OFF` for pip,
or `-DOPSGNN_BUILD_EXPERIMENTAL=OFF` for CMake. Rebuild and reinstall after switching;
OFF builds do not install `ops_gnn.experimental`.

See [Adding Experimental Operators](docs/en/development_guide.md#adding-experimental-operators).

## Development Guide

### Adding a New NPU Operator

1. Create AscendC kernel files (`.cpp`) and headers (`.h`) in `csrc/npu/<op>/op_kernel/<arch>/`
2. Create operator interface implementation (`.cpp`) and header (`.h`) in `csrc/npu/<op>/op_host/`
3. Add PyTorch bindings in `csrc/pybind.cpp`
4. Create Python interface declaration files in `python/ops_gnn/`
5. Update `python/ops_gnn/__init__.py` to export the new function
6. Add `golden.py`, `test_<op>.py`, and `benchmark_<op>.py` under `test/<op>/<arch>/`

Here, `<op>` is the operator name, and `<arch>` is `arch35` (950) or `arch22` (A2/A3) according to the chip model.

## License

CANN Open Software License Agreement Version 2.0

Third-party copyrights and complete licenses are retained in [LICENSE](LICENSE).
KNN adaptation scope is documented in the [API reference](docs/en/api_reference.md#knn-third-party-sources).

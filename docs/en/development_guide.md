# ops-gnn Development Guide

This document provides guidance on development environment setup, operator development, and testing for the ops-gnn library.

## Environment Setup

### Install CANN

#### Pre-installation

For offline installation, click [here](https://www.hiascend.com/developer/download/community/result?module=cann) to download the CANN package and upload it to any path on the installation environment.

#### Install CANN

CANN 9.1.0 or later and HDK (driver/firmware) 25.7.rc1 or later are required. Other versions are not currently supported.

```sh
chmod +x Ascend-cann-toolkit_${VERSION}_linux-$(arch).run
./Ascend-cann-toolkit_${VERSION}_linux-$(arch).run --install
```

Where `${VERSION}` is the CANN version (e.g., 9.1.0) and `$(arch)` is the CPU architecture.

#### Post-installation Configuration

```bash
source /usr/local/Ascend/cann/set_env.sh
```

If CANN is installed in a custom path, run:

```bash
source ${install_path}/cann/set_env.sh
```

### Detailed CANN Installation Guide

Visit [Ascend Documentation](https://www.hiascend.com/document) → CANN Community Edition → Software Installation for detailed installation steps based on your environment, OS, and use case.

### Dependencies

ops-gnn depends on the following components:

| Component | Version | Description |
|-----------|---------|-------------|
| Python | 3.9+ | |
| CMake | 3.18+ | C++ build system |
| GCC | 7.0+ | C++17 compiler |
| PyTorch | 2.7+ | Ascend-adapted version from Ascend Community |
| torch_npu | Matched to PyTorch and CANN | PyTorch NPU device backend |
| CANN Toolkit | 9.1.0+ | AscendC compiler, Bisheng compiler, runtime libraries |
| HDK (driver/firmware) | 25.7.rc1+ | Ascend hardware driver and firmware |

`torch` and `torch_npu` must be obtained from the [Ascend Community Download Page](https://www.hiascend.com/developer/download/community) for Ascend hardware-adapted versions.

The supported platforms are Ascend 950 (arch35) and A2/A3 (910B/910C, arch22); other platforms are not supported.

glibc 2.41 is not supported.

```sh
# System toolchain
sudo apt install build-essential cmake

# Test dependencies (optional)
pip install pytest pytest-cov
```

### Install ops-gnn

```sh
# Method 1: pip development mode
python3 -m pip install --no-build-isolation --no-deps -e .

# Method 2: Build script
cd scripts
./build.sh python
cd ..

# Method 3: CMake manual build
mkdir build_cmake && cd build_cmake
cmake ..
cmake --build .
cd ..
```

## Project Architecture

### Layered Architecture

ops-gnn adopts a layered architecture of PyTorch extension + AscendC kernel:

```text
+---------------------------------------------+
|              Python Interface Layer           |
|   python/ops_gnn/<op>.py                    |
|   (Type annotations, parameter preprocessing,|
|    documentation)                            |
+---------------------------------------------+
|              PyTorch Binding Layer            |
|   csrc/pybind.cpp                           |
|   (PYBIND11_MODULE registration, param map)  |
+---------------------------------------------+
|              Host-side Operator Layer         |
|   csrc/npu/<op>/op_host/<op>.cpp/.h            |
|   (Argument parsing, Tiling calc,            |
|    Kernel launch, stream management)         |
+---------------------------------------------+
|              AscendC Kernel Layer             |
|   csrc/npu/<op>/op_kernel/<arch>/<op>.cpp/.h          |
|   (AscendC SIMT/VF programming,              |
|    vector computation, data movement)        |
+---------------------------------------------+
```

**Architecture Description:**

- **Python Interface Layer**: Provides user-friendly Python API with type annotations, docstrings, and usage examples
- **PyTorch Binding Layer**: Exposes C++ functions to Python via pybind11, handles Tensor parameter passing
- **Host-side Operator Layer**: Runs on host CPU, responsible for parameter validation, Tiling data computation, AscendC Kernel launch, and Stream synchronization
- **AscendC Kernel Layer**: Runs on NPU device (AIV cores), implements core computation logic

### Directory Structure

```text
ops-gnn
├── csrc/                           # C++/AscendC source code
│   ├── pybind.cpp                  # PyTorch binding code
│   └── npu/                        # NPU-related code (organized by operator)
├── docs/                           # Docs (API reference: docs/*/api_reference.md)
├── python/                         # Python source code
│   └── ops_gnn/                    # Python package
├── test/                           # Tests organized as <operator>/<arch>
├── scripts/                        # Build scripts
│   └── build.sh                    # Unified build/test script (python/cpp/all/test)
├── cmake/                          # CMake configuration
│   └── OpsGNNConfig.cmake.in       # CMake package config template
├── CMakeLists.txt                  # CMake build configuration
├── setup.py                        # Python install script (setuptools + cmake)
├── setup.cfg                       # setuptools configuration
├── pyproject.toml                  # Modern Python project config
├── MANIFEST.in                     # Packaging manifest
└── LICENSE                         # CANN License
```

Each operator directory under `csrc/npu` contains `op_host` and `op_kernel/<arch>`. Each operator directory under `test` contains `golden.py`, a functional test file, and a performance test file. Here, `<arch>` is the directory name for the target architecture.

### Core File Descriptions

| File | Description |
|------|-------------|
| `csrc/pybind.cpp` | PyTorch binding entry, registers all C++ operators to Python via `PYBIND11_MODULE` |
| `csrc/npu/<op>/op_host/<op>.h` | Host-side operator interface declaration |
| `csrc/npu/<op>/op_host/<op>.cpp` | Host-side operator implementation: Tensor dimension parsing, Tiling calc, dtype dispatch, Stream management |
| `csrc/npu/<op>/op_kernel/<arch>/<op>.h` | Kernel Launch function declaration (Host-side call entry) |
| `csrc/npu/<op>/op_kernel/<arch>/<op>.cpp` | Kernel Launch implementation + explicit template instantiation + `<<<>>>` launch syntax |
| `csrc/npu/<op>/op_kernel/<arch>/<op>_kernel.h` | AscendC Kernel core class implementation (Init → Process → Compute pipeline) |
| `csrc/npu/<op>/op_kernel/<arch>/<op>_tiling.h` | Tiling data structure definition (parameter struct passed to Device side) |
| `python/ops_gnn/<op>.py` | Python interface: type annotations, default value handling, calls `_pybind.<op>` |
| `python/ops_gnn/__init__.py` | Package entry, imports from modules and registers to `__all__` |
| `python/ops_gnn/typing.py` | Type aliases (`Tensor`, `OptTensor`) |

## Coding Standards

### Naming Conventions

**C++ Layer:**

- File names: lowercase underscore-separated, e.g., `segment_max_csr_kernel.h`
- Function names: PascalCase, e.g., `LaunchSegmentMaxCsrKernel`
- Struct names: PascalCase, e.g., `SegmentMaxCsrTilingData`
- Class names: PascalCase, e.g., `SegmentMaxCsrKernel`
- Template parameters: PascalCase or single uppercase letter, e.g., `typename T`

**Python Layer:**

- File names: lowercase underscore-separated, e.g., `segment_max_csr.py`
- Function names: lowercase underscore-separated, e.g., `segment_max_csr`
- Consistent with PyTorch style

### Code Style

- C++ follows C++17 standard, uses `#pragma once` for header guards
- AscendC Kernel uses `__aicore__`, `__global__`, `__gm__` modifiers
- Use APIs under namespace `AscendC`
- Python interfaces use type annotations (`Tensor`, `OptTensor`, `Optional[Tensor]`)
- Each file includes CANN Open Software License copyright header

### File Organization

Each operator strictly follows the following file split:

```text
csrc/npu/<op>/
├── op_host/
│   ├── <op>.h          # Host interface declaration
│   └── <op>.cpp        # Host implementation
└── op_kernel/
    └── <arch>/
        ├── <op>.h               # Kernel Launch declaration
        ├── <op>.cpp             # Kernel Launch implementation + template instantiation
        ├── <op>_kernel.h        # Kernel core class (simple ops can merge into <op>.cpp)
        └── <op>_tiling.h        # Tiling struct
```

## Build System

### CMake Build

CMakeLists.txt compiles AscendC Kernels and PyTorch binding library:

1. Uses Bisheng compiler to compile Kernel source files into `libopsgnn_npu_kernel.so`
2. Compiles `csrc/pybind.cpp` + host-side code into `_pybind.so`
3. Outputs artifacts to `output/kernel/`

Key CMake variables:

| Variable | Description | Default |
|----------|-------------|---------|
| `NPU_ARCH` | NPU architecture | Both architectures build by default; `dav-3510` selects 950 and `dav-2201` selects A2/A3 |
| `WITH_PYTHON` | Enable Python binding build | `ON` |
| `ASCEND_HOME_PATH` | CANN installation path | Read from env |
| `Python3_ROOT_DIR` | Python root directory | Auto-exported by build.sh |

### setuptools Build

`setup.py` invokes CMake to compile and generate a wheel package. `build_with_cmake()` cleans old `CMakeCache.txt` before building to avoid path inconsistencies from pip temp directories.

## Testing Guide

### Running Functional Tests

```sh
# Run all functional tests for the local chip model (950→arch35, A2/A3→arch22)
pytest test/ -v
# Or target a directory directly
pytest test/spmm_max/arch22/test_spmm_max.py -v                       # One arch22 operator
pytest test/segment_max_csr/arch35/test_segment_max_csr.py -v             # Single operator test
pytest test/segment_max_csr/arch35/test_segment_max_csr.py::test_segment_max_csr_basic -v  # Single test case
```

> Note: `pytest test/` only collects the directory matching the local chip model — on 950 only `arch35` runs (`arch22` is ignored), on A2/A3 only `arch22` runs (`arch35` is ignored).

### Running Performance Tests

```sh
NPU_DEVICE_ID=<device_id> python test/<op>/<arch>/benchmark_<op>.py
```

Here, `<op>` is the operator name, and `<device_id>` is the device ID.

### Functional Test Writing Pattern

1. `torch.npu.set_device(int(os.environ.get("NPU_DEVICE_ID", 0)))` to specify NPU device
2. `torch.manual_seed(42)` for reproducibility
3. Use `.npu()` method to create NPU Tensor (e.g., `torch.randint(...).npu()`)
4. Call `ops_gnn.<op>(...)`
5. Verify results: device type, shape, numerical correctness

### Functional Test Coverage Requirements

| Scenario | Description |
|----------|-------------|
| Basic functionality | Typical input |
| Different dtypes | float32, float16, int32, int16 |
| Edge cases | Empty segment, single element |
| Optional parameters | optional_out |
| Multi-dimensional input | 2D/3D Tensor |
| Broadcast scenarios | indptr broadcasting |

## Operator Development Walkthrough

This section uses `segment_max_csr` as an example to illustrate the operator development process.

### Call Chain Analysis

```text
User Code
    └─→ ops_gnn.segment_max_csr(src, indptr, optional_out)
            │  python/ops_gnn/segment_max_csr.py
            │  (legacy optional-argument handling; Gather COO passes None explicitly through pybind)
            └─→ _pybind.segment_max_csr(src, indptr, optional_out)
                    │  csrc/pybind.cpp
                    │  (PYBIND11_MODULE registration)
                    └─→ segment_max_csr()  [Host]
                            │  csrc/npu/segment_max_csr/op_host/segment_max_csr.cpp
                            │  (dimension parsing, Tiling fill, dtype dispatch, Stream management)
                            └─→ LaunchSegmentMaxCsrKernel<T>()
                                    │  csrc/npu/segment_max_csr/op_kernel/<arch>/segment_max_csr.cpp
                                    │  (get AIV core count, <<<>>> launch)
                                    └─→ segment_max_csr_kernel<T>  [Device]
                                            │  segment_max_csr_kernel.h
                                            │  (Init → Process → Compute pipeline)
```

Each layer's responsibilities:

- **Python** (`python/ops_gnn/<op>.py`): Type annotations, optional param defaults, calls `_pybind.<op>`
- **PyBind** (`csrc/pybind.cpp`): `m.def("<op>", &func, py::arg(...), ...)` registers C++ function
- **Host** (`csrc/npu/<op>/op_host/`): Tensor dimension parsing → Tiling calc → `torch::empty` create output → dtype dispatch launch. Legacy operators may manage their own stream; Gather COO must reuse PyTorch's current NPU stream and must not create, synchronize, or destroy a private ACL stream.
- **Kernel Launch** (`csrc/npu/<op>/op_kernel/<arch>/<op>.cpp`): `GetCoreNumAiv()` get core count → `<<<coreNum, nullptr, stream>>>` launch → explicit template instantiation
- **Kernel Impl** (`<op>_kernel.h`): `Init()` parse Tiling + allocate Buffer/Event → `Process()` assign work range per Block → `Compute()` double-buffer pipeline (DataCopy → Max/Add → DataCopy)

### New Operator File Checklist

Using `segment_max_csr` as a template, each new operator needs:

```text
csrc/npu/<op>/op_host/
├── <op>.h                   # torch::Tensor <op>(torch::Tensor ...);
└── <op>.cpp                 # Host implementation

csrc/npu/<op>/op_kernel/<arch>/
├── <op>.h                   # template<typename T> void Launch<Op>Kernel(...);
├── <op>.cpp                 # Launch impl + template instantiation
├── <op>_kernel.h            # Kernel core class (Init/Process/Compute)
└── <op>_tiling.h            # struct <Op>TilingData { uint32_t/uint64_t ... };

python/ops_gnn/
└── <op>.py                  # Python interface

test/<op>/<arch>/
├── golden.py                # CPU/reference implementation
├── test_<op>.py             # Functional tests
└── benchmark_<op>.py        # Performance benchmark
```

Here, `<arch>` is `arch35` (950) or `arch22` (A2/A3) according to the chip model.

Additionally, two files must be modified:

- `csrc/pybind.cpp`: `#include "<op>/op_host/<op>.h"` + `m.def("<op>", ...)`
- `python/ops_gnn/__init__.py`: `from .<op> import <op>` + add to `__all__`

Simple operators can merge files: omit `_tiling.h` when no Tiling, merge `<op>_kernel.h` into `<op>.cpp` when logic is simple (see `ptr2ind`).

### Two Kernel Modes

| Feature | ptr2ind | segment_max_csr |
|---------|-----------|----------------|
| File count | 2 files (.h + .cpp) | launch + kernel + tiling (4 files) |
| Programming model | SIMT (`__simt_vf__` + `VF_CALL`) | Kernel class (TPipe + Buffer + Event) |
| Data movement | Direct GM read/write | DataCopy + double-buffer pipeline |
| Tiling | None (scalar params direct) | Tiling struct |
| Applicable | Element-wise ops | Reductions, segmentation, multi-stage pipelines |

### Development Process Summary

1. Create directory structure and files following `segment_max_csr`
2. Define the Tiling struct (no pointers; use 64-bit fields for shape, length, and address values where required)
3. Implement Kernel core class (Init → Process → Compute), use TPipe + Event for double-buffer pipeline
4. Implement Launch function, wrap `<<<>>>` with `#pragma GCC diagnostic`
5. Host side: dimension parsing → Tiling fill → `torch::empty` → dtype dispatch launch; operators requiring asynchronous semantics reuse PyTorch's current NPU stream instead of creating or synchronizing a private stream
6. Register with `m.def(...)` in `pybind.cpp`
7. Write Python interface (type annotations + docstring + default handling)
8. Update `__init__.py` exports
9. Write tests (at minimum: basic functionality, multiple dtypes, edge cases)

### segment_csr file responsibilities

The Host validates tensor metadata and selects the current-stream compute path.
Kernel entry points are `SegmentCsr` and `SegmentCsrVector`; Python exposes the
`segment_*_csr` family. Kernel files under `csrc/npu/segment_csr/op_kernel/arch35/`:

| File | Responsibility |
| --- | --- |
| `segment_csr.h` | Enums, dtype dispatch, vector eligibility and entry declarations |
| `segment_csr.cpp` | General SIMT reduction and packed accesses |
| `segment_csr_vec_kernel.cpp` | AIV transfers, synchronization and register dispatch |
| `segment_csr_extrema.h` | FP16/INT64 extrema and first-occurrence indices |
| `segment_csr_sum.h` | Sum/mean arithmetic and dtype-specific numeric behavior |
| `segment_csr_uniform.h` | Validate every pointer before selecting uniform segments |

The main header and translation unit use the operator name, matching neighboring
operators and the product-review request. The SIMT and AIV execution models keep
separate translation units. Their arithmetic and dispatch are unchanged by this
layout revision.

The product test directory follows `test/segment_csr/arch35/` and contains four files:

| File | Responsibility |
| --- | --- |
| `test_segment_csr.py` | All API, cross-call semantic and vector-route cases in one parameterized suite |
| `test_segment_csr_golden.py` | CPU golden regressions for exact integer mean |
| `golden.py` | Pure PyTorch CPU values and first-extremum index reference |
| `benchmark_segment_csr.py` | Standalone 29-shape timing; input and logging helpers are included here |

Consolidation retains every original test function, assertion and parameter
combination. Extended-suite and vector-suite dtype constants have distinct names
to preserve their different domains. On-device strided views remain explicitly
checked and internal-format warnings remain errors.

Task-specific baseline tables, acceptance/report drivers and profiler scripts
are distributed in the PR validation attachment under `validation_inputs/`.
They are not product test modules. Their complete 464-case correctness/performance
gate remains independent of routine pytest collection. To reproduce from the
product checkout after extracting that attachment:

```bash
PYTHONPATH=python python -m pytest test/segment_csr/arch35 test/segment_max_csr -q
CSR_PRODUCT_ROOT="$PWD" PYTHONPATH=python python /path/to/evidence/validation_inputs/run_segment_csr_acceptance.py --all --warmup 20 --iter 100
```

The external driver uses `CSR_PRODUCT_ROOT` solely to locate product sources and
binaries. Inputs, reference calculations, timing and the 0.45 threshold are retained.
Profiler runs remain a separate diagnostic and do not replace interface timing.


### segment_coo validation

Functional cases are consolidated into one module, with separate reference
and benchmark entry points. Install real CPU torch_scatter 2.1.2 using a CPU
wheel matching the Python/PyTorch environment; tests do not replace it with
skips or mocks. Load CANN and build the extension before running:

```bash
NPU_ARCH=dav-3510 python setup.py build_ext --inplace
PYTHONPATH=python python -m pytest test/segment_coo/arch35 -q -ra
for reduce in sum mean min max; do
  PYTHONPATH=python python test/segment_coo/arch35/benchmark_segment_coo.py \
    --reduce "$reduce" --warmup 20 --iter 100
done
```

### torch_sparse_spmm

See the [API reference](api_reference.md#torch_sparse_spmm) for constraints and examples.

#### File responsibilities

| File | Responsibility |
| --- | --- |
| `python/ops_gnn/torch_sparse_spmm.py` | torch_sparse adaptation, validation, topology caches and first-order gradients |
| `csrc/npu/torch_sparse_spmm/op_host/torch_sparse_spmm.cpp` | ATen APIs, argument validation and dispatch on the current NPU stream |
| `csrc/npu/torch_sparse_spmm/op_kernel/arch35/torch_sparse_spmm.h` / `.cpp` | Declarations and implementations of `TorchSparseSpmm` and its ValueGrad, Validate, Convert and PermuteValues helpers |
| `torch_sparse_spmm_kernel.h` / `torch_sparse_spmm_tiling.h` | Compute templates and shape parameters |
| `csrc/pybind.cpp` | Six central bindings in the ops_gnn package |

Entry names follow the neighboring `SegmentCsr` and `SegmentCoo` operators. Helper entries share the `TorchSparseSpmm` prefix.

#### Build and dependencies

Use Ascend 950 (dav-3510), CANN 9.1.0 and compatible PyTorch/torch_npu versions.
Install matching torch_sparse and torch_scatter packages; PyG tests additionally
require torch_geometric. Python annotations support the repository's Python 3.9+
range. From the ops-gnn repository root:

```bash
source /usr/local/Ascend/cann/set_env.sh
CANN_TARGET=950 NPU_ARCH=dav-3510 MAX_JOBS=2 python -m pip install --no-build-isolation --no-deps -e .
```

Rebuild after native source changes. This module is unavailable in dav-2201
builds. CMake discovers the host and architecture-specific kernel directories.
Bindings are defined in csrc/pybind.cpp; there is no independent extension package.

#### Tests and benchmark

Run from the repository root with the extension and NPU dependencies installed:

```bash
python -m pytest -q test/torch_sparse_spmm/arch35/test_torch_sparse_spmm.py
python test/torch_sparse_spmm/arch35/benchmark_torch_sparse_spmm.py --reduce sum --iter 100 --warmup 20
python test/torch_sparse_spmm/arch35/benchmark_torch_sparse_spmm.py --format coo --dtype fp32
```

The test directory contains only the benchmark, golden and functional test files.
Tests cover seven precision combinations, four reductions, gradients, validation,
cache invalidation and PyG GCN/GIN. Missing PyG dependencies skip only PyG cases.
The benchmark generates inputs in the script and reports synchronized average
call latency in milliseconds. Warm COO timing includes weight permutation and
SpMM; initial topology conversion is outside this average.
Task acceptance inputs, ATK and profiler tools are in a separate PR validation
attachment.

### spspmm

See the [API reference](api_reference.md#spspmm--sparse-x-sparse-matmul) for
constraints and examples.

#### File responsibilities

| File | Responsibility |
| --- | --- |
| `python/ops_gnn/spspmm.py` | Public API, COO validation, sort-and-merge pass for `coalesced=False` |
| `csrc/npu/spspmm/op_host/spspmm.cpp` | ATen API, int64-to-int32 narrowing, buffer allocation, `nnz(C)` readback and the five-stage dispatch on the current NPU stream |
| `csrc/npu/spspmm/op_kernel/common/spspmm_common.h` | Declarations shared by both architectures: scan chunk, candidate-slot limit, error-flag width and `SpspmmShape` |
| `csrc/npu/spspmm/op_kernel/arch35/spspmm.cpp` | 950 device entry points and `<<<>>>` launches |
| `csrc/npu/spspmm/op_kernel/arch35/spspmm_kernel.h` | arch35 SIMT kernels: coordinate narrowing and validation, histogram, three-pass prefix sum, candidate-product count, ordered merge and COO compaction |
| `csrc/npu/spspmm/op_kernel/arch35/spspmm_tiling.h` | Thread count, merge sentinel and other arch35 constants |
| `csrc/npu/spspmm/op_kernel/arch22/spspmm.cpp` / `spspmm_kernel.h` | arch22 classic AscendC kernels: per-block histogram, tiled three-pass prefix sum, per-row ordered merge (UB cursors with a global-cursor fallback) and compaction |
| `csrc/pybind.cpp` | `spspmm` binding, registered in both architecture branches |

The kernels are organised as `count -> compute -> compact`: a row histogram plus a
prefix sum build the CSR row pointers; every row counts its `sum nnzB(k)`
candidate upper bound, which is prefix summed; one execution unit per row (a block
on arch22, a thread on arch35) then merges the touched B rows with cursors,
accumulating products in ascending column order; the
unique counts are prefix summed once more, `nnz(C)` is read back, and the
candidates are compacted into the COO output. arch35 uses SIMT threads and device
atomics for the histogram; arch22 uses scalar `GetValue`/`SetValue` access with
`DataCopyPad` stores and aligns the blocks that neighbouring AIVs could share. The
column merge uses neither atomics nor shared memory on either architecture, so
both the structure and the values are deterministic.

#### Build and dependencies

Ascend 950 (`dav-3510`) uses CANN 9.1.0 and A2/A3 (`dav-2201`) uses CANN 9.2.x;
both need matching PyTorch/torch_npu and no further third-party dependencies.
From the repository root, for the target platform:

```bash
source /usr/local/Ascend/cann/set_env.sh
# Ascend 950 (arch35)
CANN_TARGET=950 NPU_ARCH=dav-3510 MAX_JOBS=2 python -m pip install --no-build-isolation --no-deps -e .
# A2/A3 (arch22)
CANN_TARGET=a2 NPU_ARCH=dav-2201 MAX_JOBS=2 python -m pip install --no-build-isolation --no-deps -e .
```

The new operator directory is collected by the repository CMake architecture
scan, so `CMakeLists.txt` needs no change.

#### Tests and benchmarks

```bash
python -m pytest -q test/spspmm/arch35/test_spspmm.py
python test/spspmm/arch35/benchmark_spspmm.py --iter 20
python -m pytest -q test/spspmm/arch22/test_spspmm.py
python test/spspmm/arch22/benchmark_spspmm.py --iter 20
```

The test directory holds the benchmark, the golden and the functional test only.
The golden accumulates in float64 on the CPU and the cases cover random shapes,
empty operands, `k == 1`, self loops, duplicate coordinates, cancelling weights,
a hub row, more rows than one prefix-sum chunk, the `coalesced=True` validation
and argument guards. The benchmark reports the native path on coalesced inputs
and the default merge path separately, each as the median of three rounds.

### spadd

See the [API reference](api_reference.md#spadd--sparse-matrix-addition) for
constraints and examples.

#### File responsibilities

| File | Responsibility |
| --- | --- |
| `python/ops_gnn/spadd.py` | Public API, COO validation, merge pass for `coalesced=False` (native `coalesce` on arch22, `argsort` + `scatter_add_` on 950) |
| `csrc/npu/spadd/op_host/spadd.cpp` | ATen API, int64-to-int32 narrowing, buffer allocation, `nnz(C)` readback and the five-stage dispatch on the current NPU stream |
| `csrc/npu/spadd/op_kernel/common/spadd_common.h` | Declarations shared by both architectures: scan chunk, error-flag width and `SpaddShape` |
| `csrc/npu/spadd/op_kernel/arch35/spadd.cpp` | 950 device entry points and `<<<>>>` launches (binary-search row pointers, per-row union count, three-pass scan, per-row merge) |
| `csrc/npu/spadd/op_kernel/arch35/spadd_kernel.h` | arch35 SIMT kernels: coordinate narrowing and validation, row pointers and column-order check, per-row union count, scan |
| `csrc/npu/spadd/op_kernel/arch35/spadd_merge.h` | arch35 ordered union merge and COO stores |
| `csrc/npu/spadd/op_kernel/arch35/spadd_tiling.h` | Thread count and other arch35 constants |
| `csrc/npu/spadd/op_kernel/arch22/spadd.cpp` / `spadd_kernel.h` / `spadd_merge.h` | arch22 classic AscendC kernels: narrowing and validation, row pointers and column-order check, per-row union count, three-pass scan, ordered union merge and COO compaction |
| `csrc/pybind.cpp` | `spadd` binding, registered in both architecture branches |

The kernels run as `narrow and validate -> row pointers -> per-row union count ->
scan -> per-row merge into COO`. The row pointers come from a binary search over
the sorted row ids plus one linear walk. Every row merges the two operand rows in
ascending column order: a column present on both sides holds
`value_a + alpha * value_b`, a column present on one side only holds that side
(the right side scaled by `alpha`). The union counts are prefix summed, `nnz(C)`
is read back, and the rows are written out as coalesced COO. Neither side uses
atomics or shared memory, so the structure and the values are deterministic. The
arch22 kernels store every global-memory result through `DataCopyPad` and
partition their parallel passes on whole 32-byte blocks.

#### Build and dependencies

Same as `spspmm`: Ascend 950 (`dav-3510`) uses CANN 9.1.0 and A2/A3
(`dav-2201`) uses CANN 9.2.x; both need matching PyTorch/torch_npu and no further
third-party dependencies. From the repository root, for the target platform:

```bash
source /usr/local/Ascend/cann/set_env.sh
# Ascend 950 (arch35)
CANN_TARGET=950 NPU_ARCH=dav-3510 MAX_JOBS=2 python -m pip install --no-build-isolation --no-deps -e .
# A2/A3 (arch22)
CANN_TARGET=a2 NPU_ARCH=dav-2201 MAX_JOBS=2 python -m pip install --no-build-isolation --no-deps -e .
```

#### Tests and benchmarks

```bash
python -m pytest -q test/spadd/arch35/test_spadd.py
python test/spadd/arch35/benchmark_spadd.py --iter 20
python -m pytest -q test/spadd/arch22/test_spadd.py
python test/spadd/arch22/benchmark_spadd.py --iter 20
```

The test directory holds the benchmark, the golden and the functional test only.
The golden accumulates in float64 on the CPU and the cases cover random shapes,
empty operands, the union of disjoint patterns, duplicate coordinates,
cancelling weights, `alpha` scaling only the right operand, more rows than one
scan chunk, a hub row, the `coalesced` validation and argument guards. The
benchmark reports the native path on coalesced inputs and the default merge path
separately, each as the median of three rounds.

## Adding Experimental Operators

Regular operators continue to follow the existing operator development example.
This section describes adding an operator to `ops_gnn.experimental`.

### 1. Create sources, tests, and design documents

For `new_op`, create only the implemented architectures: `arch22` for A2/A3 and
`arch35` for 950. Do not create empty kernel directories for unsupported targets.

```text
experimental/
├── __init__.py
└── new_op/
    ├── __init__.py
    ├── new_op.py
    ├── op_host/new_op.h, new_op.cpp
    ├── op_kernel/arch22/...
    ├── op_kernel/arch35/...
    └── docs/
        ├── zh/new_op_design.md
        └── en/new_op_design_en.md
test/experimental/new_op/
├── __init__.py
└── arch22/ or arch35/
    ├── __init__.py
    ├── golden.py
    ├── test_new_op.py
    └── benchmark_new_op.py
```

Host/kernel organization follows regular operators. Add `__init__.py` at each
test package level and import the reference with `from .golden import ...`.
Optional shared tools belong in `experimental/common/`. Python tools with package
initializers are installed as `ops_gnn.experimental.common`; C++ headers use the
experimental include path. `common` is excluded from operator source discovery.

### 2. Register the native interface

CMake discovers architecture-specific kernel sources and their corresponding
Host sources, generating both the manifest and `OPSGNN_EXPERIMENTAL_HAS_NEW_OP`.
Do not maintain a separate support list or add a dedicated build target per operator.
Guard both the include and registration in `csrc/pybind.cpp`:

```cpp
#if defined(OPSGNN_WITH_EXPERIMENTAL) && defined(OPSGNN_EXPERIMENTAL_HAS_NEW_OP)
#include "experimental/new_op/op_host/new_op.h"
#endif
```

Inside the existing `PYBIND11_MODULE`, replace the empty experimental submodule
creation with:

```cpp
#ifdef OPSGNN_WITH_EXPERIMENTAL
    py::module_ exp = m.def_submodule("experimental");
#ifdef OPSGNN_EXPERIMENTAL_HAS_NEW_OP
    exp.def("new_op", &opsgnn::NewOp);  // Add py::arg entries for the actual signature.
#endif
#endif
```

Subsequent operators reuse this `exp` submodule with their own per-operator guards.

### 3. Add the Python wrapper and exports

`experimental/new_op/new_op.py` imports `_pybind` from `ops_gnn` and resolves
`_pybind.experimental.new_op` at call time. If the current variant lacks the native
function, raise an error describing supported devices and how to rebuild.
Do not require the native function to exist when importing the wrapper module.

Export the function from `experimental/new_op/__init__.py`:

```python
from .new_op import new_op

__all__ = ["new_op"]
```

After the empty `__all__` in `experimental/__init__.py`, add:

```python
try:
    from .new_op import new_op
except ModuleNotFoundError as exc:
    if exc.name != __name__ + ".new_op":
        raise
else:
    __all__.append("new_op")
```

A regular installation packages the union of wrappers compiled into the selected
variants, so an operator subpackage may be absent. This guard handles only that
absence; missing dependencies inside an installed subpackage must still fail.
Commit wrappers and initializers as source. `setup.py` maps their installed paths
automatically. Do not maintain a second source copy, modify
`python/ops_gnn/__init__.py`, or add experimental interfaces to the regular `__all__`.

### 4. Build and call the operator

Load the corresponding CANN/PyTorch environment and use any README build method.
Experimental support is enabled by default. Rebuild and reinstall after switching:

```bash
# Method 1
OPSGNN_BUILD_EXPERIMENTAL=OFF python3 -m pip install --no-build-isolation --no-deps -e .
# Method 2, from the repository root
(cd scripts && ./build.sh python --no-experimental)
# Method 3
cmake -S . -B build_cmake -DOPSGNN_BUILD_EXPERIMENTAL=OFF
cmake --build build_cmake
```

To re-enable support, use `ON` for method 1, omit `--no-experimental` for method 2,
and explicitly pass `-DOPSGNN_BUILD_EXPERIMENTAL=ON` for method 3 to replace the OFF cache.

```python
import ops_gnn.experimental as exp
exp.new_op(...)
```

### 5. Update documentation

When adding an operator, describe it and link its API documentation from the
experimental sections of both READMEs. Create an “experimental 算子” section in
`docs/zh/api_reference.md` and an “Experimental Operators” section in
`docs/en/api_reference.md`, then add the corresponding API entries beneath them.
If those sections already exist, append the entries to them. Keep bilingual design documents under the
operator's own `docs/zh|en/` directories, outside the regular design-document tree.
Do not create a separate README.

### 6. Validation

Developers run their own Python API tests for the supported architecture, for example
`python3 -m pytest test/experimental/new_op/`.
OFF builds exclude the experimental subtree through the root `test/conftest.py`;
internal loading errors in an installed package are not skipped.

Verify that default builds compile both regular and experimental operators and collect
all tests for both groups on the current architecture. With
`OPSGNN_BUILD_EXPERIMENTAL=OFF` or `--no-experimental`, exclude experimental compilation,
Python package installation, and test collection while preserving regular builds and tests.

## More Resources

- **[Back to README](../../README_en.md)**
- **[AscendC Programming Guide](https://www.hiascend.com/document)**
- **[PyTorch C++ Extensions](https://pytorch.org/tutorials/advanced/cpp_extension.html)**
- **[CANN Community Edition Docs](https://www.hiascend.com/document)**

## torch_sparse utility interfaces

### Build and activation

This module targets Ascend 950 (`dav-3510`). It uses the repository CMake build, the `ops_gnn._pybind` extension and `libopsgnn_npu_kernel.so`. After loading CANN and installing compatible PyTorch and torch_npu packages, install from the repository root:

```bash
NPU_ARCH=dav-3510 python3 -m pip install . --no-build-isolation
```

Install `torch_sparse` to use its `SparseTensor` frontend. Import ops_gnn to activate NPU implementations:

```python
import torch
import torch_npu
import ops_gnn

row = torch.tensor([0, 0, 1], dtype=torch.int64, device="npu")
col = torch.tensor([0, 1, 1], dtype=torch.int64, device="npu")
mask = ops_gnn.non_diag_mask(row, col, 2, 2, 0)
```

There is no separate `_C.so` or standalone build script. The utility operator maintains a separate random-walk contract from the existing `ops_gnn.random_walk` node2vec/p/q interface, which remains unchanged. These kernels are unavailable on other architectures; on Ascend A2/A3 `import ops_gnn` also installs the `set_diag`/`fill_diag` frontend and enables the arch22 `non_diag_mask` kernel, while `torch_sparse_random_walk*` remains 950-only.


### Tests

`test/torch_sparse_utils/arch35/` contains only functional and accuracy tests in `test_torch_sparse_utils.py`, `test_functional.py`, and independent CPU `golden.py`. Coverage includes exact values, metadata errors, dead ends, shared-random walks, native RNG reproducibility, replacement-value contracts, public keyword arguments, empty starts, isolated graphs, CSR conversions, and empty sparse inputs. `test/torch_sparse_utils/arch22/` covers the A2/A3 mask, diagonal insertion, CSR conversions and optional `torch_sparse` frontend contracts; frontend and PyG layer cases skip when `torch_sparse` is not installed. Tests require PyTorch, torch_npu and this repository's extension. Set `NPU_DEVICE_ID` to choose the device.

```bash
NPU_DEVICE_ID=0 python -m pytest test/torch_sparse_utils/arch35 -q
NPU_DEVICE_ID=0 python -m pytest test/torch_sparse_utils/arch22 -q
```

Performance monitoring belongs to the future pipeline; no performance script is included in the product test directory. The complete task-book performance matrix and existing per-case records remain in the separate acceptance evidence.

Full task fixtures, GPU baselines, 400-case functional/performance tools, profiler and optional upstream compatibility tests are retained in the PR validation attachment. Its fixed2 group overlaps mask200/walk200: there are 400 unique performance cases, not402. Functional400 uses a different generated matrix; public multi-neighbor walks are not claimed as cross-backend EXACT. Preserve the original task timing/memory criteria, complete case sets, failures/skips and source/binary identities when reproducing that evidence.

See the [API reference](api_reference.md).

## Experimental Operators

Experimental operators expose their interfaces through `ops_gnn.experimental`.

The framework is enabled by default. Disable it with
`scripts/build.sh python --no-experimental`, `OPSGNN_BUILD_EXPERIMENTAL=OFF` for pip,
or `-DOPSGNN_BUILD_EXPERIMENTAL=OFF` for CMake. Rebuild and reinstall after switching.
OFF builds raise standard `ModuleNotFoundError` when importing the package and
exclude `test/experimental/` from pytest collection.

See [Adding Experimental Operators](#adding-experimental-operators) for source
layout, native registration, Python exports, and documentation.

### Operator API documentation

For each new experimental operator, add its API entry to the experimental sections
of `docs/zh/api_reference.md` and `docs/en/api_reference.md`. Create those sections
when adding the operator if they do not exist yet. Document its signature,
parameters and constraints, return values, supported devices and architectures,
and usage examples. Link to the corresponding API entries from both READMEs.

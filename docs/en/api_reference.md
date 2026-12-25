<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# ops-gnn API Reference

This document provides detailed API interface documentation for the ops-gnn library, including operator signatures, parameter descriptions, return values, and usage examples.

## Type Definitions

### Tensor

```python
import torch
Tensor = torch.Tensor
```

Tensor on NPU device, memory managed by PyTorch.

### OptTensor

```python
from typing import Optional
OptTensor = Optional[torch.Tensor]
```

Optional Tensor type for parameters that may have default values. `None` is represented explicitly at the pybind boundary; a valid empty Tensor remains a real `out` argument.

---

## Core Operator APIs

### nearest — Batched Nearest Neighbor Indices

```python
def nearest(x: Tensor, y: Tensor,
            batch_x: Optional[Tensor] = None,
            batch_y: Optional[Tensor] = None) -> Tensor:
```

On Ascend A2/A3 (arch22 / `dav-2201`) and Ascend 950 (arch35), return the global int64 index of the nearest y point in the same batch for each x point. The output has shape [N]. Inputs share an NPU and float16/float32 dtype, with shapes [N,F]/[M,F]; 1-D inputs use F=1. Both dtypes use FP32 distance arithmetic and choose the smallest global y index on ties.

Optional batches are nonnegative sorted 1-D int64 labels of length N/M on the input device, with matching nonempty label sets; an omitted batch means zero. Invalid batches raise ValueError. Noncontiguous inputs are supported. Empty x without batches returns an empty output; nonempty x with empty y is rejected. NaN/Inf coordinates and F=0 are rejected.

```python
import torch
import ops_gnn

x = torch.tensor([[0., 0., 0.], [9., 0., 0.]], device="npu")
y = torch.tensor([[1., 0., 0.], [10., 0., 0.]], device="npu")
indices = ops_gnn.nearest(x, y)  # tensor([0, 1], device='npu:0')
```

Computation uses architecture-specific Ascend C kernels (`arch35` and `arch22` / `dav-2201`) registered at `torch.ops.torch_cluster.nearest` and exported through `ops_gnn.nearest` on both targets. No CPU/scipy fallback or gradients are provided. N, M and F must not exceed INT32_MAX and are limited by available memory. Public API validation includes synchronization; the kernel uses the current NPU stream. If torch_cluster is installed, import it first to provide the schema.

The fixed precision reference is SciPy 1.18.0 / OpenBLAS 0.3.31.dev SkylakeX (this SciPy release requires Python ≥3.12). A different CPU, BLAS or matrix partition may change integer reference indices for nearly tied candidates. Accuracy is not guaranteed for extreme FP32 coordinates that overflow intermediate distances.

Tests live in `test/nearest/arch35/` and `test/nearest/arch22/` (`test/nearest/arch22/test_nearest.py` for arch22). The arch35 suite has two entry points and shares the reference helper `golden.py`:

- Functional tests: `test_nearest.py` contains 338 cases: the 42 task-attachment cases and 296 supplemental cases covering functionality, FP16, reconstructed acceptance logs, 108 numerical stress cases and four reference-semantics cases. The reference calculation and assertions remain unchanged. Task shapes and cross-1024 ties cover the original nine failure scenarios.
- Performance tests: `benchmark_nearest.py` covers 18 shapes and two dtypes, with 20 warmups and 100 timed calls per point. It measures the full Python API, requires reference/NPU latency of at least 0.45 and compares all output indices exactly.

After building the repository and activating the CANN and Python environments, run from the repository root (installing the reference dependency `scipy==1.18.0` requires Python ≥3.12):

```bash
python -m pip install scipy==1.18.0 pytest
export NPU_DEVICE_ID=0
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
python -m pytest test/nearest/arch35/test_nearest.py -v
python test/nearest/arch35/benchmark_nearest.py --warmup 20 --iter 100
```

Tests compare int64 indices with `torch.equal`. Performance results are written locally to `artifacts/nearest/` and are not committed. The CPU reference keeps each batch intact; its largest temporary matrix is about 4 GiB, so at least 8 GiB of free memory is recommended. Run NPU tests sequentially.

---

### segment_max_csr — CSR Segmented Max

This section describes the value-only `int32` pointer path in Ascend 950 builds
that expose the legacy entry. Use `out=` with `segment_max_csr`. The historical
`optional_out=` keyword is available through `segment_max_csr_legacy`.
The `int64` pointer family is documented under
[`segment_csr`](#segment_csr--int64-csr-segment-reductions).
The two paths differ in empty-segment and return-value semantics.

**Function Signature:**

```python
def segment_max_csr(
    src: Tensor,
    indptr: Tensor,
    out: Optional[Tensor] = None,
) -> Tensor:
```

**Parameters:**

| Parameter | Type | I/O | Description |
|-----------|------|-----|-------------|
| src | Tensor | Input | Input data Tensor, must be on NPU device |
| indptr | Tensor | Input | CSR format index pointer Tensor, dtype must be `torch.int32`, must be on NPU device. Last dimension length - 1 determines the number of segments |
| out | Optional[Tensor] | Input | Optional tensor on the NPU. Its corresponding value is included in the maximum for each segment. |

**Return Value:**

Returns a new Tensor, same dtype as `src`. Shape is the same as `src` but the dimension corresponding to the last dim of `indptr` is reduced to `nSegments = indptr_last_dim - 1`.

**Description:**

Performs segmented max reduction on `src` along the dimension specified by CSR format `indptr`. For each segment `[indptr[seg], indptr[seg+1])`, computes the maximum of all elements within that segment. Supports multi-dimensional broadcasting: when `indptr` has fewer dimensions than `src`, indptr is broadcast along corresponding dimensions.

**Implementation Architecture:**

- **Kernel Mode**: Kernel class mode (TPipe + Buffer + Event), 4-file implementation
- **Data Movement**: DataCopy + double-buffer pipeline (MTE2 ↔ VECCALC ↔ MTE3)
- **Tiling**: `SegmentMaxCsrTilingData` struct, includes block parameters (coreDataNum, KloopTime, ALIGN_NUM, etc.)
- **Multi-AIV Parallelism**: Evenly distributes `E_1` (broadcast dimension) across AIV cores, each core processes independently

**Call Chain:**

```text
ops_gnn.segment_max_csr(src, indptr, out=out)
    → segment_max_csr_legacy(src, indptr, optional_out=out)
        → _pybind.segment_max_csr()           # PyTorch binding
            → segment_max_csr()                # Host: dimension parsing, tiling, dtype dispatch
                → LaunchSegmentMaxCsrKernel<T>()  # Kernel Launch: get AIV cores, <<<>>> launch
                    → segment_max_csr_kernel<T>   # Device: Init → Process → Compute pipeline
```

**Supported dtypes:**

| dtype | Fill value (empty segment) |
|-------|---------------------------|
| `torch.float32` | `-3.4028235e+38` (-FLT_MAX) |
| `torch.float16` | `-inf` |
| `torch.int32` | `-2147483648` (INT32_MIN) |
| `torch.int16` | `-32768` (INT16_MIN) |

**Notes:**

- `indptr` dtype must be `torch.int32`
- `indptr` values must be non-decreasing (i.e., `indptr[seg] <= indptr[seg+1]`)
- Empty segment (`indptr[seg] == indptr[seg+1]`): uses the dtype minimum when `out` is omitted and the corresponding value from `out` when supplied.
- Supports broadcasting: 1D indptr can broadcast to multiple batches (`indptr.view(1, -1)`)
- Inputs must be on NPU device (`device='npu'`)

**Usage Examples:**

#### Basic Usage — 1D indptr

```python
import torch
import os
import ops_gnn

device_id = int(os.environ.get("NPU_DEVICE_ID", 0))
torch.npu.set_device(device_id)
torch.manual_seed(42)

# Create input data
# src shape: (4, 2), 4 "rows", 2 elements each
src = torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=torch.float32, device='npu')
# indptr: [0, 2, 4] means segment 0 takes src[0:2], segment 1 takes src[2:4]
indptr = torch.tensor([0, 2, 4], dtype=torch.int32, device='npu')

result = ops_gnn.segment_max_csr(src, indptr)
# result = [[3, 4], [7, 8]]  — shape: (2, 2)
#           seg0: max(src[0:2])  seg1: max(src[2:4])
```

#### Different dtypes

```python
# float16
src = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float16, device='npu')
indptr = torch.tensor([0, 2], dtype=torch.int32, device='npu')
result = ops_gnn.segment_max_csr(src, indptr)

# int32
src = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32, device='npu')
indptr = torch.tensor([0, 2], dtype=torch.int32, device='npu')
result = ops_gnn.segment_max_csr(src, indptr)
```

#### Empty Segment

```python
src = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32, device='npu')
# indptr: [0, 0, 2] — segment 0 is empty, segment 1 takes src[0:2]
indptr = torch.tensor([0, 0, 2], dtype=torch.int32, device='npu')

result = ops_gnn.segment_max_csr(src, indptr)
# result[0] = [-3.4028235e+38, -3.4028235e+38]  — empty segment filled with finite float32 minimum (-FLT_MAX)
# result[1] = [3, 4]        — max of src[0:2]
```

#### With an initial value in out

```python
src = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32, device='npu')
indptr = torch.tensor([0, 2], dtype=torch.int32, device='npu')
out = torch.tensor([[10, 20]], dtype=torch.float32, device='npu')

result = ops_gnn.segment_max_csr(src, indptr, out=out)
# result = [[10, 20]]
```

#### 2D indptr (Different Segments per Batch)

```python
src = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.float32, device='npu')
# 2D indptr: batch 0 uses [0, 2, 4], batch 1 uses [0, 1, 3]
indptr = torch.tensor([[0, 2, 4], [0, 1, 3]], dtype=torch.int32, device='npu')

result = ops_gnn.segment_max_csr(src, indptr)
# result = [[2, 4],    — batch 0: seg0=src[0:2], seg1=src[2:4]
#           [5, 7]]    — batch 1: seg0=src[0:1], seg1=src[1:3]]
```

#### indptr Broadcasting

```python
src = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.float32, device='npu')
# 1D indptr, viewed as (1, -1) to broadcast across two batches
indptr = torch.tensor([0, 2, 4], dtype=torch.int32, device='npu').view(1, -1)

result = ops_gnn.segment_max_csr(src, indptr)
# result = [[2, 4],    — batch 0: seg0=src[0:2], seg1=src[2:4]
#           [6, 8]]    — batch 1: same segments
```

#### Complex Shapes (3D src + 2D indptr)

```python
src = torch.randn(3, 8, 16, dtype=torch.float32, device='npu')
indptr = torch.tensor([[0, 4, 8]], dtype=torch.int32, device='npu')

result = ops_gnn.segment_max_csr(src, indptr)
# result shape: (3, 2, 16) — indptr last dim reduced from 3→2, other dims unchanged
```

---

### segment_csr — int64 CSR Segment Reductions

On Ascend A2 / arch22 and Ascend 950 / arch35, reduce CSR segments deterministically with `sum`,
`add`, `mean`, `min`, or `max`. The reduction axis is `indptr.dim() - 1`, and
its output size is `indptr.size(-1) - 1`. Each output has one writer; no global
atomic accumulation is used.

```python
segment_csr(src, indptr, out=None, reduce="sum")  # values Tensor only
segment_sum_csr(src, indptr, out=None)            # Tensor
segment_add_csr(src, indptr, out=None)            # Tensor
segment_mean_csr(src, indptr, out=None)           # Tensor
segment_min_csr(src, indptr, out=None)            # (values, indices)
segment_max_csr(src, indptr, out=None)            # int64 indptr: (values, indices)
```

| Argument | Contract |
| --- | --- |
| `src` | NPU Tensor; float16, float32, bfloat16, int8, uint8, int32, or int64 |
| `indptr` | Same-device `int64` Tensor; nondecreasing last dimension with in-range boundaries; leading dimensions may broadcast to `src` |
| `out` | Optional same-device Tensor with matching dtype and shape; noncontiguous views are supported |
| `reduce` | Generic API only; `mul` and `dim_size` are unsupported |

For `min/max`, `indices` contains the first extremum's `int64` position along
the input reduction axis. Empty segments yield zero values and an index equal
to the input reduction-axis length. Empty `src` preserves a supplied `out`.
Integer `mean` casts the sum and segment length to the source dtype before
division toward zero; floating `mean` preserves the sum and count rounding
order. An int8/uint8 count that casts to zero yields zero.
A2 floating `mean` uses the full uint64 segment length above `INT32_MAX`,
avoiding the CPU count truncation and fallback to one. FP16/BF16 retain
source-type rounding and overflow behavior.
On A2, invalid pointers are rejected before reduction, nonempty src overwrites out,
and noncontiguous out is written back to the original object. Extrema start at
finite working-type limits and update positions only on strict improvement;
NaN does not update them. Nonempty segments without improvement retain the
initializer value and argument state carried across segments/batches, initially
zero. Zero-segment output and byte zero divisors follow explicit project
contracts. Functional and accuracy tests use a standalone PyTorch golden and
require no torch_scatter installation.

```python
import torch
import torch_npu
import ops_gnn

src = torch.tensor([[1., 4.], [2., 3.], [5., 6.]], device="npu")
indptr = torch.tensor([0, 2, 3], dtype=torch.int64, device="npu")
summed = ops_gnn.segment_csr(src, indptr, reduce="sum")
values, indices = ops_gnn.segment_max_csr(src, indptr)
```

In Ascend 950 builds exposing the legacy entry, an `int32` pointer selects
the existing value-only `segment_max_csr` path. The historical `optional_out=` keyword remains available through
`segment_max_csr_legacy`.

`segment_reduce(src, offsets, out=None, reduce="sum")` is a thin wrapper over
`segment_csr` that matches DGL's segment reduction contract,
`out[i] = reduce(src[offsets[i]:offsets[i+1]])`. It only promotes `int32`
`offsets` to `int64` before delegating; segment boundaries, empty-segment
results, and the supported dtypes and shapes are exactly those of
`segment_csr`. `min`/`max` return values only, without indices.

---

### segment_logsumexp — CSR Segment Log-Sum-Exp

Computes `out[i] = log(sum(exp(src[j])))` per CSR segment on Ascend A2/A3
(arch22) and Ascend 950 (arch35). The numerically stable form
`max + log(sum(exp(src - max)))` is evaluated by a dedicated device kernel
(`csrc/npu/segment_logsumexp`): a CSR segment is a contiguous row range, so the
kernel splits the work into (segment, feature window) tasks and reduces each one
in three stages — the per-feature maximum of the segment,
`sum(exp(src - max))`, and `max + log(sum)`. When there are fewer segments than
AI cores, the rows of a segment are additionally cut into chunks and reduced in
two levels (chunk maximum → shift → chunk sum → result) so that every core
contributes. It no longer composes `segment_max_csr` / `segment_sum_csr`.

```python
segment_logsumexp(src, indptr, out=None)  # Tensor
```

| Argument | Contract |
| --- | --- |
| `src` | NPU Tensor; float16, float32, or bfloat16; `src.size(0)` must equal `indptr[-1]` |
| `indptr` | Same-device 1-D int32/int64 Tensor; non-negative and nondecreasing; `indptr.numel() - 1` segments |
| `out` | Optional same-device, same-dtype Tensor of shape `(indptr.numel() - 1, *src.shape[1:])` |

Empty segments evaluate to `-inf`; an `indptr` with a single element returns
a zero-segment Tensor. Segments containing only `-inf` return `-inf`, and
segments containing only `+inf` return `+inf`. When `out` is supplied the
result is written into it (following its strides when it is not contiguous)
and the same object is returned. `indptr` is narrowed to int32 for the device,
so `src.size(0)` must not exceed `2**31 - 1`.

When `indptr[0] > 0`, leading rows belong to no segment and are ignored. This
operator requires `indptr[-1] == src.size(0)` and does not accept trailing rows
outside the segments, which is stricter than `segment_csr`.

---

### segment_mm_backward_b — Segmented Right-Operand Gradient

Splits the rows of `a` and `d_c` into the same consecutive segments given by
`seglen_a`, forms one `a_seg^T @ d_c_seg` product per segment, and stacks the R
results:

```text
dB[r] = a[off:off+L]^T @ d_c[off:off+L]        # dB[r] is [n, m]
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `a` | Tensor | `[N, n]`, float32, NPU |
| `d_c` | Tensor | `[N, m]`, float32, same device; `d_c.shape[0]` must equal `a.shape[0]` |
| `seglen_a` | Tensor | Length-`R` int32/int64 segment lengths, non-negative, summing to `N`; CPU or the same NPU |
| `out` | OptTensor | Pre-allocated `[R, n, m]`; must not alias an input |

**Returns**: `[R, n, m]`, float32, on the input device.

```python
import torch
import ops_gnn

a = torch.randn(18, 8, device="npu")
d_c = torch.randn(18, 6, device="npu")
seglen = torch.tensor([10, 5, 0, 3], dtype=torch.int64)

db = ops_gnn.segment_mm_backward_b(a, d_c, seglen)          # [4, 8, 6]
```

**Limitations**

- float32 only; half/double are rejected with an explicit error.
- Forward only, no autograd. Segment lengths are read on the host, so each call
  performs at most one device-to-host copy.
- Zero-length segments produce zeros; `N == 0` returns an all-zero result
  without launching a kernel.
- Rank, dtype, device, the shared row count, `sum(seglen_a)`, non-negative
  lengths, `n/m ≤ 65535` and the `out` shape/device/contiguity/gradient/aliasing
  rules are validated. The segment-length checks also apply to degenerate shapes:
  `N == 0`, `n == 0` and `m == 0` do not bypass them.
- Inputs that require gradients are rejected (autograd is not supported, matching
  the spmm family).
- When the segment count is far above the Cube core count the per-segment host
  launch dominates (about 6 µs per segment measured); batch such calls into fewer
  invocations if that matters.
- Only the `arch22` (A2/A3, `dav-2201`) kernel is provided.

### scatter_softmax — Grouped Softmax

Computes a grouped softmax along `dim` on Ascend A2/A3 (arch22) and Ascend
950 (arch35). The call surface matches `torch_scatter.scatter_softmax`:

```python
scatter_softmax(src, index, dim=0, dim_size=None)  # Tensor
```

For every group `g`, the numerically stable softmax along `dim` is:

```text
out[i] = exp(src[i] - max_g) / sum_j exp(src[j] - max_g)
```

where `max_g` is the maximum of the group that `i` belongs to and `j` runs
over the elements of that group. The output keeps the shape, dtype and device
of `src`.

| Argument | Contract |
| --- | --- |
| `src` | NPU Tensor; float16, float32, or bfloat16 |
| `index` | Same-device 1-D int32/int64 Tensor; length must equal `src.size(dim)`; non-negative and smaller than `dim_size` |
| `dim` | Dimension along which the softmax is computed; negative values are accepted; defaults to 0 |
| `dim_size` | Number of groups; defaults to `index.max() + 1` and may be larger to keep empty groups |

The operator is a dedicated device-side implementation
(`csrc/npu/scatter_softmax`) shared by arch22 (A2/A3) and arch35 (950). Since
`index` need not be sorted, the per-group reduction is accumulated by the MTE3
atomic unit (or, when the whole reduction workspace fits in UB, by a private
per-core accumulator flushed once at the end of the pass): three forward passes
(per-group maximum, `exp(src - max)` plus its per-group sum, normalization) and
two backward passes (per-group sum of `out * grad`, then `out * (grad - sum)`).
Every reduction is evaluated in float32, so a long fp16/bf16 group is not
limited by the 65504 sum ceiling; the backward pass evaluates the
grouped-softmax Jacobian analytically, so autograd is available for GAT-style
training. Empty groups produce no output elements; a group whose values are all
`-inf` yields `NaN`, and a group containing `+inf` yields an all-`NaN` feature
column. Both match PyTorch `softmax` semantics.

> Precision and cost: the per-group reductions use an fp32 workspace of
> `2 x groups x trailing elements x 4` bytes (maximum and sum), so memory grows
> linearly with the number of groups. The accumulation order inside a group is
> decided by the atomic unit; the resulting rounding difference is far below the
> source-dtype tolerance. The kernel needs no `argsort`/`bincount`, so an
> unsorted `index` keeps a stable cost. When gradients are enabled and the
> source requires a gradient, fp16/bf16 inputs use fp32 on device. Saving the
> fp32 output for backward and casting the inputs costs extra device memory.
> Inference keeps the input precision. The returned output and source gradient
> retain the source dtype. The standalone golden uses a float64 reference.
>
> Scheduling: a core owns a contiguous chunk of rows and buffers a batch of them
> (up to 8, sized from the UB budget) so that the load, compute and store stages
> synchronise once per batch instead of once per row. When
> `batch x groups x padded trailing elements` stays within 16 KB, the reduction
> passes accumulate in UB and each core writes the workspace back once, which
> keeps many cores from serialising on the same workspace line.

```python
import torch
import torch_npu
import ops_gnn

src = torch.tensor([[1., 2.], [3., 4.], [5., 6.]], device="npu")
index = torch.tensor([0, 1, 1], dtype=torch.int64, device="npu")
result = ops_gnn.scatter_softmax(src, index, dim=0, dim_size=2)
# group 0: [[1., 2.]]                 -> [[1., 1.]]
# group 1: [[3., 4.], [5., 6.]]       -> [[0.1192, 0.1192], [0.8808, 0.8808]]
```

> Precision: the per-group reductions are evaluated in float32, so an fp16/bf16
> group is not limited by the 65504 sum ceiling. The returned output rounds
> in the source dtype. The standalone golden uses a float64 reference.
> Tests live in `test/scatter_softmax/arch22/` and `test/scatter_softmax/arch35/`;
> the performance script is `benchmark_scatter_softmax.py` in each architecture directory.

---

### scatter_log_softmax — Grouped Log-Softmax

Computes a grouped log-softmax along `dim` on Ascend A2/A3 (arch22) and Ascend
950 (arch35). The call surface matches `torch_scatter.scatter_log_softmax`:

```python
scatter_log_softmax(src, index, dim=0, dim_size=None)  # Tensor
```

For every group `g`, the numerically stable log-softmax along `dim` is:

```text
out[i] = (src[i] - max_g) - log(sum_j exp(src[j] - max_g))
```

where `max_g` is the maximum of the group that `i` belongs to and `j` runs over
the elements of that group. The output keeps the shape, dtype and device of
`src`.

| Argument | Contract |
| --- | --- |
| `src` | NPU Tensor; float16, float32, or bfloat16 |
| `index` | Same-device 1-D int32/int64 Tensor; length must equal `src.size(dim)`; non-negative and smaller than `dim_size` |
| `dim` | Dimension along which the log-softmax is computed; negative values are accepted; defaults to 0 |
| `dim_size` | Number of groups; defaults to `index.max() + 1` and may be larger to keep empty groups |

The operator reuses the grouped-softmax device kernel
(`csrc/npu/scatter_softmax/op_kernel/common`) with its compile-time log mode
enabled, so the five passes are the same: three forward passes (per-group
maximum, `exp(src - max)` plus its per-group sum, then `(src - max) - log(sum)`)
and two backward passes (per-group sum of `grad_out`, then
`grad_out - exp(out) * sum`). Normalizing with the logarithm of the sum instead
of dividing the exponentials keeps a group whose exponentials all underflow from
collapsing, and the exponential itself never has to be written back to memory.
The backward only reduces `grad_out`; `exp(out)` is the softmax probability and
is applied as a weight after the reduction, so it reads one tensor less than the
`scatter_softmax` backward. Empty groups produce no output elements; a group of
`-inf` yields `NaN`, and a group containing `+inf` yields an all-`NaN` feature
column. Both match PyTorch `log_softmax` semantics, and a value below the
float32 range is reported as `-inf`.

> Precision and cost: the workspace layout, the float32 reductions and the
> scheduling knobs are the ones documented for `scatter_softmax` (MTE3 atomic
> per-group accumulation, or a UB-resident accumulator when the workspace fits
> in 16 KB; batches of up to 64 rows per core). `index` may be unsorted. The
> output rounds in the source dtype and the standalone golden uses a float64
> reference. As in `scatter_softmax`, when gradients are enabled and the
> source requires a gradient, fp16/bf16 inputs use fp32 on device. Saving
> fp32 log probabilities for backward costs extra device memory.

```python
import torch
import torch_npu
import ops_gnn

src = torch.tensor([[1., 2.], [3., 4.], [5., 6.]], device="npu")
index = torch.tensor([0, 1, 1], dtype=torch.int64, device="npu")
result = ops_gnn.scatter_log_softmax(src, index, dim=0, dim_size=2)
# group 0: [[1., 2.]]                 -> [[0., 0.]]
# group 1: [[3., 4.], [5., 6.]]       -> [[-2.1269, -2.1269], [-0.1269, -0.1269]]
```

> Tests live in `test/scatter_log_softmax/arch22/` and `test/scatter_log_softmax/arch35/`;
> the performance script is `benchmark_scatter_log_softmax.py` in each architecture directory.

---

### scatter_logsumexp — Grouped Log-Sum-Exp

Computes a grouped log-sum-exp along `dim` on Ascend A2/A3 (arch22) and Ascend
950 (arch35). The call surface matches the grouped reduction spelled out with
`torch_scatter.composite.logsumexp`:

```python
scatter_logsumexp(src, index, dim=0, dim_size=None)  # Tensor
```

For every group `g`, the reduction along `dim` is:

```text
out[g] = log(sum_j exp(src[j]))
```

where `j` runs over the elements of group `g`. Unlike the grouped softmax family
the result is reduced: it has one row per `(batch, group)` pair, so the output
shape replaces `src.size(dim)` with `dim_size`.

| Argument | Contract |
| --- | --- |
| `src` | NPU Tensor; float16, float32, or bfloat16 |
| `index` | Same-device 1-D int32/int64 Tensor; length must equal `src.size(dim)`; non-negative and smaller than `dim_size` |
| `dim` | Dimension along which the reduction is computed; negative values are accepted; defaults to 0 |
| `dim_size` | Number of groups; defaults to `index.max() + 1` and may be larger to keep empty groups |

The operator reuses the grouped-softmax device kernel
(`csrc/npu/scatter_softmax/op_kernel/common`) with its compile-time log-sum-exp
mode enabled: three forward passes (per-group maximum, the per-group sum of
`exp(src - max)`, then `max + log(sum)` once per group) and a single elementwise
backward pass, `grad_out[group] * exp(src - out[group])`. The reduced output has
one row per `(batch, group)` pair, so its final pass splits the cores and the row
batches by `batch * dim_size` and reads no index. The backward needs the source
and the saved reduced output only: `exp(src - out)` is the softmax probability of
the element inside its group.

Edge cases match `torch.logsumexp`: an empty group and a group of `-inf` reduce to
`-inf`; a group containing `+inf` reduces to `+inf` (the exponential pass clamps
the subtracted maximum to the largest finite float, so the infinite member
contributes `exp(+inf)` and its finite siblings `exp(-inf) = 0` instead of the NaN
`+inf - +inf` would produce); a group containing `NaN` reduces to `NaN`. In the
backward an all-`-inf` group has a `NaN` gradient, a `+inf` member gets a `NaN`
gradient, and its finite siblings get zero.

> Precision and cost: the workspace layout, the float32 reductions and the
> scheduling knobs are the ones documented for `scatter_softmax` (MTE3 atomic
> per-group accumulation, or a UB-resident accumulator when the workspace fits
> in 16 KB; batches of up to 64 rows per core). `index` may be unsorted. The
> output rounds in the source dtype and the standalone golden uses a float64
> reference. For low-precision inputs requiring gradients, backward uses the
> float32 reduction before rounding. The public output and input gradient keep
> the source dtype. Backward needs no reduction workspace. When the group count
> is small, it widens the reduced output and the upstream gradient into a
> UB-resident fp32 copy, so a million source rows do not read the same few lines
> of memory one row at a time (the per-row path is used when the copy does not
> fit).

```python
import torch
import torch_npu
import ops_gnn

src = torch.tensor([[1., 2.], [3., 4.], [5., 6.]], device="npu")
index = torch.tensor([0, 1, 1], dtype=torch.int64, device="npu")
result = ops_gnn.scatter_logsumexp(src, index, dim=0, dim_size=2)
# group 0: [[1., 2.]]                 -> [[1., 2.]]
# group 1: [[3., 4.], [5., 6.]]       -> [[5.1269, 6.1269]]
```

> Tests live in `test/scatter_logsumexp/arch22/` and
> `test/scatter_logsumexp/arch35/`, each with its own
> `benchmark_scatter_logsumexp.py`.

---

### scatter_std — Grouped Standard Deviation

Computes the standard deviation of every group defined by `index` on Ascend
A2/A3 (arch22) and Ascend 950 (arch35). The arguments match the grouped softmax
family (`dim` defaults to 0, `index` is one-dimensional):

```python
scatter_std(src, index, dim=0, dim_size=None, unbiased=True)  # Tensor
```

For every group `g` the reduction along `dim` is:

```text
out[g] = sqrt(sum_j (src[j] - mean[g])**2 / (n - 1))   # unbiased=True
out[g] = sqrt(sum_j (src[j] - mean[g])**2 / n)         # unbiased=False
```

where `j` runs over the `n` elements of group `g` and `mean[g]` is the mean of
that group. Unlike the softmax family the output is reduced: it has one row per
`(batch, group)` pair, so `src.size(dim)` is replaced by `dim_size`.

| Argument | Constraint |
| --- | --- |
| `src` | NPU tensor; float16, float32 or bfloat16 |
| `index` | 1-D int32/int64 tensor on the same device; length must equal `src.size(dim)`, values must be non-negative and below `dim_size` |
| `dim` | Dimension along which the reduction is computed; negative dimensions are accepted, default 0 |
| `dim_size` | Number of groups; defaults to `index.max() + 1` and may be larger to leave empty groups |
| `unbiased` | Divide by `n - 1` (sample standard deviation) when true and by `n` (population standard deviation) when false, default true |

The implementation reuses the device kernel of `scatter_softmax`
(`csrc/npu/scatter_softmax/op_kernel/common`) with its standard-deviation mode
enabled: two full passes plus one final pass. The first accumulates the group
sums and counts the members of every group, the second accumulates the centered
squared deviations `(src - sum / n)^2`, and the third walks only the
`batch × groupCount` group rows to write the mean (back over the group-sum
workspace, where the backward reads it), the variance and the standard
deviation. The backward is a single elementwise pass:

```text
grad_src = grad_out[group] * (src - mean[group]) / ((n - correction) * out[group])
```

The variance is accumulated in two centered passes - mean first, then the
squared deviations - instead of being expanded into `sum(x^2) - n * mean^2`:
the expanded form subtracts two float32 values close to a million to recover a
variance of order `1e-4` for data like `1000 ± 0.01` and cancels every
significant digit.

Edge cases follow `torch.std`: an empty group is `NaN`; the single member of an
unbiased deviation is `NaN` while the biased one is `0`; a group that holds
`±inf` or `NaN` is `NaN`; a group whose elements are all equal has a standard
deviation of `0` and a gradient of `0`, because `torch.std` zeroes the variance gradient
before it propagates.

> Precision and cost: the workspace layout and the fp32 reduction are those of
> `scatter_softmax` - every group is reduced through the MTE3 atomic unit, or
> through a private per-core accumulator flushed once at the end of the pass
> when the whole workspace fits in 16 KB. The member counts are one fp32 counter
> per group; while that dense array fits in 64 KB (`dim_size <= 16384`) a core
> accumulates in UB and flushes once per group, falling back to one 32-byte
> atomic per row when it does not. Every reduction runs in float32, so the length
> of an fp16/bf16 group is not limited by the 65504 bound; the output is rounded
> to the source dtype and the independent golden runs in float64. The backward
> reduces nothing.

```python
import torch
import torch_npu
import ops_gnn

src = torch.tensor([[1., 2.], [3., 4.], [5., 6.]], device="npu")
index = torch.tensor([0, 1, 1], dtype=torch.int64, device="npu")
result = ops_gnn.scatter_std(src, index, dim=0, dim_size=2)
# group 0: [[1., 2.]]                 -> [[nan, nan]] (single member)
# group 1: [[3., 4.], [5., 6.]]       -> [[1.4142, 1.4142]]
```

> Tests live in `test/scatter_std/arch22/` and `test/scatter_std/arch35/`, each
> with its own `benchmark_scatter_std.py`.

---

### edge_softmax — CSR Edge Softmax

Edge softmax over every row of a CSR graph (the incoming edges of a destination
node), matching `dgl.nn.functional.edge_softmax`, on Ascend A2/A3 (arch22) and
Ascend 950 (arch35):

```python
edge_softmax(src, indptr, edge_ids=None)  # Tensor
```

`indptr` is the CSR row pointer, so the graph has `indptr.numel() - 1` segments
and `src` has `indptr[-1]` rows along axis 0 (one per edge). For every edge `e`
of segment `i`:

```text
out[e] = exp(src[e] - max_i) / sum_{j in segment i} exp(src[j] - max_i)
```

`max_i` is the maximum of segment `i`. Every trailing feature is normalized
independently, and the output keeps the shape, dtype and device of `src`. With
`edge_ids`, `src` uses original edge-ID order and `edge_ids[position]` maps a
CSR/CSC position to its original edge ID (DGL's `csr.data`). The implementation
gathers into CSR order and scatters the result back to original edge-ID order;
sequential IDs take the direct path without gather/scatter.

| Parameter | Constraint |
| --- | --- |
| `src` | NPU tensor of shape `(E, ...)`; supports float16, float32 and bfloat16 |
| `indptr` | 1-D int32/int64 tensor on the same device, of length `segments + 1`; it must start at `0`, be nondecreasing and end at `E`; a zero-node graph uses `[0]` |
| `edge_ids` | Optional 1-D int32/int64 tensor on the same device, of length `E`; must be a permutation of `[0, E)` |

The operator reuses the device kernel of `scatter_softmax`
(`csrc/npu/scatter_softmax/op_kernel/common`) with its compile-time CSR mode,
which runs the same five passes: three forward passes (segment maximum, then
`exp(src - max)` and its segment sum, then normalization) and two backward
passes (segment sum of `out * grad_out`, then `out * (grad_out - sum)`). The only
difference from `scatter_softmax` is where the group label comes from: a CSR
segment is a contiguous row range and the rows are visited in order, so one
segment boundary costs one `indptr` read (a core locates its first row with a
binary search), instead of materialising an `E`-long index as
`ptr2ind` + `scatter_softmax` does.

Edge cases follow `torch.softmax`: zero nodes (`indptr=[0]`) or zero edges return
an empty output with the shape of `src`; an empty segment owns no edge and
produces no output; a one-edge segment produces `1`; a segment holding `+inf`
makes that feature column `NaN`; a segment holding `NaN` produces `NaN`.

> Precision and cost: the reduction workspace holds
> `segments x aligned trailing features` float32 values (the maximum and the
> sum), the same order as the `groups x trailing features` workspace of
> `scatter_softmax`. Segments are reduced through the MTE3 atomic unit, or
> through a private per-core accumulator flushed once at the end of the pass when
> the whole workspace fits in 16 KB. Every reduction runs in float32, so the
> length of an fp16/bf16 segment is not limited by the 65504 bound. The `indptr`
> values are checked on the Python side in a single synchronisation; an invalid
> pointer (not starting at 0, decreasing, or ending away from `E`) raises a
> `ValueError` that names the offending boundary.

```python
import torch
import torch_npu
import ops_gnn

src = torch.tensor([[1.], [2.], [3.], [4.]], device="npu")
indptr = torch.tensor([0, 2, 4], dtype=torch.int32, device="npu")
result = ops_gnn.edge_softmax(src, indptr)
# segment 0: [[1.], [2.]]  -> [[0.2689], [0.7311]]
# segment 1: [[3.], [4.]]  -> [[0.2689], [0.7311]]
```

> Tests live in `test/edge_softmax/arch22/` and `test/edge_softmax/arch35/`, each
> with its own `benchmark_edge_softmax.py`.

When a framework runs its own autograd, the gradient is also available directly:

```python
edge_softmax_backward(output, grad_out, indptr)  # Tensor
```

For float16 and bfloat16 inputs that require gradients, autograd saves
float32 probabilities in CSR order and casts the returned values back to the
input dtype. The explicit backward uses the supplied probabilities directly.
Passing rounded probabilities can give different gradients, especially for
large upstream gradients.

`output` is the forward result, `grad_out` its upstream gradient (same shape,
dtype and device), and `indptr` the same CSR pointer the forward used. It returns

```text
grad_src[e] = output[e] * (grad_out[e] - sum_{j in segment e} output[j] * grad_out[j])
```

The gradient is derived from the saved forward result, so no probability has to
be recovered by division and an underflowed probability stays correct.

The `indptr` values are checked by default, as in the forward (an invalid pointer
raises `ValueError`). That check costs one device-to-host synchronisation, about
0.25 ms regardless of size; pass `validate=False` to skip it when the forward
already validated the same pointer, and then make sure it is that pointer.

---

### radius / radius_graph — Radius Neighbor Search

NPU implementation interface-compatible with `torch_cluster.radius` /
`radius_graph` (>= 1.6.0), Ascend 950PR. For each query point in `y`, finds all
neighbors in `x` with Euclidean distance `dist² <= r²` (within the same batch);
when the count exceeds `max_num_neighbors`, keeps the first K in scan order
(deterministic). Outputs `edge_index [2, E]` (int64).

```python
def radius(
    x, y, r,
    batch_x=None, batch_y=None,
    max_num_neighbors=32, num_workers=1,
    batch_size=None, ignore_same_index=False,
) -> torch.Tensor          # [2, E] int64

def radius_graph(
    x, r,
    batch=None, loop=False,
    max_num_neighbors=32,
    flow='source_to_target', num_workers=1, batch_size=None,
) -> torch.Tensor          # [2, E] int64
```

| Parameter | Type | In/Out | Description |
|-----------|------|--------|-------------|
| `x` | Tensor [N,F] | in | Neighbor candidate set (float16/bf16/float32; float64 via CPU fallback) |
| `y` | Tensor [M,F] | in | Query point set |
| `r` | float | in | Search radius (>0) |
| `batch_x` / `batch_y` | Tensor | in | Batch membership (must be sorted) |
| `max_num_neighbors` | int | in | Max neighbors per query (default 32); must be positive, the `-1` unlimited mode is unsupported |
| `ignore_same_index` | bool | in | Skip `i == q` self-loops |
| `loop` / `flow` | bool/str | in | radius_graph self-loop and direction semantics |

```python
x = torch.randn(1000, 3, device='npu')
edge = ops_gnn.radius(x, x, 0.8)          # neighbors within radius 0.8
edge_g = ops_gnn.radius_graph(x, 0.8)     # build a radius graph (loop=False by default)
```

**Implementation architecture:**

- **Kernel mode**: Ascend C SIMT (`__simt_vf__` + `VF_CALL`), spatial-grid pruning + sorted-array top-K + early-break
- **Grid build**: executed on device (min/max, cell, sort, index_select, offsets), avoiding CPU sort bottleneck
- **Output compaction**: device-side `repeat_interleave` + `masked_select` into `[2, E]`
- **Use case**: 3D point-cloud / GNN neighborhood construction (PointNet++, DGCNN, etc.)

**Notes:**

- `x` / `y` must be tensors on the same NPU device, with matching feature dim `F`; non-contiguous inputs are made contiguous internally
- `batch_x` / `batch_y` must be sorted; search is confined within each batch
- Exceeding `max_num_neighbors` keeps first K in scan order (deterministic, consistent with CPU reference)
- `radius_graph` `loop` / `flow` semantics match `torch_cluster`
- L1: float16 / bfloat16 / float32 (NPU); float64 via CPU fallback (bit-wise, not performance-tested)
- Empty input returns `[2, 0]` LongTensor without entering the kernel

### graclus_cluster — Greedy Graph Clustering

**Supported products:**

- <term>Ascend 950PR&950DT series products</term>: Supported
- <term>Atlas A3 series products</term>: Supported
- <term>Atlas A2 series products</term>: Supported

**Function Signature:**

```python
def graclus_cluster(
    row: Tensor,
    col: Tensor,
    weight: Optional[Tensor] = None,
    num_nodes: Optional[int] = None,
) -> Tensor:
```

**Parameters:**

| Parameter | Type | I/O | Description |
|-----------|------|-----|-------------|
| row | Tensor | Input | COO source node indices, dtype must be `torch.long` |
| col | Tensor | Input | COO target node indices, dtype must be `torch.long` |
| weight | Optional[Tensor] | Input | Optional edge weights. float16, bfloat16, and float32 use the NPU path; float64 uses CPU fallback semantics |
| num_nodes | Optional[int] | Input | Number of nodes. If omitted, it is inferred from `row` and `col` |

**Return Value:**

Returns a `torch.long` Tensor with shape `[num_nodes]`. Each element is the cluster ID of the corresponding node.

**Description:**

Implements the greedy graph clustering semantics of `torch_cluster.graclus_cluster`. The Python layer infers `num_nodes`, removes self-loops, shuffles edges when `weight` is absent, sorts edges by row, and converts COO to CSR. The NPU path launches an Ascend C kernel to visit nodes in random order and greedily match each unmarked node with an unmarked neighbor. When `weight` is provided, the neighbor with maximum weight is selected; otherwise the first unmarked neighbor is selected.

**Notes:**

- `row` and `col` must be 1D `torch.long` tensors
- `row`, `col`, and `weight` must be on the same device
- The algorithm contains randomness; set `torch.manual_seed` before calling the operator when reproducible output is required
- Self-loops are removed before clustering

### gather_coo — COO Row Expansion

**Supported products:**

- <term>Ascend 950PR&950DT series products</term>: Supported
- <term>Atlas A3 series products</term>: Supported
- <term>Atlas A2 series products</term>: Supported

**Function signature:**

```python
def gather_coo(
    src: Tensor,
    index: Tensor,
    out: Optional[Tensor] = None,
) -> Tensor:
```

Let `dim = index.dim() - 1`. The prefix shape of `index` must match the first `dim` dimensions of `src`. The output has the same shape as `src`, except `src.size(dim)` is replaced by `index.size(-1)`, and:

```text
out[..., e, ...] = src[..., index[..., e], ...]
```

`index` must be an NPU `torch.int64` tensor and satisfy the task's sorted, in-range preconditions. The operator is forward-only and performs a raw bit copy; it supports ranks 1–8, non-contiguous inputs/outputs, empty tensors, and FP16/BF16/FP32, INT8/16/32, UINT8, FP64, and INT64.

When `out` is supplied, it must have the exact inferred shape, matching dtype, and matching device. The returned tensor shares storage with `out`. `None` is distinct from an explicitly supplied empty `out` tensor.

**Example:**

```python
import torch
import ops_gnn

device = torch.device("npu")  # use the process's current NPU; no fixed ordinal
src = torch.arange(20, dtype=torch.float32, device=device).reshape(5, 4)
index = torch.tensor([0, 1, 1, 4], dtype=torch.int64, device=device)
out = ops_gnn.gather_coo(src, index)
# out.shape == (4, 4); repeated index=1 copies the same source row

provided = torch.empty_like(out)
returned = ops_gnn.gather_coo(src, index, out=provided)
assert returned.data_ptr() == provided.data_ptr()
```

**Implementation and performance notes:**

- The Host flattens inputs to `B × N × K`, `B × E`, and `B × E × K`, using 64-bit lengths and offsets. The kernel reuses PyTorch's current NPU stream and never creates or synchronizes a private ACL stream.
- Non-contiguous `src/index` tensors are made contiguous on the current stream. Explicit `out` uses a contiguous temporary result before copy-back, covering non-contiguous and aliasing cases.
- Consecutive equal sorted indices reuse a source row within one UB tile. Dispatch does not depend on test-case IDs or fixed-shape whitelists.

---

### ind2ptr — Sorted Row Indices to CSR Row Pointer

**Supported products:**

- <term>Ascend 950PR&950DT products</term>: Supported
- <term>Atlas A3 products</term>: Supported
- <term>Atlas A2 products</term>: Supported

**Function signature:**

```python
def ind2ptr(
    ind: Tensor,
    num_rows: int,
) -> Tensor:
```

**Parameters:**

| Parameter | Type | I/O | Description |
|-----------|------|-----|-------------|
| ind | Tensor | Input | 1-D `torch.long` non-decreasing row indices on NPU |
| num_rows | int | Input | Number of rows (historically `M` in torch_sparse); output length is `num_rows + 1` |

**Returns:**

A 1-D `torch.long` CSR row-pointer tensor of shape `[num_rows + 1]` on the same device as `ind`.

**Description:**

Converts sorted row indices to a CSR row pointer. Drop-in replacement for `torch.ops.torch_sparse.ind2ptr(ind, M)`.

**Notes:**

- `ind` must be non-decreasing; an empty input yields an all-zero pointer of length `num_rows + 1`
- dtype must be `torch.long` (int64)
- Non-contiguous inputs are supported
- `ind` values must be in `[0, num_rows)`
- <term>Ascend 950PR&950DT products</term>, <term>Atlas A3 products</term>, <term>Atlas A2 products</term>: Non-empty inputs are synchronously validated for bounds and non-decreasing order before computation is submitted, so the call is not fully asynchronous. On 950 the indices are copied to the host for validation.
- The result kernel is then submitted on the current NPU stream. Completed validation does not imply a completed output; synchronize that stream before reading results on the host if needed. Empty inputs skip content validation and enqueue output zeroing on the current stream.

**Example:**

```python
import torch
import ops_gnn

row = torch.tensor([2, 2, 4, 5, 5, 6], dtype=torch.long, device='npu')
rowptr = ops_gnn.ind2ptr(row, 8)
# tensor([0, 0, 0, 2, 2, 3, 5, 6, 6], device='npu:0')
```

---

### coo_get_data — COO Edge-Pair Lookup

**Supported products:**

- <term>Ascend 950PR&950DT products</term>: Not supported
- <term>Atlas A3 products</term>: Supported
- <term>Atlas A2 products</term>: Supported

**Function signature:**

```python
def coo_get_data(
    row: Tensor,
    col: Tensor,
    rows: Tensor,
    cols: Tensor,
    data: Optional[Tensor] = None,
) -> Tensor:
```

**Parameters:**

| Parameter | Type | I/O | Description |
|-----------|------|-----|-------------|
| row | Tensor | Input | 1-D NPU int32/int64 COO source-node ids of length E |
| col | Tensor | Input | 1-D NPU int32/int64 COO destination-node ids of length E, same dtype/device as `row` |
| rows | Tensor | Input | 1-D NPU query source ids, same dtype/device as `row` |
| cols | Tensor | Input | 1-D NPU query destination ids, same dtype/device as `row` |
| data | Tensor | Input (optional) | 1-D NPU edge data of length E, same dtype/device as `row`; omitted or empty returns the global edge index |

**Returns:**

A 1-D NPU tensor of shape `[max(rows.numel(), cols.numel())]` with the same dtype as `row`. Each position holds the first matching `data` value or global edge index; missing pairs contain `-1`.

**Description:**

Matches DGL `aten::COOGetData` semantics and backs `g.edge_ids` on COO-only graphs. The COO list is scanned in storage order and a repeated `(row, col)` pair keeps the earliest edge, exactly like the DGL CPU reference.

**Notes:**

- `rows`/`cols` must have equal lengths, or one side has length 1 and broadcasts; both sides must be empty together or non-empty together.
- The COO edge count and query count (`max(rows.numel(), cols.numel())`) must not exceed `INT32_MAX`; non-empty `data` must hold one value per edge.
- On A2/A3 the launch is asynchronous on the current PyTorch NPU stream; synchronize with `torch.npu.synchronize()` before reading results on the host.
- The host picks `blocks = min(ceil(queries × edges / 262144), queries)`: every
  block needs at least one query, so with very few queries the block count is
  capped by the query count and per-core comparisons can exceed 256K (for
  example about 1M for Q=10, E=1e6).
- The current implementation is a linear scan with `O(E × queries)` complexity; large graphs should use a future sorted/indexed fast path.

**Example:**

```python
import torch
import ops_gnn

row = torch.tensor([0, 1, 2, 0, 1], device='npu')
col = torch.tensor([1, 2, 0, 2, 0], device='npu')
rows = torch.tensor([0, 0], device='npu')
cols = torch.tensor([1, 2], device='npu')
eids = ops_gnn.coo_get_data(row, col, rows, cols)
# tensor([0, 3], device='npu:0')
```

---

### coo_get_data_and_indices — COO Multi-Edge Lookup

**Supported products:**

- <term>Ascend 950PR&950DT products</term>: Not supported
- <term>Atlas A3 products</term>: Supported
- <term>Atlas A2 products</term>: Supported

**Function signature:**

```python
def coo_get_data_and_indices(
    row: Tensor,
    col: Tensor,
    rows: Tensor,
    cols: Tensor,
    data: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor, Tensor]:
```

**Parameters:**

| Parameter | Type | I/O | Description |
|-----------|------|-----|-------------|
| row | Tensor | Input | 1-D NPU int32/int64 COO source-node ids of length E |
| col | Tensor | Input | 1-D NPU int32/int64 COO destination-node ids of length E, same dtype/device as `row` |
| rows | Tensor | Input | 1-D NPU query source ids, same dtype/device as `row` |
| cols | Tensor | Input | 1-D NPU query destination ids, same dtype/device as `row` |
| data | Tensor | Input (optional) | 1-D NPU edge data of length E, same dtype/device as `row`; omitted or empty returns the global edge index |

**Returns:**

A tuple `(out_rows, out_cols, out_data)`. All three are 1-D NPU tensors with the same dtype as `row` and length equal to the number of matches; all three are empty when nothing matches.

**Description:**

Matches DGL `aten::COOGetDataAndIndices` semantics: every COO edge matching each `(rows[i], cols[i])` query is returned, in query order and, within one query, in COO storage order. Duplicate queries are repeated and duplicate COO pairs are all returned. A size-1 `rows`/`cols` side broadcasts.

The implementation is two-pass: a device count pass, a host prefix sum to size the outputs, then a device scatter pass. The call therefore synchronizes after the count pass to read the per-block counts and is not fully asynchronous.

**Notes:**

- `rows`/`cols` must have equal lengths, or one side has length 1 and broadcasts; both sides must be empty together or non-empty together.
- The COO edge count must not exceed `INT32_MAX`; non-empty `data` must hold one value per edge.
- As in the DGL NPU implementation, `rows`/`cols` values are not range-checked on the host; an out-of-range query simply matches no edge.
- The grid follows the `queries × edges` comparison volume (capped by the query count because every block owns at least one query); matches are staged in UB and written with `DataCopyPad`, so adjacent blocks never scalar-write the same cache line.
- Complexity is `O(E × queries)`; large graphs with frequent lookups should use a future sorted/indexed fast path.

**Example:**

```python
import torch
import ops_gnn

row = torch.tensor([0, 0, 1, 0], device='npu')
col = torch.tensor([1, 1, 0, 1], device='npu')
rows = torch.tensor([0, 1], device='npu')
cols = torch.tensor([1, 0], device='npu')
out_rows, out_cols, out_data = ops_gnn.coo_get_data_and_indices(row, col, rows, cols)
# out_rows: tensor([0, 0, 0, 1], device='npu:0')
# out_cols: tensor([1, 1, 1, 0], device='npu:0')
# out_data: tensor([0, 1, 3, 2], device='npu:0')
```

---

### binary_elewise_l — Integer Tensor vs Scalar Elementwise Compare

**Supported products:**

- <term>Ascend 950PR&950DT products</term>: Not supported
- <term>Atlas A3 products</term>: Supported
- <term>Atlas A2 products</term>: Supported

**Function signature:**

```python
def binary_elewise_l(
    lhs: Tensor,
    scalar: int,
    op: str,
) -> Tensor:
```

**Parameters:**

| Parameter | Type | I/O | Description |
|-----------|------|-----|-------------|
| lhs | Tensor | Input | 1-D `torch.int32` or `torch.int64` tensor on NPU |
| scalar | int | Input | Compare scalar (right-hand operand), truncated to the `lhs` dtype |
| op | str | Input | One of `"lt"`, `"gt"`, `"le"`, `"ge"`, `"eq"`, `"ne"` |

**Returns:**

A 1-D tensor with the shape, dtype and device of `lhs`, holding 1 where the comparison is true and 0 otherwise.

**Description:**

Ported from the DGL Ascend `BinaryElewise` L (scalar) variant; computes `lhs[i] <op> scalar`.

**Notes:**

- Only 1-D tensors with dtype `torch.int32` or `torch.int64` are supported
- Empty input returns an empty result without launching the kernel
- The scalar is truncated to the element dtype, matching DGL (e.g. an int64 value outside the int32 range wraps)
- Non-contiguous input is supported
- Runs asynchronously on the current NPU stream; call `torch.npu.synchronize()` before reading results on the host

**Example:**

```python
import torch
import ops_gnn

lhs = torch.tensor([-2, 0, 3], dtype=torch.int32, device='npu')
result = ops_gnn.binary_elewise_l(lhs, 0, 'lt')
# tensor([1, 0, 0], dtype=torch.int32, device='npu:0')
```

---

### index_select — Gather a Flat Tensor by Index

**Supported products:**

- <term>Ascend 950PR&950DT products</term>: Supported
- <term>Atlas A3 products</term>: Supported
- <term>Atlas A2 products</term>: Supported

**Function signature:**

```python
def index_select(
    src: Tensor,
    index: Tensor,
) -> Tensor:

def index_select_scalar(
    src: Tensor,
    index: int,
) -> Union[int, float]:
```

**Parameters:**

| Parameter | Type | I/O | Description |
|-----------|------|-----|-------------|
| src | Tensor | Input | NPU tensor with `src.shape[0] == src.numel()` (e.g. `(5,)` or `(5, 1)`); dtype int32/int64/float32/float64 |
| index | Tensor | Input | 1-D NPU `torch.int32` or `torch.int64` indices |
| index (int) | int | Input | Scalar index for `index_select_scalar` in `[0, src.numel())` |

**Returns:**

`index_select` returns a 1-D NPU tensor of shape `index.shape` with the dtype of `src`, equal to `src.reshape(-1)[index]`. `index_select_scalar` returns the corresponding Python scalar.

**Description:**

Ported from DGL's `aten::IndexSelect`: gathers arbitrary indices from a flat tensor. The forward is a raw element copy. `float32`/`float64` sources support reverse mode, which scatters the output gradient back onto the flattened source: `grad_src.reshape(-1)[i] = sum_{j : index[j] = i} grad_out[j]`. `float32` reverses through the NPU `scatter_sum` forward; `float64` reverses through its synchronous CPU fallback, which copies to the host, emits a runtime warning, and is only available on the validated PyTorch versions (2.7.1 / 2.12.0). `int32`/`int64` sources cannot require gradients and stay forward-only.

**Notes:**

- The first dimension of `src` must equal its element count; any such shape is accepted (e.g. `(n,)`, `(n, 1)`)
- The host validates every `index` against `[0, src.numel())`; out-of-range values (including negative ones) raise an error before the kernel is launched
- An empty `index` returns an empty tensor without launching the kernel; a non-empty `index` requires a non-empty `src`
- Non-contiguous `src/index` are supported; the forward and the `float32` reverse run on the current PyTorch NPU stream and never create or synchronize a private ACL stream; the `float64` reverse waits for its synchronous CPU fallback and copies to and from the host
- `index_select_scalar` performs a single-element device-to-host copy and therefore synchronizes

**Example:**

```python
import torch
import ops_gnn

src = torch.tensor([10, 20, 30, 40], dtype=torch.float32, device='npu')
out = ops_gnn.index_select(src, torch.tensor([3, 0, 0], device='npu'))
# tensor([40., 10., 10.], device='npu:0')

value = ops_gnn.index_select_scalar(src, 2)  # 30.0
```

---

### ptr2ind — CSR Row Pointer to Row Indices

**Supported products:**

- <term>Ascend 950PR&950DT products</term>: Supported
- <term>Atlas A3 products</term>: Supported
- <term>Atlas A2 products</term>: Supported

**Function signature:**

```python
def ptr2ind(
    ptr: Tensor,
    num_edges: int,
) -> Tensor:
```

**Parameters:**

| Parameter | Type | I/O | Description |
|-----------|------|-----|-------------|
| ptr | Tensor | Input | 1-D `torch.long` CSR row pointer of length `num_rows + 1` on NPU |
| num_edges | int | Input | Number of edges / non-zeros (historically `E` in torch_sparse); output length is `num_edges` |

**Returns:**

A 1-D `torch.long` row-index tensor of shape `[num_edges]` on the same device as `ptr`.

**Description:**

Converts a CSR row pointer to row indices. Drop-in replacement for `torch.ops.torch_sparse.ptr2ind(ptr, E)`.

**Notes:**

- dtype must be `torch.long` (int64)
- `num_edges == 0` returns an empty index tensor
- Non-contiguous inputs are supported
- `ptr` must be non-empty and non-decreasing, start at 0 and end at `num_edges`
- <term>Ascend 950PR&950DT products</term>: Runs asynchronously on the current NPU stream; synchronize with `torch.npu.synchronize()` before reading results on host if needed.
- <term>Atlas A3 products</term>, <term>Atlas A2 products</term>: Calls include device synchronization.

**Example:**

```python
import torch
import ops_gnn

rowptr = torch.tensor([0, 0, 0, 2, 2, 3, 5, 6, 6], dtype=torch.long, device='npu')
row = ops_gnn.ptr2ind(rowptr, 6)
# tensor([2, 2, 4, 5, 5, 6], device='npu:0')
```

---

### csr_transpose — CSR Structural Transpose

**Product support:**

- <term>Ascend 950PR&950DT series</term>: supported
- <term>Atlas A3 series</term>: supported
- <term>Atlas A2 series</term>: supported

**Signature:**

```python
def csr_transpose(
    indptr: Tensor,
    indices: Tensor,
    num_cols: Optional[int] = None,
) -> Tuple[Tensor, Tensor]:
```

**Arguments:**

| Argument | Type | In/Out | Description |
|------|------|------|------|
| indptr | Tensor | in | 1-D `torch.long` CSR row pointer of length `N + 1`; non-decreasing, starting at 0 and ending at `indices.numel()` |
| indices | Tensor | in | 1-D `torch.long` column ids of length `E`, each in `[0, num_cols)` |
| num_cols | int | in (optional) | Number of rows `M` of the result; when omitted it is `indices.max() + 1`, which reads one device scalar |

**Returns:**

`(out_indptr, out_indices)`:

- `out_indptr`: 1-D `torch.long` of length `M + 1`, the row pointer of the transposed matrix;
- `out_indices`: 1-D `torch.long` of length `E`, the column ids of the transposed matrix (the original row ids), ascending inside every segment.

**Description:**

Transposes the sparsity structure of an (N, M) CSR matrix into (M, N) CSR: every edge `(row, column)` becomes `(column, row)`. Only the two index arrays are rewritten - no value is moved and no duplicate is merged - which is the structure half of `torch_sparse.transpose(..., coalesced=True)` and the reverse-graph step of message passing.

**Notes:**

- Both inputs must be `torch.long` and live on the same NPU; non-contiguous inputs are accepted.
- The values of `indptr` are not checked on the host (same as `ind2ptr`/`ptr2ind`); the caller guarantees that it is non-decreasing, starts at 0 and ends at `indices.numel()`.
- The row ids of every output segment come out ascending, so the result depends on the input alone, not on the number of AIVs, and can be compared element by element.
- `E == 0` returns an all-zero pointer of length `M + 1` and an empty index; with `num_cols` omitted that means `M = 0`.
- `num_cols == 0` together with `E > 0` is contradictory and raises `RuntimeError`.
- On A2/A3 (arch22) the operator runs three device kernels (per-column histogram, prefix sum and per-column write-back); on 950 (arch35) it runs a composition of native primitives (`scatter_add` histogram plus a stable `argsort`). Both produce bit-identical output and launch asynchronously on the current NPU stream.
- With a non-empty `indices`, `indptr` must describe at least one row, i.e. hold two boundaries; otherwise the call raises `RuntimeError`.

**Example:**

```python
import torch
import ops_gnn

indptr = torch.tensor([0, 1, 3], dtype=torch.long, device='npu')
indices = torch.tensor([0, 0, 1], dtype=torch.long, device='npu')
out_indptr, out_indices = ops_gnn.csr_transpose(indptr, indices, 2)
# out_indptr   -> tensor([0, 2, 3], device='npu:0')
# out_indices  -> tensor([0, 1, 1], device='npu:0')
```

---

### csr_to_coo — CSR to COO

**Product support:**

- <term>Ascend 950PR&950DT series</term>: supported (native arch35 SIMT kernel)
- <term>Atlas A3 series</term>: not supported
- <term>Atlas A2 series</term>: not supported

**Signature:**

```python
def csr_to_coo(
    indptr: Tensor,
    indices: Tensor,
    data: Optional[Tensor] = None,
    data_as_order: bool = False,
) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
```

**Arguments:**

| Argument | Type | In/Out | Description |
|------|------|------|------|
| indptr | Tensor | in | 1-D int32/int64 row pointer of length `num_rows + 1` on the NPU; must start at 0, be non-decreasing and end at `indices.numel()` |
| indices | Tensor | in | 1-D int32/int64 column ids with the same dtype and device as `indptr` |
| data | Optional[Tensor] | in | Optional 1-D per-entry int32/int64 values, same dtype, device and length as `indices`; with `data_as_order=True` its values must be a permutation of `[0, nnz)` |
| data_as_order | bool | in | Whether to use `data` as the destination slot of the output COO (default `False`) |

**Returns**:

`(row, col, data)`: `row` and `col` are 1-D tensors of length `nnz` with the
dtype of `indices`. With `data_as_order=False` the third element is the supplied
`data` (or `None` when omitted); with `data_as_order=True` it is always `None`.

**Description**:

Aligned with DGL `aten::CSRToCOO`:

- `data_as_order=False` expands every stored position to its row id; `col` and a supplied `data` are returned without a copy;
- `data_as_order=True` treats `data[e]` as the destination slot of edge `e` and reorders `(row, col)` accordingly; DGL's data-as-order branch returns an empty data array, so the third element is `None`;
- with `data_as_order=True` and no `data`, the call falls back to the plain conversion, as in DGL.

**Notes:**

- Ascend 950 (arch35) only; A2/A3 are not supported.
- int32/int64 indices only; `indptr`, `indices` and `data` must share one dtype and NPU device.
- `indptr` is validated on the host: it must start at 0, be non-decreasing and end at `indices.numel()`.
- Duplicate edges are not merged and row ids follow the row-major order of `indptr`. For contiguous inputs `col` and a supplied `data` share storage with the inputs; non-contiguous inputs are copied into temporary contiguous buffers by the host.
- With `data_as_order=True` and `data`, the output uses `-1` as a sentinel to detect duplicate or out-of-range destinations; any invalid destination raises `RuntimeError`. This branch reads one validation flag back from the device and therefore synchronizes. The plain conversion also synchronizes when a non-contiguous input has to be copied.
- No autograd support; `data` must not require grad.
- A small row table with a very high average degree runs edge-parallel (binary search for the row id); otherwise the work is row-parallel. The result depends only on the input, not on the number of AIVs.
- The DGL `COOMatrix` `row_sorted` / `col_sorted` flags are not tracked.

**Example:**

```python
import torch
import ops_gnn

indptr = torch.tensor([0, 1, 3], dtype=torch.int64, device="npu")
indices = torch.tensor([0, 0, 1], dtype=torch.int64, device="npu")
row, col, data = ops_gnn.csr_to_coo(indptr, indices)
print(row)    # tensor([0, 1, 1], device='npu:0')
print(col)    # tensor([0, 0, 1], device='npu:0')
print(data)   # None

order = torch.tensor([2, 0, 1], dtype=torch.int64, device="npu")
row, col, data = ops_gnn.csr_to_coo(indptr, indices, order, True)
print(row)    # tensor([1, 1, 0], device='npu:0')
print(col)    # tensor([0, 1, 0], device='npu:0')
```

---

### coo_to_csr — COO Edge List to CSR

**Product support:**

- <term>Ascend 950PR&950DT series</term>: supported (native arch35 SIMT counting-sort kernel)
- <term>Atlas A3 series</term>: supported
- <term>Atlas A2 series</term>: supported

**Signature:**

```python
def coo_to_csr(
    row: Tensor,
    col: Tensor,
    num_rows: int,
    data: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor, Tensor]:
```

**Arguments:**

| Argument | Type | In/Out | Description |
|------|------|------|------|
| row | Tensor | input | 1-D `torch.int32`/`torch.int64` row ids of length `E`, each in `[0, num_rows)` |
| col | Tensor | input | 1-D column ids with the same dtype, device and length as `row` |
| num_rows | int | input | Number of CSR rows, non-negative and at most `2**32 - 1` |
| data | Optional[Tensor] | input | 1-D per-edge values with the same dtype/device/length as `row`; omitted means the output data is the global edge id |

**Returns:**

`(indptr, indices, data)` with shapes `[num_rows + 1]`, `[E]` and `[E]`, all 1-D on the
same NPU and with the same dtype as `row`.

**Description:**

Converts a COO edge list into CSR while keeping the input order inside every row: empty rows produce
no entry and duplicate edges are not merged. `indptr` is the host-side exclusive scan of the per-row
histogram; `indices` and `data` are written at the cursors it defines. Without `data` the output
data is the global edge id of every entry, matching DGL's `COOToCSR`.

**Notes:**

- Row ids must lie in `[0, num_rows)`; an out-of-range or negative id raises `RuntimeError` (detected by comparing the last `indptr` entry with `E`).
- Only int32/int64 are supported, and `row`/`col`/`data` must agree; int32 inputs require `E <= INT32_MAX`.
- Non-contiguous inputs are accepted and made contiguous on the current stream.
- The result depends on the input alone, not on the number of AIVs, and is bit-comparable; repeated calls agree.
- The operator is not fully asynchronous: the exclusive scan runs on the host and the scatter is the last device pass, so the call waits for the device before returning.
- Large row counts are split into multiple bands that replay both kernels: arch22 cuts by UB capacity and arch35 cuts by the lane-cursor workspace budget.
- DGL's `row_sorted`/`col_sorted` flags are not tracked; a caller that needs them keeps them itself.

**Example:**

```python
import torch
import ops_gnn

row = torch.tensor([2, 0, 2], dtype=torch.int64, device='npu')
col = torch.tensor([1, 0, 3], dtype=torch.int64, device='npu')
indptr, indices, data = ops_gnn.coo_to_csr(row, col, 4)
# indptr   -> tensor([0, 1, 1, 3, 3], device='npu:0')
# indices  -> tensor([0, 1, 3], device='npu:0')
# data     -> tensor([1, 0, 2], device='npu:0')
```

---

### coo_is_nonzero — COO Edge Presence Check

**Supported products:**

- <term>Ascend 950PR&950DT products</term>: Not supported
- <term>Atlas A3 products</term>: Supported
- <term>Atlas A2 products</term>: Supported

**Function signature:**

```python
def coo_is_nonzero(
    row: Tensor,
    col: Tensor,
    rows: Tensor,
    cols: Tensor,
) -> Tensor:
```

**Parameters:**

| Parameter | Type | I/O | Description |
|-----------|------|-----|-------------|
| row | Tensor | Input | 1-D NPU int32/int64 COO source-node ids of length E |
| col | Tensor | Input | 1-D NPU int32/int64 COO destination-node ids of length E, same dtype/device as `row` |
| rows | Tensor | Input | 1-D NPU query source ids, same dtype/device as `row` |
| cols | Tensor | Input | 1-D NPU query destination ids, same dtype/device as `row` |

**Returns:**

A 1-D NPU tensor of shape `[max(rows.numel(), cols.numel())]` with the same dtype as `row`: `1` where the edge exists, `0` otherwise.

**Description:**

Matches the low-level per-pair primitive of DGL `aten::COOIsNonZero`: the COO list is scanned in storage order and any matching `(row, col)` edge sets the flag to `1`, otherwise `0`. Backs `g.has_edges_between` on COO-only graphs.

**Notes:**

- **Precondition:** `row`/`col` must be valid node ids (`0 <= row < num_rows`, `0 <= col < num_cols`). This operator carries no matrix extents, so it does not range-check the ids; an out-of-range id returns `0` as a miss instead of raising `Invalid row/col index` like the DGL CPU version. DGL's `has_edges_between` pre-checks with `has_nodes` and raises `DGLError` in Python, and the integration layer must keep that pre-check.
- `rows`/`cols` must have equal lengths, or one side has length 1 and broadcasts; both sides must be empty together or non-empty together.
- The COO edge count and the query count must not exceed `INT32_MAX`.
- On A2/A3 the launch is asynchronous on the current PyTorch NPU stream; synchronize with `torch.npu.synchronize()` before reading results on the host.
- The host picks `blocks = min(ceil(queries × edges / 262144), queries)`: every
  block needs at least one query, so with very few queries the block count is
  capped by the query count and per-core comparisons can exceed 256K (for
  example about 1M for Q=10, E=1e6).
- The current implementation is a linear scan with `O(E × queries)` complexity.

**Example:**

```python
import torch
import ops_gnn

row = torch.tensor([0, 1, 2, 0, 1], device='npu')
col = torch.tensor([1, 2, 0, 2, 0], device='npu')
rows = torch.tensor([0, 0], device='npu')
cols = torch.tensor([0, 1], device='npu')
flags = ops_gnn.coo_is_nonzero(row, col, rows, cols)
# tensor([0, 1], device='npu:0')
```

---

### index_sort — Stable Index Sort

**Product support:**

- <term>Ascend 950PR&950DT series</term>: supported
- <term>Atlas A3 series</term>: supported
- <term>Atlas A2 series</term>: supported

**Function Signature:**

```python
def index_sort(
    inputs: Tensor,
    max_value: Optional[int] = None,
) -> Tuple[Tensor, Tensor]:
```

**Parameters:**

| Parameter | Type | In/Out | Description |
|-----------|------|--------|-------------|
| inputs | Tensor | Input | 1-D `torch.long` non-negative keys on NPU |
| max_value | Optional[int] | Input | Exclusive upper bound of the keys, i.e. every key is inside `[0, max_value)`; defaults to `inputs.max() + 1` |

**Returns:**

`(sorted_inputs, perm)`: the sorted keys and the positions that produced them, both
1-D `torch.long` with one element per input key, on the same device as the input.

**Description:**

Sorts non-negative integer keys in ascending order, matching
`torch_geometric.utils.index_sort`. The sort is **stable**: equal keys keep their input
order, so the result is determined by the input alone, independent of the number of AI
cores, and can be compared element by element. `perm` moves any payload with the same
order.

**Notes:**

- `inputs` must be 1-D `torch.long` on NPU; non-contiguous input is supported.
- `max_value` is a caller guarantee, not a checked property: when it already proves the
  keys fit in `2 ** 24`, the operator does not read them, so a bound below the real
  maximum is undefined behaviour (same as upstream). A negative bound, or zero while the
  vector holds keys, raises.
- An omitted `max_value`, or a bound above `2 ** 24`, makes the operator read one device
  scalar to pick the path, which synchronizes; every other call launches asynchronously
  on the current NPU stream.
- <term>Ascend 950PR&950DT series</term>: uses the native int64 stable sort kernel.
- <term>Atlas A3 series</term>, <term>Atlas A2 series</term>: keys below `2 ** 24`
  (16777216) are sorted as float32, which is exact for such integers, and converted back
  to int64 losslessly; a bound above that range falls back to the int64 sort.
- An empty vector returns empty keys and an empty permutation.

**Example:**

```python
import torch
import ops_gnn

keys = torch.tensor([2, 0, 2, 1], dtype=torch.long, device='npu')
sorted_keys, perm = ops_gnn.index_sort(keys, 3)
# sorted_keys -> tensor([0, 1, 2, 2], device='npu:0')
# perm        -> tensor([1, 3, 0, 2], device='npu:0')
```

---

### sort_edge_index — COO Edge List Sort

**Product support:**

- <term>Ascend 950PR&950DT series</term>: supported
- <term>Atlas A3 series</term>: supported
- <term>Atlas A2 series</term>: supported

**Function Signature:**

```python
def sort_edge_index(
    edge_index: Tensor,
    edge_attr: Union[OptTensor, List[Tensor], str] = MISSING,
    num_nodes: Optional[int] = None,
    sort_by_row: bool = True,
) -> Union[Tensor, Tuple[Tensor, OptTensor], Tuple[Tensor, List[Tensor]]]:
```

**Parameters:**

| Parameter | Type | In/Out | Description |
|-----------|------|--------|-------------|
| edge_index | Tensor | Input | `(2, E)` `torch.long` COO edge list on NPU |
| edge_attr | Tensor / List[Tensor] | Input (optional) | Edge payload with one row per edge, or a list of such tensors |
| num_nodes | Optional[int] | Input | Node count, at least `edge_index.max() + 1`; defaults to that value |
| sort_by_row | bool | Input | Sort by source node when true, by destination node otherwise |

**Returns:**

- no `edge_attr`: the sorted edge list only, as a `Tensor`;
- `edge_attr=None`: `(edge_index, None)`;
- `edge_attr` as a `Tensor`: `(edge_index, edge_attr[perm])`;
- `edge_attr` as a `list/tuple`: `(edge_index, [attr[perm] for attr in edge_attr])`.

The outputs keep the `torch.long` / attribute dtype and live on the same NPU as the input.

**Description:**

Reorders a COO edge list by "primary key, then secondary key", matching
`torch_geometric.utils.sort_edge_index`: with `sort_by_row=True` the edges are grouped by
source node and ascending by destination, and the other way round with `False`. The sort
is stable, so duplicate edges keep their input order, and edge payloads move with the same
permutation.

**Notes:**

- `edge_index` must be `(2, E)` `torch.long` on NPU; non-contiguous input is supported.
  An `EdgeIndex` subclass is handled as a plain tensor, and the sorted result is a plain
  `Tensor`.
- `num_nodes` is a caller guarantee, not a checked property; a value below the real
  maximum is undefined behaviour (same as upstream).
- Attributes must hold one row per edge on the same device as `edge_index`; a wrong row
  count or device raises.
- An omitted `num_nodes` reads one device scalar and synchronizes; every other call
  launches asynchronously on the current stream.
- <term>Ascend 950PR&950DT series</term>: one stable pass over the int64 composite key
  `primary * num_nodes + secondary`; when `num_nodes ** 2` overflows int64 it sorts by the
  secondary key and then stably by the primary key instead.
- <term>Atlas A3 series</term>, <term>Atlas A2 series</term>: one float32 pass over the
  composite key while `num_nodes ** 2` stays within `2 ** 24`; above that the two passes
  above are used, which produce the same order bit for bit.
- An empty edge list returns `(2, 0)`.

**Example:**

```python
import torch
import ops_gnn

edge_index = torch.tensor([[2, 1, 1, 0], [1, 2, 0, 1]], dtype=torch.long, device='npu')
edge_attr = torch.tensor([[1.], [2.], [3.], [4.]], device='npu')

sorted_index, sorted_attr = ops_gnn.sort_edge_index(edge_index, edge_attr)
# sorted_index -> tensor([[0, 1, 1, 2], [1, 0, 2, 1]], device='npu:0')
# sorted_attr  -> tensor([[4.], [3.], [2.], [1.]], device='npu:0')
```

---

### random_walk — NPU Random Walk

**Function Signature:**

```python
def random_walk(
    row: Tensor,
    col: Tensor,
    start: Tensor,
    walk_length: int,
    p: float = 1,
    q: float = 1,
    coalesced: bool = True,
    num_nodes: Optional[int] = None,
    return_edge_indices: bool = False,
) -> Union[Tensor, Tuple[Tensor, Tensor]]:
```

**Parameters:**

| Parameter | Type | I/O | Description |
|-----------|------|-----|-------------|
| row | Tensor | Input | COO source nodes, a 1D `torch.int64` NPU Tensor |
| col | Tensor | Input | COO destination nodes, a 1D `torch.int64` NPU Tensor with the same length as `row` |
| start | Tensor | Input | Walk starting nodes, a 1D `torch.int64` NPU Tensor |
| walk_length | int | Input | Number of walk steps; must be non-negative |
| p | float | Input | node2vec return parameter; must be finite and greater than zero |
| q | float | Input | node2vec BFS/DFS parameter; must be finite and greater than zero |
| coalesced | bool | Input | Sorts edges by `(row, col)` when True; when False, edges must already be grouped by source node |
| num_nodes | Optional[int] | Input | Number of nodes; inferred from the maxima of `row`, `col`, and `start` when None |
| return_edge_indices | bool | Input | Whether to return the edge position selected at each step |

**Return Value:**

Returns `node_seq`, a `torch.int64` Tensor with shape `[S, walk_length + 1]`.
When `return_edge_indices=True`, returns `(node_seq, edge_seq)`, where `edge_seq`
is a `torch.int64` Tensor with shape `[S, walk_length]`. An isolated node remains
unchanged and its corresponding `edge_seq` value is `-1`.

**Description:**

Runs uniform or node2vec-biased random walks from multiple starting nodes on a
COO graph. The Python layer sorts the COO edges and builds CSR data on NPU. An
Ascend 950 SIMT kernel performs uniform sampling when `p=1, q=1`; otherwise it
uses rejection sampling with node2vec transition probabilities.

**Implementation Architecture:**

- **Python preprocessing**: argument validation, COO sorting, degree counting, and CSR `rowptr` construction
- **Host layer**: obtains the current PyTorch NPU stream and Philox seed/offset, then calculates integer node2vec thresholds
- **Kernel mode**: Ascend C SIMT, with one thread processing one walk
- **Output path**: skips edge-sequence writes when `return_edge_indices=False`

**Notes:**

- `row`, `col`, and `start` must be on the same NPU device, with `0 <= index < num_nodes`
- `coalesced=False` does not reorder edges; input edges must already be grouped by source node
- With sorting enabled, edge indices refer to positions in the sorted COO/CSR representation
- The total edge count and the degree of each node must not exceed `2^32-1`
- Only forward computation is supported; use `torch.manual_seed(seed)` to seed the default NPU Generator

**Usage Example:**

```python
import torch
import ops_gnn

device = "npu:0"
row = torch.tensor([0, 1, 1, 2], dtype=torch.int64, device=device)
col = torch.tensor([1, 0, 2, 1], dtype=torch.int64, device=device)
start = torch.tensor([0, 2], dtype=torch.int64, device=device)

torch.manual_seed(202608)
nodes, edges = ops_gnn.random_walk(
    row, col, start, walk_length=8, p=0.5, q=2.0,
    return_edge_indices=True,
)
assert nodes.shape == (2, 9)
assert edges.shape == (2, 8)
```

---

### csr_get_row_nnz — CSR Row Entry Counts

**Signature:**

```python
def csr_get_row_nnz(indptr: Tensor, rows: Tensor) -> Tensor:
```

Counts the stored entries of every requested CSR row:

```text
out[i] = indptr[rows[i] + 1] - indptr[rows[i]]      # 0 <= rows[i] < num_rows
out[i] = 0                                          # rows[i] outside the matrix
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `indptr` | Tensor | Length-`num_rows + 1` 1-D int32/int64 boundary array, NPU; must start at 0 and never decrease |
| `rows` | Tensor | 1-D int32/int64 ids on the same device with the same dtype; may repeat, be unsorted or out of range |

**Returns**: row counts with the dtype of `rows`, shape `(len(rows),)`.

```python
import torch
import ops_gnn

indptr = torch.tensor([0, 2, 2, 5, 9], dtype=torch.int64, device="npu")
rows = torch.tensor([0, 1, 2, 7], dtype=torch.int64, device="npu")
print(ops_gnn.csr_get_row_nnz(indptr, rows))   # tensor([2, 0, 3, 0], device='npu:0')
```

**Limitations**

- int32/int64 indices only; `indptr` and `rows` must share one dtype and device.
- Ids outside the matrix (including negative ones) yield 0 instead of an error;
  repeated and unsorted ids are evaluated per position.
- `indptr` must be a valid CSR pointer (first entry 0, never decreasing). The
  operator only subtracts two boundaries and does not validate the values, so a
  malformed pointer yields meaningless counts (negative on int64, wrapped on
  int32) without an error; callers must provide a valid pointer.
- arch22 stages the results in UB and writes them back with block copies, while
  arch35 writes them from SIMT threads; the call is asynchronous on the current
  NPU stream.
- Native `arch22` (A2/A3, `dav-2201`) and `arch35` (950, `dav-3510`) kernels are
  provided.

---

### csr_get_data — CSR Pair Lookup

**Signature:**

```python
def csr_get_data(
    indptr: Tensor,
    indices: Tensor,
    rows: Tensor,
    cols: Tensor,
    data: Optional[Tensor] = None,
    fill_value: float = -1,
) -> Tensor:
```

For every `(rows[i], cols[i])` pair the operator scans the CSR row range and
returns the first entry whose column equals `cols[i]` (aligned with DGL
`CSRGetData`):

```text
out[i] = data[edge]      # hit, edge is the first matching entry in the row
out[i] = edge            # hit without data, the global edge id is returned
out[i] = fill_value      # miss, or rows[i] outside [0, num_rows)
```

`rows` and `cols` must have the same length, or one side may hold a single id
that is broadcast. Repeated queries, duplicate edges and unsorted queries are
resolved per position; duplicate edges return the first one in storage order.

| Parameter | Type | Description |
|-----------|------|-------------|
| `indptr` | Tensor | Length-`num_rows + 1` 1-D int32/int64 boundary array, NPU; must start at 0, be non-decreasing and end at `indices.numel()` |
| `indices` | Tensor | 1-D int32/int64 edge columns with the dtype and device of `indptr` |
| `rows` | Tensor | 1-D int32/int64 query rows with the dtype and device of `indices` |
| `cols` | Tensor | 1-D int32/int64 query columns with the dtype and device of `rows` |
| `data` | OptTensor | Optional 1-D per-entry values with `indices.numel()` elements; its dtype selects the output dtype and may be any real type with 1, 2, 4 or 8 byte elements, unsigned integers included; it must not require grad |
| `fill_value` | float | Value written for a miss or an out-of-range row, default `-1`; integer outputs truncate it and wrap like a C cast, so `-1` is the all-ones pattern for unsigned dtypes |

**Returns**: a 1-D tensor of length `max(len(rows), len(cols))`. The dtype is the
dtype of `data`, or the index dtype when `data` is omitted. An empty query side
yields an empty tensor.

```python
import torch
import ops_gnn

indptr = torch.tensor([0, 3, 4, 6], dtype=torch.int64, device="npu")
indices = torch.tensor([5, 7, 5, 1, 2, 9], dtype=torch.int64, device="npu")
rows = torch.tensor([0, 0, 2, 3], dtype=torch.int64, device="npu")
cols = torch.tensor([5, 8, 9, 0], dtype=torch.int64, device="npu")
print(ops_gnn.csr_get_data(indptr, indices, rows, cols))   # tensor([0, -1, 5, -1])
```

**Limitations**

- int32/int64 indices only; `indptr`, `indices`, `rows` and `cols` must share one
  dtype and device.
- `indptr` is validated on the host: it must start at 0, end at
  `indices.numel()` and be non-decreasing. A malformed array is rejected before
  the kernel can read out of bounds.
- Columns do not need to be sorted: the row range is scanned in storage order and
  the first equal column wins. A row outside `[0, num_rows)` is a miss and is
  never read.
- `data` is copied by its raw element width, so float16, bfloat16, float32,
  float64 and integer dtypes are accepted; `fill_value` is converted to the
  output dtype, truncated and wrapped like a C cast for integer dtypes, and
  rejected when it falls outside the int64 range.
- Autograd is not supported: `data` with `requires_grad=True` is rejected and
  must be detached first.
- A2/A3 use the `arch22` AIV kernel (query striping with UB staging and block
  copies); 950 uses the `arch35` SIMT kernel with one thread per query. The call
  is asynchronous on the current NPU stream.

---

### csr_get_data_and_indices — CSR Full-Match Lookup

**Signature:**

```python
def csr_get_data_and_indices(
    indptr: Tensor,
    indices: Tensor,
    rows: Tensor,
    cols: Tensor,
    data: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
```

For every `(rows[i], cols[i])` query the operator returns **all** stored entries
of CSR row `rows[i]` whose column equals `cols[i]`, in storage order. Duplicate
edges are all kept rather than collapsed.

This is an ops_gnn extension: it returns `(out_edge_ids, out_data)` instead of the
`(matched_rows, matched_cols, data_or_edge_ids)` triple of the DGL CPU/Ascend
`CSRGetDataAndIndices`. To rebuild the `(eu, ev, e)` of DGL
`edge_ids(..., return_uv=True)`, pass the per-entry source-node array as `data`;
then `eu = out_data`, `ev = indices[out_edge_ids]` and `e = out_edge_ids`.
Without `data`, `out_data` repeats `out_edge_ids`.

`rows` and `cols` must have the same length, or exactly one side may hold a
single id that is broadcast; two unequal sides both larger than one are rejected.
The pairs are grouped in query order:

```text
out_edge_ids[k], out_data[k] = (edge, data[edge])   # with data
out_edge_ids[k], out_data[k] = (edge, edge)         # without data
```

A query whose row falls outside `[0, num_rows)`, or whose row holds no matching
column, contributes no element and does not raise. This differs from the DGL
reference, which rejects out-of-range `rows` / `cols`; this operator keeps the
"no match" semantics of the `csr_get_data` family.

| Parameter | Type | Description |
|-----------|------|-------------|
| `indptr` | Tensor | 1-D int32/int64 boundary array of length `num_rows + 1` on the NPU; it must start at 0, end at `indices.numel()` and be non-decreasing |
| `indices` | Tensor | 1-D int32/int64 edge columns, same dtype and device as `indptr` |
| `rows` | Tensor | 1-D int32/int64 query rows, same dtype and device as `indices` |
| `cols` | Tensor | 1-D int32/int64 query columns, same dtype and device as `rows` |
| `data` | OptTensor | Optional 1-D per-entry values with `indices.numel()` elements; its dtype selects the dtype of the second result and may be any real type with 1, 2, 4 or 8 byte elements; complex types (complex32/complex64/complex128) are rejected and it must not require grad |

**Returns**: `(out_edge_ids, out_data)`, two 1-D tensors of equal length holding
the total number of matches. `out_edge_ids` holds global edge ids in the index
dtype; `out_data` uses the dtype of `data`, or repeats the edge ids when `data`
is omitted. An empty query side, an empty matrix or a query set without any match
yields two empty tensors. `(0, 1)` / `(1, 0)` broadcast to an empty result, while
`(0, N>1)` / `(N>1, 0)` are rejected as a length mismatch.

```python
import torch
import ops_gnn

indptr = torch.tensor([0, 3, 4, 6], dtype=torch.int64, device="npu")
indices = torch.tensor([5, 7, 5, 1, 2, 9], dtype=torch.int64, device="npu")
rows = torch.tensor([0, 0, 2, 3], dtype=torch.int64, device="npu")
cols = torch.tensor([5, 8, 9, 0], dtype=torch.int64, device="npu")
edge_ids, values = ops_gnn.csr_get_data_and_indices(indptr, indices, rows, cols)
print(edge_ids)   # tensor([0, 2, 5]); row 0 holds column 5 twice (edges 0, 2), row 2 holds column 9 as edge 5
print(values)     # tensor([0, 2, 5]); equals the edge ids without data
```

**Limitations**

- int32/int64 indices only; `indptr`, `indices`, `rows` and `cols` must share one
  dtype and device.
- `indptr` is validated on the host: it must start at 0, end at
  `indices.numel()` and be non-decreasing. A malformed array is rejected before
  the kernel can read out of bounds.
- Columns do not need to be sorted: the row range is scanned in storage order and
  every equal column is kept. A row outside `[0, num_rows)` matches nothing and
  is never read.
- The output length is counted on the device and read back once; both results are
  allocated from that total before the copy pass runs asynchronously. The metadata
  check (`.cpu()`) and the length read-back (`total.item()`) each synchronize once,
  and a non-contiguous input adds one synchronization before and one after the
  copy, so the call is not fully asynchronous.
- The output length (the total match count of all queries) is capped at
  2^32 - 1 elements; a larger expansion is rejected instead of truncated.
- The edge ids are global storage offsets, so they can feed `index_select` and
  other per-edge operators directly.
- `data` is copied by its raw element width, so float16, bfloat16, float32,
  float64 and integer data types are accepted.
- Autograd is not supported: `data` with `requires_grad=True` is rejected and
  must be detached first.
- A2/A3 use the `arch22` AIV kernel (query striping with UB staging and block
  copies); 950 uses the `arch35` SIMT kernel, where every thread owns a stripe of
  the queries and scans each row once. The arch22 kernel is shared by A2 and A3;
  validation covers A2 and 950, while A3 has no separate device run.

---

### csr_get_row_data — CSR Row Gather

**Signature:**

```python
def csr_get_row_data(
    indptr: Tensor,
    indices: Tensor,
    rows: Tensor,
    data: Optional[Tensor] = None,
) -> Tensor:
```

The operator collects every stored entry of the requested rows and concatenates
them in the order of `rows` (aligned with DGL `CSRGetRowData`):

```text
out = concat([data[indptr[r] : indptr[r + 1]] for r in rows])   # with data
out = concat([[indptr[r], ..., indptr[r + 1] - 1] for r in rows])  # global edge ids
```

A repeated id contributes its entries again, unsorted ids keep the position
order of `rows`, and an id outside `[0, num_rows)` contributes nothing and is not
an error.

| Parameter | Type | Description |
|-----------|------|-------------|
| `indptr` | Tensor | Length-`num_rows + 1` 1-D int32/int64 boundary array, NPU; must start at 0, be non-decreasing and end at `indices.numel()` |
| `indices` | Tensor | 1-D int32/int64 edge columns with the dtype and device of `indptr` |
| `rows` | Tensor | 1-D int32/int64 row ids with the dtype and device of `indptr`; may repeat, be unsorted or fall outside the matrix |
| `data` | OptTensor | Optional 1-D per-entry values with `indices.numel()` elements; its dtype selects the output dtype and may be any real type with 1, 2, 4 or 8 byte elements, unsigned integers included; it must not require grad |

**Returns**: a 1-D tensor of length "number of stored entries of the selected
rows". The dtype is the dtype of `data`, or the index dtype when `data` is
omitted. An empty row list, an empty matrix or a list of out-of-range ids yields
an empty tensor.

```python
import torch
import ops_gnn

indptr = torch.tensor([0, 3, 4, 6], dtype=torch.int64, device="npu")
indices = torch.tensor([5, 7, 5, 1, 2, 9], dtype=torch.int64, device="npu")
data = torch.tensor([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], dtype=torch.float32, device="npu")
rows = torch.tensor([2, 0], dtype=torch.int64, device="npu")
print(ops_gnn.csr_get_row_data(indptr, indices, rows, data))   # tensor([4.5000, 5.5000, 0.5000, 1.5000, 2.5000])
```

**Limitations**

- int32/int64 indices only; `indptr`, `indices` and `rows` must share one dtype
  and device.
- `indptr` is validated on the host: it must start at 0, end at
  `indices.numel()` and be non-decreasing. A malformed array is rejected before
  the kernels can read out of bounds.
- The output length depends on the row degrees, so the call reads the summed
  length back from the device once to size the result; that is the only
  synchronization inside the call.
- `data` is copied by its raw element width, so float16, bfloat16, float32,
  float64 and integer dtypes, unsigned ones included, are accepted. Autograd is
  not supported: `data` with `requires_grad=True` is rejected and must be
  detached first.
- Unlike `csr_slice_rows` the operator returns only the concatenated values: it
  does not build an output `indptr`, and `data` is not limited to the index
  dtype.
- A2/A3 use the `arch22` AIV kernel (row striping with one block copy per row and
  chunked copies for long rows); 950 uses the `arch35` SIMT kernel with one
  thread per row stripe. The call is asynchronous on the current NPU stream.

---

### gather_csr - CSR Segment Expansion

**Signature:**

```python
def gather_csr(
    src: Tensor,
    indptr: Tensor,
    out: Optional[Tensor] = None,
) -> Tensor:
```

`gather_csr` expands segment features and is the inverse operation of
`segment_csr`. Let `dim = indptr.dim() - 1`. For every segment `i`:

```text
out[..., indptr[i]:indptr[i + 1], ...] = src[..., i, ...]
```

The interface contains only `src`, `indptr`, and optional `out`; it has no
`reduce`, `dim`, or `dim_size` argument.

| Parameter | Type | Description |
|-----------|------|-------------|
| `src` | Tensor | NPU tensor with a supported L1 or L2 dtype |
| `indptr` | Tensor | Non-decreasing int64 CSR pointers on the same NPU |
| `out` | Optional[Tensor] | Optional output matching the inferred dtype, device, rank, and shape |

The operator supports prefix broadcasting, empty segments and tensors, and
non-contiguous `src`, `indptr`, and `out`. When provided, the same `out` object
is updated and returned. Only forward execution is supported.

**Supported inputs:**

| Item | Support |
|------|---------|
| Hardware | Ascend 950PR (`dav-3510`); Atlas A3 products and Atlas A2 products (`dav-2201`) |
| `src/out` dtype | float16, bfloat16, float32, int8, int16, int32, uint8, float64, int64 |
| `indptr` dtype | int64 |
| Rank | `1 <= indptr.dim() <= src.dim()` |
| Layout | Contiguous and non-contiguous tensors |
| Special cases | Batch broadcasting, empty segments/tensors, optional `out` |
| Direction | Forward only |

Every dtype is copied as raw bytes without arithmetic or type conversion.
Float64 and int64 are L2 functional paths and are excluded from performance
acceptance.

**Constraints:**

- `src`, `indptr`, and optional `out` must be on the same NPU.
- `indptr.dim() <= src.dim()`, and its prefix dimensions must broadcast to `src`.
- If `indptr.size(-1) > 0`, `src.size(dim) == indptr.size(-1) - 1`. If the last dimension of
  `indptr` is empty, `src.size(dim)` must be `0`.
- Every `indptr` row must be non-decreasing, stay in `[0, endpoint]`, and have
  the same endpoint after broadcasting.
- The output length at `dim` is the endpoint, or zero for an empty `indptr`.
- Optional `out` must match the inferred dtype, device, rank, and shape.

Empty `src` inputs still use the endpoint to infer the output Shape and validate
broadcasting, monotonicity, and range. An empty `indptr` uses an endpoint of zero.

**Implementation:**

The Host layer validates arguments, materializes broadcast pointers, handles
non-contiguous tensors, allocates output, and prepares tiling. The Ascend C
Kernel selects `SegmentMajor` or `OutputMajor`. The former assigns
`(batch, segment)` jobs to AIV cores; the latter partitions output rows when
there are too few segments or one segment is heavily skewed. Aligned features
use a 64 KB UB repeat buffer for batched writes, while other features use 16 KB
tiles. The Kernel runs on the current PyTorch NPU stream.

**Example:**

```python
import os
import torch
from ops_gnn import gather_csr

device_id = int(os.environ.get("NPU_DEVICE_ID", 0))
torch.npu.set_device(device_id)
src = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32, device="npu")
indptr = torch.tensor([0, 2, 5], dtype=torch.int64, device="npu")
out = gather_csr(src, indptr)
# [[1, 2], [1, 2], [3, 4], [3, 4], [3, 4]]
```

**Build and test:**

```bash
# Install torch_scatter >= 2.1.0 for the CPU reference.
cmake -S . -B build/cmake_release \
  -DNPU_ARCH=dav-3510 -DCMAKE_BUILD_TYPE=Release
cmake --build build/cmake_release -j4
export PYTHONPATH=$PWD/python
export NPU_DEVICE_ID=<device_id>
pytest -q test/gather_csr/arch35/test_gather_csr.py
python test/gather_csr/arch35/golden.py
python test/gather_csr/arch35/benchmark_gather_csr.py --ascendoptest \
  --ascendoptest-root /path/to/AscendOpTest
python test/gather_csr/arch35/benchmark_gather_csr.py --warmup 20 --iterations 101
```

---

### segment_mm — Segmented Matmul

**Signature:**

```python
def segment_mm(
    a: Tensor,
    b: Tensor,
    seglen_a: Tensor,
    b_trans: bool = False,
    out: OptTensor = None,
) -> Tensor:
```

Splits the rows of `a` into consecutive blocks given by `seglen_a`, multiplies
each block by the matching matrix of `b`, and concatenates the results:

```text
C[0:L0]     = a[0:L0]     @ b[0]
C[L0:L0+L1] = a[L0:L0+L1] @ b[1]
...
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `a` | Tensor | `[N, k]`, float32, NPU |
| `b` | Tensor | `[R, k, n]`, float32; with `b_trans=True` the layout is `[R, n, k]` and every `b[r]` is used transposed |
| `seglen_a` | Tensor | Length-`R` int32/int64 block lengths, non-negative, summing to `N`; CPU or the same NPU |
| `b_trans` | bool | Whether `b` stores its operands as `[R, n, k]` |
| `out` | OptTensor | Pre-allocated `[N, n]`; must not alias an input |

**Returns**: `[N, n]`, float32, on the input device.

```python
import torch
import ops_gnn

a = torch.randn(18, 8, device="npu")
b = torch.randn(4, 8, 6, device="npu")
seglen = torch.tensor([10, 5, 0, 3], dtype=torch.int64)

c = ops_gnn.segment_mm(a, b, seglen)          # [18, 6]
```

**Limitations**

- float32 only; half/double are rejected with an explicit error.
- Forward only, no autograd. Block lengths are read on the host, so each call
  performs at most one device-to-host copy.
- Zero-length blocks produce zeros; `k == 0` returns an all-zero result without
  launching a kernel.
- Rank, dtype, device, `len(seglen_a)`, `sum(seglen_a)`, non-negative lengths,
  `k/n ≤ 65535` and the `out` shape/device/contiguity/gradient/aliasing rules are
  validated. The segment-length checks also apply to degenerate shapes: `k == 0`,
  `n == 0` and `N == 0` do not bypass them.
- Inputs that require gradients are rejected (autograd is not supported, matching
  the spmm family).
- When the segment count is far above the Cube core count the per-segment host
  launch dominates (about 6 µs per segment measured); batch such calls into fewer
  invocations if that matters.
- Only the `arch22` (A2/A3, `dav-2201`) kernel is provided.

---

### csr_slice_rows — CSR Row Slicing

**Signature:**

```python
def csr_slice_rows(indptr, indices, rows=None, *, start=None, end=None, data=None)
    -> (Tensor, Tensor, Tensor)
```

Slices a CSR sub-matrix by a row list or a contiguous row range and returns
`(indptr, indices, data)`:

```text
rows form:   rows are concatenated in the given order; repeats are kept and
             out-of-range ids contribute no entry
range form:  [start, end); the boundary array is shifted by indptr[start]
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `indptr` | Tensor | Length-`num_rows + 1` 1-D int32/int64 boundary array, NPU |
| `indices` | Tensor | 1-D int32/int64 edge columns with the same dtype and device |
| `rows` | OptTensor | 1-D row ids; may repeat, be unsorted or out of range |
| `start` / `end` | int | Contiguous range, `0 <= start <= end <= num_rows` |
| `data` | OptTensor | Per-entry values with the index dtype; omitted means the global edge id (same convention as `coo_to_csr`) |

**Returns**: `(indptr, indices, data)`. `indptr` has `len(rows) + 1` or
`end - start + 1` boundaries; `indices`/`data` hold one element per kept entry.

```python
import torch
import ops_gnn

indptr = torch.tensor([0, 2, 2, 5, 9], dtype=torch.int64, device="npu")
indices = torch.tensor([0, 3, 1, 2, 4, 0, 1, 2, 3], dtype=torch.int64, device="npu")

# contiguous range: out_indices is a view; out_data contains generated global edge IDs [2, 3, 4]
out_indptr, out_indices, out_data = ops_gnn.csr_slice_rows(
    indptr, indices, start=1, end=3)

# row list
out_indptr, out_indices, out_data = ops_gnn.csr_slice_rows(
    indptr, indices, torch.tensor([3, 0, 3], dtype=torch.int64, device="npu"))
```

**Limitations**

- int32/int64 indices only; `indptr`/`indices`/`rows`/`data` share one dtype and device.
- The row-list form builds the boundary prefix sum on a single core and reads the
  total entry count back once to trim the output; out-of-range ids act as empty rows.
- The range form shifts the boundaries on device. It slices `indices` and any
  supplied `data` after making them contiguous, sharing storage with contiguous
  inputs. If `data` is omitted, the result contains generated global edge IDs.
- Only the `arch22` (A2/A3, `dav-2201`) kernel is provided.

---

### gather_mm — Gather Matmul

**Signature:**

```python
def gather_mm(
    a: Tensor,
    b: Tensor,
    idx_a: OptTensor = None,
    idx_b: OptTensor = None,
    out: OptTensor = None,
) -> Tensor:
```

Gathers rows of `a` and slices of `b`, then multiplies:

```text
C[r, :] = A[idx_a[r], :] @ B[idx_b[r], :, :]        # C: [m, n]
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `a` | Tensor | `[m, k]`, float32, NPU |
| `b` | Tensor | `[R, k, n]`, float32, same device |
| `idx_a` | OptTensor | Length-`m` int32/int64 in `[0, m)`; `None` means `arange(m)` |
| `idx_b` | OptTensor | Length-`m` in `[0, R)`; `None` means `arange(m)` (requires `R >= m`) |
| `out` | OptTensor | Pre-allocated `[m, n]`; must not alias any input |

**Returns**: `[m, n]`, float32, on the input device.

```python
import torch
import ops_gnn

a = torch.randn(4, 8, device="npu")
b = torch.randn(3, 8, 6, device="npu")
idx_b = torch.tensor([1, 2, 0, 1], device="npu")

c = ops_gnn.gather_mm(a, b, idx_b=idx_b)          # [4, 6]
```

**Limitations**

- float32 only; half/double are rejected with an explicit error.
- Forward only, no autograd. Indices are read on the host to build the grouping,
  so every call performs one device-to-host copy.
- `k == 0`, `n == 0`, and `m == 0` return zero/empty outputs without launching
  a kernel.
- Out-of-range or mismatched indices, wrong dtypes, and invalid `out` tensors
  raise `RuntimeError`.
- The write-back AIV has a 192 KB UB budget:
  `16 * align8(n) + 4 * align8(ceil(m / blocks))` bytes, where
  `blocks = min(m, min(AIC cores, 20))`. An `m`/`n` combination beyond the
  budget is rejected on the host instead of silently skipping the write-back.
- Only the `arch22` (A2/A3, `dav-2201`) kernel is provided.

### gather_mm_scatter — Gather Matmul with Scatter Accumulation

**Signature:**

```python
def gather_mm_scatter(
    a: Tensor,
    b: Tensor,
    idx_a: OptTensor = None,
    idx_b: OptTensor = None,
    idx_c: OptTensor = None,
    num_c: Optional[int] = None,
    out: OptTensor = None,
) -> Tensor:
```

Accumulates per-row results into `idx_c` targets. The rank of `b` selects the
kernel:

```text
B 3-D [R, k, n]:  C[idx_c[r], :]    += A[idx_a[r], :] @ B[idx_b[r], :, :]    # C: [num_c, n]
B 2-D [R, n]:     C[idx_c[r], :, :] += outer(A[idx_a[r], :], B[idx_b[r], :]) # C: [num_c, k, n]
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `a` | Tensor | `[m, k]`, float32, NPU |
| `b` | Tensor | `[R, k, n]` or `[R, n]`, float32, same device |
| `idx_a` / `idx_b` | OptTensor | Length-`m` int32/int64; `None` means `arange(m)` |
| `idx_c` | OptTensor | Scatter targets, length `m`; `None` degrades to row-wise writes |
| `num_c` | int, optional | Output rows; defaults to `max(idx_c) + 1` (`m` when None) |
| `out` | OptTensor | Pre-allocated output; zeroed before accumulation |

**Returns**: `[num_c, n]` (3-D `b`) or `[num_c, k, n]` (2-D `b`), float32, on
the input device.

```python
import torch
import ops_gnn

a = torch.randn(4, 8, device="npu")
b = torch.randn(3, 8, 8, device="npu")
idx_b = torch.tensor([1, 2, 0, 1], device="npu")
idx_c = torch.tensor([0, 1, 0, 1], device="npu")

acc = ops_gnn.gather_mm_scatter(a, b, idx_b=idx_b, idx_c=idx_c)  # [2, 8]
```

**Limitations**

- float32 only; half/double are rejected with an explicit error.
- With 3-D `b`, `n % 8 == 0` is required and `out` must be 32-byte aligned
  (contiguous views with a non-zero storage offset are rejected): atomic
  write-back starts each row at `target * n` floats, which is 32-byte aligned
  only for multiples of 8. The 2-D path has no such restriction.
- Forward only, no autograd; indices are grouped on the host (one D2H copy).
- `m`, `k`, or `n` equal to 0 returns the zeroed output without launching.
- Invalid indices, dtypes, or `out` tensors raise `RuntimeError`.
- Only the `arch22` (A2/A3, `dav-2201`) kernel is provided.

### scatter — Scatter Reductions

The signatures below are shared across architectures. The argument and execution
rules before the A2 subsection describe the existing arch35 implementation;
the A2 subsection specifies its CPU-compatible behavior and dependencies.

The Scatter family follows the forward API of `torch_scatter` 2.1.2. See the
min/max tie rule below.

```python
ops_gnn.scatter(src, index, dim=-1, out=None, dim_size=None, reduce="sum")
ops_gnn.scatter_sum(src, index, dim=-1, out=None, dim_size=None)
ops_gnn.scatter_add(src, index, dim=-1, out=None, dim_size=None)
ops_gnn.scatter_mul(src, index, dim=-1, out=None, dim_size=None)
ops_gnn.scatter_mean(src, index, dim=-1, out=None, dim_size=None)
ops_gnn.scatter_min(src, index, dim=-1, out=None, dim_size=None)
ops_gnn.scatter_max(src, index, dim=-1, out=None, dim_size=None)
```

`scatter_min` and `scatter_max` return `(out, arg_out)`; the other functions
return `out`. `scatter_add` and `scatter_sum` have identical reduction
semantics.

None of these seven public Python APIs takes `hot_target`. The native
`scatter_forward` binding exposes it as a performance hint for arch35 only.
A2 retains the parameter for binding compatibility and validates that it is -1 or
nonnegative, but does not use it for scheduling. The dedicated A2 native entry
`scatter_a2_forward` does not accept this parameter.

#### Arguments

- `src`: input Tensor with rank 1 through 8.
- `index`: INT64 Tensor broadcastable to `src` under `torch_scatter` rules.
- `dim`: reduction dimension; negative dimensions are supported. Default: `-1`.
- `out`: optional output Tensor, updated in place while preserving identity.
- `dim_size`: optional output size on `dim`; inferred from `index` when omitted.
- `reduce`: `sum`, `add`, `mul`, `mean`, `min`, or `max`.

#### Dtypes and execution paths

| Level | `src/out` dtype | Execution path | Reductions |
|---|---|---|---|
| L1 | float16, bfloat16, float32, int8, int16, int32, uint8 | Ascend C NPU kernel | all six |
| L2 | float64, int64 | synchronous CPU fallback copied back to the original device | all six |

Integer `mean` uses floor division. When multiple input elements tie for an
extremum at the same output position, `min/max` returns the largest of their
indices along `dim` in `arg_out`. The `torch_scatter` 2.1.2 CPU implementation
keeps the first occurrence of the extremum. Unwritten output positions have
`arg_out` set to `src.size(dim)` and contain zero if `out` is omitted.
The APIs support explicit `dim_size`, empty and
non-contiguous Tensors, unordered or duplicate indices, and high-contention
indices. Reverse mode is available for the additive reductions: `sum`/`add`
propagate `grad_src[i] = grad_out[index[i]]`, and `mean` additionally divides by
the same divisor the forward uses: the number of `index` entries written to each
output slot. That equals the number of source elements unless `index` is
broadcast along `dim` (the axis is missing or has length one), in which case the
count follows `index`, matching `torch_scatter` 2.1.2. `mul`/`min`/`max` remain
forward-only and raise `NotImplementedError` from `backward`. A supplied `out`
is written in place and does not participate in autograd.

#### PyG integration

`torch_geometric.utils.scatter` orders its positional arguments as
`(src, index, dim, dim_size, reduce)`, while this API follows `torch_scatter`
and places `out` before `dim_size`. Assigning `ops_gnn.scatter` directly to
`torch_geometric.nn.aggr.base.scatter` therefore binds `dim_size` to `out` and
raises `TypeError: out must be a tensor or None`. Wrap it instead:

```python
import ops_gnn
import torch_geometric.nn.aggr.base as aggr_base

def pyg_scatter(src, index, dim=0, dim_size=None, reduce="sum"):
    return ops_gnn.scatter(src, index, dim=dim, dim_size=dim_size,
                           reduce=reduce)

aggr_base.scatter = pyg_scatter   # MessagePassing aggregation
```

PyG also binds `softmax`/`scatter` at module scope, so replace the name in the
module that calls it. For `GATConv`, patch `gat_conv.softmax` and keep the
`index` and `ptr` paths separate:

```python
import torch_geometric.nn.conv.gat_conv as gat_conv

def pyg_softmax(src, index, ptr=None, num_nodes=None):
    if ptr is not None:
        return ops_gnn.edge_softmax(src, ptr)
    return ops_gnn.scatter_softmax(src, index, dim=0, dim_size=num_nodes)

gat_conv.softmax = pyg_softmax
```

The wrappers keep autograd for `sum`/`add`/`mean`; `mul`/`min`/`max` stay
forward-only. With `torch_scatter` installed, PyG's own `segment` path still
calls `torch_scatter.segment_csr`, so patch `softmax` before the first forward
when the `ptr` path is used on NPU.

#### Example

```python
import os
import torch
import ops_gnn

torch.npu.set_device(int(os.environ.get("NPU_DEVICE_ID", 0)))
src = torch.tensor([1.0, 2.0, 3.0, 4.0], device="npu")
index = torch.tensor([0, 1, 0, 1], dtype=torch.long, device="npu")

out = ops_gnn.scatter_sum(src, index)
# tensor([4., 6.], device='npu:0')

values, arg = ops_gnn.scatter_max(src, index)
# values: tensor([3., 4.], device='npu:0')
# arg:    tensor([2, 3], device='npu:0')
```

#### Ascend A2 (910B, arch22)

The following rules apply to the A2 forward path, referenced to the original
`torch_scatter==2.1.2` public CPU API with PyTorch 2.7.1. In particular, A2
keeps the first effective source position for ordinary min/max ties, whereas
the arch35 path described above selects the largest index.

#### A2 arguments

- `src`: NPU input Tensor with rank 1 through 8.
- `index`: INT64 Tensor on src's device, broadcastable under `torch_scatter` rules; unordered and repeated indices are allowed.
- `dim`: reduction dimension; negative dimensions are supported. Default: `-1`.
- `out`: optional initial value matching src's dtype, device, and non-reduction dimensions; successful calls update it in place, with returned identity following the grad-state rules below.
- `dim_size`: optional output size on dim, inferred from the effective index when both out and dim_size are absent. Supplied out determines its own shape.
- `reduce`: `sum`, `add`, `mul`, `mean`, `min`, or `max`.

#### A2 data types and execution paths

| Level | `src/out` dtype | Execution path | Reductions |
|---|---|---|---|
| L1 | float16, bfloat16, float32, int8, int16, int32, uint8 | A2 Ascend C; eligible fused mean or native sum/count composition | all six |
| L2 | float64, int64 | Original torch_scatter CPU extension with D2H/H2D back to the original NPU | all six |

L1 requires no torch_scatter installation. L2 accepts PyTorch 2.7.1 and 2.12.0 and
requires the original `torch_scatter==2.1.2` CPU extension compiled for the installed
PyTorch. A missing dependency raises ImportError and a version mismatch raises
RuntimeError. PyTorch 2.7.1 remains the numerical reference; 2.12.0 has completed
independent CPU numerical and L2 equivalence checks, with the forward autograd
version difference described below. This exact version list does not include
other 2.12.x releases or other versions. Each L2 dtype emits
a RuntimeWarning on first use. Supplied out retains supported storage aliases and CPU
forward-state behavior; dedicated min/max return both values and INT64 arg on NPU.
FLOAT64/INT64 are not reduced by narrowing their values to smaller data types.

#### A2 out, count, and extrema rules

- Out participates in sum/add accumulation, mul multiplication, and min/max comparison.
  Mean first updates out through sum, then divides by the CPU-compatible count.
- Mean counts the original index before broadcasting, using src dtype for count.
  Overflow or rounding precedes replacing counts below one with one. Integer division
  uses floor: 128 INT8 ones in one bucket produce -128, while 300 UINT8 ones produce 1.
- Min/max update only on strict improvement. Ordinary ties keep the first effective
  source position along dim. If no source improves supplied out, arg keeps its
  `src.size(dim)` sentinel.
- Without out, extrema still equal to the CPU initialization limit are cleared to
  zero while their arg sentinel is retained. Buckets with no source elements are zero; mul uses one
  for such a bucket in nonempty src, but zero when the entire src is empty and out is absent.
- Non-contiguous src/index and zero-stride broadcasting are supported. Non-contiguous
  out is copied back for sum/add/mean; mul/min/max raise RuntimeError. Overlapping
  inputs follow CPU validation and permitted alias read/write semantics.

With grad enabled, a requires-grad leaf out raises before sum/add/mean writes and
after mul/min/max writes. The sum/add/mean precheck validates in-place modification
without writing out or incrementing its version counter. Mul on a view of a
requires-grad leaf succeeds in PyTorch 2.7.1; starting with
[PyTorch 2.8](https://github.com/pytorch/pytorch/releases/tag/v2.8.0), the custom
Function leaf-view check raises RuntimeError after writing. The adapter retains
the runtime check and its version-dependent behavior. Min/max on a leaf view
also raise after writing.

An ordinary inference out used outside inference_mode raises after writing;
mean completes only its sum. If inference out is also a requires-grad leaf and
grad is enabled, sum/add/mean raise the leaf in-place error before writing when
src or index is an ordinary Tensor. When src/index/out are all inference Tensors,
they follow the CPU behavior that bypasses the Autograd precheck and raise the
inference-mutation error after writing instead.
Under no_grad/inference_mode with a requires-grad out, sum/add/mean return the
original object, while mul/min/max return another wrapper sharing storage and having
requires_grad=False. Ordinary out tensors are still returned directly on success.
Only forward exceptions and return attributes are preserved; backward explicitly
raises NotImplementedError.

Nonempty inputs with compact 1D index and no out/src/index byte overlap prefer stable
grouping. CPU constructs `rowptr`/rowlist from a private index snapshot only; NPU reduces
L1 values in original source order. The default index-metadata cache compares every
INT64 value exactly on NPU for every hit. An ordinary mismatched owner writes nothing.
Some no-out FLOAT32 Sum/add hot hits combine validation and reduction, publishing their
private output only after the complete producer finishes and validation succeeds. Mismatch
discards the private result and rebuilds within the same public call, including inferred
output-size changes. Set
`OPSGNN_SCATTER_GROUP_CACHE=0` to measure per-call cold construction. Other routes
compute physical index bounds on NPU and transfer a 32-byte summary per core.
Exact validation, necessary contiguous copies, cold D2H/H2D, reduction, and synchronization
all remain in complete-interface timing. Internal validation flags use a bounded pool
with exclusive leases matched to device and actual stream; different streams do not
reuse one resource. A supported registered Host mapping is read only after successful
event synchronization; otherwise D2H remains. Asynchronous consumers retain stream lifetime
records; private results retain ownership until the complete producer finishes, before
publication. Pooling does not reduce full index validation on each call. Only geometrically
eligible floating inputs without out use fused mean; other mean calls retain native
sum/count composition.

#### A2 build and validation

L1 functional and precision tests and FLOAT16/FLOAT32 performance tests do not
require torch_scatter. The complete functional and precision suite includes
FLOAT64/INT64 L2 cases and requires the original `torch_scatter==2.1.2` CPU extension
compiled for the installed PyTorch 2.7.1 or 2.12.0. PyTorch 2.7.1 remains the original
numerical reference; 2.12.0 is a compatible version with verified CPU equivalence.
An importable Python package alone is insufficient: its CPU reduction extension
must execute successfully.

With PyTorch 2.7.1 or 2.12.0, setuptools, wheel, a C++ compiler, and Python development headers
already installed, build from the original source as follows. This also applies to
aarch64 environments without a matching prebuilt wheel. `--no-deps` and
`--no-build-isolation` preserve the installed PyTorch and use its build headers.
The [upstream build option](https://github.com/rusty1s/pytorch_scatter/blob/140d3ad677aae615767412873b90982cbf97d35d/setup.py)
`FORCE_ONLY_CPU=1` selects CPU extensions only.

```bash
FORCE_CUDA=0 FORCE_ONLY_CPU=1 python3 -m pip install \
  --no-build-isolation --no-deps --no-binary=torch-scatter torch-scatter==2.1.2
python3 - <<'PYCPU'
import torch
import torch_scatter

assert torch.__version__.split("+", 1)[0] in ("2.7.1", "2.12.0")
assert torch_scatter.__version__ == "2.1.2"
src = torch.tensor([1., 2., 3.], dtype=torch.float64, device="cpu")
index = torch.tensor([0, 1, 0], dtype=torch.int64, device="cpu")
value = torch_scatter.scatter_mul(src, index, dim=0)
torch.testing.assert_close(value, torch.tensor([3., 2.], dtype=torch.float64), rtol=0, atol=0)
print(torch.__version__, torch_scatter.__version__, torch_scatter.__file__)
print("torch_scatter CPU extension: PASS")
PYCPU
```

When the dependency is missing, pytest skips only functional cases that need the
L2 CPU extension, with an explicit reason. L1 cases, L1 dependency-isolation checks,
and L2 missing-dependency error-contract checks still run. Skips are not passes;
complete acceptance requires installing the dependency and executing every case.
CPU equivalence checks and the autograd version differences above do not establish
complete device validation for a PyTorch/CANN combination; actual device results
belong in its validation record. L2 accepts only 2.7.1 and 2.12.0.

After sourcing the installed CANN toolkit's `set_env.sh`, run from the repository root:

```bash
CANN_TARGET=a2 NPU_ARCH=dav-2201 python3 -m pip install --no-build-isolation --no-deps -e .
CANN_TARGET=a2 NPU_DEVICE_ID=0 python3 -m pytest test/scatter/arch22/test_scatter.py -q \
  --junitxml=output/scatter-a2-functional.xml -o junit_family=xunit1
CANN_TARGET=a2 python3 test/scatter/arch22/benchmark_scatter.py \
  --device npu:0 --dtype float16 float32 --reduce sum mean min max \
  --official-shapes --json output/scatter-a2-performance.json
```

Choose an idle card and replace the device index. A2/A3 load
`python/ops_gnn/A2-A3/_pybind.so` and `libopsgnn_npu_kernel-A2-A3.so`;
record actual import paths and library hashes. Ordinary pytest does not automatically
allocate giant experiments, and the benchmark requires explicit shapes or `--official-shapes`.
JUnit properties record value/arg/out attempts and outcomes, current/legacy precision
summaries, and individual comparisons for each unique test identifier. Generating CPU references
does not count as an NPU comparison. Assertion counts are not unique test counts,
and pytest remains authoritative for failures and skips.

Floating-point comparison uses the clarified opbase standard at
`a5e8e716743b20bfb2ffa16e0213c4aa73b823b3`; the earlier
`adbe441e9254676174937047457419b6e645e384` is a parallel diagnostic only.
Integers, arg, and L2 use strict comparison. The 40 published A100 cases require
`T_A100/T_A2 >= 0.6` for every case and measured round under the official configuration.
Mul, add, and other L1 data types retain `missing_baseline` when no original numeric
reference exists; they cannot be reported as performance passes.
See the [Scatter A2 design](../experiment/design/scatter/scatter_A2_design_en.md)
for resource, special-value, and validation details.

### spmm — General CSR Aggregation

```python
ops_gnn.spmm(
    indptr, indices, x=None, op="copy_lhs", reduce="sum",
    out=None, rhs=None, empty_value=None
) -> Tensor
```

Runs message generation and destination-row aggregation through ops-gnn CSR
tensors without depending on `DGLGraph`, `SparseMatrix`, or the DGL FFI.

- `indptr`: one-dimensional NPU `int32` or `int64` destination-row pointer.
- `indices`: source indices in CSR edge order, with the same dtype and device.
- `x`: source features. As a shorthand, `copy_rhs` may receive CSR-ordered edge features here.
- `rhs`: CSR-ordered edge features used by binary message operations.
- `op`: `copy_lhs`, `copy_rhs`, `add`, `sub`, `mul`, or `div`.
- `reduce`: `sum`, `max`, `min`, or `mean`.
- `out`: optional output; it cannot be supplied when a feature requires gradients.
- `empty_value`: value written for a row without edges under `max`/`min`; one of `0`, `inf` or `-inf`, and `None` means `0`. `sum`/`mean` accept only `None` or `0`.

`copy_lhs` uses `x[indices]`, while `copy_rhs` uses edge features directly.
Binary operations compute `op(x[indices], rhs)` with PyTorch broadcasting.
Features may be one-dimensional scalars or two-dimensional tensors. Empty CSR
rows produce zero by default under `max`/`min`; pass `empty_value` to write the
reduction identity (`-inf`/`inf`) instead.

```python
from ops_gnn import spmm

y = spmm(ptr, idx, node_features, reduce="sum")
y = spmm(ptr, idx, node_features, rhs=edge_features,
         op="mul", reduce="mean")
```

Without gradients, the native Ascend 950 (arch35) SIMT kernel handles every
message operation (`copy_lhs`, `copy_rhs`, `add`, `sub`, `mul`, `div`) and every
reduction (`sum`, `mean`, `max`, `min`) for one- and two-dimensional features,
including broadcasting, and honours `empty_value` directly. On A2/A3 (arch22),
no-gradient `copy_lhs/copy_rhs + sum/max/min` calls whose shapes and dtypes
match a kernel path still use the migrated NPU kernels; `mul + sum` with float16
or float32 features (two- or three-dimensional) uses the fused
multiply-and-sum kernel. Other binary messages, `mean`, higher-rank features,
and calls requiring gradients use differentiable NPU tensor operations.
`copy_rhs` supports float32; the other paths support float16 and float32. On
A2/A3, `empty_value` is honoured directly by the float32 `copy_lhs/copy_rhs`
kernels; their float16 kernels only write 0, so a non-zero value takes the
tensor-composition path.

### spmm_coo — General COO Aggregation

```python
ops_gnn.spmm_coo(
    row, col, x=None, rhs=None, num_rows=None, num_cols=None,
    data=None, op="copy_lhs", reduce="sum", out=None, return_arg=False
) -> Tensor | (Tensor, (arg_x, arg_y))
```

Runs message generation and destination aggregation directly on a COO edge
list: for every edge `e` it computes `op(x[row[e]], rhs[data[e]])` and reduces
the messages on `col[e]`.

- `row` / `col`: one-dimensional NPU `int32` or `int64` source/destination ids, one per edge.
- `x`: source features, used by `copy_lhs` and binary operations.
- `rhs`: edge features, used by `copy_rhs` and binary operations; `rhs.size(0)` must equal the edge count.
- `num_rows`: source node count, inferred from `x.size(0)` when omitted. `num_cols`: destination node count, required when `out` is omitted.
- `data`: optional edge-to-`rhs`-row mapping (default: the COO edge position), with the same dtype as `row`.
- `op`: `copy_lhs`, `copy_rhs`, `add`, `sub`, `mul`, or `div`.
- `reduce`: `sum`, `max`, or `min`.
- `out`: optional output; it must be contiguous and must not alias an input.
- `return_arg`: for `max`/`min`, also return `(arg_x, arg_y)`, the source id and edge id of the winning message, shaped like `out` and using the index dtype; `sum` returns `(None, None)`.

Empty destination rows hold `0` for `sum`, `-inf` for `max`, and `+inf` for
`min`. The native kernel covers float16/float32, two-dimensional features and
three-dimensional batched features (`[node, batch, dim]`) whose operands share
one rank and trailing shape. Float32 calls that need broadcasting or mixed
ranks fall back to NPU tensor operations; float16 calls raise, matching the DGL
Ascend dispatch. `max`/`min` use strict comparisons, so the first extremum
wins.

```python
from ops_gnn import spmm_coo

y = spmm_coo(row, col, x=node_features, num_cols=num_dst, reduce="sum")
y, (arg_x, arg_y) = spmm_coo(row, col, x=node_features, rhs=edge_features,
                             num_cols=num_dst, op="mul", reduce="max",
                             return_arg=True)
```

### bspmm — General Batched CSR Aggregation

```python
ops_gnn.bspmm(
    indptr, indices, x=None, op="copy_lhs", reduce="sum",
    out=None, rhs=None
) -> Tensor
```

`bspmm` supports the same message operations, reductions, broadcasting, and
autograd as `spmm`. At least one node or edge feature tensor must have rank
three or higher. For binary operations, missing feature dimensions are inserted
after the item axis before PyTorch broadcasting, and the output retains every
broadcast trailing dimension. On Ascend 950 (arch35), `bspmm` uses the same
native SIMT kernel as `spmm`, covering every message operation and reduction and
folding all axes after the item axis into one batch axis. On A2/A3, rank-3 FP16
`copy_lhs + sum/max/min` calls use the migrated BSpMM kernels; higher-rank and
other combinations use NPU tensor operations.

```python
from ops_gnn import bspmm

# node_features: [K, 3, 1], edge_features: [nnz, 2, 3, 4]
y = bspmm(ptr, idx, node_features, rhs=edge_features,
          op="mul", reduce="mean")
# y: [M, 2, 3, 4]
```

### spmm_csr_hetero — Heterogeneous CSR Aggregation

```python
ops_gnn.spmm_csr_hetero(
    indptr, indices, x=None, *, rel_ptr, dst_ptr, node_ptr, rel_src_type,
    op="copy_lhs", reduce="sum", out=None, rhs=None, empty_value=None
) -> Tensor

ops_gnn.spmm_csr_hetero_list(
    indptr_list, indices_list, x_list, src_types, dst_types,
    op="copy_lhs", reduce="sum"
) -> list[Tensor]
```

Aggregates every relation of a heterogeneous graph in one device launch, with
the semantics of DGL's `SpMMCsrHetero`. Relations are concatenated edge-type
major: `indptr` holds the per-relation CSR pointers (`dst_cnt_r + 1` entries per
relation) and `indices` holds source ids **local to the relation's source node
type**. The kernel adds `node_ptr[rel_src_type[r]]` when it reads a source row,
so the caller never shifts the ids by hand.

- `indptr` / `indices` / `rel_ptr` / `dst_ptr` / `node_ptr` / `rel_src_type`:
  one-dimensional `int32` or `int64` tensors on the same NPU sharing one dtype.
- `rel_ptr`: `R + 1` non-decreasing boundaries, the start of relation `r`
  inside `indices` (its global edge window); `rel_ptr[0] == 0` and
  `rel_ptr[-1] == indices.numel()`.
- `dst_ptr`: `R + 1` non-decreasing boundaries, relation `r` writes
  `out[dst_ptr[r]:dst_ptr[r + 1]]` and `dst_ptr[-1]` is the output row count;
  the CSR pointer block of relation `r` is
  `indptr[dst_ptr[r] + r : dst_ptr[r + 1] + r]` (`dst_cnt_r + 1` local offsets
  that restart at zero).
- `node_ptr`: `T + 1` non-decreasing boundaries with `node_ptr[-1] == x.size(0)`;
  a single node type can pass `[0, x.size(0)]`.
- `rel_src_type`: `R` source node type ids in `[0, T)`.
- `x` / `rhs` / `op` / `reduce` / `out` / `empty_value`: the same contract as
  `spmm`. `copy_lhs` reads `x`, `copy_rhs` takes the edge features through
  `rhs`, and a binary message uses both.

Every relation's pointer block is **local**: `indptr[dst_ptr[r] + r] == 0`, its
last entry equals the relation's edge count and the block is non-decreasing;
`indices` owns the edge window `[rel_ptr[r], rel_ptr[r + 1])`. A relation without
destination rows launches no work; a row without edges writes
`empty_value` for `max`/`min` (zero by default) or zero. A2/A3 (arch22) and
Ascend 950 (arch35) each have a segmented aggregation kernel that covers every
relation in one launch instead of calling `spmm` once per relation.

```python
from ops_gnn import spmm_csr_hetero

out = spmm_csr_hetero(
    indptr, indices, node_features,
    rel_ptr=rel_ptr, dst_ptr=dst_ptr, node_ptr=node_ptr,
    rel_src_type=rel_src_type, op="copy_lhs", reduce="sum")
# out[dst_ptr[r]:dst_ptr[r + 1]] is the result of relation r
```

`spmm_csr_hetero_list` is a thin Python wrapper: it takes the per-relation
`indptr_list`/`indices_list` and the per-node-type `x_list` (per-relation edge
features for `copy_rhs`), concatenates the metadata, calls `spmm_csr_hetero`
once and splits the output back per relation. The output follows the relation
order, so `dst_types` is only checked for its length. Binary messages need both
node and edge features and should use `spmm_csr_hetero` directly.

### sddmm_csr — Generalized CSR SDDMM

```python
ops_gnn.sddmm_csr(
    indptr, indices, lhs=None, rhs=None, op="dot",
    lhs_target="u", rhs_target="v", out=None
) -> Tensor
```

Computes `phi(lhs[lhs_target], rhs[rhs_target])` for every CSR edge. CSR rows
are `src` (target 0), columns are `dst` (target 2), and the edge ordinal is
`edge` (target 1).

- `op`: `dot`, `add`, `sub`, `mul`, `div`, `copy_lhs`, or `copy_rhs`.
- `lhs_target` / `rhs_target`: `u/src/0`, `e/edge/1`, or `v/dst/2`.
- `indptr` / `indices`: one-dimensional `int32`/`int64` CSR on the same NPU with matching dtype;
  `indptr` must be nonempty, nondecreasing, start at 0, end at nnz, and `indices` must be nonnegative.
- `lhs` / `rhs`: one- or two-dimensional features on the same NPU with the same dtype and
  feature dim; `copy_*` uses one operand.
- `out`: optional output; its shape must match the result, and it must share the feature
  device/dtype, be contiguous, not require grad, and not alias any input storage.

`dot` returns `(nnz,)`; other operations return `(nnz, feature_dim)`.
One-dimensional inputs are treated as `(rows, 1)` and squeezed at the end.
Only float16/float32 on arch22 are supported. Autograd, heterogeneous graphs,
broadcasting, and float64 are not supported; use the native DGL path instead.

```python
from ops_gnn import sddmm_csr

edge_dot = sddmm_csr(ptr, idx, lhs, rhs, op="dot")
edge_sum = sddmm_csr(ptr, idx, lhs, rhs, op="add")
copied = sddmm_csr(ptr, idx, lhs, None, op="copy_lhs", lhs_target="v")
```

Tests live in `test/sddmm_csr/arch22/`.

### update_grad_minmax — Conditional atomic scatter-add for hetero max/min backward

```python
ops_gnn.update_grad_minmax(feat, idx, idx_etype, type, out=None, dim_size=None) -> Tensor
```

The single-relation primitive of DGL's `UpdateGradMinMax_hetero`: for every
element `(r, c)` of `feat`, apply `out[idx[r, c], c] += feat[r, c]` (atomic add)
whenever `idx_etype[r, c] == type`. It is used by the backward of a hetero SpMM
with `max`/`min` reduction to route one relation's output gradient into the
input gradient of the node or edge type identified by `type`. Iterating the
relations and de-duplicating `copy_lhs` relations with the same (src, dst) node
types is the caller's responsibility, matching DGL's native host layer.

- `feat`: float32 on an NPU, rank 1-8; the first axis is the gradient rows and
  the remaining axes are flattened into the feature dim.
- `idx` / `idx_etype`: same shape as `feat`, sharing one dtype (int32 or int64);
  `idx` values must lie in `[0, out.size(0))` and are not bounds-checked.
- `type`: relation id; the src node type for `copy_lhs`, the edge type for `copy_rhs`.
- `out`: a pre-initialized (usually zero) accumulator of shape
  `(M,) + feat.shape[1:]`, updated in place and returned; it must not alias any
  input. When omitted, a zero tensor with `dim_size` rows is allocated.
- arch22 only. No autograd (this operator is itself a backward stage), and no
  float16/float64. `copy_lhs` and `copy_rhs` share one kernel and differ only in `type`.

```python
from ops_gnn import update_grad_minmax

# dZ: output gradient of one relation; arg/arg_etype: forward max/min arg indices
grad_in = torch.zeros(num_src_nodes, d, device="npu")
update_grad_minmax(dZ, arg, arg_etype, src_ntype, grad_in)
grad_in = update_grad_minmax(dZ, arg, arg_etype, src_ntype, dim_size=num_src_nodes)
```

Tests live in `test/update_grad_minmax/arch22/`.

### backward_segment_cmp — Direct scatter-assign for segment min/max backward

```python
ops_gnn.backward_segment_cmp(feat, arg, m) -> Tensor
```

Implements DGL's `BackwardSegmentCmp`: for every flattened feature element
`(r, c)`, assign `out[arg[r, c], c] = feat[r, c]` when `arg[r, c] >= 0`.
Negative indices are skipped. The result has shape `(m,) + feat.shape[1:]` and
is zero-initialized, so uncovered destinations remain zero.

- `feat`: float32 on an NPU, with rank at least 1; trailing dimensions are
  flattened into the feature dimension.
- `arg`: int32 or int64 on the same NPU, with the same shape as `feat`.
  Non-negative values must be unique within each flattened feature column and
  lie in `[0, m)`; uniqueness and bounds are not checked at runtime.
- `m`: nonnegative output row count. Non-contiguous inputs are made contiguous.
- arch22 only. Values are copied directly, preserving NaN, infinities and signed
  zero. This operator is itself a backward stage; higher-order autograd is not
  provided.

```python
from ops_gnn import backward_segment_cmp

grad_in = backward_segment_cmp(grad_out, arg, num_input_rows)
```

Tests live in `test/backward_segment_cmp/arch22/`.

### csr_row_wise_sampling_biased — Tag-bucketed Biased CSR Row Sampling

```python
ops_gnn.csr_row_wise_sampling_biased(
    indptr, indices, rows, num_samples, tag_offset, bias,
    replace=False, data=None, seed=None
) -> (row, col, data)
```

DGL ``CSRRowWiseSamplingBiased`` parity. ``tag_offset`` has shape
``[num_nodes, num_tags + 1]`` and splits each row's edge window into ``num_tags``
buckets; each draw picks a bucket with probability proportional to
``remaining_edges * bias[bucket]`` and then an edge uniformly inside it. Buckets
with ``bias <= 0`` (negative/NaN clamped to zero) are never picked.

- ``bias``: float32/float64; negatives and NaN are clamped to zero and cast to
  float32.
- ``num_samples``: ``-1`` selects every positive-bias edge, ``0`` returns an
  empty result, anything else is the fanout.
- ``replace``: whether duplicates are allowed; ``data`` is optional (CSR data
  value when supplied, otherwise the global edge id).
- Out-of-range seed rows are empty; a fixed ``seed`` makes the result
  reproducible.
- Forward-only on arch22; no autograd, heterogeneous graph or 3D/batched input.

```python
from ops_gnn import csr_row_wise_sampling_biased

row, col, edge = csr_row_wise_sampling_biased(
    indptr, indices, seeds, 8, tag_offset, bias, replace=False, seed=42)
```

Tests live in `test/csr_row_wise_sampling_biased/arch22/`.

### coo_row_wise_topk — COO Row-wise Top-k Selection

```python
ops_gnn.coo_row_wise_topk(
    row, col, rows, k, weight, ascending=False
) -> (row, col, data)
```

DGL ``COORowWiseTopk`` parity: the COO is assembled into a CSR (stable order by
row, original edge id carried as CSR data) and processed with the CSR top-k
selector; ``weight`` is indexed by edge id and ``data`` is the original COO edge
id.

- ``k``: ``-1`` selects all, ``0`` returns empty, anything else is the fanout;
  ``ascending=True`` picks the k smallest.
- ``weight``: float32, float64, int32, int64.
- Out-of-range seed rows are empty; forward-only on arch22, no autograd,
  heterogeneous graph or 3D/batched input.

```python
from ops_gnn import coo_row_wise_topk

out_row, out_col, edge = coo_row_wise_topk(row, col, seeds, 8, weight)
```

Tests live in `test/coo_row_wise_topk/arch22/`.

### csr_row_wise_topk — CSR Row-wise Top-k Selection

```python
ops_gnn.csr_row_wise_topk(
    indptr, indices, rows, k, weight, ascending=False, data=None
) -> (row, col, data)
```

DGL ``CSRRowWiseTopk`` parity: selects the top-k weighted neighbors of every
seed row. ``ascending=True`` picks the k smallest; ``k == -1`` selects all edges
and ``k == 0`` returns an empty result.

- ``weight`` is indexed by edge id; ``float32``, ``float64``, ``int32`` and
  ``int64`` are accepted (non-float32 weights are shifted to ``weight - min``
  and evaluated in float32, preserving the per-row ordering).
- ``data`` is optional: when supplied the CSR data value is returned, otherwise
  the global edge id.
- Out-of-range seed rows are empty; rows wider than the UB window (~992 on
  910B3) raise an error.
- Forward-only on arch22; no autograd, heterogeneous graph or 3D/batched input.

```python
from ops_gnn import csr_row_wise_topk

row, col, edge = csr_row_wise_topk(indptr, indices, seeds, 8, weight)
```

Tests live in `test/csr_row_wise_topk/arch22/`.

### csr_row_wise_per_etype_sampling_uniform — Per-edge-type uniform COO sampling

```python
ops_gnn.csr_row_wise_per_etype_sampling_uniform(
    row, col, rows, eid2etype_offset, num_samples,
    replace=False, data=None, seed=None
) -> (row, col, data)
```

DGL `CSRRowWisePerEtypeSamplingUniform` parity: COO edges are stored grouped by
edge type, `eid2etype_offset` gives each edge type's edge-id window, and each
edge type is sampled independently on its subgraph. Results are concatenated in
edge-type order (etype-major).

- `eid2etype_offset`: length `num_etypes + 1`, starts at 0, nondecreasing, and
  ends at `row.numel()`.
- `num_samples`: a single int shared by all edge types, or a sequence of length
  `num_etypes`; `-1` selects every edge of the row, `0` skips the edge type, and
  any other value is the fanout.
- `replace` enables replacement; optional `data` is returned when supplied,
  otherwise global edge ids are returned.
- Out-of-range seed rows are empty; a fixed `seed` is reproducible.
- Only arch22 forward is supported; autograd, heterogeneous graphs, and
  3D/batched inputs are not.

Implementation note: the COO→CSR subgraph conversion currently runs on the host
(DGL's coo2csr cache is not ported); the sampling kernel itself is AscendC.

```python
from ops_gnn import csr_row_wise_per_etype_sampling_uniform

r, c, e = csr_row_wise_per_etype_sampling_uniform(
    coo_row, coo_col, seeds, eid2etype_offset, num_samples=[8, 4, -1], seed=42)
```

Tests live in `test/csr_row_wise_per_etype_sampling_uniform/arch22/`.

### coo_row_wise_sampling_uniform — Uniform COO Row Sampling

```python
ops_gnn.coo_row_wise_sampling_uniform(
    row, col, rows, num_samples, replace=False, seed=None
) -> (row, col, data)
```

DGL ``COORowWiseSamplingUniform`` parity: the COO is assembled into a CSR
(stable order by row) and sampled with the native CSR uniform sampler; ``data``
is the original COO edge id.

- ``num_samples``: ``-1`` selects all, ``0`` returns empty, anything else is the
  fanout.
- ``replace`` controls duplicates; a fixed ``seed`` is reproducible; out-of-range
  seed rows are empty.
- Forward-only on arch22; no autograd, heterogeneous graph or 3D/batched input.

```python
from ops_gnn import coo_row_wise_sampling_uniform

out_row, out_col, edge = coo_row_wise_sampling_uniform(row, col, seeds, 8, seed=42)
```

Tests live in `test/coo_row_wise_sampling_uniform/arch22/`.

### csr_row_wise_sampling_uniform — Uniform CSR row-wise neighbor sampling

```python
ops_gnn.csr_row_wise_sampling_uniform(
    indptr, indices, rows, num_samples, replace=False, data=None, seed=None
) -> Tuple[Tensor, Tensor, Tensor, Tensor]
```

DGL `CSRRowWiseSamplingUniform` parity: for every row in `rows`, sample
`num_samples` edges uniformly from that CSR row's neighbors.

- `indptr` / `indices` / `rows`: one-dimensional `int32`/`int64` on the same NPU
  with matching dtype. Out-of-range rows are treated as empty rows.
- `num_samples`: `-1` selects every edge of the row, `0` returns an empty
  result, and any other value is the fanout. Without replacement the actual
  count is `min(fanout, degree)`; with replacement a non-empty row returns
  exactly `fanout` edges.
- `replace`: whether repeated picks are allowed.
- `data`: optional CSR data. When supplied, the returned `data` holds the CSR
  data value; otherwise it holds the global edge id
  (`indptr[row] + local_index`).
- `seed`: RNG seed; `None` generates one. A fixed seed is reproducible.

Returns `(row, col, data, out_ptr)`, all with `indptr`'s dtype and device;
`out_ptr` has length `rows.numel() + 1` and is the CSR pointer of the result.

```python
from ops_gnn import csr_row_wise_sampling_uniform

row, col, edge, ptr = csr_row_wise_sampling_uniform(
    indptr, indices, rows, num_samples=8, replace=False, seed=42)
```

Only arch22 forward is supported; autograd, heterogeneous graphs, and
3D/batched inputs are not supported.
Tests live in `test/csr_row_wise_sampling_uniform/arch22/`.

### csr_row_wise_sampling — Probability/mask-weighted CSR row sampling

```python
ops_gnn.csr_row_wise_sampling(
    indptr, indices, rows, num_samples, prob,
    replace=False, data=None, seed=None
) -> (row, col, data)
```

DGL `CSRRowWiseSampling` parity: sample each seed row's neighbors proportionally
to `prob`; edges with `prob <= 0` are never picked.

- `prob`: one-dimensional weights/mask with length `indices.numel()`; supports
  `float32`, `float64` (cast to float32), and `int8`/`uint8` (non-zero -> 1.0).
- `num_samples`: `-1` selects every edge with `prob > 0` in CSR order, `0`
  returns an empty result, other values are the fanout. Without replacement the
  count is `min(fanout, #positive)`; with replacement a non-empty row returns
  `fanout` edges.
- `replace` enables replacement; optional `data` is returned when supplied,
  otherwise global edge ids are returned.
- Out-of-range seed rows are empty; a fixed `seed` is reproducible.
- Only arch22 forward is supported; autograd, heterogeneous graphs, and
  3D/batched inputs are not.

```python
from ops_gnn import csr_row_wise_sampling

row, col, edge = csr_row_wise_sampling(
    indptr, indices, seeds, 8, prob, replace=False, seed=42)
```

Tests live in `test/csr_row_wise_sampling/arch22/`.

### coo_row_wise_sampling — Probability/Mask-Weighted COO Row Sampling

```python
ops_gnn.coo_row_wise_sampling(
    row, col, rows, num_samples, prob, replace=False, seed=None
) -> (row, col, data)
```

DGL ``COORowWiseSampling`` parity: the COO is assembled into a CSR (stable order
by row, original edge id carried as CSR data) and sampled with the weighted CSR
sampler; ``prob`` is indexed by edge id, edges with ``prob <= 0`` are never
picked, and ``data`` is the original COO edge id.

- ``prob``: float32, float64 (cast to float32) and int8/uint8 (non-zero mask).
- ``num_samples``: ``-1`` selects every positive edge, ``0`` returns empty,
  anything else is the fanout.
- ``replace`` controls duplicates; a fixed ``seed`` is reproducible; out-of-range
  seed rows are empty.
- Forward-only on arch22; no autograd, heterogeneous graph or 3D/batched input.

```python
from ops_gnn import coo_row_wise_sampling

out_row, out_col, edge = coo_row_wise_sampling(row, col, seeds, 8, prob, seed=42)
```

Tests live in `test/coo_row_wise_sampling/arch22/`.

### coo_row_wise_per_etype_sampling — Per-edge-type Weighted COO Row Sampling

```python
ops_gnn.coo_row_wise_per_etype_sampling(
    row, col, rows, eid2etype_offset, num_samples,
    prob_or_mask=None, replace=False, data=None, seed=None
) -> (row, col, data)
```

DGL ``COORowWisePerEtypeSampling`` parity: ``eid2etype_offset`` delimits each
edge type's edge-id window; every edge type is converted to a CSR slice and
sampled with that type's probability/mask array. A ``None`` entry (or
``prob_or_mask=None``) makes that edge type uniform.

- ``num_samples``: one fanout or one value per edge type (``-1`` all, ``0`` skip).
- ``data`` is optional (COO data value when supplied, otherwise the global edge
  id); output is grouped by edge type.
- Out-of-range seed rows are empty; forward-only on arch22, no autograd,
  heterogeneous graph or 3D/batched input.

```python
from ops_gnn import coo_row_wise_per_etype_sampling

out_row, out_col, edge = coo_row_wise_per_etype_sampling(
    row, col, seeds, eid2etype_offset, [8, 8, 8], prob_or_mask=[p0, None, p2], seed=42)
```

Tests live in `test/coo_row_wise_per_etype_sampling/arch22/`.

### csr_row_wise_sampling_uniform_fused — Uniform CSR sampling fused with seed mapping

```python
ops_gnn.csr_row_wise_sampling_uniform_fused(
    indptr, indices, rows, num_samples, replace=False, data=None,
    seed_mapping=None, seed=None
) -> (block_indptr, picked_rows, picked_cols, picked_data, seed_mapping, new_seed_nodes)
```

DGL `CSRRowWiseSamplingUniformFused` parity: uniform row-wise sampling plus the
seed-node to sampled-row-position mapping.

- Sampling semantics match `csr_row_wise_sampling_uniform`: `num_samples == -1`
  selects every edge, `0` returns an empty result, other values are the fanout;
  `replace` enables replacement; out-of-range seed rows are empty.
- `picked_rows` holds the **row position** (index into `rows`), not the vertex id.
- `block_indptr` has length `rows.numel() + 1` and is the CSR pointer of the result.
- `seed_mapping` is optional: when supplied it is updated in place so that
  `seed_mapping[rows[i]] = i` (out-of-range rows skipped, later duplicates win);
  `new_seed_nodes = rows.clone()` is returned alongside. Both are `None` when
  `seed_mapping` is omitted.
- `data` is optional; `picked_data` holds CSR data values, otherwise global edge ids.
- A fixed `seed` is reproducible. Only arch22 forward is supported; autograd,
  heterogeneous graphs, and 3D/batched inputs are not.

```python
from ops_gnn import csr_row_wise_sampling_uniform_fused

mapping = torch.full((num_nodes,), -1, dtype=torch.int32).npu()
ptr_out, row_pos, col, edge, mapping, new_seed = \
    csr_row_wise_sampling_uniform_fused(
        indptr, indices, rows, 8, seed_mapping=mapping, seed=42)
```

Tests live in `test/csr_row_wise_sampling_uniform_fused/arch22/`.

### sddmm_coo — Generalized COO SDDMM

```python
ops_gnn.sddmm_coo(
    row, col, lhs=None, rhs=None, op="dot",
    lhs_target="u", rhs_target="v", out=None
) -> Tensor
```

Computes `phi(lhs[lhs_target], rhs[rhs_target])` for every COO edge. `row` holds
the per-edge `src` index, `col` the `dst` index, and the edge ordinal is `edge`
(target 1).

- `op`: `dot`, `add`, `sub`, `mul`, `div`, `copy_lhs`, or `copy_rhs`.
- `lhs_target` / `rhs_target`: `u/src/0`, `e/edge/1`, or `v/dst/2`.
- `row` / `col`: one-dimensional `int32`/`int64` indices of equal length on the
  same NPU with matching dtype; values must be nonnegative and, for `src`/`dst`
  targets, smaller than the corresponding feature row count.
- `lhs` / `rhs`: one- or two-dimensional features on the same NPU with the same
  dtype and feature dim; `copy_*` uses one operand.
- `out`: optional output; its shape must match the result, and it must share the
  feature device/dtype, be contiguous, not require grad, and not alias any input
  storage.

`dot` returns `(nnz,)`; other operations return `(nnz, feature_dim)`.
One-dimensional inputs are treated as `(rows, 1)` and squeezed at the end.
Only float16/float32 on arch22 are supported. Autograd, heterogeneous graphs,
broadcasting, and float64 are not supported; use the native DGL path instead.
The output follows the input edge order, which need not be sorted.

```python
from ops_gnn import sddmm_coo

edge_dot = sddmm_coo(row, col, lhs, rhs, op="dot")
edge_sum = sddmm_coo(row, col, lhs, rhs, op="add")
copied = sddmm_coo(row, col, lhs, None, op="copy_lhs", lhs_target="v")
```

Tests live in `test/sddmm_coo/arch22/`.

### disjoint_union_coo — COO concatenation (DGL `DisjointUnionCoo` parity)

```python
ops_gnn.disjoint_union_coo(
    sources, dests, num_rows, num_cols, datas=None
) -> Tuple[Tensor, Tensor, OptTensor, int, int]
```

Concatenates COO matrices with cumulative offsets, matching DGL
`DisjointUnionCoo`, which is what `dgl.batch` runs underneath to merge the edge
lists of a graph batch. Matrix `i` contributes:

- `sources[i] + sum(num_rows[:i])` as row indices,
- `dests[i] + sum(num_cols[:i])` as column indices,
- `datas[i] + sum(nnz[:i])` as data, where `nnz[j] = sources[j].numel()`.

A matrix whose `datas` entry is `None` contributes its global edge index
`sum(nnz[:i]) + arange(nnz[i])`, which is the implicit `Range(0, nnz)` DGL
materialises for COO matrices without a data array. The returned data tensor is
`None` when no matrix carries data.

- `sources` / `dests`: lists of one-dimensional `int32`/`int64` NPU tensors with
  matching dtype, device and length per matrix; non-contiguous inputs are made
  contiguous.
- `num_rows` / `num_cols`: row and column counts per matrix, nonnegative.
- `datas`: optional list with one per-edge data tensor or `None` per matrix;
  provided data must be one-dimensional, share the index dtype and device, and
  hold one value per edge. Omitting it (or passing an empty sequence) means no
  matrix carries data.
- Returns `(source, dest, data, total_rows, total_cols)`; the three tensors have
  length `sum(nnz)` and `data` is `None` when no matrix carries data.
- Concatenated rows, columns and nnz must stay within `INT32_MAX` (the kernel
  addresses the output with 32-bit offsets).
- Forward data movement only, no autograd; inputs are not modified.
- Edge-list movement only: sortedness metadata such as `row_sorted` /
  `col_sorted` is not tracked here, exactly as in DGL; the caller keeps it.
- Runs asynchronously on the current NPU stream; call `torch.npu.synchronize()`
  before reading results on the host.
- Available on both arch22 (A2/A3) and arch35 (A5/950), matching the DGL Ascend
  implementation.

```python
import torch
import ops_gnn

src = [torch.tensor([0, 1], device="npu"), torch.tensor([0], device="npu")]
dst = [torch.tensor([1, 0], device="npu"), torch.tensor([0], device="npu")]
eid = [torch.tensor([0, 1], device="npu"), torch.tensor([0], device="npu")]
s, d, e, total_rows, total_cols = ops_gnn.disjoint_union_coo(
    src, dst, [3, 1], [3, 1], eid)
# s = [0, 1, 3], d = [1, 0, 3], e = [0, 1, 2], rows/cols = 4/4
# Without `datas` no matrix carries data and the third result is None.
```

Implementation notes: one kernel launch per matrix with the offsets passed as
scalar arguments (no device tiling buffer). On arch22 each AIV owns an equal
slice of the edge range and shifts UB tiles in place; the arch22 vector unit has
no 64-bit add, so `int64` shifts as narrow to the low word, vector `Adds`, widen
back. That requires the shifted ids/data to stay inside int32 range, which this
interface already enforces by capping concatenated rows/cols/nnz at `INT32_MAX`
and which any valid COO satisfies; `int32` needs a single vector `Adds`. On
arch35 the kernel is SIMT: one thread per edge, striding over the edge range,
adding the offset in-register with native 64-bit integer arithmetic, so `int64`
needs no narrowing.

Tests live in `test/disjoint_union_coo/arch22/` and
`test/disjoint_union_coo/arch35/`.

### coalesce — PyG Edge Coalescing

```python
ops_gnn.coalesce(
    edge_index, edge_attr=None, num_nodes=None,
    reduce="sum", is_sorted=False, sort_by_row=True
) -> Tuple[Tensor, OptTensor]
```

Aligned with `torch_geometric.utils.coalesce`: edges are sorted by
`(row, col)` (or `(col, row)` when `sort_by_row=False`), duplicates are merged,
and `edge_attr` is reduced per duplicate group.

- `edge_index`: `[2, E]` `int64` NPU tensor; non-contiguous inputs are made
  contiguous automatically.
- `edge_attr`: optional `[E, ...]` `float16`/`float32` NPU tensor whose first
  dimension equals the edge count `E`. When `None`, edges are only sorted and
  deduplicated and the returned `edge_attr` is `None`.
- `num_nodes`: radix used to build the sort key. When `None` it is derived from
  `max(edge_index) + 1` (PyG `maybe_num_nodes`); `num_nodes²` must not overflow
  `int64`.
- `reduce`: per-group reduction, one of `"sum"`, `"mean"`, `"min"`, `"max"`.
- `is_sorted`: when `True`, the input is assumed sorted by `(row, col)` and the
  sort step is skipped; duplicates are still merged.
- `sort_by_row`: sort by rows first (`True`) or by columns first (`False`).
- Returns `(edge_index, edge_attr)`: `edge_index` is the `[2, U]`
  deduplicated, sorted edge list and `edge_attr` is the `[U, ...]` reduced
  feature tensor (or `None`). `U` is the number of unique edges.
- Endpoints must be non-negative and smaller than an explicitly supplied
  `num_nodes`; invalid values are rejected before sort keys are formed.
- Forward only; inputs are never modified. Non-empty inputs synchronize to
  validate endpoint bounds, then computation uses the current NPU stream;
  synchronise before reading results. Available on A2/A3 (arch22) and Ascend 950 (arch35).

```python
import torch
import ops_gnn

edge_index = torch.tensor([[0, 1, 0, 0], [1, 0, 1, 2]], device="npu")
edge_attr = torch.tensor([1.0, 2.0, 3.0, 4.0], device="npu")
edge_index, edge_attr = ops_gnn.coalesce(edge_index, edge_attr)
# edge_index = [[0, 0, 1], [1, 2, 0]], edge_attr = [4.0, 4.0, 2.0]
```

Implementation: the integer key `key = row*num_nodes + col` is built on the NPU
and sorted with the platform sort primitive (`torch.sort`), producing sorted keys
and a permutation. Adjacent-key comparison plus `nonzero` yields the start of
every duplicate group (`indptr`) and the unique count `U`; `index_select` then
picks the first representative edge of each group. The sort/dedup pipeline and
validation are shared by both architectures; only the segment-reduction kernel
differs:

- A2/A3 (`csrc/npu/coalesce/op_kernel/arch22/`): an Ascend C vector reduction
  folds each contiguous segment of the sorted `edge_attr` into one output row
  (`sum`/`mean`/`min`/`max`; fp16 accumulates in fp32 before narrowing),
  distributing contiguous segment ranges across AIVs.
- Ascend 950 (`csrc/npu/coalesce/op_kernel/arch35/`): a SIMT kernel gives one
  output element to one thread, which reduces its `indptr`-delimited segment in
  order; fp32 accumulates in fp32, fp16 narrows once at the final store,
  `min`/`max` propagate NaN and keep the first equal value, and int32 indexing
  is used whenever every offset fits.

A duplicate-free input degenerates to one row per segment.

Tests live in `test/coalesce/arch22/` and `test/coalesce/arch35/` (arch35 reuses
the same case set).

### grid_cluster — Regular Grid Clustering

Map `[N,D]` point coordinates to linear regular-grid IDs. Points in the same cell receive the same ID. The interface is compatible with `torch_cluster.grid_cluster`.

**Signature:**

```python
def grid_cluster(
    pos: torch.Tensor,
    size: torch.Tensor,
    start: Optional[torch.Tensor] = None,
    end: Optional[torch.Tensor] = None,
) -> torch.Tensor: ...
```

**Arguments:**

| Argument | Shape | Description |
| --- | --- | --- |
| `pos` | `[N,D]` | Point coordinates on an NPU; `N >= 0`, `D > 0`. Supports float16, bfloat16, float32, int8, uint8, int16, and int32. |
| `size` | `[D]` | Cell size in each dimension. All values must be positive and finite. |
| `start` | `[D]` or `None` | Optional grid origin; defaults to the per-dimension minimum of `pos`. |
| `end` | `[D]` or `None` | Optional grid bound; defaults to the per-dimension maximum of `pos`. |

All inputs must be on the same NPU, and supplied vectors must have length `D`. Noncontiguous inputs are accepted. Mixed dtypes follow PyTorch type promotion.

**Returns:** A `torch.int64` tensor of shape `[N]` on the same NPU. Empty `pos` returns an empty tensor.

**Example:**

```python
import torch
import ops_gnn

pos = torch.tensor([[0., 0.], [0.4, 0.4], [1.2, 0.]], device="npu")
size = torch.tensor([1., 1.], device="npu")
cluster = ops_gnn.grid_cluster(pos, size)
# tensor([0, 0, 1], device='npu:0')
```

**Semantics and limits:** Each grid coordinate is computed by truncating `(pos - start) / size` toward zero, then linearized with stride one in dimension 0. Explicit `start/end` values do not clip points outside the grid. Final IDs use `int64` and follow the CPU reference's overflow behavior. Autograd is not provided.

---


### torch_sparse_spmm

NPU sparse-dense multiplication for torch_sparse, integrated into the ops_gnn
build and package. COO supports sum; CSR supports sum/add/mean/min/max, optional
weights, batching and floating-point sum/mean first-order gradients.

See the [development guide](development_guide.md#torch_sparse_spmm) for building/testing and the [design document](../experiment/design/torch_sparse_spmm/torch_sparse_spmm_design_en.md) for implementation details.

#### Usage

Import the adapter before importing torch_sparse/PyG frontend aliases:

```python
import torch
import torch_npu
from ops_gnn import torch_sparse_spmm
from torch_sparse import spmm

torch.npu.set_device(0)
index = torch.tensor([[0, 0, 2], [1, 2, 0]], device="npu", dtype=torch.int64)
value = torch.tensor([0.5, 1.0, -1.0], device="npu", requires_grad=True)
dense = torch.randn(3, 16, device="npu", requires_grad=True)
out = spmm(index, value, 3, 3, dense)
out.square().sum().backward()
```

SparseTensor.spmm/matmul dense-input paths and torch.ops.torch_sparse retain
upstream schemas. The csr_spmm helper accepts output_dtype for mixed outputs:

```python
rowptr = torch.tensor([0, 2, 2, 3], device="npu", dtype=torch.int64)
col = index[1].contiguous()
out = torch_sparse_spmm.csr_spmm(rowptr, col, value, dense, reduce="mean")
with torch.no_grad():
    out, arg = torch_sparse_spmm.csr_spmm(rowptr, col, value, dense, reduce="max")
```

#### Contract

| Input | Output | Accumulation |
| --- | --- | --- |
| FP32 | FP32 | FP32 |
| FP16 | FP16 or FP32 | FP32 |
| BF16 | BF16 or FP32 | FP32 |
| INT8 | INT32 or FP32 | INT32 or FP32 respectively |

- Indices are int64 on the same NPU. Dense shape is [..., N, K]; output is [..., M, K].
- Weights are optional or have E leading entries with 1 or K values per edge,
  matching the dense input dtype and device.
- COO supports sum; CSR supports all four reductions, with add equivalent to sum.
  Empty rows return zero with arg=E. Min/max ignore NaN and retain the first tied
  edge; all-NaN rows return zero/E. Integer mean truncates toward zero.
- FP16/BF16 use FP32 computation. Floating outputs default to the input dtype;
  INT8 defaults to INT32.
- Floating sum/mean support first-order value/mat gradients. Min/max gradients,
  double backward and sparse-sparse multiplication are outside scope.
- Python/host checks and device CSR validation protect inputs. NPU computation
  never falls back to CPU. Topology caches do not cache numerical inputs.
- PyTorch mutations invalidate caches. Inference tensors are not cached. Clear
  caches after external raw-pointer writes. clear_validation_cache clears entries;
  validation_cache_info returns an immutable snapshot. coo_to_csr profiles a fresh
  conversion on inputs satisfying its documented preconditions.

### spspmm — Sparse x Sparse Matmul

Native implementation of `torch_sparse.spspmm`: multiplies two
COO sparse matrices and returns the coalesced COO product. Ascend 950 (arch35)
runs SIMT kernels and A2/A3 (arch22) runs classic AscendC kernels; the API,
semantics and output layout are identical on both.

```python
def spspmm(
    index_a: Tensor, value_a: Tensor,
    index_b: Tensor, value_b: Tensor,
    m: int, k: int, n: int,
    coalesced: bool = False,
) -> tuple[Tensor, Tensor]
```

`index_a`/`index_b` are int64 `[2, nnz]` coordinates of the `(m, k)` and `(k, n)`
operands; `value_a`/`value_b` hold one FP32 or FP16 weight per edge and share one
dtype. `m`, `k` and `n` give the matrix shape (`m` rows, inner dimension `k`,
`n` columns), all non-negative; when `coalesced` is `True` the inputs are assumed
already row-major coalesced with unique coordinates, and the merge stage is
skipped. The result is `(index_c, value_c)`: int64 `[2, nnzC]` coordinates and the
matching weights on the same NPU.

The argument names follow the repository's snake_case style; the positional order
matches `torch_sparse.spspmm`, so positional calls only need the module name
replaced.

- The output is row-major: row ids ascend, column ids ascend strictly inside
  every row, and no coordinate repeats; duplicate products are summed.
- Structural zeros survive: a coordinate whose products cancel is kept with
  weight zero.
- The default `coalesced=False` sorts and merges both operands on the device
  first. With `coalesced=True` the device validates that the rows ascend and the
  columns ascend strictly, and raises instead of returning a wrong result.
- `nnzA == 0`, `nnzB == 0` or `n == 0` yields an empty product; edges with
  `k == 0` or `n == 0` are rejected.
- The candidate product count is data dependent; inputs needing more than `2^30`
  candidate slots are rejected explicitly.
- On arch22 the merge pass keeps `cursors` in UB; when the A dimension exceeds
  8192, the calling block generates rows using device `cursors`, avoiding the
  extra row-scale amplification.
- The result length `nnz(C)` is data dependent, so the host reads a few scalars
  (the input validation flag, the candidate slot count and `nnz(C)`) back from the
  device; every read synchronizes the current NPU stream.
- Forward only: no autograd, and inputs that require grad are rejected rather
  than silently detached.

```python
import torch
import torch_npu
import ops_gnn

torch.npu.set_device(0)
index_a = torch.tensor([[0, 0, 1], [0, 1, 0]], device="npu", dtype=torch.int64)
value_a = torch.tensor([1.0, 2.0, 3.0], device="npu")
index_b = torch.tensor([[0, 1, 1], [0, 0, 1]], device="npu", dtype=torch.int64)
value_b = torch.tensor([4.0, 5.0, 6.0], device="npu")
index_c, value_c = ops_gnn.spspmm(index_a, value_a, index_b, value_b, 2, 2, 2)
```

For benchmarks, see the [development guide](development_guide.md#spspmm).

### spadd — Sparse Matrix Addition

Native implementation of `torch_sparse.spadd`: adds two equally shaped COO
sparse matrices as `A + alpha * B` and returns the coalesced COO result, matching
PyG sparse-tensor addition (union pattern). Ascend 950 (arch35) runs SIMT kernels
and A2/A3 (arch22) runs classic AscendC kernels; the API, semantics and output
layout are identical on both.

```python
def spadd(
    index_a: Tensor, value_a: Tensor,
    index_b: Tensor, value_b: Tensor,
    m: int, n: int,
    alpha: float = 1.0,
    coalesced: bool = False,
) -> tuple[Tensor, Tensor]
```

`index_a`/`index_b` are int64 `[2, nnz]` coordinates of the two `(m, n)`
operands; `value_a`/`value_b` hold one FP32 or FP16 weight per edge and share one
dtype. `alpha` scales the right operand and must be finite and within the float32
range. When `coalesced` is `True` the inputs are assumed already row-major
coalesced with unique coordinates, and the merge stage is skipped. The result is
`(index_c, value_c)`: int64 `[2, nnzC]` coordinates and the matching weights on
the same NPU.

The argument names follow the repository's snake_case style; the positional order
matches `torch_sparse.spadd`.

- The output is the union of both patterns, row-major: row ids ascend, column ids
  ascend strictly inside every row, and no coordinate repeats.
- A coordinate present in both operands holds `value_a + alpha * value_b`; a
  coordinate present on one side only holds `value_a` (left) or `alpha * value_b`
  (right).
- Structural zeros survive: a coordinate whose weights cancel is kept with
  weight zero.
- The default `coalesced=False` merges duplicate coordinates inside each operand
  first. With `coalesced=True` the device validates that the rows ascend and the
  columns ascend strictly, and raises instead of returning a wrong result.
- Out-of-range coordinates (`row` outside `[0, m)` or `col` outside `[0, n)`) are
  rejected on both paths: before the merge when `coalesced=False` and on the
  device when `coalesced=True`.
- Empty operands (`nnzA == 0` and `nnzB == 0`) yield an empty result; edges with
  `m == 0` or `n == 0` are rejected.
- `m`, `n` and `nnzA + nnzB` are all bounded by the int32 limit and rejected
  explicitly when exceeded.
- The result length `nnz(C)` is data dependent, so the host reads a few scalars
  (the input validation flag and `nnz(C)`) back from the device; every read
  synchronizes the current NPU stream.
- Forward only: no autograd, and inputs that require grad are rejected rather
  than silently detached.

```python
import torch
import torch_npu
import ops_gnn

torch.npu.set_device(0)
index_a = torch.tensor([[0, 1], [0, 1]], device="npu", dtype=torch.int64)
value_a = torch.tensor([2.0, 3.0], device="npu")
index_b = torch.tensor([[0, 1], [1, 0]], device="npu", dtype=torch.int64)
value_b = torch.tensor([5.0, 7.0], device="npu")
index_c, value_c = ops_gnn.spadd(index_a, value_a, index_b, value_b, 2, 2)
# index_c = [[0, 0, 1, 1], [0, 1, 0, 1]]
# value_c = [2.0, 5.0, 7.0, 3.0]
```

For benchmarks, see the [development guide](development_guide.md#spadd).

---

### knn / knn_graph — Exact Neighbor Search

This operator performs exact candidate scanning and Top-K selection with
Ascend C SIMT. It exposes `ops_gnn.knn` and the composed Python API
`ops_gnn.knn_graph`.

#### Interfaces

```python
knn(x, y, k, batch_x=None, batch_y=None, cosine=False,
    num_workers=1, batch_size=None)
knn_graph(x, k, batch=None, loop=False, flow='source_to_target',
          cosine=False, num_workers=1, batch_size=None)
```

- `x[N,F]` and `y[M,F]` must share the NPU device, feature dimension and
  FP16/FP32 dtype. One-dimensional inputs become `[N,1]`. Noncontiguous
  inputs are made contiguous within the call.
- The result is an NPU int64 tensor `[2,M*k]`: query indices in row 0 and
  source indices in row 1. An input with `numel()==0` produces `[2,0]`.
- Batch vectors are sorted int64. `bucketize` constructs pointers for
  multiple batches; candidates never cross the query's batch boundary.
- Cosine distance executes on NPU. A zero-norm pair has distance 1.
- `knn_graph(loop=False)` requests `k+1` neighbors and removes self-loops.
  Both flow directions are supported. `num_workers` is accepted but ignored.

#### Boundaries and numerical semantics

Require `1 <= k <= N` within each query's batch. Fixed-capacity local
state handles `k<=64`; larger K uses dynamic Top-K state. The reference
GPU's `k<=100` limit is not imposed. Regression cases cover
65/100/101/128/129/257, `k=N`, and graph calls across dispatch boundaries.
Without self-loops, graph calls require `k+1<=N`. Batches must be sorted.
NaN/Inf ordering is not part of the validated contract.

L2 follows CPU torch_cluster's nanoflann L2_Adaptor: squared differences
are added left-associatively in groups of four features, then added to the
distance accumulator. Remaining features are processed sequentially.
FP16 explicitly rounds subtraction, multiplication and each addition to
FP16; it does not accumulate in FP32. FP32 preserves the same grouping
in source and uses the repository's default compiler settings.
L2 ties follow CPU tree-query order using metadata built on NPU. Cosine
uses FP32 dot products and norms, breaking ties by smaller source index.

Numerical compatibility targets genuine CPU torch_cluster 1.6.3. Other
references with sequential FP16 accumulation can select different neighbor
sets and are not substitutes for the grouped-four arithmetic above.

#### Implementation

| File | Responsibility |
| --- | --- |
| `csrc/npu/knn/op_host/knn.cpp` | Argument and batch validation, output allocation, current-stream launch |
| `csrc/npu/knn/op_kernel/arch35/knn_kernel.cpp` | Query partitioning, distances, ordered Top-K |
| `csrc/npu/knn/op_kernel/arch35/knn_tree.h` | NPU partitioning, leaf order and tie traversal; see [third-party sources](#knn-third-party-sources) |
| `python/ops_gnn/knn.py` (repository root) | Input preparation, bucketize, graph composition |

Each AIV runs 256 SIMT threads. A thread scans all candidates for each
assigned query. Small K dispatches capacities 1/4/8/16/32/64; F=3/16/32
with capacity at most 32 caches query coordinates. Large K allocates
M-by-K FP32 distance state and stores indices directly in output columns.
Queries own disjoint state slices. No extra M-by-N distance table is
materialized. Tree metadata costs O(N) for FP16 and O(N*F) for FP32 and
is included in full API timing.

One block builds each batch's tree. All 256 threads cooperate on the
first 7 FIFO nodes, increasing to 31 for batchN>=8192 and 63 for
batchN>=16384 when effective tree dimensions are at most 3. FP16 uses
only the first coordinate for tree construction. Remaining disjoint
subtrees are processed in parallel frontiers. An 8 KiB UB holds block
min/max reductions, counts and prefix offsets. FP32 reuses the selected
axis range; temporary swap positions reuse unallocated node storage and
are discarded before that storage is reused.

For `k=N`, Top-K state naturally reaches the full-table order of size.
There is no cross-call answer cache, CPU distance computation or
approximate search.

#### KNN Third-Party Sources

The repository-root [LICENSE](../../LICENSE) retains the original copyrights
and complete MIT and BSD licenses once, without duplicating license text in
translated documentation. The [CANN license](../../LICENSE) for new local
portions is unchanged; it does not replace the third-party terms.

##### Python interfaces

Argument preparation and graph composition in `python/ops_gnn/knn.py`
follow [`torch_cluster/knn.py` from pytorch_cluster 1.6.3](https://github.com/rusty1s/pytorch_cluster/blob/1.6.3/torch_cluster/knn.py)
by Matthias Fey (MIT). The adapted scope comprises both public APIs'
parameter names/defaults and the empty-input, shape/contiguity, batch-size
and bucketize preparation in `_knn_impl`. `_knn_graph_impl` retains k+1,
self-loop removal and flow semantics. Argument records, `Signature.bind`
and NPU PyBind dispatch are local adaptations.

No torch_cluster CPU/CUDA search source or binaries are bundled. Tests use
the independent PyTorch CPU reference in `test/knn/arch35/golden.py`;
neither testing nor the NPU runtime requires the torch_cluster package.

##### nanoflann rules

The tree partition, traversal-order and distance-arithmetic rules adapt
the [nanoflann header bundled in pytorch_cluster](https://github.com/rusty1s/pytorch_cluster/blob/e9a855c284b45edcbf0282cf70ac09bee0ce4e49/csrc/cpu/utils/nanoflann.hpp)
at commit `e9a855c284b45edcbf0282cf70ac09bee0ce4e49`
(`csrc/cpu/utils/nanoflann.hpp`, BSD, Jose Luis Blanco).

| Local file and functions | Upstream rules |
| --- | --- |
| `csrc/npu/knn/op_kernel/arch35/knn_tree.h`: `SelectSplit`, `SerialPartition`, `CooperativePartition` | `middleSplit_` and `planeSplit`: axis, thresholds and two-pointer permutation |
| `csrc/npu/knn/op_kernel/arch35/knn_tree.h`: tree construction and `Earlier` | `divideTree` and `searchLevel`: bounds, leaf order and traversal |
| `csrc/npu/knn/op_kernel/arch35/knn_kernel.cpp`: `L2Distance`, `SquaredDifference` | `L2_Adaptor::evalMetric`: grouped-four arithmetic |
| `test/knn/arch35/golden.py`: `_TieOrder` | Independently implemented CPU partition/traversal rules for equal-distance ordering |

These are NPU adaptations, not a copy of the complete nanoflann header.
NPU layouts, cooperative reductions/scans, kernel dispatch and streaming
Top-K are implemented here. Three production files contain adapted
interfaces/rules: `knn.py`, `knn_tree.h` and `knn_kernel.cpp`; this does not
attribute the whole project to a third party. SCA similarity percentages
do not define the adaptation scope. MIT and BSD cover different sources
and are not interchangeable. Attribution remains in each affected source.

#### Build and test

Validated: Ascend950PR (`dav-3510`), CANN 9.1.0, PyTorch 2.7.1,
torch_npu 2.7.1.post8 and Python 3.12.13. Other platforms are not claimed
as validated. From the repository root in the configured environment:

```bash
source /usr/local/Ascend/cann/set_env.sh
cmake -S . -B build/cmake_python -DWITH_PYTHON=ON \
      -DCMAKE_BUILD_TYPE=Release -DNPU_ARCH=dav-3510
cmake --build build/cmake_python -j 4
export PYTHONPATH="$PWD/python"
NPU_DEVICE_ID=0 python -m pytest test/knn/arch35 -v --maxfail=1
python test/knn/arch35/benchmark_knn.py --warmup 20 --iters 100 \
       --json-output /path/to/new-run/benchmark.json
```

The test directory contains functional tests, API contracts, the independent
CPU reference, CPU-only reference self-tests and a performance script.
`golden.py` exhaustively evaluates every candidate in blocks of at most 32
queries, preserving grouped-four FP16/FP32 arithmetic and L2 tree tie order;
tree metadata only determines equal-distance ordering, never search pruning.
It imports neither `ops_gnn`, `torch_npu` nor `torch_cluster`. Run the reference
self-tests are included in the single `test_knn.py` test entry point. Without
an NPU or its extensions, select only these tests and bypass the shared
device-architecture conftest:

```bash
python -m pytest test/knn/arch35/test_knn.py \
       --confcutdir=test/knn/arch35 -k test_golden_ -q
```

Functional tests still compare complete neighbor-edge multisets; cosine uses
a CPU double reference. The benchmark covers 32 shapes in both dtypes,
requiring `reference_ms / measured_ms >= 0.45` for each case. `--quick`
is diagnostic only. Store reports outside the source tree and attach
validation results to the PR rather than committing them as source files.

#### Example

```python
import torch
import torch_npu
from ops_gnn import knn, knn_graph

torch.npu.set_device(0)
x = torch.randn(128, 3, device="npu", dtype=torch.float32)
y = torch.randn(32, 3, device="npu", dtype=torch.float32)
edge = knn(x, y, k=8)           # [2, 256]: y indices, x indices
graph = knn_graph(x, k=8)       # No self-loops, source_to_target
torch.npu.synchronize()
```

### fps — Farthest Point Sampling

#### Supported Products

| Product | Supported |
| --- | :---: |
| Ascend 950PR&950DT products (arch35) | √ |
| Atlas A2/A3 products (arch22) | √ |

#### Function

FPS (Farthest Point Sampling) iteratively selects the point farthest from the already selected set within each batch. `random_start` determines the first point. Each subsequent iteration computes every candidate's minimum squared Euclidean distance to the selected set and selects the point with the greatest such distance.

For a point set $X=\{x_i\}_{i=0}^{N-1}$, iteration $t$ maintains:

$$
d_i^{(t)}=\min\left(d_i^{(t-1)},\lVert x_i-x_{s_{t-1}}\rVert_2^2\right),
\qquad
s_t=\operatorname*{argmax}_i d_i^{(t)}.
$$

The sample count of each batch follows the `torch_cluster` 1.6.3 CPU path: a Python scalar `ratio` is first converted into a Tensor of `src.dtype`, a Tensor `ratio` retains its input dtype, and float32 `degree` is then multiplied by `ratio` and rounded with `ceil`. The output contains global `int64` indices into the input `src`.

#### Python Interface

```python
def fps(
    src: torch.Tensor,
    batch: Optional[Tensor] = None,
    ratio: Optional[Union[Tensor, float]] = None,
    random_start: bool = True,
    batch_size: Optional[int] = None,
    ptr: Optional[Union[Tensor, List[int]]] = None,
) -> torch.Tensor
```

##### Parameters

| Parameter | Type | Description |
| --- | --- | --- |
| `src` | `float16`/`float32` Tensor `[N, *]` | Point features; execution occurs on the NPU, with an internal flattening to `[N, F]`. |
| `batch` | Optional `int64` Tensor `[N]` | Batch assignment. Defaults to one batch. When used for segmentation, batch IDs must be in nondecreasing order, with points in each batch contiguous. |
| `ratio` | Optional float or floating-point Tensor | Range `(0, 1]`; either a scalar or one value per batch. Defaults to `0.5`. |
| `random_start` | bool | With `False`, each segment starts at local index 0. With `True`, it matches `torch_cluster` 1.6.3 CPU and uses the process-global `libc rand() % degree`. |
| `batch_size` | Optional int | Number of batches when `batch` is provided; defaults to `max(batch) + 1`. |
| `ptr` | Optional `int64` Tensor or `List[int]` | CSR segment boundaries; takes precedence over `batch` when provided. |
| Return value | `int64` Tensor `[K]` | Global sampled indices on the NPU. |

#### Constraints

- `src` must reside on the NPU; `float16` and `float32` are supported.
- Every value in `ratio` must satisfy `0 < ratio <= 1`.
- `ptr` must be nondecreasing, start with 0, and end with `N`.
- An empty input returns an empty `int64` Tensor on the NPU.
- Distances and ties follow the actual `torch_cluster` CPU expression `(x - x[idx]).pow_(2).sum(1)` and first-index `argmax` semantics: equal maximum distances select the lowest absolute index.
- `float16` subtraction and squaring preserve fp16 rounding. CPU `sum` accumulates internally in fp32 and rounds the resulting distance back to fp16; the minimum-distance state remains fp16.
- `random_start=True` consumes the process-global libc RNG, which `torch.manual_seed` does not control. Exact CPU/NPU comparisons must reset the same `libc srand` value separately before each call. Multi-batch CPU comparisons use a fixed single thread.

#### Implementation

- The Host layer validates parameters, computes the output length, obtains the current stream, and plans UB capacity.
- Eager mode uses the low-overhead pybind entry. TorchScript mode invokes the same Host/Kernel implementation through the registered `torch.ops.ops_gnn.fps_batch` Dispatcher entry; all four overloads can be compiled and executed.
- Common performance shapes use SoA layout and vector instructions within one AIV core. The implementation retains minimum distances and performs the maximum reduction in UB, reducing GM round trips during each iteration.
- Inputs with more than 16384 points, or high-dimensional shapes unsuitable for the vector UB path, use a 256-thread SIMT fallback on arch35 and a tiled vectorized fallback on arch22 (`dav-2201`). Distance computation, cross-lane/tile combination, and tie comparison preserve the current CPU contract.
- A single batch with a scalar `ratio` and `random_start=False` uses the low-overhead entry, avoiding transfers of unrelated small Tensor metadata. Unit tests for arch22 live in `test/fps/arch22/test_fps.py`.

#### Example

```python
import torch
from ops_gnn import fps

src = torch.randn(4096, 4, dtype=torch.float16, device="npu")
index = fps(src, ratio=0.5, random_start=False)
sampled = src[index]
```

#### Build and Validation

Run the following commands from the repository root:

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
cmake -S . -B build/cmake_python_dav-3510 \
  -DNPU_ARCH=dav-3510 -DWITH_PYTHON=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/cmake_python_dav-3510 -j4
export PYTHONPATH=$PWD/python
NPU_DEVICE_ID=0 /usr/local/python3.12.13/bin/python3 -m pytest test/fps/arch35/test_fps.py -k npu_torchscript
NPU_DEVICE_ID=0 /usr/local/python3.12.13/bin/python3 -m pytest \
  test/fps/arch35/test_fps.py -v
NPU_DEVICE_ID=0 /usr/local/python3.12.13/bin/python3 test/fps/arch35/benchmark_fps.py \
  --warmup 20 --iter 100 --device npu
```


#### Test commands

Build the extension with the repository instructions and matching CANN,
PyTorch and torch_npu versions, then run from the repository root:

```bash
python -m pytest test/fps/arch35/test_fps.py -v
python -m pytest test/fps/arch35/test_fps.py -k npu_torchscript -v
python test/fps/arch35/benchmark_fps.py --help
```

The functional tests exercise the public `ops_gnn.fps()` entry point.
`golden.py` implements a CPU greedy FPS generator and an independent
step-by-step CPU sequence checker using PyTorch only. No formal test imports
torch_cluster. Scalar ratios are represented in the source dtype before
float32-degree multiplication and ceil; distance ties choose the first index.
The output uses global int64 indices, with ptr/batch boundaries tested separately.

For random starts, set the seed and supply the exact per-segment start indices
to the CPU reference. The native CPU oracle uses libc RNG, which is independent
of the PyTorch RNG. Random-start equivalence must therefore be checked with
the actual oracle seed as well as the PyTorch seed.

NPU tests are skipped when the NPU extension is unavailable. CPU count and
TorchScript metadata tests do not prove NPU correctness or performance.
Benchmarks retain the 42 taskbook dtype/shape points and the 0.45 ratio threshold.
Comparison tools, historical attachments and self-test reports belong to the
separate acceptance materials, not the production repository.


---

### matrix_exp — Matrix Exponential

Computes the matrix exponential exp(A) for batches of square matrices, aligned
with `torch.linalg.matrix_exp` on Ascend 950 (arch35). The dedicated small-matrix
kernel uses AIC Cube and AIV Vector.

**Signature:**

```python
def matrix_exp(a: Tensor, *, out: Optional[Tensor] = None) -> Tensor:
```

**Parameters:**

| Parameter | Type | Direction | Description |
|-----------|------|-----------|-------------|
| a | Tensor | input | Square matrices of shape `(..., n, n)` (last two dims equal) on the NPU device; supports float32 / float16 / bfloat16, computed internally in float32 |
| out | Optional[Tensor] | output | Optional output tensor; dtype / device / shape are validated when provided, non-contiguous views are supported (computed via a contiguous buffer and written back to the view) |

**Returns:**

A tensor with the same dtype and shape `(..., n, n)` as the input; newly
allocated when `out` is not provided.

**Behavior:**

- Each matrix in a batch is computed independently. Accuracy tests use an FP64 reference.
- For `2 <= n <= 128`, a dedicated scaling-and-squaring kernel uses the Frobenius norm to choose the scaling count and evaluates the polynomial with Horner's method.
- For `128 < n <= 2048`, the FP32 scaling-and-squaring path uses the matrix 1-norm to choose the scaling count. When all matrices in the batch have a 1-norm of at most 1/8, it evaluates a degree-5 Taylor polynomial with three batched matrix multiplies. Other inputs use seven batched matrix multiplies to evaluate the degree-18 polynomial before squaring.
- n=1 takes the pure-Vector element-wise `exp` fast path (batch dim fully parallel)
- Accuracy is accepted in `||A||_F` buckets: fp32 reaches 1e-5 for norm <= 8, relaxing stepwise to 1e-2 as the norm grows; fp16 / bfloat16 are dominated by output quantization (no worse than 2e-3 / 2e-2)

**Notes:**

- The maximum matrix order is 2048.
- float64 / complex are not supported (the 950 Cube has no fp64) and raise on call — an explicit divergence from torch
- Autograd is supported when `out` is omitted. The input gradient has the same shape and dtype as the input.
- Non-contiguous inputs are made contiguous on host; an empty batch returns an empty tensor
- The kernel runs asynchronously on the current NPU stream; call `torch.npu.synchronize()` before reading results on host

**Example:**

```python
import torch
import ops_gnn

a = torch.zeros(2, 2, device='npu')
a[0, 0] = 1.0
out = ops_gnn.matrix_exp(a)
# tensor([[2.7183, 0.0000],
#         [0.0000, 1.0000]], device='npu:0')

batch = torch.randn(4, 8, 8, device='npu')
result = ops_gnn.matrix_exp(batch)   # (4, 8, 8)

provided = torch.empty_like(result)
ops_gnn.matrix_exp(batch, out=provided)  # writes into provided and returns the same tensor
```

**Implementation:**

- **Small-matrix kernel mode**: `KERNEL_TYPE_MIX_AIC_1_2` (1 AIC + 2 AIV per block, only the subBlock 0 AIV participates)
- **AIV**: GM→UB load, Cast to fp32, Frobenius norm, s/σ scaling factors, Horner scalar multiply-add, output Cast
- **AIC**: 8 Horner Mmad(A@E) + s squaring Mmad(E@E), via the CANN SDK tensor_api (`AscendC::Te`)
- **Data exchange**: all-fp32 pipeline; E round-trips through the GM workspace each round (3510 has no UB→L1 fp32 direct path), nPad-square layout, CrossCore MODE4 flag lockstep
- Run correctness tests with `pytest test/matrix_exp/arch35/test_matrix_exp.py -v`.
- Run `python test/matrix_exp/arch35/benchmark_matrix_exp.py --n 2048 --batch 16 --norm 4` to measure median latency for forward, backward, and forward plus backward.

See the [design document](../experiment/design/matrix_exp/matrix_exp_design_en.md) for implementation details.

### coo_has_duplicate — COO Edge-Pair Duplicate Detection

Reports whether a COO graph contains a repeated `(row, col)` edge pair, backing
`g.is_multigraph` on NPU: a COO-only graph is a multigraph exactly when at least
two edges share the same source and destination node ids.

```python
def coo_has_duplicate(row: Tensor, col: Tensor) -> bool:
```

| Parameter | Type | Direction | Description |
|-----------|------|-----------|-------------|
| row | Tensor | input | COO source node ids, a 1-D `torch.int32`/`torch.int64` NPU tensor of length E |
| col | Tensor | input | COO destination node ids, 1-D with the same dtype, device and length as `row` |

**Return value:**

Returns a `bool`: `True` when the graph has a repeated `(row, col)` edge pair,
`False` otherwise. `E < 2` always returns `False`.

**Function description:**

The computation runs entirely on the NPU and does not depend on dgl. On the
dav-2201 (arch22 / 910B) build, when the maximum nonnegative node id is below
4M (`2**22`), the default path is a **single-kernel, multi-block LSD
(least-significant-digit) counting sort**: each block builds a private column
histogram over its input slice, DMA-merges across blocks through Global
Memory, and block 0 performs the merged-column prefix, stable scatter by
column, row histogram/prefix and adjacent-equality duplicate check in the same
kernel. This avoids global atomic accumulation and cross-kernel coordination,
bypassing the dav-2201 multi-kernel launch fault and the AIV lack of global
atomics. When the ids exceed 4M or the build is not dav-2201, the operator
falls back to the memory-safe `HasDuplicatePacked`: it packs the ordered pair
into an int64 key, sorts on device with `torch.sort`, and detects adjacent
equal keys.

**Implementation architecture:**

- **Multi-block parallelism**: a single kernel with `blockDim = blocks`. The
  default block count is `clamp(ceil(E/4096), 1, 16)`, defensively clamped to
  at most 40, so it stays within the dav-2201 single-wave `SyncAll<true>()` AIV
  block capacity (empirically B<=40 exits correctly, B>=41 deadlocks).
- **Cross-block merge**: cross-block data flows exclusively through the DMA
  engine (two hardware cross-block barriers `SyncAll<true>()`); no scalar
  cross-core coordination.
- **Block-count test hook**: the environment variable
  `OPSGNN_COO_HAS_DUP_BLOCKS` (a positive integer in `[1, 40]`) is used only by
  the test suite to exercise `n<B`/`n==B`/ragged-tail structure paths through
  the public interface; out-of-range values fall back to the default block
  count, never affecting the production default or mapping to a deadlocking
  blockDim.
- **Node budget**: `kMaxNodeCount = 4M` distinct node ids.

**Notes:**

- `row` and `col` must be 1-D, equal length, share the same dtype
  (`torch.int32` or `torch.int64`) and device, and must be NPU tensors.
- Node-id domain: the spec domain is nonnegative ids; the range is bounded by
  `kMaxNodeCount` (4M) and the int64 packing overflow check. Mixed-signed
  negative ids are not strongly validated (recorded as a non-issued hardening
  suggestion).
- The return is a synchronous host `bool`; the LSD path records the result via
  a same-core scalar GM store by block 0 and the host reads it back with a
  synchronizing device-to-host copy.

**Usage example:**

```python
import torch
import ops_gnn

device = "npu"
row = torch.tensor([0, 1, 1, 2], dtype=torch.int64, device=device)
col = torch.tensor([1, 0, 2, 1], dtype=torch.int64, device=device)
print(ops_gnn.coo_has_duplicate(row, col))  # False

row = torch.tensor([0, 1, 1, 1], dtype=torch.int64, device=device)
col = torch.tensor([1, 0, 1, 1], dtype=torch.int64, device=device)
print(ops_gnn.coo_has_duplicate(row, col))  # True: edge pair (1, 1) repeats
```

**Tests:** a single functional module
`test/coo_has_duplicate/arch22/test_coo_has_duplicate.py`, independent of dgl,
asserts every case through the public entry against the standalone PyTorch CPU
reference `golden.py` (`cpu_reference`); 147 cases in total:

- L0 acceptance (31): 12 edge classes x int32/int64, large graphs (200/1000
  nodes, 500+5 repeated edges), a mixed duplicate-free large graph, and an
  exhaustive sweep over <=3 nodes.
- DGL `is_multigraph` semantic port (10): the official step-wise insertion case
  and the dgl-ascend PR #51 reference scenarios.
- Multi-block structure (71): `n == B` / `n < B` idle slices, cross-block
  duplicate pairs and block windows past the node domain, driven through the
  internal block-count hook, plus the host validation rejections.
- White-box (35): the LSD/packed route boundary at the 4M id limit, radix
  sub-window boundaries, block-count hook limits (valid upper bound 40,
  out-of-range fallback) and the packed-key overflow guard.

```bash
export PYTHONPATH=$PWD/python
export NPU_DEVICE_ID=0
python -m pytest test/coo_has_duplicate/arch22 -v
```

The directory keeps the standard three-file layout (`golden.py`,
`test_coo_has_duplicate.py` and `benchmark_coo_has_duplicate.py`). The
performance script times the whole public call on five (edges, nodes) shapes
over int32/int64 with both multigraph and duplicate-free inputs:

```bash
NPU_DEVICE_ID=0 python test/coo_has_duplicate/arch22/benchmark_coo_has_duplicate.py
```

### sample — CSR Neighbor Sampling (torch_sparse.sample parity)

**Function Signature:**

```python
def sample(
    rowptr: Tensor,
    col: Tensor,
    num_neighbors: int,
    subset: Optional[Tensor] = None,
    seed: Optional[int] = None,
) -> Tensor:
```

NPU implementation of PyG's ``torch_sparse.sample``: for each selected CSR row,
draw ``num_neighbors`` neighbors uniformly with replacement and return a
``[num_rows, num_neighbors]`` tensor of neighbor node ids. A
``torch_sparse.SparseTensor`` may also be passed as the first argument
(``sample(src, num_neighbors, subset=None, seed=None)``).

**Parameters:**

| Parameter | Type | I/O | Description |
|-----------|------|-----|-------------|
| rowptr | Tensor | Input | 1-D `torch.int32`/`torch.int64` NPU CSR row offsets of length `N + 1` |
| col | Tensor | Input | CSR neighbor node ids sharing `rowptr`'s dtype/device |
| num_neighbors | int | Input | Number of samples per row in `[0, 2**31 - 1]` (with replacement) |
| subset | Optional[Tensor] | Input | Optional 1-D row ids (same dtype/device); defaults to rows `0..N-1` |
| seed | Optional[int] | Input | Optional reproducible seed in `[0, 2**32)`; defaults to a CPU RNG seed |

**Return Value:**

An NPU tensor of shape `[num_rows, num_neighbors]` with the same dtype/device
as `col`; each value is a neighbor of the selected row. Rows with degree 0 (or
invalid `subset` entries) are filled with `0`.

**Description:**

For each selected row, the kernel hashes `(seed, output row index, sample
index)` with a device-side Mix32 counter hash to pick a uniform local index in
`[0, degree)`, then reads `col[rowptr[row] + local]`. Identical inputs and seed
produce identical outputs on arch22 and arch35, independent of core scheduling.

**Implementation:**

- **Host layer**: validates metadata, allocates the output, and launches on the
  current NPU stream; partitions by rows (arch22) or output elements (arch35)
- **arch22 (A2/A3, `dav-2201`)**: Ascend C AIV kernel `SampleEntryInt32/Int64`
  with row-range parallelism and a final DCache clean/invalidate
- **arch35 (Ascend 950)**: SIMT kernel `SampleStageKernel<I>` using the same
  Mix32 hash so both targets agree elementwise
- No `torch_sparse` dependency; call `ops_gnn.sample` after `import ops_gnn`

**Notes:**

- `rowptr`, `col` and optional `subset` must be on one NPU; `rowptr` must be
  non-empty; all index tensors must share int32/int64 dtype
- Valid CSR invariants are assumed; the kernel clamps ranges defensively but
  does not scan all CSR values on the host
- With-replacement sampling only; `num_neighbors == 0` returns `[num_rows, 0]`;
  an empty `subset` returns `[0, K]`
- Forward only, no autograd

**Example:**

```python
import torch
import ops_gnn

rowptr = torch.tensor([0, 2, 5], dtype=torch.int64, device="npu")
col = torch.tensor([1, 2, 0, 1, 2], dtype=torch.int64, device="npu")
subset = torch.tensor([1, 0], dtype=torch.int64, device="npu")
out = ops_gnn.sample(rowptr, col, 4, subset, seed=42)
# out.shape == (2, 4); each row contains neighbors of the selected node
```

**Tests and Performance:**

```bash
PYTHONPATH=python pytest test/sample/arch22/test_sample.py -v
NPU_DEVICE_ID=<device_id> PYTHONPATH=python python test/sample/arch22/benchmark_sample.py
PYTHONPATH=python pytest test/sample/arch35/test_sample.py -v
```

---

### subgraph — CSR Induced Subgraph

**Function Signature:**

```python
def subgraph(
    rowptr: Tensor,
    col: Tensor,
    nodes: Tensor,
    return_edge_id: bool = True,
) -> Union[Tuple[Tensor, Tensor], Tuple[Tensor, Tensor, Tensor]]:
```

**Parameters:**

| Parameter | Type | I/O | Description |
|-----------|------|-----|-------------|
| rowptr | Tensor | Input | 1-D `torch.int32` or `torch.int64` NPU CSR row offsets of length `num_nodes + 1` |
| col | Tensor | Input | 1-D CSR column indices sharing `rowptr`'s dtype and device |
| nodes | Tensor | Input | 1-D selected node ids sharing `rowptr`'s dtype; unique values in `[0, num_nodes)` |
| return_edge_id | bool | Input | When True, also return each kept edge's original position in `col` |

**Return Value:**

Returns `(out_rowptr, out_col)`, or `(out_rowptr, out_col, out_eid)` when
`return_edge_id=True`. All outputs share the input index dtype and NPU device.

- `out_rowptr`: shape `[len(nodes) + 1]`, rows ordered as in `nodes`
- `out_col`: destinations of kept edges relabelled to their position in `nodes`, shape `[num_kept_edges]`
- `out_eid`: original `col` index of each kept edge, shape `[num_kept_edges]`

**Description:**

Extracts the subgraph of CSR graph `(rowptr, col)` induced on `nodes`, in
`nodes` order. Only edges whose destination is also in `nodes` are kept, each
destination is relabelled to its position in `nodes`, and duplicate edges keep
their input order within a row.

**Implementation Architecture:**

- **Host layer**: validates inputs and selects the execution path; larger
  subgraphs launch map / count / prefix / scatter phases, small ones use a
  single-pass path
- **Kernel mode**: Ascend C; blocks partition rows/output edges on full 64-byte
  cache lines
- **Mapping**: when `q <= 65536` and `n <= 65536` the map is replicated in UB as
  uint16 bit patterns; otherwise a global int32 map is used

Both architectures implement the same contract (row order, relabelling, edge id
semantics and duplicate order); their kernels differ:

- **arch22 (A2/A3, `dav-2201`)**: multi-phase (or single-pass) Ascend C kernel
  with an optional UB-resident node map
- **arch35 (Ascend 950)**: SIMT kernel with six launches per call
  (map / count / 256-row chunk scan / chunk-sum scan / scatter); the map is
  always global int32. When `e <= 16 * n` count and scatter use one warp per
  32 rows (one row per lane, with rows of degree > 16 handed back to the whole
  warp); otherwise one warp owns one row

**Notes:**

- `rowptr`, `col` and `nodes` must be 1-D tensors with the same dtype (int32 or
  int64) on the same NPU
- `nodes` must contain unique ids in `[0, num_nodes)`; other CSR invariants are
  not checked
- Node, edge and selected-node counts must not exceed `2^31 - 1`
- Integer results match exactly; forward only
- Native kernels are provided for arch22 (A2/A3, `dav-2201`) and arch35
  (Ascend 950, SIMT)

**Example:**

```python
import torch
import ops_gnn

device = "npu:0"
rowptr = torch.tensor([0, 2, 4, 6], dtype=torch.int64, device=device)
col = torch.tensor([1, 2, 0, 2, 0, 1], dtype=torch.int64, device=device)
nodes = torch.tensor([2, 0], dtype=torch.int64, device=device)

out_rowptr, out_col, out_eid = ops_gnn.subgraph(rowptr, col, nodes)
# out_rowptr = [0, 1, 2]; out_col = [1, 0]; out_eid = [4, 1]
```

**Tests and Performance:**

```bash
# Correctness tests (arch22)
PYTHONPATH=python pytest test/subgraph/arch22/test_subgraph.py -v

# Performance benchmark (arch22)
NPU_DEVICE_ID=<device_id> PYTHONPATH=python \
    python test/subgraph/arch22/benchmark_subgraph.py

# arch35 (Ascend 950) correctness and performance; skipped on A2/A3 by conftest.py
PYTHONPATH=python pytest test/subgraph/arch35/test_subgraph.py -v
NPU_DEVICE_ID=<device_id> PYTHONPATH=python \
    python test/subgraph/arch35/benchmark_subgraph.py
```

### sample_adj — CSR Adjacency Sampling

**Function Signature:**

```python
def sample_adj(
    rowptr: Tensor,
    col: Tensor,
    idx: Tensor,
    num_neighbors: int,
    replace: bool = False,
    seed: Optional[int] = None,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
```

**Parameters:**

| Parameter | Type | I/O | Description |
|-----------|------|-----|-------------|
| rowptr | Tensor | Input | 1-D `torch.int32` or `torch.int64` NPU CSR row offsets of length `num_nodes + 1` |
| col | Tensor | Input | 1-D CSR destination node ids sharing `rowptr`'s dtype and device; values must be non-negative |
| idx | Tensor | Input | 1-D query node ids sharing `rowptr`'s dtype and device; entries in `[0, num_nodes)` |
| num_neighbors | int | Input | Maximum sampled edges per row; negative keeps all row edges, otherwise `<= 2^31 - 1` |
| replace | bool | Input | True samples uniformly with replacement, False without replacement |
| seed | Optional[int] | Input | Optional deterministic seed in `[0, 2**32)`; `None` draws from the CPU RNG |

**Return Value:**

Returns `(out_rowptr, out_col, n_id, e_id)`; all outputs share the input index
dtype and NPU device:

- `out_rowptr`: shape `[len(idx) + 1]`, row `i` owns sampled edges in `[out_rowptr[i], out_rowptr[i+1])`
- `out_col`: local destination node ids of sampled edges, shape `[num_sampled_edges]`
- `n_id`: local-to-original node mapping; its first `len(idx)` entries equal `idx`;
  remaining unique sampled target nodes not present in `idx` are appended in
  ascending original node id order
- `e_id`: original edge ids in the input `col`, shape `[num_sampled_edges]`

**Description:**

Matches `torch_sparse.sample_adj` / `pyg_lib.sampler.sample_adj`: for every
query row in `idx`, sample neighbors from CSR row `(rowptr, col)` and build a
local adjacency matrix in `idx` order. `num_neighbors < 0` keeps every edge of
the selected row; `replace=True` samples `num_neighbors` edges for a non-empty
row (zero-degree rows emit no edges); `replace=False` samples
`min(degree, num_neighbors)` distinct edges via Knuth selection sampling.
Columns within each row are sorted by local node id and tie-broken by original
edge id. Query nodes occupy local ids `0..len(idx)-1` (duplicate `idx` entries
map to the last occurrence, matching upstream behavior); remaining unique
sampled targets are numbered in ascending original node id order and appended
to `n_id`.

**Implementation Architecture:**

Both architectures use the same deterministic Mix32 counter hash over (output
row index, sample index/position, seed) and the same semantic contract:

- **arch22 (A2/A3, `dav-2201`)**: multi-stage Ascend C kernel (row plan, row
  prefix sum, node init, sampling, presence counting, block prefix, node map,
  local column translation, UB row sort, large-row fallback sort). Row/edge
  outputs use byte-granular MTE3 `DataCopyPad` stores, and scalar GM accesses
  are partitioned on exclusive 64-byte cache lines.
- **arch35 (Ascend 950)**: staged SIMT kernel (clear, plan/init, 256-row
  chunked scan and total scan, sampling, presence, node chunked scan and total
  scan, map assignment, local column translation, per-row sort), using coherent
  SIMT global stores plus `AtomicOr`/`AtomicMax` for error masks and seed maps.

**Notes:**

- `rowptr`, `col` and `idx` must be 1-D tensors with the same dtype (int32 or
  int64) on the same NPU; `num_neighbors` is an int (not bool), `replace` is a
  bool, and `seed` is `None` or an int in `[0, 2**32)`
- Runtime validation checks selected row `rowptr` ranges, `idx` bounds and
  non-negative sampled `col` entries; invalid inputs raise `RuntimeError`
- Duplicate `idx` entries are allowed; `n_id` is unique for unique `idx`
- Non-contiguous inputs (`contiguous()` normalization), `torch.inference_mode()`
  and non-default streams are supported
- Non-negative target ids larger than `num_nodes - 1` are supported: the kernel
  first runs with dense `domain = num_nodes` and, if it detects a target beyond
  the domain, reruns once with `domain = max(col) + 1`. The dense domain is
  bounded by `2^24` (16,777,216) entries
- Forward only; no autograd. Node, edge, query and output edge counts are
  bounded by `2^31 - 1`
- Native kernels are provided for arch22 and arch35; arch35 has passed
  cross-compilation and awaits Ascend 950 hardware regression

**Example:**

```python
import torch
import ops_gnn

device = "npu:0"
rowptr = torch.tensor([0, 3, 5, 6, 6, 10], dtype=torch.int64, device=device)
col = torch.tensor([1, 2, 3, 0, 2, 3, 0, 1, 2, 3], dtype=torch.int64, device=device)
idx = torch.tensor([4, 0, 3], dtype=torch.int64, device=device)

out_rowptr, out_col, n_id, e_id = ops_gnn.sample_adj(
    rowptr, col, idx, num_neighbors=5, replace=False, seed=123)
# out_rowptr: sampled edge offsets per row (shape [4])
# n_id starts with idx, followed by unique sampled target nodes in ascending order
```

**Tests and Performance:**

```bash
# Correctness tests (arch22)
PYTHONPATH=python pytest test/sample_adj/arch22/test_sample_adj.py -v

# Performance benchmark (arch22)
NPU_DEVICE_ID=<device_id> PYTHONPATH=python \
    python test/sample_adj/arch22/benchmark_sample_adj.py

# arch35 (Ascend 950) correctness and performance; skipped on A2/A3 by conftest.py
PYTHONPATH=python pytest test/sample_adj/arch35/test_sample_adj.py -v
NPU_DEVICE_ID=<device_id> PYTHONPATH=python \
    python test/sample_adj/arch35/benchmark_sample_adj.py
```

---

## Testing Guide

### neighbor_sampler — PyG Neighbor Sampling

```python
def neighbor_sampler(
    rowptr: Tensor,
    col: Tensor,
    seed: Tensor,
    num_neighbors: Sequence[int],
    node_time: Optional[Tensor] = None,
    edge_time: Optional[Tensor] = None,
    seed_time: Optional[Tensor] = None,
    edge_weight: Optional[Tensor] = None,
    csc: bool = False,
    replace: bool = False,
    directed: bool = True,
    disjoint: bool = False,
    temporal_strategy: str = "uniform",
    return_edge_id: bool = True,
    rng_seed: Optional[int] = None,
    random_seed: Optional[int] = None,
) -> Tuple[Tensor, Tensor, Tensor, Optional[Tensor], List[int], List[int]]:
```

Native Ascend A2/A3 (arch22 / `dav-2201`) counterpart of PyG's
`torch.ops.pyg.neighbor_sample`, the primitive behind
`torch_geometric.sampler.NeighborSampler`. It performs homogeneous multi-hop
neighbor sampling and returns the sampled local subgraph together with global
node/edge mappings. `neighbor_sample` is an alias of the same implementation.

- `rowptr` / `col`: 1-D int32/int64 CSR (`colptr`/`row` when `csc=True`) on one
  NPU. `rowptr` has length `N + 1`, is non-decreasing, starts at zero and
  ends at `col.numel()`; column entries are in `[0, N)`. `seed` is a 1-D tensor
  of seed nodes in `[0, N)` with the same dtype/device.
- `num_neighbors`: per-hop fanouts (a list or single int); each entry is `-1`
  (keep all neighbors) or non-negative. `replace=True` samples with replacement;
  otherwise sampling is without replacement. `csc=True` only swaps the returned
  edge endpoint orientation; the input adjacency rows keep their meaning.
- `edge_weight`: optional 1-D non-negative floating weights
  (float16/float32/float64) for proportional sampling; mutually exclusive with
  temporal sampling. FP64 weights are validated and normalized per row in
  double precision before FP32 conversion so tiny positive rows do not
  underflow; the kernel scales each row by its maximum weight to keep CDF sums
  finite. Without replacement and `count < population`, exactly `count` unique
  edges are returned (pyg-lib parity): remaining zero-weight edges fill after
  positive weights are exhausted. With replacement, zero-weight edges are
  never sampled.
- Temporal sampling: choose one of `node_time` (length `N`) or `edge_time`
  (length `E`), requires `disjoint=True` and per-row neighborhoods sorted by
  time. `seed_time` overrides seed timestamps; it defaults to `node_time[seed]`
  and is required for `edge_time`. `temporal_strategy` is `uniform` or `last`.
  Weighted temporal sampling is not supported.
- `directed=False` (undirected induced subgraph) is not supported and raises.
- With `disjoint=True` every seed gets an independent subgraph and `node` has
  shape `[M, 2]` with `(batch_id, original_node_id)` rows. Otherwise `node` is a
  1-D global node list with seeds first and newly discovered nodes appended in
  first-seen order.
- Returns `(row, col, node, edge_id, num_sampled_nodes, num_sampled_edges)`:
  `row`/`col` are local edge endpoints (`row` is the center and `col` the
  neighbor by default, swapped when `csc=True`); `edge_id` holds original `col`
  edge indices (`None` when `return_edge_id=False`); the last two values are
  Python lists of per-hop sampled node/edge counts, with the first node count
  equal to `seed.numel()`. All index tensors share the input index dtype/device.
- Sampling is reproducible with `rng_seed` (or `random_seed`, in `[0, 2**32)`);
  when omitted a seed is drawn from the PyTorch CPU RNG. The kernel runs on the
  current NPU stream and synchronizes once to read per-hop counts and shrink
  exact outputs; validation reads a few device scalars. Only an `arch22` native
  kernel is provided (`csrc/npu/neighbor_sampler/`).

```python
import torch
import ops_gnn

rowptr = torch.tensor([0, 2, 3, 3], dtype=torch.long, device="npu")
col = torch.tensor([1, 2, 0], dtype=torch.long, device="npu")
seed = torch.tensor([0], dtype=torch.long, device="npu")
row, col_out, node, edge_id, nodes_per_hop, edges_per_hop = \
    ops_gnn.neighbor_sampler(rowptr, col, seed, [-1], rng_seed=1)
# node -> [0, 1, 2], row -> [0, 0], col_out -> [1, 2], edge_id -> [0, 1]
```

Tests live in `test/neighbor_sampler/arch22/`: `golden.py` contains the Python
reference and invariant checker, `test_neighbor_sampler.py` covers int32/int64,
multiple hops, replacement, `csc`, `disjoint`, edge weights (including zero-weight
fill, FP64 tiny positives and large finite weights), node/edge temporal sampling,
edge cases and invalid inputs, and `benchmark_neighbor_sampler.py` provides a
latency benchmark.

### Running Tests

```sh
# Run all tests for the local chip model (950→arch35, A2/A3→arch22; `pytest test/` only collects the matching directory automatically)
pytest test/ -v

# Run single operator test (arch35 on 950, arch22 on A2/A3)
pytest test/spmm_max/arch22/test_spmm_max.py -v
pytest test/spmm_min/arch22/test_spmm_min.py -v
pytest test/spmm_sum/arch22/test_spmm_sum.py -v
pytest test/spmm_mul_sum/arch22/test_spmm_mul_sum.py -v
pytest test/unified_spmm/arch22/test_unified_spmm.py -v
pytest test/spmm/arch35/test_spmm.py -v
pytest test/spmm_sum/arch35/test_spmm_sum.py -v
pytest test/spmm_max/arch35/test_spmm_max.py -v
pytest test/spmm_min/arch35/test_spmm_min.py -v
pytest test/unified_spmm/arch35/test_unified_spmm.py -v
pytest test/gather_csr/arch35/test_gather_csr.py -v
pytest test/segment_max_csr/arch35/test_segment_max_csr.py -v
pytest test/graclus_cluster/arch35/test_graclus_cluster.py -v
pytest test/graclus_cluster/arch22/test_graclus_cluster.py -v
python -m pytest test/gather_coo/arch35/test_gather_coo.py -v
python -m pytest test/gather_coo/arch22/test_gather_coo.py -v
pytest test/random_walk/arch35/test_random_walk.py -v
pytest test/radius/arch35/test_radius.py -v
pytest test/sparse/arch35/test_sparse.py -v
pytest test/matrix_exp/arch35/test_matrix_exp.py -v
pytest test/coo_has_duplicate/arch22 -v

# Run the random_walk performance benchmark
NPU_DEVICE_ID=<device_id> python test/random_walk/arch35/benchmark_random_walk.py

# Run SpMM performance benchmarks
NPU_DEVICE_ID=<device_id> python test/spmm_max/arch22/benchmark_spmm_max.py
NPU_DEVICE_ID=<device_id> python test/spmm_min/arch22/benchmark_spmm_min.py
NPU_DEVICE_ID=<device_id> python test/spmm_sum/arch22/benchmark_spmm_sum.py
NPU_DEVICE_ID=<device_id> python test/spmm_mul_sum/arch22/benchmark_spmm_mul_sum.py
# 3D BSpMM example; the max/min scripts also accept --batches
NPU_DEVICE_ID=<device_id> python test/spmm_sum/arch22/benchmark_spmm_sum.py --batches 4
NPU_DEVICE_ID=<device_id> python test/unified_spmm/arch22/benchmark_unified_spmm.py
# Higher-rank binary broadcast: [N,3,1] and [E,2,3,4] reduce to [M,2,3,4]
NPU_DEVICE_ID=<device_id> python test/unified_spmm/arch22/benchmark_unified_spmm.py \
  --op mul --reduce mean --lhs-shape 3,1 --rhs-shape 2,3,4
# Ascend 950 (arch35) native-kernel benchmarks, reported per platform
NPU_DEVICE_ID=<device_id> python test/spmm/arch35/benchmark_spmm.py --op mul --reduce mean
NPU_DEVICE_ID=<device_id> python test/spmm/arch35/benchmark_spmm.py --batches 4
NPU_DEVICE_ID=<device_id> python test/spmm_sum/arch35/benchmark_spmm_sum.py
NPU_DEVICE_ID=<device_id> python test/spmm_max/arch35/benchmark_spmm_max.py
NPU_DEVICE_ID=<device_id> python test/spmm_min/arch35/benchmark_spmm_min.py
NPU_DEVICE_ID=<device_id> python test/unified_spmm/arch35/benchmark_unified_spmm.py

# Run the radius official-baseline performance benchmark
python test/radius/arch35/benchmark_radius.py

# Run single test case
pytest test/segment_max_csr/arch35/test_segment_max_csr.py::test_segment_max_csr_basic -v
```

### Test Writing Template

```python
import pytest
import torch
import ops_gnn

def test_my_operator():
    """Test basic functionality"""
    device_id = int(os.environ.get("NPU_DEVICE_ID", 0))
    torch.npu.set_device(device_id)          # 1. Set NPU device
    torch.manual_seed(42)            # 2. Set random seed

    # 3. Create NPU Tensor
    src = torch.tensor([...], dtype=torch.float32, device=device)

    # 4. Call operator
    result = ops_gnn.my_op(src)

    # 5. Verify: device, shape, values
    assert result.device.type == 'npu'
    assert result.shape == expected_shape
    assert torch.allclose(result, expected)
```

---

### segment_coo — Sorted COO segment reductions

`segment_coo(src, index, out=None, dim_size=None, reduce="sum")` returns values.
The sum/add/mean-specific functions use the same arguments without reduce;
`segment_min_coo` and `segment_max_coo` return `(values, indices)`.

The int64 index must be sorted, nonnegative and in range. Reduction uses
`index.dim()-1`, with broadcasting across leading dimensions. Source rank is
1–8; supported dtypes are float16/float32/bfloat16/int8/uint8/int32/int64.
Strided inputs and outputs are supported. Alignment temporaries are copied
back to the caller's original out. An out buffer determines the segment count;
otherwise dim_size or the maximum index plus one is used. mul is unsupported.

A2 forward semantics: all reductions use supplied initial values. Sum/add
accumulate them, mean divides the accumulated numerator, and min/max update
only on strict improvement. Each batch's first nonempty segment uses out[0],
even when its label is nonzero; subsequent segments use their own seeds.
Empty segments and empty inputs preserve supplied out. Ordinary extrema ties
retain the first position. Each feature's argument state starts at zero and
carries across nonempty segments and batches; empty segments emit the reduction
length sentinel without changing that state. Without out, extrema start at
finite dtype identities and results still equal to the identity become zero.
Source NaNs do not update extrema; all-NaN nonempty segments retain prior arg
state. INT8/UINT8 mean explicitly returns zero when a nonempty count narrows to
zero, without executing device division by zero. These are forward rules only;
no backward implementation or gradient guarantee for special arg states is provided.

A2 also broadcasts a length-one index along the reduction dimension. Noncontiguous
out values/args are checked against a contiguous CPU copy with the same seed;
NPU writeback preserves the original out object and storage outside the view.
This does not assert identical behavior to the original noncontiguous CPU out API.

Ascend 950 retains its existing overwrite sum/add, last-tie and mathematical
byte-mean zero-divisor conventions. This A2 change does not alter that backend.

## Back to Main

- **[Back to README](../../README_en.md)**
- **[Development Guide](development_guide.md)**

## torch_sparse utility interfaces

Ascend A2/A3 (arch22) and Ascend 950 (arch35) both support `non_diag_mask` and the NPU frontend adapters for `SparseTensor.set_diag/fill_diag`. On A2/A3 `non_diag_mask` runs a native arch22 kernel with the same semantics described below. `torch_sparse_random_walk*` still requires the 950 kernel and raises `RuntimeError` on A2/A3.

On A2/A3, `import ops_gnn` also installs the NPU frontends for `torch_sparse.spmm` (COO), `torch_sparse.matmul`, `SparseTensor.spmm/matmul/__matmul__`, and `torch.ops.torch_sparse.spmm_sum/spmm_mean`. The NPU path calls ops-gnn native CSR kernels (`spmm_sum_csr`/`unified_spmm_csr` for unweighted inputs and `spmm_mul_sum_csr` for weighted inputs); first-order gradients reuse `csr_transpose` plus the same SpMM kernels for the dense operand and `sddmm_csr` (`dot` or `mul`) for edge weights. Supported reductions are `sum`, `add` and `mean` with float16/float32 two-dimensional dense operands and optional one- or two-dimensional `value`; `min`/`max` and higher-rank dense inputs raise `NotImplementedError` or `ValueError` on A2/A3. COO inputs are stably ordered into CSR. The PyG `spmm` helper and its GCN/GIN aliases route NPU `SparseTensor` inputs to this frontend, while CPU/CUDA inputs keep the upstream implementation.

`torch_sparse.mul` / `mul_` with a dense row or column scaling tensor are adapted on NPU: row-wise scaling expands the scaling tensor through `ops_gnn.gather_csr`, column-wise scaling gathers through `ops_gnn.index_select` (float16/bfloat16 scales are converted to float32 for the native gather and cast back to `value.dtype`, or to the scale dtype for unweighted inputs), and the scaled edge values are returned as a new `SparseTensor` (`mul_` updates in place). The upstream `(rows, 1, ...)` / `(1, cols, ...)` scaling shapes with trailing feature dimensions are supported, and a two-dimensional scaling vector also broadcasts over trailing dimensions of a multi-dimensional `value`. Autograd follows the edge `value` and the scaling tensor. Non-NPU inputs and the SparseTensor-by-SparseTensor branch keep the upstream implementation. On Ascend 950 builds where the native `index_select` binding is not available, column-wise scaling temporarily falls back to `torch.index_select`.

`torch_sparse.sum` (including `SparseTensor.sum` and `torch_sparse.reduce.reduction(..., reduce="sum")`) is also adapted for NPU `SparseTensor`: weighted `dim=0` uses `ops_gnn.scatter` with autograd, weighted `dim=1` uses `ops_gnn.segment_csr` with a `gather_csr` kernel backward, unweighted inputs use scatter counts or row-pointer differences, and `dim=None` or feature-dimension reductions use native tensor operations. Non-NPU inputs keep the upstream implementation.

### non_diag_mask

```text
non_diag_mask(row, col, M, N, k) -> Tensor
```

`row` and `col` are equal-length one-dimensional int64 COO indices on the same NPU. M and N are nonnegative dimensions; k is a signed diagonal offset. Noncontiguous inputs are accepted and copied to contiguous storage on their original device.

Every entry must satisfy `0 <= row[i] < M` and `0 <= col[i] < N`. If either dimension is zero, the input must have no entries. Indices need not be sorted and duplicates are permitted. The Host checks metadata immediately; index contents are checked on the NPU, so an out-of-range entry raises an asynchronous device error at a synchronization point such as `torch.npu.synchronize()`. A returned Tensor before synchronization is not evidence that invalid input succeeded. Do not consume results or reuse the failing context for measurements.

The bool output has length `E + num_diag`. For `k >= 0`, `num_diag = max(0, min(M, N-k))`; otherwise it is `max(0, min(M+k, N))`. The first E entries are `col-row != k`; the remaining `num_diag` entries are False.

This public layout follows the task contract. The NPU adapters for `SparseTensor.set_diag/fill_diag` separately sort COO entries and rebuild CSR caches; they do not use this layout as upstream sorted-insertion scatter indices. CPU/CUDA frontend implementations remain unchanged.

### Optional SparseTensor replacement values

For a weighted input, `values` may be None, a Python numeric scalar, or a Tensor broadcastable to `[num_diag, *value.shape[1:]]`. Tensor values must share the stored value's exact device, including its device index. Multi-element and empty Tensors must also have the same dtype; a one-element Tensor retains PyTorch scalar conversion, including zero-dimensional and `[1,1]` shapes. Unsupported conversions and incompatible broadcasting raise framework errors. Type, device and dtype checks run before the native mask call, including an empty diagonal.

For an unweighted input, supplied values are ignored and the output remains unweighted. None fills weighted diagonal features with ones; this is the existing NPU feature-valued behavior and is not a claim of equivalence to every upstream broadcasting corner case. The tensor computation is independently testable without installing the optional SparseTensor package.


### torch_sparse_random_walk

```text
torch_sparse_random_walk(rowptr, col, start, walk_length) -> Tensor
torch_sparse_random_walk_with_rand(rowptr, col, start, walk_length, rand) -> Tensor
```

The first three arguments are one-dimensional int64 tensors on the same NPU: CSR pointers, column indices and starting nodes. `walk_length` is nonnegative. The int64 output has shape `[S, walk_length+1]`, with starting nodes in its first column. Each step selects a neighbor uniformly. A valid zero-degree node terminates the walk and leaves the remaining entries at -1. Invalid CSR content, indices or starting nodes raise errors rather than being treated as valid dead ends.

The public operation obtains state from the NPU generator and runs Philox on the device. `torch_sparse_random_walk_with_rand` takes a same-device float32 `[S, walk_length]` tensor for comparisons with shared random inputs. Values must be finite and in `[0, 1)`. If float32 multiplication rounds a sampled index up to degree, the index is limited to degree-1.

Equal seeds do not imply equal random sequences across backends. Single-neighbor graphs and paths using shared rand tensors support elementwise comparisons. Cross-backend equality for the public multi-neighbor operation requires matching both the RNG algorithm and its consumption order.


### Implementation and errors

- Host code validates dtype, dimensions, devices, sizes and output-length overflow. Kernels incorporate content bounds checks. Outputs and contiguous copies stay on the NPU.
- Kernels use the caller's current NPU stream. Metadata errors are immediate; device content errors surface at synchronization. Run negative cases in separate processes with explicit synchronization and do not reuse their device context for timing.
- Kernels reside in `csrc/npu/non_diag_mask` and `csrc/npu/torch_sparse_random_walk`, avoiding collisions with the existing random_walk implementation and build objects. The `non_diag_mask` kernels live in `csrc/npu/non_diag_mask/op_kernel/arch22` and `arch35`; the shared host entry validates index ranges synchronously.
- Public Host/Kernel C++ interfaces use `opsgnn`. The utility walk parameters are named `TorchSparseRandomWalkLaunchParams`, distinct from the existing node2vec operator's parameter type. Dispatcher namespaces remain independent of C++ namespaces.
- The compatibility frontend resides in `python/ops_gnn/torch_sparse_utils.py`. Dispatcher registration retains the `torch_sparse` and auxiliary `ops_gnn` interfaces without CPU compute fallback.
- Kernels allocate no algorithm workspace. Random inputs, outputs, contiguous copies and SparseTensor frontend temporaries still consume memory; the complete call is not a zero-extra-memory operation.


### csrmm — Sparse-Sparse CSR Matrix Product (aligned with DGL `CSRMM`)

```python
ops_gnn.csrmm(
    a_indptr, a_indices, a_weights, b_indptr, b_indices, b_weights,
    num_cols=None, a_eids=None, b_eids=None
) -> Tuple[Tensor, Tensor, Tensor]
```

Computes `C = A @ B` for `A` an `(m, k)` CSR matrix and `B` a `(k, n)` CSR matrix.
The output sparsity is the structural union of the B columns reached through A's
entries (explicit zeros preserved), and each row's column indices are sorted
ascending, matching DGL `CSRMM` semantics.

- `a_indptr` / `a_indices` / `b_indptr` / `b_indices`: one-dimensional `int32` or
  `int64` tensors on the same NPU; all four must share one dtype. `a_indptr` has
  length `m+1` and `b_indptr` has length `k+1`.
- `a_weights` / `b_weights`: one-dimensional `float16`/`float32` values, one per
  index entry, with the same dtype. FP16 accumulates in float32 and rounds back
  to FP16 once at the end.
- `num_cols`: number of columns of B (`n`). Defaults to `max(b_indices) + 1`.
- `a_eids` / `b_eids`: optional edge-id arrays (DGL `A.data` / `B.data`). When
  given, the weights are interpreted as eid-indexed and reordered into CSR
  order before the kernel runs.

Returns `(c_indptr, c_indices, c_weights)`; the index tensors keep the input
index dtype and `c_weights` keeps the input weight dtype.

Raises `RuntimeError` when a row's referenced B slice exceeds the UB budget; no
CPU fallback is provided. Autograd, batching and hetero graphs are not
supported; use DGL's native path for those cases.

```python
from ops_gnn import csrmm

c_indptr, c_indices, c_weights = csrmm(
    a_indptr, a_indices, a_weights, b_indptr, b_indices, b_weights, num_cols=n)
```

Tests live in `test/csrmm/arch22/`.

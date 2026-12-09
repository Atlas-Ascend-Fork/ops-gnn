# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""``csr_get_data`` tests for arch22 (dav-2201).

Covers hit/miss resolution, duplicate edges taking the first match, duplicate and
unsorted queries, row/column broadcasting, empty inputs, out-of-range rows,
integer and floating data including unsigned dtypes, non-contiguous inputs, the
batched UB flush, autograd rejection and host-side validation.
"""

import os
import runpy
from pathlib import Path

import pytest
import torch

_GOLDEN = runpy.run_path(Path(__file__).with_name("golden.py"))
reference = _GOLDEN["csr_get_data_reference"]


def _device() -> torch.device:
    return torch.device(f"npu:{int(os.environ.get('NPU_DEVICE_ID', '0'))}")


@pytest.fixture(autouse=True)
def _drain_device():
    yield
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.synchronize()


@pytest.fixture(scope="module")
def op(npu_api):
    return npu_api.csr_get_data


def _matrix(num_rows, seed, dtype=torch.int64, num_cols=17, max_degree=8):
    generator = torch.Generator().manual_seed(seed)
    degrees = torch.randint(0, max_degree + 1, (num_rows,), generator=generator,
                            dtype=torch.int64)
    indptr = torch.cat([torch.zeros(1, dtype=torch.int64), degrees.cumsum(0)])
    nnz = int(indptr[-1])
    indices = torch.randint(0, num_cols, (nnz,), generator=generator, dtype=torch.int64)
    return indptr.to(dtype), indices.to(dtype)


def _check(got, want):
    if tuple(got.shape) != tuple(want.shape):
        raise AssertionError(f"shape {tuple(got.shape)} != {tuple(want.shape)}")
    if got.dtype != want.dtype:
        raise AssertionError(f"dtype {got.dtype} != {want.dtype}")
    torch.testing.assert_close(got.detach().cpu(), want, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
def test_matches_reference(op, idtype):
    dev = _device()
    indptr, indices = _matrix(64, 1, idtype)
    generator = torch.Generator().manual_seed(11)
    rows = torch.randint(0, 64, (96,), generator=generator, dtype=torch.int64)
    cols = torch.randint(0, 20, (96,), generator=generator, dtype=torch.int64)
    got = op(indptr.to(dev), indices.to(dev), rows.to(dev).to(idtype), cols.to(dev).to(idtype))
    want = reference(indptr, indices, rows.to(idtype), cols.to(idtype))
    _check(got, want)


def test_first_duplicate_edge_wins(op):
    dev = _device()
    indptr = torch.tensor([0, 4, 5], dtype=torch.int64)
    indices = torch.tensor([5, 7, 5, 9, 3], dtype=torch.int64)
    data = torch.tensor([10, 11, 12, 13, 14], dtype=torch.int64)
    rows = torch.tensor([0, 0, 1], dtype=torch.int64, device=dev)
    cols = torch.tensor([5, 3, 3], dtype=torch.int64, device=dev)
    got = op(indptr.to(dev), indices.to(dev), rows, cols, data.to(dev))
    want = torch.tensor([10, -1, 14], dtype=torch.int64)
    _check(got, want)


@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
def test_broadcast_row(op, idtype):
    dev = _device()
    indptr, indices = _matrix(16, 2, idtype)
    cols = torch.tensor([0, 1, 2, 3, 4], dtype=idtype)
    rows = torch.tensor([7], dtype=idtype)
    got = op(indptr.to(dev), indices.to(dev), rows.to(dev), cols.to(dev))
    _check(got, reference(indptr, indices, rows, cols))


@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
def test_broadcast_column(op, idtype):
    dev = _device()
    indptr, indices = _matrix(16, 3, idtype)
    rows = torch.tensor([0, 4, 8, 15], dtype=idtype)
    cols = torch.tensor([6], dtype=idtype)
    got = op(indptr.to(dev), indices.to(dev), rows.to(dev), cols.to(dev))
    _check(got, reference(indptr, indices, rows, cols))


def test_duplicate_and_unsorted_queries(op):
    dev = _device()
    indptr = torch.tensor([0, 2, 3, 5], dtype=torch.int64)
    indices = torch.tensor([4, 2, 9, 1, 7], dtype=torch.int64)
    rows = torch.tensor([2, 0, 2, 0, 1, 2], dtype=torch.int64, device=dev)
    cols = torch.tensor([7, 2, 7, 4, 9, 1], dtype=torch.int64, device=dev)
    got = op(indptr.to(dev), indices.to(dev), rows, cols)
    _check(got, reference(indptr, indices, rows.cpu(), cols.cpu()))


def test_empty_queries(op):
    dev = _device()
    indptr, indices = _matrix(8, 4)
    empty = torch.empty(0, dtype=torch.int64, device=dev)
    got = op(indptr.to(dev), indices.to(dev), empty, empty)
    if tuple(got.shape) != (0,):
        raise AssertionError(f"expected an empty result, got {tuple(got.shape)}")


def test_empty_matrix(op):
    dev = _device()
    indptr = torch.zeros(5, dtype=torch.int64)
    indices = torch.empty(0, dtype=torch.int64)
    rows = torch.tensor([0, 2, 4], dtype=torch.int64, device=dev)
    cols = torch.tensor([1, 3, 5], dtype=torch.int64, device=dev)
    got = op(indptr.to(dev), indices.to(dev), rows, cols)
    _check(got, torch.full((3,), -1, dtype=torch.int64))


def test_large_degree_row(op):
    dev = _device()
    degree = 8192
    indptr = torch.tensor([0, degree, degree + 1], dtype=torch.int64)
    indices = torch.cat([torch.arange(degree, dtype=torch.int64),
                         torch.tensor([degree], dtype=torch.int64)])
    data = torch.arange(degree + 1, dtype=torch.int64) * 2
    rows = torch.tensor([0, 0, 0, 1], dtype=torch.int64, device=dev)
    cols = torch.tensor([0, degree - 1, degree + 5, degree], dtype=torch.int64, device=dev)
    got = op(indptr.to(dev), indices.to(dev), rows, cols, data.to(dev))
    want = torch.tensor([0, (degree - 1) * 2, -1, degree * 2], dtype=torch.int64)
    _check(got, want)


def test_many_queries_multi_flush(op):
    """More than 1024 queries per block, so the UB staging buffer flushes several times."""
    dev = _device()
    indptr, indices = _matrix(1024, 14, num_cols=32, max_degree=4)
    data = torch.arange(indices.numel(), dtype=torch.int64) * 3
    generator = torch.Generator().manual_seed(15)
    queries = 131072
    rows = torch.randint(0, 1024, (queries,), generator=generator, dtype=torch.int64)
    cols = torch.randint(0, 32, (queries,), generator=generator, dtype=torch.int64)
    want = reference(indptr, indices, rows, cols, data)
    got = op(indptr.to(dev), indices.to(dev), rows.to(dev), cols.to(dev), data.to(dev))
    _check(got, want)
    again = op(indptr.to(dev), indices.to(dev), rows.to(dev), cols.to(dev), data.to(dev))
    _check(again, want)


def test_out_of_range_rows_are_misses(op):
    dev = _device()
    indptr, indices = _matrix(8, 5)
    rows = torch.tensor([-1, 0, 8, 100, 3], dtype=torch.int64, device=dev)
    cols = torch.zeros(5, dtype=torch.int64, device=dev)
    got = op(indptr.to(dev), indices.to(dev), rows, cols)
    _check(got, reference(indptr, indices, rows.cpu(), cols.cpu()))


@pytest.mark.parametrize("value_dtype", [torch.int8, torch.int32, torch.int64, torch.float16,
                                         torch.float32, torch.float64, torch.uint8,
                                         torch.uint16, torch.uint32, torch.uint64])
def test_data_dtype(op, value_dtype):
    dev = _device()
    indptr, indices = _matrix(24, 6)
    indices_np = indices.to(dev)
    generator = torch.Generator().manual_seed(7)
    if value_dtype.is_floating_point:
        data = torch.randn(indices.numel(), generator=generator).to(value_dtype)
    elif value_dtype.is_signed:
        data = torch.randint(-50, 50, (indices.numel(),), generator=generator,
                             dtype=torch.int64).to(value_dtype)
    else:
        data = torch.randint(0, 100, (indices.numel(),), generator=generator,
                             dtype=torch.int64).to(value_dtype)
    rows = torch.tensor([0, 3, 7, 23, 5], dtype=torch.int64, device=dev)
    cols = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int64, device=dev)
    got = op(indptr.to(dev), indices_np, rows, cols, data.to(dev))
    _check(got, reference(indptr, indices, rows.cpu(), cols.cpu(), data))


@pytest.mark.parametrize("value_dtype", [torch.uint8, torch.uint16, torch.uint32, torch.uint64])
def test_unsigned_data_default_fill(op, value_dtype):
    dev = _device()
    indptr = torch.tensor([0, 3, 4, 6], dtype=torch.int64)
    indices = torch.tensor([5, 7, 5, 1, 2, 9], dtype=torch.int64)
    data = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int64).to(value_dtype)
    rows = torch.tensor([0, 0, 2, 7], dtype=torch.int64, device=dev)
    cols = torch.tensor([5, 8, 9, 0], dtype=torch.int64, device=dev)
    got = op(indptr.to(dev), indices.to(dev), rows, cols, data.to(dev))
    _check(got, reference(indptr, indices, rows.cpu(), cols.cpu(), data))


def test_rejects_requires_grad_data(op):
    dev = _device()
    indptr, indices = _matrix(8, 16)
    data = torch.arange(indices.numel(), dtype=torch.float32, device=dev).requires_grad_(True)
    rows = torch.tensor([0], dtype=torch.int64, device=dev)
    cols = torch.tensor([0], dtype=torch.int64, device=dev)
    with pytest.raises(RuntimeError, match="autograd is not supported"):
        op(indptr.to(dev), indices.to(dev), rows, cols, data)


def test_custom_fill_value(op):
    dev = _device()
    indptr = torch.tensor([0, 1], dtype=torch.int64)
    indices = torch.tensor([3], dtype=torch.int64)
    rows = torch.tensor([0, 0], dtype=torch.int64, device=dev)
    cols = torch.tensor([3, 4], dtype=torch.int64, device=dev)
    got = op(indptr.to(dev), indices.to(dev), rows, cols, fill_value=42)
    _check(got, torch.tensor([0, 42], dtype=torch.int64))


def test_non_contiguous_inputs(op):
    dev = _device()
    indptr, indices = _matrix(32, 8)
    rows = torch.arange(0, 64, dtype=torch.int64, device=dev)[::2]
    cols = torch.arange(1, 65, dtype=torch.int64, device=dev)[::2]
    if rows.is_contiguous() or cols.is_contiguous():
        raise AssertionError("expected non-contiguous query tensors")
    got = op(indptr.to(dev), indices.to(dev), rows, cols)
    _check(got, reference(indptr, indices, rows.cpu(), cols.cpu()))


def test_non_contiguous_data(op):
    dev = _device()
    indptr = torch.tensor([0, 3, 4, 6], dtype=torch.int64, device=dev)
    indices = torch.tensor([5, 7, 5, 1, 2, 9], dtype=torch.int64, device=dev)
    rows = torch.tensor([0, 0, 2], dtype=torch.int64, device=dev)
    cols = torch.tensor([5, 8, 9], dtype=torch.int64, device=dev)
    data = torch.arange(0, 12, dtype=torch.int64, device=dev)[::2]
    if data.is_contiguous():
        raise AssertionError("expected a non-contiguous data tensor")
    got = op(indptr, indices, rows, cols, data)
    _check(got, torch.tensor([0, -1, 10], dtype=torch.int64))


@pytest.mark.parametrize("indptr,indices", [
    ([1, 3], [0, 1]),
    ([0, 5], [0, 1, 2]),
    ([0, 3, 2, 5], [0, 1, 2, 3, 4]),
])
def test_rejects_bad_csr_metadata(op, indptr, indices):
    dev = _device()
    bounds = torch.tensor(indptr, dtype=torch.int64, device=dev)
    columns = torch.tensor(indices, dtype=torch.int64, device=dev)
    rows = torch.tensor([0], dtype=torch.int64, device=dev)
    cols = torch.tensor([0], dtype=torch.int64, device=dev)
    with pytest.raises(RuntimeError, match="indptr must"):
        op(bounds, columns, rows, cols)


def test_rejects_length_mismatch(op):
    dev = _device()
    indptr, indices = _matrix(8, 9)
    rows = torch.tensor([0, 1], dtype=torch.int64, device=dev)
    cols = torch.tensor([0, 1, 2], dtype=torch.int64, device=dev)
    with pytest.raises(RuntimeError, match="same length"):
        op(indptr.to(dev), indices.to(dev), rows, cols)


def test_rejects_mixed_dtype(op):
    dev = _device()
    indptr, indices = _matrix(8, 10)
    rows = torch.tensor([0], dtype=torch.int32, device=dev)
    cols = torch.tensor([0], dtype=torch.int32, device=dev)
    with pytest.raises(RuntimeError, match="int32/int64 dtype"):
        op(indptr.to(dev), indices.to(dev), rows, cols)


def test_rejects_cpu_input(op):
    indptr, indices = _matrix(8, 11)
    rows = torch.tensor([0], dtype=torch.int64)
    cols = torch.tensor([0], dtype=torch.int64)
    with pytest.raises(RuntimeError, match="NPU"):
        op(indptr, indices, rows, cols)


def test_rejects_bad_data_length(op):
    dev = _device()
    indptr, indices = _matrix(8, 12)
    rows = torch.tensor([0], dtype=torch.int64, device=dev)
    cols = torch.tensor([0], dtype=torch.int64, device=dev)
    data = torch.zeros(1, dtype=torch.int64, device=dev)
    with pytest.raises(RuntimeError, match="one value per stored entry"):
        op(indptr.to(dev), indices.to(dev), rows, cols, data)


def test_rejects_cpu_data(op):
    dev = _device()
    indptr, indices = _matrix(8, 13)
    rows = torch.tensor([0], dtype=torch.int64, device=dev)
    cols = torch.tensor([0], dtype=torch.int64, device=dev)
    data = torch.zeros(indices.numel(), dtype=torch.int64)
    with pytest.raises(RuntimeError, match="same NPU device"):
        op(indptr.to(dev), indices.to(dev), rows, cols, data)

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Functional tests of ``csr_to_coo`` on the arch35 build (950, dav-3510)."""

import os
import runpy
from pathlib import Path

import pytest
import torch

_GOLDEN = runpy.run_path(Path(__file__).with_name("golden.py"))
reference = _GOLDEN["csr_to_coo_reference"]


def _device() -> torch.device:
    return torch.device(f"npu:{int(os.environ.get('NPU_DEVICE_ID', '0'))}")


@pytest.fixture(autouse=True)
def _drain_device():
    yield
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.synchronize()


@pytest.fixture(scope="module")
def op(npu_api):
    return npu_api.csr_to_coo


def _check_tensor(got, want, name):
    if got.dtype != want.dtype:
        raise AssertionError(f"{name}: dtype {got.dtype} != {want.dtype}")
    if tuple(got.shape) != tuple(want.shape):
        raise AssertionError(f"{name}: shape {tuple(got.shape)} != {tuple(want.shape)}")
    if not torch.equal(got.cpu(), want):
        raise AssertionError(
            f"{name}: got {got.cpu().tolist()} != {want.tolist()}")


def _cpu_inputs(indptr, indices, data, dtype):
    pointer = torch.tensor(indptr, dtype=dtype)
    columns = torch.tensor(indices, dtype=dtype)
    values = None if data is None else torch.tensor(data, dtype=dtype)
    return pointer, columns, values


def _run(op, pointer, columns, values, data_as_order):
    dev = _device()
    npu_pointer = pointer.to(dev)
    npu_columns = columns.to(dev)
    npu_values = None if values is None else values.to(dev)
    row, col, out_data = op(npu_pointer, npu_columns, npu_values, data_as_order)
    return row.cpu(), col.cpu(), None if out_data is None else out_data.cpu()


def _check_against_reference(op, indptr, indices, data, data_as_order, dtype):
    pointer, columns, values = _cpu_inputs(indptr, indices, data, dtype)
    want_row, want_col, want_data = reference(
        pointer, columns, values, data_as_order)
    got_row, got_col, got_data = _run(
        op, pointer, columns, values, data_as_order)
    _check_tensor(got_row, want_row, "row")
    _check_tensor(got_col, want_col, "col")
    if want_data is None:
        if got_data is not None:
            raise AssertionError("data: expected None")
    elif got_data is None:
        raise AssertionError("data: got None")
    else:
        _check_tensor(got_data, want_data, "data")


_CASES = [
    pytest.param([0, 1, 3], [2, 0, 1], id="two_rows"),
    pytest.param([0, 0, 0], [], id="empty_graph"),
    pytest.param([0, 4], [2, 0, 2, 2], id="single_row_duplicates"),
    pytest.param([0, 1, 1, 4, 9], [3, 0, 2, 0, 1, 3, 3, 2, 0],
                 id="unsorted_empty_row"),
    pytest.param([0, 0, 0, 0], [], id="many_empty_rows"),
    pytest.param([0, 2, 2, 2, 5], [5, 1, 4, 4, 4], id="trailing_empty_rows"),
]


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("indptr,indices", _CASES)
def test_plain_matches_reference(op, dtype, indptr, indices):
    _check_against_reference(op, indptr, indices, None, False, dtype)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_plain_with_data_matches_reference(op, dtype):
    indptr = [0, 2, 3, 6]
    indices = [4, 1, 0, 3, 2, 2]
    data = [10, 11, 12, 13, 14, 15]
    _check_against_reference(op, indptr, indices, data, False, dtype)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_data_as_order_matches_reference(op, dtype):
    indptr = [0, 2, 3, 6]
    indices = [4, 1, 0, 3, 2, 2]
    order = [3, 0, 5, 1, 4, 2]
    _check_against_reference(op, indptr, indices, order, True, dtype)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_data_as_order_without_data_falls_back_to_plain(op, dtype):
    indptr = [0, 2, 2, 5]
    indices = [1, 0, 4, 4, 2]
    _check_against_reference(op, indptr, indices, None, True, dtype)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_empty_graph_data_as_order(op, dtype):
    _check_against_reference(op, [0, 0, 0], [], [], True, dtype)


def test_plain_returns_column_and_data_views(op):
    dev = _device()
    pointer = torch.tensor([0, 2, 3, 6], dtype=torch.int64, device=dev)
    columns = torch.tensor([4, 1, 0, 3, 2, 2], dtype=torch.int64, device=dev)
    values = torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.int64, device=dev)
    row, col, out_data = op(pointer, columns, values, False)
    if col.data_ptr() != columns.data_ptr():
        raise AssertionError("plain csr_to_coo must return the input columns")
    if out_data is None or out_data.data_ptr() != values.data_ptr():
        raise AssertionError("plain csr_to_coo must return the input data")


def test_plain_without_data_returns_none(op):
    dev = _device()
    pointer = torch.tensor([0, 2], dtype=torch.int64, device=dev)
    columns = torch.tensor([1, 0], dtype=torch.int64, device=dev)
    _, _, out_data = op(pointer, columns)
    if out_data is not None:
        raise AssertionError("plain csr_to_coo without data must return None")


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_non_contiguous_inputs(op, dtype):
    dev = _device()
    pointer_base = torch.tensor([0, -1, 2, -1, 4, -1], dtype=dtype, device=dev)
    columns_base = torch.tensor([3, -1, 1, -1, 0, -1, 2, -1], dtype=dtype, device=dev)
    values_base = torch.tensor([2, -1, 0, -1, 3, -1, 1, -1], dtype=dtype, device=dev)
    pointer = pointer_base[::2]
    columns = columns_base[::2]
    values = values_base[::2]
    if pointer.is_contiguous() or columns.is_contiguous() or values.is_contiguous():
        raise AssertionError("expected non-contiguous inputs")

    want_plain = reference(
        torch.tensor([0, 2, 4], dtype=dtype),
        torch.tensor([3, 1, 0, 2], dtype=dtype))
    row, col, out_data = op(pointer, columns, values, False)
    _check_tensor(row.cpu(), want_plain[0], "row")
    _check_tensor(col.cpu(), want_plain[1], "col")
    _check_tensor(out_data.cpu(), values.cpu(), "data")

    want_order = reference(
        torch.tensor([0, 2, 4], dtype=dtype),
        torch.tensor([3, 1, 0, 2], dtype=dtype),
        torch.tensor([2, 0, 3, 1], dtype=dtype),
        True)
    row, col, out_data = op(pointer, columns, values, True)
    _check_tensor(row.cpu(), want_order[0], "reordered row")
    _check_tensor(col.cpu(), want_order[1], "reordered col")
    if out_data is not None:
        raise AssertionError("data-as-order must not return data")


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_hot_row_uses_edge_major_path(op, dtype):
    nnz = 6000
    pointer = torch.tensor([0, nnz, nnz], dtype=dtype)
    columns = torch.arange(nnz, dtype=torch.int64) % 128
    columns = columns.to(dtype)
    order = torch.arange(nnz - 1, -1, -1, dtype=torch.int64).to(dtype)
    _check_against_reference(
        op, [0, nnz, nnz], columns.tolist(), order.tolist(), True, dtype)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_row_major_path_with_many_rows(op, dtype):
    num_rows = 8192
    pointer = list(range(num_rows + 1))
    indices = [i % 97 for i in range(num_rows)]
    _check_against_reference(op, pointer, indices, None, False, dtype)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("data_as_order", [False, True])
@pytest.mark.parametrize("num_rows,avg_degree,seed",
                         [(64, 3, 0), (1000, 8, 1), (37, 5, 2)])
def test_random_graph(op, dtype, data_as_order, num_rows, avg_degree, seed):
    generator = torch.Generator().manual_seed(seed)
    degrees = torch.randint(0, 2 * avg_degree + 1, (num_rows,),
                            generator=generator, dtype=torch.int64)
    pointer = torch.cat([torch.zeros(1, dtype=torch.int64), degrees.cumsum(0)])
    nnz = int(pointer[-1])
    columns = torch.randint(0, 1024, (nnz,), generator=generator,
                            dtype=torch.int64).to(dtype)
    order = torch.randperm(nnz, generator=generator, dtype=torch.int64).to(dtype)
    _check_against_reference(
        op, pointer.tolist(), columns.tolist(), order.tolist(), data_as_order,
        dtype)


@pytest.mark.parametrize("bad_order,message", [
    ([0, 0, 2, 3, 1, 4], "permutation"),
    ([0, 1, 2, 3, 4, 6], "permutation"),
    ([0, 1, 2, 3, 4, -1], "permutation"),
])
def test_data_as_order_rejects_invalid_permutation(op, bad_order, message):
    dev = _device()
    pointer = torch.tensor([0, 2, 3, 6], dtype=torch.int64, device=dev)
    columns = torch.tensor([4, 1, 0, 3, 2, 2], dtype=torch.int64, device=dev)
    values = torch.tensor(bad_order, dtype=torch.int64, device=dev)
    with pytest.raises(RuntimeError, match=message):
        op(pointer, columns, values, True)


@pytest.mark.parametrize("bad_pointer,message", [
    ([1, 2, 3], "start at 0"),
    ([0, 1, 2], "end at indices.numel"),
    ([0, 2, 1, 3], "non-decreasing"),
])
def test_rejects_malformed_indptr(op, bad_pointer, message):
    dev = _device()
    pointer = torch.tensor(bad_pointer, dtype=torch.int64, device=dev)
    columns = torch.tensor([0, 1, 2], dtype=torch.int64, device=dev)
    with pytest.raises(RuntimeError, match=message):
        op(pointer, columns)


def test_rejects_non_tensor(op):
    with pytest.raises(TypeError, match="torch.Tensor"):
        op([0, 1], torch.tensor([0], device=_device()))


def test_rejects_rank(op):
    dev = _device()
    pointer = torch.tensor([[0, 1]], dtype=torch.int64, device=dev)
    columns = torch.tensor([0], dtype=torch.int64, device=dev)
    with pytest.raises(ValueError, match="1-D"):
        op(pointer, columns)


def test_rejects_float_dtype(op):
    dev = _device()
    pointer = torch.tensor([0, 1], dtype=torch.float32, device=dev)
    columns = torch.tensor([0], dtype=torch.int64, device=dev)
    with pytest.raises(TypeError, match="int32 or int64"):
        op(pointer, columns)


def test_rejects_mixed_index_dtype(op):
    dev = _device()
    pointer = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    columns = torch.tensor([0], dtype=torch.int64, device=dev)
    with pytest.raises(TypeError, match="dtype must match"):
        op(pointer, columns)


def test_rejects_device_mismatch(op):
    dev = _device()
    pointer = torch.tensor([0, 1], dtype=torch.int64, device=dev)
    columns = torch.tensor([0], dtype=torch.int64)
    with pytest.raises(ValueError, match="same device"):
        op(pointer, columns)


def test_rejects_cpu_tensors(op):
    pointer = torch.tensor([0, 1], dtype=torch.int64)
    columns = torch.tensor([0], dtype=torch.int64)
    with pytest.raises(RuntimeError, match="Ascend NPU"):
        op(pointer, columns)


def test_rejects_empty_indptr(op):
    dev = _device()
    pointer = torch.empty(0, dtype=torch.int64, device=dev)
    columns = torch.empty(0, dtype=torch.int64, device=dev)
    with pytest.raises(ValueError, match="at least one boundary"):
        op(pointer, columns)


def test_rejects_non_bool_data_as_order(op):
    dev = _device()
    pointer = torch.tensor([0, 1], dtype=torch.int64, device=dev)
    columns = torch.tensor([0], dtype=torch.int64, device=dev)
    with pytest.raises(TypeError, match="data_as_order must be a bool"):
        op(pointer, columns, None, 1)


def test_rejects_data_length_mismatch(op):
    dev = _device()
    pointer = torch.tensor([0, 2], dtype=torch.int64, device=dev)
    columns = torch.tensor([0, 1], dtype=torch.int64, device=dev)
    values = torch.tensor([0], dtype=torch.int64, device=dev)
    with pytest.raises(ValueError, match="one value per stored entry"):
        op(pointer, columns, values)


def test_rejects_data_dtype_mismatch(op):
    dev = _device()
    pointer = torch.tensor([0, 2], dtype=torch.int64, device=dev)
    columns = torch.tensor([0, 1], dtype=torch.int64, device=dev)
    values = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    with pytest.raises(TypeError, match="data dtype must match"):
        op(pointer, columns, values)


def test_rejects_data_device_mismatch(op):
    dev = _device()
    pointer = torch.tensor([0, 2], dtype=torch.int64, device=dev)
    columns = torch.tensor([0, 1], dtype=torch.int64, device=dev)
    values = torch.tensor([0, 1], dtype=torch.int64)
    with pytest.raises(ValueError, match="same device"):
        op(pointer, columns, values)

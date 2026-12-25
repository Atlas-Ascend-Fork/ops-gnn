# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""A2/A3 functional contracts for the torch_sparse diagonal frontend and PyG layers."""

import os
from pathlib import Path
import runpy

import pytest
import torch
import torch_npu

import ops_gnn as utils
from ops_gnn.torch_sparse_utils import _diagonal_entries, _ind2ptr_npu, _ptr2ind_npu

_REFERENCE = runpy.run_path(Path(__file__).with_name("golden.py"))


@pytest.fixture(scope="module", name="device")
def _device():
    index = int(os.environ.get("NPU_DEVICE_ID", "0"))
    torch_npu.npu.set_device(index)
    return torch.device("npu", index)


def _require_equal(actual, expected):
    if not torch.equal(actual, expected):
        raise AssertionError("tensor values differ from the CPU reference")


def _source(weighted, rows=7, cols=9):
    row = torch.tensor([6, 0, 2, 2, 0, 5])
    col = torch.tensor([8, 1, 4, 4, 1, 3])
    value = torch.arange(6, dtype=torch.float32) if weighted else None
    return row, col, value, (rows, cols)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("offset", [-1, 0, 2])
def test_public_set_diag_matches_torch_sparse_cpu(weighted, offset, device):
    torch_sparse = pytest.importorskip("torch_sparse")
    row, col, value, sizes = _source(weighted)
    source = torch_sparse.SparseTensor(row=row, col=col, value=value,
                                       sparse_sizes=sizes)
    rows, cols = sizes
    diagonal = min(rows, cols - offset) if offset >= 0 else min(rows + offset, cols)
    values = (torch.arange(diagonal, dtype=torch.float32) + 2.5
              if weighted else None)
    expected = torch_sparse.set_diag(source, values=values, k=offset)
    actual = torch_sparse.set_diag(
        source.to(device),
        values=None if values is None else values.to(device),
        k=offset,
    )
    for layout in ("coo", "csr"):
        for result, reference in zip(getattr(actual, layout)(),
                                     getattr(expected, layout)()):
            actual_cpu = None if result is None else result.cpu()
            torch.testing.assert_close(actual_cpu, reference, rtol=0, atol=0)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("offset", [-1, 0, 2])
def test_public_fill_diag_matches_torch_sparse_cpu(weighted, offset, device):
    torch_sparse = pytest.importorskip("torch_sparse")
    row, col, value, sizes = _source(weighted)
    source = torch_sparse.SparseTensor(row=row, col=col, value=value,
                                       sparse_sizes=sizes)
    expected = torch_sparse.fill_diag(source, 7.5, k=offset)
    actual = torch_sparse.fill_diag(source.to(device), 7.5, k=offset)
    for layout in ("coo", "csr"):
        for result, reference in zip(getattr(actual, layout)(),
                                     getattr(expected, layout)()):
            actual_cpu = None if result is None else result.cpu()
            torch.testing.assert_close(actual_cpu, reference, rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(0, 0), (0, 7), (7, 0), (3, 7), (7, 3)])
@pytest.mark.parametrize("offset", [-4, 0, 4])
def test_public_mask_keyword_arguments(shape, offset, device):
    rows, columns = shape
    count = min(rows, columns)
    row = torch.arange(count, dtype=torch.int64)
    col = torch.arange(count, dtype=torch.int64)
    expected = _REFERENCE["non_diag_mask_reference"](
        row, col, rows, columns, offset)
    actual = utils.non_diag_mask(
        row=row.to(device), col=col.to(device), M=rows, N=columns, k=offset
    )
    if actual.dtype != torch.bool or actual.device != device:
        raise AssertionError("mask dtype or device mismatch")
    _require_equal(actual.cpu(), expected)


@pytest.mark.parametrize(
    "counts", [[], [0], [0, 0, 0], [0, 2, 0, 1, 0], [1, 1, 1, 1]]
)
def test_csr_conversion_roundtrip_with_empty_rows(counts, device):
    counts_tensor = torch.tensor(counts, dtype=torch.int64)
    index = torch.arange(len(counts)).repeat_interleave(counts_tensor)
    expected = torch.cat((torch.zeros(1, dtype=torch.int64),
                          counts_tensor.cumsum(0)))
    pointer = _ind2ptr_npu(index.to(device), len(counts))
    actual = _ptr2ind_npu(pointer, len(index))
    _require_equal(pointer.cpu(), expected)
    _require_equal(actual.cpu(), index)
    if pointer.device != device or actual.device != device:
        raise AssertionError("CSR conversion moved off the NPU")


@pytest.mark.parametrize("shape", [(0, 0), (0, 7), (7, 0), (3, 7), (7, 3)])
@pytest.mark.parametrize("offset", [-4, 0, 4])
def test_empty_coo_diagonal_insertion(shape, offset, device):
    row = torch.empty(0, dtype=torch.int64)
    col = torch.empty(0, dtype=torch.int64)
    value = torch.empty((0, 2), dtype=torch.float32)
    entries = row, col, value, shape
    supplied = torch.tensor([2.0, 5.0])
    expected = _REFERENCE["diagonal_entries_reference"](
        entries, supplied, offset)
    actual = _diagonal_entries(
        (row.to(device), col.to(device), value.to(device), shape),
        supplied.to(device), offset,
    )
    for result, reference in zip(actual, expected):
        if result.device != device:
            raise AssertionError("diagonal output moved off the NPU")
        _require_equal(result.cpu(), reference)


def test_sparse_tensor_set_diag_method(device):
    torch_sparse = pytest.importorskip("torch_sparse")
    row, col, value, sizes = _source(True)
    values = torch.arange(7, dtype=torch.float32) + 1.5
    source = torch_sparse.SparseTensor(row=row, col=col, value=value,
                                       sparse_sizes=sizes)
    expected = source.set_diag(values, 0)
    actual = source.to(device).set_diag(values.to(device), 0)
    for layout in ("coo", "csr"):
        for result, reference in zip(getattr(actual, layout)(),
                                     getattr(expected, layout)()):
            actual_cpu = None if result is None else result.cpu()
            torch.testing.assert_close(actual_cpu, reference, rtol=0, atol=0)


def test_non_diag_mask_op_dispatches_on_npu(device):
    pytest.importorskip("torch_sparse")
    row = torch.tensor([0, 1, 2, 0], dtype=torch.int64)
    col = torch.tensor([1, 2, 0, 0], dtype=torch.int64)
    expected = _REFERENCE["non_diag_mask_reference"](row, col, 3, 3, 0)
    actual = torch.ops.torch_sparse.non_diag_mask(
        row.to(device), col.to(device), 3, 3, 0)
    _require_equal(actual.cpu(), expected)


def _sum_source(weighted=True, rows=7, cols=9):
    row = torch.tensor([6, 0, 2, 2, 0, 5])
    col = torch.tensor([8, 1, 4, 4, 1, 3])
    value = torch.arange(6, dtype=torch.float32) if weighted else None
    return row, col, value, (rows, cols)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("dim", [None, 0, 1, -1])
def test_public_sum_matches_torch_sparse_cpu(weighted, dim, device):
    torch_sparse = pytest.importorskip("torch_sparse")
    row, col, value, sizes = _sum_source(weighted)
    source = torch_sparse.SparseTensor(row=row, col=col, value=value,
                                       sparse_sizes=sizes)
    expected = torch_sparse.sum(source, dim=dim)
    actual = torch_sparse.sum(source.to(device), dim=dim)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("dim", [0, 1])
def test_sparse_tensor_sum_method(dim, device):
    torch_sparse = pytest.importorskip("torch_sparse")
    row, col, value, sizes = _sum_source(True)
    source = torch_sparse.SparseTensor(row=row, col=col, value=value,
                                       sparse_sizes=sizes)
    expected = source.sum(dim=dim)
    actual = source.to(device).sum(dim=dim)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


def _check_sum_backward(source_fn, dim, device, seed):
    torch_sparse = pytest.importorskip("torch_sparse")
    row, col, _, sizes = source_fn(True)
    value = torch.randn(6, generator=torch.Generator().manual_seed(seed))
    value_cpu = value.clone().requires_grad_(True)
    value_npu = value.clone().to(device).requires_grad_(True)
    source_cpu = torch_sparse.SparseTensor(row=row, col=col, value=value_cpu,
                                           sparse_sizes=sizes)
    source_npu = torch_sparse.SparseTensor(
        row=row.to(device), col=col.to(device), value=value_npu,
        sparse_sizes=sizes)
    out_cpu = torch_sparse.sum(source_cpu, dim=dim)
    out_cpu.sum().backward()
    out_npu = torch_sparse.sum(source_npu, dim=dim)
    out_npu.sum().backward()
    torch.testing.assert_close(out_npu.cpu(), out_cpu, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(value_npu.grad.cpu(), value_cpu.grad,
                               rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("dim", [0, 1])
def test_public_sum_backward_matches_cpu(dim, device):
    _check_sum_backward(_sum_source, dim, device, 3)


@pytest.mark.parametrize("dim", [0, 1])
def test_public_sum_feature_values(dim, device):
    torch_sparse = pytest.importorskip("torch_sparse")
    row, col, _, sizes = _sum_source(True)
    value = torch.randn(6, 2, generator=torch.Generator().manual_seed(5))
    source_cpu = torch_sparse.SparseTensor(row=row, col=col, value=value,
                                           sparse_sizes=sizes)
    source_npu = torch_sparse.SparseTensor(
        row=row.to(device), col=col.to(device), value=value.to(device),
        sparse_sizes=sizes)
    expected = torch_sparse.sum(source_cpu, dim=dim)
    actual = torch_sparse.sum(source_npu, dim=dim)
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("dim", [None, 0, 1])
def test_public_sum_empty_graph(dim, device):
    torch_sparse = pytest.importorskip("torch_sparse")
    row = torch.empty(0, dtype=torch.int64)
    col = torch.empty(0, dtype=torch.int64)
    value = torch.empty(0, dtype=torch.float32)
    source = torch_sparse.SparseTensor(row=row, col=col, value=value,
                                       sparse_sizes=(0, 0))
    expected = torch_sparse.sum(source, dim=dim)
    actual = torch_sparse.sum(source.to(device), dim=dim)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)


def test_public_sum_reduction_alias(device):
    torch_sparse = pytest.importorskip("torch_sparse")
    row, col, value, sizes = _sum_source(True)
    source = torch_sparse.SparseTensor(row=row, col=col, value=value,
                                       sparse_sizes=sizes)
    expected = torch_sparse.sum(source, dim=1)
    actual = torch_sparse.reduce.reduction(source.to(device), 1, reduce="sum")
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


def _sum_duplicate_source(weighted=True):
    row = torch.tensor([0, 0, 0, 1, 2, 2])
    col = torch.tensor([1, 1, 1, 3, 0, 0])
    value = (torch.tensor([0.5, -1.5, 2.0, 3.0, -0.25, 4.0])
             if weighted else None)
    return row, col, value, (4, 5)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("dim", [None, 0, 1, -1])
def test_public_sum_duplicate_indices_matches_cpu(weighted, dim, device):
    torch_sparse = pytest.importorskip("torch_sparse")
    row, col, value, sizes = _sum_duplicate_source(weighted)
    source = torch_sparse.SparseTensor(row=row, col=col, value=value,
                                       sparse_sizes=sizes)
    expected = torch_sparse.sum(source, dim=dim)
    actual = torch_sparse.sum(source.to(device), dim=dim)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("dim", [0, 1])
def test_public_sum_duplicate_indices_backward(dim, device):
    _check_sum_backward(_sum_duplicate_source, dim, device, 7)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("shape", [(0, 0), (0, 4), (4, 0), (3, 4)])
@pytest.mark.parametrize("dim", [None, 0, 1])
def test_public_sum_empty_shapes_matches_cpu(weighted, shape, dim, device):
    torch_sparse = pytest.importorskip("torch_sparse")
    row = torch.empty(0, dtype=torch.int64)
    col = torch.empty(0, dtype=torch.int64)
    value = torch.empty(0, dtype=torch.float32) if weighted else None
    source = torch_sparse.SparseTensor(row=row, col=col, value=value,
                                       sparse_sizes=shape)
    expected = torch_sparse.sum(source, dim=dim)
    actual = torch_sparse.sum(source.to(device), dim=dim)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)

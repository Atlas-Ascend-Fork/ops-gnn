# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""A2/A3 functional contracts for the torch_sparse.mul NPU frontend."""

import importlib
import os

import pytest
import torch
import torch_npu


@pytest.fixture(scope="module", name="device")
def _device():
    index = int(os.environ.get("NPU_DEVICE_ID", "0"))
    torch_npu.npu.set_device(index)
    return torch.device("npu", index)


def _mul_source(weighted=True, rows=4, cols=5, dtype=torch.float32):
    row = torch.tensor([0, 0, 1, 2, 2, 3])
    col = torch.tensor([1, 4, 3, 0, 2, 2])
    value = (torch.tensor([0.5, 1.5, -2.0, 3.0, -0.25, 4.0]).to(dtype)
             if weighted else None)
    return row, col, value, (rows, cols)


def _mul_tolerance(dtype):
    if dtype == torch.float32:
        return {"rtol": 0, "atol": 0}
    if dtype == torch.float16:
        return {"rtol": 1e-3, "atol": 1e-3}
    return {"rtol": 2e-2, "atol": 2e-2}


def _check_sparse_layout(actual, expected, layout, rtol, atol):
    for result, reference in zip(getattr(actual, layout)(),
                                 getattr(expected, layout)()):
        actual_cpu = None if result is None else result.cpu()
        if actual_cpu is None or reference is None:
            if actual_cpu is not reference:
                raise AssertionError(f"{layout} None mismatch")
            continue
        torch.testing.assert_close(actual_cpu, reference,
                                   rtol=rtol, atol=atol)


def _check_sparse_layouts(actual, expected, rtol=0, atol=0):
    if actual.sparse_sizes() != expected.sparse_sizes():
        raise AssertionError("sparse sizes differ from the CPU reference")
    for layout in ("coo", "csr"):
        _check_sparse_layout(actual, expected, layout, rtol, atol)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("axis", ["row", "col"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16,
                                   torch.bfloat16])
def test_public_mul_matches_torch_sparse_cpu(weighted, axis, dtype, device):
    torch_sparse = pytest.importorskip("torch_sparse")
    row, col, value, sizes = _mul_source(weighted, dtype=dtype)
    rows, cols = sizes
    if axis == "row":
        scale = (torch.arange(rows, dtype=torch.float32).to(dtype) + 0.5
                 ).view(rows, 1)
        factor = scale.squeeze(1)[row]
    else:
        scale = (torch.arange(cols, dtype=torch.float32).to(dtype) + 0.5
                 ).view(1, cols)
        factor = scale.squeeze(0)[col]
    source = torch_sparse.SparseTensor(row=row, col=col, value=value,
                                       sparse_sizes=sizes)
    if dtype == torch.float32:
        expected = torch_sparse.mul(source, scale)
    else:
        expected_value = factor if value is None else value * factor.to(dtype)
        expected = torch_sparse.SparseTensor(
            row=row, col=col, value=expected_value, sparse_sizes=sizes)
    actual = torch_sparse.mul(source.to(device), scale.to(device))
    _check_sparse_layouts(actual, expected, **_mul_tolerance(dtype))


@pytest.mark.parametrize("axis", ["row", "col"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16,
                                   torch.bfloat16])
def test_public_mul_backward_matches_reference(axis, dtype, device):
    torch_sparse = pytest.importorskip("torch_sparse")
    row, col, _, sizes = _mul_source(True, dtype=dtype)
    rows, cols = sizes
    value_cpu = torch.tensor([0.5, 1.5, -2.0, 3.0, -0.25, 4.0],
                             dtype=dtype, requires_grad=True)
    if axis == "row":
        scale_cpu = (torch.arange(rows, dtype=torch.float32).to(dtype) + 0.5
                     ).view(rows, 1).requires_grad_(True)
        expanded = scale_cpu.squeeze(1)[row]
    else:
        scale_cpu = (torch.arange(cols, dtype=torch.float32).to(dtype) + 0.5
                     ).view(1, cols).requires_grad_(True)
        expanded = scale_cpu.squeeze(0)[col]
    expected_value = value_cpu * expanded
    expected_value.sum().backward()

    value_npu = value_cpu.detach().clone().to(device).requires_grad_(True)
    scale_npu = scale_cpu.detach().clone().to(device).requires_grad_(True)
    source_npu = torch_sparse.SparseTensor(
        row=row.to(device), col=col.to(device), value=value_npu,
        sparse_sizes=sizes)
    actual = torch_sparse.mul(source_npu, scale_npu)
    actual_value = actual.coo()[2]
    tolerance = _mul_tolerance(dtype)
    torch.testing.assert_close(actual_value.cpu(), expected_value.detach(),
                               **tolerance)
    actual_value.sum().backward()
    torch.testing.assert_close(value_npu.grad.cpu(), value_cpu.grad,
                               **tolerance)
    torch.testing.assert_close(scale_npu.grad.cpu(), scale_cpu.grad,
                               **tolerance)


@pytest.mark.parametrize("axis", ["row", "col"])
def test_public_mul_unweighted_autograd(axis, device):
    torch_sparse = pytest.importorskip("torch_sparse")
    row, col, _, sizes = _mul_source(False)
    rows, cols = sizes
    if axis == "row":
        base = (torch.arange(rows, dtype=torch.float32) + 0.5).view(rows, 1)
    else:
        base = (torch.arange(cols, dtype=torch.float32) + 0.5).view(1, cols)
    scale_cpu = base.clone().requires_grad_(True)
    scale_npu = base.clone().to(device).requires_grad_(True)
    source = torch_sparse.SparseTensor(
        row=row.to(device), col=col.to(device), value=None, sparse_sizes=sizes)
    result = torch_sparse.mul(source, scale_npu)
    actual_value = result.coo()[2]
    if actual_value is None or not actual_value.requires_grad:
        raise AssertionError("unweighted scaling must propagate autograd")
    expanded = (scale_cpu.squeeze(1)[row] if axis == "row"
                else scale_cpu.squeeze(0)[col])
    expanded.sum().backward()
    actual_value.sum().backward()
    torch.testing.assert_close(actual_value.detach().cpu(),
                               expanded.detach(), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(scale_npu.grad.cpu(), scale_cpu.grad,
                               rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("axis", ["row", "col"])
@pytest.mark.parametrize("entry", ["function", "method"])
def test_public_mul_inplace_matches_torch_sparse_cpu(weighted, axis, entry,
                                                     device):
    torch_sparse = pytest.importorskip("torch_sparse")
    row, col, value, sizes = _mul_source(weighted)
    rows, cols = sizes

    def scale_for(offset):
        if axis == "row":
            return (torch.arange(rows, dtype=torch.float32) + offset
                    ).view(rows, 1)
        return (torch.arange(cols, dtype=torch.float32) + offset
                ).view(1, cols)

    source_cpu = torch_sparse.SparseTensor(
        row=row, col=col,
        value=None if value is None else value.clone(), sparse_sizes=sizes)
    source_npu = torch_sparse.SparseTensor(
        row=row.to(device), col=col.to(device),
        value=None if value is None else value.to(device),
        sparse_sizes=sizes)
    for offset in (0.5, 2.0):
        scale_cpu = scale_for(offset)
        scale_npu = scale_cpu.to(device)
        if entry == "function":
            expected = torch_sparse.mul_(source_cpu, scale_cpu)
            actual = torch_sparse.mul_(source_npu, scale_npu)
        else:
            expected = source_cpu.mul_(scale_cpu)
            actual = source_npu.mul_(scale_npu)
        if actual is not source_npu:
            raise AssertionError("mul_ must return the source SparseTensor")
        _check_sparse_layouts(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("axis", ["row", "col"])
def test_public_mul_feature_scaling_matches_torch_sparse_cpu(
        weighted, axis, device):
    torch_sparse = pytest.importorskip("torch_sparse")
    row, col, _, sizes = _mul_source(True)
    rows, cols = sizes
    features = 3
    nnz = row.numel()
    value = (torch.arange(nnz * features, dtype=torch.float32).reshape(
        nnz, features) / 4 if weighted else None)
    if axis == "row":
        scale = (torch.arange(rows * features, dtype=torch.float32).reshape(
            rows, 1, features) / 8 + 0.5)
    else:
        scale = (torch.arange(cols * features, dtype=torch.float32).reshape(
            1, cols, features) / 8 + 0.5)
    source = torch_sparse.SparseTensor(row=row, col=col, value=value,
                                       sparse_sizes=sizes)
    expected = torch_sparse.mul(source, scale)
    actual = torch_sparse.mul(source.to(device), scale.to(device))
    _check_sparse_layouts(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("axis", ["row", "col"])
def test_public_mul_broadcasts_scale_over_features(axis, device):
    torch_sparse = pytest.importorskip("torch_sparse")
    row, col, _, sizes = _mul_source(True)
    rows, cols = sizes
    features = 3
    nnz = row.numel()
    value = torch.arange(nnz * features, dtype=torch.float32).reshape(
        nnz, features) / 4
    if axis == "row":
        scale = (torch.arange(rows, dtype=torch.float32) + 0.5).view(rows, 1)
        factor = scale.squeeze(1)[row].view(nnz, 1)
    else:
        scale = (torch.arange(cols, dtype=torch.float32) + 0.5).view(1, cols)
        factor = scale.squeeze(0)[col].view(nnz, 1)
    source = torch_sparse.SparseTensor(row=row, col=col, value=value,
                                       sparse_sizes=sizes)
    expected = torch_sparse.SparseTensor(
        row=row, col=col, value=value * factor, sparse_sizes=sizes)
    actual = torch_sparse.mul(source.to(device), scale.to(device))
    _check_sparse_layouts(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("axis", ["row", "col"])
@pytest.mark.parametrize("shape", [(0, 0), (0, 4), (4, 0)])
def test_public_mul_empty_graph(weighted, axis, shape, device):
    torch_sparse = pytest.importorskip("torch_sparse")
    rows, cols = shape
    row = torch.empty(0, dtype=torch.int64)
    col = torch.empty(0, dtype=torch.int64)
    value = torch.empty(0, dtype=torch.float32) if weighted else None
    source = torch_sparse.SparseTensor(row=row, col=col, value=value,
                                       sparse_sizes=shape)
    if axis == "row":
        scale = torch.empty(rows, 1, dtype=torch.float32)
    else:
        scale = torch.empty(1, cols, dtype=torch.float32)
    actual = torch_sparse.mul(source.to(device), scale.to(device))
    if actual.sparse_sizes() != shape:
        raise AssertionError("empty graph sparse sizes changed")
    if actual.nnz() != 0:
        raise AssertionError("empty graph produced edges")
    rowptr, out_col, out_value = actual.csr()
    if rowptr.numel() != rows + 1 or out_col.numel() != 0:
        raise AssertionError("empty graph CSR metadata mismatch")
    if out_value is None or out_value.numel() != 0:
        raise AssertionError("empty graph value shape mismatch")
    if out_value.dtype != torch.float32 or out_value.device.type != "npu":
        raise AssertionError("empty graph value dtype or device mismatch")


@pytest.mark.parametrize("axis", ["row", "col"])
def test_public_mul_noncontiguous_scale(axis, device):
    torch_sparse = pytest.importorskip("torch_sparse")
    row, col, value, sizes = _mul_source(True)
    rows, cols = sizes
    if axis == "row":
        base = (torch.arange(rows * 3, dtype=torch.float32).reshape(
            rows, 3) / 2 + 0.5)
        scale_cpu = base[:, :1]
        scale_npu = base.to(device).reshape(rows, 3)[:, :1]
        factor = scale_cpu.squeeze(1)[row]
    else:
        base = (torch.arange(cols * 3, dtype=torch.float32).reshape(
            1, cols * 3) / 2 + 0.5)
        scale_cpu = base[:, ::3]
        scale_npu = base.to(device).reshape(1, cols * 3)[:, ::3]
        factor = scale_cpu.squeeze(0)[col]
    if scale_npu.is_contiguous():
        raise AssertionError("test setup must provide a non-contiguous scale")
    source = torch_sparse.SparseTensor(row=row, col=col, value=value,
                                       sparse_sizes=sizes)
    expected = torch_sparse.SparseTensor(
        row=row, col=col, value=value * factor.to(value.dtype),
        sparse_sizes=sizes)
    source_npu = torch_sparse.SparseTensor(
        row=row.to(device), col=col.to(device), value=value.to(device),
        sparse_sizes=sizes)
    actual = torch_sparse.mul(source_npu, scale_npu)
    _check_sparse_layouts(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("axis", ["row", "col"])
def test_sparse_tensor_mul_method(axis, device):
    torch_sparse = pytest.importorskip("torch_sparse")
    row, col, value, sizes = _mul_source(True)
    rows, cols = sizes
    if axis == "row":
        scale = torch.arange(rows, dtype=torch.float32).view(rows, 1) + 1.0
    else:
        scale = torch.arange(cols, dtype=torch.float32).view(1, cols) + 1.0
    source = torch_sparse.SparseTensor(row=row, col=col, value=value,
                                       sparse_sizes=sizes)
    expected = source.mul(scale)
    actual = source.to(device).mul(scale.to(device))
    _check_sparse_layouts(actual, expected, rtol=0, atol=0)


def test_sparse_mul_reload_restores_mul_and_mul_(device):
    torch_sparse = pytest.importorskip("torch_sparse")
    import ops_gnn.torch_sparse_utils as utils_mod
    installed_mul = torch_sparse.mul
    installed_mul_ = torch_sparse.mul_
    torch_sparse.mul = object()
    torch_sparse.mul_ = object()
    importlib.reload(utils_mod)
    mul_mod = importlib.import_module("torch_sparse.mul")
    if torch_sparse.mul is not installed_mul or mul_mod.mul is not installed_mul:
        raise AssertionError("reload did not restore torch_sparse.mul")
    if (torch_sparse.mul_ is not installed_mul_
            or mul_mod.mul_ is not installed_mul_):
        raise AssertionError("reload did not restore torch_sparse.mul_")
    row, col, value, sizes = _mul_source(True)
    rows, cols = sizes
    scale = (torch.arange(rows, dtype=torch.float32) + 1.0).view(rows, 1)
    source_cpu = torch_sparse.SparseTensor(row=row, col=col, value=value,
                                           sparse_sizes=sizes)
    source_npu = torch_sparse.SparseTensor(
        row=row.to(device), col=col.to(device), value=value.to(device),
        sparse_sizes=sizes)
    expected = torch_sparse.mul(source_cpu, scale)
    actual = torch_sparse.mul(source_npu, scale.to(device))
    _check_sparse_layouts(actual, expected, rtol=0, atol=0)
    scale_inplace = (torch.arange(cols, dtype=torch.float32) + 1.0).view(
        1, cols)
    expected_inplace = torch_sparse.mul_(source_cpu, scale_inplace)
    actual_inplace = torch_sparse.mul_(source_npu, scale_inplace.to(device))
    _check_sparse_layouts(actual_inplace, expected_inplace, rtol=0, atol=0)


def test_public_mul_size_mismatch(device):
    torch_sparse = pytest.importorskip("torch_sparse")
    row, col, value, sizes = _mul_source(True)
    source = torch_sparse.SparseTensor(row=row.to(device), col=col.to(device),
                                       value=value.to(device),
                                       sparse_sizes=sizes)
    with pytest.raises(ValueError):
        torch_sparse.mul(source, torch.ones(4, 2, device=device))

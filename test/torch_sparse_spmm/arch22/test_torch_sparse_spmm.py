# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""A2/A3 torch_sparse SpMM frontend forward, backward and PyG contracts."""

import copy
import importlib
import os
from pathlib import Path
import runpy

import pytest
import torch
import torch_npu

import ops_gnn  # noqa: F401  (installs the NPU frontends)
import ops_gnn.torch_sparse_utils as torch_sparse_utils

torch_sparse = pytest.importorskip("torch_sparse")

_REFERENCE = runpy.run_path(str(Path(__file__).with_name("golden.py")))
csr_spmm_reference = _REFERENCE["csr_spmm_reference"]
coo_spmm_reference = _REFERENCE["coo_spmm_reference"]


@pytest.fixture(scope="module", name="device")
def _device():
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    index = int(os.environ.get("NPU_DEVICE_ID", "0"))
    torch_npu.npu.set_device(index)
    return torch.device("npu", index)


def _tolerance(dtype, backward=False):
    if dtype == torch.float16:
        return dict(rtol=2e-2, atol=2e-2) if backward else dict(rtol=5e-3, atol=5e-3)
    return dict(rtol=1e-4, atol=1e-4) if backward else dict(rtol=1e-5, atol=1e-5)


def _csr_case(dtype, weighted, rows=5, cols=4, features=6):
    indptr = torch.tensor([0, 2, 2, 5, 5, 7], dtype=torch.int64)
    col = torch.tensor([3, 0, 2, 2, 1, 0, 3], dtype=torch.int64)
    if not weighted:
        value = None
    elif weighted == "feature":
        value = (torch.arange(7 * features, dtype=torch.float32)
                 .reshape(7, features).remainder(7).sub(3).div(5)).to(dtype)
    else:
        value = torch.tensor([0.5, -0.25, 1.0, -0.75, 0.25, 0.5, -0.5],
                             dtype=dtype)
    mat = (torch.arange(cols * features, dtype=torch.float32)
           .reshape(cols, features).remainder(9).sub(4).div(4)).to(dtype)
    return indptr, col, value, mat, (rows, cols)


def _sparse_tensor(indptr, col, value, sizes, device):
    return torch_sparse.SparseTensor(
        rowptr=indptr.to(device), col=col.to(device),
        value=None if value is None else value.to(device),
        sparse_sizes=sizes, is_sorted=True, trust_data=True)


@pytest.mark.parametrize("weighted", [False, "scalar", "feature"])
@pytest.mark.parametrize("reduce", ["sum", "add", "mean"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_public_csr_forward_matches_reference(weighted, reduce, dtype, device):
    indptr, col, value, mat, sizes = _csr_case(dtype, weighted)
    expected = csr_spmm_reference(indptr, col, value, mat, reduce).to(dtype)
    sparse = _sparse_tensor(indptr, col, value, sizes, device)
    mat_npu = mat.to(device)
    outputs = [
        sparse.matmul(mat_npu, reduce),
        sparse.spmm(mat_npu, reduce),
        sparse @ mat_npu if reduce == "sum" else None,
        torch_sparse.matmul(sparse, mat_npu, reduce),
    ]
    for output in outputs:
        if output is None:
            continue
        if output.device.type != "npu" or output.dtype != dtype:
            raise AssertionError("output must stay on NPU with the dense dtype")
        torch.testing.assert_close(output.cpu(), expected, **_tolerance(dtype))


@pytest.mark.parametrize("weighted", [None, "scalar", "feature"])
@pytest.mark.parametrize("reduce", ["sum", "mean"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_public_csr_backward_matches_reference(weighted, reduce, dtype,
                                               device):
    indptr, col, value, mat, sizes = _csr_case(
        dtype, False if weighted is None else weighted)
    output_shape = (indptr.numel() - 1, mat.size(1))
    loss_weight = torch.linspace(
        -1.0, 1.0, output_shape[0] * output_shape[1]).reshape(output_shape)
    value_ref = None if value is None else value.double().requires_grad_()
    mat_ref = mat.double().requires_grad_()
    expected = csr_spmm_reference(indptr, col, value_ref, mat_ref, reduce)
    (expected * loss_weight.double()).sum().backward()

    value_npu = (None if value is None
                 else value.to(device).requires_grad_())
    mat_npu = mat.to(device).requires_grad_()
    sparse = _sparse_tensor(indptr, col, value_npu, sizes, device)
    result = sparse.matmul(mat_npu, reduce)
    (result.cpu().double() * loss_weight.double()).sum().backward()
    if value_npu is not None:
        torch.testing.assert_close(value_npu.grad.cpu().double(),
                                   value_ref.grad,
                                   **_tolerance(dtype, backward=True))
    torch.testing.assert_close(mat_npu.grad.cpu().double(), mat_ref.grad,
                               **_tolerance(dtype, backward=True))


@pytest.mark.parametrize("weighted", [False, "scalar", "feature"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_coo_spmm_unsorted_forward_and_backward(weighted, dtype, device):
    indptr, col, value, mat, (rows, cols) = _csr_case(dtype, weighted)
    row = torch.repeat_interleave(
        torch.arange(rows, dtype=torch.int64), indptr[1:] - indptr[:-1])
    order = torch.tensor([5, 1, 6, 0, 3, 2, 4])
    row_coo, col_coo = row[order], col[order]
    index = torch.stack((row_coo, col_coo))
    value_coo = None if value is None else value[order]
    expected = coo_spmm_reference(
        row_coo, col_coo, value_coo, mat, rows, "sum").to(dtype)
    weight = torch.linspace(
        -1.0, 1.0, rows * mat.size(1)).reshape(rows, mat.size(1))

    mat_ref = mat.double().requires_grad_()
    value_ref = None if value_coo is None else value_coo.double().requires_grad_()
    reference = coo_spmm_reference(
        row_coo, col_coo, value_ref, mat_ref, rows, "sum")
    (reference * weight.double()).sum().backward()

    mat_npu = mat.to(device).requires_grad_()
    value_npu = (None if value_coo is None
                 else value_coo.to(device).requires_grad_())
    result = torch_sparse.spmm(
        index.to(device), value_npu, rows, cols, mat_npu)
    torch.testing.assert_close(result.cpu(), expected, **_tolerance(dtype))
    (result.cpu().double() * weight.double()).sum().backward()
    torch.testing.assert_close(mat_npu.grad.cpu().double(), mat_ref.grad,
                               **_tolerance(dtype, backward=True))
    if value_npu is not None:
        torch.testing.assert_close(value_npu.grad.cpu().double(),
                                   value_ref.grad,
                                   **_tolerance(dtype, backward=True))


@pytest.mark.parametrize("feature_weights", [False, True])
@pytest.mark.parametrize("reduce", ["sum", "mean"])
def test_registered_ops_forward_and_backward(feature_weights, reduce, device):
    dtype = torch.float32
    indptr, col, value, mat, _ = _csr_case(
        dtype, "feature" if feature_weights else "scalar")
    rows = indptr.numel() - 1
    row = torch.repeat_interleave(
        torch.arange(rows, dtype=torch.int64), indptr[1:] - indptr[:-1])
    perm = col.argsort(stable=True)
    colptr = torch.cat((
        torch.zeros(1, dtype=torch.int64),
        torch.bincount(col, minlength=mat.size(0)).cumsum(0)))
    counts = indptr[1:] - indptr[:-1]
    inputs = [row.to(device), indptr.to(device), col.to(device),
              value.to(device), colptr.to(device), perm.to(device),
              mat.to(device)]
    if reduce == "sum":
        op = torch.ops.torch_sparse.spmm_sum
        args = inputs
    else:
        op = torch.ops.torch_sparse.spmm_mean
        args = [inputs[0], inputs[1], inputs[2], inputs[3],
                counts.to(device), inputs[4], inputs[5], inputs[6]]
    value_npu = args[3].detach().requires_grad_()
    mat_npu = args[-1].detach().requires_grad_()
    args[3] = value_npu
    args[-1] = mat_npu
    result = op(*args)

    value_ref = value.double().requires_grad_()
    mat_ref = mat.double().requires_grad_()
    expected = csr_spmm_reference(indptr, col, value_ref, mat_ref, reduce)
    loss = torch.linspace(-1.0, 1.0, result.numel()).reshape(result.shape)
    result.backward(loss.to(device))
    (expected * loss.double()).sum().backward()
    torch.testing.assert_close(result.detach().cpu().double(), expected,
                               **_tolerance(dtype))
    torch.testing.assert_close(value_npu.grad.cpu().double(), value_ref.grad,
                               **_tolerance(dtype, backward=True))
    torch.testing.assert_close(mat_npu.grad.cpu().double(), mat_ref.grad,
                               **_tolerance(dtype, backward=True))


def test_sparse_tensor_row_col_constructor_and_scalar_column(device):
    dtype = torch.float32
    indptr, col, value, mat, sizes = _csr_case(dtype, "scalar")
    row = torch.repeat_interleave(
        torch.arange(indptr.numel() - 1, dtype=torch.int64),
        indptr[1:] - indptr[:-1])
    value_column = value.reshape(-1, 1)
    value_npu = value_column.to(device).requires_grad_()
    sparse = torch_sparse.SparseTensor(
        row=row.to(device), col=col.to(device), value=value_npu,
        sparse_sizes=sizes, is_sorted=True, trust_data=True)
    mat_npu = mat.to(device).requires_grad_()
    output = sparse.matmul(mat_npu)
    value_ref = value_column.double().requires_grad_()
    mat_ref = mat.double().requires_grad_()
    expected = csr_spmm_reference(indptr, col, value_ref, mat_ref, "sum")
    output.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(output.detach().cpu().double(), expected,
                               **_tolerance(dtype))
    torch.testing.assert_close(value_npu.grad.cpu().double(),
                               value_ref.grad, **_tolerance(dtype, backward=True))
    torch.testing.assert_close(mat_npu.grad.cpu().double(), mat_ref.grad,
                               **_tolerance(dtype, backward=True))


def test_registered_spmm_sum_unweighted(device):
    dtype = torch.float32
    indptr, col, _value, mat, _ = _csr_case(dtype, False)
    row = torch.repeat_interleave(
        torch.arange(indptr.numel() - 1, dtype=torch.int64),
        indptr[1:] - indptr[:-1])
    result = torch.ops.torch_sparse.spmm_sum(
        row.to(device), indptr.to(device), col.to(device), None, None, None,
        mat.to(device))
    expected = csr_spmm_reference(indptr, col, None, mat, "sum")
    torch.testing.assert_close(result.cpu().double(), expected,
                               **_tolerance(dtype))


def test_noncontiguous_and_empty_cases(device):
    dtype = torch.float32
    indptr, col, value, mat, sizes = _csr_case(dtype, "scalar")
    mat_t = mat.t().contiguous().t()
    value_base = torch.stack((value, value * 2), dim=1)
    value_t = value_base[:, 0]
    sparse = _sparse_tensor(indptr, col, value_t.to(device), sizes, device)
    output = sparse.matmul(mat_t.to(device))
    expected = csr_spmm_reference(indptr, col, value_t, mat_t, "sum")
    torch.testing.assert_close(output.cpu().double(), expected,
                               **_tolerance(dtype))

    empty_ptr = torch.zeros(4, dtype=torch.int64)
    empty_sizes = (3, mat.size(0))
    empty_col = torch.empty(0, dtype=torch.int64)
    empty_value = torch.empty(0, dtype=dtype)
    for value_tensor in (None, empty_value):
        mat_npu = mat.to(device).requires_grad_()
        value_npu = (None if value_tensor is None
                     else value_tensor.to(device).requires_grad_())
        sparse = _sparse_tensor(empty_ptr, empty_col, value_npu, empty_sizes,
                                device)
        output = sparse.matmul(mat_npu)
        torch.testing.assert_close(output.detach().cpu(),
                                   torch.zeros((3, mat.size(1)), dtype=dtype))
        output.sum().backward()
        torch.testing.assert_close(mat_npu.grad.cpu(),
                                   torch.zeros_like(mat), rtol=0, atol=0)
        if value_npu is not None:
            torch.testing.assert_close(value_npu.grad.cpu(),
                                       torch.zeros_like(empty_value),
                                       rtol=0, atol=0)

    zero_row_ptr = torch.zeros(1, dtype=torch.int64)
    mat_npu = mat.to(device).requires_grad_()
    sparse = _sparse_tensor(zero_row_ptr, empty_col, None, (0, mat.size(0)),
                            device)
    output = sparse.matmul(mat_npu)
    if output.shape != (0, mat.size(1)):
        raise AssertionError("zero-row output shape mismatch")
    output.sum().backward()
    torch.testing.assert_close(mat_npu.grad.cpu(), torch.zeros_like(mat),
                               rtol=0, atol=0)


def test_invalid_arguments(device):
    dtype = torch.float32
    indptr, col, value, mat, sizes = _csr_case(dtype, "scalar")
    sparse = _sparse_tensor(indptr, col, value, sizes, device)
    mat_npu = mat.to(device)
    with pytest.raises(ValueError, match="sparse columns"):
        sparse.matmul(torch.ones((mat.size(0) + 1, 3), device=device))
    with pytest.raises(NotImplementedError):
        sparse.matmul(mat_npu, "min")
    with pytest.raises(ValueError, match="float16 or float32"):
        sparse.matmul(mat_npu.to(torch.bfloat16))
    bad_value = torch.ones(value.numel() + 1, device=device)
    with pytest.raises(ValueError, match="one weight per edge"):
        torch_ops_spmm(indptr, col, bad_value, mat_npu)
    index = torch.stack((
        torch.repeat_interleave(torch.arange(5), indptr[1:] - indptr[:-1]),
        col)).to(device)
    with pytest.raises(ValueError, match="int64"):
        torch_sparse.spmm(index.int(), value.to(device), 5, 4, mat_npu)
    with pytest.raises(ValueError, match="out of range"):
        bad_row = index[0].clone()
        bad_row[0] = 9
        torch_sparse.spmm(torch.stack((bad_row, index[1])),
                          value.to(device), 5, 4, mat_npu)
    with pytest.raises(ValueError, match="nonnegative"):
        torch_sparse.spmm(index, value.to(device), -1, 4, mat_npu)
    with pytest.raises(ValueError, match="two-dimensional"):
        sparse.matmul(torch.ones((4,), device=device))
    with pytest.raises(ValueError, match="NPU"):
        torch_sparse.spmm(index.cpu(), value, 5, 4, mat_npu)


def torch_ops_spmm(indptr, col, value, mat):
    row = torch.repeat_interleave(
        torch.arange(indptr.numel() - 1, dtype=torch.int64),
        indptr[1:] - indptr[:-1])
    return torch.ops.torch_sparse.spmm_sum(
        row.to(mat.device), indptr.to(mat.device), col.to(mat.device),
        value, None, None, mat)


def test_pyg_spmm_helper(device):
    pytest.importorskip("torch_geometric")
    pyg_utils = importlib.import_module("torch_geometric.utils")
    dtype = torch.float32
    indptr, col, value, mat, sizes = _csr_case(dtype, "scalar", rows=5,
                                               cols=4, features=3)
    torch.manual_seed(17)
    adj_cpu = _sparse_tensor(indptr, col, value, sizes, torch.device("cpu"))
    adj_npu = _sparse_tensor(indptr, col, value, sizes, device)
    x_cpu = mat.clone().requires_grad_()
    x_npu = mat.to(device).requires_grad_()
    output_cpu = pyg_utils.spmm(adj_cpu, x_cpu)
    output_npu = pyg_utils.spmm(adj_npu, x_npu)
    torch.testing.assert_close(output_npu.cpu(), output_cpu,
                               **_tolerance(dtype))
    output_cpu.sum().backward()
    output_npu.sum().backward()
    torch.testing.assert_close(x_npu.grad.cpu(), x_cpu.grad,
                               **_tolerance(dtype, backward=True))


def _check_pyg_layer(kind, pyg_nn, device):
    dtype = torch.float32
    square_ptr = torch.tensor([0, 2, 4, 4, 6], dtype=torch.int64)
    square_col = torch.tensor([0, 1, 0, 2, 1, 3], dtype=torch.int64)
    square_value = torch.tensor([0.5, 0.5, 0.4, 0.6, 0.3, 0.7],
                                dtype=dtype)
    square_sizes = (4, 4)
    torch.manual_seed(23)
    if kind == "gcn":
        cpu_layer = pyg_nn.GCNConv(3, 5, normalize=False,
                                   add_self_loops=False)
    else:
        cpu_layer = pyg_nn.GINConv(torch.nn.Sequential(
            torch.nn.Linear(3, 6), torch.nn.ReLU(),
            torch.nn.Linear(6, 5)), train_eps=True)
    npu_layer = copy.deepcopy(cpu_layer).to(device)
    x_cpu = torch.randn(4, 3, requires_grad=True)
    x_npu = x_cpu.detach().to(device).requires_grad_()
    cpu_adj = _sparse_tensor(square_ptr, square_col, square_value,
                             square_sizes, torch.device("cpu"))
    npu_adj = _sparse_tensor(square_ptr, square_col, square_value,
                             square_sizes, device)
    expected = cpu_layer(x_cpu, cpu_adj)
    actual = npu_layer(x_npu, npu_adj)
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-4, atol=1e-4)
    expected.square().sum().backward()
    actual.square().sum().backward()
    torch.testing.assert_close(x_npu.grad.cpu(), x_cpu.grad,
                               rtol=1e-4, atol=1e-4)
    for actual_param, expected_param in zip(npu_layer.parameters(),
                                            cpu_layer.parameters()):
        torch.testing.assert_close(actual_param.grad.cpu(),
                                   expected_param.grad,
                                   rtol=1e-4, atol=1e-4)


def test_pyg_layers(device):
    pytest.importorskip("torch_geometric")
    pyg_nn = importlib.import_module("torch_geometric.nn")
    for kind in ("gcn", "gin"):
        _check_pyg_layer(kind, pyg_nn, device)


def test_cpu_upstream_and_reload_preserved(device):
    indptr, col, value, _mat, sizes = _csr_case(torch.float32, "scalar",
                                                 rows=5, cols=4, features=3)
    mat = torch.arange(12, dtype=torch.float32).reshape(4, 3) / 4
    cpu_sparse = _sparse_tensor(indptr, col, value, sizes,
                                torch.device("cpu"))
    expected = csr_spmm_reference(indptr, col, value, mat, "sum")
    torch.testing.assert_close(cpu_sparse.matmul(mat).double(), expected,
                               **_tolerance(torch.float32))
    row = torch.repeat_interleave(
        torch.arange(5, dtype=torch.int64), indptr[1:] - indptr[:-1])
    index = torch.stack((row, col))
    coo = torch_sparse.spmm(index, value, 5, 4, mat)
    torch.testing.assert_close(coo.double(), expected,
                               **_tolerance(torch.float32))

    importlib.reload(torch_sparse_utils)
    npu_sparse = _sparse_tensor(indptr, col, value, sizes, device)
    npu_out = npu_sparse.matmul(mat.to(device))
    torch.testing.assert_close(npu_out.cpu().double(), expected,
                               **_tolerance(torch.float32))
    coo_again = torch_sparse.spmm(index, value, 5, 4, mat)
    torch.testing.assert_close(coo_again.double(), expected,
                               **_tolerance(torch.float32))

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Tests for ops_gnn.spmm_coo (arch22)."""

import runpy
from pathlib import Path

import pytest
import torch

reference = runpy.run_path(Path(__file__).with_name("golden.py"))["spmm_coo_reference"]

_ALL_OPS = ["copy_lhs", "copy_rhs", "add", "sub", "mul", "div"]
_ALL_REDUCES = ["sum", "max", "min"]


def _assert_equal(got, expected):
    if got.dtype == torch.float16:
        rtol, atol = 1e-3, 1e-3
    elif got.dtype == torch.float32:
        rtol, atol = 1e-6, 1e-6
    else:
        rtol = atol = 0
    torch.testing.assert_close(got.cpu(), expected, rtol=rtol, atol=atol,
                               equal_nan=True)


def _call(api, row, col, x=None, **options):
    return api.spmm_coo(row, col, x=x, **options)


def _to_npu(value):
    return None if value is None else value.npu()


def _check_reference(api, row, col, x=None, rhs=None, data=None, num_cols=None,
                     op="copy_lhs", reduce="sum"):
    expected, expected_args = reference(row, col, x=x, rhs=rhs, data=data,
                                        num_cols=num_cols, op=op, reduce=reduce,
                                        return_arg=True)
    got, got_args = _call(api, row.npu(), col.npu(), x=_to_npu(x),
                          rhs=_to_npu(rhs), data=_to_npu(data), num_cols=num_cols,
                          op=op, reduce=reduce, return_arg=True)
    _assert_equal(got, expected)
    for observed, wanted in zip(got_args, expected_args):
        if wanted is None:
            assert observed is None
        else:
            _assert_equal(observed, wanted)


def _make_features(dtype, rows, width):
    return torch.randn(rows, width, dtype=torch.float32).to(dtype)


def _make_vector(dtype, rows):
    return torch.randn(rows, dtype=torch.float32).to(dtype)


def _make_operands(dtype, op, src_rows, edge_rows, width):
    if op == "copy_lhs":
        return _make_features(dtype, src_rows, width), None
    if op == "copy_rhs":
        return None, _make_features(dtype, edge_rows, width)
    return (_make_features(dtype, src_rows, width),
            _make_features(dtype, edge_rows, width))


def _random_graph(num_cols, num_src, nnz, dtype):
    row = torch.randint(0, num_src, (nnz,), dtype=dtype)
    col = torch.randint(0, num_cols, (nnz,), dtype=dtype)
    return row, col


def test_reference_semantics():
    x = torch.tensor([[1.0, -2.0], [5.0, 5.0], [-3.0, 5.0]], dtype=torch.float32)
    row = torch.tensor([0, 1, 2])
    col = torch.tensor([0, 0, 0])
    out, (arg_x, arg_y) = reference(row, col, x=x, num_cols=1, reduce="max",
                                    return_arg=True)
    assert out.tolist() == [[5.0, 5.0]]
    assert arg_x.tolist() == [[1, 1]]
    assert arg_y is None


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("reduce", _ALL_REDUCES)
@pytest.mark.parametrize("op", _ALL_OPS)
def test_ops(npu_api, dtype, op, reduce):
    torch.manual_seed(7)
    num_cols, num_src, nnz, width = 17, 11, 40, 7
    row, col = _random_graph(num_cols, num_src, nnz, torch.int64)
    x, rhs = _make_operands(dtype, op, num_src, nnz, width)
    if rhs is not None and op == "div":
        rhs = rhs.abs() + 1
    _check_reference(npu_api, row, col, x=x, rhs=rhs, num_cols=num_cols,
                     op=op, reduce=reduce)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("reduce", _ALL_REDUCES)
def test_batched(npu_api, dtype, reduce):
    torch.manual_seed(11)
    num_cols, num_src, nnz, batches, width = 9, 6, 23, 3, 5
    row, col = _random_graph(num_cols, num_src, nnz, torch.int32)
    x = _make_features(dtype, num_src * batches, width).view(num_src, batches, width)
    _check_reference(npu_api, row, col, x=x, num_cols=num_cols, reduce=reduce)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("reduce", _ALL_REDUCES)
def test_empty_rows(npu_api, dtype, reduce):
    num_cols, num_src, width = 13, 7, 4
    row = torch.tensor([0, 1, 1, 5, 6], dtype=torch.int64)
    col = torch.tensor([2, 2, 9, 9, 12], dtype=torch.int64)
    x = _make_features(dtype, num_src, width)
    _check_reference(npu_api, row, col, x=x, num_cols=num_cols, reduce=reduce)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("reduce", _ALL_REDUCES)
def test_no_edges(npu_api, dtype, reduce):
    num_cols, width = 5, 3
    row = torch.empty(0, dtype=torch.int64)
    col = torch.empty(0, dtype=torch.int64)
    x = _make_features(dtype, 4, width)
    expected = reference(row, col, x=x, num_cols=num_cols, reduce=reduce)
    got = _call(npu_api, row.npu(), col.npu(), x=x.npu(), num_cols=num_cols,
                reduce=reduce)
    _assert_equal(got, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_zero_destinations(npu_api, dtype):
    row = torch.empty(0, dtype=torch.int32)
    col = torch.empty(0, dtype=torch.int32)
    x = _make_features(dtype, 4, 3)
    got = _call(npu_api, row.npu(), col.npu(), x=x.npu(), num_cols=0)
    assert tuple(got.shape) == (0, 3)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("op", ["copy_lhs", "mul"])
def test_zero_destinations_return_arg(npu_api, dtype, op):
    row = torch.empty(0, dtype=torch.int64)
    col = torch.empty(0, dtype=torch.int64)
    x, rhs = _make_operands(dtype, op, 3, 0, 2)
    got, (arg_x, arg_y) = _call(npu_api, row.npu(), col.npu(),
                                x=None if x is None else x.npu(),
                                rhs=None if rhs is None else rhs.npu(),
                                num_cols=0, op=op, reduce="max",
                                return_arg=True)
    assert tuple(got.shape) == (0, 2)
    assert tuple(arg_x.shape) == (0, 2) and arg_x.dtype == torch.int64
    if op == "copy_lhs":
        assert arg_y is None
    else:
        assert tuple(arg_y.shape) == (0, 2) and arg_y.dtype == torch.int64


@pytest.mark.parametrize("bad_col", [-1, 0])
def test_zero_destinations_reject_edges(npu_api, bad_col):
    row = torch.tensor([0], dtype=torch.int64)
    col = torch.tensor([bad_col], dtype=torch.int64)
    x = torch.ones(1, 1, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="outside"):
        _call(npu_api, row.npu(), col.npu(), x=x.npu(), num_cols=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("reduce", ["max", "min"])
def test_edge_data_permutation(npu_api, dtype, reduce):
    torch.manual_seed(3)
    num_cols, num_src, nnz, width = 6, 4, 10, 5
    row, col = _random_graph(num_cols, num_src, nnz, torch.int64)
    storage = _make_features(dtype, nnz, width)
    perm = torch.randperm(nnz)
    rhs = storage[perm]
    _check_reference(npu_api, row, col, rhs=rhs, data=perm, num_cols=num_cols,
                     op="copy_rhs", reduce=reduce)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("op", ["add", "mul", "copy_lhs"])
def test_duplicates_and_self_loops(npu_api, dtype, op):
    row = torch.tensor([0, 0, 0, 2, 1], dtype=torch.int64)
    col = torch.tensor([0, 0, 1, 2, 0], dtype=torch.int64)
    width = 3
    x, rhs = _make_operands(dtype, op, 3, 5, width)
    expected = reference(row, col, x=x, rhs=rhs, num_cols=3, op=op)
    got = _call(npu_api, row.npu(), col.npu(),
                x=None if x is None else x.npu(),
                rhs=None if rhs is None else rhs.npu(), num_cols=3, op=op)
    _assert_equal(got, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_strict_tie_break(npu_api, dtype):
    width = 2
    x = torch.tensor([[5.0, 1.0], [5.0, 1.0], [5.0, 1.0]], dtype=dtype)
    row = torch.tensor([2, 0, 1], dtype=torch.int64)
    col = torch.tensor([0, 0, 0], dtype=torch.int64)
    expected, expected_args = reference(row, col, x=x, num_cols=1, reduce="max",
                                        return_arg=True)
    got, got_args = _call(npu_api, row.npu(), col.npu(), x=x.npu(), num_cols=1,
                          reduce="max", return_arg=True)
    _assert_equal(got, expected)
    _assert_equal(got_args[0], expected_args[0])
    assert got_args[0].tolist() == [[2, 2]]


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("reduce", ["sum", "max", "min"])
def test_special_values(npu_api, dtype, reduce):
    values = [-float("inf"), -65504.0, float("nan"), 1.0, -2.0,
              float("inf"), 4.0, -0.0, 65504.0, -1.0]
    x = torch.tensor(values, dtype=dtype).view(5, 2)
    row = torch.tensor([0, 1, 2, 3, 4, 0, 1, 2, 3, 4], dtype=torch.int64)
    col = torch.tensor([0, 0, 1, 1, 2, 2, 2, 3, 3, 3], dtype=torch.int64)
    _check_reference(npu_api, row, col, x=x, num_cols=4, reduce=reduce)


@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
def test_index_dtypes(npu_api, ids_dtype):
    torch.manual_seed(5)
    num_cols, num_src, nnz, width = 8, 5, 17, 4
    row, col = _random_graph(num_cols, num_src, nnz, ids_dtype)
    x = _make_features(torch.float32, num_src, width)
    expected, expected_args = reference(row, col, x=x, num_cols=num_cols,
                                        reduce="max", return_arg=True)
    got, got_args = _call(npu_api, row.npu(), col.npu(), x=x.npu(),
                          num_cols=num_cols, reduce="max", return_arg=True)
    _assert_equal(got, expected)
    assert got_args[0].dtype == ids_dtype
    _assert_equal(got_args[0], expected_args[0])


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("reduce", ["sum", "max"])
def test_wide_feature_chunking(npu_api, dtype, reduce):
    torch.manual_seed(13)
    num_cols, num_src, nnz, width = 4, 3, 6, 4096
    row, col = _random_graph(num_cols, num_src, nnz, torch.int64)
    x = _make_features(dtype, num_src, width)
    expected = reference(row, col, x=x, num_cols=num_cols, reduce=reduce)
    got = _call(npu_api, row.npu(), col.npu(), x=x.npu(), num_cols=num_cols,
                reduce=reduce)
    _assert_equal(got, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_non_contiguous_inputs(npu_api, dtype):
    torch.manual_seed(17)
    num_cols, num_src, nnz, width = 6, 4, 12, 5
    row, col = _random_graph(num_cols, num_src, nnz, torch.int64)
    base = _make_features(dtype, width, num_src)
    x = base.t()
    expected = reference(row, col, x=x, num_cols=num_cols, reduce="max")
    row_strided = torch.tensor([[int(v), 0] for v in row], dtype=torch.int64,
                               device="npu")[:, 0]
    col_strided = torch.tensor([[int(v), 0] for v in col], dtype=torch.int64,
                               device="npu")[:, 0]
    assert not row_strided.is_contiguous() and not col_strided.is_contiguous()
    got = _call(npu_api, row_strided, col_strided, x=x.npu(),
                num_cols=num_cols, reduce="max")
    _assert_equal(got, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_out_buffer_and_repetition(npu_api, dtype):
    torch.manual_seed(19)
    num_cols, num_src, nnz, width = 7, 5, 15, 4
    row, col = _random_graph(num_cols, num_src, nnz, torch.int64)
    x = _make_features(dtype, num_src, width)
    expected = reference(row, col, x=x, num_cols=num_cols, reduce="sum")
    out = torch.empty(num_cols, width, dtype=dtype, device="npu")
    for _ in range(20):
        got = _call(npu_api, row.npu(), col.npu(), x=x.npu(), num_cols=num_cols,
                    out=out)
        assert got.data_ptr() == out.data_ptr()
        _assert_equal(got, expected)
    with pytest.raises(RuntimeError, match="contiguous"):
        _call(npu_api, row.npu(), col.npu(), x=x.npu(), num_cols=num_cols,
              out=torch.empty(width, num_cols, dtype=dtype, device="npu").t())


def test_one_dimensional_out_minimal(npu_api):
    row = torch.tensor([0], dtype=torch.int64)
    col = torch.tensor([0], dtype=torch.int64)
    x = torch.tensor([2.0], dtype=torch.float32)
    baseline = _call(npu_api, row.npu(), col.npu(), x=x.npu(), num_cols=1)
    assert tuple(baseline.shape) == (1,)
    out = torch.empty(1, dtype=torch.float32, device="npu")
    got = _call(npu_api, row.npu(), col.npu(), x=x.npu(), num_cols=1, out=out)
    assert got is out
    _assert_equal(got, baseline.cpu())


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("reduce", _ALL_REDUCES)
@pytest.mark.parametrize("op", ["copy_lhs", "copy_rhs"])
def test_one_dimensional_out(npu_api, dtype, op, reduce):
    torch.manual_seed(29)
    row = torch.tensor([0, 1, 1, 3, 2, 0], dtype=torch.int64)
    col = torch.tensor([0, 0, 2, 2, 1, 4], dtype=torch.int64)
    num_cols = 5
    x = _make_vector(dtype, 4) if op == "copy_lhs" else None
    rhs = _make_vector(dtype, row.numel()) if op == "copy_rhs" else None
    expected = reference(row, col, x=x, rhs=rhs, num_cols=num_cols, op=op,
                         reduce=reduce)
    out = torch.empty(num_cols, dtype=dtype, device="npu")
    row_npu, col_npu = row.npu(), col.npu()
    for _ in range(3):
        got = _call(npu_api, row_npu, col_npu, x=_to_npu(x),
                    rhs=_to_npu(rhs), num_cols=num_cols, op=op, reduce=reduce,
                    out=out)
        assert got is out
        assert tuple(got.shape) == (num_cols,)
        _assert_equal(got, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("reduce", ["max", "min"])
def test_one_dimensional_return_arg_out(npu_api, dtype, reduce):
    torch.manual_seed(31)
    row = torch.tensor([0, 1, 2, 3, 1], dtype=torch.int64)
    col = torch.tensor([1, 1, 0, 2, 0], dtype=torch.int64)
    num_cols = 4
    x = _make_vector(dtype, 4)
    expected, expected_args = reference(row, col, x=x, num_cols=num_cols,
                                        reduce=reduce, return_arg=True)
    out = torch.empty(num_cols, dtype=dtype, device="npu")
    got, got_args = _call(npu_api, row.npu(), col.npu(), x=x.npu(),
                          num_cols=num_cols, reduce=reduce, out=out,
                          return_arg=True)
    assert got is out
    assert tuple(got.shape) == (num_cols,)
    _assert_equal(got, expected)
    assert got_args[1] is None
    assert got_args[0].shape == expected_args[0].shape
    _assert_equal(got_args[0], expected_args[0])


def test_one_dimensional_out_cpu_fallback(npu_api):
    row = torch.tensor([0, 1], dtype=torch.int64)
    col = torch.tensor([1, 1], dtype=torch.int64)
    x = torch.tensor([1.5, -2.0], dtype=torch.float32)
    expected = reference(row, col, x=x, num_cols=3)
    out = torch.empty(3, dtype=torch.float32)
    got = npu_api.spmm_coo(row, col, x=x, num_cols=3, out=out)
    assert got is out
    _assert_equal(got, expected)


@pytest.mark.parametrize("reduce", ["sum", "max", "min"])
def test_broadcast_fallback_float32(npu_api, reduce):
    torch.manual_seed(23)
    num_cols, num_src, nnz, width = 5, 4, 9, 6
    row, col = _random_graph(num_cols, num_src, nnz, torch.int64)
    x = _make_features(torch.float32, num_src, width)
    rhs = _make_features(torch.float32, nnz, 1)
    expected = reference(row, col, x=x, rhs=rhs, num_cols=num_cols,
                         op="mul", reduce=reduce)
    got = _call(npu_api, row.npu(), col.npu(), x=x.npu(), rhs=rhs.npu(),
                num_cols=num_cols, op="mul", reduce=reduce)
    torch.testing.assert_close(got.cpu(), expected, rtol=1e-5, atol=1e-5)


def test_broadcast_fallback_rejects_float16(npu_api):
    row = torch.tensor([0, 1], dtype=torch.int64)
    col = torch.tensor([0, 0], dtype=torch.int64)
    x = torch.randn(2, 4, dtype=torch.float16)
    rhs = torch.randn(2, 1, dtype=torch.float16)
    with pytest.raises(RuntimeError, match="float16"):
        _call(npu_api, row.npu(), col.npu(), x=x.npu(), rhs=rhs.npu(),
              num_cols=2, op="mul")


@pytest.mark.parametrize("reduce", ["max", "min"])
def test_broadcast_fallback_nan_does_not_win(npu_api, reduce):
    row = torch.tensor([0, 1], dtype=torch.int64)
    col = torch.tensor([0, 0], dtype=torch.int64)
    x = torch.tensor([[float("nan"), float("nan")], [2.0, 2.0]],
                     dtype=torch.float32)
    rhs = torch.ones(2, 1, dtype=torch.float32)
    expected, expected_args = reference(row, col, x=x, rhs=rhs, num_cols=1,
                                        op="mul", reduce=reduce, return_arg=True)
    got, got_args = _call(npu_api, row.npu(), col.npu(), x=x.npu(),
                          rhs=rhs.npu(), num_cols=1, op="mul", reduce=reduce,
                          return_arg=True)
    _assert_equal(got, expected)
    assert got.tolist() == [[2.0, 2.0]]
    assert got_args[0].tolist() == [[1, 1]]
    assert got_args[1].tolist() == [[1, 1]]
    _assert_equal(got_args[0], expected_args[0])
    _assert_equal(got_args[1], expected_args[1])


def test_bad_inputs(npu_api):
    row = torch.tensor([0, 1], dtype=torch.int64)
    col = torch.tensor([0, 0], dtype=torch.int64)
    x = torch.randn(3, 4)
    with pytest.raises(RuntimeError, match="reduce"):
        _call(npu_api, row.npu(), col.npu(), x=x.npu(), num_cols=1,
              reduce="mean")
    with pytest.raises(RuntimeError, match="op"):
        _call(npu_api, row.npu(), col.npu(), x=x.npu(), num_cols=1, op="dot")
    with pytest.raises(ValueError, match="same length"):
        _call(npu_api, row.npu(), col[:1].npu(), x=x.npu(), num_cols=1)
    with pytest.raises(RuntimeError, match="out of range"):
        _call(npu_api, torch.tensor([5, 1]).npu(), col.npu(), x=x.npu(),
              num_cols=1)
    with pytest.raises(ValueError, match="one entry per COO edge"):
        _call(npu_api, row.npu(), col.npu(), x=x.npu(), num_cols=1,
              data=torch.tensor([0], dtype=torch.int64).npu())
    with pytest.raises(ValueError, match="num_cols"):
        _call(npu_api, row.npu(), col.npu(), x=x.npu())

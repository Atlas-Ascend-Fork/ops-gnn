# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Functional tests of ``ops_gnn.spmm``/``bspmm`` on the arch35 build.

The 950 kernel is a native SIMT SpMM without the arch22 UB staging limit, so the
suite keeps the architecture-independent cases of the A2/A3 suite and replaces
the UB-limit cases with the large-feature contract of this kernel.
"""
import os
import runpy
from pathlib import Path

import pytest
import torch

import conftest as test_support

spmm_reference = runpy.run_path(Path(__file__).with_name("golden.py"))["spmm_reference"]

OPS = ["copy_lhs", "copy_rhs", "add", "sub", "mul", "div"]
REDUCES = ["sum", "mean", "min", "max"]
DTYPES = [torch.float16, torch.float32]


@pytest.fixture(scope="module")
def api():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    torch.npu.set_device(int(os.environ.get("NPU_DEVICE_ID", "0")))
    import ops_gnn

    if not hasattr(ops_gnn, "spmm"):
        pytest.skip("spmm is only exported by the arch35 build")
    return ops_gnn


def _sum_op(spmm):
    return lambda indptr, indices, x, out=None: spmm(
        indptr, indices, x, reduce="sum", out=out)


def _tolerances(dtype, reduce):
    if dtype == torch.float16 and reduce in ("sum", "mean"):
        return 1e-2, 5e-2
    if reduce in ("sum", "mean"):
        return 1e-5, 1e-6
    return 0, 0


def _check(got, expected, dtype, reduce):
    rtol, atol = _tolerances(dtype, reduce)
    torch.testing.assert_close(got.cpu(), expected, rtol=rtol, atol=atol,
                               equal_nan=True)


def _run_case(api, indptr, indices, x, rhs, op, reduce):
    batched = any(value is not None and value.dim() >= 3 for value in (x, rhs))
    call = api.bspmm if batched else api.spmm
    result = call(indptr.npu(), indices.npu(),
                  None if x is None else x.npu(), op=op, reduce=reduce,
                  rhs=None if rhs is None else rhs.npu())
    expected = spmm_reference(indptr, indices, x=x, rhs=rhs, op=op,
                              reduce=reduce)
    _check(result, expected, expected.dtype, reduce)
    if tuple(result.shape) != tuple(expected.shape):
        raise AssertionError(
            f"shape {tuple(result.shape)} != {tuple(expected.shape)}")


def test_reference():
    x = torch.tensor([[1, -2], [3, float("nan")]], dtype=torch.float16)
    ptr = torch.tensor([0, 0, 1, 3, 3])
    idx = torch.tensor([0, 0, 1])
    expected = torch.tensor([[0, 0], [1, -2], [4, float("nan")], [0, 0]],
                            dtype=torch.float16)
    torch.testing.assert_close(spmm_reference(ptr, idx, x=x), expected,
                               equal_nan=True)


@pytest.mark.parametrize("reduce", REDUCES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_copy_lhs(api, reduce, dtype, index_dtype):
    ptr = torch.tensor([0, 0, 3, 4], dtype=index_dtype)
    idx = torch.tensor([0, 2, 1, 2], dtype=index_dtype)
    x = ((torch.arange(3 * 17).reshape(3, 17) % 7) - 3).to(dtype)
    _run_case(api, ptr, idx, x, None, "copy_lhs", reduce)


@pytest.mark.parametrize("reduce", REDUCES)
def test_copy_rhs(api, reduce):
    ptr = torch.tensor([0, 2, 3])
    idx = torch.tensor([0, 1, 0])
    rhs = torch.tensor([[1.5, -2.0, 0.25], [3.0, 4.5, -1.0],
                        [0.5, -0.5, 2.0]], dtype=torch.float32)
    _run_case(api, ptr, idx, None, rhs, "copy_rhs", reduce)


def test_copy_rhs_float16_is_rejected(api):
    ptr = torch.tensor([0, 1], device="npu")
    idx = torch.tensor([0], device="npu")
    rhs = torch.ones(1, 3, dtype=torch.float16, device="npu")
    with pytest.raises(RuntimeError, match="copy_rhs supports only float32"):
        api.spmm(ptr, idx, op="copy_rhs", rhs=rhs)


@pytest.mark.parametrize("reduce", REDUCES)
@pytest.mark.parametrize("op", ["add", "sub", "mul", "div"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_binary(api, op, reduce, dtype):
    ptr = torch.tensor([0, 0, 3, 4])
    idx = torch.tensor([0, 2, 1, 2])
    x = ((torch.arange(3 * 5).reshape(3, 5) % 7) - 3).to(dtype)
    rhs = ((torch.arange(4).reshape(4, 1) % 3) + 2).to(dtype)
    _run_case(api, ptr, idx, x, rhs, op, reduce)


@pytest.mark.parametrize("dtype", DTYPES)
def test_scalar_features(api, dtype):
    ptr = torch.tensor([0, 2, 3, 3])
    idx = torch.tensor([0, 1, 2])
    x = torch.tensor([1.5, -2.5, 4.0], dtype=dtype)
    _run_case(api, ptr, idx, x, None, "copy_lhs", "sum")


@pytest.mark.parametrize("reduce", REDUCES)
@pytest.mark.parametrize("op", ["copy_lhs", "add", "mul"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_bspmm(api, op, reduce, dtype):
    ptr = torch.tensor([0, 0, 3, 4])
    idx = torch.tensor([0, 2, 1, 2])
    x = ((torch.arange(3 * 2 * 5).reshape(3, 2, 5) % 7) - 3).to(dtype)
    rhs = None
    if op != "copy_lhs":
        rhs = ((torch.arange(4 * 2 * 5).reshape(4, 2, 5) % 5) + 1).to(dtype)
    _run_case(api, ptr, idx, x, rhs, op, reduce)


@pytest.mark.parametrize("rhs_shape", [(4, 1, 1), (4, 2, 1), (4, 1, 5),
                                      (4, 2, 5)])
def test_bspmm_broadcast(api, rhs_shape):
    ptr = torch.tensor([0, 2, 3, 4])
    idx = torch.tensor([0, 1, 2, 0])
    x = ((torch.arange(3 * 2 * 5).reshape(3, 2, 5) % 7) - 3).to(torch.float32)
    rhs = ((torch.arange(torch.tensor(rhs_shape).prod()).reshape(
        rhs_shape) % 5) + 1).to(torch.float32)
    _run_case(api, ptr, idx, x, rhs, "mul", "sum")


def test_bspmm_rank_four(api):
    ptr = torch.tensor([0, 2, 3])
    idx = torch.tensor([0, 1, 2])
    x = (torch.arange(3 * 2 * 3 * 5).reshape(3, 2, 3, 5) % 7).to(torch.float32)
    rhs = ((torch.arange(3 * 2 * 3 * 1).reshape(3, 2, 3, 1) % 5) + 1
           ).to(torch.float32)
    _run_case(api, ptr, idx, x, rhs, "mul", "sum")


@pytest.mark.parametrize("reduce", ["sum", "mean"])
def test_native_matches_combination(api, reduce):
    from ops_gnn.spmm import _messages, _reduce_messages

    ptr = torch.tensor([0, 1, 4, 4], device="npu")
    idx = torch.tensor([0, 1, 2, 0], device="npu")
    x = ((torch.arange(3 * 4).reshape(3, 4) % 7) - 3).to(torch.float32).npu()
    rhs = ((torch.arange(4 * 1).reshape(4, 1) % 3) + 2).to(
        torch.float32).npu()
    native = api.spmm(ptr, idx, x, op="mul", reduce=reduce, rhs=rhs)
    combined = _reduce_messages(ptr, _messages(idx, x, rhs, "mul"), reduce)
    tolerance = 0 if reduce == "sum" else 1e-6
    torch.testing.assert_close(native.cpu(), combined.cpu(), rtol=tolerance,
                               atol=tolerance)


@pytest.mark.parametrize("rows,sources", [(0, 0), (0, 2), (1, 0), (5, 0),
                                          (5, 2)])
def test_empty(api, rows, sources):
    test_support.assert_empty_case(_sum_op(api.spmm), rows, sources)


def test_bspmm_empty_batch(api):
    ptr = torch.tensor([0, 0, 0], device="npu")
    idx = torch.empty(0, dtype=torch.int64, device="npu")
    x = torch.empty((4, 0, 17), dtype=torch.float16, device="npu")
    got = api.bspmm(ptr, idx, x, reduce="sum")
    if tuple(got.shape) != (2, 0, 17):
        raise AssertionError(f"unexpected shape {tuple(got.shape)}")


@pytest.mark.parametrize("reduce", REDUCES)
def test_special_values(api, reduce):
    x = torch.tensor([[float("inf"), float("nan"), -3],
                      [-float("inf"), 2, float("inf")]],
                     dtype=torch.float16)
    ptr = torch.tensor([0, 2, 2, 3])
    idx = torch.tensor([0, 1, 0])
    _run_case(api, ptr, idx, x, None, "copy_lhs", reduce)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reduce,empty_value", [
    ("max", float("-inf")),
    ("min", float("inf")),
    ("max", 0.0),
    ("min", 0.0),
])
def test_empty_row_value(api, dtype, reduce, empty_value):
    ptr = torch.tensor([0, 0, 2, 2, 4])
    idx = torch.tensor([0, 2, 1, 3])
    x = ((torch.arange(5 * 7).reshape(5, 7) % 11) - 5).to(dtype)
    expected = spmm_reference(ptr, idx, x=x, reduce=reduce,
                              empty_value=empty_value)
    got = api.spmm(ptr.npu(), idx.npu(), x.npu(), reduce=reduce,
                   empty_value=empty_value)
    torch.testing.assert_close(got.cpu(), expected, rtol=0, atol=0)
    # Rows 0 and 2 have no edges: they must carry the requested value.
    if empty_value != 0.0:
        if not bool((got.cpu()[[0, 2]] == empty_value).all()):
            raise AssertionError("empty rows do not carry empty_value")


def test_empty_value_validation(api):
    ptr = torch.tensor([0, 1], device="npu")
    idx = torch.tensor([0], device="npu")
    x = torch.ones(1, 4, dtype=torch.float32, device="npu")
    with pytest.raises(RuntimeError, match="only supported for reduce"):
        api.spmm(ptr, idx, x, reduce="sum", empty_value=float("-inf"))
    with pytest.raises(RuntimeError, match="0, inf or -inf"):
        api.spmm(ptr, idx, x, reduce="max", empty_value=1.5)
    with pytest.raises(TypeError, match="float"):
        api.spmm(ptr, idx, x, reduce="max", empty_value="x")


def test_empty_value_zero_is_accepted_for_sum(api):
    ptr = torch.tensor([0, 1, 3])
    idx = torch.tensor([0, 1, 2])
    x = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    expected = spmm_reference(ptr, idx, x=x, reduce="sum")
    got = api.spmm(ptr.npu(), idx.npu(), x.npu(), reduce="sum",
                   empty_value=0.0)
    torch.testing.assert_close(got.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("reduce", REDUCES)
def test_out_and_repetition(api, reduce):
    ptr = torch.tensor([0, 1, 2], device="npu")
    idx = torch.tensor([1, 0], device="npu")
    x = torch.ones(2, 17, dtype=torch.float16, device="npu")
    out = torch.empty(2, 17, dtype=torch.float16, device="npu")
    first = api.spmm(ptr, idx, x, reduce=reduce, out=out)
    if first.data_ptr() != out.data_ptr():
        raise AssertionError("operator did not return the supplied out tensor")
    for _ in range(3):
        again = api.spmm(ptr, idx, x, reduce=reduce, out=out)
        torch.testing.assert_close(again.cpu(), out.cpu(), rtol=0, atol=0,
                                   equal_nan=True)
    with pytest.raises(RuntimeError, match="contiguous"):
        api.spmm(ptr, idx, x, reduce=reduce, out=out.t())


def test_out_alias_is_rejected(api):
    ptr = torch.tensor([0, 1, 2], device="npu")
    idx = torch.tensor([1, 0], device="npu")
    x = torch.ones(2, 17, dtype=torch.float16, device="npu")
    with pytest.raises(RuntimeError, match="spmm"):
        api.spmm(ptr, idx, x, out=x)


def test_out_alias_rhs_is_rejected(api):
    ptr = torch.tensor([0, 2, 2], device="npu")
    idx = torch.tensor([0, 1], device="npu")
    x = torch.ones(2, 512, dtype=torch.float32, device="npu")
    rhs = torch.arange(1024, dtype=torch.float32,
                       device="npu").reshape(2, 512)
    with pytest.raises(RuntimeError, match="alias any input storage"):
        api.spmm(ptr, idx, x, op="add", reduce="sum", rhs=rhs, out=rhs)


@pytest.mark.parametrize("ptr,idx", test_support.SPMM_BAD_CSR_CASES)
def test_bad_csr(api, ptr, idx):
    test_support.assert_bad_csr(_sum_op(api.spmm), ptr, idx)


@pytest.mark.parametrize(
    "case", [case for case in test_support.SPMM_BAD_METADATA_CASES
             if case != "large_dim"])
def test_bad_metadata(api, case):
    test_support.assert_bad_metadata(_sum_op(api.spmm), case)


def test_large_features(api):
    features = 2 ** 20
    ptr = torch.tensor([0, 1], device="npu")
    idx = torch.tensor([0], device="npu")
    x = torch.randn(1, features, dtype=torch.float16, device="npu")
    got = api.spmm(ptr, idx, x, reduce="sum")
    torch.testing.assert_close(got.cpu(), x.cpu(), rtol=0, atol=0)


def test_stream(api):
    test_support.assert_stream(_sum_op(api.spmm))


def test_determinism(api):
    ptr = torch.tensor([0, 2, 5], device="npu")
    idx = torch.tensor([0, 1, 2, 0, 1], device="npu")
    x = torch.randn(3, 33, dtype=torch.float16, device="npu")
    first = api.spmm(ptr, idx, x, reduce="sum").cpu()
    second = api.spmm(ptr, idx, x, reduce="sum").cpu()
    torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_autograd_uses_the_combination_path(api):
    ptr = torch.tensor([0, 2, 3], device="npu")
    idx = torch.tensor([0, 1, 2], device="npu")
    x = torch.randn(3, 5, dtype=torch.float32, device="npu",
                    requires_grad=True)
    result = api.spmm(ptr, idx, x, reduce="sum")
    if not result.requires_grad:
        raise AssertionError("autograd inputs must keep the differentiable path")
    result.sum().backward()
    if x.grad is None or tuple(x.grad.shape) != (3, 5):
        raise AssertionError("backward did not populate the feature gradient")


def test_compat_entry_points_match_the_public_api(api):
    from ops_gnn import _pybind

    ptr = torch.tensor([0, 2, 3], device="npu")
    idx = torch.tensor([1, 0, 2], device="npu")
    x = torch.randn(3, 11, dtype=torch.float16, device="npu")
    cpu_ptr, cpu_idx, cpu_x = ptr.cpu(), idx.cpu(), x.cpu()
    for reduce in ("sum", "max", "min"):
        entry = getattr(_pybind, "spmm_" + reduce + "_csr")
        got = entry(ptr, idx, x)
        _check(got, spmm_reference(cpu_ptr, cpu_idx, x=cpu_x, reduce=reduce),
               torch.float16, reduce)
    unified = _pybind.unified_spmm_csr(ptr, idx, x, "copy_lhs", "sum")
    _check(unified, spmm_reference(cpu_ptr, cpu_idx, x=cpu_x, reduce="sum"),
           torch.float16, "sum")


def test_compat_unified_accepts_rank3_copy_lhs(api):
    from ops_gnn import _pybind

    ptr = torch.tensor([0, 2, 3], device="npu")
    idx = torch.tensor([1, 0, 2], device="npu")
    x = torch.randn(3, 4, 11, dtype=torch.float16, device="npu")
    got = _pybind.unified_spmm_csr(ptr, idx, x, "copy_lhs", "sum")
    _check(got, spmm_reference(ptr.cpu(), idx.cpu(), x=x.cpu(), reduce="sum"),
           torch.float16, "sum")

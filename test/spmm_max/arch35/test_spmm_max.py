# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""``spmm`` with ``reduce="max"`` on the arch35 build.

The 950 kernel propagates a NaN message like ``torch.max`` does, and rows without
edges reduce to zero. Features are not bounded by the arch22 UB staging limit.
"""
import os
import runpy
from pathlib import Path

import pytest
import torch

import conftest as test_support

spmm_max_reference = runpy.run_path(
    Path(__file__).with_name("golden.py"))["spmm_max_reference"]


@pytest.fixture
def op():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    torch.npu.set_device(int(os.environ.get("NPU_DEVICE_ID", "0")))
    from ops_gnn import spmm
    return lambda indptr, indices, x, out=None: spmm(
        indptr, indices, x, reduce="max", out=out)


@pytest.mark.parametrize("n", [1, 15, 16, 17, 31, 32, 33, 127, 1024])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_features(op, n, dtype):
    p = torch.tensor([0, 0, 3, 3, 4, 7, 7], dtype=dtype)
    i = torch.tensor([0, 2, 0, 1, 3, 1, 2], dtype=dtype)
    x = -torch.rand(4, n, dtype=torch.float16)
    expected = spmm_max_reference(p, i, x)
    torch.testing.assert_close(op(p.npu(), i.npu(), x.npu()).cpu(),
                               expected, rtol=0, atol=0)


@pytest.mark.parametrize("m,k", [(0, 0), (0, 2), (1, 0), (5, 0), (5, 2)])
def test_empty(op, m, k):
    test_support.assert_empty_case(op, m, k)


def test_special_values(op):
    x = torch.tensor([[-float("inf"), -65504, float("nan"), 1, -2],
                      [-float("inf"), float("inf"), 4, float("nan"), -1]],
                     dtype=torch.float16)
    p, i = torch.tensor([0, 2, 4, 5]), torch.tensor([0, 1, 1, 0, 0])
    torch.testing.assert_close(op(p.npu(), i.npu(), x.npu()).cpu(),
                               spmm_max_reference(p, i, x), equal_nan=True,
                               rtol=0, atol=0)


def test_strides_out_and_repetition(op):
    p = torch.tensor([0, 99, 2, 99, 3, 99], device="npu")[::2]
    i = torch.tensor([0, 99, 1, 99, 0, 99], device="npu")[::2]
    x = torch.randn(17, 2, device="npu", dtype=torch.float16).t()
    out = torch.empty(2, 17, device="npu", dtype=torch.float16)
    expected = spmm_max_reference(p.cpu(), i.cpu(), x.cpu())
    for _ in range(3):
        if op(p, i, x, out).data_ptr() != out.data_ptr():
            raise AssertionError("operator did not return the supplied out tensor")
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="contiguous"):
        op(p, i, x, torch.empty(17, 2, device="npu", dtype=torch.float16).t())


def test_multiple_batches(op):
    torch.manual_seed(42)
    p = torch.tensor([0, 10001, 10001, 10002])
    i = torch.randint(0, 32, (10002,))
    x = torch.randn(32, 33, dtype=torch.float16)
    torch.testing.assert_close(op(p.npu(), i.npu(), x.npu()).cpu(),
                               spmm_max_reference(p, i, x), rtol=0, atol=0)


@pytest.mark.parametrize("p,i", test_support.SPMM_BAD_CSR_CASES)
def test_bad_csr(op, p, i):
    test_support.assert_bad_csr(op, p, i)


@pytest.mark.parametrize(
    "case", [case for case in test_support.SPMM_BAD_METADATA_CASES
             if case != "large_dim"])
def test_bad_metadata(op, case):
    test_support.assert_bad_metadata(op, case)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("batches,features", test_support.SPMM_BATCH_CASES)
def test_bspmm(dtype, batches, features):
    test_support.assert_bspmm_case(
        "max", spmm_max_reference, (dtype, batches, features), (0, 0))


def test_bspmm_empty_batch():
    from ops_gnn import bspmm
    ptr = torch.tensor([0, 0, 0], device="npu")
    idx = torch.empty(0, dtype=torch.int64, device="npu")
    x = torch.empty((4, 0, 17), dtype=torch.float16, device="npu")
    got = bspmm(ptr, idx, x, reduce="max")
    if tuple(got.shape) != (2, 0, 17):
        raise AssertionError(f"unexpected shape {tuple(got.shape)}")


def test_bspmm_special_values():
    test_support.assert_bspmm_special_values(
        "max", spmm_max_reference, 0, 0)


def test_wide_features_are_supported(op):
    features = 2 ** 20
    ptr = torch.tensor([0, 1], device="npu")
    idx = torch.tensor([0], device="npu")
    x = torch.randn(1, features, dtype=torch.float16, device="npu")
    torch.testing.assert_close(op(ptr, idx, x).cpu(), x.cpu(), rtol=0, atol=0)


def test_stream(op):
    test_support.assert_stream(op)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_large_random_graph_reference(op, dtype):
    test_support.assert_large_random_graph(op, spmm_max_reference, dtype, 0, 0)

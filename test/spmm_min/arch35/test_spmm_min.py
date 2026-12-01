# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""``spmm`` with ``reduce="min"`` on the arch35 build.

The 950 kernel propagates a NaN message like ``torch.min`` does, and rows without
edges reduce to zero. Features are not bounded by the arch22 UB staging limit.
The architecture-independent contracts (non-contiguous ``indptr``/features,
``out=`` reuse, empty batches, 2^20-wide features) are covered once in
``test/spmm/arch35`` and ``test/spmm_max/arch35``; this suite keeps the
``min``-specific reductions and the shared validation helpers.
"""
import os
import runpy
from pathlib import Path

import pytest
import torch

import conftest as test_support

spmm_min_reference = runpy.run_path(
    Path(__file__).with_name("golden.py"))["spmm_min_reference"]


@pytest.fixture
def op():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    torch.npu.set_device(int(os.environ.get("NPU_DEVICE_ID", "0")))
    from ops_gnn import spmm
    return lambda indptr, indices, x, out=None: spmm(
        indptr, indices, x, reduce="min", out=out)


def test_reference():
    x = torch.tensor([[float("inf"), -2], [-3, float("nan")]],
                     dtype=torch.float16)
    ptr = torch.tensor([0, 0, 1, 3, 3])
    idx = torch.tensor([0, 0, 1])
    expected = torch.tensor([[0, 0], [float("inf"), -2],
                             [-3, float("nan")], [0, 0]], dtype=torch.float16)
    torch.testing.assert_close(spmm_min_reference(ptr, idx, x), expected,
                               equal_nan=True)


@pytest.mark.parametrize("n", [1, 15, 16, 17, 31, 32, 33, 127, 1024])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_features(op, n, dtype):
    p = torch.tensor([0, 0, 3, 4], dtype=dtype)
    i = torch.tensor([0, 2, 1, 2], dtype=dtype)
    x = torch.arange(3 * n, dtype=torch.float16).reshape(3, n) - 20
    expected = spmm_min_reference(p, i, x)
    torch.testing.assert_close(op(p.npu(), i.npu(), x.npu()).cpu(), expected,
                               rtol=0, atol=0)


@pytest.mark.parametrize("m,k", [(0, 0), (0, 2), (1, 0), (5, 0), (5, 2)])
def test_empty(op, m, k):
    test_support.assert_empty_case(op, m, k)


def test_special_values_and_out(op):
    test_support.assert_special_values_and_out(op, spmm_min_reference)


@pytest.mark.parametrize(
    "kind,case",
    [("csr", case) for case in test_support.SPMM_BAD_CSR_CASES] +
    [("meta", case) for case in test_support.SPMM_BAD_METADATA_CASES
     if case != "large_dim"])
def test_bad_inputs(op, kind, case):
    if kind == "csr":
        test_support.assert_bad_csr(op, case[0], case[1])
    else:
        test_support.assert_bad_metadata(op, case)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("batches,features", test_support.SPMM_BATCH_CASES)
def test_bspmm(dtype, batches, features):
    test_support.assert_bspmm_case(
        "min", spmm_min_reference, (dtype, batches, features), (0, 0))


def test_stream(op):
    test_support.assert_stream(op)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_large_random_graph_reference(op, dtype):
    test_support.assert_large_random_graph(op, spmm_min_reference, dtype, 0, 0)

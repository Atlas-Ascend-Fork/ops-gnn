# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import os

import pytest
import torch

import ops_gnn

DEVICE_ID = int(os.environ.get("NPU_DEVICE_ID", "0"))


@pytest.fixture(scope="module", autouse=True)
def _select_npu_device():
    if hasattr(torch, "npu"):
        torch.npu.set_device(DEVICE_ID)


@pytest.mark.parametrize("num_edges", [2.9, 2.0, "4", None])
def test_ptr2ind_rejects_non_integer_num_edges(num_edges):
    ptr = torch.tensor([0, 1, 3], dtype=torch.int64)
    with pytest.raises(TypeError):
        ops_gnn.ptr2ind(ptr, num_edges)


def test_ptr2ind_basic():
    ptr = torch.tensor([0, 0, 2, 3], dtype=torch.int64, device="npu")
    out = ops_gnn.ptr2ind(ptr, 3)
    torch.npu.synchronize()
    expected = torch.tensor([1, 1, 2], dtype=torch.int64, device="npu")
    assert out.device.type == "npu"
    torch.testing.assert_close(out.cpu(), expected.cpu())


@pytest.mark.parametrize("num_rows", [3, 257, 1025])
def test_ind2ptr_roundtrip(num_rows):
    counts = torch.arange(num_rows, dtype=torch.int64) % 5
    indices = torch.arange(num_rows).repeat_interleave(counts)
    expected = torch.cat((torch.zeros(1, dtype=torch.int64), counts.cumsum(0)))
    pointers = ops_gnn.ind2ptr(indices.npu(), num_rows)
    torch.testing.assert_close(pointers.cpu(), expected, rtol=0, atol=0)
    restored = ops_gnn.ptr2ind(pointers, indices.numel())
    torch.testing.assert_close(restored.cpu(), indices, rtol=0, atol=0)

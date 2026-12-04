# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import os
import re
import runpy
from pathlib import Path

import pytest
import torch


spmm_mul_sum_reference = runpy.run_path(
    Path(__file__).with_name("golden.py"))["spmm_mul_sum_reference"]

HALF_TOLERANCE = dict(rtol=1e-2, atol=1e-2)
FLOAT_TOLERANCE = dict(rtol=1e-6, atol=1e-5)


@pytest.fixture
def dispatch():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    torch.npu.set_device(int(os.environ.get("NPU_DEVICE_ID", "0")))
    from ops_gnn import _pybind

    if getattr(_pybind, "spmm_mul_sum_csr", None) is None:
        pytest.skip("spmm_mul_sum_csr is not bound in this build")

    from ops_gnn import bspmm, spmm

    def spmm_mul_sum(ptr, idx, x, edge, out=None):
        return spmm(ptr, idx, x, op="mul", reduce="sum", rhs=edge, out=out)

    def bspmm_mul_sum(ptr, idx, x, edge, out=None):
        return bspmm(ptr, idx, x, op="mul", reduce="sum", rhs=edge, out=out)

    return spmm_mul_sum, bspmm_mul_sum


def test_reference():
    ptr = torch.tensor([0, 0, 1, 3, 3])
    idx = torch.tensor([0, 0, 1])
    x = torch.tensor([[1, -2], [3, 4]], dtype=torch.float16)
    edge = torch.tensor([[2, 1], [0.5, 2], [1, -1]], dtype=torch.float16)
    expected = torch.tensor([[0, 0], [2, -2], [3.5, -8], [0, 0]],
                            dtype=torch.float16)
    torch.testing.assert_close(spmm_mul_sum_reference(ptr, idx, x, edge),
                               expected, rtol=0, atol=0)


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("n", [1, 15, 16, 17, 31, 32, 33, 127, 1024])
def test_features(dispatch, n, index_dtype):
    spmm_mul_sum, _ = dispatch
    ptr = torch.tensor([0, 0, 3, 4], dtype=index_dtype)
    idx = torch.tensor([0, 2, 1, 2], dtype=index_dtype)
    x = ((torch.arange(3 * n).reshape(3, n) % 7) - 3).to(torch.float16)
    edge = ((torch.arange(4 * n).reshape(4, n) % 5) - 2).to(torch.float16)
    expected = spmm_mul_sum_reference(ptr, idx, x, edge)
    got = spmm_mul_sum(ptr.npu(), idx.npu(), x.npu(), edge.npu())
    torch.testing.assert_close(got.cpu(), expected, **HALF_TOLERANCE)


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_float32(dispatch, index_dtype):
    spmm_mul_sum, _ = dispatch
    ptr = torch.tensor([0, 2, 2, 5], dtype=index_dtype)
    idx = torch.tensor([0, 2, 1, 0, 2], dtype=index_dtype)
    x = torch.randn(3, 33)
    edge = torch.randn(5, 33)
    expected = spmm_mul_sum_reference(ptr, idx, x, edge)
    got = spmm_mul_sum(ptr.npu(), idx.npu(), x.npu(), edge.npu())
    assert got.dtype == torch.float32
    torch.testing.assert_close(got.cpu(), expected, **FLOAT_TOLERANCE)


@pytest.mark.parametrize("rows,sources", [(0, 0), (0, 2), (1, 0), (5, 0), (5, 2)])
def test_empty(dispatch, rows, sources):
    spmm_mul_sum, _ = dispatch
    ptr = torch.zeros(rows + 1, dtype=torch.int64)
    idx = torch.empty(0, dtype=torch.int64)
    x = torch.empty(sources, 17, dtype=torch.float16)
    edge = torch.empty(0, 17, dtype=torch.float16)
    got = spmm_mul_sum(ptr.npu(), idx.npu(), x.npu(), edge.npu())
    assert got.shape == (rows, 17)
    assert torch.equal(got.cpu(), torch.zeros(rows, 17, dtype=torch.float16))


def test_special_values(dispatch):
    spmm_mul_sum, _ = dispatch
    ptr = torch.tensor([0, 2, 3, 3])
    idx = torch.tensor([0, 1, 2])
    x = torch.tensor([[float("inf"), float("nan"), 2.0],
                      [-float("inf"), 3.0, float("nan")],
                      [0.0, 1.0, -1.0]], dtype=torch.float16)
    edge = torch.tensor([[0.0, 1.0, 2.0],
                         [2.0, 1.0, 1.0],
                         [float("inf"), 0.0, 1.0]], dtype=torch.float16)
    expected = spmm_mul_sum_reference(ptr, idx, x, edge)
    got = spmm_mul_sum(ptr.npu(), idx.npu(), x.npu(), edge.npu())
    torch.testing.assert_close(got.cpu(), expected, **HALF_TOLERANCE,
                               equal_nan=True)


def test_out_and_strided_inputs(dispatch):
    spmm_mul_sum, _ = dispatch
    ptr = torch.tensor([0, 99, 2, 99, 3, 99], device="npu")[::2]
    idx = torch.tensor([0, 99, 1, 99, 0, 99], device="npu")[::2]
    backing = torch.arange(34, device="npu", dtype=torch.float16)
    x = backing.reshape(17, 2).t()
    edge = torch.arange(51, device="npu", dtype=torch.float16).reshape(17, 3).t()
    out = torch.empty(2, 17, device="npu", dtype=torch.float16)
    expected = spmm_mul_sum_reference(ptr.cpu(), idx.cpu(), x.cpu(), edge.cpu())
    for _ in range(10):
        got = spmm_mul_sum(ptr, idx, x, edge, out)
        assert got.data_ptr() == out.data_ptr()
        torch.testing.assert_close(got.cpu(), expected, **HALF_TOLERANCE)
    with pytest.raises(RuntimeError, match="contiguous"):
        spmm_mul_sum(ptr, idx, x, edge,
                     torch.empty(17, 2, device="npu", dtype=torch.float16).t())


def test_long_rows(dispatch):
    spmm_mul_sum, _ = dispatch
    ptr = torch.tensor([0, 10001, 10001, 10002])
    idx = torch.arange(10002) % 32
    x = ((torch.arange(32 * 33).reshape(32, 33) % 5) - 2).to(torch.float16)
    edge = ((torch.arange(10002 * 33).reshape(10002, 33) % 3) - 1).to(torch.float16)
    expected = spmm_mul_sum_reference(ptr, idx, x, edge)
    got = spmm_mul_sum(ptr.npu(), idx.npu(), x.npu(), edge.npu())
    torch.testing.assert_close(got.cpu(), expected, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("batches,features", [(1, 1), (2, 17), (3, 33)])
def test_bspmm(dispatch, index_dtype, batches, features):
    _, bspmm_mul_sum = dispatch
    ptr = torch.tensor([0, 0, 3, 4], dtype=index_dtype)
    idx = torch.tensor([0, 2, 1, 2], dtype=index_dtype)
    base = (torch.arange(3 * features * batches).reshape(
        3, batches, features) % 7) - 3
    edge_base = (torch.arange(4 * features * batches).reshape(
        4, batches, features) % 5) - 2
    x = base.to(torch.float16)
    edge = edge_base.to(torch.float16)
    expected = spmm_mul_sum_reference(ptr, idx, x, edge)
    got = bspmm_mul_sum(ptr.npu(), idx.npu(), x.npu(), edge.npu())
    assert got.shape == (3, batches, features)
    torch.testing.assert_close(got.cpu(), expected, **HALF_TOLERANCE)


def test_bspmm_empty_batch(dispatch):
    _, bspmm_mul_sum = dispatch
    ptr = torch.tensor([0, 0, 0], device="npu")
    idx = torch.empty(0, dtype=torch.int64, device="npu")
    x = torch.empty((4, 0, 17), dtype=torch.float16, device="npu")
    edge = torch.empty((0, 0, 17), dtype=torch.float16, device="npu")
    got = bspmm_mul_sum(ptr, idx, x, edge)
    assert got.shape == (2, 0, 17)


BAD_CSR_CASES = [
    ([1, 1], [0]), ([0, 2], [0]), ([0, 2, 1, 2], [0, 0]),
    ([0, -1, 1], [0]), ([0, 1], [-1]), ([0, 1], [2]),
]


@pytest.mark.parametrize("ptr_values,index_values", BAD_CSR_CASES)
def test_bad_csr(dispatch, ptr_values, index_values):
    spmm_mul_sum, _ = dispatch
    with pytest.raises(RuntimeError, match="spmm"):
        spmm_mul_sum(torch.tensor(ptr_values, device="npu"),
                     torch.tensor(index_values, device="npu"),
                     torch.ones(2, 17, dtype=torch.float16, device="npu"),
                     torch.ones(2, 17, dtype=torch.float16, device="npu"))


def test_bad_metadata(dispatch):
    spmm_mul_sum, _ = dispatch
    ptr = torch.tensor([0, 1, 2], device="npu")
    idx = torch.tensor([0, 1], device="npu")
    x = torch.ones(2, 17, device="npu", dtype=torch.float16)
    edge = torch.ones(2, 17, device="npu", dtype=torch.float16)

    with pytest.raises(RuntimeError, match="edge.size\\(0\\)"):
        spmm_mul_sum(ptr, idx, x, edge[:1])
    with pytest.raises(RuntimeError, match="same dtype"):
        spmm_mul_sum(ptr, idx, x, edge.float())
    with pytest.raises(RuntimeError, match="rank"):
        spmm_mul_sum(ptr, idx, x, edge.unsqueeze(0).unsqueeze(0))
    with pytest.raises(RuntimeError, match="one-dimensional"):
        spmm_mul_sum(ptr.unsqueeze(0), idx, x, edge)
    with pytest.raises(RuntimeError, match="out must match"):
        spmm_mul_sum(ptr, idx, x, edge,
                     torch.empty(1, 17, device="npu", dtype=torch.float16))
    with pytest.raises(RuntimeError, match="out must match"):
        spmm_mul_sum(ptr, idx, x, edge, x.float())
    with pytest.raises(RuntimeError, match="alias"):
        spmm_mul_sum(ptr, idx, x, edge, x)
    with pytest.raises(RuntimeError, match="require gradients"):
        spmm_mul_sum(ptr, idx, x, edge,
                     torch.empty(2, 17, device="npu", dtype=torch.float16,
                                 requires_grad=True))


def test_broadcast_fallback():
    """Broadcast rhs cannot use the fused kernel and stays on the tensor path."""
    from ops_gnn import spmm
    ptr = torch.tensor([0, 2, 3], device="npu")
    idx = torch.tensor([0, 2, 1], device="npu")
    x = torch.arange(3 * 5, dtype=torch.float16, device="npu").reshape(3, 5)
    scale = torch.tensor([[1.0], [2.0], [3.0]], dtype=torch.float16,
                         device="npu")
    got = spmm(ptr, idx, x, op="mul", reduce="sum", rhs=scale)
    messages = x.cpu()[idx.cpu()] * scale.cpu()
    rows = torch.repeat_interleave(torch.arange(2), torch.tensor([2, 1]))
    expected = torch.zeros(2, 5, dtype=torch.float16).index_add_(0, rows,
                                                                 messages)
    torch.testing.assert_close(got.cpu(), expected, **HALF_TOLERANCE)


def test_other_binary_ops_still_fallback(dispatch):
    spmm_mul_sum, _ = dispatch
    from ops_gnn import spmm
    ptr = torch.tensor([0, 2, 3], device="npu")
    idx = torch.tensor([0, 2, 1], device="npu")
    x = torch.arange(3 * 5, dtype=torch.float16, device="npu").reshape(3, 5)
    edge = torch.arange(3 * 5, dtype=torch.float16, device="npu").reshape(3, 5)
    got = spmm(ptr, idx, x, op="mul", reduce="mean", rhs=edge)
    messages = (x.cpu()[idx.cpu()].float() * edge.cpu().float())
    expected = torch.stack([messages[:2].mean(0), messages[2:].mean(0)]).half()
    torch.testing.assert_close(got.cpu(), expected, **HALF_TOLERANCE)


def test_stream(dispatch):
    spmm_mul_sum, _ = dispatch
    stream = torch.npu.Stream()
    ptr = torch.tensor([0, 1, 2], device="npu")
    idx = torch.tensor([1, 0], device="npu")
    x = torch.ones(2, 17, device="npu", dtype=torch.float16)
    edge = torch.full((2, 17), 3.0, device="npu", dtype=torch.float16)
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        x = x * -3
        result = spmm_mul_sum(ptr, idx, x, edge) + 2
    torch.npu.current_stream().wait_stream(stream)
    expected = torch.full((2, 17), -7, dtype=torch.float16)
    torch.testing.assert_close(result.cpu(), expected)


def test_ub_boundary(dispatch):
    spmm_mul_sum, _ = dispatch
    ptr = torch.tensor([0, 1], device="npu")
    idx = torch.tensor([0], device="npu")
    with pytest.raises(RuntimeError, match="UB limit") as error:
        spmm_mul_sum(ptr, idx, torch.empty(1, 2**20, dtype=torch.float16,
                                           device="npu"),
                     torch.empty(1, 2**20, dtype=torch.float16, device="npu"))
    limit = int(re.search(r"UB limit (\d+)", str(error.value)).group(1))
    for size in (limit - 1, limit):
        x = torch.randn(1, size, dtype=torch.float16, device="npu")
        edge = torch.randn(1, size, dtype=torch.float16, device="npu")
        torch.testing.assert_close(spmm_mul_sum(ptr, idx, x, edge).cpu(),
                                   (x.cpu() * edge.cpu()), **HALF_TOLERANCE)
    with pytest.raises(RuntimeError, match="UB limit"):
        spmm_mul_sum(ptr, idx, torch.empty(1, limit + 1, dtype=torch.float16,
                                           device="npu"),
                     torch.empty(1, limit + 1, dtype=torch.float16, device="npu"))


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_large_random_graph(dispatch, index_dtype):
    spmm_mul_sum, _ = dispatch
    generator = torch.Generator().manual_seed(42)
    destinations = torch.randint(1000, (5000,), generator=generator)
    ptr = torch.cat([
        torch.zeros(1, dtype=torch.long),
        torch.bincount(destinations, minlength=1000).cumsum(0),
    ]).to(index_dtype)
    idx = torch.randint(1000, (5000,), generator=generator).to(index_dtype)
    x = torch.rand(1000, 64, generator=generator).half()
    edge = torch.rand(5000, 64, generator=generator).half()
    expected = spmm_mul_sum_reference(ptr, idx, x, edge)
    got = spmm_mul_sum(ptr.npu(), idx.npu(), x.npu(), edge.npu())
    torch.testing.assert_close(got.cpu(), expected, **HALF_TOLERANCE)

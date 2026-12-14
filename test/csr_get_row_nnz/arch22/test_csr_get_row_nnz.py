# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""csr_get_row_nnz tests for arch22 (dav-2201).

Covers the golden semantics and the edge matrix: repeated/unsorted ids, ids
outside the matrix, empty queries, unaligned lengths, non-contiguous inputs, the
multi-core range and input validation.
"""

import os
import runpy
from pathlib import Path

import pytest
import torch

_GOLDEN = runpy.run_path(Path(__file__).with_name("golden.py"))
csr_get_row_nnz_reference = _GOLDEN["csr_get_row_nnz_reference"]


def _device() -> torch.device:
    return torch.device(f"npu:{int(os.environ.get('NPU_DEVICE_ID', '0'))}")


@pytest.fixture(autouse=True)
def _drain_device():
    yield
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.synchronize()


@pytest.fixture(scope="module")
def op():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    torch.npu.set_device(_device())
    from ops_gnn import csr_get_row_nnz
    return csr_get_row_nnz


def _indptr(num_rows: int, seed: int, dtype=torch.int64) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    degrees = torch.randint(0, 7, (num_rows,), generator=generator, dtype=torch.int64)
    return torch.cat([torch.zeros(1, dtype=torch.int64), degrees.cumsum(0)]).to(dtype)


def _assert_equal(got: torch.Tensor, expected: torch.Tensor):
    if got.shape != expected.shape:
        raise AssertionError(f"shape mismatch: got {tuple(got.shape)}, "
                             f"expected {tuple(expected.shape)}")
    if got.dtype != expected.dtype:
        raise AssertionError(f"dtype mismatch: got {got.dtype}, expected {expected.dtype}")
    torch.testing.assert_close(got.detach().cpu(), expected, rtol=0, atol=0)


def _strided_copy(tensor: torch.Tensor, stride: int) -> torch.Tensor:
    """A non-contiguous view of ``tensor`` with gaps between its elements."""
    padded = torch.empty(tensor.numel() * stride, dtype=tensor.dtype, device=tensor.device)
    padded[::stride] = tensor
    view = padded[::stride]
    if view.is_contiguous():
        raise AssertionError("the helper must produce a non-contiguous view")
    return view


@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("num_rows,rows", [
    (32, [0, 1, 5, 31]),
    (1, [0]),
    (17, [16, 0, 9, 3]),
    (5, [5, 6, 100, -1, 0]),                 # ids outside the matrix -> 0
])
def test_csr_get_row_nnz_basic(op, idtype, num_rows, rows):
    dev = _device()
    indptr = _indptr(num_rows, 1, idtype).to(dev)
    ids = torch.tensor(rows, dtype=idtype, device=dev)
    _assert_equal(op(indptr, ids), csr_get_row_nnz_reference(indptr, ids))


def test_csr_get_row_nnz_all_rows(op):
    dev = _device()
    num_rows = 4096
    indptr = _indptr(num_rows, 2).to(dev)
    ids = torch.arange(num_rows, dtype=torch.int64, device=dev)
    _assert_equal(op(indptr, ids), csr_get_row_nnz_reference(indptr, ids))


def test_csr_get_row_nnz_repeated_and_unsorted(op):
    dev = _device()
    indptr = _indptr(64, 3).to(dev)
    ids = torch.tensor([7, 3, 7, 63, 0, 3, 62, 7], dtype=torch.int64, device=dev)
    _assert_equal(op(indptr, ids), csr_get_row_nnz_reference(indptr, ids))


def test_csr_get_row_nnz_empty_query(op):
    dev = _device()
    indptr = _indptr(8, 4).to(dev)
    ids = torch.empty(0, dtype=torch.int64, device=dev)
    _assert_equal(op(indptr, ids), csr_get_row_nnz_reference(indptr, ids))


def test_csr_get_row_nnz_empty_matrix(op):
    dev = _device()
    indptr = torch.tensor([0], dtype=torch.int32, device=dev)
    ids = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    _assert_equal(op(indptr, ids), csr_get_row_nnz_reference(indptr, ids))


@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
def test_csr_get_row_nnz_non_contiguous(op, idtype):
    """Both inputs may be strided views; the host copies them before launch."""
    dev = _device()
    num_rows = 96
    indptr = _strided_copy(_indptr(num_rows, 7, idtype).to(dev), 2)
    ids = _strided_copy(
        torch.arange(-3, num_rows + 3, dtype=idtype, device=dev), 3)
    _assert_equal(op(indptr, ids), csr_get_row_nnz_reference(indptr, ids))


def test_csr_get_row_nnz_multi_core_range(op):
    """A long query crosses several AIV ranges and the UB flush boundary."""
    dev = _device()
    num_rows = 200000
    indptr = _indptr(num_rows, 5).to(dev)
    generator = torch.Generator().manual_seed(6)
    ids = torch.randint(0, num_rows * 2, (num_rows + 37,), generator=generator,
                        dtype=torch.int64).to(dev)
    _assert_equal(op(indptr, ids), csr_get_row_nnz_reference(indptr, ids))


def test_rejects_cpu_input(op):
    with pytest.raises(RuntimeError, match="NPU"):
        op(torch.tensor([0, 1], dtype=torch.int64),
           torch.tensor([0], dtype=torch.int64))


def test_rejects_mixed_dtype(op):
    dev = _device()
    indptr = torch.tensor([0, 1], dtype=torch.int64, device=dev)
    ids = torch.tensor([0], dtype=torch.int32, device=dev)
    with pytest.raises(RuntimeError, match="share one int32 or int64 dtype"):
        op(indptr, ids)


def test_rejects_rank(op):
    dev = _device()
    indptr = torch.zeros((2, 2), dtype=torch.int64, device=dev)
    ids = torch.zeros(1, dtype=torch.int64, device=dev)
    with pytest.raises(RuntimeError, match="1-D"):
        op(indptr, ids)


def test_rejects_empty_indptr(op):
    dev = _device()
    indptr = torch.empty(0, dtype=torch.int64, device=dev)
    ids = torch.zeros(1, dtype=torch.int64, device=dev)
    with pytest.raises(RuntimeError, match="at least one boundary"):
        op(indptr, ids)

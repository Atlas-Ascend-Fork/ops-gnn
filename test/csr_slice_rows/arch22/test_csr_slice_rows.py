# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""csr_slice_rows tests for arch22 (dav-2201).

Covers both entry forms (row list / contiguous range), the edge-id fallback for
``data``, repeated and out-of-range rows, empty selections, unaligned sizes and
input validation.
"""

import os
import runpy
from pathlib import Path

import pytest
import torch

_GOLDEN = runpy.run_path(Path(__file__).with_name("golden.py"))
range_reference = _GOLDEN["csr_slice_rows_range_reference"]
list_reference = _GOLDEN["csr_slice_rows_list_reference"]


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
    from ops_gnn import csr_slice_rows
    return csr_slice_rows


def _matrix(num_rows, seed, dtype=torch.int64, num_cols=13, max_degree=6):
    generator = torch.Generator().manual_seed(seed)
    degrees = torch.randint(0, max_degree + 1, (num_rows,), generator=generator,
                            dtype=torch.int64)
    indptr = torch.cat([torch.zeros(1, dtype=torch.int64), degrees.cumsum(0)])
    nnz = int(indptr[-1])
    indices = torch.randint(0, num_cols, (nnz,), generator=generator, dtype=torch.int64)
    return indptr.to(dtype), indices.to(dtype)


def _assert_triple(got, expected):
    for value, want in zip(got, expected):
        assert value.shape == want.shape
        assert value.dtype == want.dtype
        torch.testing.assert_close(value.detach().cpu(), want, rtol=0, atol=0)


@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("start,end", [(0, 8), (3, 3), (5, 32), (0, 0), (31, 32)])
def test_csr_slice_rows_range(op, idtype, start, end):
    dev = _device()
    indptr, indices = _matrix(32, 1, idtype)
    _assert_triple(op(indptr.to(dev), indices.to(dev), start=start, end=end),
                   range_reference(indptr, indices, start, end))


@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("start,end", [(2, 20), (0, 32)])
def test_csr_slice_rows_range_with_data(op, idtype, start, end):
    dev = _device()
    indptr, indices = _matrix(32, 2, idtype)
    data = torch.arange(indices.numel(), dtype=idtype) * 3 + 1
    _assert_triple(op(indptr.to(dev), indices.to(dev), start=start, end=end,
                      data=data.to(dev)),
                   range_reference(indptr, indices, start, end, data))


@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("rows", [
    [0, 1, 2, 3],
    [7, 3, 7, 31, 0, 3],
    [31, 32, 100, -1, 0],
    [],
])
def test_csr_slice_rows_list(op, idtype, rows):
    dev = _device()
    indptr, indices = _matrix(32, 3, idtype)
    ids = torch.tensor(rows, dtype=idtype, device=dev)
    _assert_triple(op(indptr.to(dev), indices.to(dev), ids),
                   list_reference(indptr, indices, ids))


@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
def test_csr_slice_rows_list_with_data(op, idtype):
    dev = _device()
    indptr, indices = _matrix(40, 4, idtype)
    data = torch.arange(indices.numel(), dtype=idtype)
    ids = torch.tensor([9, 0, 9, 39, 12], dtype=idtype, device=dev)
    _assert_triple(op(indptr.to(dev), indices.to(dev), ids, data=data.to(dev)),
                   list_reference(indptr, indices, ids, data))


def test_csr_slice_rows_list_all_rows(op):
    dev = _device()
    indptr, indices = _matrix(4096, 5)
    ids = torch.arange(4096, dtype=torch.int64, device=dev)
    _assert_triple(op(indptr.to(dev), indices.to(dev), ids),
                   list_reference(indptr, indices, ids))


def test_rejects_bad_range(op):
    dev = _device()
    indptr, indices = _matrix(8, 6)
    with pytest.raises(RuntimeError, match="must lie inside"):
        op(indptr.to(dev), indices.to(dev), start=4, end=3)
    with pytest.raises(RuntimeError, match="must lie inside"):
        op(indptr.to(dev), indices.to(dev), start=0, end=9)


def test_rejects_mixed_dtype(op):
    dev = _device()
    indptr, indices = _matrix(8, 7)
    row_ids = torch.tensor([0], dtype=torch.int64, device=dev)
    with pytest.raises(RuntimeError, match="share one int32 or int64 dtype"):
        op(indptr.to(dev), indices.to(torch.int32).to(dev), row_ids)


def test_rejects_bad_data_length(op):
    dev = _device()
    indptr, indices = _matrix(8, 8)
    row_ids = torch.tensor([0], dtype=torch.int64, device=dev)
    with pytest.raises(RuntimeError, match="one value per stored entry"):
        op(indptr.to(dev), indices.to(dev), row_ids,
           data=torch.zeros(1, dtype=torch.int64, device=dev))


def test_rejects_cpu_input(op):
    indptr, indices = _matrix(8, 9)
    with pytest.raises(RuntimeError, match="NPU"):
        op(indptr, indices, torch.tensor([0], dtype=torch.int64))


def test_rejects_ambiguous_arguments(op):
    with pytest.raises(ValueError, match="either rows or start/end"):
        op(None, None, torch.tensor([0]), start=0, end=1)


@pytest.mark.parametrize("indptr,indices", [
    ([1, 3], [0, 1]),                 # does not start at zero
    ([0, 5], [0, 1, 2]),              # ends past the stored entries
    ([0, 3, 2, 5], [0, 1, 2, 3, 4]),  # decreasing boundary
])
def test_rejects_bad_csr_metadata(op, indptr, indices):
    dev = _device()
    bounds = torch.tensor(indptr, dtype=torch.int64, device=dev)
    columns = torch.tensor(indices, dtype=torch.int64, device=dev)
    row_ids = torch.tensor([0], dtype=torch.int64, device=dev)
    with pytest.raises(RuntimeError, match="indptr must"):
        op(bounds, columns, row_ids)
    with pytest.raises(RuntimeError, match="indptr must"):
        op(bounds, columns, start=0, end=1)


def test_csr_slice_rows_repeated_rows_exceed_nnz(op):
    """Repeated rows may produce more entries than the matrix nnz."""
    dev = _device()
    indptr = torch.tensor([0, 2, 3, 3, 4], dtype=torch.int64, device=dev)
    indices = torch.tensor([7, 8, 9, 1], dtype=torch.int64, device=dev)
    row_ids = torch.zeros(8, dtype=torch.int64, device=dev)
    got = op(indptr, indices, row_ids)
    for value, want in zip(got, list_reference(indptr, indices, row_ids)):
        _assert_triple((value,), (want,))
    assert got[0].numel() == 9 and got[1].numel() == 16


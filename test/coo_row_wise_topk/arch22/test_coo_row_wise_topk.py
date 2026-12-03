# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Tests for coo_row_wise_topk on Ascend A2/A3."""
import os

import pytest
import torch


@pytest.fixture
def ops():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    torch.npu.set_device(int(os.environ.get("NPU_DEVICE_ID", "0")))
    from ops_gnn import coo_row_wise_topk, csr_row_wise_topk
    return coo_row_wise_topk, csr_row_wise_topk


def make_coo(dtype=torch.int32, num_nodes=40, nnz=60, seed=7):
    gen = torch.Generator().manual_seed(seed)
    row = torch.randint(0, num_nodes, (nnz,), generator=gen).to(dtype)
    col = torch.randint(0, num_nodes, (nnz,), generator=gen).to(dtype)
    weight = torch.rand(nnz, generator=gen)
    perm = torch.randperm(nnz, generator=gen)
    return row[perm], col[perm], weight[perm]


def build_csr(row, col, num_rows):
    perm = torch.argsort(row, stable=True)
    sr = row[perm]
    counts = torch.zeros(num_rows, dtype=torch.int64)
    counts.scatter_add_(0, sr.long(), torch.ones_like(sr, dtype=torch.int64))
    ptr = torch.cat([torch.zeros(1, dtype=torch.int64), counts.cumsum(0)]).to(row.dtype)
    return ptr, col[perm], perm.to(row.dtype)


def infer_num_rows(row, rows):
    n = 0
    if row.numel():
        n = max(n, int(row.max()) + 1)
    if rows.numel():
        n = max(n, int(rows.max()) + 1)
    return n


def as_sets(r, c, d):
    out = {}
    for rr, cc, dd in zip(r.tolist(), c.tolist(), d.tolist()):
        out.setdefault(rr, set()).add((cc, dd))
    return out


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("k,ascending", [(-1, False), (0, False), (1, False),
                                         (3, False), (3, True), (10, False)])
def test_topk_modes(ops, dtype, k, ascending):
    coo_op, csr_op = ops
    row, col, weight = make_coo(dtype)
    rows = torch.tensor([0, 5, 9, 39], dtype=dtype)
    num_rows = infer_num_rows(row, rows)
    ptr, indices, eid = build_csr(row, col, num_rows)
    out = coo_op(row.npu(), col.npu(), rows.npu(), k, weight.npu(), ascending)
    ref = csr_op(ptr.npu(), indices.npu(), rows.npu(), k, weight.npu(), ascending, eid.npu())
    assert as_sets(*out) == as_sets(ref[0], ref[1], ref[2])
    assert out[0].dtype == dtype


def test_int_weight(ops):
    coo_op, csr_op = ops
    row, col, weight = make_coo()
    rows = torch.tensor([0, 5, 9], dtype=torch.int32)
    num_rows = infer_num_rows(row, rows)
    ptr, indices, eid = build_csr(row, col, num_rows)
    w = (weight * 100).to(torch.int32)
    out = coo_op(row.npu(), col.npu(), rows.npu(), 3, w.npu(), False)
    ref = csr_op(ptr.npu(), indices.npu(), rows.npu(), 3, w.npu(), False, eid.npu())
    assert as_sets(*out) == as_sets(ref[0], ref[1], ref[2])


def test_invalid_rows_are_empty(ops):
    coo_op, _ = ops
    row, col, weight = make_coo()
    rows = torch.tensor([-1, 999], dtype=torch.int32)
    out = coo_op(row.npu(), col.npu(), rows.npu(), -1, weight.npu())
    assert all(t.numel() == 0 for t in out)


def test_empty_inputs(ops):
    coo_op, _ = ops
    empty = torch.empty(0, dtype=torch.int32)
    rows = torch.tensor([0, 1], dtype=torch.int32)
    weight = torch.empty(0, dtype=torch.float32)
    out = coo_op(empty.npu(), empty.npu(), rows.npu(), 4, weight.npu())
    assert all(t.numel() == 0 for t in out)


def test_bad_weight_length(ops):
    coo_op, _ = ops
    row, col, weight = make_coo()
    rows = torch.tensor([0], dtype=torch.int32)
    with pytest.raises((ValueError, RuntimeError)):
        coo_op(row.npu(), col.npu(), rows.npu(), 2, weight[:-1].npu())


@pytest.mark.parametrize("weight", [None, [1.0]])
def test_non_tensor_weight(ops, weight):
    coo_op, _ = ops
    ids = torch.tensor([0], dtype=torch.int32).npu()
    with pytest.raises(TypeError, match="weight must be a Tensor"):
        coo_op(ids, ids, ids, 1, weight)

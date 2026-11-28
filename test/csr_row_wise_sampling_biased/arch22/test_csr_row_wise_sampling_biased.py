# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Tests for csr_row_wise_sampling_biased on Ascend A2/A3."""
import os
from dataclasses import dataclass

import pytest
import torch


@dataclass(frozen=True)
class _Graph:
    indptr: torch.Tensor
    indices: torch.Tensor
    rows: torch.Tensor
    tag_offset: torch.Tensor
    bias: torch.Tensor


def _clamp(v, deg):
    if v < 0:
        return 0
    return deg if v > deg else v


def _positive_locals(ptr, rid, tag_row, bias):
    begin, end = ptr[rid], ptr[rid + 1]
    deg = end - begin
    out = set()
    for t, w in enumerate(bias):
        if not (w > 0.0):  # negative and NaN are zero-weight buckets
            continue
        lo = _clamp(tag_row[t], deg)
        hi = _clamp(tag_row[t + 1], deg)
        if hi < lo:
            continue
        out.update(range(lo, hi))
    return out


def expected_counts(indptr, rows, tag_offset, bias, num_samples, replace):
    ptr = indptr.tolist()
    tags = tag_offset.tolist()
    counts = {}
    for rid in rows.tolist():
        if rid < 0 or rid >= len(ptr) - 1:
            counts[rid] = 0
            continue
        nnz = len(_positive_locals(ptr, rid, tags[rid], bias))
        if num_samples == -1:
            count = nnz
        elif num_samples == 0:
            count = 0
        elif replace:
            count = num_samples if nnz > 0 else 0
        else:
            count = min(num_samples, nnz)
        counts[rid] = count
    return counts


def _takes_all(num_samples, replace, allowed):
    if num_samples == -1:
        return True
    return not replace and num_samples >= len(allowed)


def check_result(out_rows, out_cols, out_data, graph, num_samples, replace,
                 data=None):
    indptr = graph.indptr
    indices = graph.indices
    rows = graph.rows
    tag_offset = graph.tag_offset
    bias = graph.bias
    r = out_rows.cpu().tolist()
    c = out_cols.cpu().tolist()
    d = out_data.cpu().tolist()
    csr_ptr = indptr.cpu().tolist()
    csr_idx = indices.cpu().tolist()
    tags = tag_offset.cpu().tolist()
    bias_l = bias.float().cpu().tolist()
    dat = None if data is None else data.cpu().tolist()
    counts = expected_counts(indptr, rows, tag_offset, bias_l, num_samples, replace)
    actual = {}
    seen = {}
    picked = {}
    for rr, cc, dd in zip(r, c, d):
        actual[rr] = actual.get(rr, 0) + 1
        assert 0 <= rr < len(csr_ptr) - 1, rr
        begin, end = csr_ptr[rr], csr_ptr[rr + 1]
        assert cc in csr_idx[begin:end], (rr, cc)
        if dat is None:
            eid = dd
        else:
            matches = [e for e in range(begin, end) if dat[e] == dd]
            assert matches, (rr, dd)
            eid = matches[0]
        local = eid - begin
        allowed = _positive_locals(csr_ptr, rr, tags[rr], bias_l)
        assert local in allowed, (rr, local, sorted(allowed))
        picked.setdefault(rr, set()).add(local)
        if not replace and num_samples != -1:
            assert local not in seen.setdefault(rr, set()), (rr, local)
            seen[rr].add(local)
    for rid, expected in counts.items():
        assert actual.get(rid, 0) == expected, (rid, actual.get(rid, 0), expected)
    for rr in actual:
        assert rr in counts, rr

    # select_all / no-replace-with-enough-fanout returns every positive edge.
    if dat is None:
        for rid, _ in counts.items():
            if rid < 0 or rid >= len(csr_ptr) - 1:
                continue
            allowed = _positive_locals(csr_ptr, rid, tags[rid], bias_l)
            if _takes_all(num_samples, replace, allowed):
                assert picked.get(rid, set()) == allowed, (rid, picked.get(rid), allowed)
    return counts



@pytest.fixture
def op():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    torch.npu.set_device(int(os.environ.get("NPU_DEVICE_ID", "0")))
    from ops_gnn import csr_row_wise_sampling_biased
    return csr_row_wise_sampling_biased


def make_graph(dtype=torch.int32, degrees=(8, 0, 6, 5), num_tags=3, seed=7):
    gen = torch.Generator().manual_seed(seed)
    ptr = [0]
    for degree in degrees:
        ptr.append(ptr[-1] + degree)
    idx = [int(torch.randint(0, 40, (1,), generator=gen)) for _ in range(ptr[-1])]
    values = list(range(ptr[-1]))
    tag_rows = []
    for degree in degrees:
        bounds = [0]
        for t in range(1, num_tags):
            bounds.append(min(degree, t * degree // num_tags))
        bounds.append(degree)
        tag_rows.append(bounds)
    tag_offset = torch.tensor(tag_rows, dtype=dtype)
    bias = torch.tensor([1.0, -0.5, 0.5, 0.25][:num_tags], dtype=torch.float32)
    return (torch.tensor(ptr, dtype=dtype), torch.tensor(idx, dtype=dtype),
            torch.tensor(values, dtype=dtype), tag_offset, bias)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("num_samples,replace", [(-1, False), (0, False), (1, False),
                                                  (3, False), (3, True), (20, False)])
def test_biased_modes(op, dtype, num_samples, replace):
    ptr, idx, _, tag, bias = make_graph(dtype)
    rows = torch.tensor([0, 1, 2, 3], dtype=dtype)
    out = op(ptr.npu(), idx.npu(), rows.npu(), num_samples, tag.npu(), bias.npu(),
             replace, seed=11)
    check_result(*out, _Graph(ptr, idx, rows, tag, bias), num_samples, replace)
    assert out[0].dtype == dtype


def test_with_data(op):
    ptr, idx, val, tag, bias = make_graph()
    rows = torch.tensor([0, 2, 3], dtype=ptr.dtype)
    out = op(ptr.npu(), idx.npu(), rows.npu(), 2, tag.npu(), bias.npu(), False,
             val.npu(), seed=1)
    check_result(*out, _Graph(ptr, idx, rows, tag, bias), 2, False, val)


def test_invalid_rows_are_empty(op):
    ptr, idx, _, tag, bias = make_graph()
    rows = torch.tensor([-1, 99, 1, 4], dtype=torch.int32)
    out = op(ptr.npu(), idx.npu(), rows.npu(), -1, tag.npu(), bias.npu(), seed=2)
    counts = check_result(*out, _Graph(ptr, idx, rows, tag, bias), -1, False)
    assert counts == {-1: 0, 99: 0, 1: 0, 4: 0}


def test_empty_rows_tensor(op):
    ptr, idx, _, tag, bias = make_graph()
    rows = torch.tensor([], dtype=ptr.dtype)
    out = op(ptr.npu(), idx.npu(), rows.npu(), 4, tag.npu(), bias.npu(), True, seed=3)
    assert all(t.numel() == 0 for t in out)


def test_zero_and_negative_bias(op):
    ptr, idx, _, tag, _ = make_graph(degrees=(6, 4, 0))
    rows = torch.tensor([0, 1, 2], dtype=torch.int32)
    bias = torch.tensor([0.0, -1.0, 0.0], dtype=torch.float32)
    out = op(ptr.npu(), idx.npu(), rows.npu(), 4, tag.npu(), bias.npu(), False, seed=4)
    counts = check_result(*out, _Graph(ptr, idx, rows, tag, bias), 4, False)
    assert counts == {0: 0, 1: 0, 2: 0}
    assert all(t.numel() == 0 for t in out)


def test_nan_bias_clamped(op):
    ptr, idx, _, tag, _ = make_graph(degrees=(6, 4, 5))
    rows = torch.tensor([0, 1, 2], dtype=torch.int32)
    bias = torch.tensor([1.0, float("nan"), 0.5], dtype=torch.float32)
    out = op(ptr.npu(), idx.npu(), rows.npu(), -1, tag.npu(), bias.npu(), False, seed=5)
    check_result(*out, _Graph(ptr, idx, rows, tag, bias), -1, False)


def test_large_degree(op):
    ptr, idx, _, tag, bias = make_graph(degrees=(1500, 4, 0, 900), num_tags=4, seed=9)
    rows = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    for num_samples, replace in [(-1, False), (100, False), (100, True)]:
        out = op(ptr.npu(), idx.npu(), rows.npu(), num_samples, tag.npu(),
                 bias.npu(), replace, seed=7)
        check_result(*out, _Graph(ptr, idx, rows, tag, bias), num_samples, replace)


def test_seed_is_reproducible(op):
    ptr, idx, _, tag, bias = make_graph(degrees=(20, 20, 20))
    rows = torch.tensor([0, 1, 2], dtype=torch.int32)
    first = op(ptr.npu(), idx.npu(), rows.npu(), 5, tag.npu(), bias.npu(), True, seed=123)
    second = op(ptr.npu(), idx.npu(), rows.npu(), 5, tag.npu(), bias.npu(), True, seed=123)
    for a, b in zip(first, second):
        assert torch.equal(a, b)


def test_bad_tag_shape(op):
    ptr, idx, _, tag, bias = make_graph()
    rows = torch.tensor([0], dtype=torch.int32)
    with pytest.raises((ValueError, RuntimeError)):
        op(ptr.npu(), idx.npu(), rows.npu(), 2, tag[:, :-1].npu(), bias.npu(), seed=1)
    with pytest.raises((ValueError, RuntimeError)):
        op(ptr.npu(), idx.npu(), rows.npu(), 2, tag.npu(), bias.to(torch.float16).npu(), seed=1)

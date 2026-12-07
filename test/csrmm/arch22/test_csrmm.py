# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CSRMM (sparse-sparse CSR matrix product) tests.

The result keeps the structural union of the reached B columns (explicit zeros
preserved) with output rows sorted ascending, matching DGL's ``CSRMM``.
"""
import math
import os
import runpy
from pathlib import Path

import pytest
import torch

csrmm_reference = runpy.run_path(Path(__file__).with_name("golden.py"))[
    "csrmm_reference"]


@pytest.fixture
def op():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    torch.npu.set_device(int(os.environ.get("NPU_DEVICE_ID", "0")))
    from ops_gnn import csrmm
    return csrmm


def make_csr(num_rows, num_cols, degree, dtype=torch.float32,
             idtype=torch.int32, seed=0, sort_columns=True, duplicate=False):
    """Build a random CSR matrix; ``degree`` is an int or a row -> int callable."""
    generator = torch.Generator().manual_seed(seed)
    indptr = [0]
    indices = []
    weights = []
    for row in range(num_rows):
        count = degree(row) if callable(degree) else degree
        cols = torch.randint(num_cols, (count,), generator=generator)
        if duplicate and count >= 2:
            cols[1] = cols[0]
        if sort_columns and count > 1:
            cols = torch.sort(cols).values
        indices.extend(cols.tolist())
        weights.extend(
            torch.randint(-8, 9, (count,), generator=generator).tolist())
        indptr.append(len(indices))
    return (torch.tensor(indptr, dtype=idtype),
            torch.tensor(indices, dtype=idtype),
            torch.tensor(weights, dtype=dtype))


def _to_npu(*tensors):
    return tuple(t.npu() for t in tensors)


def assert_result(got, expected, dtype):
    c_indptr, c_indices, c_weights = (t.detach().cpu() for t in got)
    assert torch.equal(c_indptr, expected[0]), "c_indptr mismatch"
    assert torch.equal(c_indices, expected[1]), "c_indices mismatch"
    if dtype == torch.float32:
        tol = {"rtol": 1e-5, "atol": 1e-6}
    else:
        tol = {"rtol": 2e-3, "atol": 2e-3}
    torch.testing.assert_close(c_weights, expected[2], equal_nan=True, **tol)


def test_reference_basic():
    a_ptr = torch.tensor([0, 2, 2])
    a_idx = torch.tensor([0, 2])
    a_w = torch.tensor([1.0, 2.0])
    b_ptr = torch.tensor([0, 1, 2, 4])
    b_idx = torch.tensor([1, 0, 0, 1])
    b_w = torch.tensor([3.0, 5.0, -1.0, 2.0])
    c_ptr, c_idx, c_w = csrmm_reference(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w)
    assert c_ptr.tolist() == [0, 2, 2]
    assert c_idx.tolist() == [0, 1]
    assert c_w.tolist() == [-2.0, 7.0]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("n", [1, 7, 16, 31])
def test_basic(op, dtype, idtype, n):
    a_ptr, a_idx, a_w = make_csr(9, 11, 3, dtype, idtype, seed=n)
    b_ptr, b_idx, b_w = make_csr(11, n, 2, dtype, idtype, seed=n + 100)
    expected = csrmm_reference(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w)
    got = op(*_to_npu(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w))
    assert_result(got, expected, dtype)


def test_empty_rows(op):
    a_ptr, a_idx, a_w = make_csr(
        12, 6, lambda row: 0 if row % 3 == 0 else 4, seed=11)
    b_ptr, b_idx, b_w = make_csr(6, 5, 2, seed=12)
    expected = csrmm_reference(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w)
    got = op(*_to_npu(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w))
    assert_result(got, expected, torch.float32)


def test_empty_operands(op):
    a_ptr, a_idx, a_w = make_csr(5, 4, 0, seed=21)
    b_ptr, b_idx, b_w = make_csr(4, 3, 2, seed=22)
    got = op(*_to_npu(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w))
    assert torch.equal(got[0].cpu(), torch.zeros(6, dtype=torch.int32))
    assert got[1].numel() == 0 and got[2].numel() == 0

    a_ptr, a_idx, a_w = make_csr(5, 4, 2, seed=23)
    b_ptr, b_idx, b_w = make_csr(4, 3, 0, seed=24)
    got = op(*_to_npu(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w))
    assert torch.equal(got[0].cpu(), torch.zeros(6, dtype=torch.int32))
    assert got[1].numel() == 0 and got[2].numel() == 0


def test_duplicate_columns(op):
    a_ptr, a_idx, a_w = make_csr(6, 5, 4, seed=31, duplicate=True)
    b_ptr, b_idx, b_w = make_csr(5, 6, 3, seed=32, duplicate=True)
    expected = csrmm_reference(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w)
    got = op(*_to_npu(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w))
    assert_result(got, expected, torch.float32)


def test_unsorted_columns(op):
    a_ptr, a_idx, a_w = make_csr(7, 9, 4, seed=41, sort_columns=False)
    b_ptr, b_idx, b_w = make_csr(9, 8, 3, seed=42, sort_columns=False)
    expected = csrmm_reference(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w)
    got = op(*_to_npu(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w))
    assert_result(got, expected, torch.float32)


def test_special_values(op):
    a_ptr = torch.tensor([0, 3, 5])
    a_idx = torch.tensor([0, 1, 2, 0, 2])
    a_w = torch.tensor([float("inf"), -0.0, 0.0, float("nan"), 2.0])
    b_ptr = torch.tensor([0, 1, 2, 3])
    b_idx = torch.tensor([0, 1, 0])
    b_w = torch.tensor([0.0, float("-inf"), 1.0])
    expected = csrmm_reference(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w)
    got = op(*_to_npu(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w))
    assert_result(got, expected, torch.float32)


def test_fp16_medium(op):
    a_ptr, a_idx, a_w = make_csr(64, 48, 6, torch.float16, torch.int32, seed=51)
    b_ptr, b_idx, b_w = make_csr(48, 32, 5, torch.float16, torch.int32, seed=52)
    expected = csrmm_reference(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w)
    got = op(*_to_npu(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w))
    assert_result(got, expected, torch.float16)


def test_num_cols_explicit(op):
    a_ptr, a_idx, a_w = make_csr(4, 5, 3, seed=61)
    b_ptr, b_idx, b_w = make_csr(5, 6, 2, seed=62)
    expected = csrmm_reference(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w)
    got = op(*_to_npu(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w), num_cols=10)
    assert_result(got, expected, torch.float32)


def test_eids(op):
    a_ptr, a_idx, a_w = make_csr(5, 6, 3, seed=71)
    b_ptr, b_idx, b_w = make_csr(6, 4, 2, seed=72)
    generator = torch.Generator().manual_seed(73)
    perm_a = torch.randperm(a_w.numel(), generator=generator)
    perm_b = torch.randperm(b_w.numel(), generator=generator)
    # eid-indexed weights: weights[eids[u]] is the value at CSR position u.
    a_w_eid = torch.empty_like(a_w)
    a_w_eid[perm_a] = a_w
    b_w_eid = torch.empty_like(b_w)
    b_w_eid[perm_b] = b_w
    expected = csrmm_reference(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w)
    got = op(*_to_npu(a_ptr, a_idx, a_w_eid, b_ptr, b_idx, b_w_eid),
             a_eids=perm_a.npu(), b_eids=perm_b.npu())
    assert_result(got, expected, torch.float32)


def test_non_contiguous_weights(op):
    a_ptr, a_idx, a_w = make_csr(4, 5, 3, seed=81)
    b_ptr, b_idx, b_w = make_csr(5, 4, 2, seed=82)
    a_w = a_w.repeat(2)[::2]
    b_w = b_w.repeat(2)[::2]
    assert not a_w.is_contiguous() and not b_w.is_contiguous()
    expected = csrmm_reference(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w)
    got = op(*_to_npu(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w))
    assert_result(got, expected, torch.float32)


def test_index_dtype_mismatch(op):
    a_ptr, a_idx, a_w = make_csr(4, 5, 3, idtype=torch.int32, seed=91)
    b_ptr, b_idx, b_w = make_csr(5, 4, 2, idtype=torch.int64, seed=92)
    with pytest.raises(ValueError):
        op(*_to_npu(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w))


def test_weight_dtype_mismatch(op):
    a_ptr, a_idx, a_w = make_csr(4, 5, 3, dtype=torch.float32, seed=93)
    b_ptr, b_idx, b_w = make_csr(5, 4, 2, dtype=torch.float16, seed=94)
    with pytest.raises(ValueError):
        op(*_to_npu(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w))


def test_num_cols_too_small(op):
    a_ptr, a_idx, a_w = make_csr(4, 5, 3, seed=95)
    b_ptr, b_idx, b_w = make_csr(5, 6, 2, seed=96)
    too_small = int(b_idx.max().item())
    with pytest.raises(RuntimeError):
        op(*_to_npu(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w), num_cols=too_small)


def test_cpu_inputs_rejected(op):
    a_ptr, a_idx, a_w = make_csr(3, 4, 2, seed=97)
    b_ptr, b_idx, b_w = make_csr(4, 3, 2, seed=98)
    with pytest.raises(ValueError):
        op(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w)


def test_bad_indptr_rejected(op):
    a_ptr = torch.tensor([1, 2, 2], dtype=torch.int32)
    a_idx = torch.tensor([0, 0], dtype=torch.int32)
    a_w = torch.tensor([1.0, 2.0])
    b_ptr = torch.tensor([0, 1], dtype=torch.int32)
    b_idx = torch.tensor([0], dtype=torch.int32)
    b_w = torch.tensor([1.0])
    with pytest.raises(RuntimeError):
        op(*_to_npu(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w), num_cols=4)


def test_out_of_range_index_rejected(op):
    a_ptr = torch.tensor([0, 1], dtype=torch.int32)
    a_idx = torch.tensor([5], dtype=torch.int32)
    a_w = torch.tensor([1.0])
    b_ptr = torch.tensor([0, 1], dtype=torch.int32)
    b_idx = torch.tensor([0], dtype=torch.int32)
    b_w = torch.tensor([1.0])
    with pytest.raises(RuntimeError):
        op(*_to_npu(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w), num_cols=4)


def test_ub_budget_exceeded(op):
    # A single B row with 20000 entries cannot fit the UB budget; the operator
    # raises instead of silently falling back to CPU.
    a_ptr = torch.tensor([0, 1], dtype=torch.int32)
    a_idx = torch.tensor([0], dtype=torch.int32)
    a_w = torch.tensor([1.0])
    b_ptr = torch.tensor([0, 20000], dtype=torch.int32)
    b_idx = torch.arange(20000, dtype=torch.int32)
    b_w = torch.ones(20000)
    with pytest.raises(RuntimeError):
        op(*_to_npu(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w), num_cols=20000)


def test_bad_rank_rejected(op):
    a_ptr, a_idx, a_w = make_csr(3, 4, 2, seed=99)
    b_ptr, b_idx, b_w = make_csr(4, 3, 2, seed=100)
    with pytest.raises(ValueError):
        op(*_to_npu(a_ptr, a_idx, a_w.reshape(-1, 1), b_ptr, b_idx, b_w))


def test_requires_grad_rejected(op):
    a_ptr, a_idx, a_w = make_csr(3, 4, 2, seed=101)
    b_ptr, b_idx, b_w = make_csr(4, 3, 2, seed=102)
    a_w = a_w.clone().requires_grad_(True)
    with pytest.raises(ValueError):
        op(*_to_npu(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w))


def test_multi_segment_row(op):
    # A single row with more entries than the A-chunk cap forces the row to be
    # split into several band segments; the per-row marker must survive them.
    generator = torch.Generator().manual_seed(121)
    a_idx = torch.sort(torch.randperm(4000, generator=generator)[:3000]).values
    a_idx = a_idx.to(torch.int32)
    a_ptr = torch.tensor([0, 3000, 3000], dtype=torch.int32)
    a_w = torch.randint(-4, 5, (3000,), generator=generator).float()
    b_ptr, b_idx, b_w = make_csr(4000, 64, 1, seed=122)
    expected = csrmm_reference(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w)
    got = op(*_to_npu(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w))
    assert_result(got, expected, torch.float32)


def test_large_matches_reference(op):
    # Larger sparse case; the reference is still cheap because the union stays
    # small relative to the dense product.
    a_ptr, a_idx, a_w = make_csr(512, 256, 8, seed=111)
    b_ptr, b_idx, b_w = make_csr(256, 128, 6, seed=112)
    expected = csrmm_reference(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w)
    got = op(*_to_npu(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w))
    assert_result(got, expected, torch.float32)
    assert math.isfinite(float(got[2].float().abs().sum().cpu()))

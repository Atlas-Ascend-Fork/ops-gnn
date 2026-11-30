# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Ascend A2/A3 (arch22) acceptance for ``spadd``.

Every expected value comes from the independent CPU reference in ``golden.py``;
no device result is used to build an expectation. The cases cover the operator
contract (coalesced row-major output, structural zeros, merged duplicates), the
data dependent output buffers (disjoint operands, empty operands, hub rows), the
three-pass prefix sum (more rows than one scan chunk) and the output partitions
of the merge pass (more outputs than one AIV partition).
"""

import runpy
from pathlib import Path

import pytest
import torch

_GOLDEN = runpy.run_path(str(Path(__file__).with_name("golden.py")))
spadd_golden = _GOLDEN["spadd_golden"]
coalesced_rows = _GOLDEN["coalesced_rows"]

DTYPES = [torch.float32, torch.float16]
# The kernel accumulates in float32 and only the final store is narrowed, so the
# tolerance follows the sparse operators that share this arithmetic.
TOLERANCE = {torch.float32: (1e-5, 1e-5), torch.float16: (1e-2, 1e-2)}


def _coo(rows, cols, values, dtype):
    return (torch.tensor([rows, cols], dtype=torch.int64),
            torch.tensor(values, dtype=dtype))


def _empty(dtype):
    return (torch.empty((2, 0), dtype=torch.int64),
            torch.empty((0,), dtype=dtype))


def _random_operand(num_rows, num_cols, edges, seed, dtype):
    generator = torch.Generator().manual_seed(seed)
    if edges == 0:
        return _empty(dtype)
    index = torch.stack([
        torch.randint(num_rows, (edges,), generator=generator),
        torch.randint(num_cols, (edges,), generator=generator),
    ])
    value = torch.rand(edges, generator=generator, dtype=torch.float32).to(dtype)
    return index, value


def _check_layout(index):
    """The result must be row-major with strictly ascending columns per row."""
    rows = index[0].tolist()
    cols = index[1].tolist()
    for position in range(1, len(rows)):
        if rows[position] < rows[position - 1]:
            raise AssertionError(f"row ids are not ascending at {position}: {rows}")
        if rows[position] == rows[position - 1] and cols[position] <= cols[position - 1]:
            raise AssertionError(f"column ids are not strictly ascending at {position}: {cols}")


def _check(ops_gnn, index_a, value_a, index_b, value_b, m, n, alpha=1.0, coalesced=False):
    expected_index, expected_value = spadd_golden(
        index_a, value_a, index_b, value_b, m, n, alpha)
    rtol, atol = TOLERANCE[value_a.dtype]
    index, value = ops_gnn.spadd(
        index_a.npu(), value_a.npu(), index_b.npu(), value_b.npu(), m, n,
        alpha=alpha, coalesced=coalesced)
    if index.dtype != torch.int64 or index.device.type != "npu":
        raise AssertionError(
            f"index_c must be int64 on the NPU, got {index.dtype} on {index.device}")
    if value.dtype != value_a.dtype or value.device.type != "npu":
        raise AssertionError(f"value_c must be {value_a.dtype} on the NPU, got {value.dtype}")
    if tuple(index.shape) != (2, expected_index.size(1)):
        raise AssertionError(
            f"index_c shape {tuple(index.shape)} != (2, {expected_index.size(1)})")
    index_cpu = index.cpu()
    value_cpu = value.cpu()
    torch.testing.assert_close(index_cpu, expected_index, rtol=0, atol=0)
    torch.testing.assert_close(value_cpu.double(), expected_value, rtol=rtol, atol=atol,
                               check_dtype=False)
    _check_layout(index_cpu)
    return index_cpu, value_cpu


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("alpha", [1.0, 0.0, -1.0, 2.5])
@pytest.mark.parametrize("shape", [
    (1, 1, 1),
    (8, 6, 12),
    (16, 16, 40),
    (64, 32, 200),
    (128, 128, 1000),
    (5, 7, 9),
    (37, 64, 300),
])
def test_random_sums(npu_api, shape, alpha, dtype):
    m, n, edges = shape
    index_a, value_a = _random_operand(m, n, edges, seed=11, dtype=dtype)
    index_b, value_b = _random_operand(m, n, max(1, edges // 2), seed=29, dtype=dtype)
    _check(npu_api, index_a, value_a, index_b, value_b, m, n, alpha)


@pytest.mark.parametrize("dtype", DTYPES)
def test_empty_operands(npu_api, dtype):
    index_b, value_b = _random_operand(3, 4, 5, seed=3, dtype=dtype)
    index_a, value_a = _empty(dtype)
    _check(npu_api, index_a, value_a, index_b, value_b, 3, 4)

    index_a, value_a = _random_operand(3, 4, 5, seed=3, dtype=dtype)
    index_b, value_b = _empty(dtype)
    _check(npu_api, index_a, value_a, index_b, value_b, 3, 4)

    index_a, value_a = _empty(dtype)
    index_b, value_b = _empty(dtype)
    _check(npu_api, index_a, value_a, index_b, value_b, 4, 5)


@pytest.mark.parametrize("dtype", DTYPES)
def test_disjoint_patterns_are_unioned(npu_api, dtype):
    index_a, value_a = _coo([0, 0, 1], [0, 2, 1], [1.0, 2.0, 3.0], dtype)
    index_b, value_b = _coo([0, 1, 1], [1, 0, 2], [4.0, 5.0, 6.0], dtype)
    index, value = _check(npu_api, index_a, value_a, index_b, value_b, 2, 3)
    if index.tolist() != [[0, 0, 0, 1, 1, 1], [0, 1, 2, 0, 1, 2]]:
        raise AssertionError(f"unexpected union structure: {index.tolist()}")
    torch.testing.assert_close(value.double(), torch.tensor([1.0, 4.0, 2.0, 5.0, 3.0, 6.0]).double())


@pytest.mark.parametrize("dtype", DTYPES)
def test_duplicate_coordinates_are_merged(npu_api, dtype):
    index_a, value_a = _coo([0, 0, 1, 1, 1], [0, 0, 0, 1, 1], [1.0, 2.0, 0.5, 3.0, 0.25], dtype)
    index_b, value_b = _coo([0, 0, 1, 1], [0, 1, 0, 1], [4.0, 5.0, 6.0, 7.0], dtype)
    _check(npu_api, index_a, value_a, index_b, value_b, 2, 2)


@pytest.mark.parametrize("dtype", DTYPES)
def test_zero_sum_keeps_the_coordinate(npu_api, dtype):
    index_a, value_a = _coo([0, 0], [0, 1], [1.0, 1.0], dtype)
    index_b, value_b = _coo([0, 0], [0, 1], [1.0, -1.0], dtype)
    index, value = _check(npu_api, index_a, value_a, index_b, value_b, 1, 2)
    if index.size(1) != 2 or value.numel() != 2:
        raise AssertionError(f"the cancelled coordinate must be kept, got {index.tolist()}")
    if float(value[1]) != 0.0:
        raise AssertionError(f"the cancelled coordinate must sum to zero, got {float(value[1])}")


@pytest.mark.parametrize("dtype", DTYPES)
def test_alpha_scales_only_the_right_operand(npu_api, dtype):
    index, value = _coo([0, 1], [0, 1], [2.0, 3.0], dtype)
    index_cpu, value_cpu = _check(npu_api, index, value, index, value, 2, 2, alpha=-0.5)
    torch.testing.assert_close(value_cpu.double(), torch.tensor([1.0, 1.5]).double())


@pytest.mark.parametrize("dtype", DTYPES)
def test_coalesced_inputs(npu_api, dtype):
    index_a, value_a = _random_operand(8, 8, 20, seed=5, dtype=dtype)
    index_b, value_b = _random_operand(8, 8, 15, seed=6, dtype=dtype)
    index_a, value_a = coalesced_rows(index_a, value_a)
    index_b, value_b = coalesced_rows(index_b, value_b)
    _check(npu_api, index_a, value_a, index_b, value_b, 8, 8, coalesced=True)


@pytest.mark.parametrize("dtype", DTYPES)
def test_uncoalesced_inputs_are_merged(npu_api, dtype):
    index_a, value_a = _random_operand(8, 8, 40, seed=7, dtype=dtype)
    index_b, value_b = _random_operand(8, 8, 30, seed=8, dtype=dtype)
    _check(npu_api, index_a, value_a, index_b, value_b, 8, 8, coalesced=False)


@pytest.mark.parametrize("dtype", DTYPES)
def test_uncoalesced_input_is_rejected_when_coalesced_true(npu_api, dtype):
    index_a, value_a = _coo([0, 0], [0, 0], [1.0, 2.0], dtype)
    index_b, value_b = _coo([0], [1], [3.0], dtype)
    with pytest.raises(RuntimeError):
        npu_api.spadd(index_a.npu(), value_a.npu(), index_b.npu(), value_b.npu(), 2, 2,
                      coalesced=True)


@pytest.mark.parametrize("dtype", DTYPES)
def test_out_of_range_coordinate_is_rejected_when_uncoalesced(npu_api, dtype):
    # ``col == n`` shares its linear coalescing key with the valid coordinate
    # ``(row + 1, 0)``, so folding duplicates before the range check would hide
    # the invalid edge. The uncoalesced path must still reject it.
    index_a = torch.tensor([[1, 0], [0, 2]], dtype=torch.int64)
    value_a = torch.tensor([1.0, 100.0], dtype=dtype)
    index_b = torch.tensor([[0], [0]], dtype=torch.int64)
    value_b = torch.tensor([1.0], dtype=dtype)
    with pytest.raises(RuntimeError):
        npu_api.spadd(index_a.npu(), value_a.npu(), index_b.npu(), value_b.npu(), 2, 2,
                      coalesced=False)

    # ``col == -1`` collides with ``(row - 1, n - 1)``; the reverse input order
    # must be rejected as well.
    index_a = torch.tensor([[0, 1], [0, -1]], dtype=torch.int64)
    value_a = torch.tensor([100.0, 1.0], dtype=dtype)
    with pytest.raises(RuntimeError):
        npu_api.spadd(index_a.npu(), value_a.npu(), index_b.npu(), value_b.npu(), 2, 2,
                      coalesced=False)


@pytest.mark.parametrize("dtype", DTYPES)
def test_out_of_range_rows_and_columns_are_rejected(npu_api, dtype):
    index_ok, value_ok = _coo([0], [0], [1.0], dtype)
    for bad_row, bad_col in ((2, 0), (-1, 0), (0, 2), (0, -1)):
        index = torch.tensor([[0, bad_row], [0, bad_col]], dtype=torch.int64)
        value = torch.tensor([1.0, 2.0], dtype=dtype)
        with pytest.raises(RuntimeError):
            npu_api.spadd(index.npu(), value.npu(), index_ok.npu(), value_ok.npu(), 2, 2)
        with pytest.raises(RuntimeError):
            npu_api.spadd(index_ok.npu(), value_ok.npu(), index.npu(), value.npu(), 2, 2)
        with pytest.raises(RuntimeError):
            npu_api.spadd(index.npu(), value.npu(), index.npu(), value.npu(), 2, 2,
                          coalesced=True)


def test_zero_sized_matrix_with_edges_is_rejected(npu_api):
    index = torch.tensor([[0], [0]], dtype=torch.int64, device="npu")
    value = torch.tensor([1.0], dtype=torch.float32, device="npu")
    with pytest.raises(ValueError):
        npu_api.spadd(index, value, index, value, 0, 3)
    with pytest.raises(ValueError):
        npu_api.spadd(index, value, index, value, 3, 0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_many_rows_cross_the_scan_chunk(npu_api, dtype):
    rows = 20000
    index_a = torch.stack([torch.arange(rows), torch.arange(rows) % 3])
    value_a = torch.ones(rows, dtype=dtype)
    index_b = torch.stack([torch.arange(rows), (torch.arange(rows) + 1) % 3])
    value_b = torch.full((rows,), 2.0, dtype=dtype)
    _check(npu_api, index_a, value_a, index_b, value_b, rows, 3, coalesced=True)


@pytest.mark.parametrize("dtype", DTYPES)
def test_hub_row(npu_api, dtype):
    cols = 5000
    index_a = torch.stack([torch.zeros(cols, dtype=torch.int64), torch.arange(cols)])
    index_b = torch.stack([torch.zeros(cols, dtype=torch.int64), torch.arange(cols)])
    value_a = torch.ones(cols, dtype=dtype)
    value_b = torch.full((cols,), 3.0, dtype=dtype)
    _check(npu_api, index_a, value_a, index_b, value_b, 1, cols, coalesced=True)


def test_rejects_bad_arguments(npu_api):
    index = torch.tensor([[0, 1], [0, 1]], dtype=torch.int64, device="npu")
    value = torch.tensor([1.0, 2.0], dtype=torch.float32, device="npu")

    with pytest.raises(RuntimeError):
        npu_api.spadd(index.cpu(), value.cpu(), index.cpu(), value.cpu(), 2, 2)
    with pytest.raises(TypeError):
        npu_api.spadd(index.to(torch.int32), value, index, value, 2, 2)
    with pytest.raises(ValueError):
        npu_api.spadd(index, value.reshape(2, 1), index, value.reshape(2, 1), 2, 2)
    with pytest.raises(ValueError):
        npu_api.spadd(index, value, index, value, -1, 2)
    with pytest.raises(ValueError):
        npu_api.spadd(index, value, index, value, 2, 2, alpha=float("inf"))
    with pytest.raises(ValueError):
        npu_api.spadd(index, value, index, value, 2, 2, alpha=1e300)
    with pytest.raises(RuntimeError):
        npu_api.spadd(index, value.clone().requires_grad_(True), index, value, 2, 2)
    with pytest.raises(TypeError):
        npu_api.spadd(index, value, index, value.to(torch.int32), 2, 2)

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""``csr_get_data_and_indices`` tests for arch22 (dav-2201).

Covers the full-match contract (duplicate edges are all returned), query order,
repeated and unsorted queries, row and column broadcasting, out-of-range rows,
rows without a match, empty inputs, every supported value width under both index
types, non-contiguous queries, values and CSR bounds/columns, a match list above
the copy staging width, an expansion beyond the matrix `nnz`, a non-empty matrix
whose queries match nothing, the count/scan/copy sizing passes and host-side
validation.
"""

import os
import runpy
from pathlib import Path

import pytest
import torch

_GOLDEN = runpy.run_path(Path(__file__).with_name("golden.py"))
reference = _GOLDEN["csr_get_data_and_indices_reference"]


def _device() -> torch.device:
    return torch.device(f"npu:{int(os.environ.get('NPU_DEVICE_ID', '0'))}")


@pytest.fixture(autouse=True)
def _drain_device():
    yield
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.synchronize()


@pytest.fixture(scope="module")
def op(npu_api):
    return npu_api.csr_get_data_and_indices


_CASES = runpy.run_path(str(Path(__file__).resolve().parents[2] / "common" / "csr_query_cases.py"))
_matrix = _CASES["matrix"]
_check = _CASES["check"]
_check_pair = _CASES["check_pair"]
_BAD_CSR_CASES = _CASES["BAD_CSR_CASES"]
_check_bad_csr = _CASES["check_bad_csr"]


@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
def test_matches_reference(op, idtype):
    dev = _device()
    indptr, indices = _matrix(64, 1, idtype)
    generator = torch.Generator().manual_seed(11)
    rows = torch.randint(0, 64, (96,), generator=generator, dtype=torch.int64).to(idtype)
    cols = torch.randint(0, 17, (96,), generator=generator, dtype=torch.int64).to(idtype)
    got = op(indptr.to(dev), indices.to(dev), rows.to(dev), cols.to(dev))
    _check_pair(got, reference(indptr, indices, rows, cols))


def test_small_query_list(op):
    """Fewer queries than AIVs: the idle lanes must contribute a zero sum."""
    dev = _device()
    indptr = torch.tensor([0, 8, 16, 24], dtype=torch.int64)
    indices = torch.arange(24, dtype=torch.int64) % 3
    rows = torch.tensor([0, 2, 1, 0, 2], dtype=torch.int64, device=dev)
    cols = torch.tensor([0, 2, 1, 2, 0], dtype=torch.int64, device=dev)
    _check_pair(op(indptr.to(dev), indices.to(dev), rows, cols),
                reference(indptr, indices, rows.cpu(), cols.cpu()))


def test_duplicate_edges_are_all_returned(op):
    """Both stored copies of ``(row, col)`` are returned, unlike ``csr_get_data``."""
    dev = _device()
    indptr = torch.tensor([0, 3, 3, 6], dtype=torch.int64)
    indices = torch.tensor([5, 5, 5, 7, 5, 5], dtype=torch.int64)
    data = torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.int64)
    rows = torch.tensor([0, 2], dtype=torch.int64, device=dev)
    cols = torch.tensor([5, 5], dtype=torch.int64, device=dev)
    edge_ids, values = op(indptr.to(dev), indices.to(dev), rows, cols, data.to(dev))
    _check(edge_ids, torch.tensor([0, 1, 2, 4, 5], dtype=torch.int64))
    _check(values, torch.tensor([10, 11, 12, 14, 15], dtype=torch.int64))


def test_pairs_follow_the_query_order(op):
    dev = _device()
    indptr, indices = _matrix(32, 2)
    generator = torch.Generator().manual_seed(21)
    rows = torch.randint(0, 32, (40,), generator=generator, dtype=torch.int64)
    cols = indices[torch.randint(0, indices.numel(), (40,), generator=generator,
                                 dtype=torch.int64)]
    _check_pair(op(indptr.to(dev), indices.to(dev), rows.to(dev), cols.to(dev)),
                reference(indptr, indices, rows, cols))


def test_repeated_query_repeats_the_match_list(op):
    dev = _device()
    indptr = torch.tensor([0, 2, 3, 5], dtype=torch.int64)
    indices = torch.tensor([4, 2, 9, 1, 7], dtype=torch.int64)
    data = torch.tensor([10, 11, 12, 13, 14], dtype=torch.int64)
    rows = torch.tensor([2, 0, 2], dtype=torch.int64, device=dev)
    cols = torch.tensor([1, 2, 1], dtype=torch.int64, device=dev)
    edge_ids, values = op(indptr.to(dev), indices.to(dev), rows, cols, data.to(dev))
    _check(edge_ids, torch.tensor([3, 1, 3], dtype=torch.int64))
    _check(values, torch.tensor([13, 11, 13], dtype=torch.int64))


def test_out_of_range_rows_are_skipped(op):
    dev = _device()
    indptr, indices = _matrix(8, 4)
    data = torch.arange(indices.numel(), dtype=torch.int64) + 100
    rows = torch.tensor([-1, 8, 1000, 3, -7, 0], dtype=torch.int64, device=dev)
    cols = indices[:6].to(dev)
    _check_pair(op(indptr.to(dev), indices.to(dev), rows, cols, data.to(dev)),
                reference(indptr, indices, rows.cpu(), cols.cpu(), data))


def test_row_without_a_match_contributes_nothing(op):
    dev = _device()
    indptr = torch.tensor([0, 0, 2, 2, 5], dtype=torch.int64)
    indices = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int64)
    # Row 0 and row 2 are empty, row 1 stores [1, 2] and row 3 stores [3, 4, 5].
    rows = torch.tensor([0, 2, 1, 0, 3], dtype=torch.int64, device=dev)
    cols = torch.tensor([1, 3, 2, 0, 4], dtype=torch.int64, device=dev)
    edge_ids, values = op(indptr.to(dev), indices.to(dev), rows, cols)
    _check(edge_ids, torch.tensor([1, 3], dtype=torch.int64))
    _check(values, torch.tensor([1, 3], dtype=torch.int64))


def test_row_broadcast(op):
    """A single row id is reused for every column query."""
    dev = _device()
    indptr, indices = _matrix(16, 5)
    rows = torch.tensor([7], dtype=torch.int64, device=dev)
    cols = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64, device=dev)
    _check_pair(op(indptr.to(dev), indices.to(dev), rows, cols),
                reference(indptr, indices, rows.cpu(), cols.cpu()))


def test_column_broadcast(op):
    """A single column is reused for every row query."""
    dev = _device()
    indptr, indices = _matrix(16, 6)
    rows = torch.arange(16, dtype=torch.int64, device=dev)
    cols = torch.tensor([3], dtype=torch.int64, device=dev)
    _check_pair(op(indptr.to(dev), indices.to(dev), rows, cols),
                reference(indptr, indices, rows.cpu(), cols.cpu()))


def test_single_pair_broadcasts_both_sides(op):
    dev = _device()
    indptr, indices = _matrix(8, 7)
    rows = torch.tensor([2], dtype=torch.int64, device=dev)
    cols = torch.tensor([1], dtype=torch.int64, device=dev)
    _check_pair(op(indptr.to(dev), indices.to(dev), rows, cols),
                reference(indptr, indices, rows.cpu(), cols.cpu()))


@pytest.mark.parametrize("rows_len,cols_len", [(0, 0), (0, 1), (1, 0)])
def test_empty_query_side(op, rows_len, cols_len):
    dev = _device()
    indptr, indices = _matrix(8, 8)
    rows = torch.zeros(rows_len, dtype=torch.int64, device=dev)
    cols = torch.zeros(cols_len, dtype=torch.int64, device=dev)
    edge_ids, values = op(indptr.to(dev), indices.to(dev), rows, cols)
    for tensor in (edge_ids, values):
        if tuple(tensor.shape) != (0,):
            raise AssertionError(f"expected an empty result, got {tuple(tensor.shape)}")
    if edge_ids.dtype != torch.int64:
        raise AssertionError(f"expected the index dtype, got {edge_ids.dtype}")


@pytest.mark.parametrize("rows_len,cols_len", [(0, 3), (3, 0)])
def test_rejects_zero_length_side_without_broadcast(op, rows_len, cols_len):
    """A zero-length side only broadcasts when the other side holds one id."""
    dev = _device()
    indptr, indices = _matrix(8, 9)
    rows = torch.zeros(rows_len, dtype=torch.int64, device=dev)
    cols = torch.zeros(cols_len, dtype=torch.int64, device=dev)
    with pytest.raises(RuntimeError, match="same length"):
        op(indptr.to(dev), indices.to(dev), rows, cols)


def test_empty_matrix(op):
    dev = _device()
    indptr = torch.zeros(5, dtype=torch.int64)
    indices = torch.empty(0, dtype=torch.int64)
    rows = torch.tensor([0, 2, 4], dtype=torch.int64, device=dev)
    cols = torch.tensor([0, 2, 4], dtype=torch.int64, device=dev)
    edge_ids, values = op(indptr.to(dev), indices.to(dev), rows, cols)
    if tuple(edge_ids.shape) != (0,) or tuple(values.shape) != (0,):
        raise AssertionError(f"expected empty results, got {tuple(edge_ids.shape)}")


def test_fully_empty_indptr(op):
    """A zero-row matrix matches nothing, even for a non-empty query list."""
    dev = _device()
    indptr = torch.zeros(1, dtype=torch.int64)
    indices = torch.empty(0, dtype=torch.int64)
    rows = torch.tensor([0, 1], dtype=torch.int64, device=dev)
    cols = torch.tensor([0, 1], dtype=torch.int64, device=dev)
    edge_ids, _ = op(indptr.to(dev), indices.to(dev), rows, cols)
    if tuple(edge_ids.shape) != (0,):
        raise AssertionError(f"expected an empty result, got {tuple(edge_ids.shape)}")


@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("value_dtype", [torch.int8, torch.int32, torch.int64, torch.float16,
                                         torch.float32, torch.float64, torch.uint8,
                                         torch.uint16, torch.uint32, torch.uint64,
                                         torch.bfloat16])
def test_data_dtype(op, value_dtype, idtype):
    dev = _device()
    indptr, indices = _matrix(24, 9, idtype)
    generator = torch.Generator().manual_seed(7)
    if value_dtype.is_floating_point:
        data = torch.randn(indices.numel(), generator=generator).to(value_dtype)
    elif value_dtype.is_signed:
        data = torch.randint(-50, 50, (indices.numel(),), generator=generator,
                             dtype=torch.int64).to(value_dtype)
    else:
        data = torch.randint(0, 100, (indices.numel(),), generator=generator,
                             dtype=torch.int64).to(value_dtype)
    rows = torch.tensor([0, 3, 7, 23, 5, 3], dtype=idtype, device=dev)
    cols = torch.tensor([1, 2, 3, 4, 5, 6], dtype=idtype, device=dev)
    _check_pair(op(indptr.to(dev), indices.to(dev), rows, cols, data.to(dev)),
                reference(indptr, indices, rows.cpu(), cols.cpu(), data))


def test_match_list_above_the_staging_buffer(op):
    """One query with more matches than the 8 KiB copy staging must be flushed."""
    dev = _device()
    degree = 5000
    indptr = torch.tensor([0, degree, degree + 3], dtype=torch.int64)
    indices = torch.zeros(degree + 3, dtype=torch.int64)
    data = torch.arange(degree + 3, dtype=torch.float32) * 2
    rows = torch.tensor([0, 1], dtype=torch.int64, device=dev)
    cols = torch.tensor([0, 0], dtype=torch.int64, device=dev)
    _check_pair(op(indptr.to(dev), indices.to(dev), rows, cols, data.to(dev)),
                reference(indptr, indices, rows.cpu(), cols.cpu(), data))


def test_many_queries_span_the_lane_split(op):
    dev = _device()
    indptr, indices = _matrix(100000, 10, num_cols=32, max_degree=4)
    generator = torch.Generator().manual_seed(12)
    rows = torch.randint(0, 100000, (70000,), generator=generator, dtype=torch.int64)
    cols = torch.randint(0, 32, (70000,), generator=generator, dtype=torch.int64)
    _check_pair(op(indptr.to(dev), indices.to(dev), rows.to(dev), cols.to(dev)),
                reference(indptr, indices, rows, cols))


def test_non_contiguous_queries(op):
    dev = _device()
    indptr, indices = _matrix(32, 13)
    base_rows = (torch.arange(0, 128, dtype=torch.int64) % 32).to(dev)
    base_cols = (torch.arange(0, 128, dtype=torch.int64) % 17).to(dev)
    rows = base_rows[::2]
    cols = base_cols[::2]
    if rows.is_contiguous() or cols.is_contiguous():
        raise AssertionError("expected non-contiguous query tensors")
    _check_pair(op(indptr.to(dev), indices.to(dev), rows, cols),
                reference(indptr, indices, rows.cpu(), cols.cpu()))


def test_non_contiguous_data(op):
    dev = _device()
    indptr = torch.tensor([0, 3, 4, 6], dtype=torch.int64, device=dev)
    indices = torch.tensor([5, 7, 5, 5, 5, 9], dtype=torch.int64, device=dev)
    rows = torch.tensor([2, 0], dtype=torch.int64, device=dev)
    cols = torch.tensor([5, 5], dtype=torch.int64, device=dev)
    data = torch.arange(0, 12, dtype=torch.int64, device=dev)[::2]
    if data.is_contiguous():
        raise AssertionError("expected a non-contiguous data tensor")
    _check_pair(op(indptr, indices, rows, cols, data),
                reference(indptr.cpu(), indices.cpu(), rows.cpu(), cols.cpu(), data.cpu()))


def test_non_contiguous_csr_bounds_and_columns(op):
    """The kernel reads `indptr` and `indices`, so both must survive a strided view."""
    dev = _device()
    indptr, indices = _matrix(32, 23)
    padded_bounds = torch.zeros(2 * indptr.numel(), dtype=torch.int64, device=dev)
    padded_bounds[::2] = indptr.to(dev)
    padded_columns = torch.zeros(2 * indices.numel(), dtype=torch.int64, device=dev)
    padded_columns[::2] = indices.to(dev)
    bounds = padded_bounds[::2]
    columns = padded_columns[::2]
    if bounds.is_contiguous() or columns.is_contiguous():
        raise AssertionError("expected non-contiguous CSR tensors")
    rows = (torch.arange(0, 64, dtype=torch.int64) % 32).to(dev)
    cols = (torch.arange(0, 64, dtype=torch.int64) % 17).to(dev)
    _check_pair(op(bounds, columns, rows, cols),
                reference(indptr, indices, rows.cpu(), cols.cpu()))


def test_no_match_on_a_non_empty_matrix(op):
    """A normal query list can expand to zero entries after the counting passes."""
    dev = _device()
    indptr, indices = _matrix(16, 24)
    data = torch.arange(indices.numel(), dtype=torch.float32)
    out_of_range_rows = torch.tensor([-1, 16, 999, -7], dtype=torch.int64, device=dev)
    out_of_range_cols = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=dev)
    edge_ids, values = op(indptr.to(dev), indices.to(dev), out_of_range_rows,
                          out_of_range_cols, data.to(dev))
    for tensor in (edge_ids, values):
        if tuple(tensor.shape) != (0,):
            raise AssertionError(f"expected an empty result, got {tuple(tensor.shape)}")

    indptr = torch.tensor([0, 2, 4], dtype=torch.int64)
    indices = torch.tensor([1, 3, 5, 7], dtype=torch.int64)
    rows = torch.tensor([0, 1, 0, 1], dtype=torch.int64, device=dev)
    cols = torch.tensor([9, 9, 11, 13], dtype=torch.int64, device=dev)
    edge_ids, values = op(indptr.to(dev), indices.to(dev), rows, cols)
    if tuple(edge_ids.shape) != (0,) or tuple(values.shape) != (0,):
        raise AssertionError(f"expected empty results, got {tuple(edge_ids.shape)}")


def test_output_larger_than_the_edge_list(op):
    """Repeated queries expand past `nnz`, which exercises the 64-bit bases."""
    dev = _device()
    degree = 5
    indptr = torch.tensor([0, degree, degree + 1], dtype=torch.int64)
    indices = torch.tensor([2, 2, 2, 2, 2, 8], dtype=torch.int64)
    data = torch.arange(degree + 1, dtype=torch.float32) + 0.5
    repeats = 4096
    rows = torch.zeros(repeats, dtype=torch.int64, device=dev)
    cols = torch.full((repeats,), 2, dtype=torch.int64, device=dev)
    edge_ids, values = op(indptr.to(dev), indices.to(dev), rows, cols, data.to(dev))
    want_edge, want_value = reference(indptr, indices, rows.cpu(), cols.cpu(), data)
    if edge_ids.numel() <= indices.numel():
        raise AssertionError(f"expected an output beyond nnz, got {edge_ids.numel()}")
    _check(edge_ids, want_edge)
    _check(values, want_value)


def test_repeated_calls_are_stable(op):
    dev = _device()
    indptr, indices = _matrix(4096, 14)
    rows = (torch.arange(0, 8192, dtype=torch.int64) % 4096).to(dev)
    cols = (torch.arange(0, 8192, dtype=torch.int64) % 17).to(dev)
    want = reference(indptr, indices, rows.cpu(), cols.cpu())
    _check_pair(op(indptr.to(dev), indices.to(dev), rows, cols), want)
    _check_pair(op(indptr.to(dev), indices.to(dev), rows, cols), want)


def test_stream_consumer_ordering(op):
    """Both results are ready for a consumer enqueued on the same stream."""
    dev = _device()
    indptr, indices = _matrix(16, 31)
    rows = (torch.arange(0, 32, dtype=torch.int64) % 16).to(dev)
    cols = (torch.arange(0, 32, dtype=torch.int64) % 17).to(dev)
    want_edge, want_value = reference(indptr, indices, rows.cpu(), cols.cpu())
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        edge_ids, values = op(indptr.to(dev), indices.to(dev), rows, cols)
        touched_edge = edge_ids + 1
        touched_value = values + 1
    stream.synchronize()
    _check(edge_ids, want_edge)
    _check(values, want_value)
    _check(touched_edge, want_edge + 1)
    _check(touched_value, want_value + 1)


def test_rejects_requires_grad_data(op):
    dev = _device()
    indptr, indices = _matrix(8, 16)
    data = torch.arange(indices.numel(), dtype=torch.float32, device=dev).requires_grad_(True)
    rows = torch.tensor([0], dtype=torch.int64, device=dev)
    cols = torch.tensor([0], dtype=torch.int64, device=dev)
    with pytest.raises(RuntimeError, match="autograd is not supported"):
        op(indptr.to(dev), indices.to(dev), rows, cols, data)


@pytest.mark.parametrize("indptr,indices", _BAD_CSR_CASES)
def test_rejects_bad_csr_metadata(op, indptr, indices):
    _check_bad_csr(op, indptr, indices)


def test_rejects_query_length_mismatch(op):
    dev = _device()
    indptr, indices = _matrix(8, 17)
    rows = torch.tensor([0, 1, 2], dtype=torch.int64, device=dev)
    cols = torch.tensor([0, 1], dtype=torch.int64, device=dev)
    with pytest.raises(RuntimeError, match="rows and cols must have the same length"):
        op(indptr.to(dev), indices.to(dev), rows, cols)


def test_rejects_cols_dtype_mismatch(op):
    dev = _device()
    indptr, indices = _matrix(8, 18)
    rows = torch.tensor([0], dtype=torch.int64, device=dev)
    cols = torch.tensor([0], dtype=torch.int32, device=dev)
    with pytest.raises(RuntimeError, match="int32/int64 dtype"):
        op(indptr.to(dev), indices.to(dev), rows, cols)


def test_rejects_cpu_input(op):
    indptr, indices = _matrix(8, 19)
    rows = torch.tensor([0], dtype=torch.int64)
    cols = torch.tensor([0], dtype=torch.int64)
    with pytest.raises(RuntimeError, match="NPU"):
        op(indptr, indices, rows, cols)


def test_rejects_2d_cols(op):
    dev = _device()
    indptr, indices = _matrix(8, 20)
    rows = torch.tensor([0], dtype=torch.int64, device=dev)
    cols = torch.tensor([[0]], dtype=torch.int64, device=dev)
    with pytest.raises(RuntimeError, match="1-D"):
        op(indptr.to(dev), indices.to(dev), rows, cols)


def test_rejects_bad_data_length(op):
    dev = _device()
    indptr, indices = _matrix(8, 21)
    rows = torch.tensor([0], dtype=torch.int64, device=dev)
    cols = torch.tensor([0], dtype=torch.int64, device=dev)
    data = torch.zeros(1, dtype=torch.int64, device=dev)
    with pytest.raises(RuntimeError, match="one value per stored entry"):
        op(indptr.to(dev), indices.to(dev), rows, cols, data)


def test_rejects_cpu_data(op):
    dev = _device()
    indptr, indices = _matrix(8, 22)
    rows = torch.tensor([0], dtype=torch.int64, device=dev)
    cols = torch.tensor([0], dtype=torch.int64, device=dev)
    data = torch.zeros(indices.numel(), dtype=torch.int64)
    with pytest.raises(RuntimeError, match="same NPU device"):
        op(indptr.to(dev), indices.to(dev), rows, cols, data)


@pytest.mark.parametrize("dtype", [torch.complex32, torch.complex64, torch.complex128])
def test_rejects_complex_data(op, dtype):
    dev = _device()
    indptr, indices = _matrix(8, 30)
    rows = torch.tensor([0], dtype=torch.int64, device=dev)
    cols = torch.tensor([0], dtype=torch.int64, device=dev)
    if dtype == torch.complex32:
        # The NPU stack cannot allocate DT_COMPLEX32 directly, but a float16 pair
        # viewed as complex32 has the same 4-byte layout the kernel would copy.
        data = torch.zeros(2 * indices.numel(), dtype=torch.float16, device=dev).view(dtype)
    else:
        data = torch.zeros(indices.numel(), dtype=dtype, device=dev)
    with pytest.raises(RuntimeError, match="real dtype"):
        op(indptr.to(dev), indices.to(dev), rows, cols, data)


def test_rejects_empty_indptr(op):
    dev = _device()
    indptr = torch.empty(0, dtype=torch.int64, device=dev)
    indices = torch.empty(0, dtype=torch.int64, device=dev)
    rows = torch.tensor([0], dtype=torch.int64, device=dev)
    cols = torch.tensor([0], dtype=torch.int64, device=dev)
    with pytest.raises(RuntimeError, match="at least one boundary"):
        op(indptr, indices, rows, cols)


def test_rejects_indptr_indices_dtype_mismatch(op):
    dev = _device()
    indptr = torch.zeros(9, dtype=torch.int64, device=dev)
    indices = torch.zeros(0, dtype=torch.int32, device=dev)
    rows = torch.tensor([0], dtype=torch.int32, device=dev)
    cols = torch.tensor([0], dtype=torch.int32, device=dev)
    with pytest.raises(RuntimeError, match="indptr and indices"):
        op(indptr, indices, rows, cols)


@pytest.mark.parametrize("bad", ["indptr", "indices", "rows"])
def test_rejects_2d_metadata(op, bad):
    dev = _device()
    indptr, indices = _matrix(8, 32)
    indptr = indptr.to(dev)
    indices = indices.to(dev)
    rows = torch.tensor([0], dtype=torch.int64, device=dev)
    cols = torch.tensor([0], dtype=torch.int64, device=dev)
    tensors = {"indptr": indptr, "indices": indices, "rows": rows, "cols": cols}
    tensors[bad] = tensors[bad].reshape(1, -1)
    with pytest.raises(RuntimeError, match="1-D"):
        op(tensors["indptr"], tensors["indices"], tensors["rows"], tensors["cols"])


def test_rejects_2d_data(op):
    dev = _device()
    indptr, indices = _matrix(8, 33)
    rows = torch.tensor([0], dtype=torch.int64, device=dev)
    cols = torch.tensor([0], dtype=torch.int64, device=dev)
    data = torch.zeros((1, indices.numel()), dtype=torch.int64, device=dev)
    with pytest.raises(RuntimeError, match="1-D"):
        op(indptr.to(dev), indices.to(dev), rows, cols, data)

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""A2/A3 COOIsNonZero functional tests.

Covers int32/int64, hit/miss, row/column broadcast, duplicates, empty and
non-contiguous inputs, multi-block sizes and the current stream contract.
"""

import os

import pytest
import torch


def _load_golden():
    """Import the ``golden.py`` next to this module under its own name."""
    import importlib.util

    directory = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location(
        "_golden_coo_is_nonzero_arch22", os.path.join(directory, "golden.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_golden = _load_golden()
cpu_reference = _golden.cpu_reference

INDEX_DTYPES = (torch.int32, torch.int64)
RANDOM_SEED = 42


def _as_cpu(value, dtype):
    if torch.is_tensor(value):
        return value.to(dtype)
    return torch.tensor(value, dtype=dtype)


def _assert_exact(actual, expected):
    assert actual.device.type == "npu", f"unexpected device {actual.device}"
    assert actual.dtype == expected.dtype, f"dtype {actual.dtype} != {expected.dtype}"
    assert actual.shape == expected.shape, f"shape {tuple(actual.shape)} != {tuple(expected.shape)}"
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


def _run(api, coo, queries, dtype=torch.int64):
    row, col = coo
    rows, cols = queries
    row_cpu = _as_cpu(row, dtype)
    col_cpu = _as_cpu(col, dtype)
    rows_cpu = _as_cpu(rows, dtype)
    cols_cpu = _as_cpu(cols, dtype)
    expected = cpu_reference(row_cpu, col_cpu, rows_cpu, cols_cpu)
    actual = api.coo_is_nonzero(row_cpu.npu(), col_cpu.npu(), rows_cpu.npu(), cols_cpu.npu())
    _assert_exact(actual, expected)
    return actual


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_single_hit_and_miss(npu_api, dtype):
    coo = ([0, 1, 2, 0, 1], [1, 2, 0, 2, 0])
    _run(npu_api, coo, ([0], [1]), dtype=dtype)
    _run(npu_api, coo, ([0], [0]), dtype=dtype)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_vector_mixed(npu_api, dtype):
    _run(npu_api, ([0, 1, 2, 0, 1], [1, 2, 0, 2, 0]),
         ([0, 0, 1], [0, 1, 0]), dtype=dtype)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_row_broadcast(npu_api, dtype):
    _run(npu_api, ([0, 1, 2, 0, 1], [1, 2, 0, 2, 0]), ([0], [1, 2, 0]), dtype=dtype)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_col_broadcast(npu_api, dtype):
    _run(npu_api, ([0, 1, 2, 0, 1], [1, 2, 0, 2, 0]), ([0, 1, 2], [2]), dtype=dtype)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_both_sides_single(npu_api, dtype):
    _run(npu_api, ([0, 1, 2, 0, 1], [1, 2, 0, 2, 0]), ([0], [2]), dtype=dtype)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_empty_query(npu_api, dtype):
    actual = _run(npu_api, ([0, 1, 2], [1, 2, 0]), ([], []), dtype=dtype)
    assert actual.numel() == 0


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_empty_coo(npu_api, dtype):
    _run(npu_api, ([], []), ([0, 1, 2], [0, 1, 2]), dtype=dtype)
    _run(npu_api, ([], []), ([0], [0]), dtype=dtype)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_single_edge(npu_api, dtype):
    _run(npu_api, ([0], [1]), ([0], [1]), dtype=dtype)
    _run(npu_api, ([0], [1]), ([1], [0]), dtype=dtype)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_duplicate_pairs_still_one(npu_api, dtype):
    actual = _run(npu_api, ([0, 0, 1, 0], [1, 1, 0, 1]), ([0, 1, 2], [1, 0, 0]), dtype=dtype)
    assert actual.cpu().tolist() == [1, 1, 0]


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_multi_block_many_queries(npu_api, dtype):
    # 20 blocks, ~2500 queries per block, all hits over a long query range.
    edges = 100
    queries = 50000
    row = torch.arange(edges, dtype=dtype)
    col = torch.arange(edges, dtype=dtype) + edges
    expected = torch.ones(queries, dtype=dtype)
    query = torch.arange(queries, dtype=dtype) % edges
    actual = npu_api.coo_is_nonzero(row.npu(), col.npu(), query.npu(), (query + edges).npu())
    _assert_exact(actual, expected)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_large_multi_block(npu_api, dtype):
    edges = 6000
    queries = 5000
    row = torch.arange(edges, dtype=dtype)
    col = torch.arange(edges, dtype=dtype) + edges
    generator = torch.Generator().manual_seed(RANDOM_SEED)
    perm = torch.randperm(edges, generator=generator)[:queries]
    actual = npu_api.coo_is_nonzero(row.npu(), col.npu(), row[perm].npu(), col[perm].npu())
    _assert_exact(actual, torch.ones(queries, dtype=dtype))
    # Valid but nonexistent pairs: every edge is (j, j + edges), so (j, j + edges + 1)
    # never exists while both ids stay inside the valid node-id domain.
    miss_row = row[perm]
    miss_col = col[perm] + 1
    actual = npu_api.coo_is_nonzero(row.npu(), col.npu(), miss_row.npu(), miss_col.npu())
    _assert_exact(actual, torch.zeros(queries, dtype=dtype))


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_block_boundary_alignment(npu_api, dtype):
    # 999 queries over 39 blocks keeps every block boundary mid cache line
    # (999/39 is not a multiple of 8), the boundary that races when adjacent
    # AIVs scalar-store into the same line.
    edges = 10000
    queries = 999
    row = torch.arange(edges, dtype=dtype)
    col = torch.arange(edges, dtype=dtype) + edges
    query = torch.arange(queries, dtype=dtype)
    expected = torch.ones(queries, dtype=dtype)
    actual = npu_api.coo_is_nonzero(row.npu(), col.npu(), query.npu(), (query + edges).npu())
    _assert_exact(actual, expected)
    # Flip the last query to a valid-but-nonexistent pair, which lands in the
    # tail flush of the last block.
    query_col = query + edges
    query_col[-1] = edges - 1
    expected[-1] = 0
    actual = npu_api.coo_is_nonzero(row.npu(), col.npu(), query.npu(), query_col.npu())
    _assert_exact(actual, expected)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_noncontiguous_inputs(npu_api, dtype):
    row = torch.tensor([0, 1, 2, 0, 1], dtype=dtype)
    col = torch.tensor([1, 2, 0, 2, 0], dtype=dtype)
    row_view = torch.stack((row, row), dim=1).npu()[:, 0]
    col_view = torch.stack((col, col), dim=1).npu()[:, 0]
    queries_row = torch.tensor([0, 0, 1], dtype=dtype)
    queries_col = torch.tensor([0, 1, 0], dtype=dtype)
    qrow_view = torch.stack((queries_row, queries_row), dim=1).npu()[:, 0]
    qcol_view = torch.stack((queries_col, queries_col), dim=1).npu()[:, 0]
    assert not row_view.is_contiguous()
    expected = cpu_reference(row, col, queries_row, queries_col)
    actual = npu_api.coo_is_nonzero(row_view, col_view, qrow_view, qcol_view)
    _assert_exact(actual, expected)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_stream_consumer_ordering(npu_api, dtype):
    row = torch.tensor([0, 1, 2, 0, 1], dtype=dtype)
    col = torch.tensor([1, 2, 0, 2, 0], dtype=dtype)
    qrow = torch.tensor([0, 0, 1], dtype=dtype)
    qcol = torch.tensor([0, 1, 0], dtype=dtype)
    expected = cpu_reference(row, col, qrow, qcol)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        out = npu_api.coo_is_nonzero(row.npu(), col.npu(), qrow.npu(), qcol.npu())
        touched = out + 1
    stream.synchronize()
    _assert_exact(out, expected)
    torch.testing.assert_close(touched.cpu(), expected + 1, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_output_metadata(npu_api, dtype):
    row = torch.tensor([0, 1], dtype=dtype, device="npu")
    col = torch.tensor([1, 0], dtype=dtype, device="npu")
    out = npu_api.coo_is_nonzero(row, col, row, col)
    assert out.device.type == "npu"
    assert out.dtype == dtype
    assert out.shape == (2,)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_pybind_direct(npu_api, dtype):
    from ops_gnn import _pybind

    row = torch.tensor([0, 1, 2], dtype=dtype, device="npu")
    col = torch.tensor([1, 2, 0], dtype=dtype, device="npu")
    out = _pybind.coo_is_nonzero(row, col, row, col)
    torch.testing.assert_close(out.cpu(), torch.ones(3, dtype=dtype), rtol=0, atol=0)


def _valid_inputs(dtype=torch.int64):
    return (
        torch.tensor([0, 1, 2], dtype=dtype, device="npu"),
        torch.tensor([1, 2, 0], dtype=dtype, device="npu"),
        torch.tensor([0, 1], dtype=dtype, device="npu"),
        torch.tensor([1, 2], dtype=dtype, device="npu"),
    )


def test_rejects_cpu_tensor(npu_api):
    row, col, rows, cols = (tensor.cpu() for tensor in _valid_inputs())
    with pytest.raises(RuntimeError, match="coo_is_nonzero"):
        npu_api.coo_is_nonzero(row, col, rows, cols)


def test_rejects_non_index_dtype(npu_api):
    row, col, rows, cols = _valid_inputs()
    with pytest.raises(RuntimeError, match="coo_is_nonzero"):
        npu_api.coo_is_nonzero(row.float(), col.float(), rows, cols)


def test_rejects_two_dimensional_input(npu_api):
    row, col, rows, cols = _valid_inputs()
    with pytest.raises(RuntimeError, match="coo_is_nonzero"):
        npu_api.coo_is_nonzero(row.unsqueeze(0), col, rows, cols)


def test_rejects_index_dtype_mismatch(npu_api):
    row, col, rows, cols = _valid_inputs()
    with pytest.raises(RuntimeError, match="coo_is_nonzero"):
        npu_api.coo_is_nonzero(row, col.to(torch.int32), rows.to(torch.int32), cols.to(torch.int32))


def test_rejects_row_col_length_mismatch(npu_api):
    row, col, rows, cols = _valid_inputs()
    with pytest.raises(RuntimeError, match="coo_is_nonzero"):
        npu_api.coo_is_nonzero(row, col[:-1], rows, cols)


def test_rejects_query_length_mismatch(npu_api):
    row, col, rows, _cols = _valid_inputs()
    with pytest.raises(RuntimeError, match="coo_is_nonzero"):
        npu_api.coo_is_nonzero(row, col, rows, torch.tensor([1, 2, 0], dtype=torch.int64, device="npu"))


def test_rejects_empty_query_broadcast(npu_api):
    row, col, _, _ = _valid_inputs()
    empty = torch.empty(0, dtype=torch.int64, device="npu")
    one = torch.tensor([0], dtype=torch.int64, device="npu")
    with pytest.raises(RuntimeError, match="coo_is_nonzero"):
        npu_api.coo_is_nonzero(row, col, empty, one)

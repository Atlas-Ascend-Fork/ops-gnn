# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""A2/A3 COOGetDataAndIndices functional tests.

Covers int32/int64, single/multi match, duplicate queries and edges, row/column
broadcast, optional data, empty inputs, non-contiguous inputs, COO tile
boundaries, multi-block queries and int64 values above 2**31; every expectation
comes from ``golden.py``.
"""

import os

import pytest
import torch


def _load_golden():
    """Import the ``golden.py`` next to this module under its own name."""
    import importlib.util

    directory = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location(
        "_golden_coo_get_data_and_indices_arch22", os.path.join(directory, "golden.py")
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


def _run(api, coo, queries, data=None, dtype=torch.int64):
    row, col = coo
    rows, cols = queries
    row_cpu = _as_cpu(row, dtype)
    col_cpu = _as_cpu(col, dtype)
    rows_cpu = _as_cpu(rows, dtype)
    cols_cpu = _as_cpu(cols, dtype)
    data_cpu = None if data is None else _as_cpu(data, dtype)
    expected = cpu_reference(row_cpu, col_cpu, rows_cpu, cols_cpu, data_cpu)
    actual = api.coo_get_data_and_indices(
        row_cpu.npu(),
        col_cpu.npu(),
        rows_cpu.npu(),
        cols_cpu.npu(),
        None if data is None else data_cpu.npu(),
    )
    assert isinstance(actual, tuple) and len(actual) == 3
    for got, want in zip(actual, expected):
        _assert_exact(got, want)
    return actual


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_single_match(npu_api, dtype):
    _run(npu_api, ([0, 1, 2], [1, 2, 0]), ([1], [2]), dtype=dtype)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_no_match_returns_empty(npu_api, dtype):
    actual = _run(npu_api, ([0, 1, 2], [1, 2, 0]), ([9, 8], [9, 8]), dtype=dtype)
    for tensor in actual:
        assert tensor.numel() == 0


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_every_matching_edge_is_returned(npu_api, dtype):
    # (0, 1) appears three times and (1, 0) once; all matches must be returned.
    _run(npu_api, ([0, 0, 1, 0], [1, 1, 0, 1]), ([0, 1], [1, 0]), dtype=dtype)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_duplicate_queries_repeat_results(npu_api, dtype):
    coo = ([0, 0, 1, 0], [1, 1, 0, 1])
    _run(npu_api, coo, ([0, 0, 0], [1, 1, 1]), dtype=dtype)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_row_broadcast(npu_api, dtype):
    _run(npu_api, ([0, 1, 2, 0], [1, 2, 0, 1]), ([0], [1, 2, 0]), dtype=dtype)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_col_broadcast(npu_api, dtype):
    _run(npu_api, ([0, 1, 2, 0], [1, 2, 0, 1]), ([1, 2, 0], [1]), dtype=dtype)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_both_sides_single(npu_api, dtype):
    _run(npu_api, ([0, 0, 1], [1, 1, 0]), ([0], [1]), dtype=dtype)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_data_values(npu_api, dtype):
    row = [0, 0, 1, 0]
    col = [1, 1, 0, 1]
    data = [7, 9, 11, 13]
    actual = _run(npu_api, (row, col), ([0, 1], [1, 0]), data=data, dtype=dtype)
    assert actual[2].cpu().tolist() == [7, 9, 13, 11]


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_empty_data_falls_back_to_edge_index(npu_api, dtype):
    row = [0, 0, 1]
    col = [1, 1, 0]
    _run(npu_api, (row, col), ([0], [1]), data=[], dtype=dtype)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_empty_coo(npu_api, dtype):
    actual = _run(npu_api, ([], []), ([0, 1], [1, 0]), dtype=dtype)
    for tensor in actual:
        assert tensor.numel() == 0


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_empty_queries(npu_api, dtype):
    actual = _run(npu_api, ([0, 1], [1, 0]), ([], []), dtype=dtype)
    for tensor in actual:
        assert tensor.numel() == 0


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_non_contiguous_inputs(npu_api, dtype):
    row = torch.arange(0, 8, dtype=dtype)[::2]
    col = torch.arange(8, 16, dtype=dtype)[::2]
    rows = torch.tensor([0, 2, 4, 6, 8], dtype=dtype)[::2]
    cols = torch.tensor([8, 10, 12, 14, 16], dtype=dtype)[::2]
    expected = cpu_reference(row, col, rows, cols)
    actual = npu_api.coo_get_data_and_indices(row.npu(), col.npu(), rows.npu(), cols.npu())
    for got, want in zip(actual, expected):
        _assert_exact(got, want)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_int64_values_above_int32(npu_api, dtype):
    if dtype != torch.int64:
        pytest.skip("requires int64 ids")
    base = 1 << 40
    row = [base, base, base + 1, base]
    col = [base + 5, base + 5, base, base + 5]
    _run(npu_api, (row, col), ([base, base + 1], [base + 5, base]), dtype=dtype)


@pytest.mark.parametrize("edges,queries", [(4095, 3), (4096, 3), (4097, 3), (5000, 7)])
def test_int32_tile_boundaries(npu_api, edges, queries):
    row = [i % 17 for i in range(edges)]
    col = [i % 5 for i in range(edges)]
    query_rows = [edges - 1 - k for k in range(queries)]
    query_cols = [query_rows[k] % 5 for k in range(queries)]
    _run(npu_api, (row, col), (query_rows, query_cols), dtype=torch.int32)


@pytest.mark.parametrize("edges,queries", [(1023, 3), (1024, 3), (1025, 3), (3000, 5)])
def test_int64_tile_boundaries(npu_api, edges, queries):
    row = [i % 17 for i in range(edges)]
    col = [i % 5 for i in range(edges)]
    query_rows = [edges - 1 - k for k in range(queries)]
    query_cols = [query_rows[k] % 5 for k in range(queries)]
    _run(npu_api, (row, col), (query_rows, query_cols), dtype=torch.int64)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_multi_block_queries(npu_api, dtype):
    generator = torch.Generator().manual_seed(RANDOM_SEED)
    edges = 300
    row = torch.randint(0, 64, (edges,), generator=generator, dtype=dtype)
    col = torch.randint(0, 64, (edges,), generator=generator, dtype=dtype)
    queries = 5000
    pick = torch.randint(0, edges, (queries,), generator=generator)
    rows = row[pick]
    cols = col[pick]
    expected = cpu_reference(row, col, rows, cols)
    actual = npu_api.coo_get_data_and_indices(row.npu(), col.npu(), rows.npu(), cols.npu())
    for got, want in zip(actual, expected):
        _assert_exact(got, want)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_output_boundary_not_cache_line_aligned(npu_api, dtype):
    # 1030 one-match queries over 1030 edges: block boundaries land mid 64-byte
    # line (offsets 206/412/618/824 -> mod 16 = 14/12/10/8), so the staged
    # DataCopyPad writes cross the line boundary every block.
    edges = 1030
    row = torch.arange(edges, dtype=dtype)
    col = torch.arange(edges, dtype=dtype)
    _run(npu_api, (row, col), (row.clone(), col.clone()), dtype=dtype)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_small_query_large_coo_uses_multiple_blocks(npu_api, dtype):
    # Ten queries over 100k edges: the grid must follow Q x E work, not Q alone.
    edges = 100_000
    row = torch.arange(edges, dtype=dtype)
    col = torch.arange(edges, dtype=dtype)
    picked = torch.tensor([0, 1, 500, 999, 2000, 5000, 9999, 20000, 50000, 99999], dtype=dtype)
    actual = _run(npu_api, (row, col), (row[picked], col[picked]), dtype=dtype)
    torch.testing.assert_close(actual[2].cpu(), picked)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_large_work_ratio_is_capped(npu_api, dtype):
    # Q x E = 1e8 asks for ~382 work blocks; the grid must be capped at the
    # physical AIV count and still produce exact results. One edge per row keeps
    # the expectation computable without a Python double loop.
    queries, edges = 1_000_000, 100
    row = torch.arange(edges, dtype=dtype)
    col = torch.zeros(edges, dtype=dtype)
    rows = torch.arange(queries, dtype=dtype) % edges
    cols = torch.zeros(queries, dtype=dtype)
    out_rows, out_cols, out_data = npu_api.coo_get_data_and_indices(
        row.npu(), col.npu(), rows.npu(), cols.npu())
    assert out_rows.numel() == queries
    torch.testing.assert_close(out_rows.cpu(), rows)
    torch.testing.assert_close(out_cols.cpu(), cols)
    torch.testing.assert_close(out_data.cpu(), rows)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_rejects_bad_dtype(npu_api, dtype):
    row = torch.tensor([0, 1], dtype=dtype)
    bad = row.float().npu()
    with pytest.raises(RuntimeError):
        npu_api.coo_get_data_and_indices(bad, bad, bad, bad)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_rejects_mismatched_lengths(npu_api, dtype):
    row = torch.tensor([0, 1], dtype=dtype).npu()
    col = torch.tensor([1, 0], dtype=dtype).npu()
    rows = torch.tensor([0, 1, 0], dtype=dtype).npu()
    cols = torch.tensor([0, 1], dtype=dtype).npu()
    with pytest.raises(RuntimeError):
        npu_api.coo_get_data_and_indices(row, col, rows, cols)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_rejects_empty_coo_with_nonempty_queries(npu_api, dtype):
    empty = torch.empty(0, dtype=dtype).npu()
    rows = torch.tensor([0], dtype=dtype).npu()
    cols = torch.tensor([0], dtype=dtype).npu()
    actual = npu_api.coo_get_data_and_indices(empty, empty, rows, cols)
    for tensor in actual:
        assert tensor.numel() == 0

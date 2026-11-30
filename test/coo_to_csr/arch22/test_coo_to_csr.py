# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Functional tests of ``coo_to_csr`` for the arch22 build (A2/A3, dav-2201)."""

import importlib.util
import os

import pytest
import torch


def _load_golden():
    """Import the ``golden.py`` next to this module under its own name."""
    directory = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location(
        "_golden_coo_to_csr_arch22", os.path.join(directory, "golden.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_golden = _load_golden()


def run(npu_api, row, col, num_rows, data=None, dtype=None):
    """Call the operator on NPU and bring the three outputs back to the host."""
    row = torch.as_tensor(row).to(dtype or torch.int64)
    col = torch.as_tensor(col).to(dtype or torch.int64)
    data_npu = None
    if data is not None:
        data = torch.as_tensor(data).to(dtype or torch.int64)
        data_npu = data.npu()
    indptr, indices, out_data = npu_api.coo_to_csr(
        row.npu(), col.npu(), num_rows, data_npu)
    return indptr.cpu(), indices.cpu(), out_data.cpu()


def assert_matches(got, expected):
    indptr, indices, out_data = got
    exp_ptr, exp_idx, exp_data = expected
    if not torch.equal(indptr, exp_ptr):
        raise AssertionError(f"indptr {indptr.tolist()} != {exp_ptr.tolist()}")
    if not torch.equal(indices, exp_idx):
        raise AssertionError(f"indices {indices.tolist()} != {exp_idx.tolist()}")
    if not torch.equal(out_data, exp_data):
        raise AssertionError(f"data {out_data.tolist()} != {exp_data.tolist()}")


# (row ids, column ids, number of rows). Row ids must lie in [0, num_rows).
COO_CASES = [
    pytest.param([2, 0, 2], [1, 0, 3], 4, id="two_by_three"),
    pytest.param([0, 1, 2], [1, 2, 0], 5, id="cycle"),
    pytest.param([], [], 5, id="empty_graph"),
    pytest.param([0, 0, 0, 0], [2, 0, 2, 1], 3, id="single_row"),
    pytest.param([0, 1, 2, 3], [0, 0, 0, 0], 4, id="single_column"),
    pytest.param([0, 1, 2], [0, 1, 2], 3, id="diagonal"),
    pytest.param([0, 3], [2, 2], 5, id="empty_rows_between"),
    pytest.param([0] * 10, list(range(10)), 2, id="hot_row"),
    pytest.param([4, 0, 1, 0, 4, 2, 2, 3, 0], [3, 0, 2, 1, 0, 3, 2, 1, 0], 5,
                 id="unsorted_rows"),
    pytest.param([], [], 7, id="no_edges_many_rows"),
    pytest.param([0, 3, 3, 5, 9, 9, 9, 10], [4, 4, 4, 0, 1, 5, 2, 2], 11,
                 id="empty_rows_and_duplicates"),
    pytest.param(list(range(999)), [0] * 999, 1000, id="one_column_many_rows"),
    pytest.param([0, 1, 2, 3, 4], [4, 3, 2, 1, 0], 5, id="anti_diagonal"),
    pytest.param([0, 2, 2, 2, 2, 2, 3], [0, 5, 1, 2, 3, 4, 6], 8, id="long_empty_rows"),
    pytest.param([3, 3, 3, 0], [1, 1, 2, 0], 4, id="duplicate_edges"),
]


class TestCooToCsr:
    """``coo_to_csr`` against its stable-sort CPU reference."""

    @pytest.mark.npu
    @pytest.mark.parametrize("row,col,num_rows", COO_CASES)
    def test_forward_matches_reference(self, npu_api, row, col, num_rows):
        got = run(npu_api, row, col, num_rows)
        expected = _golden.coo_to_csr_reference(row, col, num_rows)
        assert_matches(got, expected)

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
    @pytest.mark.parametrize("row,col,num_rows", [
        pytest.param([2, 0, 2], [1, 0, 3], 4, id="two_by_three"),
        pytest.param([0, 1, 1, 4, 9, 0, 4, 9, 1], [3, 0, 2, 0, 1, 3, 3, 2, 0], 10,
                     id="unsorted"),
        pytest.param([], [], 6, id="empty"),
    ])
    def test_index_dtype(self, npu_api, dtype, row, col, num_rows):
        got = run(npu_api, row, col, num_rows, dtype=dtype)
        expected = _golden.coo_to_csr_reference(row, col, num_rows)
        assert_matches(got, expected)
        if got[0].dtype != dtype:
            raise AssertionError(f"indptr dtype {got[0].dtype} != {dtype}")

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
    @pytest.mark.parametrize("row,col,num_rows,data", [
        pytest.param([2, 0, 2], [1, 0, 3], 4, [10, 20, 30], id="two_by_three"),
        pytest.param([0, 2, 0, 2], [1, 1, 0, 0], 3, [7, 8, 9, 10], id="duplicates"),
        pytest.param([], [], 3, [], id="empty"),
    ])
    def test_explicit_data(self, npu_api, dtype, row, col, num_rows, data):
        got = run(npu_api, row, col, num_rows, data=data, dtype=dtype)
        expected = _golden.coo_to_csr_reference(row, col, num_rows, data)
        assert_matches(got, expected)
        # Without data the same conversion must emit the edge ids.
        got_iota = run(npu_api, row, col, num_rows, dtype=dtype)
        expected_iota = _golden.coo_to_csr_reference(row, col, num_rows)
        assert_matches(got_iota, expected_iota)

    @pytest.mark.npu
    def test_non_contiguous_inputs(self, npu_api):
        full_row = torch.tensor([0, 9, 1, 9, 2, 9], dtype=torch.int64)
        full_col = torch.tensor([3, 9, 4, 9, 5, 9], dtype=torch.int64)
        full_data = torch.tensor([30, 9, 40, 9, 50, 9], dtype=torch.int64)
        # Slice on the device: moving a strided CPU view to the NPU would
        # materialise it as a contiguous tensor and hide this path.
        row = full_row.npu()[::2]
        col = full_col.npu()[::2]
        data = full_data.npu()[::2]
        if row.is_contiguous() or col.is_contiguous() or data.is_contiguous():
            raise AssertionError("the inputs must be non-contiguous NPU views")
        got = npu_api.coo_to_csr(row, col, 4, data)
        got = (got[0].cpu(), got[1].cpu(), got[2].cpu())
        expected = _golden.coo_to_csr_reference(
            full_row[::2], full_col[::2], 4, full_data[::2])
        assert_matches(got, expected)

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype,nnz", [(torch.int64, 50000), (torch.int32, 50000)])
    @pytest.mark.parametrize("num_rows", [11760, 11761, 30000])
    def test_many_rows(self, npu_api, dtype, nnz, num_rows):
        row, col = _golden.random_coo(num_rows, 1024, nnz, seed=num_rows, dtype=dtype)
        got = run(npu_api, row, col, num_rows)
        assert_matches(got, _golden.coo_to_csr_reference(row, col, num_rows))

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype,num_rows", [(torch.int64, 500000), (torch.int32, 1000000)])
    def test_multiple_row_bands(self, npu_api, dtype, num_rows):
        # A band holds a whole AIV budget times the AIV count worth of rows; these
        # row counts force the host to launch the kernel pair more than once.
        nnz = 1000000
        row, col = _golden.random_coo(num_rows, 4096, nnz, seed=21, dtype=dtype)
        got = run(npu_api, row, col, num_rows)
        assert_matches(got, _golden.coo_to_csr_reference(row, col, num_rows))

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
    def test_large_multi_band_with_data(self, npu_api, dtype):
        row, col = _golden.random_coo(200000, 4096, 500000, seed=11, dtype=dtype)
        generator = torch.Generator().manual_seed(12)
        data = torch.randint(0, 1 << 20, (col.numel(),), generator=generator).to(dtype)
        got = run(npu_api, row, col, 200000, data=data)
        assert_matches(got, _golden.coo_to_csr_reference(row, col, 200000, data))

    @pytest.mark.npu
    def test_repeated_runs_are_identical(self, npu_api):
        row, col = _golden.random_coo(4096, 512, 20000, seed=3)
        first = run(npu_api, row, col, 4096)
        second = run(npu_api, row, col, 4096)
        assert_matches(second, first)

    @pytest.mark.npu
    def test_runs_on_a_private_stream(self, npu_api):
        row, col = _golden.random_coo(1024, 128, 4096, seed=5)
        expected = _golden.coo_to_csr_reference(row, col, 1024)
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            indptr, indices, data = npu_api.coo_to_csr(
                row.npu(), col.npu(), 1024)
        torch.npu.current_stream().wait_stream(stream)
        assert_matches((indptr.cpu(), indices.cpu(), data.cpu()), expected)

    @pytest.mark.npu
    @pytest.mark.parametrize("row,col,num_rows,match", [
        pytest.param([0, 1, 2], [0, 1, 2], 2, "row ids outside", id="row_equals_num_rows"),
        pytest.param([0, -1], [0, 1], 3, "row ids outside", id="negative_row"),
        pytest.param([0], [0], 0, "row ids outside", id="no_rows_with_edge"),
    ])
    def test_out_of_range_rows(self, npu_api, row, col, num_rows, match):
        with pytest.raises(RuntimeError, match=match):
            npu_api.coo_to_csr(torch.tensor(row, device="npu"),
                               torch.tensor(col, device="npu"), num_rows)

    @pytest.mark.npu
    def test_invalid_arguments(self, npu_api):
        row = torch.tensor([0, 1, 2], device="npu")
        col = torch.tensor([0, 1, 2], device="npu")
        with pytest.raises(ValueError, match="same length"):
            npu_api.coo_to_csr(row, col[:2], 3)
        with pytest.raises(ValueError, match="non-negative"):
            npu_api.coo_to_csr(row, col, -1)
        with pytest.raises(ValueError, match="same device"):
            npu_api.coo_to_csr(row, col.cpu(), 3)
        with pytest.raises(RuntimeError, match="Ascend NPU"):
            npu_api.coo_to_csr(row.cpu(), col.cpu(), 3)
        with pytest.raises(TypeError, match="dtype"):
            npu_api.coo_to_csr(torch.tensor([0], dtype=torch.int16, device="npu"),
                               torch.tensor([0], dtype=torch.int16, device="npu"), 3)
        with pytest.raises(TypeError, match="dtype"):
            npu_api.coo_to_csr(row, col.to(torch.int32), 3)
        with pytest.raises(TypeError, match="dtype"):
            npu_api.coo_to_csr(row, col, 3, torch.ones(3, device="npu"))
        with pytest.raises(ValueError, match="one entry per edge"):
            npu_api.coo_to_csr(row, col, 3, torch.ones(2, dtype=torch.int64, device="npu"))
        with pytest.raises(ValueError, match="1-D"):
            npu_api.coo_to_csr(row.unsqueeze(0), col, 3)
        with pytest.raises(RuntimeError, match="uint32"):
            npu_api.coo_to_csr(row, col, 2 ** 32)

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared sample_adj contract, shapes, contexts and validation suites."""

import importlib.util
from pathlib import Path

import pytest
import torch

_spec = importlib.util.spec_from_file_location(
    "_golden_sample_adj_common_cases", Path(__file__).resolve().parent / "golden.py")
golden = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(golden)


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def run_public(npu_api, rowptr, col, idx, num_neighbors, replace=False, seed=0):
    return npu_api.sample_adj(rowptr.npu(), col.npu(), idx.npu(), num_neighbors,
                              replace=replace, seed=seed)


def assert_exact(case, rowptr, col, idx, num_neighbors, replace, seed, actual):
    expected = golden.reference(rowptr, col, idx, num_neighbors, replace, seed, rowptr.dtype)
    check(len(actual) == 4, f"{case}: expected four output tensors")
    for index, (got, want) in enumerate(zip(actual, expected)):
        got_cpu = got.cpu()
        check(got.dtype == want.dtype, f"{case}: output {index} dtype mismatch")
        check(got.device.type == "npu", f"{case}: output {index} must be on NPU")
        check(torch.equal(got_cpu, want),
              f"{case}: output {index} differs from reference: "
              f"{got_cpu.tolist()} != {want.tolist()}")
    golden.check_contract(rowptr, col, idx, *[t.cpu() for t in actual],
                          num_neighbors, replace=replace)


def assert_valid(case, rowptr, col, idx, num_neighbors, replace, actual):
    check(len(actual) == 4, f"{case}: expected four output tensors")
    for index, got in enumerate(actual):
        check(got.device.type == "npu", f"{case}: output {index} must be on NPU")
        check(got.dtype == rowptr.dtype, f"{case}: output {index} dtype mismatch")
    golden.check_contract(rowptr, col, idx, *[t.cpu() for t in actual],
                          num_neighbors, replace=replace)


@pytest.mark.usefixtures("npu_api")
class SampleAdjContractSuite:
    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
    @pytest.mark.parametrize("num_neighbors", [-1, 0, 1, 2, 5])
    @pytest.mark.parametrize("replace", [False, True])
    def test_unit_graph(self, npu_api, dtype, num_neighbors, replace):
        rowptr = torch.tensor([0, 3, 5, 6, 6, 10], dtype=dtype)
        col = torch.tensor([1, 2, 3, 0, 2, 3, 0, 1, 2, 3], dtype=dtype)
        idx = torch.tensor([4, 0, 3], dtype=dtype)
        actual = run_public(npu_api, rowptr, col, idx, num_neighbors, replace, 123)
        assert_exact(f"unit {dtype} k={num_neighbors} r={replace}",
                     rowptr, col, idx, num_neighbors, replace, 123, actual)

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
    def test_full_neighbors_order(self, npu_api, dtype):
        rowptr = torch.tensor([0, 3, 5, 6, 6, 10], dtype=dtype)
        col = torch.tensor([1, 2, 3, 0, 2, 3, 0, 1, 2, 3], dtype=dtype)
        idx = torch.tensor([1, 0], dtype=dtype)
        out_rowptr, out_col, n_id, e_id = run_public(npu_api, rowptr, col, idx, -1)
        check(out_rowptr.cpu().tolist() == [0, 2, 5], "full rowptr mismatch")
        check(n_id.cpu().tolist() == [1, 0, 2, 3], "full n_id mismatch")
        check(out_col.cpu().tolist() == [1, 2, 0, 2, 3], "full col mismatch")
        check(e_id.cpu().tolist() == [3, 4, 0, 1, 2], "full eid mismatch")

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
    def test_negative_fanout_is_keep_all(self, npu_api, dtype):
        rowptr, col = golden.make_csr(24, 123, dtype, seed=5)
        idx = golden.make_idx(24, 11, seed=5).to(dtype)
        for fanout in (-1, -2, -100):
            actual = run_public(npu_api, rowptr, col, idx, fanout, False, 9)
            assert_exact(f"keepall {fanout}", rowptr, col, idx, -1, False, 9, actual)

    @pytest.mark.npu
    def test_empty_idx_and_empty_edges(self, npu_api):
        rowptr, col = golden.make_csr(16, 64, torch.int64, seed=3)
        for dtype in (torch.int32, torch.int64):
            empty_idx = torch.empty(0, dtype=dtype)
            actual = run_public(npu_api, rowptr.to(dtype), col.to(dtype), empty_idx, 2)
            check(actual[0].cpu().tolist() == [0], "empty idx rowptr must be [0]")
            check(actual[1].numel() == actual[2].numel() == actual[3].numel() == 0,
                  "empty idx must produce empty edges and n_id")
        empty_col = torch.empty(0, dtype=torch.int32)
        zero_rp = torch.zeros(5, dtype=torch.int32)
        idx = torch.tensor([3, 1], dtype=torch.int32)
        actual = run_public(npu_api, zero_rp, empty_col, idx, -1, seed=1)
        check(actual[0].cpu().tolist() == [0, 0, 0], "zero-degree graph rowptr")
        check(actual[1].numel() == actual[3].numel() == 0, "zero-degree graph edges")
        check(actual[2].cpu().tolist() == idx.tolist(), "zero-degree graph n_id")

    @pytest.mark.npu
    def test_zero_degree_rows(self, npu_api):
        rowptr = torch.tensor([0, 0, 3, 3, 5, 5], dtype=torch.int64)
        col = torch.tensor([1, 2, 3, 0, 2], dtype=torch.int64)
        idx = torch.tensor([0, 2, 4, 1], dtype=torch.int64)
        for num_neighbors in (-1, 0, 4):
            for replace in (False, True):
                actual = run_public(npu_api, rowptr, col, idx, num_neighbors, replace, 7)
                assert_exact("zero degree", rowptr, col, idx, num_neighbors, replace, 7, actual)

    @pytest.mark.npu
    def test_duplicate_idx(self, npu_api):
        rowptr, col = golden.make_csr(16, 96, torch.int64, seed=12)
        idx = torch.tensor([9, 1, 9, 0, 15, 1], dtype=torch.int64)
        for num_neighbors in (-1, 4):
            for replace in (False, True):
                actual = run_public(npu_api, rowptr, col, idx, num_neighbors, replace, 77)
                assert_exact("duplicate idx", rowptr, col, idx, num_neighbors, replace, 77, actual)

    @pytest.mark.npu
    def test_duplicate_edges_sort_ties(self, npu_api):
        rowptr = torch.tensor([0, 3, 3], dtype=torch.int64)
        col = torch.tensor([2, 1, 1], dtype=torch.int64)
        idx = torch.tensor([0], dtype=torch.int64)
        for num_neighbors in (-1, 2):
            for replace in (False, True):
                actual = run_public(npu_api, rowptr, col, idx, num_neighbors, replace, 19)
                assert_exact("duplicate edges", rowptr, col, idx, num_neighbors, replace, 19,
                             actual)

    @pytest.mark.npu
    def test_non_contiguous_inputs(self, npu_api):
        rowptr_cpu, col_cpu = golden.make_csr(64, 512, torch.int64, seed=21)
        idx_cpu = golden.make_idx(64, 23, seed=21)
        rowptr = torch.stack((rowptr_cpu, rowptr_cpu), dim=1)[:, 0]
        col = torch.stack((col_cpu, col_cpu), dim=1)[:, 0]
        idx = torch.stack((idx_cpu, idx_cpu), dim=1)[:, 0]
        actual = run_public(npu_api, rowptr, col, idx, 6, True, 9)
        assert_exact("non-contiguous", rowptr_cpu, col_cpu, idx_cpu, 6, True, 9, actual)

    @pytest.mark.npu
    def test_long_rows_and_fallback_sort(self, npu_api):
        degree = 20000
        rowptr = torch.tensor([0, degree], dtype=torch.int64)
        col = torch.arange(degree, dtype=torch.int64).flip(0)
        idx = torch.tensor([0], dtype=torch.int64)
        for num_neighbors, replace in ((-1, False), (20000, True), (20000, False)):
            actual = run_public(npu_api, rowptr, col, idx, num_neighbors, replace, 2026)
            assert_exact(f"long row k={num_neighbors} r={replace}", rowptr, col, idx,
                         num_neighbors, replace, 2026, actual)

    @pytest.mark.npu
    def test_replace_uniform(self, npu_api):
        degree = 3 * (1 << 14)
        rowptr = torch.tensor([0, degree], dtype=torch.int64)
        col = torch.arange(degree, dtype=torch.int64)
        idx = torch.tensor([0], dtype=torch.int64)
        out_rowptr, out_col, n_id, e_id = run_public(npu_api, rowptr, col, idx, 10000,
                                                     True, 12345)
        check(out_rowptr.cpu().tolist() == [0, 10000], "uniform rowptr")
        check(n_id[0].cpu().item() == 0, "uniform n_id must start with idx")
        assert_valid("replace uniform contract", rowptr, col, idx, 10000, True,
                     (out_rowptr, out_col, n_id, e_id))
        fraction = (e_id.cpu() < degree // 3).float().mean().item()
        check(abs(fraction - 1.0 / 3.0) < 0.05, f"non-uniform fraction {fraction}")


@pytest.mark.usefixtures("npu_api")
class SampleAdjShapesSuite:
    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
    @pytest.mark.parametrize("n,e,q,k", [
        (6, 12, 4, 3),
        (128, 1024, 128, 8),
        (128, 0, 3, 2),
        (32, 992, 16, 0),
        (300, 1200, 300, 100),
        (2048, 66003, 1031, 8),
        (8192, 65536, 4096, 8),
    ])
    def test_exact_shapes(self, npu_api, dtype, n, e, q, k):
        rowptr, col = golden.make_csr(n, e, dtype, seed=n + e)
        idx = golden.make_idx(n, q, seed=n * 7 + q).to(dtype)
        actual = run_public(npu_api, rowptr, col, idx, k, False, 321)
        assert_exact(f"shape n={n} e={e} q={q} k={k} {dtype}",
                     rowptr, col, idx, k, False, 321, actual)

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
    @pytest.mark.parametrize("q", [255, 256, 257, 511, 512, 513])
    def test_chunk_boundaries(self, npu_api, dtype, q):
        n, e = 600, 2400
        rowptr, col = golden.make_csr(n, e, dtype, seed=q)
        idx = golden.make_idx(n, q, seed=q).to(dtype)
        actual = run_public(npu_api, rowptr, col, idx, 7, True, q)
        assert_exact(f"chunk q={q} {dtype}", rowptr, col, idx, 7, True, q, actual)

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
    def test_multi_core_cache_lines(self, npu_api, dtype):
        rowptr, col = golden.make_csr(4096, 128 * 1024, dtype, seed=17)
        idx = golden.make_idx(4096, 2000, seed=17).to(dtype)
        for quant in (7, 8):
            actual = run_public(npu_api, rowptr, col, idx, quant, True, 17)
            assert_exact(f"cache line q={quant} {dtype}", rowptr, col, idx,
                         quant, True, 17, actual)

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
    def test_presync_capacity_path(self, npu_api, dtype):
        n, e, q = 1000, 8000, 700
        rowptr, col = golden.make_csr(n, e, dtype, seed=44)
        idx = golden.make_idx(n, q, seed=44).to(dtype)
        for num_neighbors, replace in ((-1, False), (20000, False), (20000, True)):
            actual = run_public(npu_api, rowptr, col, idx, num_neighbors, replace, 44)
            assert_exact(f"presync {num_neighbors} {replace}", rowptr, col, idx,
                         num_neighbors, replace, 44, actual)


@pytest.mark.usefixtures("npu_api")
class SampleAdjContextsSuite:
    @pytest.mark.npu
    def test_seed_reproducible(self, npu_api):
        rowptr, col = golden.make_csr(128, 4096, torch.int64, seed=3)
        idx = golden.make_idx(128, 64, seed=3)
        first = run_public(npu_api, rowptr, col, idx, 8, True, 2026)
        second = run_public(npu_api, rowptr, col, idx, 8, True, 2026)
        other = run_public(npu_api, rowptr, col, idx, 8, True, 2027)
        for a, b in zip(first, second):
            check(torch.equal(a.cpu(), b.cpu()), "same seed must reproduce")
        check(not torch.equal(first[3].cpu(), other[3].cpu()), "different seeds should differ")

    @pytest.mark.npu
    def test_default_seed_valid(self, npu_api):
        rowptr, col = golden.make_csr(32, 256, torch.int64, seed=8)
        idx = golden.make_idx(32, 16, seed=8)
        actual = npu_api.sample_adj(rowptr.npu(), col.npu(), idx.npu(), 4, replace=True)
        assert_valid("default seed", rowptr, col, idx, 4, True, actual)

    @pytest.mark.npu
    def test_inference_mode(self, npu_api):
        rowptr, col = golden.make_csr(64, 512, torch.int64, seed=13)
        idx = golden.make_idx(64, 32, seed=13)
        with torch.inference_mode():
            actual = run_public(npu_api, rowptr, col, idx, 5, False, 13)
        assert_exact("inference", rowptr, col, idx, 5, False, 13, actual)

    @pytest.mark.npu
    def test_non_default_stream(self, npu_api):
        rowptr, col = golden.make_csr(64, 512, torch.int64, seed=29)
        idx = golden.make_idx(64, 32, seed=29)
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            actual = run_public(npu_api, rowptr, col, idx, 5, False, 29)
            consumed = actual[1] + 0
        stream.synchronize()
        check(consumed.device.type == "npu", "consumer must stay on device")
        assert_exact("non-default stream", rowptr, col, idx, 5, False, 29, actual)

    @pytest.mark.npu
    def test_repeated_execution_stable(self, npu_api):
        rowptr, col = golden.make_csr(256, 2048, torch.int64, seed=31)
        idx = golden.make_idx(256, 100, seed=31)
        expected = golden.reference(rowptr, col, idx, 6, True, 88, torch.int64)
        rp, ci, ii = rowptr.npu(), col.npu(), idx.npu()
        for _ in range(3):
            actual = npu_api.sample_adj(rp, ci, ii, 6, replace=True, seed=88)
            for got, want in zip(actual, expected):
                check(torch.equal(got.cpu(), want), "repeated execution changed")


@pytest.mark.usefixtures("npu_api")
class SampleAdjValidationSuite:
    @pytest.mark.npu
    def test_rejects_bad_metadata(self, npu_api):
        rowptr = torch.tensor([0, 1], dtype=torch.int64, device="npu")
        col = torch.tensor([0], dtype=torch.int64, device="npu")
        idx = torch.tensor([0], dtype=torch.int64, device="npu")
        with pytest.raises(TypeError):
            npu_api.sample_adj(rowptr, col.int(), idx, 1)
        with pytest.raises(TypeError):
            npu_api.sample_adj(rowptr, col, idx.int(), 1)
        with pytest.raises(ValueError):
            npu_api.sample_adj(rowptr.cpu(), col.cpu(), idx.cpu(), 1)
        with pytest.raises(ValueError):
            npu_api.sample_adj(rowptr.view(1, 2), col, idx, 1)
        with pytest.raises(ValueError):
            npu_api.sample_adj(rowptr[:0], col, idx, 1)
        with pytest.raises(TypeError):
            npu_api.sample_adj(rowptr, col, idx, True)
        with pytest.raises(TypeError):
            npu_api.sample_adj(rowptr, col, idx, 1, replace=1)
        with pytest.raises(TypeError):
            npu_api.sample_adj(rowptr, col, idx, 1, seed=True)
        with pytest.raises(ValueError):
            npu_api.sample_adj(rowptr, col, idx, 1, seed=-1)
        with pytest.raises(ValueError):
            npu_api.sample_adj(rowptr, col, idx, 1, seed=1 << 32)
        with pytest.raises(ValueError):
            npu_api.sample_adj(rowptr, col, idx, 1 << 31)

    @pytest.mark.npu
    @pytest.mark.parametrize("rowptr_values,index", [
        ([0, 1], -1),
        ([0, 1], 1),
        ([-1, 1], 0),
        ([1, 0], 0),
        ([0, 2], 0),
    ])
    def test_invalid_csr(self, npu_api, rowptr_values, index):
        rowptr = torch.tensor(rowptr_values, dtype=torch.int64, device="npu")
        col = torch.tensor([0], dtype=torch.int64, device="npu")
        idx = torch.tensor([index], dtype=torch.int64, device="npu")
        with pytest.raises(RuntimeError, match="out of bounds|Invalid rowptr"):
            npu_api.sample_adj(rowptr, col, idx, -1)

    @pytest.mark.npu
    def test_targets_beyond_num_rows(self, npu_api):
        rowptr_cpu = torch.tensor([0, 2], dtype=torch.int64)
        col_cpu = torch.tensor([5, 7], dtype=torch.int64)
        idx_cpu = torch.tensor([0], dtype=torch.int64)
        for num_neighbors in (-1, 2):
            for replace in (False, True):
                actual = run_public(npu_api, rowptr_cpu, col_cpu, idx_cpu, num_neighbors,
                                    replace, 3)
                assert_exact(f"beyond rows k={num_neighbors} r={replace}",
                             rowptr_cpu, col_cpu, idx_cpu, num_neighbors, replace, 3, actual)

    @pytest.mark.npu
    def test_invalid_column(self, npu_api):
        rowptr = torch.tensor([0, 1], dtype=torch.int64, device="npu")
        idx = torch.tensor([0], dtype=torch.int64, device="npu")
        col = torch.tensor([-1], dtype=torch.int64, device="npu")
        with pytest.raises(RuntimeError, match="column index"):
            npu_api.sample_adj(rowptr, col, idx, -1)
        with pytest.raises(RuntimeError, match="column index"):
            npu_api.sample_adj(rowptr, col, idx, 1, replace=True)

    @pytest.mark.npu
    def test_empty_graph_invalid_idx(self, npu_api):
        rowptr = torch.zeros(1, dtype=torch.int64, device="npu")
        col = torch.empty(0, dtype=torch.int64, device="npu")
        idx = torch.tensor([0], dtype=torch.int64, device="npu")
        with pytest.raises(RuntimeError, match="out of bounds"):
            npu_api.sample_adj(rowptr, col, idx, 2)


class TestSampleAdjContract(SampleAdjContractSuite):
    pass


class TestSampleAdjShapes(SampleAdjShapesSuite):
    pass


class TestSampleAdjContexts(SampleAdjContextsSuite):
    pass


class TestSampleAdjValidation(SampleAdjValidationSuite):
    pass

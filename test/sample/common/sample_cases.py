# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared sample contract, context, statistical and validation suites."""

import importlib.util
from pathlib import Path

import pytest
import torch

_spec = importlib.util.spec_from_file_location(
    "_golden_sample_common_cases", Path(__file__).resolve().parent / "golden.py")
golden = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(golden)


def check(condition, message):
    if not condition:
        raise AssertionError(message)


class _FakeSparseTensor:
    def __init__(self, rowptr, col):
        self._csr = (rowptr, col, None)
        self.storage = None

    def csr(self):
        return self._csr


def run_public(npu_api, rowptr, col, num_neighbors, subset=None, seed=0):
    device_subset = None if subset is None else subset.npu()
    return npu_api.sample(rowptr.npu(), col.npu(), num_neighbors,
                          subset=device_subset, seed=seed)


def assert_exact(case, rowptr, col, num_neighbors, actual, subset=None, seed=0):
    expected = golden.reference(rowptr, col, num_neighbors, subset, seed, rowptr.dtype)
    check(actual.dtype == expected.dtype, f"{case}: dtype mismatch")
    check(actual.device.type == "npu", f"{case}: output must be on NPU")
    check(torch.equal(actual.cpu(), expected), f"{case}: output differs from reference")
    golden.check_sample(rowptr, col, subset, actual, num_neighbors)


@pytest.mark.usefixtures("npu_api")
class SampleContractSuite:
    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
    @pytest.mark.parametrize("subset_flag", [False, True])
    def test_basic_graphs(self, npu_api, dtype, subset_flag):
        rowptr, col = golden.make_csr(37, 211, dtype, seed=11)
        subset = golden.make_subset(37, 19, seed=11).to(dtype) if subset_flag else None
        actual = run_public(npu_api, rowptr, col, 5, subset, seed=123)
        assert_exact(f"basic {dtype} {subset_flag}", rowptr, col, 5, actual, subset, 123)

    @pytest.mark.npu
    def test_sparse_positional_seed(self, npu_api):
        rowptr, col = golden.make_csr(32, 160, seed=31)
        subset = golden.make_subset(32, 13, seed=31)
        src = _FakeSparseTensor(rowptr.npu(), col.npu())
        subset_dev = subset.npu()
        expected = golden.reference(rowptr, col, 6, subset, 4242, rowptr.dtype)
        positional = npu_api.sample(src, 6, subset_dev, 4242)
        keyword = npu_api.sample(src, 6, subset_dev, seed=4242)
        check(torch.equal(positional.cpu(), expected), "sparse positional seed mismatch")
        check(torch.equal(keyword.cpu(), expected), "sparse keyword seed mismatch")
        check(torch.equal(positional.cpu(), keyword.cpu()),
              "sparse positional seed must equal keyword seed")
        golden.check_sample(rowptr, col, subset, positional, 6)
        no_subset = npu_api.sample(src, 6, None, 4242)
        expected_all = golden.reference(rowptr, col, 6, None, 4242, rowptr.dtype)
        check(torch.equal(no_subset.cpu(), expected_all),
              "sparse positional seed without subset mismatch")

    @pytest.mark.npu
    def test_subset_order_and_duplicates(self, npu_api):
        rowptr, col = golden.make_csr(16, 96, seed=4)
        subset = torch.tensor([9, 1, 9, 0, 15, 1], dtype=torch.int64)
        actual = run_public(npu_api, rowptr, col, 4, subset, seed=77)
        assert_exact("subset duplicates", rowptr, col, 4, actual, subset, 77)

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
    def test_empty_cases(self, npu_api, dtype):
        rowptr, col = golden.make_csr(8, 32, dtype, seed=1)
        empty = torch.empty(0, dtype=dtype)
        out = run_public(npu_api, rowptr, col, 3, empty, seed=2)
        check(tuple(out.shape) == (0, 3), "empty subset must give [0, K]")
        out0 = run_public(npu_api, rowptr, col, 0, None, seed=2)
        check(tuple(out0.shape) == (8, 0), "K=0 must give [N, 0]")
        empty_rp = torch.zeros(2, dtype=dtype)
        empty_col = torch.empty(0, dtype=dtype)
        out_empty = run_public(npu_api, empty_rp, empty_col, 3, None, seed=2)
        check(torch.equal(out_empty.cpu(), torch.zeros(1, 3, dtype=dtype)),
              "isolated node graph must give zeros")
        zero_node_rp = torch.zeros(1, dtype=dtype)
        out_zero = run_public(npu_api, zero_node_rp, empty_col, 3, None, seed=2)
        check(tuple(out_zero.shape) == (0, 3), "zero-node graph must give [0, K]")

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
    def test_zero_degree_rows(self, npu_api, dtype):
        rowptr = torch.tensor([0, 0, 3, 3, 5], dtype=dtype)
        col = torch.tensor([1, 2, 3, 0, 2], dtype=dtype)
        for subset in (None, torch.tensor([0, 2, 4], dtype=dtype)):
            actual = run_public(npu_api, rowptr, col, 4, subset, seed=5)
            assert_exact("zero degree", rowptr, col, 4, actual, subset, 5)

    @pytest.mark.npu
    def test_non_contiguous_inputs(self, npu_api):
        rowptr_cpu, col_cpu = golden.make_csr(64, 512, seed=21)
        subset_cpu = golden.make_subset(64, 23, seed=21)
        rowptr = torch.stack((rowptr_cpu, rowptr_cpu), dim=1)[:, 0]
        col = torch.stack((col_cpu, col_cpu), dim=1)[:, 0]
        subset = torch.stack((subset_cpu, subset_cpu), dim=1)[:, 0]
        actual = run_public(npu_api, rowptr, col, 6, subset, seed=9)
        expected = golden.reference(rowptr_cpu, col_cpu, 6, subset_cpu, 9, rowptr_cpu.dtype)
        check(torch.equal(actual.cpu(), expected), "non-contiguous mismatch")


@pytest.mark.usefixtures("npu_api")
class SampleContextsSuite:
    @pytest.mark.npu
    def test_seed_reproducible(self, npu_api):
        rowptr, col = golden.make_csr(128, 4096, seed=3)
        subset = golden.make_subset(128, 64, seed=3)
        first = run_public(npu_api, rowptr, col, 8, subset, seed=2026)
        second = run_public(npu_api, rowptr, col, 8, subset, seed=2026)
        other = run_public(npu_api, rowptr, col, 8, subset, seed=2027)
        check(torch.equal(first.cpu(), second.cpu()), "same seed must reproduce")
        check(not torch.equal(first.cpu(), other.cpu()), "different seeds should differ")

    @pytest.mark.npu
    def test_default_seed_valid(self, npu_api):
        rowptr, col = golden.make_csr(32, 256, seed=8)
        subset = golden.make_subset(32, 16, seed=8)
        out = npu_api.sample(rowptr.npu(), col.npu(), 4, subset.npu())
        golden.check_sample(rowptr, col, subset, out, 4)

    @pytest.mark.npu
    def test_inference_mode(self, npu_api):
        rowptr, col = golden.make_csr(64, 512, seed=13)
        subset = golden.make_subset(64, 32, seed=13)
        with torch.inference_mode():
            out = run_public(npu_api, rowptr, col, 5, subset, seed=13)
        assert_exact("inference", rowptr, col, 5, out, subset, 13)

    @pytest.mark.npu
    def test_non_default_stream(self, npu_api):
        rowptr, col = golden.make_csr(64, 512, seed=29)
        subset = golden.make_subset(64, 32, seed=29)
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            out = run_public(npu_api, rowptr, col, 5, subset, seed=29)
            consumed = out + 0
        stream.synchronize()
        check(consumed.device.type == "npu", "consumer must stay on device")
        assert_exact("non-default stream", rowptr, col, 5, out, subset, 29)

    @pytest.mark.npu
    def test_statistical_uniformity(self, npu_api):
        degree = 3 * (1 << 14)
        rowptr = torch.tensor([0, degree], dtype=torch.int64)
        col = torch.arange(degree, dtype=torch.int64)
        subset = torch.tensor([0], dtype=torch.int64)
        out = run_public(npu_api, rowptr, col, 10000, subset, seed=12345)
        fraction = (out.cpu() < degree // 3).float().mean().item()
        check(abs(fraction - 1.0 / 3.0) < 0.05, f"non-uniform fraction {fraction}")


@pytest.mark.usefixtures("npu_api")
class SampleValidationSuite:
    @pytest.mark.npu
    def test_rejects_bad_metadata(self, npu_api):
        rowptr = torch.tensor([0, 1], dtype=torch.int64, device="npu")
        col = torch.tensor([0], dtype=torch.int64, device="npu")
        subset = torch.tensor([0], dtype=torch.int64, device="npu")
        with pytest.raises(TypeError):
            npu_api.sample(rowptr, col.int(), 2)
        with pytest.raises(TypeError):
            npu_api.sample(rowptr, col, 2, subset.int())
        with pytest.raises(ValueError):
            npu_api.sample(rowptr.cpu(), col.cpu(), 2)
        with pytest.raises(ValueError):
            npu_api.sample(rowptr.view(1, 2), col, 2)
        with pytest.raises(ValueError):
            npu_api.sample(rowptr[:0], col, 2)
        with pytest.raises(TypeError):
            npu_api.sample(rowptr, col, True)
        with pytest.raises(ValueError):
            npu_api.sample(rowptr, col, -1)
        with pytest.raises(TypeError):
            npu_api.sample(rowptr, col, 2, subset, seed=True)
        with pytest.raises(ValueError):
            npu_api.sample(rowptr, col, 2, subset, seed=1 << 32)

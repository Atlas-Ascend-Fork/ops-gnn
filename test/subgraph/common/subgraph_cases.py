# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared subgraph contract, shape, execution-context and validation suites."""

import importlib.util
from pathlib import Path

import pytest
import torch

_spec = importlib.util.spec_from_file_location(
    "_golden_subgraph_common_cases", Path(__file__).resolve().parent / "golden.py")
golden = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(golden)


def check(condition, message):
    """Fail a case with a clear message."""
    if not condition:
        raise AssertionError(message)


def run_public(npu_api, rowptr, col, nodes, return_edge_id=True):
    """Call through the public Python wrapper on NPU tensors."""
    return npu_api.subgraph(rowptr.npu(), col.npu(), nodes.npu(),
                            return_edge_id=return_edge_id)


def assert_exact(case, rowptr, col, nodes, actual, return_edge_id=True):
    """Bitwise comparison against the independent reference + contract check."""
    expected = golden.reference(rowptr, col, nodes, dtype=rowptr.dtype)
    if not return_edge_id:
        expected = expected[:2]
    check(len(actual) == len(expected), f"{case}: wrong number of outputs")
    for index, (got, want) in enumerate(zip(actual, expected)):
        got_cpu = got.cpu()
        check(got_cpu.dtype == want.dtype,
              f"{case}: output {index} dtype {got_cpu.dtype} != {want.dtype}")
        check(torch.equal(got_cpu, want),
              f"{case}: output {index} mismatch against the reference")
    golden.check_contract(rowptr, col, nodes, actual[0].cpu(), actual[1].cpu(),
                          actual[2].cpu() if return_edge_id else None)


@pytest.mark.usefixtures("npu_api")
class SubgraphContractSuite:
    """Small hand-checkable graphs, one per core edge case."""

    @pytest.mark.npu
    @pytest.mark.parametrize("rowptr,col,nodes", [
        ([0, 2, 4, 6], [1, 2, 0, 2, 0, 1], [2, 0]),
        ([0, 3, 3, 5], [0, 0, 2, 0, 2], [2, 0]),
        ([0, 0, 0, 0], [], [2, 0]),
        ([0], [], []),
        ([0, 67, 67], [0] * 67, [0]),
    ])
    def test_source_unit_graphs(self, npu_api, rowptr, col, nodes):
        for dtype in (torch.int32, torch.int64):
            rp = torch.tensor(rowptr, dtype=dtype)
            ci = torch.tensor(col, dtype=dtype)
            nd = torch.tensor(nodes, dtype=dtype)
            assert_exact(f"unit {rowptr}", rp, ci, nd, run_public(npu_api, rp, ci, nd))

    @pytest.mark.npu
    def test_nodes_order_relabels(self, npu_api):
        rowptr = torch.tensor([0, 2, 4, 6])
        col = torch.tensor([1, 2, 0, 2, 0, 1])
        for nodes in ([2, 0], [0, 2], [2, 1], [1, 0, 2]):
            nd = torch.tensor(nodes)
            assert_exact(f"order {nodes}", rowptr, col, nd,
                         run_public(npu_api, rowptr, col, nd))

    @pytest.mark.npu
    def test_edge_id_addresses_original_col(self, npu_api):
        rowptr = torch.tensor([0, 4, 7, 9, 11], dtype=torch.int64)
        col = torch.tensor([1, 2, 3, 1, 0, 2, 3, 0, 1, 0, 2], dtype=torch.int64)
        nodes = torch.tensor([3, 1, 2], dtype=torch.int64)
        out_rowptr, out_col, out_eid = run_public(npu_api, rowptr, col, nodes)
        assert_exact("edge ids", rowptr, col, nodes, (out_rowptr, out_col, out_eid))
        for eid in out_eid.cpu().tolist():
            check(0 <= eid < col.numel(), "edge ID outside col")

    @pytest.mark.npu
    def test_duplicates_keep_input_order(self, npu_api):
        degree = 67
        rowptr = torch.tensor([0, degree], dtype=torch.int64)
        col = torch.zeros(degree, dtype=torch.int64)
        nodes = torch.tensor([0], dtype=torch.int64)
        _, out_col, out_eid = run_public(npu_api, rowptr, col, nodes)
        check(torch.equal(out_eid.cpu(), torch.arange(degree, dtype=torch.int64)),
              "duplicate edges must keep input order")
        check(torch.equal(out_col.cpu(), torch.zeros(degree, dtype=torch.int64)),
              "duplicate edges all relabel to 0")

    @pytest.mark.npu
    def test_return_edge_id_false(self, npu_api):
        rowptr, col = golden.make_csr(64, 257, seed=3)
        nodes = golden.make_nodes(64, 40, seed=3)
        full = run_public(npu_api, rowptr, col, nodes, return_edge_id=True)
        pair = run_public(npu_api, rowptr, col, nodes, return_edge_id=False)
        check(len(pair) == 2, "return_edge_id=False must return two tensors")
        check(torch.equal(pair[0].cpu(), full[0].cpu()), "rowptr must match")
        check(torch.equal(pair[1].cpu(), full[1].cpu()), "col must match")
        assert_exact("no edge id", rowptr, col, nodes, pair, return_edge_id=False)

    @pytest.mark.npu
    def test_empty_selection(self, npu_api):
        rowptr, col = golden.make_csr(32, 128, seed=5)
        nodes = torch.empty(0, dtype=torch.int64)
        out_rowptr, out_col, out_eid = run_public(npu_api, rowptr, col, nodes)
        check(torch.equal(out_rowptr.cpu(), torch.zeros(1, dtype=torch.int64)),
              "empty selection must give rowptr [0]")
        check(out_col.numel() == 0 and out_eid.numel() == 0,
              "empty selection must give empty edges")

    @pytest.mark.npu
    def test_empty_edges(self, npu_api):
        rowptr = torch.zeros(6, dtype=torch.int64)
        col = torch.empty(0, dtype=torch.int64)
        nodes = torch.tensor([4, 1, 0], dtype=torch.int64)
        out_rowptr, out_col, out_eid = run_public(npu_api, rowptr, col, nodes)
        check(torch.equal(out_rowptr.cpu(), torch.zeros(4, dtype=torch.int64)),
              "no edges must give an all-zero rowptr")
        check(out_col.numel() == 0 and out_eid.numel() == 0,
              "no edges must give empty outputs")

    @pytest.mark.npu
    def test_non_contiguous_inputs(self, npu_api):
        rowptr_cpu, col_cpu = golden.make_csr(128, 1024, seed=41)
        nodes_cpu = golden.make_nodes(128, 70, seed=41)
        # Strided views exercise the host contiguous() normalization.
        rowptr = torch.stack((rowptr_cpu, rowptr_cpu), dim=1)[:, 0]
        col = torch.stack((col_cpu, col_cpu), dim=1)[:, 0]
        nodes = torch.stack((nodes_cpu, nodes_cpu), dim=1)[:, 0]
        out_rowptr, out_col, out_eid = run_public(npu_api, rowptr, col, nodes)
        assert_exact("non-contiguous", rowptr_cpu, col_cpu, nodes_cpu,
                     (out_rowptr, out_col, out_eid))


@pytest.mark.usefixtures("npu_api")
class SubgraphShapesSuite:
    """Synthetic sizes crossing layout switches, both index dtypes."""

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
    @pytest.mark.parametrize("n,e,q,skew", [
        (6, 12, 4, False),
        (128, 1024, 128, False),
        (128, 0, 3, False),
        (8, 8, 3, False),
        (32, 992, 16, False),
        (100, 500, 20, True),
        (4096, 128 * 1024, 410, False),
        (4096, 128 * 1024, 410, True),
    ])
    def test_exact(self, npu_api, dtype, n, e, q, skew):
        rowptr, col = golden.make_csr(n, e, dtype, skew, seed=n + e)
        nodes = golden.make_nodes(n, q, seed=n * 7 + q, include_first=skew).to(dtype)
        assert_exact(f"n={n} e={e} q={q} skew={skew} {dtype}", rowptr, col, nodes,
                     run_public(npu_api, rowptr, col, nodes))

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
    @pytest.mark.parametrize("skewed", [False, True])
    def test_cache_line_boundaries(self, npu_api, dtype, skewed):
        n, e, q = 2048, 66003, 1031
        if skewed:
            rowptr = torch.cat((torch.zeros(1, dtype=torch.long),
                                torch.full((n,), e, dtype=torch.long)))
        else:
            rowptr = torch.arange(n + 1, dtype=torch.long) * e // n
        generator = torch.Generator().manual_seed(419)
        col = torch.randint(n, (e,), generator=generator, dtype=torch.long)
        nodes = golden.make_nodes(n, q, seed=419)
        assert_exact(f"cache {skewed} {dtype}", rowptr.to(dtype), col.to(dtype),
                     nodes.to(dtype), run_public(npu_api, rowptr.to(dtype),
                                                 col.to(dtype), nodes.to(dtype)))

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
    def test_dense_selection(self, npu_api, dtype):
        n, e = 300, 1200
        rowptr, col = golden.make_csr(n, e, dtype, seed=11)
        nodes = torch.arange(n, dtype=torch.long)
        assert_exact(f"dense {dtype}", rowptr, col, nodes.to(dtype),
                     run_public(npu_api, rowptr, col, nodes.to(dtype)))


@pytest.mark.usefixtures("npu_api")
class SubgraphContextsSuite:
    @pytest.mark.npu
    def test_inference_mode(self, npu_api):
        rowptr, col = golden.make_csr(512, 4096, seed=13)
        nodes = golden.make_nodes(512, 300, seed=13)
        with torch.inference_mode():
            out_rowptr, out_col, out_eid = run_public(npu_api, rowptr, col, nodes)
        assert_exact("inference", rowptr, col, nodes, (out_rowptr, out_col, out_eid))

    @pytest.mark.npu
    def test_non_default_stream(self, npu_api):
        rowptr, col = golden.make_csr(512, 4096, seed=29)
        nodes = golden.make_nodes(512, 300, seed=29)
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            out_rowptr, out_col, out_eid = run_public(npu_api, rowptr, col, nodes)
            consumed = out_rowptr + 0
        stream.synchronize()
        check(consumed.device.type == "npu", "consumer must stay on device")
        assert_exact("non-default stream", rowptr, col, nodes,
                     (out_rowptr, out_col, out_eid))

    @pytest.mark.npu
    def test_repeated_execution_stable(self, npu_api):
        n, e, q = 2048, 66003, 1031
        rowptr_cpu = torch.arange(n + 1, dtype=torch.long) * e // n
        nodes_cpu = golden.make_nodes(n, q, seed=419)
        rowptr, nodes = rowptr_cpu.npu(), nodes_cpu.npu()
        col = torch.empty(e, dtype=torch.int64).npu()
        generator = torch.Generator().manual_seed(419)
        for _ in range(3):
            new_col = torch.randint(n, (e,), generator=generator, dtype=torch.long)
            col.copy_(new_col)
            actual = npu_api.subgraph(rowptr, col, nodes)
            assert_exact("repeated", rowptr_cpu, new_col, nodes_cpu, actual)


@pytest.mark.usefixtures("npu_api")
class SubgraphValidationSuite:
    @pytest.mark.npu
    def test_rejects_bad_metadata(self, npu_api):
        rowptr = torch.tensor([0, 1], dtype=torch.int64, device="npu")
        col = torch.tensor([0], dtype=torch.int64, device="npu")
        nodes = torch.tensor([0], dtype=torch.int64, device="npu")

        with pytest.raises(TypeError):
            npu_api.subgraph(rowptr, col.int(), nodes)
        with pytest.raises(TypeError):
            npu_api.subgraph(rowptr, col, nodes.float())
        with pytest.raises(ValueError):
            npu_api.subgraph(rowptr.cpu(), col.cpu(), nodes.cpu())
        with pytest.raises(ValueError):
            npu_api.subgraph(rowptr.view(1, 2), col, nodes)
        with pytest.raises(ValueError):
            npu_api.subgraph(rowptr[:0], col, nodes)
        with pytest.raises(TypeError):
            npu_api.subgraph(rowptr, col, nodes, return_edge_id=1)
        with pytest.raises(TypeError):
            npu_api.subgraph(rowptr, col, nodes.tolist())

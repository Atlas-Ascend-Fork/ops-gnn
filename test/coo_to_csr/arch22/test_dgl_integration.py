# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""End-to-end checks of the DGL COO -> CSR interception on arch22.

These tests need a DGL build that contains the ops-gnn hook in
``python/dgl/heterograph_index.py``; they are skipped when DGL is unavailable.
"""

import contextlib
import importlib.util
import logging
import os
import time

import pytest
import torch

dgl = pytest.importorskip("dgl")
# The tests below drive the optional ops-gnn hook; without it (stock DGL) the
# native path is taken and the hit assertions would not apply.
pytest.importorskip("dgl._ops_gnn")


def _load_golden():
    directory = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location(
        "_golden_coo_to_csr_dgl_arch22", os.path.join(directory, "golden.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_golden = _load_golden()
_LOGGER = logging.getLogger(__name__)


def check(condition, message):
    if not condition:
        raise AssertionError(message)


@contextlib.contextmanager
def ops_gnn_flag(enabled):
    """Force the DGL interception on or off for the duration of the block."""
    previous = os.environ.get("DGL_ASCEND_OPSGNN")
    os.environ["DGL_ASCEND_OPSGNN"] = "1" if enabled else "0"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("DGL_ASCEND_OPSGNN", None)
        else:
            os.environ["DGL_ASCEND_OPSGNN"] = previous


def make_graph(rows, cols, num_nodes):
    return dgl.graph((torch.tensor(rows, dtype=torch.int64),
                      torch.tensor(cols, dtype=torch.int64)),
                     num_nodes=num_nodes, device="npu")


def assert_triplet(got, expected, label):
    for name, value, reference in zip(("indptr", "indices", "data"), got, expected):
        if not torch.equal(value.cpu(), reference):
            raise AssertionError(f"{label} {name} {value.cpu().tolist()} != {reference.tolist()}")


class Spy:
    """Count calls to ``ops_gnn.coo_to_csr`` without changing its behaviour."""

    def __init__(self, module):
        self.module = module
        self.calls = 0
        self.original = module.coo_to_csr

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self.original(*args, **kwargs)

    def __enter__(self):
        self.module.coo_to_csr = self
        return self

    def __exit__(self, *exc):
        self.module.coo_to_csr = self.original
        return False


GRAPH_CASES = [
    pytest.param([1, 0, 2, 1], [2, 1, 0, 2], 5, id="cycle_with_duplicate_row"),
    pytest.param([4, 0, 0, 3], [0, 1, 2, 3], 6, id="empty_rows"),
    pytest.param([], [], 4, id="empty_graph"),
    pytest.param([0, 1, 2, 3, 4], [0, 0, 0, 0, 0], 5, id="single_column"),
]


class TestDglInterception:
    """Three-way differential, hit test and fallbacks of the DGL hook."""

    @staticmethod
    @pytest.mark.npu
    @pytest.mark.parametrize("rows,cols,num_nodes", GRAPH_CASES)
    def test_three_way_csr(npu_api, rows, cols, num_nodes):
        golden = _golden.coo_to_csr_reference(rows, cols, num_nodes)
        native_graph = make_graph(rows, cols, num_nodes)
        with ops_gnn_flag(False):
            native = native_graph.adj_tensors("csr")
        hooked_graph = make_graph(rows, cols, num_nodes)
        with ops_gnn_flag(True):
            hooked = hooked_graph.adj_tensors("csr")
        assert_triplet(native, golden, "native")
        assert_triplet(hooked, golden, "ops-gnn")

    @staticmethod
    @pytest.mark.npu
    @pytest.mark.parametrize("rows,cols,num_nodes", GRAPH_CASES)
    def test_three_way_csc(npu_api, rows, cols, num_nodes):
        # transpose=True asks for rows = destination, i.e. the in-CSR / CSC form.
        golden = _golden.coo_to_csr_reference(cols, rows, num_nodes)
        native_graph = make_graph(rows, cols, num_nodes)
        with ops_gnn_flag(False):
            native = native_graph.adj_tensors("csc")
        hooked_graph = make_graph(rows, cols, num_nodes)
        with ops_gnn_flag(True):
            hooked = hooked_graph.adj_tensors("csc")
        assert_triplet(native, golden, "native csc")
        assert_triplet(hooked, golden, "ops-gnn csc")

    @staticmethod
    @pytest.mark.npu
    def test_hook_is_used_and_cached(npu_api):
        graph = make_graph([1, 0, 2], [2, 1, 0], 4)
        with ops_gnn_flag(True), Spy(npu_api) as spy:
            first = graph.adj_tensors("csr")
            check(spy.calls == 1, f"expected one conversion, got {spy.calls}")
            second = graph.adj_tensors("csr")
            check(spy.calls == 1, f"second call must reuse the cache, got {spy.calls}")
            check(first[0] is second[0], "the cache must return the same tensors")
        # The cached data really is the CSR of the graph.
        expected = _golden.coo_to_csr_reference([1, 0, 2], [2, 1, 0], 4)
        assert_triplet(first, expected, "hooked")

    @staticmethod
    @pytest.mark.npu
    def test_flag_disables_the_hook(npu_api):
        graph = make_graph([1, 0, 2], [2, 1, 0], 4)
        with ops_gnn_flag(False), Spy(npu_api) as spy:
            graph.adj_tensors("csr")
            check(spy.calls == 0, f"flag off must stay native, got {spy.calls} calls")

    @staticmethod
    @pytest.mark.npu
    def test_existing_csr_stays_native(npu_api):
        graph = make_graph([1, 0, 2], [2, 1, 0], 4)
        graph.create_formats_()
        with ops_gnn_flag(True), Spy(npu_api) as spy:
            graph.adj_tensors("csr")
            check(spy.calls == 0, f"a materialised CSR needs no conversion, got {spy.calls}")

    @staticmethod
    @pytest.mark.npu
    def test_row_limit_falls_back(npu_api, monkeypatch):
        import dgl._ops_gnn as ops_gnn_bridge

        graph = make_graph([1, 0, 2], [2, 1, 0], 4)
        monkeypatch.setattr(ops_gnn_bridge, "_MAX_COO_ROWS", 0)
        with ops_gnn_flag(True), Spy(npu_api) as spy:
            native = graph.adj_tensors("csr")
            check(spy.calls == 0, f"large-row fallback expected, got {spy.calls} calls")
        assert_triplet(native, _golden.coo_to_csr_reference([1, 0, 2], [2, 1, 0], 4),
                       "fallback")

    @staticmethod
    def test_cpu_graph_is_not_intercepted(npu_api):
        graph = dgl.graph((torch.tensor([1, 0]), torch.tensor([0, 1])), num_nodes=3)
        with ops_gnn_flag(True), Spy(npu_api) as spy:
            indptr, indices, data = graph.adj_tensors("csr")
            check(spy.calls == 0, f"CPU graphs stay native, got {spy.calls} calls")
        check(indptr.tolist() == [0, 1, 2, 2], f"unexpected indptr {indptr.tolist()}")
        check(indices.tolist() == [1, 0], f"unexpected indices {indices.tolist()}")
        check(data.tolist() == [1, 0], f"unexpected edge ids {data.tolist()}")

    @staticmethod
    @pytest.mark.npu
    def test_missing_capability_falls_back(npu_api, monkeypatch):
        graph = make_graph([1, 0, 2], [2, 1, 0], 4)
        monkeypatch.delattr(npu_api, "coo_to_csr")
        with ops_gnn_flag(True):
            indptr, indices, data = graph.adj_tensors("csr")
        assert_triplet((indptr, indices, data),
                       _golden.coo_to_csr_reference([1, 0, 2], [2, 1, 0], 4),
                       "no capability")

    @staticmethod
    @pytest.mark.npu
    def test_missing_package_falls_back(npu_api, monkeypatch):
        import sys

        graph = make_graph([1, 0, 2], [2, 1, 0], 4)
        monkeypatch.setitem(sys.modules, "ops_gnn", None)
        with ops_gnn_flag(True):
            indptr, indices, data = graph.adj_tensors("csr")
        assert_triplet((indptr, indices, data),
                       _golden.coo_to_csr_reference([1, 0, 2], [2, 1, 0], 4),
                       "no package")

    @staticmethod
    @pytest.mark.npu
    def test_structural_change_reconverts(npu_api):
        graph = make_graph([1, 0, 2], [2, 1, 0], 4)
        with ops_gnn_flag(True), Spy(npu_api) as spy:
            graph.adj_tensors("csr")
            graph.add_edges([0], [3])  # in place: replaces the graph index
            grown = graph.adj_tensors("csr")
            check(spy.calls == 2, f"a new structure must convert again, got {spy.calls}")
        expected = _golden.coo_to_csr_reference([1, 0, 2, 0], [2, 1, 0, 3], 4)
        assert_triplet(grown, expected, "grown")

    @staticmethod
    @pytest.mark.npu
    def test_heterograph_per_etype(npu_api):
        data = {
            ("user", "follows", "user"): (torch.tensor([0, 1, 2]), torch.tensor([1, 2, 0])),
            ("user", "plays", "game"): (torch.tensor([0, 0, 1]), torch.tensor([2, 0, 1])),
        }
        graph = dgl.heterograph(data, num_nodes_dict={"user": 4, "game": 3},
                                device="npu")
        with ops_gnn_flag(True), Spy(npu_api) as spy:
            follows = graph.adj_tensors("csr", etype="follows")
            plays = graph.adj_tensors("csr", etype="plays")
            check(spy.calls == 2, f"one conversion per etype expected, got {spy.calls}")
        assert_triplet(follows, _golden.coo_to_csr_reference([0, 1, 2], [1, 2, 0], 4),
                       "follows")
        assert_triplet(plays, _golden.coo_to_csr_reference([0, 0, 1], [2, 0, 1], 4), "plays")

    @staticmethod
    @pytest.mark.npu
    def test_spmm_max_uses_the_hook(npu_api):
        # The NPU SpMM max branch fetches the in-CSR through adj_tensors, so it
        # exercises the interception even though the native sum path does not.
        rows, cols = [1, 0, 2, 0], [0, 1, 1, 3]
        feature = torch.arange(12, dtype=torch.float16).reshape(4, 3).npu()
        with ops_gnn_flag(False):
            expected = dgl.ops.gspmm(make_graph(rows, cols, 4), "copy_lhs", "max",
                                     feature, None)
        # A fresh graph is required: the native call above materialised its in-CSR.
        with ops_gnn_flag(True), Spy(npu_api) as spy:
            result = dgl.ops.gspmm(make_graph(rows, cols, 4), "copy_lhs", "max",
                                   feature, None)
            check(spy.calls == 1, f"spmm max must convert once, got {spy.calls}")
        torch.testing.assert_close(result.cpu(), expected.cpu(), rtol=0, atol=0)

    @staticmethod
    @pytest.mark.npu
    def test_graph_conv_end_to_end(npu_api):
        import dgl.nn.pytorch as dgl_nn

        num_nodes = 512
        generator = torch.Generator().manual_seed(7)
        rows = torch.randint(0, num_nodes, (4096,), generator=generator)
        cols = torch.randint(0, num_nodes, (4096,), generator=generator)
        # fp32 keeps the native SpMM accumulation deterministic enough for an
        # exact comparison; fp16 SpMM adds atomically and drifts run to run.
        x = torch.randn(num_nodes, 16, generator=generator).npu()
        conv1 = dgl_nn.GraphConv(16, 32).npu()
        conv2 = dgl_nn.GraphConv(32, 8).npu()

        def forward(graph):
            hidden = conv1(graph, x).relu()
            out = conv2(graph, hidden)
            return out, out.float().pow(2).mean()

        # The first SpMM after process start is not representative on NPU (the
        # native path reads stale inputs once); warm up on a throwaway graph.
        forward(make_graph(rows.tolist(), cols.tolist(), num_nodes))
        torch.npu.synchronize()

        native_graph = make_graph(rows.tolist(), cols.tolist(), num_nodes)
        with ops_gnn_flag(False):
            start = time.perf_counter()
            native_out, native_loss = forward(native_graph)
            native_ms = (time.perf_counter() - start) * 1000

        hooked_graph = make_graph(rows.tolist(), cols.tolist(), num_nodes)
        with ops_gnn_flag(True):
            start = time.perf_counter()
            hooked_out, hooked_loss = forward(hooked_graph)
            hooked_ms = (time.perf_counter() - start) * 1000

        torch.testing.assert_close(hooked_out.cpu(), native_out.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(hooked_loss.cpu(), native_loss.cpu(), rtol=0, atol=0)
        _LOGGER.info("2-layer GraphConv forward: native %.1f ms, ops-gnn COO->CSR %.1f ms",
                     native_ms, hooked_ms)

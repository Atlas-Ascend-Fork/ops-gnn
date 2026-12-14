# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""A2/A3 (arch22) shared interface tests and architecture-specific regressions."""

import importlib.util
from pathlib import Path

import pytest
import torch
import ops_gnn

_spec = importlib.util.spec_from_file_location(
    "graclus_cluster_common_tests", Path(__file__).parents[1] / "common/test_graclus_cluster_common.py")
_common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_common)


def _require_npu():
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("NPU is required")


def _run_without_npu_tensor_indexing(monkeypatch, row, col, weight, seed):
    orig_getitem = torch.Tensor.__getitem__
    forbidden = []

    def guarded_getitem(tensor, item):
        if isinstance(item, torch.Tensor) and tensor.device.type == "npu":
            forbidden.append(tuple(item.shape))
        return orig_getitem(tensor, item)

    monkeypatch.setattr(torch.Tensor, "__getitem__", guarded_getitem)
    torch.manual_seed(seed)
    out = ops_gnn.graclus_cluster(row, col, weight, num_nodes=4)
    assert forbidden == [], f"Unexpected NPU tensor indexing via __getitem__: {forbidden}"
    return out


class TestSharedGraclusCluster(_common.GraclusClusterSharedSuite):
    pass


def test_arch22_no_aten_index_unweighted_and_unsorted_weighted(monkeypatch):
    _require_npu()
    row_unw = torch.tensor([0, 1, 1, 2, 2, 3], dtype=torch.long, device="npu")
    col_unw = torch.tensor([1, 0, 2, 1, 3, 2], dtype=torch.long, device="npu")
    out_unw = _run_without_npu_tensor_indexing(monkeypatch, row_unw, col_unw, None, seed=101)
    assert out_unw.shape == (4,) and out_unw.dtype == torch.long
    assert (out_unw.cpu() >= 0).all() and (out_unw.cpu() < 4).all()

    row_w = torch.tensor([2, 0, 3, 1, 0, 1], dtype=torch.long, device="npu")
    col_w = torch.tensor([1, 1, 2, 0, 2, 3], dtype=torch.long, device="npu")
    weight_w = torch.tensor([0.9, 0.2, 0.5, 0.2, 0.4, 0.9], dtype=torch.float32, device="npu")
    out_w = _run_without_npu_tensor_indexing(monkeypatch, row_w, col_w, weight_w, seed=102)
    torch.manual_seed(102)
    ref_w = _common.reference_graclus_cluster(row_w.cpu(), col_w.cpu(), weight_w.cpu(), num_nodes=4)
    torch.testing.assert_close(out_w.cpu(), ref_w)


def test_arch22_no_aten_index_canonical_complete(monkeypatch):
    _require_npu()
    num_nodes = 4
    expected_full = torch.arange(num_nodes, dtype=torch.long, device="npu").repeat(num_nodes)
    nodes_full = torch.arange(num_nodes, dtype=torch.long, device="npu").repeat_interleave(num_nodes)
    keep = torch.nonzero(expected_full != nodes_full, as_tuple=False).squeeze(-1)
    row_comp = nodes_full.index_select(0, keep)
    col_comp = expected_full.index_select(0, keep)
    weight_comp = torch.ones_like(row_comp, dtype=torch.float32)

    out_comp = _run_without_npu_tensor_indexing(monkeypatch, row_comp, col_comp, weight_comp, seed=103)
    torch.manual_seed(103)
    ref_comp = _common.reference_graclus_cluster(row_comp.cpu(), col_comp.cpu(), weight_comp.cpu(), num_nodes=4)
    torch.testing.assert_close(out_comp.cpu(), ref_comp)

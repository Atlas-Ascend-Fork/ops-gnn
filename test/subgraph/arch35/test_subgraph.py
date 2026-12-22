# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Ascend 950 (arch35) acceptance tests for ``subgraph``."""

import importlib.util
from pathlib import Path

import pytest
import torch

_spec = importlib.util.spec_from_file_location(
    "_subgraph_common_cases_arch35",
    Path(__file__).resolve().parents[1] / "common" / "subgraph_cases.py")
_common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_common)


class TestSubgraphContract(_common.SubgraphContractSuite):
    pass


@pytest.mark.usefixtures("npu_api")
class TestSubgraphThreadRows:
    """The 950 host switch ``threadRows = e <= 16 * n`` and the heavy-row path."""

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
    @pytest.mark.parametrize("n,e", [
        (256, 4096),
        (256, 4097),
        (257, 4096),
        (1, 17),
        (16, 256),
        (16, 272),
    ])
    def test_boundary_exact(self, npu_api, dtype, n, e):
        rowptr = torch.arange(n + 1, dtype=torch.long) * (e // n)
        rowptr[-1] = e
        generator = torch.Generator().manual_seed(n * 131 + e)
        col = torch.randint(n, (e,), generator=generator, dtype=torch.long)
        nodes = _common.golden.make_nodes(n, max(1, n // 2), seed=n + e)
        _common.assert_exact(f"threadRows n={n} e={e} {dtype}",
                             rowptr.to(dtype), col.to(dtype), nodes.to(dtype),
                             _common.run_public(npu_api, rowptr.to(dtype),
                                                col.to(dtype), nodes.to(dtype)))

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
    def test_heavy_row_threshold(self, npu_api, dtype):
        degrees = torch.tensor([16, 17, 15, 16, 17, 0, 16, 17], dtype=torch.long)
        rowptr = torch.zeros(degrees.numel() + 1, dtype=torch.long)
        rowptr[1:] = torch.cumsum(degrees, 0)
        n, e = degrees.numel(), int(rowptr[-1])
        col = (torch.arange(e, dtype=torch.long) +
               torch.arange(e, dtype=torch.long) // 7) % n
        nodes = torch.tensor([3, 1, 5, 0, 7, 2], dtype=torch.long)
        _common.assert_exact(f"heavy threshold {dtype}",
                             rowptr.to(dtype), col.to(dtype), nodes.to(dtype),
                             _common.run_public(npu_api, rowptr.to(dtype),
                                                col.to(dtype), nodes.to(dtype)))

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
    def test_skewed_hub(self, npu_api, dtype):
        for tag, n, e in (("hub threadRows", 512, 8192), ("hub warp-row", 512, 12289)):
            rowptr, col = _common.golden.make_csr(n, e, dtype, skew=True, seed=n + e)
            nodes = _common.golden.make_nodes(n, n, seed=n + e, include_first=True)
            _common.assert_exact(f"{tag} {dtype}", rowptr, col, nodes.to(dtype),
                                 _common.run_public(npu_api, rowptr, col, nodes.to(dtype)))


@pytest.mark.usefixtures("npu_api")
class TestSubgraphChunkScan:
    """The 256-row chunked prefix scan (``sums``) boundaries."""

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
    @pytest.mark.parametrize("q", [255, 256, 257, 511, 512, 513])
    def test_chunk_boundaries(self, npu_api, dtype, q):
        n, e = 600, 600 * 4
        rowptr, col = _common.golden.make_csr(n, e, dtype, seed=q)
        nodes = _common.golden.make_nodes(n, q, seed=q)
        _common.assert_exact(f"chunk q={q} {dtype}", rowptr, col, nodes.to(dtype),
                             _common.run_public(npu_api, rowptr, col, nodes.to(dtype)))

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
    def test_large_chunk_count(self, npu_api, dtype):
        n, e, q = 20000, 20000 * 8, 9000
        rowptr, col = _common.golden.make_csr(n, e, dtype, seed=17)
        nodes = _common.golden.make_nodes(n, q, seed=17)
        _common.assert_exact(f"large chunks {dtype}", rowptr, col, nodes.to(dtype),
                             _common.run_public(npu_api, rowptr, col, nodes.to(dtype)))


class TestSubgraphShapes(_common.SubgraphShapesSuite):
    pass


class TestSubgraphContexts(_common.SubgraphContextsSuite):
    @pytest.mark.npu
    def test_non_default_stream_thread_rows(self, npu_api):
        rowptr, col = _common.golden.make_csr(4096, 4096 * 16, seed=31)
        nodes = _common.golden.make_nodes(4096, 2000, seed=31)
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            out_rowptr, out_col, out_eid = _common.run_public(npu_api, rowptr, col, nodes)
            consumed = out_rowptr + 0
        stream.synchronize()
        _common.check(consumed.device.type == "npu", "consumer must stay on device")
        _common.assert_exact("non-default stream threadRows", rowptr, col, nodes,
                             (out_rowptr, out_col, out_eid))


class TestSubgraphValidation(_common.SubgraphValidationSuite):
    pass

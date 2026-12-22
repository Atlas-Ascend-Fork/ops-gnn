# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""A2/A3 (arch22) acceptance tests for ``subgraph``."""

import importlib.util
from pathlib import Path

import pytest
import torch

_spec = importlib.util.spec_from_file_location(
    "_subgraph_common_cases_arch22",
    Path(__file__).resolve().parents[1] / "common" / "subgraph_cases.py")
_common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_common)


class TestSubgraphContract(_common.SubgraphContractSuite):
    pass


class TestSubgraphShapes(_common.SubgraphShapesSuite):
    @pytest.mark.npu
    def test_mapping_owner_boundaries(self, npu_api):
        """n=65539 > 65536 forces the global mapping path; q=1031 stays small."""
        n, q = 65539, 1031
        e = n * 17
        rowptr = torch.arange(n + 1, dtype=torch.long) * 17
        protected = torch.tensor([0, 15, 16, n - 1], dtype=torch.long)
        generator = torch.Generator().manual_seed(20261001)
        extra = torch.randperm(n, generator=generator)
        extra = extra[~torch.isin(extra, protected)]
        nodes = torch.cat((protected, extra[:q - protected.numel()]))
        col = torch.randint(n, (e,), generator=generator, dtype=torch.long)
        col[:17] = protected[torch.arange(17) % protected.numel()]
        _common.assert_exact("mapping owner", rowptr, col, nodes,
                             _common.run_public(npu_api, rowptr, col, nodes))

    @pytest.mark.npu
    def test_int16_map_boundary(self, npu_api):
        """n=65536, q=65536 is the largest shape with the UB int16 map."""
        n = 65536
        e = n * 2
        rowptr = torch.arange(n + 1, dtype=torch.long) * 2
        generator = torch.Generator().manual_seed(777)
        col = torch.randint(n, (e,), generator=generator, dtype=torch.long)
        nodes = torch.randperm(n, generator=generator, dtype=torch.long)
        out_rowptr, out_col, out_eid = _common.run_public(npu_api, rowptr, col, nodes)
        _common.assert_exact("int16 map boundary", rowptr, col, nodes,
                             (out_rowptr, out_col, out_eid))


class TestSubgraphContexts(_common.SubgraphContextsSuite):
    @pytest.mark.npu
    def test_non_default_stream_parallel(self, npu_api):
        """The four-launch path must also flush the queue on a fresh stream."""
        rowptr, col = _common.golden.make_csr(4096, 128 * 1024, seed=31)
        nodes = _common.golden.make_nodes(4096, 2000, seed=31)
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            out_rowptr, out_col, out_eid = _common.run_public(npu_api, rowptr, col, nodes)
            consumed = out_rowptr + 0
        stream.synchronize()
        _common.check(consumed.device.type == "npu", "consumer must stay on device")
        _common.assert_exact("non-default stream parallel", rowptr, col, nodes,
                             (out_rowptr, out_col, out_eid))


class TestSubgraphValidation(_common.SubgraphValidationSuite):
    pass

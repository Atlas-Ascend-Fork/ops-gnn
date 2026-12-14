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

_spec = importlib.util.spec_from_file_location(
    "gather_coo_common_tests", Path(__file__).parents[1] / "common/test_gather_coo_common.py")
_common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_common)

pytestmark = _common.pytestmark
fixed_seed = _common.fixed_seed_fixture
select_npu_device = _common.select_npu_device_fixture
make_out_write_inputs = _common.make_out_write_inputs


class TestSharedGatherCoo(_common.GatherCooSharedSuite):
    pass


def test_arch22_gather_coo_non_default_stream_on_current_device():
    src = torch.arange(24, dtype=torch.float32, device="npu").reshape(6, 4)
    index = torch.tensor([5, 0, 3, 2], dtype=torch.long, device="npu")
    custom_stream = torch.npu.Stream()
    with torch.npu.stream(custom_stream):
        out = _common.ops_gnn.gather_coo(src, index)
    custom_stream.synchronize()
    assert torch.equal(out.cpu(), src.cpu()[index.cpu()])


@pytest.mark.skipif(
    not hasattr(torch, "npu") or not torch.npu.is_available() or torch.npu.device_count() < 2,
    reason="requires at least 2 NPU devices",
)
def test_arch22_gather_coo_non_current_device():
    torch.npu.set_device(0)
    src = torch.arange(12, dtype=torch.float32, device="npu:1").reshape(4, 3)
    index = torch.tensor([3, 0, 2], dtype=torch.long, device="npu:1")
    out = _common.ops_gnn.gather_coo(src, index)
    assert out.device == torch.device("npu:1")
    assert torch.equal(out.cpu(), src.cpu()[index.cpu()])
    explicit_out = torch.empty((3, 3), dtype=torch.float32, device="npu:1")
    assert _common.ops_gnn.gather_coo(src, index, out=explicit_out) is explicit_out
    assert torch.equal(explicit_out.cpu(), src.cpu()[index.cpu()])

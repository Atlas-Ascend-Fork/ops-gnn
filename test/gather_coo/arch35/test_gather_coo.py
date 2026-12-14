# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Ascend 950 (arch35) gather_coo tests reusing the shared suite."""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "gather_coo_common_tests", Path(__file__).parents[1] / "common/test_gather_coo_common.py")
_common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_common)

pytestmark = _common.pytestmark
fixed_seed = _common.fixed_seed_fixture
select_npu_device = _common.select_npu_device_fixture
make_out_write_inputs = _common.make_out_write_inputs


class TestGatherCooArch35(_common.GatherCooSharedSuite):
    pass


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

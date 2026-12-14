# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Ascend 950 (arch35) graclus_cluster tests reusing the shared suite."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "graclus_cluster_common_tests", Path(__file__).parents[1] / "common/test_graclus_cluster_common.py")
_common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_common)


class TestGraclusClusterArch35(_common.GraclusClusterSharedSuite):
    pass

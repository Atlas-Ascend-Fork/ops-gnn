# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Functional tests of ``ops_gnn.spmm_csr_hetero`` on the arch35 build.

The Python contract, the case table and the float64 reference are identical on
both targets, so the arch35 suite runs the arch22 cases against the Ascend 950
kernel instead of duplicating them.
"""
import runpy
from pathlib import Path

_SHARED = runpy.run_path(
    str(Path(__file__).parents[1] / "arch22" / "test_spmm_csr_hetero.py"))

# The device fixture is defined once for both suites.
api = _SHARED["api"]

for _name in [name for name in _SHARED if name.startswith("test_")]:
    globals()[_name] = _SHARED[_name]

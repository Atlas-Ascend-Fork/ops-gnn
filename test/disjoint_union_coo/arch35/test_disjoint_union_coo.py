# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Functional tests of ``disjoint_union_coo`` on the arch35 build (950, dav-3510).

The result is a concatenation with constant shifts, so the cases and the CPU
reference are target independent; this module re-binds the arch22 suite instead
of duplicating it, which keeps the two platforms on the same contract.
"""

import runpy
from pathlib import Path

_SHARED = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "arch22"
        / "test_disjoint_union_coo.py"))

# The device fixture is defined once for both suites.
npu_api = _SHARED["npu_api"]

for _name in [name for name in _SHARED if name.startswith("test_")]:
    globals()[_name] = _SHARED[_name]

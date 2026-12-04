# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Functional tests of ``coo_to_csr`` on the arch35 build (950, dav-3510).

The operator contract (a stable row grouping and the three output arrays) is
target independent, so this module re-binds the arch22 suite instead of
duplicating it. That keeps both platforms on the same cases and the same CPU
reference, and the ``npu_api`` fixture comes from the repository conftest.
"""

import runpy
from pathlib import Path

_SHARED = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "arch22"
        / "test_coo_to_csr.py"))

# The arch22 suite owns the cases and the CPU reference; re-binding the class
# makes pytest collect the same tests against the 950 kernel.
TestCooToCsr = _SHARED["TestCooToCsr"]

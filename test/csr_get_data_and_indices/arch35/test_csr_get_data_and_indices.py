# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Functional tests of ``csr_get_data_and_indices`` on the arch35 build (950, dav-3510).

The operator contract is target independent, so this module re-binds the arch22
cases against the 950 kernel instead of duplicating them.
"""

import runpy
from pathlib import Path

_SHARED = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "arch22" / "test_csr_get_data_and_indices.py"))

# Module-level test functions keep their arch22 globals (reference and helpers);
# publishing them together with the fixtures lets pytest collect the same cases
# on arch35.
_PUBLISHED = ("op", "_drain_device")
globals().update({name: value for name, value in _SHARED.items()
                  if name.startswith("test_") or name in _PUBLISHED})

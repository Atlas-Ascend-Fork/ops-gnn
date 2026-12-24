# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Latency benchmark of ``index_select`` on the arch35 build (950, dav-3510).

The case table is target independent, so the arch22 module holds the one
implementation and this entry runs it against the 950 build of ``ops_gnn``.
"""

import logging
import runpy
from pathlib import Path

_SHARED = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "arch22" / "benchmark_index_select.py"))

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    _SHARED["main"]()

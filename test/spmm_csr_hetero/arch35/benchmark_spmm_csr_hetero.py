# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Benchmark of ``ops_gnn.spmm_csr_hetero`` on the arch35 build.

The case table, the per-relation ``spmm`` baseline and the float64 self-check are
the same on both targets; the report labels the platform of the running device,
so the Ascend 950 figures stay separate from the A2/A3 ones.
"""
import runpy
from pathlib import Path

_SHARED = runpy.run_path(
    str(Path(__file__).parents[1] / "arch22" / "benchmark_spmm_csr_hetero.py"))

if __name__ == "__main__":
    _SHARED["main"]()

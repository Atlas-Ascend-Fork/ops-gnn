# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Benchmark of ``csr_get_data_and_indices`` on the arch35 build (950, dav-3510).

The case table and the reference check are target independent, so the arch22
module holds the one implementation and this entry only selects the 950 kernel by
importing the arch35 build of ``ops_gnn``. The log line prints the actual device
name, so the numbers stay labelled with the platform they ran on.

    NPU_DEVICE_ID=0 python test/csr_get_data_and_indices/arch35/benchmark_csr_get_data_and_indices.py
"""

import logging
import runpy
from pathlib import Path

_SHARED = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "arch22" / "benchmark_csr_get_data_and_indices.py"))

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    _SHARED["main"]()

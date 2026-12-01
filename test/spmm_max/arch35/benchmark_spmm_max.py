# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run the shared arch35 SpMM benchmark with ``reduce="max"``."""
import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    benchmark = str(Path(__file__).parents[2] / "spmm" / "arch35" /
                    "benchmark_spmm.py")
    sys.argv = [benchmark, "--reduce", "max"] + sys.argv[1:]
    runpy.run_path(benchmark, run_name="__main__")

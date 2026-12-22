# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Reproducible Ascend 950 subgraph benchmark: explicit bounds, public Python call."""

import importlib.util
from pathlib import Path


def main():
    runner_path = Path(__file__).resolve().parents[1] / "common" / "subgraph_benchmark.py"
    spec = importlib.util.spec_from_file_location("_subgraph_benchmark_common", runner_path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.run_benchmark(default_e=16_000_000, include_thread_rows=True)


if __name__ == "__main__":
    main()

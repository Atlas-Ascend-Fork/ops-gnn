# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Benchmark csr_get_row_nnz on arch22.

Usage:
    NPU_DEVICE_ID=0 python test/csr_get_row_nnz/arch22/benchmark_csr_get_row_nnz.py
"""

import logging
import os
import time

import torch

from ops_gnn import csr_get_row_nnz

LOGGER = logging.getLogger("csr_get_row_nnz_benchmark")
DEVICE = torch.device(f"npu:{int(os.environ.get('NPU_DEVICE_ID', '0'))}")
WARMUP = 5
ITERS = 20


def _timeit(fn, *args):
    for _ in range(WARMUP):
        fn(*args)
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(ITERS):
        fn(*args)
    torch.npu.synchronize()
    return (time.perf_counter() - start) / ITERS


def bench_csr_get_row_nnz(num_rows, query, seed=1):
    generator = torch.Generator().manual_seed(seed)
    degrees = torch.randint(0, 7, (num_rows,), generator=generator, dtype=torch.int64)
    indptr = torch.cat([torch.zeros(1, dtype=torch.int64), degrees.cumsum(0)]).to(DEVICE)
    ids = torch.randint(0, num_rows, (query,), generator=generator,
                        dtype=torch.int64).to(DEVICE)
    seconds = _timeit(csr_get_row_nnz, indptr, ids)
    LOGGER.info("csr_get_row_nnz rows=%s query=%s %.3f ms",
                num_rows, query, seconds * 1e3)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.npu.set_device(DEVICE)
    for shape in [(65536, 65536), (1048576, 1048576), (1048576, 16384)]:
        bench_csr_get_row_nnz(*shape)

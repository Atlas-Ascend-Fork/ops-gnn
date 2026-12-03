# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Benchmark csr_slice_rows on arch22.

Usage:
    NPU_DEVICE_ID=0 python test/csr_slice_rows/arch22/benchmark_csr_slice_rows.py
"""

import logging
import os
import time

import torch

from ops_gnn import csr_slice_rows

LOGGER = logging.getLogger("csr_slice_rows_benchmark")
DEVICE = torch.device(f"npu:{int(os.environ.get('NPU_DEVICE_ID', '0'))}")
WARMUP = 5
ITERS = 20


def _timeit(fn, *args, **kwargs):
    for _ in range(WARMUP):
        fn(*args, **kwargs)
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(ITERS):
        fn(*args, **kwargs)
    torch.npu.synchronize()
    return (time.perf_counter() - start) / ITERS


def _matrix(num_rows, seed=1):
    generator = torch.Generator().manual_seed(seed)
    degrees = torch.randint(0, 9, (num_rows,), generator=generator, dtype=torch.int64)
    indptr = torch.cat([torch.zeros(1, dtype=torch.int64), degrees.cumsum(0)])
    indices = torch.randint(0, 1024, (int(indptr[-1]),), generator=generator,
                            dtype=torch.int64)
    return indptr.to(DEVICE), indices.to(DEVICE)


def bench_range(num_rows, query):
    indptr, indices = _matrix(num_rows)
    seconds = _timeit(csr_slice_rows, indptr, indices, start=0, end=query)
    LOGGER.info("csr_slice_rows range rows=%s query=%s %.3f ms",
                num_rows, query, seconds * 1e3)


def bench_list(num_rows, query):
    indptr, indices = _matrix(num_rows)
    ids = torch.randint(0, num_rows, (query,), dtype=torch.int64).to(DEVICE)
    seconds = _timeit(csr_slice_rows, indptr, indices, ids)
    LOGGER.info("csr_slice_rows list rows=%s query=%s %.3f ms",
                num_rows, query, seconds * 1e3)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.npu.set_device(DEVICE)
    bench_range(65536, 65536)
    bench_range(1048576, 1048576)
    bench_list(65536, 65536)
    bench_list(1048576, 16384)

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Benchmark GatherMM on arch22.

Usage:
    NPU_DEVICE_ID=0 python test/gather_mm/arch22/benchmark_gather_mm.py
"""

import logging
import os
import time

import torch

from ops_gnn import gather_mm, gather_mm_scatter

LOGGER = logging.getLogger("gather_mm_benchmark")
DEVICE = torch.device(f"npu:{int(os.environ.get('NPU_DEVICE_ID', '0'))}")
WARMUP = 5
ITERS = 20


def _randn(shape, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator, dtype=torch.float32).to(DEVICE)


def _timeit(fn, *args):
    for _ in range(WARMUP):
        fn(*args)
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(ITERS):
        fn(*args)
    torch.npu.synchronize()
    return (time.perf_counter() - start) / ITERS


def bench_gather_mm(m, k, n, b_slices):
    a = _randn((m, k), 1)
    b = _randn((b_slices, k, n), 2)
    idx_a = torch.randint(0, m, (m,), dtype=torch.int64).to(DEVICE)
    idx_b = torch.randint(0, b_slices, (m,), dtype=torch.int64).to(DEVICE)
    seconds = _timeit(gather_mm, a, b, idx_a, idx_b)
    gflops = 2.0 * m * k * n / seconds / 1e9
    LOGGER.info("gather_mm m=%s k=%s n=%s b_slices=%s %.3f ms %.2f GFLOP/s",
                m, k, n, b_slices, seconds * 1e3, gflops)


def bench_scatter_k1(m, k, n, b_slices):
    a = _randn((m, k), 3)
    b = _randn((b_slices, k, n), 4)
    idx_b = torch.randint(0, b_slices, (m,), dtype=torch.int64).to(DEVICE)
    idx_c = torch.randint(0, max(m // 4, 1), (m,), dtype=torch.int64)
    num_c = int(idx_c.max().item()) + 1
    seconds = _timeit(gather_mm_scatter, a, b, None, idx_b, idx_c.to(DEVICE), num_c)
    LOGGER.info("scatter_k1 m=%s k=%s n=%s b_slices=%s num_c=%s %.3f ms",
                m, k, n, b_slices, num_c, seconds * 1e3)


def bench_scatter_k2(m, k, n, b_slices):
    a = _randn((m, k), 5)
    b = _randn((b_slices, n), 6)
    idx_b = torch.randint(0, b_slices, (m,), dtype=torch.int64).to(DEVICE)
    idx_c = torch.randint(0, max(m // 4, 1), (m,), dtype=torch.int64)
    num_c = int(idx_c.max().item()) + 1
    seconds = _timeit(gather_mm_scatter, a, b, None, idx_b, idx_c.to(DEVICE), num_c)
    LOGGER.info("scatter_k2 m=%s k=%s n=%s b_slices=%s num_c=%s %.3f ms",
                m, k, n, b_slices, num_c, seconds * 1e3)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.npu.set_device(DEVICE)
    for shape in [(1024, 8, 8, 256), (16384, 8, 8, 1024), (65536, 8, 8, 4096)]:
        bench_gather_mm(*shape)
    for shape in [(1024, 8, 8, 256), (16384, 8, 8, 1024)]:
        bench_scatter_k1(*shape)
        bench_scatter_k2(*shape)

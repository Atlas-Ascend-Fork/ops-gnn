# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Benchmark segment_mm_backward_b on arch22.

Usage:
    NPU_DEVICE_ID=0 python test/segment_mm_backward_b/arch22/benchmark_segment_mm_backward_b.py
"""

import logging
import os
import time

import torch

from ops_gnn import segment_mm_backward_b

LOGGER = logging.getLogger("segment_mm_backward_b_benchmark")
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


def _segment_lengths(rows, blocks, seed):
    generator = torch.Generator().manual_seed(seed)
    lengths = torch.randint(0, rows // blocks + 1, (blocks,), generator=generator)
    lengths[-1] = rows - int(lengths[:-1].sum())
    lengths[-1] = max(int(lengths[-1]), 0)
    return torch.tensor(lengths.tolist(), dtype=torch.int32)


def bench_segment_mm_backward_b(rows, n, m, blocks):
    seglen = _segment_lengths(rows, blocks, 1)
    rows = int(seglen.sum())
    a = _randn((rows, n), 2)
    d_c = _randn((rows, m), 3)
    seconds = _timeit(segment_mm_backward_b, a, d_c, seglen)
    gflops = 2.0 * rows * n * m / seconds / 1e9
    LOGGER.info("segment_mm_backward_b rows=%s n=%s m=%s blocks=%s %.3f ms %.2f GFLOP/s",
                rows, n, m, blocks, seconds * 1e3, gflops)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.npu.set_device(DEVICE)
    for shape in [(65536, 64, 64, 1024), (65536, 128, 128, 4096), (1 << 20, 64, 64, 16384)]:
        bench_segment_mm_backward_b(*shape)

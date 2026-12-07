# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Latency benchmark for ``index_select`` (milliseconds).

Usage: python3 benchmark_index_select.py [--iter 100] [--warmup 20] [--device npu:0]
"""

import argparse
import logging
import time

import torch

import ops_gnn

_SIZES = (1 << 16, 1 << 20, 1 << 22)
_DTYPES = (torch.int32, torch.int64, torch.float32, torch.float64)


def _measure(call, warmup, iters):
    for _ in range(warmup):
        call()
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        call()
    torch.npu.synchronize()
    return (time.perf_counter() - start) / iters * 1000.0


def _check(src, index):
    got = ops_gnn.index_select(src, index)
    ref = torch.index_select(src, 0, index)
    torch.testing.assert_close(got, ref, rtol=0, atol=0)


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iter", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.iter <= 0 or args.warmup < 0:
        parser.error("--iter must be positive and --warmup must be nonnegative")
    return args


def main():
    args = _parse_args()
    if args.device.startswith("npu"):
        torch.npu.set_device(int(args.device.split(":")[-1]))
    torch.manual_seed(args.seed)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.info("device=%s warmup=%d iters=%d seed=%d", args.device, args.warmup,
                 args.iter, args.seed)
    for dtype in _DTYPES:
        for size in _SIZES:
            if dtype in (torch.int32, torch.int64):
                src = torch.randint(-1000, 1000, (size,), dtype=dtype, device=args.device)
            else:
                src = torch.rand(size, dtype=dtype, device=args.device)
            index = torch.randint(size, (size,), dtype=torch.int64, device=args.device)
            _check(src, index)
            ours = _measure(lambda: ops_gnn.index_select(src, index), args.warmup, args.iter)
            ref = _measure(lambda: torch.index_select(src, 0, index), args.warmup, args.iter)
            logging.info("%-7s n=%-8d ours=%.4f ms ref=%.4f ms",
                         str(dtype).split(".")[-1], size, ours, ref)


if __name__ == "__main__":
    main()

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Benchmark update_grad_minmax against the DGL Ascend kernel when available."""

import argparse
import logging
import os
import time
from functools import partial

import torch


def _sync():
    torch.npu.synchronize()


def _time(fn, warmup=5, repeat=20):
    for _ in range(warmup):
        fn()
    _sync()
    start = time.perf_counter()
    for _ in range(repeat):
        fn()
    _sync()
    return (time.perf_counter() - start) / repeat * 1e6


def _make(shape, m, idtype, seed=0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    feat = torch.randn(shape, generator=generator).npu()
    idx = torch.randint(0, m, shape, generator=generator).to(idtype).npu()
    idx_etype = torch.randint(0, 4, shape, generator=generator).to(idtype).npu()
    out = torch.zeros((m,) + tuple(shape[1:])).npu()
    return feat, idx, idx_etype, out


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=20)
    args = parser.parse_args()

    torch.npu.set_device(int(os.environ.get("NPU_DEVICE_ID", "0")))
    from ops_gnn import update_grad_minmax

    cases = [
        ((1024, 16), 256, torch.int32),
        ((1024, 16), 256, torch.int64),
        ((4096, 64), 1024, torch.int64),
        ((16384, 32), 4096, torch.int64),
        ((1024, 512), 256, torch.int64),
    ]
    logging.info(f"{'shape':>16} {'m':>6} {'idtype':>8} {'opsgnn_us':>12}")
    for shape, m, idtype in cases:
        feat, idx, idx_etype, out = _make(shape, m, idtype)
        fn = partial(update_grad_minmax, feat, idx, idx_etype, 1, out)
        micros = _time(fn, repeat=args.repeat)
        logging.info(f"{str(shape):>16} {m:>6} {str(idtype):>8} {micros:>12.1f}")


if __name__ == "__main__":
    main()

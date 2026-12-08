# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Benchmark BackwardSegmentCmp against the DGL Ascend implementation."""

import argparse
import logging
import os
import statistics
import time
from functools import partial

import torch


def _sync():
    torch.npu.synchronize()


def _time(fn, warmup=5, repeat=20):
    for _ in range(warmup):
        fn()
    _sync()
    samples = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        _sync()
        samples.append((time.perf_counter() - start) * 1e6)
    ordered = sorted(samples)
    p90 = ordered[min(int(0.9 * len(ordered)), len(ordered) - 1)]
    return statistics.median(samples), p90


def _make(shape, m, idtype, seed=0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    feat = torch.randn(shape, generator=generator).npu()
    rows = torch.randperm(m, generator=generator)[:shape[0]]
    arg = rows.unsqueeze(1).repeat(1, shape[1]).to(idtype).npu()
    return feat, arg


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=20)
    args = parser.parse_args()
    if args.repeat <= 0:
        raise ValueError("repeat must be positive")

    torch.npu.set_device(int(os.environ.get("NPU_DEVICE_ID", "0")))
    from ops_gnn import backward_segment_cmp
    try:
        from dgl._sparse_ops import _bwd_segment_cmp
    except (ImportError, OSError, RuntimeError) as exc:
        logging.warning("DGL native benchmark unavailable: %s", exc)
        _bwd_segment_cmp = None

    cases = [
        ((1024, 16), 1024, torch.int32),
        ((1024, 16), 1024, torch.int64),
        ((4096, 64), 4096, torch.int64),
        ((16384, 32), 16384, torch.int64),
        ((1024, 512), 1024, torch.int64),
    ]
    logging.info("%16s %8s %12s %12s %12s %12s", "shape", "idtype", "ops_med_us",
                 "ops_p90_us", "dgl_med_us", "dgl_p90_us")
    for shape, m, idtype in cases:
        feat, arg = _make(shape, m, idtype)
        ops_fn = partial(backward_segment_cmp, feat, arg, m)
        ops_median, ops_p90 = _time(ops_fn, repeat=args.repeat)
        if _bwd_segment_cmp is None:
            logging.info("%16s %8s %12.1f %12.1f %12s %12s", str(shape), str(idtype),
                         ops_median, ops_p90, "n/a", "n/a")
            continue
        dgl_fn = partial(_bwd_segment_cmp, feat, arg, m)
        dgl_median, dgl_p90 = _time(dgl_fn, repeat=args.repeat)
        logging.info("%16s %8s %12.1f %12.1f %12.1f %12.1f", str(shape), str(idtype),
                     ops_median, ops_p90, dgl_median, dgl_p90)


if __name__ == "__main__":
    main()

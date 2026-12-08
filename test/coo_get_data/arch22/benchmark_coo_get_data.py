# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""COOGetData A2/A3 public-interface latency benchmark (milliseconds).

Each shape reports hit (real edges), miss (full scan) and hit-with-data; one
``torch.npu.synchronize()`` follows the timed loop.
"""

import argparse
import logging
import os
import time
from typing import NamedTuple

import torch

import ops_gnn


class Shape(NamedTuple):
    queries: int
    edges: int


SHAPES = (
    Shape(10_000, 1_000),
    Shape(1_000, 10_000),
    Shape(100, 100_000),
    Shape(10, 1_000_000),
)
VARIANTS = ("hit", "miss", "hit_data")
DTYPES = {"int32": torch.int32, "int64": torch.int64}


def setup_device(name):
    device = torch.device(name)
    if device.type == "npu":
        index = device.index if device.index is not None else int(os.getenv("NPU_DEVICE_ID", "0"))
        torch.npu.set_device(index)
        return torch.device(f"npu:{index}")
    return device


def synchronize(device):
    if device.type == "npu":
        torch.npu.synchronize()


def make_inputs(shape, variant, dtype, seed, device):
    torch.manual_seed(seed)
    ids = torch.arange(shape.edges, dtype=torch.int64, device=device)
    row = ids.to(dtype)
    col = (ids + shape.edges).to(dtype)
    if variant == "miss":
        query_row = torch.full((shape.queries,), -1, dtype=torch.int64, device=device).to(dtype)
        query_col = query_row
        return row, col, query_row, query_col, None
    query = torch.randint(0, shape.edges, (shape.queries,), dtype=torch.int64,
                          device=device)
    query_row = row[query]
    query_col = col[query]
    data = (ids + 1).to(dtype) if variant == "hit_data" else None
    return row, col, query_row, query_col, data


@torch.no_grad()
def bench(inputs, config, device):
    row, col, query_row, query_col, data = inputs
    warmup, iters = config
    for _ in range(warmup):
        ops_gnn.coo_get_data(row, col, query_row, query_col, data)
    synchronize(device)
    start = time.perf_counter()
    for _ in range(iters):
        ops_gnn.coo_get_data(row, col, query_row, query_col, data)
    synchronize(device)
    return (time.perf_counter() - start) / iters * 1000.0


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iter", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--device", default="npu")
    parser.add_argument("--dtype", default="int64", choices=tuple(DTYPES))
    parser.add_argument("--shape-index", type=int, default=None, choices=range(len(SHAPES)))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.iter <= 0 or args.warmup < 0:
        parser.error("--iter must be positive and --warmup must be nonnegative")
    device = setup_device(args.device)
    if device.type != "npu":
        parser.error("benchmark_coo_get_data requires an Ascend NPU")
    return args, device


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args, device = parse_args()
    dtype = DTYPES[args.dtype]
    logging.info("device=%s dtype=%s iter=%d warmup=%d",
                 torch.npu.get_device_name(device.index), args.dtype, args.iter, args.warmup)
    selected = range(len(SHAPES)) if args.shape_index is None else (args.shape_index,)
    for index in selected:
        shape = SHAPES[index]
        for variant in VARIANTS:
            row, col, query_row, query_col, data = make_inputs(
                shape, variant, dtype, args.seed, device)
            latency = bench((row, col, query_row, query_col, data),
                            (args.warmup, args.iter), device)
            logging.info(
                "shape=%d queries=%7d edges=%8d variant=%-9s latency_ms=%9.3f",
                index, shape.queries, shape.edges, variant, latency)


if __name__ == "__main__":
    main()

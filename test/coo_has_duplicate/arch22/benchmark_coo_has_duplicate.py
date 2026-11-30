# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""COOHasDuplicate A2/A3 public-interface latency benchmark (milliseconds).

The operator returns a host ``bool``, so every measured call already
synchronizes the device (device-to-host flag read); the reported time is the
wall-clock average of the whole public call.  Inputs are generated in the
script: ``nodes`` bounds the node ids (well below the host's 4M LSD budget),
``edges`` is the COO length.

Usage:
    python3 benchmark_coo_has_duplicate.py [--iter 50] [--warmup 10]
        [--dtype int64] [--shape-index N]
"""

import argparse
import logging
import os
import time
from typing import NamedTuple

import torch
import ops_gnn


class Shape(NamedTuple):
    edges: int
    nodes: int


SHAPES = (
    Shape(10_000, 1_000),
    Shape(100_000, 10_000),
    Shape(1_000_000, 100_000),
    Shape(1_000_000, 1_000_000),
    Shape(4_000_000, 100_000),
)
VARIANTS = ("multigraph", "simple")
DTYPES = {"int32": torch.int32, "int64": torch.int64}


def setup_device(name):
    device = torch.device(name)
    if device.type == "npu":
        index = device.index if device.index is not None else int(os.getenv("NPU_DEVICE_ID", "0"))
        torch.npu.set_device(index)
        device = torch.device(f"npu:{index}")
    return device


def synchronize(device):
    if device.type == "npu":
        torch.npu.synchronize()


def make_inputs(shape, variant, dtype, seed, device):
    """Return one COO pair: random edges or strictly distinct (row, col) pairs."""
    torch.manual_seed(seed)
    if variant == "simple":
        # (i % nodes, i // nodes) is injective while edges <= nodes * nodes, so
        # the pair set stays duplicate-free; build it on the host and move it.
        ids = torch.arange(shape.edges, dtype=torch.int64)
        row = (ids % shape.nodes).to(device)
        col = ((ids // shape.nodes) % shape.nodes).to(device)
    else:
        row = torch.randint(0, shape.nodes, (shape.edges,), device=device)
        col = torch.randint(0, shape.nodes, (shape.edges,), device=device)
    return row.to(dtype), col.to(dtype)


@torch.no_grad()
def bench(row, col, warmup, iters, device):
    for _ in range(warmup):
        ops_gnn.coo_has_duplicate(row, col)
    synchronize(device)
    start = time.perf_counter()
    for _ in range(iters):
        ops_gnn.coo_has_duplicate(row, col)
    synchronize(device)
    return (time.perf_counter() - start) / iters * 1000


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iter", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--device", default="npu")
    parser.add_argument("--dtype", default="int64", choices=tuple(DTYPES))
    parser.add_argument("--shape-index", type=int, default=None, choices=range(len(SHAPES)))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.iter <= 0 or args.warmup < 0:
        parser.error("--iter must be positive and --warmup must be nonnegative")
    device = setup_device(args.device)
    if device.type != "npu":
        parser.error("benchmark_coo_has_duplicate requires an Ascend NPU")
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
            row, col = make_inputs(shape, variant, dtype, args.seed, device)
            latency = bench(row, col, args.warmup, args.iter, device)
            result = ops_gnn.coo_has_duplicate(row, col)
            logging.info("shape=%d edges=%9d nodes=%8d variant=%-10s latency_ms=%8.3f result=%s",
                         index, shape.edges, shape.nodes, variant, latency, result)


if __name__ == "__main__":
    main()

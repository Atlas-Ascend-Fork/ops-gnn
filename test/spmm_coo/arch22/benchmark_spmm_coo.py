# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Benchmark ops_gnn.spmm_coo on arch22."""

import argparse
import logging
import os
import time

import torch

import torch_npu  # noqa: F401  # Register the NPU device.

_DTYPES = {"float16": torch.float16, "float32": torch.float32}


def _parse_args():
    parser = argparse.ArgumentParser(description="Benchmark ops_gnn.spmm_coo")
    parser.add_argument("--nodes", type=int, default=4096)
    parser.add_argument("--edges", type=int, default=65536)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--batches", type=int, default=1)
    parser.add_argument("--op", default="copy_lhs",
                        choices=["copy_lhs", "copy_rhs", "add", "sub", "mul", "div"])
    parser.add_argument("--reduce", default="sum",
                        choices=["sum", "max", "min"])
    parser.add_argument("--dtype", default="float16", choices=sorted(_DTYPES))
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    return parser.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = _parse_args()
    from ops_gnn import spmm_coo

    device = int(os.getenv("NPU_DEVICE_ID", "0"))
    torch.npu.set_device(device)
    dtype = _DTYPES[args.dtype]
    trailing = (args.batches, args.width) if args.batches > 1 else (args.width,)
    rows = args.edges if args.op in ("copy_rhs", "add", "sub", "mul", "div") \
        else args.nodes
    shape = (rows,) + trailing
    row = torch.randint(0, args.nodes, (args.edges,), dtype=torch.int64,
                        device="npu")
    col = torch.randint(0, args.nodes, (args.edges,), dtype=torch.int64,
                        device="npu")
    lhs = None if args.op == "copy_rhs" else \
        torch.randn((args.nodes,) + trailing, dtype=dtype, device="npu")
    rhs = None if args.op == "copy_lhs" else \
        torch.randn(shape, dtype=dtype, device="npu")

    for _ in range(args.warmup):
        spmm_coo(row, col, x=lhs, rhs=rhs, num_rows=args.nodes,
                 num_cols=args.nodes, op=args.op, reduce=args.reduce)
    torch.npu.synchronize()

    start = time.perf_counter()
    for _ in range(args.iters):
        spmm_coo(row, col, x=lhs, rhs=rhs, num_rows=args.nodes,
                 num_cols=args.nodes, op=args.op, reduce=args.reduce)
    torch.npu.synchronize()
    elapsed = (time.perf_counter() - start) / args.iters
    logging.info("spmm_coo op=%s reduce=%s dtype=%s nodes=%d edges=%d "
                 "width=%d batches=%d: %.3f ms/iter",
                 args.op, args.reduce, args.dtype, args.nodes, args.edges,
                 args.width, args.batches, elapsed * 1e3)


if __name__ == "__main__":
    main()

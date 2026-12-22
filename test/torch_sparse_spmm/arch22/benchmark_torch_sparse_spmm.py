# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Measure A2/A3 torch_sparse SpMM public-frontend latency on NPU."""

import argparse
import logging
import time

import torch


def make_inputs(rows, cols, features, edges, dtype, device, feature_weights):
    generator = torch.Generator().manual_seed(41)
    row = torch.randint(rows, (edges,), generator=generator).sort().values
    col = torch.randint(cols, (edges,), generator=generator)
    indptr = torch.cat((
        torch.zeros(1, dtype=torch.int64),
        torch.bincount(row, minlength=rows).cumsum(0)))
    value = (torch.rand((edges, features), generator=generator) * 2 - 1
             if feature_weights
             else torch.rand(edges, generator=generator) * 2 - 1).to(dtype)
    mat = (torch.rand((cols, features), generator=generator) * 2 - 1).to(dtype)
    return [item.to(device) for item in (indptr, col, value, mat)]


def measure(call, warmup, iterations):
    for _ in range(warmup):
        call()
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        call()
    torch.npu.synchronize()
    return (time.perf_counter() - start) / iterations * 1000.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--cols", type=int, default=1024)
    parser.add_argument("--features", type=int, default=64)
    parser.add_argument("--edges", type=int, default=8192)
    parser.add_argument("--dtype", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--reduce", choices=("sum", "mean"), default="sum")
    parser.add_argument("--feature-weights", action="store_true")
    parser.add_argument("--iter", dest="iterations", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()
    if min(args.rows, args.cols, args.features, args.edges) < 1:
        parser.error("rows, cols, features and edges must be positive")
    if args.iterations < 1 or args.warmup < 1:
        parser.error("--iter and --warmup must be positive")

    import torch_npu  # noqa: F401
    import torch_sparse
    import ops_gnn  # noqa: F401

    if not torch.npu.is_available():
        parser.error("Ascend NPU is required")
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    dtype = torch.float16 if args.dtype == "fp16" else torch.float32
    indptr, col, value, mat = make_inputs(
        args.rows, args.cols, args.features, args.edges, dtype, device,
        args.feature_weights)
    sparse = torch_sparse.SparseTensor(
        rowptr=indptr, col=col, value=value,
        sparse_sizes=(args.rows, args.cols), is_sorted=True, trust_data=True)
    row = torch.repeat_interleave(
        torch.arange(args.rows, dtype=torch.int64, device=device),
        indptr[1:] - indptr[:-1])
    index = torch.stack((row, col))

    def forward():
        return sparse.matmul(mat, args.reduce)

    def coo_forward():
        return torch_sparse.spmm(
            index, value, args.rows, args.cols, mat)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    csr_ms = measure(forward, args.warmup, args.iterations)
    logging.info(
        "csr %s %s R/C/F/E=%s/%s/%s/%s feature_weights=%s "
        "forward_ms=%.4f", args.reduce, args.dtype, args.rows, args.cols,
        args.features, args.edges, args.feature_weights, csr_ms)
    coo_ms = measure(coo_forward, args.warmup, args.iterations)
    logging.info(
        "coo sum %s R/C/F/E=%s/%s/%s/%s feature_weights=%s "
        "forward_ms=%.4f", args.dtype, args.rows, args.cols, args.features,
        args.edges, args.feature_weights, coo_ms)


if __name__ == "__main__":
    main()

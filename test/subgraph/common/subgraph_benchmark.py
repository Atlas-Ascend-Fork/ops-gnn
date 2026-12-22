# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared subgraph benchmark runner for arch22 and arch35."""

import argparse
import json
import logging
import statistics
import time

import torch

import ops_gnn

LOGGER = logging.getLogger(__name__)


def _make_csr(num_nodes, num_edges, dtype, seed):
    generator = torch.Generator().manual_seed(seed)
    degrees = torch.full((num_nodes,), num_edges // num_nodes, dtype=torch.long)
    degrees[:num_edges % num_nodes] += 1
    rowptr = torch.zeros(num_nodes + 1, dtype=torch.long)
    rowptr[1:] = torch.cumsum(degrees, 0)
    col = torch.randint(num_nodes, (num_edges,), generator=generator, dtype=torch.long)
    return rowptr.to(dtype), col.to(dtype)


def _measure(warmup, repeats, call):
    for _ in range(warmup):
        call()
    torch.npu.synchronize()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        result = call()
        torch.npu.synchronize()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return samples, result


def _build_parser(default_e):
    parser = argparse.ArgumentParser(description="Benchmark ops_gnn.subgraph")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--n", type=int, default=1_000_000)
    parser.add_argument("--e", type=int, default=default_e)
    parser.add_argument("--n-q", type=int, nargs="+", default=[1000, 10000, 100000])
    parser.add_argument("--dtype", nargs="+", default=["int32", "int64"])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iter", type=int, default=20)
    parser.add_argument("--output", type=str)
    return parser


def _valid_q_sizes(q_sizes, num_nodes):
    for q in q_sizes:
        if q <= 0:
            return False
        if q > num_nodes:
            return False
    return True


def _validate_args(parser, args):
    if args.n <= 0:
        parser.error("n must be positive")
    if args.e < 0:
        parser.error("e must be >= 0")
    if args.warmup < 0:
        parser.error("warmup must be >= 0")
    if args.iter <= 0:
        parser.error("iter must be > 0")
    for name in args.dtype:
        if name not in ("int32", "int64"):
            parser.error(f"unsupported dtype: {name}")
    if not _valid_q_sizes(args.n_q, args.n):
        parser.error("each q must be in (0, n]")


def _write_output(path, rows):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)
        handle.write("\n")


def _run_shape(args, dtype_name, dtype, rowptr, col, generator,
               include_thread_rows, thread_rows):
    device_rowptr = rowptr.npu()
    device_col = col.npu()
    rows = []
    for q in args.n_q:
        nodes = torch.randperm(args.n, generator=generator)[:q].to(dtype).npu()
        samples, result = _measure(
            args.warmup, args.iter,
            lambda nodes=nodes: ops_gnn.subgraph(device_rowptr, device_col, nodes))
        elapsed_ms = statistics.median(samples)
        row = {
            "op": "subgraph",
            "n": args.n,
            "e": args.e,
            "q": q,
            "dtype": dtype_name,
            "warmup": args.warmup,
            "iter": args.iter,
            "median_ms": round(elapsed_ms, 3),
            "min_ms": round(min(samples), 3),
            "max_ms": round(max(samples), 3),
            "kept_edges": int(result[0][-1].item()),
            "ms_per_million_edges": round(elapsed_ms * 1e6 / max(args.e, 1), 3),
        }
        if include_thread_rows:
            row["thread_rows"] = thread_rows
        LOGGER.info("%s", json.dumps(row, sort_keys=True))
        rows.append(row)
    return rows


def run_benchmark(default_e, include_thread_rows=False):
    parser = _build_parser(default_e)
    args = parser.parse_args()
    _validate_args(parser, args)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.npu.set_device(args.device)
    thread_rows = args.e <= 16 * args.n
    rows = []
    for dtype_name in args.dtype:
        dtype = getattr(torch, dtype_name)
        rowptr, col = _make_csr(args.n, args.e, dtype, args.seed)
        generator = torch.Generator().manual_seed(args.seed + 1)
        rows.extend(_run_shape(args, dtype_name, dtype, rowptr, col,
                               generator, include_thread_rows, thread_rows))
    if args.output:
        _write_output(args.output, rows)


if __name__ == "__main__":
    run_benchmark(default_e=32_000_000)

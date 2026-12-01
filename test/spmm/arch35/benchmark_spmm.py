# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Benchmark the arch35 ``ops_gnn.spmm``/``bspmm`` native path.

Run from the repository root with ``PYTHONPATH=python``. The report keeps the
public call, the direct ``torch_sparse_spmm`` forward that shares the same SIMT
kernel and the CPU combination baseline apart, so the ratio is only compared
within the 950 platform.
"""
import argparse
import json
import logging
import os
import platform
import statistics
import time
from pathlib import Path
import runpy

import torch
import torch_npu
from ops_gnn import _pybind, bspmm, spmm

spmm_reference = runpy.run_path(str(Path(__file__).with_name("golden.py")))[
    "spmm_reference"]

logging.basicConfig(level=logging.INFO, format="%(message)s")
_LOGGER = logging.getLogger(__name__)

_REDUCE_CODE = {"sum": 0, "mean": 1, "min": 2, "max": 3}


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--sources", type=int, default=4096)
    parser.add_argument("--edges", type=int, default=65536)
    parser.add_argument("--features", type=int, default=33)
    parser.add_argument("--batches", type=int, default=0,
                        help="positive value uses [sources, batches, features]")
    parser.add_argument("--op",
                        choices=["copy_lhs", "copy_rhs", "add", "sub", "mul", "div"],
                        default="copy_lhs")
    parser.add_argument("--reduce", choices=["sum", "min", "max", "mean"],
                        default="sum")
    parser.add_argument("--dtype", choices=["float16", "float32"],
                        default="float16")
    parser.add_argument("--distribution",
                        choices=["uniform", "powerlaw", "hub", "empty"],
                        default="uniform")
    parser.add_argument("--index-dtype", choices=["int32", "int64"],
                        default="int64")
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--cpu-repeat", type=int, default=3)
    args = parser.parse_args()
    if min(args.rows, args.sources, args.features, args.repeat) <= 0:
        parser.error("rows, sources, features, repeat must be positive")
    if args.edges < 0 or args.batches < 0:
        parser.error("edges and batches must be nonnegative")
    if args.op == "copy_rhs" and args.dtype != "float32":
        parser.error("copy_rhs supports only float32")
    return args


def _make_inputs(args):
    torch.npu.set_device(int(os.environ.get("NPU_DEVICE_ID", "0")))
    torch.manual_seed(42)
    weights = torch.ones(args.rows)
    if args.distribution == "powerlaw":
        weights = torch.arange(1, args.rows + 1).float().pow(-1.5)
    if args.distribution == "hub":
        weights[0] = args.rows * 100
    if args.distribution == "empty":
        weights[1:] = 0
    destinations = (torch.multinomial(weights, args.edges, replacement=True)
                    if args.edges else torch.empty(0, dtype=torch.long))
    index_dtype = getattr(torch, args.index_dtype)
    counts = torch.bincount(destinations, minlength=args.rows).cumsum(0)
    ptr = torch.cat([torch.zeros(1, dtype=torch.long), counts]).to(index_dtype)
    idx = torch.randint(args.sources, (args.edges,), dtype=index_dtype)
    dtype = getattr(torch, args.dtype)
    trailing = (args.batches, args.features) if args.batches else (args.features,)
    node = torch.randn((args.sources,) + trailing, dtype=dtype)
    edge = torch.randn((args.edges,) + trailing, dtype=dtype)
    if args.op == "div":
        edge = edge.abs() + 0.5
    x = edge if args.op == "copy_rhs" else node
    rhs = edge if args.op in ("add", "sub", "mul", "div") else None
    return ptr, idx, x, rhs, trailing


def _run_public(args, trailing, ptr, idx, x, rhs):
    aggregate = bspmm if len(trailing) >= 2 else spmm
    torch.npu.synchronize()
    start = time.perf_counter()
    result = aggregate(ptr, idx, x, op=args.op, reduce=args.reduce, rhs=rhs)
    torch.npu.synchronize()
    return (time.perf_counter() - start) * 1000, result


def _run_torch_sparse(args, ptr, idx, x):
    forward = _pybind.torch_sparse_spmm.forward
    outtype = 1 if args.dtype == "float16" else 0
    ptr_npu = ptr.to(torch.int64).npu()
    idx_npu = idx.to(torch.int64).npu()
    torch.npu.synchronize()
    start = time.perf_counter()
    result, _ = forward(ptr_npu, idx_npu, None, x,
                        _REDUCE_CODE[args.reduce], outtype)
    torch.npu.synchronize()
    return (time.perf_counter() - start) * 1000, result


def _run_cpu(args, ptr, idx, x, rhs, repeat):
    reference = spmm_reference(ptr, idx, x=x, rhs=rhs, op=args.op,
                               reduce=args.reduce)
    times = []
    for _ in range(max(1, repeat)):
        start = time.perf_counter()
        spmm_reference(ptr, idx, x=x, rhs=rhs, op=args.op, reduce=args.reduce)
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times), reference


def _median(run, repeat):
    for _ in range(10):
        run()
    return statistics.median(run()[0] for _ in range(repeat))


def main():
    args = _parse_args()
    ptr, idx, x, rhs, trailing = _make_inputs(args)
    cpu_ms, expected = _run_cpu(args, ptr, idx, x, rhs, args.cpu_repeat)
    ptr_npu, idx_npu = ptr.npu(), idx.npu()
    x_npu = x.npu()
    rhs_npu = rhs.npu() if rhs is not None else None

    cold, got = _run_public(args, trailing, ptr_npu, idx_npu, x_npu, rhs_npu)
    torch.testing.assert_close(got.cpu(), expected, rtol=1e-2, atol=5e-2,
                               equal_nan=True)
    native_ms = _median(
        lambda: _run_public(args, trailing, ptr_npu, idx_npu, x_npu, rhs_npu),
        args.repeat)

    ratio = None
    direct_ms = None
    if args.op == "copy_lhs" and len(trailing) == 1:
        direct_ms = _median(
            lambda: _run_torch_sparse(args, ptr, idx, x_npu), args.repeat)
        ratio = native_ms / direct_ms if direct_ms else None

    report = {
        "parameters": vars(args),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "device": torch.npu.get_device_name(),
        "NPU_ARCH": os.getenv("NPU_ARCH", os.getenv("TARGET_NPU_ARCH")),
        "cold_ms": cold,
        "native_ms": native_ms,
        "torch_sparse_ms": direct_ms,
        "native_over_torch_sparse": ratio,
        "cpu_combination_ms": cpu_ms,
    }
    _LOGGER.info(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

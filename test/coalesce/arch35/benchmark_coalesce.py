# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Benchmark ``coalesce`` for the arch35 build (950, dav-3510).

Measures the public ``ops_gnn.coalesce`` end-to-end latency (sort, dedup and the
SIMT segment reduction) for the four reductions, both float types, several
duplicate ratios and both an edge-only and a multi-channel attribute. The 950
numbers are reported on their own: no A2/A3 or other platform is mixed in.

``--cpu-reference`` additionally times the independent CPU reference of
``test/coalesce/arch22/golden.py`` for the small cases, so the ratio is between
two explicitly labelled platforms.
"""

import argparse
import logging
import os
import runpy
import statistics
import time
from pathlib import Path

import torch

import ops_gnn

# (edges, nodes, duplicate ratio, channels)
CASES = [
    (100_000, 20_000, 0.5, 1),
    (100_000, 20_000, 0.5, 32),
    (1_000_000, 100_000, 0.5, 1),
    (1_000_000, 100_000, 0.5, 32),
    (200_000, 2_000, 0.9, 1),
]
REDUCES = ("sum", "mean", "min", "max")
DTYPES = (torch.float32, torch.float16)
# The CPU reference widens to float64 and is only timed for the small cases.
CPU_REFERENCE_EDGE_LIMIT = 200_000

_GOLDEN = runpy.run_path(str(Path(__file__).resolve().parents[1] / "arch22" / "golden.py"))
cpu_coalesce = _GOLDEN["cpu_coalesce"]


def _make_case(edges, nodes, duplicates, channels, dtype, seed):
    generator = torch.Generator().manual_seed(seed)
    unique = max(1, int(edges * (1.0 - duplicates)))
    base = torch.stack([
        torch.randint(nodes, (unique,), generator=generator),
        torch.randint(nodes, (unique,), generator=generator),
    ])
    picks = torch.randint(unique, (edges,), generator=generator)
    edge_index = base[:, picks]
    shape = (edges,) if channels == 1 else (edges, channels)
    attr = torch.randn(shape, generator=generator, dtype=torch.float32).to(dtype)
    return edge_index, attr


def _time_npu(edge_index, attr, reduce, warmup, iterations):
    for _ in range(warmup):
        ops_gnn.coalesce(edge_index, attr, reduce=reduce)
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        ops_gnn.coalesce(edge_index, attr, reduce=reduce)
    torch.npu.synchronize()
    return (time.perf_counter() - start) * 1000.0 / iterations


def _time_cpu(edge_index, attr, reduce, iterations):
    start = time.perf_counter()
    for _ in range(iterations):
        cpu_coalesce(edge_index, attr, reduce=reduce)
    return (time.perf_counter() - start) * 1000.0 / iterations


def _median_npu(edge_index, attr, reduce, rounds, warmup, iterations):
    return statistics.median([
        _time_npu(edge_index, attr, reduce, warmup, iterations) for _ in range(rounds)
    ])


def _reference_cell(edges, edge_index, attr, reduce):
    """CPU reference timing, or a gap when the case exceeds its size limit."""
    if edges > CPU_REFERENCE_EDGE_LIMIT:
        return " - |"
    return f" {_time_cpu(edge_index, attr, reduce, 1):.3f} |"


def _case_row(edges, channels, dtype, reduce, unique, edge_index, attr, args):
    npu_index, npu_attr = edge_index.npu(), attr.npu()
    milliseconds = _median_npu(
        npu_index, npu_attr, reduce, args.rounds, args.warmup, args.iter)
    row = (f"| {edges} | {unique} | {channels} | "
           f"{str(dtype).split('.')[-1]} | {reduce} | {milliseconds:.3f} |")
    if args.cpu_reference:
        row += _reference_cell(edges, edge_index, attr, reduce)
    return row


def _log_header(cpu_reference):
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.npu.set_device(int(os.getenv("NPU_DEVICE_ID", "0")))
    from ops_gnn import _pybind  # noqa: PLC0415
    logging.info("device: %s | arch: %s", torch.npu.get_device_name(), _pybind.npu_arch)
    logging.info("")
    header = "| 边数 | 唯一边数 | 通道 | dtype | reduce | NPU 中位耗时 (ms) |"
    separator = "| --- | --- | --- | --- | --- | --- |"
    if cpu_reference:
        header += " CPU 参考 (ms) |"
        separator += " --- |"
    logging.info(header)
    logging.info(separator)


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iter", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--cpu-reference", action="store_true")
    args = parser.parse_args()
    for name in ("iter", "warmup", "rounds"):
        if getattr(args, name) < 1:
            parser.error(f"{name} must be positive")
    return args


def main():
    args = _parse_args()
    _log_header(args.cpu_reference)
    for edges, nodes, duplicates, channels in CASES:
        probe_index, _ = _make_case(edges, nodes, duplicates, channels, DTYPES[0], args.seed)
        unique = int(torch.unique(probe_index[0] * nodes + probe_index[1]).numel())
        for dtype in DTYPES:
            edge_index, attr = _make_case(edges, nodes, duplicates, channels, dtype, args.seed)
            for reduce in REDUCES:
                logging.info(_case_row(edges, channels, dtype, reduce, unique,
                                       edge_index, attr, args))


if __name__ == "__main__":
    main()

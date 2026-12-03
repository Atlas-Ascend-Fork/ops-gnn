# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Benchmark of ``disjoint_union_coo`` with a per-graph Python baseline.

The baseline is what a caller writes without the operator: one shift per graph
followed by ``torch.cat``, i.e. several launches plus a host-side bookkeeping
loop. Every case is checked against the same composition on the host before
timing, so the numbers never come from the operator comparing against itself.
"""

import argparse
import json
import logging
import statistics

import torch


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs", type=int, default=8)
    parser.add_argument("--edges-per-graph", type=int, default=1 << 16)
    parser.add_argument("--nodes", type=int, default=1 << 16)
    parser.add_argument("--dtype", choices=("int64", "int32"), default="int64")
    parser.add_argument("--data", action="store_true",
                        help="give every graph an explicit payload")
    parser.add_argument("--mixed", action="store_true",
                        help="leave the payload of every other graph implicit")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    return parser.parse_args()


def _graphs(args, dtype):
    generator = torch.Generator(device="cpu").manual_seed(0)
    parts = []
    for _ in range(args.graphs):
        source = torch.randint(0, args.nodes, (args.edges_per_graph,),
                               generator=generator, dtype=dtype)
        dest = torch.randint(0, args.nodes, (args.edges_per_graph,),
                             generator=generator, dtype=dtype)
        payload = None
        if args.data:
            payload = torch.randint(0, args.nodes, (args.edges_per_graph,),
                                    generator=generator, dtype=dtype)
        parts.append((source, dest, payload))
    return parts


def _shift(parts, num_rows, num_cols, has_data):
    """The per-graph Python composition the kernel replaces."""
    sources, dests, datas = [], [], []
    offset_rows = offset_cols = offset_edges = 0
    for index, (source, dest, payload) in enumerate(parts):
        sources.append(source + offset_rows)
        dests.append(dest + offset_cols)
        if has_data:
            if payload is not None:
                datas.append(payload + offset_edges)
            else:
                datas.append(torch.arange(offset_edges,
                                          offset_edges + source.numel(),
                                          dtype=source.dtype,
                                          device=source.device))
        offset_rows += num_rows[index]
        offset_cols += num_cols[index]
        offset_edges += source.numel()
    data = torch.cat(datas) if has_data else None
    return torch.cat(sources), torch.cat(dests), data


def _median(step, warmup, iters):
    for _ in range(warmup):
        step()
    torch.npu.synchronize()
    samples = []
    for _ in range(iters):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        step()
        end.record()
        torch.npu.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples)


def _check(actual, expected):
    for index, name in enumerate(("source", "dest", "data")):
        got, want = actual[index], expected[index]
        if (got is None) != (want is None):
            raise AssertionError(f"{name}: presence differs from the reference")
        if got is None:
            continue
        if not torch.equal(got.cpu(), want):
            raise AssertionError(f"{name}: values differ from the reference")


def main():
    args = _arguments()
    import torch_npu  # noqa: F401  # Register the NPU device.
    import ops_gnn

    dtype = getattr(torch, args.dtype)
    parts = _graphs(args, dtype)
    if args.mixed:
        parts = [(source, dest, None if index % 2 else payload)
                 for index, (source, dest, payload) in enumerate(parts)]
    has_data = any(payload is not None for _, _, payload in parts)
    num_rows = [args.nodes] * args.graphs
    num_cols = [args.nodes] * args.graphs

    device = "npu"
    npu_parts = [(source.to(device), dest.to(device),
                  None if payload is None else payload.to(device))
                 for source, dest, payload in parts]
    expected = _shift(parts, num_rows, num_cols, has_data)

    datas = [payload for _, _, payload in npu_parts] if has_data else None
    actual = ops_gnn.disjoint_union_coo(
        [source for source, _, _ in npu_parts],
        [dest for _, dest, _ in npu_parts],
        num_rows, num_cols, datas)
    _check(actual[:3], expected)

    kwargs = {"datas": datas} if has_data else {}

    def operator():
        return ops_gnn.disjoint_union_coo(
            [source for source, _, _ in npu_parts],
            [dest for _, dest, _ in npu_parts],
            num_rows, num_cols, **kwargs)

    def baseline():
        return _shift(npu_parts, num_rows, num_cols, has_data)

    operator_ms = _median(operator, args.warmup, args.iters)
    baseline_ms = _median(baseline, args.warmup, args.iters)

    result = {
        "device": torch.npu.get_device_name(),
        "package_version": ops_gnn.__version__,
        "graphs": args.graphs,
        "edges_per_graph": args.edges_per_graph,
        "nodes": args.nodes,
        "dtype": args.dtype,
        "data": has_data,
        "mixed": args.mixed,
        "operator_ms": operator_ms,
        "python_shift_ms": baseline_ms,
        "python_shift_over_operator": baseline_ms / operator_ms,
    }
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.info(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

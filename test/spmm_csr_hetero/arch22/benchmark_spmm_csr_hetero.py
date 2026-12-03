# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Benchmark of ``ops_gnn.spmm_csr_hetero``.

The baseline is the Python loop that calls ``ops_gnn.spmm`` once per relation
and shifts the local source ids by hand; the segmented kernel replaces those
``R`` launches with one. The report labels the platform of the running device,
so A2/A3 and Ascend 950 figures are never mixed.
"""
import argparse
import json
import logging
import os
import platform
import runpy
import statistics
import time
from pathlib import Path

import torch
import torch_npu
from ops_gnn import spmm, spmm_csr_hetero

_GOLDEN = runpy.run_path(Path(__file__).with_name("golden.py"))
golden_reference = _GOLDEN["hetero_reference"]
tolerances = _GOLDEN["tolerances"]
check_close = _GOLDEN["check_close"]

logging.basicConfig(level=logging.INFO, format="%(message)s")
_LOGGER = logging.getLogger(__name__)


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--relations", type=int, default=8)
    parser.add_argument("--rows", type=int, default=4096,
                        help="destination rows per relation")
    parser.add_argument("--sources", type=int, default=4096,
                        help="source nodes per node type")
    parser.add_argument("--edges", type=int, default=131072,
                        help="total edges over all relations")
    parser.add_argument("--features", type=int, default=128)
    parser.add_argument("--op", choices=["copy_lhs", "copy_rhs", "add", "sub",
                                         "mul", "div"], default="copy_lhs")
    parser.add_argument("--reduce", choices=["sum", "mean", "min", "max"],
                        default="sum")
    parser.add_argument("--dtype", choices=["float16", "float32"],
                        default="float32")
    parser.add_argument("--index-dtype", choices=["int32", "int64"],
                        default="int64")
    parser.add_argument("--repeat", type=int, default=50)
    args = parser.parse_args()
    if min(args.relations, args.rows, args.sources, args.features, args.repeat) <= 0:
        parser.error("relations, rows, sources, features, repeat must be positive")
    if args.edges < 0:
        parser.error("edges must be nonnegative")
    return args


def _make_graph(args):
    torch.npu.set_device(int(os.environ.get("NPU_DEVICE_ID", "0")))
    torch.manual_seed(42)
    index_dtype = getattr(torch, args.index_dtype)
    dtype = getattr(torch, args.dtype)
    per_relation = [args.edges // args.relations] * args.relations
    for relation in range(args.edges % args.relations):
        per_relation[relation] += 1
    source_types = [relation % 2 for relation in range(args.relations)]

    indptr_list = []
    indices_list = []
    total_edges = 0
    for relation in range(args.relations):
        edges = per_relation[relation]
        destinations = torch.randint(0, args.rows, (edges,)).sort().values
        counts = torch.bincount(destinations, minlength=args.rows)
        indptr_list.append(
            torch.cat([torch.zeros(1, dtype=torch.int64), counts.cumsum(0)])
            .to(index_dtype))
        indices_list.append(torch.randint(0, args.sources, (edges,)).to(index_dtype))
        total_edges += edges

    def boundaries(values):
        result = [0]
        total = 0
        for value in values:
            total += int(value)
            result.append(total)
        return result

    return {
        "indptr": torch.cat(indptr_list),
        "indices": torch.cat(indices_list),
        # rel_ptr indexes the concatenated edge array; the indptr block of
        # relation r starts at dst_ptr[r] + r.
        "rel_ptr": torch.tensor(
            boundaries([block.numel() for block in indices_list]), dtype=index_dtype),
        "dst_ptr": torch.tensor(boundaries([args.rows] * args.relations),
                                dtype=index_dtype),
        "node_ptr": torch.tensor(boundaries([args.sources, args.sources]),
                                 dtype=index_dtype),
        "rel_src_type": torch.tensor(source_types, dtype=index_dtype),
        "x": torch.randn(2 * args.sources, args.features).to(dtype),
        "rhs": torch.randn(total_edges, args.features).to(dtype),
        "source_types": source_types,
    }


def _to_device(graph):
    return {name: (value.to("npu") if isinstance(value, torch.Tensor) else value)
            for name, value in graph.items()}


def _run_native(graph, args):
    lhs = graph["rhs"] if args.op == "copy_rhs" else graph["x"]
    edge = graph["rhs"] if args.op not in ("copy_lhs", "copy_rhs") else None
    torch.npu.synchronize()
    start = time.perf_counter()
    result = spmm_csr_hetero(
        graph["indptr"], graph["indices"], lhs, rel_ptr=graph["rel_ptr"],
        dst_ptr=graph["dst_ptr"], node_ptr=graph["node_ptr"],
        rel_src_type=graph["rel_src_type"], op=args.op, reduce=args.reduce,
        rhs=edge)
    torch.npu.synchronize()
    return (time.perf_counter() - start) * 1000, result


def _run_reference(graph, args):
    lhs = graph["rhs"] if args.op == "copy_rhs" else graph["x"]
    edge = graph["rhs"] if args.op not in ("copy_lhs", "copy_rhs") else None
    reference, scale = golden_reference(
        graph["indptr"].cpu(), graph["indices"].cpu(),
        x=None if args.op == "copy_rhs" else lhs.cpu(),
        rhs=lhs.cpu() if args.op == "copy_rhs" else (
            None if edge is None else edge.cpu()),
        rel_ptr=graph["rel_ptr"].cpu(), dst_ptr=graph["dst_ptr"].cpu(),
        node_ptr=graph["node_ptr"].cpu(),
        rel_src_type=graph["rel_src_type"].cpu(), op=args.op,
        reduce=args.reduce, accumulate=torch.float64, with_scale=True)
    # The kernel rounds once at write-back, so the float64 reference is rounded to
    # the output dtype before the comparison; an overflow then saturates to the
    # same infinity on both sides.
    return reference.to(getattr(torch, args.dtype)), scale


def _run_baseline(graph, args):
    rel = graph["rel_ptr"].tolist()
    dst = graph["dst_ptr"].tolist()
    node = graph["node_ptr"].tolist()
    x = graph["x"]
    rhs = graph["rhs"]
    indptr = graph["indptr"]
    indices = graph["indices"]
    index_dtype = indices.dtype
    outputs = []
    torch.npu.synchronize()
    start = time.perf_counter()
    for relation in range(args.relations):
        pointer = indptr[dst[relation] + relation:dst[relation + 1] + relation + 1]
        block = indices[rel[relation]:rel[relation + 1]]
        if args.op == "copy_rhs":
            outputs.append(spmm(pointer, block, None, op="copy_rhs",
                                reduce=args.reduce,
                                rhs=rhs[rel[relation]:rel[relation + 1]]))
            continue
        base = node[graph["source_types"][relation]]
        shifted = (block.to(torch.int64) + base).to(index_dtype)
        edge = rhs[rel[relation]:rel[relation + 1]] if args.op != "copy_lhs" else None
        outputs.append(spmm(pointer, shifted, x, op=args.op,
                            reduce=args.reduce, rhs=edge))
    torch.npu.synchronize()
    return (time.perf_counter() - start) * 1000, torch.cat(outputs)


def _median(run, repeat):
    for _ in range(5):
        run()
    return statistics.median(run()[0] for _ in range(repeat))


def main():
    args = _parse_args()
    graph = _to_device(_make_graph(args))
    cold, native = _run_native(graph, args)
    # The kernel is checked against a float64 reference, never against the timed
    # baseline: two device kernels may accumulate one row in different orders and
    # both be correct. The per-row accumulated magnitude widens the allowance of
    # rows that cancel, where a float32 sum keeps a small absolute error but a
    # large relative one.
    expected, scale = _run_reference(graph, args)
    rtol, atol = tolerances(getattr(torch, args.dtype), args.reduce, args.op)
    check_close(native.cpu(), expected, rtol, atol, scale=scale, scale_atol=1e-6)
    del native, expected, scale
    native_ms = _median(lambda: _run_native(graph, args), args.repeat)
    baseline_ms = _median(lambda: _run_baseline(graph, args), args.repeat)
    report = {
        "parameters": vars(args),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "device": torch.npu.get_device_name(),
        "NPU_ARCH": os.getenv("NPU_ARCH", os.getenv("TARGET_NPU_ARCH")),
        "cold_ms": cold,
        "segmented_kernel_ms": native_ms,
        "python_relation_loop_ms": baseline_ms,
        "baseline_over_segmented": baseline_ms / native_ms if native_ms else None,
    }
    _LOGGER.info(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

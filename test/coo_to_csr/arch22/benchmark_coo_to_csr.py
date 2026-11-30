# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Benchmark of ``coo_to_csr`` on arch22 (A2/A3).

Compares the native operator with the DGL Ascend COOToCSR reached through
``DGLGraph.adj_tensors('csr')`` and with a pure torch_npu composition of the same
conversion. Every timed call does a full conversion: the DGL baseline uses a pool
of freshly built graphs, because the native format is cached inside the graph
after the first call.

    NPU_DEVICE_ID=0 python test/coo_to_csr/arch22/benchmark_coo_to_csr.py
    NPU_DEVICE_ID=0 python test/coo_to_csr/arch22/benchmark_coo_to_csr.py --large
"""

import argparse
import logging
import os
import statistics
import time

import torch

DEFAULT_SIZES = [(10_000, 100_000), (100_000, 1_000_000), (300_000, 2_000_000)]
LARGE_SIZES = [(1_000_000, 5_000_000)]

_LOGGER = logging.getLogger(__name__)


def bench(call, repeat, warmup):
    """Median milliseconds of ``call``; each call is fully synchronized."""
    for _ in range(warmup):
        call()
    torch.npu.synchronize()
    samples = []
    for _ in range(repeat):
        torch.npu.synchronize()
        start = time.perf_counter()
        call()
        torch.npu.synchronize()
        samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples)


def composition(row, col, num_rows):
    """Pure torch_npu reference: histogram + stable sort."""
    counts = torch.zeros(num_rows, dtype=row.dtype, device=row.device)
    counts.scatter_add_(0, row, torch.ones_like(row))
    indptr = torch.cat([torch.zeros(1, dtype=row.dtype, device=row.device),
                        counts.cumsum(0)])
    order = torch.argsort(row, stable=True)
    return indptr, torch.gather(col, 0, order), order


def measure_dgl(dgl, row, col, num_rows, repeat, warmup):
    """Native DGL COO -> CSR with a fresh graph per timed call.

    DGL reuses one graph index when two graphs are built from the same tensors,
    so every pool entry clones the edge arrays to force a cold conversion.
    """
    total = repeat + warmup

    def make_graphs():
        return [dgl.graph((row.clone(), col.clone()), num_nodes=num_rows, device="npu")
                for _ in range(total)]

    graphs = make_graphs()
    cursor = {"next": 0}

    def call():
        index = cursor["next"] % total
        cursor["next"] += 1
        return graphs[index].adj_tensors("csr")

    previous = os.environ.get("DGL_ASCEND_OPSGNN")
    os.environ["DGL_ASCEND_OPSGNN"] = "0"
    try:
        return bench(call, repeat, warmup), graphs[0]
    finally:
        if previous is None:
            os.environ.pop("DGL_ASCEND_OPSGNN", None)
        else:
            os.environ["DGL_ASCEND_OPSGNN"] = previous


def measure_size(ops_gnn, dgl, num_rows, num_edges, repeat, warmup):
    """Timings (ms) of one graph size: ours, composition, native and cached."""
    generator = torch.Generator().manual_seed(0)
    row = torch.randint(0, num_rows, (num_edges,), generator=generator).npu()
    col = torch.randint(0, num_rows, (num_edges,), generator=generator).npu()

    ours = bench(lambda: ops_gnn.coo_to_csr(row, col, num_rows), repeat, warmup)
    composed = bench(lambda: composition(row, col, num_rows), repeat, warmup)
    if dgl is None:
        return ours, composed, None, None

    native, graph = measure_dgl(dgl, row, col, num_rows, repeat, warmup)
    # The second call on a graph that already holds CSR measures the cache.
    graph.adj_tensors("csr")
    cached = bench(lambda: graph.adj_tensors("csr"), repeat, 0)
    return ours, composed, native, cached


def log_timings(num_rows, num_edges, timings):
    """One row of the timing table; missing DGL baselines print as ``-``."""
    ours, composed, native, cached = timings
    native_text = "-" if native is None else f"{native:.3f}"
    cached_text = "-" if cached is None else f"{cached:.3f}"
    _LOGGER.info("%9d %9d %10.3f %10.3f %11s %11s", num_rows, num_edges, ours,
                 composed, native_text, cached_text)


def csr_with_flag(dgl, row, col, num_rows, flag):
    """Fetch the CSR of a temporary graph with the interception forced on/off."""
    previous = os.environ.get("DGL_ASCEND_OPSGNN")
    os.environ["DGL_ASCEND_OPSGNN"] = flag
    try:
        graph = dgl.graph((row, col), num_nodes=num_rows, device="npu")
        return graph.adj_tensors("csr")
    finally:
        if previous is None:
            os.environ.pop("DGL_ASCEND_OPSGNN", None)
        else:
            os.environ["DGL_ASCEND_OPSGNN"] = previous


def check_agreement(dgl, num_rows, num_edges):
    """Compare the hooked and native results on the largest default case."""
    generator = torch.Generator().manual_seed(1)
    row = torch.randint(0, num_rows, (num_edges,), generator=generator).npu()
    col = torch.randint(0, num_rows, (num_edges,), generator=generator).npu()
    native = csr_with_flag(dgl, row, col, num_rows, "0")
    hooked = csr_with_flag(dgl, row, col, num_rows, "1")
    agree = all(torch.equal(a.cpu(), b.cpu()) for a, b in zip(native, hooked))
    _LOGGER.info("hooked vs native agreement on %d/%d: %s", num_rows, num_edges,
                 agree)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--large", action="store_true",
                        help="include the 1M-row / 5M-edge case")
    return parser.parse_args()


def main():
    args = parse_args()
    torch.npu.set_device(int(os.getenv("NPU_DEVICE_ID", "0")))
    import ops_gnn

    try:
        import dgl
    except ImportError:
        dgl = None

    sizes = DEFAULT_SIZES + (LARGE_SIZES if args.large else [])
    _LOGGER.info("device %s", torch.npu.get_device_name())
    header = (f"{'rows':>9} {'edges':>9} {'ops-gnn':>10} {'torch':>10} "
              f"{'dgl native':>11} {'dgl cached':>11}")
    _LOGGER.info("%s", header)
    _LOGGER.info("%s", "-" * len(header))

    for num_rows, num_edges in sizes:
        timings = measure_size(ops_gnn, dgl, num_rows, num_edges, args.repeat,
                               args.warmup)
        log_timings(num_rows, num_edges, timings)

    if dgl is not None:
        check_agreement(dgl, *sizes[-1])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()

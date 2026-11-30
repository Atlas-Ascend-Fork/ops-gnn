# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Benchmark ``edge_softmax`` for the arch22 build (A2/A3, dav-2201).

The COO baseline expands the CSR pointer into one row index per edge with
``ptr2ind`` and reduces the ``scatter_softmax`` groups; both cached and rebuilt
indices are measured. A shuffled DGL graph additionally supplies a non-sequential
CSC ``data`` permutation. Its native forward is compared with the direct
ops-gnn kernel and the ``edge_ids`` gather/kernel/scatter path on identical
inputs. The existing forward+backward COO comparison is retained.
"""

import argparse
import logging
import os

import torch

_DTYPES = {
    "float16": torch.float16,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


def _arguments():
    parser = argparse.ArgumentParser(
        description="Benchmark edge_softmax on Ascend NPU.")
    parser.add_argument("--nodes", type=int, default=1 << 14)
    parser.add_argument("--degree", type=int, default=64)
    parser.add_argument("--features", type=int, default=128)
    parser.add_argument("--dtype", choices=tuple(_DTYPES), default="float32")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--skip-dgl", action="store_true",
                        help="Do not import or benchmark the DGL native path.")
    return parser.parse_args()


def _timed(step, warmup, iters):
    """Milliseconds per call of ``step``, measured with NPU events."""
    for _ in range(warmup):
        step()
    torch.npu.synchronize()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        step()
    end.record()
    torch.npu.synchronize()
    return start.elapsed_time(end) / iters


def _ratio(operator, composed):
    return composed / operator if operator > 0.0 else float("nan")


def _expanded(ops_gnn, indptr, rows):
    """Row index of every edge, as ``ptr2ind`` reports it (int64 pointer)."""
    return ops_gnn.ptr2ind(indptr.to(torch.int64), rows)


def _make_dgl_graph(dgl, device, nodes, degree, edges):
    """Build one shuffled COO graph and return its CSC pointer and edge IDs."""
    generator = torch.Generator().manual_seed(42)
    order = torch.randperm(edges, generator=generator)
    source = torch.arange(edges, dtype=torch.int64).remainder(nodes)
    destination = torch.arange(
        nodes, dtype=torch.int64).repeat_interleave(degree)
    graph = dgl.graph((source[order], destination[order]),
                      num_nodes=nodes, idtype=torch.int32)
    graph = graph.formats(["csc", "csr"])
    graph.create_formats_()
    graph = graph.to(device)
    indptr, _, edge_ids = graph.adj_tensors("csc")
    return graph, indptr, edge_ids


def _validate_dgl(ops_gnn, dgl, graph, src, indptr, edge_ids, dtype):
    """Check native parity and repeated-call stability before timing."""
    actual = ops_gnn.edge_softmax(src, indptr, edge_ids)
    expected = dgl.ops.edge_softmax(graph, src)
    tolerances = {
        torch.float16: {"rtol": 2e-2, "atol": 2e-2},
        torch.float32: {"rtol": 1e-5, "atol": 1e-5},
    }
    tolerance = tolerances.get(dtype)
    if tolerance is None:
        raise ValueError(f"no DGL differential tolerance for {dtype}")
    actual_cpu = actual.cpu()
    torch.testing.assert_close(
        actual_cpu, expected.cpu(), equal_nan=True, **tolerance)
    repeat_diff = 0.0
    for _ in range(2):
        repeated = ops_gnn.edge_softmax(src, indptr, edge_ids).cpu()
        torch.testing.assert_close(
            repeated, actual_cpu, equal_nan=True, **tolerance)
        repeat_diff = max(
            repeat_diff, (repeated.float() - actual_cpu.float()).abs().max().item())
    diff = (actual_cpu.float() - expected.cpu().float()).abs().max().item()
    logging.info(
        "DGL native differential: max_abs_diff=%.6e; repeat diff=%.6e",
        diff, repeat_diff)


def _measure(ops_gnn, graph, args, dgl_module=None, dgl_graph=None):
    """Time direct, COO, remapped and DGL-native forward paths."""
    src, indptr, index, grad, nodes, edge_ids = graph
    # Gradients accumulate into the leaf otherwise, so every step goes through
    # `torch.autograd.grad`, which frees the graph after each call.
    op_src = src.clone().requires_grad_(True)
    coo_src = src.clone().requires_grad_(True)
    rebuild_src = src.clone().requires_grad_(True)

    def op_forward():
        return ops_gnn.edge_softmax(src, indptr)

    def coo_forward():
        return ops_gnn.scatter_softmax(src, index, dim_size=nodes)

    def rebuild_forward():
        return ops_gnn.scatter_softmax(
            src, _expanded(ops_gnn, indptr, src.size(0)), dim_size=nodes)

    def remap_forward():
        return ops_gnn.edge_softmax(src, indptr, edge_ids)

    def op_step():
        out = ops_gnn.edge_softmax(op_src, indptr)
        return torch.autograd.grad(out, op_src, grad)

    def coo_step():
        out = ops_gnn.scatter_softmax(coo_src, index, dim_size=nodes)
        return torch.autograd.grad(out, coo_src, grad)

    def rebuild_step():
        out = ops_gnn.scatter_softmax(
            rebuild_src, _expanded(ops_gnn, indptr, src.size(0)),
            dim_size=nodes)
        return torch.autograd.grad(out, rebuild_src, grad)

    forward = [op_forward, coo_forward, rebuild_forward, remap_forward]
    if dgl_graph is not None:
        forward.append(lambda: dgl_module.ops.edge_softmax(dgl_graph, src))
    step = [op_step, coo_step, rebuild_step]
    return {
        "forward": [_timed(f, args.warmup, args.iters) for f in forward],
        "step": [_timed(s, args.warmup, args.iters) for s in step],
    }


def _report(args, edges, result):
    logging.info(
        "edge_softmax nodes=%d degree=%d edges=%d features=%d dtype=%s",
        args.nodes, args.degree, edges, args.features, args.dtype)
    operator, cached, rebuilt, remapped = result["forward"][:4]
    logging.info(
        "forward: operator %.3f ms | cached composition %.3f ms (%.2fx) | "
        "rebuilding composition %.3f ms (%.2fx)",
        operator, cached, _ratio(operator, cached), rebuilt,
        _ratio(operator, rebuilt))
    logging.info("forward with edge_ids remap: %.3f ms", remapped)
    if len(result["forward"]) == 5:
        native = result["forward"][4]
        logging.info(
            "DGL native forward: %.3f ms | remapped ops-gnn speedup %.2fx",
            native, _ratio(remapped, native))
    operator, cached, rebuilt = result["step"]
    logging.info(
        "forward+backward: operator %.3f ms | cached composition %.3f ms "
        "(%.2fx) | rebuilding composition %.3f ms (%.2fx)",
        operator, cached, _ratio(operator, cached), rebuilt,
        _ratio(operator, rebuilt))


def main():
    args = _arguments()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    import torch_npu  # noqa: F401  # Register the NPU device.
    import ops_gnn

    device = f"npu:{int(os.getenv('NPU_DEVICE_ID', '0'))}"
    torch.npu.set_device(device)
    dtype = _DTYPES[args.dtype]

    edges = args.nodes * args.degree
    src = torch.randn(edges, args.features, dtype=dtype).to(device)
    grad = torch.randn(edges, args.features, dtype=dtype).to(device)

    dgl = None
    if not args.skip_dgl and dtype != torch.bfloat16:
        try:
            import dgl
        except ImportError as error:
            logging.warning("DGL native comparison unavailable: %s", error)
    elif dtype == torch.bfloat16:
        logging.info("DGL native comparison skipped: DGL supports fp16/fp32")

    dgl_graph = None
    if dgl is not None:
        dgl_graph, indptr, edge_ids = _make_dgl_graph(
            dgl, device, args.nodes, args.degree, edges)
        _validate_dgl(
            ops_gnn, dgl, dgl_graph, src, indptr, edge_ids, dtype)
    else:
        indptr = torch.arange(
            0, args.nodes + 1, dtype=torch.int32, device=device) * args.degree
        edge_ids = torch.randperm(edges, device=device)
    index = _expanded(ops_gnn, indptr, edges)

    graph = (src, indptr, index, grad, args.nodes, edge_ids)
    result = _measure(ops_gnn, graph, args, dgl, dgl_graph)
    _report(args, edges, result)


if __name__ == "__main__":
    main()

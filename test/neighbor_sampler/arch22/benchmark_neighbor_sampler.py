# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Latency benchmark for neighbor_sampler on Ascend A2/A3 (arch22)."""

import argparse
import importlib.util
import logging
import os
import time

import torch

_LOGGER = logging.getLogger(__name__)


def _load_golden():
    directory = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location(
        "_golden_neighbor_sampler_arch22", os.path.join(directory, "golden.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


make_csr = _load_golden().make_csr


def build_random_csr(num_nodes, num_edges, seed=0):
    gen = torch.Generator().manual_seed(seed)
    src = torch.randint(0, num_nodes, (num_edges,), generator=gen)
    dst = torch.randint(0, num_nodes, (num_edges,), generator=gen)
    rowptr, col = make_csr(zip(src.tolist(), dst.tolist()), num_nodes)
    return rowptr, col


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", type=int, default=2048)
    parser.add_argument("--edges", type=int, default=32768)
    parser.add_argument("--seeds", type=int, default=256)
    parser.add_argument("--fanout", default="8,8")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iter", type=int, default=20)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    import torch_npu  # noqa: F401
    torch.npu.set_device(int(os.environ.get("NPU_DEVICE_ID", "0")))
    import ops_gnn

    rowptr, col = build_random_csr(args.nodes, args.edges)
    seeds = torch.arange(args.seeds, dtype=torch.int64) % args.nodes
    ptr = torch.tensor(rowptr, dtype=torch.int64, device="npu")
    index = torch.tensor(col, dtype=torch.int64, device="npu")
    seed_tensor = seeds.to("npu")
    fanouts = [int(value) for value in args.fanout.split(",")]

    for _ in range(args.warmup):
        ops_gnn.neighbor_sampler(ptr, index, seed_tensor, fanouts, rng_seed=1)
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(args.iter):
        ops_gnn.neighbor_sampler(ptr, index, seed_tensor, fanouts, rng_seed=1)
    torch.npu.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000.0 / args.iter
    _LOGGER.info(
        "neighbor_sampler nodes=%d edges=%d seeds=%d fanout=%s: %.3f ms/call",
        args.nodes, args.edges, args.seeds, fanouts, elapsed_ms)


if __name__ == "__main__":
    main()

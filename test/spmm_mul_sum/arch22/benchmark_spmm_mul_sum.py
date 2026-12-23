# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Benchmark the fused CSR SpMM mul+sum kernel against the tensor fallback."""
import argparse
import logging
import os
import sys
import time

import torch

LOGGER = logging.getLogger(__name__)


def build_csr(rows, sources, edges, index_dtype, generator):
    destinations = torch.randint(rows, (edges,), generator=generator)
    ptr = torch.cat([
        torch.zeros(1, dtype=torch.long),
        torch.bincount(destinations, minlength=rows).cumsum(0),
    ]).to(index_dtype)
    indices = torch.randint(sources, (edges,), generator=generator).to(index_dtype)
    return ptr, indices


def measure(run, iterations):
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        run()
    torch.npu.synchronize()
    return (time.perf_counter() - start) / iterations * 1e3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=10000)
    parser.add_argument("--sources", type=int, default=10000)
    parser.add_argument("--edges", type=int, default=100000)
    parser.add_argument("--features", type=int, default=64)
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    parser.add_argument("--iterations", type=int, default=50)
    args = parser.parse_args()
    if args.iterations <= 0:
        parser.error("--iterations must be positive")
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        stream=sys.stdout)

    import torch_npu  # noqa: F401
    torch.npu.set_device(int(os.environ.get("NPU_DEVICE_ID", "0")))
    from ops_gnn import _pybind

    generator = torch.Generator().manual_seed(42)
    ptr, indices = build_csr(args.rows, args.sources, args.edges, torch.int32,
                             generator)
    dtype = getattr(torch, args.dtype)
    x = torch.rand(args.sources, args.features, generator=generator).to(dtype)
    edge = torch.rand(args.edges, args.features, generator=generator).to(dtype)
    payload_mb = ((2 * args.edges + args.rows) * args.features *
                  x.element_size() / 1e6)

    native = [ptr.npu(), indices.npu(), x.npu(), edge.npu()]
    kernel = getattr(_pybind, "spmm_mul_sum_csr", None)
    if kernel is not None:
        kernel(*native)
        kernel_ms = measure(lambda: kernel(*native), args.iterations)
        LOGGER.info("native kernel : %8.3f ms  (%8.1f GB/s effective)",
                    kernel_ms, payload_mb / kernel_ms)
    else:
        kernel_ms = None

    def tensor_fallback():
        messages = native[2].index_select(0, native[1].long()) * native[3]
        degrees = (native[0][1:] - native[0][:-1]).long()
        rows = torch.repeat_interleave(
            torch.arange(args.rows, device=messages.device), degrees)
        out = messages.new_zeros((args.rows, messages.size(1))).index_add(0, rows, messages)
        return out

    tensor_fallback()
    fallback_ms = measure(tensor_fallback, max(1, args.iterations // 10))
    LOGGER.info("tensor fallback: %8.3f ms", fallback_ms)
    if kernel_ms is not None:
        LOGGER.info("speedup: %.2fx", fallback_ms / kernel_ms)


if __name__ == "__main__":
    main()

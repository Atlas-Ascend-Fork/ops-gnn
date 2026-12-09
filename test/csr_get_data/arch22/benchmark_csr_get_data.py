# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Benchmark csr_get_data on arch22.

The reference check runs on a small case first; the large timed cases only time
the kernel after the small case matched bit for bit.

Usage:
    NPU_DEVICE_ID=0 python test/csr_get_data/arch22/benchmark_csr_get_data.py
"""

import logging
import os
import runpy
import time
from pathlib import Path

import torch

from ops_gnn import csr_get_data

_GOLDEN = runpy.run_path(Path(__file__).with_name("golden.py"))
reference = _GOLDEN["csr_get_data_reference"]

LOGGER = logging.getLogger("csr_get_data_benchmark")
DEVICE = torch.device(f"npu:{int(os.environ.get('NPU_DEVICE_ID', '0'))}")
WARMUP = 5
ITERS = 20


def _timeit(fn, *args, **kwargs):
    for _ in range(WARMUP):
        fn(*args, **kwargs)
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(ITERS):
        fn(*args, **kwargs)
    torch.npu.synchronize()
    return (time.perf_counter() - start) / ITERS


def _matrix(num_rows, avg_degree, seed=1, num_cols=1 << 20):
    generator = torch.Generator().manual_seed(seed)
    degrees = torch.randint(0, 2 * avg_degree + 1, (num_rows,), generator=generator,
                            dtype=torch.int64)
    indptr = torch.cat([torch.zeros(1, dtype=torch.int64), degrees.cumsum(0)])
    nnz = int(indptr[-1])
    indices = torch.randint(0, num_cols, (nnz,), generator=generator, dtype=torch.int64)
    return indptr, indices


def _hit_queries(indptr, indices, count, seed=2):
    generator = torch.Generator().manual_seed(seed)
    edges = torch.randint(0, indices.numel(), (count,), generator=generator, dtype=torch.int64)
    rows = torch.searchsorted(indptr, edges, right=True) - 1
    cols = indices[edges]
    return rows, cols


def _miss_queries(num_rows, num_cols, count, seed=3):
    generator = torch.Generator().manual_seed(seed)
    rows = torch.randint(0, num_rows, (count,), generator=generator, dtype=torch.int64)
    cols = torch.randint(num_cols, 2 * num_cols, (count,), generator=generator,
                         dtype=torch.int64)
    return rows, cols


def _verify(num_rows=4096):
    indptr, indices = _matrix(num_rows, 6, seed=4, num_cols=4096)
    rows, cols = _hit_queries(indptr, indices, 4096, seed=5)
    data = torch.arange(indices.numel(), dtype=torch.int64) * 3 + 1
    got = csr_get_data(indptr.to(DEVICE), indices.to(DEVICE), rows.to(DEVICE),
                       cols.to(DEVICE), data.to(DEVICE))
    want = reference(indptr, indices, rows, cols, data)
    torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)
    LOGGER.info("csr_get_data reference check passed on %s", torch.npu.get_device_name())


def _bench(label, indptr, indices, rows, cols, data, num_cols):
    args = (indptr, indices, rows, cols)
    kwargs = {} if data is None else {"data": data}
    queries = max(rows.numel(), cols.numel())
    seconds = _timeit(csr_get_data, *args, **kwargs)
    LOGGER.info("csr_get_data %s rows=%s nnz=%s cols=%s queries=%s data=%s %.3f ms",
                label, indptr.numel() - 1, indices.numel(), num_cols, queries,
                "yes" if data is not None else "no", seconds * 1e3)


def main():
    torch.npu.set_device(DEVICE)
    _verify()
    num_rows = 1 << 20
    num_cols = 1 << 20
    indptr_cpu, indices_cpu = _matrix(num_rows, 8, num_cols=num_cols)
    rows, cols = _hit_queries(indptr_cpu, indices_cpu, num_rows)
    indptr = indptr_cpu.to(DEVICE)
    indices = indices_cpu.to(DEVICE)
    data = (torch.arange(indices.numel(), dtype=torch.int64) % 97).to(DEVICE)

    _bench("hit", indptr, indices, rows.to(DEVICE), cols.to(DEVICE), None, num_cols)
    _bench("hit+data", indptr, indices, rows.to(DEVICE), cols.to(DEVICE), data, num_cols)

    rows, cols = _miss_queries(num_rows, num_cols, num_rows)
    _bench("miss", indptr, indices, rows.to(DEVICE), cols.to(DEVICE), None, num_cols)

    rows = torch.zeros(1, dtype=torch.int64, device=DEVICE)
    cols = torch.randint(0, num_cols, (num_rows,), dtype=torch.int64).to(DEVICE)
    _bench("broadcast-row", indptr, indices, rows, cols, None, num_cols)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()

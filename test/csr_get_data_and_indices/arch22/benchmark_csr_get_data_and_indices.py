# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Benchmark csr_get_data_and_indices on arch22.

The reference check runs on a small case first; the large timed cases only time
the operator after the small case matched bit for bit. Every call reads the total
match count back from the device once, so the reported time includes that
synchronization.

Usage:
    NPU_DEVICE_ID=0 python test/csr_get_data_and_indices/arch22/benchmark_csr_get_data_and_indices.py
"""

import logging
import os
import runpy
import time
from pathlib import Path

import torch

from ops_gnn import csr_get_data_and_indices

_GOLDEN = runpy.run_path(Path(__file__).with_name("golden.py"))
reference = _GOLDEN["csr_get_data_and_indices_reference"]

LOGGER = logging.getLogger("csr_get_data_and_indices_benchmark")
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


def _verify():
    indptr, indices = _matrix(4096, 6, seed=4, num_cols=4096)
    rows = torch.arange(4096, dtype=torch.int64)
    cols = indices[torch.arange(4096, dtype=torch.int64) % indices.numel()]
    data = torch.arange(indices.numel(), dtype=torch.int64) * 3 + 1
    got = csr_get_data_and_indices(indptr.to(DEVICE), indices.to(DEVICE), rows.to(DEVICE),
                                   cols.to(DEVICE), data.to(DEVICE))
    want = reference(indptr, indices, rows, cols, data)
    for actual, expected in zip(got, want):
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    got = csr_get_data_and_indices(indptr.to(DEVICE), indices.to(DEVICE), rows.to(DEVICE),
                                   cols.to(DEVICE))
    want = reference(indptr, indices, rows, cols)
    for actual, expected in zip(got, want):
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    LOGGER.info("csr_get_data_and_indices reference check passed on %s",
                torch.npu.get_device_name())


def _bench(label, indptr, indices, rows, cols, data=None):
    kwargs = {} if data is None else {"data": data}
    seconds = _timeit(csr_get_data_and_indices, indptr, indices, rows, cols, **kwargs)
    elements = 0 if data is None else data.numel()
    LOGGER.info("csr_get_data_and_indices %s rows=%s nnz=%s queries=%s data_elems=%s %.3f ms",
                label, indptr.numel() - 1, indices.numel(), rows.numel(), elements,
                seconds * 1e3)


def main():
    torch.npu.set_device(DEVICE)
    _verify()
    num_rows = 1 << 20
    num_cols = 1 << 20
    indptr_cpu, indices_cpu = _matrix(num_rows, 8, num_cols=num_cols)
    indptr = indptr_cpu.to(DEVICE)
    indices = indices_cpu.to(DEVICE)
    rows = torch.arange(num_rows, dtype=torch.int64, device=DEVICE)

    data64 = (torch.arange(indices.numel(), dtype=torch.int64) % 97).to(DEVICE)
    data32 = (torch.arange(indices.numel(), dtype=torch.float32) % 97).to(DEVICE)

    # One query per row, aimed at the first stored column of that row, so every
    # query that owns an entry produces at least one match.
    first = indptr_cpu[:-1].clamp(max=max(indices_cpu.numel() - 1, 0))
    aimed = indices_cpu[first].to(DEVICE) if indices_cpu.numel() > 0 else rows
    _bench("all-rows", indptr, indices, rows, aimed, data64)
    _bench("all-rows-f32", indptr, indices, rows, aimed, data32)
    _bench("all-rows-ids", indptr, indices, rows, aimed)

    # A column that no row stores keeps the operator on the count and scan path
    # without producing output.
    missing = torch.full((num_rows,), num_cols + 7, dtype=torch.int64, device=DEVICE)
    _bench("no-match", indptr, indices, rows, missing, data64)

    subset = torch.randint(0, num_rows, (num_rows // 4,), dtype=torch.int64).to(DEVICE)
    subset_cols = indices[torch.randint(0, indices.numel(), (num_rows // 4,),
                                       dtype=torch.int64).to(DEVICE)]
    _bench("subset-rows", indptr, indices, subset, subset_cols, data64)

    # Every query targets the same row, so one row's match list is emitted many
    # times and the output is much longer than the matrix.
    repeated_rows = torch.zeros(4096, dtype=torch.int64, device=DEVICE)
    repeated_cols = torch.full((4096,), int(indices[0]) if indices.numel() > 0 else 0,
                               dtype=torch.int64, device=DEVICE)
    _bench("repeated-row", indptr, indices, repeated_rows, repeated_cols, data64)

    # One row that stores the whole edge list and one query over it: the match
    # list crosses many staging flushes.
    long_row = torch.tensor([0, indices.numel()], dtype=torch.int64, device=DEVICE)
    long_indices = torch.zeros(indices.numel(), dtype=torch.int64, device=DEVICE)
    single_row = torch.zeros(1, dtype=torch.int64, device=DEVICE)
    single_col = torch.zeros(1, dtype=torch.int64, device=DEVICE)
    _bench("one-long-row", long_row, long_indices, single_row, single_col, data64)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()

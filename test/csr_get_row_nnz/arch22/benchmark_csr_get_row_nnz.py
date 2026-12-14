# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Benchmark csr_get_row_nnz on arch22.

A small case is checked against the golden reference before the large cases are
timed, so a wrong result cannot produce a plausible-looking timing table.

Usage:
    NPU_DEVICE_ID=0 python test/csr_get_row_nnz/arch22/benchmark_csr_get_row_nnz.py
"""

import logging
import os
import runpy
import time
from pathlib import Path

import torch

from ops_gnn import csr_get_row_nnz

_GOLDEN = runpy.run_path(Path(__file__).with_name("golden.py"))
reference = _GOLDEN["csr_get_row_nnz_reference"]

LOGGER = logging.getLogger("csr_get_row_nnz_benchmark")
DEVICE = torch.device(f"npu:{int(os.environ.get('NPU_DEVICE_ID', '0'))}")
WARMUP = 5
ITERS = 20


def _timeit(fn, *args):
    for _ in range(WARMUP):
        fn(*args)
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(ITERS):
        fn(*args)
    torch.npu.synchronize()
    return (time.perf_counter() - start) / ITERS


def _indptr(num_rows, seed=1, dtype=torch.int64):
    generator = torch.Generator().manual_seed(seed)
    degrees = torch.randint(0, 7, (num_rows,), generator=generator, dtype=torch.int64)
    return torch.cat([torch.zeros(1, dtype=torch.int64), degrees.cumsum(0)]).to(dtype)


def _verify():
    indptr = _indptr(4096, seed=4)
    ids = torch.randint(0, 8192, (4096 + 37,), generator=torch.Generator().manual_seed(5),
                        dtype=torch.int64)
    got = csr_get_row_nnz(indptr.to(DEVICE), ids.to(DEVICE))
    want = reference(indptr, ids)
    torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)
    LOGGER.info("csr_get_row_nnz reference check passed on %s",
                torch.npu.get_device_name())


def _bench(label, indptr, ids):
    seconds = _timeit(csr_get_row_nnz, indptr, ids)
    LOGGER.info("csr_get_row_nnz %s rows=%s queries=%s %.3f ms",
                label, indptr.numel() - 1, ids.numel(), seconds * 1e3)


def main():
    torch.npu.set_device(DEVICE)
    _verify()

    num_rows = 1 << 20
    indptr = _indptr(num_rows, seed=1).to(DEVICE)
    all_ids = torch.arange(num_rows, dtype=torch.int64, device=DEVICE)
    _bench("all-rows", indptr, all_ids)

    generator = torch.Generator().manual_seed(2)
    subset = torch.randint(0, num_rows, (num_rows // 4,), generator=generator,
                           dtype=torch.int64).to(DEVICE)
    _bench("subset-rows", indptr, subset)

    repeated = torch.zeros(num_rows, dtype=torch.int64, device=DEVICE)
    _bench("repeated-row", indptr, repeated)

    outside = torch.full((num_rows,), num_rows + 7, dtype=torch.int64, device=DEVICE)
    _bench("out-of-range", indptr, outside)

    int32_indptr = _indptr(num_rows, seed=3, dtype=torch.int32).to(DEVICE)
    int32_ids = torch.arange(num_rows, dtype=torch.int32, device=DEVICE)
    _bench("all-rows-int32", int32_indptr, int32_ids)

    small_indptr = _indptr(1 << 16, seed=6).to(DEVICE)
    small_ids = torch.arange(1 << 16, dtype=torch.int64, device=DEVICE)
    _bench("small", small_indptr, small_ids)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()

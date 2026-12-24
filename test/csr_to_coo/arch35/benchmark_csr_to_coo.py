# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Benchmark ``csr_to_coo`` on the arch35 build (950, dav-3510).

    NPU_DEVICE_ID=0 python test/csr_to_coo/arch35/benchmark_csr_to_coo.py
"""

import logging
import os
import runpy
import time
from pathlib import Path

import torch

from ops_gnn import csr_to_coo

_GOLDEN = runpy.run_path(Path(__file__).with_name("golden.py"))
reference = _GOLDEN["csr_to_coo_reference"]

LOGGER = logging.getLogger("csr_to_coo_benchmark")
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
    degrees = torch.randint(0, 2 * avg_degree + 1, (num_rows,),
                           generator=generator, dtype=torch.int64)
    indptr = torch.cat([torch.zeros(1, dtype=torch.int64), degrees.cumsum(0)])
    nnz = int(indptr[-1])
    indices = torch.randint(0, num_cols, (nnz,), generator=generator,
                            dtype=torch.int64)
    return indptr, indices


def _check_outputs(got, want):
    for name, value, expected in zip(("row", "col", "data"), got, want):
        if expected is None:
            if value is not None:
                raise AssertionError(f"{name}: expected None")
        elif value is None or not torch.equal(value.cpu(), expected):
            raise AssertionError(f"{name}: reference check failed")


def _verify():
    indptr = torch.tensor([0, 2, 3, 6], dtype=torch.int64)
    indices = torch.tensor([4, 1, 0, 3, 2, 2], dtype=torch.int64)
    order = torch.tensor([3, 0, 5, 1, 4, 2], dtype=torch.int64)
    for data_as_order, data in ((False, None), (False, order), (True, order)):
        got = csr_to_coo(indptr.to(DEVICE), indices.to(DEVICE),
                         None if data is None else data.to(DEVICE), data_as_order)
        want = reference(indptr, indices, data, data_as_order)
        _check_outputs(got, want)
    LOGGER.info("csr_to_coo reference check passed on %s", torch.npu.get_device_name())


def _bench(label, indptr, indices, data, data_as_order):
    args = (indptr, indices, data, data_as_order)
    seconds = _timeit(csr_to_coo, *args)
    LOGGER.info("csr_to_coo %s rows=%s nnz=%s data_as_order=%s %.3f ms",
                label, indptr.numel() - 1, indices.numel(),
                "yes" if data_as_order else "no", seconds * 1e3)


def main():
    torch.npu.set_device(DEVICE)
    _verify()
    num_rows = 1 << 20
    indptr_cpu, indices_cpu = _matrix(num_rows, 8)
    nnz = indices_cpu.numel()
    generator = torch.Generator().manual_seed(7)
    order_cpu = torch.randperm(nnz, generator=generator, dtype=torch.int64)
    indptr = indptr_cpu.to(DEVICE)
    indices = indices_cpu.to(DEVICE)
    order = order_cpu.to(DEVICE)
    _bench("plain", indptr, indices, None, False)
    _bench("plain+data", indptr, indices, order, False)
    _bench("data-as-order", indptr, indices, order, True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()

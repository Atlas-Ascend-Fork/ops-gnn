# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Cases and helpers shared by the CSR point-query tests.

``csr_get_data`` and ``csr_get_data_and_indices`` query the same CSR layout, so
the random matrix builder, the exact comparison and the malformed-boundary cases
live here and both suites load this module with ``runpy``.
"""

import os

import pytest
import torch

# Boundary arrays that must be rejected by both operators: a first boundary that
# is not zero, a last boundary past the stored entries, and a decreasing pair.
BAD_CSR_CASES = [
    ([1, 3], [0, 1]),
    ([0, 5], [0, 1, 2]),
    ([0, 3, 2, 5], [0, 1, 2, 3, 4]),
]


def device() -> torch.device:
    return torch.device(f"npu:{int(os.environ.get('NPU_DEVICE_ID', '0'))}")


def matrix(num_rows, seed, dtype=torch.int64, num_cols=17, max_degree=8):
    generator = torch.Generator().manual_seed(seed)
    degrees = torch.randint(0, max_degree + 1, (num_rows,), generator=generator,
                            dtype=torch.int64)
    indptr = torch.cat([torch.zeros(1, dtype=torch.int64), degrees.cumsum(0)])
    nnz = int(indptr[-1])
    indices = torch.randint(0, num_cols, (nnz,), generator=generator, dtype=torch.int64)
    return indptr.to(dtype), indices.to(dtype)


def check(got, want):
    if tuple(got.shape) != tuple(want.shape):
        raise AssertionError(f"shape {tuple(got.shape)} != {tuple(want.shape)}")
    if got.dtype != want.dtype:
        raise AssertionError(f"dtype {got.dtype} != {want.dtype}")
    torch.testing.assert_close(got.detach().cpu(), want, rtol=0, atol=0, equal_nan=True)


def check_pair(got, want):
    check(got[0], want[0])
    check(got[1], want[1])


def check_bad_csr(op, indptr, indices):
    dev = device()
    bounds = torch.tensor(indptr, dtype=torch.int64, device=dev)
    columns = torch.tensor(indices, dtype=torch.int64, device=dev)
    rows = torch.tensor([0], dtype=torch.int64, device=dev)
    cols = torch.tensor([0], dtype=torch.int64, device=dev)
    with pytest.raises(RuntimeError, match="indptr must"):
        op(bounds, columns, rows, cols)

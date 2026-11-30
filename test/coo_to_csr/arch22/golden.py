# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU golden of ``coo_to_csr`` for the arch22 build (A2/A3, dav-2201).

The reference is a stable sort on the row ids plus a row histogram, so it shares
no code with the device counting sort and does not import ``ops_gnn``.
"""

import torch


def coo_to_csr_reference(row, col, num_rows, data=None):
    """Return ``(indptr, indices, data)`` of the CSR form of a COO edge list.

    ``row``/``col``/``data`` are sequences or CPU tensors. Edges that share a row
    keep their input order; without ``data`` the output data is the global edge
    id of every entry (i.e. the permutation itself).
    """
    row = torch.as_tensor(row, dtype=torch.int64)
    col = torch.as_tensor(col, dtype=torch.int64)
    if row.numel() == 0:
        order = torch.zeros(0, dtype=torch.int64)
        counts = torch.zeros(num_rows, dtype=torch.int64)
    else:
        order = torch.argsort(row, stable=True)
        counts = torch.bincount(row, minlength=num_rows)
    indptr = torch.cat([torch.zeros(1, dtype=torch.int64), counts.cumsum(0)])
    out_data = order if data is None else torch.as_tensor(data, dtype=torch.int64)[order]
    return indptr, col[order], out_data


def random_coo(num_rows, num_cols, nnz, seed, dtype=torch.int64):
    """Random COO edge list with ``nnz`` edges over ``num_rows`` rows."""
    generator = torch.Generator().manual_seed(seed)
    row = torch.randint(0, num_rows, (nnz,), generator=generator).to(dtype)
    col = torch.randint(0, num_cols, (nnz,), generator=generator).to(dtype)
    return row, col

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
    dtype = row.dtype if isinstance(row, torch.Tensor) else torch.int64
    row = torch.as_tensor(row, dtype=dtype)
    col = torch.as_tensor(col, dtype=dtype)
    order = torch.argsort(row, stable=True)
    counts = torch.bincount(row, minlength=num_rows)
    indptr = torch.cat([row.new_zeros(1), counts.cumsum(0, dtype=dtype)])
    out_data = order.to(dtype) if data is None else torch.as_tensor(data, dtype=dtype)[order]
    return indptr, col[order], out_data


def random_coo(num_rows, num_cols, nnz, seed, dtype=torch.int64):
    """Random COO edge list with ``nnz`` edges over ``num_rows`` rows."""
    generator = torch.Generator().manual_seed(seed)
    row = torch.randint(0, num_rows, (nnz,), generator=generator).to(dtype)
    col = torch.randint(0, num_cols, (nnz,), generator=generator).to(dtype)
    return row, col

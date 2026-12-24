# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Pure PyTorch CPU reference for ``csr_to_coo``."""

import torch


def _rows_from_csr(indptr, indices):
    degrees = indptr[1:] - indptr[:-1]
    return torch.repeat_interleave(
        torch.arange(indptr.numel() - 1, dtype=indices.dtype), degrees,
        output_size=indices.numel())


def csr_to_coo_reference(indptr, indices, data=None, data_as_order=False):
    """Expand a CSR matrix the way DGL's ``CSRToCOO`` does on the host."""
    bounds = indptr.detach().cpu()
    columns = indices.detach().cpu()
    if bounds.numel() < 1:
        raise ValueError("indptr must hold at least one boundary")
    rows = _rows_from_csr(bounds, columns)
    if not data_as_order or data is None:
        values = None if data is None else data.detach().cpu()
        return rows, columns, values

    order = data.detach().cpu().tolist()
    nnz = columns.numel()
    if len(order) != nnz:
        raise ValueError("data must hold one value per stored entry")
    row_out = torch.full((nnz,), -1, dtype=columns.dtype)
    col_out = torch.empty(nnz, dtype=columns.dtype)
    row_list = rows.tolist()
    col_list = columns.tolist()
    for edge, dest in enumerate(order):
        if dest < 0 or dest >= nnz:
            raise ValueError("data is not a permutation of [0, nnz)")
        if int(row_out[dest]) != -1:
            raise ValueError("data is not a permutation of [0, nnz)")
        row_out[dest] = row_list[edge]
        col_out[dest] = col_list[edge]
    if row_out.eq(-1).any():
        raise ValueError("data is not a permutation of [0, nnz)")
    return row_out, col_out, None

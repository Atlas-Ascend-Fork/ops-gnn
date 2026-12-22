# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Independent CPU references for the A2/A3 torch_sparse SpMM frontend."""

import torch


def csr_spmm_reference(indptr, col, value, mat, reduce="sum"):
    """Return the float64 SpMM result for a CSR structure and dense matrix."""
    rows, features = indptr.numel() - 1, mat.size(-1)
    result = torch.zeros((rows, features), dtype=torch.float64)
    for row in range(rows):
        begin, end = int(indptr[row]), int(indptr[row + 1])
        if begin == end:
            continue
        message = mat.double()[col[begin:end].long()]
        if value is not None:
            weight = value.double()[begin:end]
            if weight.dim() == 1:
                weight = weight.unsqueeze(-1)
            message = message * weight
        if reduce in ("sum", "add"):
            result[row] = message.sum(dim=0)
        elif reduce == "mean":
            result[row] = message.mean(dim=0)
        else:
            raise ValueError(f"unsupported reduction: {reduce}")
    return result


def coo_spmm_reference(row, col, value, mat, m, reduce="sum"):
    """Return the float64 SpMM result for unsorted COO indices."""
    row = row.long()
    col = col.long()
    indptr = torch.zeros(m + 1, dtype=torch.int64)
    indptr[1:] = torch.bincount(row, minlength=m).cumsum(0)
    order = torch.argsort(row, stable=True)
    ordered_col = col[order]
    ordered_value = None if value is None else value[order]
    return csr_spmm_reference(indptr, ordered_col, ordered_value, mat, reduce)

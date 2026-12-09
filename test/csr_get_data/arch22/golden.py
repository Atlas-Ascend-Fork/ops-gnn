# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Pure PyTorch CPU reference for ``csr_get_data``."""

import torch


def _lookup_row(bounds, columns, row, col, values, fill_value):
    """First entry of one CSR row whose column equals ``col``."""
    if not 0 <= row < len(bounds) - 1:
        return fill_value
    for entry in range(bounds[row], bounds[row + 1]):
        if columns[entry] == col:
            return values[entry] if values is not None else entry
    return fill_value


def _to_output(values, dtype):
    """Build the expected tensor; uint64 needs the wrap-around spelled out."""
    if dtype != torch.uint64:
        return torch.tensor(values, dtype=dtype)
    signed = []
    for value in values:
        masked = value & ((1 << 64) - 1)
        signed.append(masked - (1 << 64) if masked >= (1 << 63) else masked)
    return torch.tensor(signed, dtype=torch.int64).view(torch.uint64)


def csr_get_data_reference(indptr, indices, rows, cols, data=None, fill_value=-1):
    bounds = indptr.detach().cpu().tolist()
    columns = indices.detach().cpu().tolist()
    row_ids = rows.detach().cpu().tolist()
    col_ids = cols.detach().cpu().tolist()
    values = data.detach().cpu().tolist() if data is not None else None

    if len(row_ids) == 0 or len(col_ids) == 0:
        count = 0
    else:
        count = max(len(row_ids), len(col_ids))
    row_stride = 0 if len(row_ids) == 1 and len(col_ids) != 1 else 1
    col_stride = 0 if len(col_ids) == 1 and len(row_ids) != 1 else 1

    result = []
    for query in range(count):
        row = row_ids[query * row_stride]
        col = col_ids[query * col_stride]
        result.append(_lookup_row(bounds, columns, row, col, values, fill_value))

    dtype = data.dtype if data is not None else indices.dtype
    return _to_output(result, dtype)

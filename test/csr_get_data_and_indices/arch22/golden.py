# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Pure PyTorch CPU reference for ``csr_get_data_and_indices``."""

import torch


def _to_output(values, dtype):
    """Build the expected tensor; uint64 needs the wrap-around spelled out."""
    if dtype == torch.uint64:
        signed = []
        for value in values:
            masked = value & ((1 << 64) - 1)
            signed.append(masked - (1 << 64) if masked >= (1 << 63) else masked)
        return torch.tensor(signed, dtype=torch.int64).view(torch.uint64)
    if dtype.is_floating_point:
        return torch.tensor(values, dtype=dtype)
    return torch.tensor(values, dtype=torch.int64).to(dtype)


def _broadcast_rows_cols(rows, cols):
    """Repeat the broadcast side so the two query lists have one length."""
    if len(rows) == len(cols) or len(rows) == 0 or len(cols) == 0:
        return rows, cols
    if len(rows) == 1:
        return rows * len(cols), cols
    if len(cols) == 1:
        return rows, cols * len(rows)
    return rows, cols


def csr_get_data_and_indices_reference(indptr, indices, rows, cols, data=None):
    """Every matching entry of every query, as ``(edge_ids, values)``."""
    bounds = indptr.detach().cpu().tolist()
    row_ids = rows.detach().cpu().tolist()
    col_ids = cols.detach().cpu().tolist()
    columns = indices.detach().cpu().tolist()
    values = data.detach().cpu().tolist() if data is not None else None
    num_rows = len(bounds) - 1
    row_ids, col_ids = _broadcast_rows_cols(row_ids, col_ids)

    edge_out = []
    value_out = []
    for row, col in zip(row_ids, col_ids):
        if not 0 <= row < num_rows:
            continue
        for entry in range(bounds[row], bounds[row + 1]):
            if columns[entry] != col:
                continue
            edge_out.append(entry)
            value_out.append(values[entry] if values is not None else entry)

    value_dtype = data.dtype if data is not None else indices.dtype
    return (_to_output(edge_out, indices.dtype), _to_output(value_out, value_dtype))

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Pure PyTorch CPU reference for ``csr_get_row_data``."""

import torch


def _to_output(values, dtype):
    """Build the expected tensor; uint64 needs the wrap-around spelled out."""
    if dtype != torch.uint64:
        return torch.tensor(values, dtype=dtype)
    signed = []
    for value in values:
        masked = value & ((1 << 64) - 1)
        signed.append(masked - (1 << 64) if masked >= (1 << 63) else masked)
    return torch.tensor(signed, dtype=torch.int64).view(torch.uint64)


def csr_get_row_data_reference(indptr, indices, rows, data=None):
    bounds = indptr.detach().cpu().tolist()
    row_ids = rows.detach().cpu().tolist()
    values = data.detach().cpu().tolist() if data is not None else None
    num_rows = len(bounds) - 1

    result = []
    for row in row_ids:
        if not 0 <= row < num_rows:
            continue
        for entry in range(bounds[row], bounds[row + 1]):
            result.append(values[entry] if values is not None else entry)

    dtype = data.dtype if data is not None else indices.dtype
    return _to_output(result, dtype)

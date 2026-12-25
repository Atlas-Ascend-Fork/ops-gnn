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
    bounds = indptr.detach().cpu().to(torch.int64)
    row_ids = rows.detach().cpu().to(torch.int64)
    num_rows = bounds.numel() - 1
    dtype = data.dtype if data is not None else indices.dtype

    valid = (row_ids >= 0) & (row_ids < num_rows)
    valid_rows = row_ids[valid]
    if valid_rows.numel() == 0:
        return torch.empty(0, dtype=dtype)
    starts = bounds[valid_rows]
    lengths = bounds[valid_rows + 1] - starts
    total = int(lengths.sum().item())
    if total == 0:
        return torch.empty(0, dtype=dtype)
    offsets = lengths.cumsum(0) - lengths
    edge_ids = (
        torch.repeat_interleave(starts, lengths, output_size=total)
        + torch.arange(total, dtype=torch.int64)
        - torch.repeat_interleave(offsets, lengths, output_size=total)
    )
    if data is not None:
        d = data.detach().cpu()
        signed_view = {
            torch.uint16: torch.int16,
            torch.uint32: torch.int32,
            torch.uint64: torch.int64,
        }.get(d.dtype)
        if signed_view is not None:
            return d.view(signed_view).index_select(0, edge_ids).view(d.dtype)
        return d.index_select(0, edge_ids)
    return edge_ids.to(dtype)

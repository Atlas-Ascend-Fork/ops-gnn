# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Pure PyTorch CPU reference for CSR row slicing."""

import itertools

import torch


def _edge_ids(start: int, stop: int, dtype: torch.dtype) -> torch.Tensor:
    return torch.arange(start, stop, dtype=dtype)


def csr_slice_rows_range_reference(indptr, indices, start, end, data=None):
    bounds = indptr.detach().to("cpu")
    columns = indices.detach().cpu()
    base = int(bounds[start])
    stop = int(bounds[end])
    out_indptr = bounds[start:end + 1] - base
    out_indices = columns[base:stop]
    if data is not None:
        out_data = data.detach().cpu()[base:stop]
    else:
        out_data = _edge_ids(base, stop, indices.dtype)
    return out_indptr, out_indices, out_data


def csr_slice_rows_list_reference(indptr, indices, rows, data=None):
    bounds = indptr.detach().to("cpu")
    columns = indices.detach().cpu()
    values = data.detach().cpu() if data is not None else None
    num_rows = bounds.numel() - 1
    lengths = []
    out_indices = []
    out_data = []
    for row in rows.detach().cpu().tolist():
        start, stop = 0, 0
        if 0 <= row < num_rows:
            start, stop = int(bounds[row]), int(bounds[row + 1])
        lengths.append(stop - start)
        out_indices.append(columns[start:stop])
        out_data.append(values[start:stop] if values is not None
                        else _edge_ids(start, stop, indices.dtype))
    prefix = [0] + list(itertools.accumulate(lengths))
    out_indptr = torch.tensor(prefix, dtype=indptr.dtype)
    out_indices = torch.cat(out_indices) if out_indices else torch.empty(0, dtype=indices.dtype)
    out_data = torch.cat(out_data) if out_data else torch.empty(0, dtype=indices.dtype)
    return out_indptr, out_indices, out_data

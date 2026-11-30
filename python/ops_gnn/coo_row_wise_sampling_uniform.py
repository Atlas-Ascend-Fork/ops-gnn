# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Uniform COO row-wise sampling assembled on top of the CSR sampler (DGL COORowWiseSamplingUniform)."""
__all__ = ["coo_row_wise_sampling_uniform"]

from typing import Optional, Tuple

import torch

from .csr_row_wise_sampling_uniform import csr_row_wise_sampling_uniform

_ID_DTYPES = (torch.int32, torch.int64)


def _check_id(name: str, value: torch.Tensor, ndim: int = 1) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"coo_row_wise_sampling_uniform: {name} must be a Tensor")
    if value.device.type != "npu":
        raise ValueError(f"coo_row_wise_sampling_uniform: {name} must be an NPU tensor")
    if value.dim() != ndim:
        raise ValueError(f"coo_row_wise_sampling_uniform: {name} must be {ndim}-D")
    if value.dtype not in _ID_DTYPES:
        raise ValueError(f"coo_row_wise_sampling_uniform: {name} dtype must be int32 or int64")


def _infer_num_rows(row: torch.Tensor, rows: torch.Tensor) -> int:
    num_rows = 0
    if row.numel() > 0:
        num_rows = max(num_rows, int(row.max().item()) + 1)
    if rows.numel() > 0:
        num_rows = max(num_rows, int(rows.max().item()) + 1)
    return num_rows


def _coo_to_csr(row: torch.Tensor, col: torch.Tensor, num_rows: int,
                data: Optional[torch.Tensor] = None):
    """Build a CSR over ``num_rows`` rows and permute user data with the COO edges."""
    if row.numel() == 0:
        ptr = torch.zeros(num_rows + 1, dtype=row.dtype, device=row.device)
        local_data = (torch.empty(0, dtype=row.dtype, device=row.device)
                      if data is None else torch.empty(0, dtype=data.dtype, device=data.device))
        return ptr, col.contiguous(), local_data
    if int(row.min().item()) < 0 or int(row.max().item()) >= num_rows:
        raise ValueError("coo_row_wise_sampling_uniform: COO row index out of range")
    # Integer argsort runs on AiCpu (slow); row ids below 2^24 are exactly
    # representable in float32, so the stable float32 sort yields the same
    # permutation on AiCore.
    key = row.to(torch.float32) if num_rows < (1 << 24) else row
    perm = torch.argsort(key, stable=True)
    sorted_row = row[perm]
    counts = torch.zeros(num_rows, dtype=torch.int64, device=row.device)
    counts.scatter_add_(0, sorted_row.long(), torch.ones_like(sorted_row, dtype=torch.int64))
    ptr = torch.cat([
        torch.zeros(1, dtype=torch.int64, device=row.device), counts.cumsum(0)
    ]).to(row.dtype)
    local_data = perm.to(row.dtype) if data is None else data[perm].contiguous()
    return ptr, col[perm].contiguous(), local_data


def coo_row_wise_sampling_uniform(
    row: torch.Tensor,
    col: torch.Tensor,
    rows: torch.Tensor,
    num_samples: int,
    replace: bool = False,
    data: Optional[torch.Tensor] = None,
    seed: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample COO neighbors uniformly by assembling a CSR slice first.

    DGL ``COORowWiseSamplingUniform`` parity. The COO graph is converted to a
    CSR (stable order by row) and each requested row is sampled with the native
    CSR uniform sampler; the returned ``data`` holds the user ``data`` value when
    supplied, otherwise the original COO edge id.

    ``num_samples == -1`` selects every edge, ``0`` returns an empty result, and
    any other value is the fanout. Without replacement the actual count is
    ``min(fanout, degree)``; with replacement a non-empty row returns ``fanout``
    edges. Out-of-range seed rows are treated as empty rows.

    Returns ``(row, col, data)`` on ``row``'s dtype and device.
    """
    _check_id("row", row)
    _check_id("col", col)
    _check_id("rows", rows)
    if row.dtype != col.dtype or row.dtype != rows.dtype:
        raise ValueError("coo_row_wise_sampling_uniform: row/col/rows dtypes must match")
    if row.device != col.device or row.device != rows.device:
        raise ValueError("coo_row_wise_sampling_uniform: inputs must share one NPU device")
    if row.numel() != col.numel():
        raise ValueError("coo_row_wise_sampling_uniform: row and col must have equal length")
    if isinstance(num_samples, bool) or not isinstance(num_samples, int):
        raise TypeError("coo_row_wise_sampling_uniform: num_samples must be an int")
    if num_samples < -1:
        raise ValueError("coo_row_wise_sampling_uniform: num_samples must be >= -1")
    if not isinstance(replace, bool):
        raise TypeError("coo_row_wise_sampling_uniform: replace must be a bool")
    if data is not None:
        _check_id("data", data)
        if data.dtype != row.dtype or data.device != row.device:
            raise ValueError("coo_row_wise_sampling_uniform: data must match row dtype and device")
        if data.numel() != row.numel():
            raise ValueError("coo_row_wise_sampling_uniform: data length must match row")

    empty = torch.empty(0, dtype=row.dtype, device=row.device)
    if row.numel() == 0 or rows.numel() == 0 or num_samples == 0:
        return empty, empty, empty

    num_rows = _infer_num_rows(row, rows)
    ptr, indices, local_data = _coo_to_csr(row, col, num_rows, data)
    out_row, out_col, out_data, _ = csr_row_wise_sampling_uniform(
        ptr, indices, rows, num_samples, replace, local_data, seed)
    return out_row, out_col, out_data

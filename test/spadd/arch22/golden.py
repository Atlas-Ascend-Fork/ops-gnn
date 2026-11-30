# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent CPU reference for ``spadd``.

The reference keeps a dictionary keyed by ``(row, column)``: the left operand is
summed first and the right operand is then accumulated with the ``alpha`` scale,
so duplicate input coordinates are merged and the pattern is the union of both
operands. A coordinate whose weights cancel keeps one entry with value zero.
The output is the row-major, column-ascending unique list the operator must
reproduce.
"""

import torch


def spadd_golden(index_a, value_a, index_b, value_b, m, n, alpha=1.0):
    """Return ``(index_c, value_c)`` for ``A + alpha * B`` as float64 on the CPU.

    Args:
        index_a, index_b (torch.Tensor): int64 ``[2, nnz]`` COO coordinates.
        value_a, value_b (torch.Tensor): 1-D weights of the same dtype.
        m, n (int): Shape of both operands and of the result.
        alpha (float): Scale factor of the right operand.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: int64 ``[2, nnzC]`` coordinates and
        float64 ``nnzC`` weights. An empty result is returned as ``[2, 0]``.
    """
    for index in (index_a, index_b):
        if index.dim() != 2 or index.size(0) != 2:
            raise ValueError(f"index must have shape [2, nnz], got {tuple(index.shape)}")
    if index_a.size(1) != value_a.numel() or index_b.size(1) != value_b.numel():
        raise ValueError("value length must match its index")
    for row, col in zip(index_a[0].tolist(), index_a[1].tolist()):
        if not 0 <= row < m or not 0 <= col < n:
            raise ValueError(f"A coordinate ({row}, {col}) is outside ({m}, {n})")
    for row, col in zip(index_b[0].tolist(), index_b[1].tolist()):
        if not 0 <= row < m or not 0 <= col < n:
            raise ValueError(f"B coordinate ({row}, {col}) is outside ({m}, {n})")

    acc = {}
    for row, col, value in zip(index_a[0].tolist(), index_a[1].tolist(),
                               value_a.double().tolist()):
        acc[(row, col)] = acc.get((row, col), 0.0) + value
    for row, col, value in zip(index_b[0].tolist(), index_b[1].tolist(),
                               value_b.double().tolist()):
        acc[(row, col)] = acc.get((row, col), 0.0) + alpha * value

    entries = sorted(acc.items())
    rows = [key[0] for key, _ in entries]
    cols = [key[1] for key, _ in entries]
    index = torch.tensor([rows, cols], dtype=torch.int64).reshape(2, len(entries))
    values = torch.tensor([value for _, value in entries], dtype=torch.float64)
    return index, values


def coalesced_rows(index, values):
    """Merge duplicate coordinates so the input satisfies ``coalesced=True``."""
    if index.size(1) == 0:
        return index, values
    merged = {}
    for row, col, value in zip(index[0].tolist(), index[1].tolist(),
                               values.double().tolist()):
        merged[(row, col)] = merged.get((row, col), 0.0) + value
    entries = sorted(merged.items())
    rows = [key[0] for key, _ in entries]
    cols = [key[1] for key, _ in entries]
    index = torch.tensor([rows, cols], dtype=torch.int64).reshape(2, len(entries))
    return index, torch.tensor([value for _, value in entries], dtype=values.dtype)

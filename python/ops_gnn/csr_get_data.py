# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Per-pair data lookup in a CSR matrix on Ascend NPU."""

from typing import Optional

from . import _pybind
from .typing import Tensor


def csr_get_data(
    indptr: Tensor,
    indices: Tensor,
    rows: Tensor,
    cols: Tensor,
    data: Optional[Tensor] = None,
    fill_value: float = -1,
) -> Tensor:
    """Return the data of each ``(row, col)`` query on the current NPU stream.

    The operator resolves one pair per output element: it scans the CSR row
    range and keeps the **first** entry whose column equals ``cols[i]``, so
    duplicate edges are well defined. ``rows`` and ``cols`` must have the same
    length, or one side may hold a single id that is broadcast.

    Parameters
    ----------
    indptr : Tensor
        1-D int32/int64 boundary array of length ``num_rows + 1``, on the NPU.
        It must start at 0, end at ``indices.numel()`` and be non-decreasing.
    indices : Tensor
        1-D int32/int64 edge columns, same dtype and device as ``indptr``.
    rows : Tensor
        1-D int32/int64 source rows, same dtype and device as ``indices``.
    cols : Tensor
        1-D int32/int64 target columns, same dtype and device as ``indices``.
    data : Tensor, optional
        1-D per-entry values with one element per stored entry. Its dtype
        selects the output dtype; when omitted the result is the global edge id
        of every hit. Any real dtype with 1, 2, 4 or 8 byte elements is accepted;
        ``data`` must not require grad.
    fill_value : float, optional
        Value written for a miss and for a row outside ``[0, num_rows)``.
        Defaults to ``-1``. For integer data the value is truncated to the
        output dtype and wraps like a C cast, so the default ``-1`` gives the
        all-ones bit pattern of unsigned dtypes.

    Returns
    -------
    Tensor
        One value per query, of length ``max(len(rows), len(cols))``. An empty
        query side yields an empty tensor.

    Notes
    -----
    A row outside ``[0, num_rows)`` is a miss and never reads ``indices``.
    Columns are not required to be sorted: the row range is scanned in storage
    order and the first equal column wins.
    """
    return _pybind.csr_get_data(indptr, indices, rows, cols, data, fill_value)

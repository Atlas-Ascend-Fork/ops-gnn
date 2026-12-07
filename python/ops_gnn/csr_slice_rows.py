# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Row slicing of a CSR matrix on Ascend NPU."""

from typing import Optional, Tuple

from . import _pybind
from .typing import Tensor


def csr_slice_rows(
    indptr: Tensor,
    indices: Tensor,
    rows: Optional[Tensor] = None,
    *,
    start: Optional[int] = None,
    end: Optional[int] = None,
    data: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Slice rows out of a CSR matrix on the current NPU stream.

    Two forms are supported:

    * ``rows``: concatenate the listed rows in the given order. Ids may repeat,
      be unsorted, or fall outside ``[0, num_rows)`` (those contribute nothing).
    * ``start`` / ``end``: a contiguous range ``[start, end)``; the boundary array
      is shifted and ``indices`` and any supplied ``data`` are sliced after
      making them contiguous.

    Parameters
    ----------
    indptr : Tensor
        1-D int32/int64 boundary array of length ``num_rows + 1``, on the NPU.
    indices : Tensor
        1-D int32/int64 edge columns, same dtype and device.
    rows : Tensor, optional
        1-D int32/int64 row ids to concatenate, same dtype and device.
    start, end : int, optional
        Contiguous row range, ``0 <= start <= end <= num_rows``.
    data : Tensor, optional
        1-D per-entry values with the index dtype. When omitted, the returned
        data is the global edge id of every entry (the same convention as
        ``coo_to_csr``).

    Returns
    -------
    (Tensor, Tensor, Tensor)
        ``(indptr, indices, data)`` of the sliced CSR; ``indptr`` has
        ``len(rows) + 1`` (or ``end - start + 1``) boundaries and ``indices`` /
        ``data`` hold one element per kept entry.

    Notes
    -----
    The row-list form runs on a single AI core: a prefix pass builds the boundary
    array, the total entry count is read back once, and a second pass fills the
    exactly sized output (a repeated row contributes its entries again). The range
    form shifts the boundaries on device. Slices share storage with contiguous
    inputs; non-contiguous inputs are copied first.
    """
    if rows is not None:
        if start is not None or end is not None:
            raise ValueError("csr_slice_rows: pass either rows or start/end, not both")
        return _pybind.csr_slice_rows(indptr, indices, rows, data)
    if start is None or end is None:
        raise ValueError("csr_slice_rows: start and end are required when rows is omitted")
    return _pybind.csr_slice_rows_range(indptr, indices, start, end, data)

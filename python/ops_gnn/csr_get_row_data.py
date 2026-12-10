# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Concatenated per-row values of a CSR matrix on Ascend NPU."""

from typing import Optional

from . import _pybind
from .typing import Tensor


def csr_get_row_data(
    indptr: Tensor,
    indices: Tensor,
    rows: Tensor,
    data: Optional[Tensor] = None,
) -> Tensor:
    """Return the stored values of the requested CSR rows, concatenated.

    Rows are appended in the order of ``rows``, so the result is the row-wise
    concatenation of the selected rows. ``rows`` may repeat ids, be unsorted, or
    fall outside ``[0, num_rows)``; an id outside the matrix contributes no
    entry.

    Parameters
    ----------
    indptr : Tensor
        1-D int32/int64 boundary array of length ``num_rows + 1``, on the NPU.
        It must start at 0, end at ``indices.numel()`` and be non-decreasing.
    indices : Tensor
        1-D int32/int64 edge columns, same dtype and device as ``indptr``.
    rows : Tensor
        1-D int32/int64 row ids, same dtype and device as ``indptr``.
    data : Tensor, optional
        1-D per-entry values with one element per stored entry. Its dtype
        selects the output dtype; when omitted the result is the global edge id
        of every selected entry, in the index dtype. Any real dtype with 1, 2, 4
        or 8 byte elements is accepted; ``data`` must not require grad.

    Returns
    -------
    Tensor
        1-D tensor whose length is the number of stored entries of the selected
        rows. An empty row list, an empty matrix or a list of out-of-range ids
        yields an empty tensor.

    Notes
    -----
    The output length depends on the row degrees, so the call reads the summed
    length back from the device once before the copy pass. The copy pass itself
    is asynchronous on the current NPU stream.
    """
    return _pybind.csr_get_row_data(indptr, indices, rows, data)

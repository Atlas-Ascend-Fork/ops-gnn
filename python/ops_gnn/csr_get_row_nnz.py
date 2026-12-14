# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Per-row entry counts of a CSR matrix on Ascend NPU."""

from . import _pybind
from .typing import Tensor


def csr_get_row_nnz(indptr: Tensor, rows: Tensor) -> Tensor:
    """Count the stored entries of each requested CSR row.

    ``indptr`` holds the ``num_rows + 1`` row boundaries of the matrix; the
    result is ``indptr[rows[i] + 1] - indptr[rows[i]]`` and ``0`` for ids outside
    ``[0, num_rows)``.

    Parameters
    ----------
    indptr : Tensor
        1-D int32 or int64 boundary array of length ``num_rows + 1``, on the NPU.
        It must start at 0 and never decrease.
    rows : Tensor
        1-D int32 or int64 row ids on the same NPU device and with the same
        dtype as ``indptr``. Ids may repeat, be unsorted, or fall outside the
        matrix.

    Returns
    -------
    Tensor
        Row counts with the dtype of ``rows`` and shape ``(len(rows),)``.

    Notes
    -----
    arch22 stages results in UB and flushes them with block copies, while arch35
    writes them from SIMT threads; the call is asynchronous on the current NPU
    stream. ``indptr`` must be a valid CSR pointer (first entry 0, never
    decreasing): the operator only subtracts two boundaries and does not
    validate the values, so a malformed pointer yields meaningless counts
    (negative on int64, wrapped on int32) without an error. A ``rows`` tensor
    with ids outside the matrix yields zeros instead of an error, which also
    covers negative ids.
    """
    return _pybind.csr_get_row_nnz(indptr, rows)

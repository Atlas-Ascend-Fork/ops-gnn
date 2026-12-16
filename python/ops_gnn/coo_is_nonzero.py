# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Public COOIsNonZero API."""

from . import _pybind
from .typing import Tensor


def coo_is_nonzero(row: Tensor, col: Tensor, rows: Tensor, cols: Tensor) -> Tensor:
    """Return 1 for each ``(row, col)`` query that exists in the COO edge list.

    Low-level equivalent of DGL ``aten::COOIsNonZero``, used by
    ``g.has_edges_between`` on COO-only graphs. Query ids must be valid node
    ids; this operator carries no matrix extents and returns 0 (rather than
    raising) for an out-of-range id, so the caller keeps DGL's ``has_nodes``
    pre-check. A size-1 ``rows``/``cols`` side broadcasts. Runs asynchronously
    on the current NPU stream.

    Args:
        row: 1-D NPU int32/int64 COO source ids.
        col: 1-D NPU int32/int64 COO destination ids; same dtype/device/length.
        rows: 1-D NPU query source ids, same dtype/device as ``row``.
        cols: 1-D NPU query destination ids, same dtype/device as ``row``.

    Returns:
        1-D NPU tensor of length ``max(rows.numel(), cols.numel())`` with the
        same dtype as the inputs; 1 for a hit and 0 for a miss.

    Example:
        >>> import torch
        >>> import ops_gnn
        >>> row = torch.tensor([0, 1, 2, 0, 1], device='npu')
        >>> col = torch.tensor([1, 2, 0, 2, 0], device='npu')
        >>> rows = torch.tensor([0, 0], device='npu')
        >>> cols = torch.tensor([1, 2], device='npu')
        >>> ops_gnn.coo_is_nonzero(row, col, rows, cols)
        tensor([1, 1], device='npu:0')
    """
    return _pybind.coo_is_nonzero(row, col, rows, cols)

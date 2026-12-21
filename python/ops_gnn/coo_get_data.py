# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Public COOGetData API."""

from . import _pybind
from .typing import OptTensor, Tensor


def coo_get_data(
    row: Tensor,
    col: Tensor,
    rows: Tensor,
    cols: Tensor,
    data: OptTensor = None,
) -> Tensor:
    """Look up the first COO edge matching each ``(row, col)`` query pair.

    DGL ``aten::COOGetData`` equivalent, used by ``g.edge_ids`` on COO-only
    graphs. The first match wins, a miss returns ``-1``, and a size-1
    ``rows``/``cols`` side broadcasts. Non-empty ``data`` replaces the edge
    index with the matched value. Runs asynchronously on the current NPU stream.
    The edge count and the broadcast query count must each fit in a signed 32-bit integer.

    Args:
        row: 1-D NPU int32/int64 COO source ids.
        col: 1-D NPU int32/int64 COO destination ids; same dtype/device/length.
        rows: 1-D NPU query source ids, same dtype/device as ``row``.
        cols: 1-D NPU query destination ids, same dtype/device as ``row``.
        data: Optional 1-D NPU value per edge, same dtype/device as the indices.

    Returns:
        1-D NPU tensor of length ``max(rows.numel(), cols.numel())``.

    Example:
        >>> import torch
        >>> import ops_gnn
        >>> row = torch.tensor([0, 1, 2, 0, 1], device='npu')
        >>> col = torch.tensor([1, 2, 0, 2, 0], device='npu')
        >>> rows = torch.tensor([0, 0], device='npu')
        >>> cols = torch.tensor([1, 2], device='npu')
        >>> ops_gnn.coo_get_data(row, col, rows, cols)
        tensor([0, 3], device='npu:0')
    """
    return _pybind.coo_get_data(row, col, rows, cols, data)

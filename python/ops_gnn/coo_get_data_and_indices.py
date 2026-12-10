# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Public COOGetDataAndIndices API."""

from typing import Tuple

from . import _pybind
from .typing import OptTensor, Tensor


def coo_get_data_and_indices(
    row: Tensor,
    col: Tensor,
    rows: Tensor,
    cols: Tensor,
    data: OptTensor = None,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Return every COO edge matching each ``(row, col)`` query pair.

    DGL ``aten::COOGetDataAndIndices`` equivalent. Unlike :func:`coo_get_data`,
    which keeps only the first match, this returns all matches in query order and,
    within one query, in COO storage order. Duplicate query pairs are repeated and
    duplicate COO pairs are all returned. A size-1 ``rows``/``cols`` side
    broadcasts. Non-empty ``data`` replaces the edge index with the matched value.

    The output length is data dependent: the call runs a device count pass, reads
    the per-block counts on the host to compute offsets, then runs a device scatter
    pass. It therefore synchronizes the count pass before returning and is not
    fully asynchronous.

    Args:
        row: 1-D NPU int32/int64 COO source ids of length E.
        col: 1-D NPU int32/int64 COO destination ids; same dtype/device/length.
        rows: 1-D NPU query source ids, same dtype/device as ``row``.
        cols: 1-D NPU query destination ids, same dtype/device as ``row``.
        data: Optional 1-D NPU value per edge, same dtype/device as the indices.
              Omitted or empty falls back to the global edge index.

    Returns:
        Tuple of three 1-D NPU tensors ``(out_rows, out_cols, out_data)`` with the
        same dtype as ``row`` and length equal to the number of matches. All three
        are empty when nothing matches.

    Example:
        >>> import torch
        >>> import ops_gnn
        >>> row = torch.tensor([0, 0, 1, 0], device='npu')
        >>> col = torch.tensor([1, 1, 0, 1], device='npu')
        >>> rows = torch.tensor([0, 1], device='npu')
        >>> cols = torch.tensor([1, 0], device='npu')
        >>> ops_gnn.coo_get_data_and_indices(row, col, rows, cols)
        (tensor([0, 0, 0, 1], device='npu:0'), tensor([1, 1, 1, 0], device='npu:0'),
         tensor([0, 1, 3, 2], device='npu:0'))
    """
    return tuple(_pybind.coo_get_data_and_indices(row, col, rows, cols, data))

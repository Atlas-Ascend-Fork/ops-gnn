# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""PyTorch-facing API for the Ascend NPU induced-subgraph operator."""

__all__ = ["subgraph"]

from typing import Tuple, Union

import torch
from torch import Tensor

from . import _pybind


def subgraph(
    rowptr: Tensor,
    col: Tensor,
    nodes: Tensor,
    return_edge_id: bool = True,
) -> Union[Tuple[Tensor, Tensor], Tuple[Tensor, Tensor, Tensor]]:
    """Extract the CSR subgraph induced on ``nodes`` on Ascend NPU.

    ``rowptr`` and ``col`` describe a CSR graph: row ``u`` owns edges
    ``[rowptr[u], rowptr[u + 1])`` and ``col[e]`` is the destination node of
    edge ``e``. The result keeps only edges whose destination is also in
    ``nodes``, orders rows by ``nodes``, and relabels each kept destination to
    its position in ``nodes``. Duplicate edges keep their input order within
    each row.

    Args:
        rowptr: 1-D NPU ``int32`` or ``int64`` CSR row pointer of length
            ``num_nodes + 1``.
        col: 1-D NPU tensor of neighbor ids sharing ``rowptr``'s dtype and
            device.
        nodes: 1-D NPU tensor of unique node ids in ``[0, num_nodes)`` sharing
            ``rowptr``'s dtype and device. Its order defines the output row
            order and relabelled destination ids.
        return_edge_id: When True (default), also return each kept edge's
            position in the original ``col`` array.

    Returns:
        ``(out_rowptr, out_col)``, or ``(out_rowptr, out_col, out_eid)`` when
        ``return_edge_id`` is True. All tensors share the input index dtype and
        NPU device; ``out_col`` and ``out_eid`` have one entry per kept edge.

    Example:
        >>> import torch
        >>> import ops_gnn
        >>> rowptr = torch.tensor([0, 2, 4, 6], dtype=torch.int64, device='npu')
        >>> col = torch.tensor([1, 2, 0, 2, 0, 1], dtype=torch.int64, device='npu')
        >>> nodes = torch.tensor([2, 0], dtype=torch.int64, device='npu')
        >>> ops_gnn.subgraph(rowptr, col, nodes)
        (tensor([0, 1, 2], device='npu:0'),
         tensor([1, 0], device='npu:0'),
         tensor([4, 1], device='npu:0'))
    """
    for name, tensor in (("rowptr", rowptr), ("col", col), ("nodes", nodes)):
        if not isinstance(tensor, Tensor):
            raise TypeError(f"subgraph: {name} must be a torch.Tensor")
        if tensor.dtype not in (torch.int32, torch.int64):
            raise TypeError("subgraph: rowptr, col and nodes must have dtype int32 or int64")
        if tensor.device.type != "npu":
            raise ValueError("subgraph: rowptr, col and nodes must be NPU tensors")
        if tensor.dim() != 1:
            raise ValueError(f"subgraph: {name} must be one-dimensional")
    if col.dtype != rowptr.dtype or nodes.dtype != rowptr.dtype:
        raise TypeError("subgraph: rowptr, col and nodes must have the same dtype")
    if rowptr.device != col.device or rowptr.device != nodes.device:
        raise ValueError("subgraph: rowptr, col and nodes must share one NPU device")
    if rowptr.numel() == 0:
        raise ValueError("subgraph: rowptr must contain at least one element")
    if not isinstance(return_edge_id, bool):
        raise TypeError("subgraph: return_edge_id must be a bool")

    out_rowptr, out_col, out_eid, count = _pybind.subgraph(rowptr, col, nodes)
    edge_count = int(count.item())
    out_col = out_col.narrow(0, 0, edge_count)
    if return_edge_id:
        return out_rowptr, out_col, out_eid.narrow(0, 0, edge_count)
    return out_rowptr, out_col

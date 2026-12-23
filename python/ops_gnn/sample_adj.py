# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""PyG/torch_sparse-compatible adjacency neighbor sampling on Ascend NPU."""

__all__ = ["sample_adj"]

from typing import Optional, Tuple

import torch
from torch import Tensor

from . import _pybind

_ID_DTYPES = (torch.int32, torch.int64)
_UINT32_LIMIT = 1 << 32
_INT32_MAX = (1 << 31) - 1


def _check_vector(tensor, name: str) -> None:
    if not isinstance(tensor, Tensor):
        raise TypeError(f"sample_adj: {name} must be a torch.Tensor")
    if tensor.dtype not in _ID_DTYPES:
        raise TypeError(f"sample_adj: {name} must have dtype int32 or int64")
    if tensor.device.type != "npu":
        raise ValueError(f"sample_adj: {name} must be an NPU tensor")
    if tensor.dim() != 1:
        raise ValueError(f"sample_adj: {name} must be one-dimensional")


def _resolve_seed(seed: Optional[int]) -> int:
    if seed is None:
        return int(torch.randint(0, 2**31 - 1, (1,), dtype=torch.int64).item())
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("sample_adj: seed must be an int or None")
    if not 0 <= seed < _UINT32_LIMIT:
        raise ValueError("sample_adj: seed must be in [0, 2**32)")
    return seed


def _validate_inputs(rowptr, col, idx, num_neighbors, replace: bool) -> None:
    _check_vector(rowptr, "rowptr")
    _check_vector(col, "col")
    _check_vector(idx, "idx")
    if rowptr.dtype != col.dtype or rowptr.dtype != idx.dtype:
        raise TypeError("sample_adj: rowptr, col and idx must have the same dtype")
    if rowptr.device != col.device or rowptr.device != idx.device:
        raise ValueError("sample_adj: rowptr, col and idx must share one NPU device")
    if rowptr.numel() == 0:
        raise ValueError("sample_adj: rowptr must contain at least one element")
    if isinstance(num_neighbors, bool) or not isinstance(num_neighbors, int):
        raise TypeError("sample_adj: num_neighbors must be an int")
    if num_neighbors > _INT32_MAX:
        raise ValueError("sample_adj: num_neighbors must not exceed 2**31 - 1")
    if not isinstance(replace, bool):
        raise TypeError("sample_adj: replace must be a bool")
    num_nodes = rowptr.numel() - 1
    if col.numel() > _INT32_MAX:
        raise ValueError("sample_adj: edge count must not exceed 2**31 - 1")
    if idx.numel() > _INT32_MAX:
        raise ValueError("sample_adj: idx count must not exceed 2**31 - 1")
    if num_nodes > _INT32_MAX or num_nodes + idx.numel() > _INT32_MAX:
        raise ValueError("sample_adj: node count exceeds int32 range")


def sample_adj(
    rowptr: Tensor,
    col: Tensor,
    idx: Tensor,
    num_neighbors: int,
    replace: bool = False,
    seed: Optional[int] = None,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Sample neighbors of ``idx`` and return a local CSR adjacency.

    Aligns with ``torch_sparse.sample_adj`` / ``pyg_lib.sampler.sample_adj``.
    Each row of ``idx`` samples at most ``num_neighbors`` edges from the
    corresponding CSR row; a negative ``num_neighbors`` keeps every edge.
    ``replace=True`` draws with replacement, otherwise draws without
    replacement. Output rows are sorted by local column id and original edge
    id.

    ``idx`` nodes become local ids ``0 .. idx.numel() - 1`` and appear first in
    ``n_id``. Unique sampled neighbors not in ``idx`` are appended in ascending
    original node-id order. ``n_id`` maps local ids back to original nodes;
    ``out_col`` holds local target ids and ``e_id`` the original edge ids.

    Args:
        rowptr: 1-D NPU int32/int64 CSR row pointer of length ``N + 1``.
        col: 1-D NPU int32/int64 neighbor ids sharing rowptr's dtype/device.
        idx: 1-D NPU seed/query node ids sharing rowptr's dtype/device.
        num_neighbors: Negative (all neighbors) or non-negative fanout bound.
        replace: Sample edges with replacement when True.
        seed: Optional reproducible seed in ``[0, 2**32)``.

    Returns:
        ``(out_rowptr, out_col, n_id, e_id)`` on the input NPU device. All
        tensors share the input index dtype.
    """
    _validate_inputs(rowptr, col, idx, num_neighbors, replace)
    actual_seed = _resolve_seed(seed)
    result = _pybind.sample_adj(
        rowptr.contiguous(), col.contiguous(), idx.contiguous(),
        num_neighbors, replace, actual_seed)
    return tuple(result)

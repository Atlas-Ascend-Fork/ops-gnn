# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Per-pair entry lookup in a CSR matrix on Ascend NPU."""

from typing import Optional, Tuple

from . import _pybind
from .typing import Tensor


def csr_get_data_and_indices(
    indptr: Tensor,
    indices: Tensor,
    rows: Tensor,
    cols: Tensor,
    data: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
    """Return every matching CSR entry of each ``(row, col)`` query.

    For every pair the operator scans the CSR row range and collects **all**
    entries whose column equals ``cols[i]``, in storage order, so duplicate edges
    are returned rather than collapsed. ``rows`` and ``cols`` must have the same
    length, or exactly one side may hold a single id that is broadcast; two
    unequal sides both larger than one are rejected.

    This is an ops_gnn extension: it returns two arrays instead of the
    ``(matched_rows, matched_cols, data_or_edge_ids)`` triple of the DGL
    CPU/Ascend ``CSRGetDataAndIndices``. To rebuild the ``(eu, ev, e)`` of DGL
    ``edge_ids(..., return_uv=True)``, pass the per-entry source-node array as
    ``data``; then ``eu = out_data``, ``ev = indices[out_edge_ids]`` and
    ``e = out_edge_ids``. Without ``data``, ``out_data`` repeats
    ``out_edge_ids``.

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
        selects the dtype of the second result; when omitted that result repeats
        the edge ids in the index dtype. Any real dtype with 1, 2, 4 or 8 byte
        elements is accepted; complex32/complex64/complex128 are rejected, and
        ``data`` must not require grad.

    Returns
    -------
    Tuple[Tensor, Tensor]
        ``(out_edge_ids, out_data)``, both of length equal to the total number
        of matches. The pairs are grouped in query order and, inside one query,
        in storage order. An empty query side, an empty matrix or a set of
        queries without any match yields two empty tensors. ``(0, 1)`` /
        ``(1, 0)`` broadcast to empty, while ``(0, N>1)`` / ``(N>1, 0)`` are
        rejected as a length mismatch.

    Notes
    -----
    A row outside ``[0, num_rows)`` contributes no element and never reads
    ``indices``; this differs from the DGL reference, which rejects out-of-range
    ``rows`` / ``cols``. Columns are not required to be sorted: the row range is
    scanned in storage order, and every equal column is kept.

    The metadata check and the output-length read-back each synchronize once, and
    a non-contiguous input adds synchronizations around its copy, so the call is
    not fully asynchronous.

    Examples
    --------
    >>> indptr = torch.tensor([0, 2, 3], dtype=torch.int64, device="npu")
    >>> indices = torch.tensor([1, 3, 3], dtype=torch.int64, device="npu")
    >>> rows = torch.tensor([0, 0], dtype=torch.int64, device="npu")
    >>> cols = torch.tensor([3, 1], dtype=torch.int64, device="npu")
    >>> edge_ids, values = csr_get_data_and_indices(indptr, indices, rows, cols)
    >>> edge_ids.tolist(), values.tolist()
    ([1, 0], [1, 0])
    """
    return _pybind.csr_get_data_and_indices(indptr, indices, rows, cols, data)

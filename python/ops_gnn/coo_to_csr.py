# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Public coo_to_csr API."""

import operator
from typing import Optional, Tuple

import torch

from . import _pybind
from .typing import Tensor

_OP_NAME = "coo_to_csr"


def _check_id_tensor(tensor: torch.Tensor, name: str) -> None:
    """Reject an argument that cannot be an index array of the conversion."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.dim() != 1:
        raise ValueError(f"{name} must be 1-D, got {tensor.dim()}-D")
    if tensor.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"{name} dtype must be int32 or int64, got {tensor.dtype}")


def coo_to_csr(
    row: Tensor,
    col: Tensor,
    num_rows: int,
    data: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Convert a COO edge list into CSR on the current NPU stream.

    Every edge ``(row[i], col[i])`` is placed at the cursor of its row, so edges
    that share a row keep their input order (a stable counting sort). Rows without
    edges produce no entry, duplicates are not merged, and the conversion is
    deterministic and independent of the number of AI cores.

    The conversion runs in two device passes with a host-side exclusive scan in
    between, so it is not fully asynchronous: the call waits for its device work
    before returning and never leaves a kernel reading the caller's arrays.

    Args:
        row (Tensor): 1-D ``torch.int32``/``torch.int64`` tensor on NPU with one
            row id per edge, each in ``[0, num_rows)``.
        col (Tensor): 1-D tensor on NPU with one column id per edge, same dtype and
            length as ``row``.
        num_rows (int): Number of rows of the output CSR, non-negative and at most
            ``2**32 - 1``.
        data (Tensor, optional): 1-D tensor on NPU with one value per edge, same
            dtype and device as ``row``. When omitted, the output data is the
            global edge id of every entry.

    Returns:
        Tuple[Tensor, Tensor, Tensor]: ``(indptr, indices, data)`` with shapes
        ``(num_rows + 1,)``, ``(nnz,)`` and ``(nnz,)``, all 1-D on the same NPU
        and with the same dtype as ``row``.

    Raises:
        TypeError: An argument is not a tensor, has a dtype other than
            int32/int64, or ``data`` does not match the row dtype.
        ValueError: An argument has the wrong rank or length, the tensors live on
            different devices, or ``num_rows`` is negative.
        RuntimeError: A tensor is not on an Ascend NPU, ``num_rows`` exceeds the
            uint32 addressing of the kernel, or a row id lies outside
            ``[0, num_rows)``.

    Example:
        >>> import torch
        >>> import ops_gnn
        >>> row = torch.tensor([2, 0, 2], dtype=torch.int64, device='npu')
        >>> col = torch.tensor([1, 0, 3], dtype=torch.int64, device='npu')
        >>> indptr, indices, data = ops_gnn.coo_to_csr(row, col, 4)
        >>> indptr
        tensor([0, 1, 1, 3, 3], device='npu:0')
        >>> indices
        tensor([0, 1, 3], device='npu:0')
        >>> data
        tensor([1, 0, 2], device='npu:0')
    """
    _check_id_tensor(row, "row")
    _check_id_tensor(col, "col")
    if row.device != col.device:
        raise ValueError(
            f"row and col must be on the same device, got {row.device} and {col.device}")
    if row.dtype != col.dtype:
        raise TypeError(f"row and col dtype must match, got {row.dtype} and {col.dtype}")
    if row.numel() != col.numel():
        raise ValueError(
            f"row and col must have the same length, got {row.numel()} and {col.numel()}")
    if row.device.type != "npu":
        raise RuntimeError(f"{_OP_NAME} requires Ascend NPU tensors")

    rows = operator.index(num_rows)
    if rows < 0:
        raise ValueError(f"num_rows must be non-negative, got {rows}")

    if data is not None:
        _check_id_tensor(data, "data")
        if data.device != row.device:
            raise ValueError(
                f"data and row must be on the same device, got {data.device} and {row.device}")
        if data.dtype != row.dtype:
            raise TypeError(f"data dtype must match row dtype, got {data.dtype} and {row.dtype}")
        if data.numel() != row.numel():
            raise ValueError(
                f"data must have one entry per edge, got {data.numel()} and {row.numel()}")

    if not row.is_contiguous():
        row = row.contiguous()
    if not col.is_contiguous():
        col = col.contiguous()
    if data is not None and not data.is_contiguous():
        data = data.contiguous()
    return _pybind.coo_to_csr(row, col, rows, data)

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Public csr_to_coo API."""

from typing import Optional, Tuple

import torch

from . import _pybind
from .typing import OptTensor, Tensor

_OP_NAME = "csr_to_coo"


def _check_id_tensor(tensor: torch.Tensor, name: str) -> None:
    """Reject an argument that cannot be an index or value array of the conversion."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.dim() != 1:
        raise ValueError(f"{name} must be 1-D, got {tensor.dim()}-D")
    if tensor.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"{name} dtype must be int32 or int64, got {tensor.dtype}")


def csr_to_coo(
    indptr: Tensor,
    indices: Tensor,
    data: Optional[Tensor] = None,
    data_as_order: bool = False,
) -> Tuple[Tensor, Tensor, OptTensor]:
    """Convert an (N, M) CSR matrix into COO form on the current NPU stream.

    Without ``data_as_order`` every edge position is expanded to the id of its
    row; the stored column ids and the optional values are returned unchanged,
    so ``col`` and a provided ``data`` share storage with the inputs. With
    ``data_as_order=True`` the input ``data`` array carries the destination slot
    of every edge and the result is the corresponding ``(row, col)`` pair; the
    returned data is then ``None``. When ``data`` is absent with
    ``data_as_order=True`` the call is equivalent to the plain conversion, as in
    DGL's ``CSRToCOO(csr, true)``. Values are never merged: duplicate edges keep
    their original relative order in the plain conversion.

    The operator is implemented for Ascend 950 (arch35). The plain conversion
    launches asynchronously; the ``data_as_order=True`` branch with ``data``
    reads one device flag back to reject duplicate or out-of-range destinations
    and therefore synchronizes. Non-contiguous inputs are copied into temporaries
    and synchronize too.

    Args:
        indptr (Tensor): 1-D ``torch.int32``/``torch.int64`` tensor on the NPU
            with the ``num_rows + 1`` row boundaries. It must start at 0, be
            non-decreasing and end at ``indices.numel()``.
        indices (Tensor): 1-D tensor on the NPU with the stored column ids, same
            dtype, device and length as described by ``indptr``.
        data (Tensor, optional): 1-D tensor on the NPU with one int32/int64 value
            per stored entry, same dtype and device as ``indices``. Without
            ``data_as_order`` it is returned as-is; with ``data_as_order=True``
            its values must be a permutation of ``[0, nnz)``.
        data_as_order (bool, optional): Use ``data`` as the destination order of
            the output COO (default ``False``).

    Returns:
        Tuple[Tensor, Tensor, OptTensor]: ``(row, col, data)``. ``row`` and
        ``col`` are 1-D tensors of length ``nnz`` on the same NPU and with the
        same dtype as ``indices``. ``data`` is the input data when it was
        supplied for the plain conversion, and ``None`` otherwise.

    Raises:
        TypeError: An argument is not a tensor or has a dtype other than
            int32/int64; ``data_as_order`` is not a bool.
        ValueError: A tensor has the wrong rank, tensors live on different
            devices, ``indptr`` is empty, or ``data`` has the wrong length.
        RuntimeError: A tensor is not on an Ascend NPU, ``indptr`` is malformed,
            the matrix exceeds the index limits, or a ``data_as_order`` array is
            not a permutation of ``[0, nnz)``.

    Example:
        >>> import torch
        >>> import ops_gnn
        >>> indptr = torch.tensor([0, 1, 3], dtype=torch.int64, device='npu')
        >>> indices = torch.tensor([0, 0, 1], dtype=torch.int64, device='npu')
        >>> row, col, data = ops_gnn.csr_to_coo(indptr, indices)
        >>> row
        tensor([0, 1, 1], device='npu:0')
        >>> data is None
        True
        >>> order = torch.tensor([2, 0, 1], dtype=torch.int64, device='npu')
        >>> row, col, data = ops_gnn.csr_to_coo(indptr, indices, order, True)
        >>> row, col, data
        (tensor([1, 1, 0], device='npu:0'), tensor([0, 1, 0], device='npu:0'), None)
    """
    _check_id_tensor(indptr, "indptr")
    _check_id_tensor(indices, "indices")
    if indptr.device != indices.device:
        raise ValueError(
            f"indptr and indices must be on the same device, got "
            f"{indptr.device} and {indices.device}")
    if indptr.dtype != indices.dtype:
        raise TypeError(f"indptr and indices dtype must match, got {indptr.dtype} and {indices.dtype}")
    if indptr.device.type != "npu":
        raise RuntimeError(f"{_OP_NAME} requires Ascend NPU tensors")
    if indptr.numel() < 1:
        raise ValueError("indptr must hold at least one boundary")
    if not isinstance(data_as_order, bool):
        raise TypeError(
            f"data_as_order must be a bool, got {type(data_as_order).__name__}")

    if data is not None:
        _check_id_tensor(data, "data")
        if data.device != indices.device:
            raise ValueError(
                f"data and indices must be on the same device, got "
                f"{data.device} and {indices.device}")
        if data.dtype != indices.dtype:
            raise TypeError(f"data dtype must match indices dtype, got {data.dtype} and {indices.dtype}")
        if data.numel() != indices.numel():
            raise ValueError(
                f"data must hold one value per stored entry, got {data.numel()} for {indices.numel()}")

    return _pybind.csr_to_coo(indptr, indices, data, data_as_order)

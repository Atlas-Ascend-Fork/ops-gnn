# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Sparse-sparse CSR matrix multiplication (SpGEMM) on Ascend NPU.

``C = A @ B`` where A is an ``(m, k)`` CSR matrix and B is a ``(k, n)`` CSR
matrix. The result keeps the structural union of the B columns reached through
A's entries (explicit zeros are preserved) and every output row is sorted in
ascending column order, matching DGL's ``CSRMM`` semantics.
"""
from typing import Optional, Tuple

import torch

from . import _pybind


_ID_DTYPES = (torch.int32, torch.int64)
_VALUE_DTYPES = (torch.float16, torch.float32)


def _check_tensor(name: str, value) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"csrmm: {name} must be a Tensor")
    return value


def _check_csr(name: str, indptr: torch.Tensor, indices: torch.Tensor) -> None:
    if indptr.dim() != 1 or indices.dim() != 1:
        raise ValueError(f"csrmm: {name} indptr/indices must be one-dimensional")
    if indptr.numel() == 0:
        raise ValueError(f"csrmm: {name}_indptr must be nonempty")
    if indptr.dtype not in _ID_DTYPES or indices.dtype != indptr.dtype:
        raise ValueError(
            f"csrmm: {name} CSR tensors must share the same int32/int64 dtype")


def _check_weights(name: str, weights: torch.Tensor,
                   indices: torch.Tensor) -> None:
    if weights.dim() != 1:
        raise ValueError(f"csrmm: {name} must be one-dimensional")
    if weights.dtype not in _VALUE_DTYPES:
        raise ValueError(f"csrmm: {name} must be float16 or float32")
    if weights.numel() != indices.numel():
        raise ValueError(
            f"csrmm: {name}.numel() must equal the matching indices.numel()")
    if weights.requires_grad:
        raise ValueError("csrmm: autograd is not supported")


def _reorder_weights(name: str, weights: torch.Tensor,
                     eids: Optional[torch.Tensor]) -> torch.Tensor:
    """Map eid-indexed weights to CSR order (DGL's ``A.data`` semantics)."""
    if eids is None:
        return weights
    if not isinstance(eids, torch.Tensor):
        raise TypeError(f"csrmm: {name} must be a Tensor")
    if eids.dim() != 1:
        raise ValueError(f"csrmm: {name} must be one-dimensional")
    if eids.numel() != weights.numel():
        raise ValueError(
            f"csrmm: {name}.numel() must equal the matching weights.numel()")
    if eids.device != weights.device:
        raise ValueError(f"csrmm: {name} must be on the same device as weights")
    return weights.index_select(0, eids.to(torch.int64))


def csrmm(a_indptr: torch.Tensor, a_indices: torch.Tensor,
          a_weights: torch.Tensor, b_indptr: torch.Tensor,
          b_indices: torch.Tensor, b_weights: torch.Tensor,
          num_cols: Optional[int] = None,
          a_eids: Optional[torch.Tensor] = None,
          b_eids: Optional[torch.Tensor] = None) -> Tuple[
              torch.Tensor, torch.Tensor, torch.Tensor]:
    """Multiply two CSR matrices on the NPU.

    Parameters
    ----------
    a_indptr, a_indices : Tensor
        CSR structure of the left operand A (``m x k``), int32 or int64.
    a_weights : Tensor
        Non-zero values of A, float16 or float32, one per CSR entry.
    b_indptr, b_indices : Tensor
        CSR structure of the right operand B (``k x n``), same dtype as A.
    b_weights : Tensor
        Non-zero values of B, same dtype as ``a_weights``.
    num_cols : int, optional
        Number of columns of B (``n``). Defaults to ``max(b_indices) + 1``.
    a_eids, b_eids : Tensor, optional
        Edge-id permutation arrays (DGL ``A.data``/``B.data``): when given, the
        corresponding weights are interpreted as eid-indexed and reordered into
        CSR order before the multiply.

    Returns
    -------
    c_indptr, c_indices, c_weights : Tensor
        CSR structure and values of ``C = A @ B``.
    """
    a_indptr = _check_tensor("a_indptr", a_indptr)
    a_indices = _check_tensor("a_indices", a_indices)
    a_weights = _check_tensor("a_weights", a_weights)
    b_indptr = _check_tensor("b_indptr", b_indptr)
    b_indices = _check_tensor("b_indices", b_indices)
    b_weights = _check_tensor("b_weights", b_weights)

    device = a_indptr.device
    if device.type != "npu":
        raise ValueError("csrmm: inputs must be NPU tensors")
    for value in (a_indices, a_weights, b_indptr, b_indices, b_weights):
        if value.device != device:
            raise ValueError("csrmm: inputs must be on the same NPU")

    _check_csr("a", a_indptr, a_indices)
    _check_csr("b", b_indptr, b_indices)
    if a_indices.dtype != b_indptr.dtype:
        raise ValueError("csrmm: both operands must use the same index dtype")
    _check_weights("a_weights", a_weights, a_indices)
    _check_weights("b_weights", b_weights, b_indices)
    if a_weights.dtype != b_weights.dtype:
        raise ValueError("csrmm: both operands must use the same weight dtype")
    if num_cols is not None and (isinstance(num_cols, bool) or
                                 not isinstance(num_cols, int)):
        raise TypeError("csrmm: num_cols must be an int or None")
    if num_cols is not None and num_cols <= 0:
        raise ValueError("csrmm: num_cols must be positive")

    a_weights = _reorder_weights("a_eids", a_weights, a_eids)
    b_weights = _reorder_weights("b_eids", b_weights, b_eids)
    return _pybind.csrmm(a_indptr, a_indices, a_weights, b_indptr, b_indices,
                         b_weights, num_cols)

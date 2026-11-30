# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Public spadd API (sparse + sparse matrix addition)."""

import math
import operator
from typing import Tuple

import torch

from . import _pybind
from .coalesce import coalesce as _coalesce_op
from .typing import Tensor

_OP_NAME = "spadd"

# Both builds provide a native kernel: A2/A3 through arch22 and Ascend 950
# through arch35. A build that targets neither architecture reports the missing
# kernel instead of silently running a different arithmetic path.
_KERNEL_ARCHS = ("dav-2201", "dav-3510")

# Largest integer an IEEE-754 float32 represents exactly. Below this bound the
# linear edge key can be sorted on the AI cores instead of the AI CPU.
_FLOAT32_EXACT_MAX = 1 << 24


def _composed_coalesce(index: torch.Tensor, value: torch.Tensor, num_rows: int,
                       num_cols: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Coalesce with native primitives when the build has no coalesce kernel.

    Sorting the linear key ``row * num_cols + col`` and reducing every run of
    equal keys is exactly a sum coalesce, so the result is independent of the
    input order and a run whose weights cancel keeps its structural zero.
    """
    if index.size(1) == 0:
        return index, value
    row, col = index[0], index[1]
    key = row * num_cols + col
    bound = num_rows * num_cols
    if 0 <= bound <= _FLOAT32_EXACT_MAX:
        order = torch.argsort(key.to(torch.float32), stable=True)
    else:
        order = torch.argsort(key, stable=True)
    row, col, key = row[order], col[order], key[order]
    unique = torch.ones(key.numel(), dtype=torch.bool, device=key.device)
    unique[1:] = key[1:] != key[:-1]
    # ``segment`` numbers the runs, so one scatter-add reduces them. The
    # reduction runs in float32 and is narrowed once at the end, matching the
    # native arch22 coalesce so both architectures round a fp16 run the same way.
    segment = torch.cumsum(unique.to(torch.int64), 0) - 1
    runs = int(unique.sum().item())
    merged = torch.zeros(runs, dtype=torch.float32, device=value.device)
    merged.scatter_add_(0, segment, value[order].to(torch.float32))
    return torch.stack([row[unique], col[unique]]), merged.to(value.dtype)


def _check_bounds(index: torch.Tensor, num_rows: int, num_cols: int, side: str) -> None:
    """Reject out-of-range coordinates before coalescing can renumber them.

    The coalescing key ``row * num_cols + col`` is only a bijection on valid
    coordinates: ``col == num_cols`` collides with ``(row + 1, 0)`` and
    ``col == -1`` with ``(row - 1, num_cols - 1)``. Folding duplicates first
    would then hide the invalid edge from the device side validation, so the
    range is checked on the raw input while it is still visible.
    """
    if index.size(1) == 0:
        return
    row, col = index[0], index[1]
    in_range = ((row >= 0) & (row < num_rows) & (col >= 0) & (col < num_cols)).all()
    if not bool(in_range.item()):
        raise RuntimeError(
            f"index_{side} must stay inside the {num_rows}x{num_cols} matrix; "
            f"every row id must be in [0, {num_rows}) and every column id in "
            f"[0, {num_cols})")


def _coalesce_side(index: torch.Tensor, value: torch.Tensor, num_rows: int,
                   num_cols: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Coalesce one operand with the fastest path the current build offers."""
    if _pybind.npu_arch == "dav-2201":
        return _coalesce_op(index, value, num_nodes=max(num_rows, num_cols), reduce="sum")
    return _composed_coalesce(index, value, num_rows, num_cols)


def _check_side(index: torch.Tensor, value: torch.Tensor, side: str) -> None:
    """Reject a COO operand the operator cannot serve."""
    if not isinstance(index, torch.Tensor):
        raise TypeError(f"index_{side} must be a torch.Tensor, got {type(index).__name__}")
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"value_{side} must be a torch.Tensor, got {type(value).__name__}")
    if index.dtype != torch.int64:
        raise TypeError(f"index_{side} dtype must be int64, got {index.dtype}")
    if index.dim() != 2 or index.size(0) != 2:
        raise ValueError(
            f"index_{side} must have shape [2, nnz], got {tuple(index.shape)}")
    if value.dim() != 1:
        raise ValueError(f"value_{side} must be 1-D, got {value.dim()}-D")
    if value.numel() != index.size(1):
        raise ValueError(
            f"value_{side} must hold one weight per edge, got {value.numel()} "
            f"for {index.size(1)} edges")
    if value.dtype not in (torch.float32, torch.float16):
        raise TypeError(f"value_{side} dtype must be float32 or float16, got {value.dtype}")
    if index.device != value.device:
        raise ValueError(
            f"index_{side} and value_{side} must be on the same device, got "
            f"{index.device} and {value.device}")
    if index.device.type != "npu":
        raise RuntimeError(f"{_OP_NAME} requires Ascend NPU tensors")


def spadd(
    index_a: Tensor,
    value_a: Tensor,
    index_b: Tensor,
    value_b: Tensor,
    m: int,
    n: int,
    alpha: float = 1.0,
    coalesced: bool = False,
) -> Tuple[Tensor, Tensor]:
    """Add two sparse COO matrices on Ascend NPU.

    The operator follows the PyG sparse addition ``A + alpha * B``: both
    operands are ``(m, n)`` COO tensors and the result is returned as coalesced
    COO, i.e. its row ids are ascending, the column ids ascend inside every row,
    and no coordinate repeats. The output pattern is the union of the two input
    patterns, a coordinate present in both operands holds ``value_a + alpha *
    value_b``, and a coordinate whose weights cancel to zero is kept as a
    structural zero.

    The device pipeline narrows and validates both indices, builds the CSR row
    pointers of the operands, counts the unique coordinates of every output row,
    prefix sums those counts and finally merges the two operand rows into the
    result. The output length is data dependent, so the host reads it back from
    the device before allocating the result.

    Args:
        index_a (Tensor): 2-D ``torch.long`` tensor of shape ``[2, nnzA]`` with
            the ``(row, column)`` coordinates of the left operand.
        value_a (Tensor): 1-D ``torch.float32`` or ``torch.float16`` tensor with
            the ``nnzA`` weights of the left operand.
        index_b (Tensor): 2-D ``torch.long`` tensor of shape ``[2, nnzB]`` with
            the ``(row, column)`` coordinates of the right operand.
        value_b (Tensor): 1-D tensor with the ``nnzB`` weights of the right
            operand; it must share the dtype and the device of ``value_a``.
        m (int): Number of rows of both operands and of the result.
        n (int): Number of columns of both operands and of the result.
        alpha (float): Scale factor applied to the right operand.
        coalesced (bool): When ``True`` the two inputs are already coalesced and
            the merge pass is skipped; the kernel then rejects unsorted or
            duplicated coordinates. Defaults to ``False``, which coalesces the
            inputs first.

    Returns:
        Tuple[Tensor, Tensor]: ``(index_c, value_c)``, the ``[2, nnzC]`` int64
        coordinates and the ``nnzC`` weights of the sum, on the same NPU as the
        inputs.

    Raises:
        TypeError: An argument is not a tensor, or a dtype is unsupported.
        ValueError: A shape is inconsistent, or the operands live on different
            devices.
        RuntimeError: The inputs are not on an Ascend NPU, a coordinate lies
            outside the ``m x n`` matrix, an input is not coalesced although
            ``coalesced=True`` was passed, an autograd graph would be silently
            dropped, or the build targets another architecture.

    Example:
        >>> import torch
        >>> import ops_gnn
        >>> index_a = torch.tensor([[0, 1], [0, 1]], dtype=torch.long, device='npu')
        >>> value_a = torch.tensor([2.0, 3.0], dtype=torch.float32, device='npu')
        >>> index_b = torch.tensor([[0, 1], [1, 0]], dtype=torch.long, device='npu')
        >>> value_b = torch.tensor([5.0, 7.0], dtype=torch.float32, device='npu')
        >>> index_c, value_c = ops_gnn.spadd(
        ...     index_a, value_a, index_b, value_b, 2, 2)
        >>> index_c.cpu()
        tensor([[0, 0, 1, 1],
                [0, 1, 0, 1]])
        >>> value_c.cpu()
        tensor([2., 5., 7., 3.])
    """
    m = operator.index(m)
    n = operator.index(n)
    if m < 0 or n < 0:
        raise ValueError(f"m and n must be non-negative, got {(m, n)}")
    _check_side(index_a, value_a, "a")
    _check_side(index_b, value_b, "b")
    if value_a.device != value_b.device:
        raise ValueError(
            f"value_a and value_b must be on the same device, got "
            f"{value_a.device} and {value_b.device}")
    if value_a.dtype != value_b.dtype:
        raise TypeError(
            f"value_a and value_b must share one dtype, got {value_a.dtype} and {value_b.dtype}")
    if value_a.requires_grad or value_b.requires_grad:
        raise RuntimeError(
            f"{_OP_NAME} has no autograd support yet; detach the inputs or build the "
            f"gradient by hand")
    if _pybind.npu_arch not in _KERNEL_ARCHS:
        raise RuntimeError(
            f"{_OP_NAME} is only available on A2/A3 (arch22) and Ascend 950 (arch35), "
            f"current arch is {_pybind.npu_arch}")

    alpha = float(alpha)
    if not math.isfinite(alpha) or abs(alpha) > torch.finfo(torch.float32).max:
        raise ValueError(
            f"alpha must be finite and representable as float32, got {alpha}")

    if index_a.size(1) == 0 and index_b.size(1) == 0:
        return (
            torch.empty((2, 0), dtype=torch.int64, device=value_a.device),
            torch.empty((0,), dtype=value_a.dtype, device=value_a.device),
        )
    if m == 0 or n == 0:
        raise ValueError(
            f"{_OP_NAME} cannot hold edges in a {m}x{n} matrix")

    if not coalesced:
        # The device narrows and validates the indices, but the coalescing key
        # below can fold an out-of-range coordinate onto a valid one, so the raw
        # range is checked first.
        _check_bounds(index_a, m, n, "a")
        _check_bounds(index_b, m, n, "b")
        index_a, value_a = _coalesce_side(index_a, value_a, m, n)
        index_b, value_b = _coalesce_side(index_b, value_b, m, n)

    return _pybind.spadd(
        index_a.contiguous(), value_a.contiguous(),
        index_b.contiguous(), value_b.contiguous(), m, n, alpha)

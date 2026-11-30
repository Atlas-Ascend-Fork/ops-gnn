# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Public binary_elewise_l API."""

import operator

from . import _pybind
from .typing import Tensor


def binary_elewise_l(lhs: Tensor, scalar: int, op: str) -> Tensor:
    """Compare an integer tensor with a scalar elementwise and return 0/1.

    Ported from DGL's Ascend ``BinaryElewise`` L variant: the scalar is the
    right-hand operand, so ``op="lt"`` computes ``lhs < scalar``. The result
    keeps the dtype and device of ``lhs`` and holds 1 where the comparison is
    true, 0 otherwise.

    Args:
        lhs (Tensor): 1-D NPU ``torch.int32`` or ``torch.int64`` tensor.
        scalar (int): Compare scalar. It is truncated to the element dtype,
            matching DGL (e.g. an out-of-range int64 value wraps to int32).
        op (str): One of ``"lt"``, ``"gt"``, ``"le"``, ``"ge"``, ``"eq"``,
            ``"ne"``.

    Returns:
        Tensor: 1-D tensor with the shape, dtype and device of ``lhs``.

    Example:
        >>> import torch
        >>> import ops_gnn
        >>> lhs = torch.tensor([-2, 0, 3], dtype=torch.int32, device='npu')
        >>> ops_gnn.binary_elewise_l(lhs, 0, 'lt')
        tensor([1, 0, 0], dtype=torch.int32, device='npu:0')
    """
    scalar = operator.index(scalar)
    if not lhs.is_contiguous():
        lhs = lhs.contiguous()
    return _pybind.binary_elewise_l(lhs, scalar, op)

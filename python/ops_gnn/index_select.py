# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Public index_select API, ported from DGL's Ascend ``aten::IndexSelect``."""

import operator
from typing import Union

from . import _pybind
from .typing import Tensor


def index_select(src: Tensor, index: Tensor) -> Tensor:
    """Gather elements of a flat tensor by index.

    Mirrors DGL's ``aten::IndexSelect(array, index)``: ``src`` must have its
    first dimension equal to its element count (e.g. shape ``(5,)`` or
    ``(5, 1)``), and the result is a 1-D tensor holding ``src.reshape(-1)[index]``.
    Indices must be inside ``[0, src.numel())``; out-of-range values are
    rejected with an error on the host before the kernel runs. The operation is
    a pure copy and has no autograd implementation.

    Args:
        src (Tensor): NPU tensor with ``src.shape[0] == src.numel()``. Supported
            dtypes are ``torch.int32``, ``torch.int64``, ``torch.float32`` and
            ``torch.float64``.
        index (Tensor): 1-D NPU ``torch.int32`` or ``torch.int64`` tensor.

    Returns:
        Tensor: 1-D NPU tensor of shape ``index.shape`` with the dtype of ``src``.

    Example:
        >>> import torch
        >>> import ops_gnn
        >>> src = torch.tensor([10, 20, 30, 40], dtype=torch.float32, device='npu')
        >>> ops_gnn.index_select(src, torch.tensor([3, 0, 0], device='npu'))
        tensor([40., 10., 10.], device='npu:0')
    """
    if not src.is_contiguous():
        src = src.contiguous()
    if not index.is_contiguous():
        index = index.contiguous()
    return _pybind.index_select(src, index)


def index_select_scalar(src: Tensor, index: int) -> Union[int, float]:
    """Read one element of a 1-D tensor into a Python scalar.

    Mirrors DGL's ``aten::IndexSelect(array, int64_t index)``, which copies a
    single element from the device to the host and therefore synchronizes.

    Args:
        src (Tensor): 1-D NPU tensor of dtype ``torch.int32``, ``torch.int64``,
            ``torch.float32`` or ``torch.float64``.
        index (int): Index inside ``[0, src.numel())``.

    Returns:
        int | float: The selected value, converted to a Python scalar.

    Example:
        >>> import torch
        >>> import ops_gnn
        >>> src = torch.tensor([10, 20, 30], dtype=torch.int64, device='npu')
        >>> ops_gnn.index_select_scalar(src, 2)
        30
    """
    index = operator.index(index)
    return _pybind.index_select_scalar(src, index).item()

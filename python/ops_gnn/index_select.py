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

import torch

from . import _pybind
from .typing import Tensor


class _IndexSelect(torch.autograd.Function):
    """Forward gather plus the reverse scatter-add over the flattened source.

    ``aten::IndexSelect`` writes ``out[j] = src.reshape(-1)[index[j]]``, so its
    gradient is the sum of the output gradients grouped by index:
    ``grad_src.reshape(-1)[i] = sum_{j : index[j] = i} grad_out[j]``.
    """

    @staticmethod
    def forward(ctx, src, index):
        ctx.src_shape = tuple(src.shape)
        ctx.save_for_backward(index)
        return _pybind.index_select(src, index)

    @staticmethod
    def backward(ctx, grad_out):
        (index,) = ctx.saved_tensors
        # Imported lazily: ``ops_gnn.scatter`` pulls ``_pybind`` from this
        # partially initialized package (``from .. import _pybind``) and its A2
        # path imports the autograd bridge, so a module-scope import here would
        # bind it while ``ops_gnn`` is still initializing.
        from .scatter import scatter_sum

        flat_index = index.reshape(-1)
        if flat_index.dtype != torch.int64:
            flat_index = flat_index.to(torch.int64)
        grad_flat = scatter_sum(
            grad_out.reshape(-1), flat_index, dim=0, dim_size=ctx.src_shape[0]
        )
        return grad_flat.reshape(ctx.src_shape), None


def index_select(src: Tensor, index: Tensor) -> Tensor:
    """Gather elements of a flat tensor by index.

    Mirrors DGL's ``aten::IndexSelect(array, index)``: ``src`` must have its
    first dimension equal to its element count (e.g. shape ``(5,)`` or
    ``(5, 1)``), and the result is a 1-D tensor holding ``src.reshape(-1)[index]``.
    Indices must be inside ``[0, src.numel())``; out-of-range values are
    rejected with an error on the host before the kernel runs.

    Reverse mode is available for floating-point sources: the upstream gradient
    is scattered back onto the flattened source, summing positions that share
    an index. ``float32`` reverses through the NPU ``scatter_sum`` forward;
    ``float64`` reverses through its synchronous CPU fallback (one
    device-to-host copy plus a runtime warning) and is only available on the
    validated PyTorch versions. Integer sources cannot require gradients and
    stay forward-only.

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
    if torch.is_grad_enabled() and src.requires_grad and src.is_floating_point():
        return _IndexSelect.apply(src, index)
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

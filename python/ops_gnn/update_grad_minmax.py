# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Conditional atomic scatter-add used by hetero SpMM max/min backward."""
from typing import Optional

import torch

from . import _pybind


def update_grad_minmax(feat: torch.Tensor,
                       idx: torch.Tensor,
                       idx_etype: torch.Tensor,
                       type_id: int,
                       out: Optional[torch.Tensor] = None,
                       dim_size: Optional[int] = None) -> torch.Tensor:
    """Accumulate ``feat`` into ``out`` at the positions selected by ``idx_etype``.

    For every element ``(r, c)`` of the flattened feature rows::

        out[idx[r, c], c] += feat[r, c]   if idx_etype[r, c] == type_id

    This is the single-relation primitive of DGL's ``UpdateGradMinMax_hetero``:
    the backward of a hetero SpMM with ``max``/``min`` reduction routes the
    output gradient of one relation into the input gradient of the node or edge
    type identified by ``type_id``. ``feat`` must be float32 on an NPU; ``idx``
    and ``idx_etype`` must have the same shape as ``feat`` and share one index
    dtype (int32 or int64). ``idx`` values must lie in ``[0, out.size(0))`` and
    are not validated at runtime. ``out`` is a pre-initialized accumulator
    (normally zeros), is updated in place and returned; it must not alias any
    input. When ``out`` is omitted, a zero tensor with ``dim_size`` rows is
    allocated. Autograd is not supported: this operator is itself a backward
    stage.
    """
    if not isinstance(feat, torch.Tensor):
        raise TypeError("update_grad_minmax: feat must be a Tensor")
    if not isinstance(idx, torch.Tensor) or not isinstance(idx_etype, torch.Tensor):
        raise TypeError("update_grad_minmax: idx and idx_etype must be Tensors")
    if isinstance(type_id, bool) or not isinstance(type_id, int):
        raise TypeError("update_grad_minmax: type_id must be an integer relation id")
    if out is None:
        if isinstance(dim_size, bool) or not isinstance(dim_size, int) or dim_size < 0:
            raise ValueError(
                "update_grad_minmax: dim_size must be a nonnegative integer when out is None")
        shape = (dim_size,) + tuple(feat.shape[1:])
        out = torch.zeros(shape, dtype=feat.dtype, device=feat.device)
    elif not isinstance(out, torch.Tensor):
        raise TypeError("update_grad_minmax: out must be a Tensor or None")
    return _pybind.update_grad_minmax(feat, idx, idx_etype, type_id, out)

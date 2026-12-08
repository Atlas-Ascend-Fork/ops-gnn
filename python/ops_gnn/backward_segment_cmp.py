# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Direct scatter-assign used by segment min/max backward."""

import torch

from . import _pybind


def backward_segment_cmp(feat: torch.Tensor, arg: torch.Tensor, m: int) -> torch.Tensor:
    """Return the input gradient for segment min/max reduction.

    For every flattened feature element ``(r, c)``::

        out[arg[r, c], c] = feat[r, c]   if arg[r, c] >= 0

    ``feat`` must be float32 on an NPU and ``arg`` must have the same shape and
    an int32 or int64 dtype. The result has shape ``(m,) + feat.shape[1:]`` and
    starts from zero, so negative ``arg`` entries and uncovered rows remain zero.
    Non-negative indices must be unique within each flattened feature column and
    lie in ``[0, m)``; neither uniqueness nor bounds are checked at runtime.
    Non-contiguous inputs are made contiguous. This operator is itself a
    backward stage and does not provide higher-order autograd.
    """
    if not isinstance(feat, torch.Tensor) or not isinstance(arg, torch.Tensor):
        raise TypeError("backward_segment_cmp: feat and arg must be Tensors")
    if isinstance(m, bool) or not isinstance(m, int):
        raise TypeError("backward_segment_cmp: m must be an integer")
    if m < 0:
        raise ValueError("backward_segment_cmp: m must be nonnegative")
    shape = (m,) + tuple(feat.shape[1:])
    out = torch.zeros(shape, dtype=feat.dtype, device=feat.device)
    return _pybind.backward_segment_cmp(feat, arg, out)

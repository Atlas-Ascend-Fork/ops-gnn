# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Gradient of the segmented matmul with respect to the right operands."""
from typing import Optional

import torch

from . import _pybind


def segment_mm_backward_b(a: torch.Tensor, d_c: torch.Tensor,
                          seglen_a: torch.Tensor,
                          out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Stack one ``a_block^T @ d_c_block`` matrix per segment.

    ``seglen_a[r]`` is the number of rows of segment ``r``. Segments are
    consecutive over the rows of the inputs, so the lengths must add up to
    ``a.shape[0]``::

        dB[r] = a[off:off+L]^T @ d_c[off:off+L]        # dB[r] is [n, m]

    Parameters
    ----------
    a : Tensor
        Left operand of shape ``(N, n)``, float32, on the NPU.
    d_c : Tensor
        Incoming gradient of shape ``(N, m)``, float32, on the same device.
    seglen_a : Tensor
        Segment row counts of shape ``(R,)``, int32 or int64, non-negative, on
        the CPU or the same NPU device.
    out : Tensor, optional
        Pre-allocated output of shape ``(R, n, m)``. Must not alias an input.

    Returns
    -------
    Tensor
        Output of shape ``(R, n, m)``, float32, on the same NPU device.

    Notes
    -----
    Forward only (no autograd). The segment lengths are read on the host, so
    each call performs at most one device-to-host copy. Segments without rows
    and ``N == 0`` produce zeros.
    """
    return _pybind.segment_mm_backward_b(a, d_c, seglen_a, out)

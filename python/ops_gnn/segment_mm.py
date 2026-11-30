# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Segmented matrix multiplication on Ascend NPU."""
from typing import Optional

import torch

from . import _pybind


def segment_mm(a: torch.Tensor, b: torch.Tensor, seglen_a: torch.Tensor,
               b_trans: bool = False,
               out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Multiply every row block of ``a`` by the matching matrix of ``b``.

    ``seglen_a[r]`` is the number of rows of block ``r``. Blocks are consecutive,
    so the lengths must add up to ``a.shape[0]`` and the results are concatenated
    back into one matrix::

        C[0:L0]     = a[0:L0]     @ b[0]
        C[L0:L0+L1] = a[L0:L0+L1] @ b[1]
        ...

    Parameters
    ----------
    a : Tensor
        Left operand of shape ``(N, k)``, float32, on the NPU.
    b : Tensor
        Right operands of shape ``(R, k, n)``, float32, on the same device. When
        ``b_trans`` is true the layout is ``(R, n, k)`` and every operand is
        used transposed.
    seglen_a : Tensor
        Block row counts of shape ``(R,)``, int32 or int64, non-negative, on the
        CPU or the same NPU device.
    b_trans : bool
        Whether ``b`` stores its operands as ``(n, k)``.
    out : Tensor, optional
        Pre-allocated output of shape ``(N, n)``. Must not alias an input.

    Returns
    -------
    Tensor
        Output of shape ``(N, n)``, float32, on the same NPU device.

    Notes
    -----
    Forward only (no autograd). The block lengths are read on the host, so each
    call performs at most one device-to-host copy. Zero-length blocks and
    ``k == 0`` produce zeros.
    """
    return _pybind.segment_mm(a, b, seglen_a, b_trans, out)

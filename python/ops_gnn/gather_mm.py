# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Gather-and-matmul operator (GatherMM) on Ascend NPU."""
from typing import Optional

import torch

from . import _pybind


def gather_mm(a: torch.Tensor, b: torch.Tensor,
              idx_a: Optional[torch.Tensor] = None,
              idx_b: Optional[torch.Tensor] = None,
              out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Compute ``C[r, :] = A[idx_a[r], :] @ B[idx_b[r], :, :]``.

    Parameters
    ----------
    a : Tensor
        Dense matrix of shape ``(m, k)``, float32, on the NPU.
    b : Tensor
        Stack of matrices of shape ``(R, k, n)``, float32, on the NPU.
    idx_a : Tensor, optional
        Row indices into ``a``, shape ``(m,)``, int32 or int64. ``None`` means
        ``arange(m)`` (every row of ``a`` in order).
    idx_b : Tensor, optional
        Indices into ``b``, shape ``(m,)``, int32 or int64. ``None`` means
        ``arange(m)``, which requires ``R >= m``.
    out : Tensor, optional
        Pre-allocated output of shape ``(m, n)``. Must not alias any input.

    Returns
    -------
    Tensor
        Output of shape ``(m, n)``, float32, on the same NPU device.

    Notes
    -----
    Forward only (no autograd). Indices are read on the host to build the
    ``idx_b`` grouping, so each call performs one device-to-host copy.
    """
    return _pybind.gather_mm(a, b, idx_a, idx_b, out)

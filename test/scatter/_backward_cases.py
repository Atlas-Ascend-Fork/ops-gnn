# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared reverse-mode reference and case matrix for the Scatter suite.

Both ``arch22`` and ``arch35`` collect the same matrix.  The reference rebuilds
the gradient with ``torch.index_add`` on the CPU, so the expected values never
depend on torch_scatter being installed.
"""

import torch


def _broadcast_to(value, shape, dim):
    """Reproduce the torch_scatter index broadcast on the CPU reference."""
    result = value
    if result.dim() == 1:
        for _ in range(dim):
            result = result.unsqueeze(0)
    while result.dim() < len(shape):
        result = result.unsqueeze(-1)
    return result.expand(shape)


def backward_reference(source, index, dim, dim_size, reduce):
    """Return ``(forward, src)`` where ``forward`` is the CPU reference output.

    ``src`` is the leaf the caller differentiates through, so the expected
    gradient is available as ``src.grad`` after ``forward.backward(grad)``.

    ``mean`` divides by the number of *index* entries per target slot, exactly
    like the forward: an index broadcast along ``dim`` keeps a divisor of one.
    """
    src = source.detach().clone().requires_grad_(True)
    shape = list(src.shape)
    shape[dim] = dim_size
    wide = src.to(torch.float32)
    expanded = _broadcast_to(index, src.shape, dim).contiguous()
    out = torch.zeros(shape, dtype=torch.float32)
    out.scatter_add_(dim, expanded, wide)
    if reduce == "mean":
        count_dim = dim if index.dim() > dim else index.dim() - 1
        count_shape = list(index.shape)
        count_shape[count_dim] = dim_size
        count = torch.zeros(count_shape, dtype=torch.float32)
        count.scatter_add_(
            count_dim, index, torch.ones(index.shape, dtype=torch.float32)
        )
        out = out / _broadcast_to(count.clamp_min(1), shape, dim)
    return out.to(source.dtype), src


BACKWARD_CASES = (
    ((5, 3), (0, 1, 0, 1, 0), 0, 2, "sum", torch.float32, 1e-6),
    ((5, 3), (0, 1, 0, 1, 0), 0, 2, "add", torch.float32, 1e-6),
    ((5, 3), (0, 1, 0, 1, 0), 0, 2, "mean", torch.float32, 1e-6),
    ((4, 3), (2, 0, 1), 1, 3, "sum", torch.float32, 1e-6),
    ((4, 3), (2, 0, 1), 1, 3, "mean", torch.float32, 1e-6),
    ((3, 4), (1, 0, 1, 0), -1, 2, "sum", torch.float32, 1e-6),
    ((2, 5, 3), (1, 0, 1, 0, 1), 1, 2, "sum", torch.float32, 1e-6),
    ((2, 5, 3), (1, 0, 1, 0, 1), 1, 2, "mean", torch.float32, 1e-6),
    ((6, 4), (0, 0, 1, 1, 2, 2), 0, 3, "sum", torch.float16, 2e-2),
    ((6, 4), (0, 0, 1, 1, 2, 2), 0, 3, "mean", torch.bfloat16, 3e-2),
    ((4, 2), (0, 0, 1, 1), 0, 4, "sum", torch.float32, 1e-6),
    # Index broadcast along the scatter dimension: one index entry feeds every
    # source slice, so the forward divisor stays one and the gradient is not
    # divided by the broadcast factor.
    ((1, 2, 3), (0,), 2, 1, "mean", torch.float32, 1e-6),
    ((3, 2), (0,), 0, 1, "mean", torch.float32, 1e-6),
    ((2, 5, 3), (0,), 1, 1, "mean", torch.float32, 1e-6),
    ((2, 4), ((0,), (0,)), 1, 1, "mean", torch.float32, 1e-6),
    ((1, 2, 3), (0,), 2, 1, "sum", torch.float32, 1e-6),
    ((2, 5, 3), (0,), 1, 1, "sum", torch.float32, 1e-6),
)

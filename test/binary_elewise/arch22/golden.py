# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Torch golden for ``binary_elewise_l`` with DGL scalar-truncation semantics."""

import torch

_COMPARE = {
    "lt": torch.lt,
    "gt": torch.gt,
    "le": torch.le,
    "ge": torch.ge,
    "eq": torch.eq,
    "ne": torch.ne,
}


def truncate_scalar(scalar, dtype):
    """Wrap ``scalar`` into the signed range of ``dtype`` like the kernel's cast."""
    bits = 32 if dtype == torch.int32 else 64
    value = int(scalar) & ((1 << bits) - 1)
    if value >= (1 << (bits - 1)):
        value -= 1 << bits
    return value


def binary_elewise_l_golden(lhs, scalar, op):
    """Compute ``(lhs <op> scalar) ? 1 : 0`` in the dtype of ``lhs``."""
    compare = _COMPARE[op]
    return compare(lhs, truncate_scalar(scalar, lhs.dtype)).to(lhs.dtype)

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent pure-PyTorch reference for segment min/max backward."""

import math

import torch


def backward_segment_cmp_reference(feat, arg, m):
    """Scatter float rows directly into a zero result at non-negative indices."""
    if feat.dim() < 1:
        raise ValueError("feat must have rank at least 1")
    n = feat.shape[0]
    dim = math.prod(feat.shape[1:]) if feat.dim() > 1 else 1
    feat2 = feat.reshape(n, dim)
    arg2 = arg.reshape(n, dim).to(torch.int64)
    result = torch.zeros((m,) + tuple(feat.shape[1:]), dtype=feat.dtype, device=feat.device)
    result2 = result.reshape(m, dim)
    columns = torch.arange(dim, device=feat.device).unsqueeze(0).expand(n, dim)
    mask = arg2 >= 0
    result2[arg2[mask], columns[mask]] = feat2[mask]
    return result

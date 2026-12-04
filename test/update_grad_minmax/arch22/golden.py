# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Pure PyTorch reference for the conditional atomic scatter-add."""

import math

import torch


def update_grad_minmax_reference(feat, idx, idx_etype, type_id, out):
    """out[idx[r, c], c] += feat[r, c] wherever idx_etype[r, c] == type_id."""
    n = feat.shape[0]
    dim = math.prod(feat.shape[1:]) if feat.dim() > 1 else 1
    feat2 = feat.reshape(n, dim)
    idx2 = idx.reshape(n, dim).to(torch.int64)
    etype2 = idx_etype.reshape(n, dim)
    result = out.reshape(out.shape[0], dim).clone()
    columns = torch.arange(dim, device=feat.device).unsqueeze(0).expand(n, dim)
    flat_index = idx2 * dim + columns
    mask = etype2 == type_id
    flat = result.reshape(-1)
    flat.index_put_((flat_index[mask],), feat2[mask], accumulate=True)
    return result.reshape(out.shape)

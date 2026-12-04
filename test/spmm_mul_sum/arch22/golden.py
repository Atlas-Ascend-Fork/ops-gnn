# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent PyTorch reference for CSR SpMM with op=mul and reduce=sum.

Mirrors the DGL Ascend numerics: for float16 the per-edge product is rounded to
float16 first and the row accumulation happens in float32, rounding once on
store. Empty destination rows yield zero.
"""
import torch


def spmm_mul_sum_reference(indptr, indices, x, edge):
    rows = indptr.numel() - 1
    feature_shape = tuple(x.shape[1:])
    flat_x = x.reshape(x.size(0), x.shape[1:].numel())
    flat_e = edge.reshape(edge.size(0), edge.shape[1:].numel())
    gathered = flat_x[indices.long()]
    degree = (indptr[1:] - indptr[:-1]).long()
    dst = torch.repeat_interleave(torch.arange(rows, device=x.device), degree)
    if x.dtype == torch.float16:
        messages = (gathered.float() * flat_e.float()).half().float()
        result = torch.zeros((rows, flat_x.size(1)), dtype=torch.float32,
                             device=x.device).index_add_(0, dst, messages)
        return result.half().reshape((rows,) + feature_shape)
    messages = gathered * flat_e
    result = torch.zeros((rows, flat_x.size(1)), dtype=flat_x.dtype,
                         device=x.device).index_add_(0, dst, messages)
    return result.reshape((rows,) + feature_shape)

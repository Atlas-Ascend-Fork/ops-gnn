# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Pure PyTorch CPU reference for segmented matrix multiplication."""

import torch


def _lengths(seglen_a: torch.Tensor, rows: int) -> torch.Tensor:
    lengths = seglen_a.detach().to("cpu", torch.int64).reshape(-1)
    total = int(lengths.sum())
    if total != rows:
        raise ValueError(f"seglen_a sums to {total}, expected {rows}")
    return lengths


def segment_mm_reference(a, b, seglen_a, b_trans=False):
    a_cpu = a.detach().cpu()
    b_cpu = b.detach().cpu()
    lengths = _lengths(seglen_a, a_cpu.shape[0])
    n = b_cpu.shape[1] if b_trans else b_cpu.shape[2]
    out = a_cpu.new_zeros((a_cpu.shape[0], n))
    offset = 0
    for r in range(b_cpu.shape[0]):
        count = int(lengths[r])
        if count:
            rhs = b_cpu[r].t() if b_trans else b_cpu[r]
            out[offset:offset + count] = a_cpu[offset:offset + count] @ rhs
        offset += count
    return out

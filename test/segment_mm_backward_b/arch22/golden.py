# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Pure PyTorch CPU reference for the segmented right-operand gradient."""

import torch


def _lengths(seglen_a: torch.Tensor, rows: int) -> torch.Tensor:
    lengths = seglen_a.detach().to("cpu", torch.int64).reshape(-1)
    total = int(lengths.sum())
    if total != rows:
        raise ValueError(f"seglen_a sums to {total}, expected {rows}")
    return lengths


def segment_mm_backward_b_reference(a, d_c, seglen_a):
    a_cpu = a.detach().cpu()
    dc_cpu = d_c.detach().cpu()
    lengths = _lengths(seglen_a, a_cpu.shape[0])
    n = a_cpu.shape[1]
    m = dc_cpu.shape[1]
    out = a_cpu.new_zeros((lengths.numel(), n, m))
    offset = 0
    for r in range(lengths.numel()):
        count = int(lengths[r])
        if count:
            out[r] = a_cpu[offset:offset + count].t() @ dc_cpu[offset:offset + count]
        offset += count
    return out

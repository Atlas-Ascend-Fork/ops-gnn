# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Pure PyTorch CPU reference for GatherMM (no ops_gnn import)."""

import torch


def _rows(idx: torch.Tensor, length: int) -> torch.Tensor:
    """Return idx as an int64 CPU tensor; None -> arange(length)."""
    if idx is None:
        return torch.arange(length, dtype=torch.int64)
    return idx.detach().to("cpu", torch.int64).reshape(-1)


def gather_mm_reference(a, b, idx_a=None, idx_b=None):
    a_cpu = a.detach().cpu()
    b_cpu = b.detach().cpu()
    rows_a = _rows(idx_a, a_cpu.shape[0])
    rows_b = _rows(idx_b, a_cpu.shape[0])
    return torch.einsum("mk,mkn->mn",
                        a_cpu.index_select(0, rows_a),
                        b_cpu.index_select(0, rows_b))

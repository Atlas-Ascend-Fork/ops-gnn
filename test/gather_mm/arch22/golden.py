# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""纯 PyTorch CPU 参考实现（不依赖 ops_gnn）。"""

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


def _num_c(idx_c, m, num_c):
    if num_c is not None:
        return int(num_c)
    if idx_c is None:
        return int(m)
    idx_c = idx_c.detach().to("cpu", torch.int64).reshape(-1)
    if idx_c.numel() == 0:
        return 0
    return int(idx_c.max().item()) + 1


def gather_mm_scatter_k1_reference(a, b, idx_a=None, idx_b=None,
                                   idx_c=None, num_c=None):
    a_cpu = a.detach().cpu()
    b_cpu = b.detach().cpu()
    m = a_cpu.shape[0]
    rows_a = _rows(idx_a, m)
    rows_b = _rows(idx_b, m)
    targets = _rows(idx_c, m)
    out = torch.zeros((_num_c(idx_c, m, num_c), b_cpu.shape[2]),
                      dtype=a_cpu.dtype)
    per_row = torch.einsum("mk,mkn->mn",
                           a_cpu.index_select(0, rows_a),
                           b_cpu.index_select(0, rows_b))
    out.index_add_(0, targets, per_row)
    return out


def gather_mm_scatter_k2_reference(a, b, idx_a=None, idx_b=None,
                                   idx_c=None, num_c=None):
    a_cpu = a.detach().cpu()
    b_cpu = b.detach().cpu()
    m = a_cpu.shape[0]
    rows_a = _rows(idx_a, m)
    rows_b = _rows(idx_b, m)
    targets = _rows(idx_c, m)
    out = torch.zeros((_num_c(idx_c, m, num_c), a_cpu.shape[1], b_cpu.shape[1]),
                      dtype=a_cpu.dtype)
    per_row = torch.einsum("mk,mn->mkn",
                           a_cpu.index_select(0, rows_a),
                           b_cpu.index_select(0, rows_b))
    out.index_add_(0, targets, per_row)
    return out

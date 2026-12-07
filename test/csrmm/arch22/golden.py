# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent CPU reference for CSRMM (no ops_gnn import required).

``C = A @ B`` with A (m x k) and B (k x n) in CSR. The output keeps the
structural union of the reached B columns (explicit zeros preserved) with every
row sorted ascending. Values accumulate in float32 in A-then-B arrival order
(FP16 inputs are promoted) and are cast back to the input value dtype.
"""
import numpy as np
import torch


def _accumulate_row(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w, row):
    """Column -> value map for one output row (arrival-order FP32 sums)."""
    acc = {}
    for u in range(int(a_ptr[row]), int(a_ptr[row + 1])):
        w = int(a_idx[u])
        va = np.float32(a_w[u])
        for v in range(int(b_ptr[w]), int(b_ptr[w + 1])):
            col = int(b_idx[v])
            prod = np.float32(va * np.float32(b_w[v]))
            acc[col] = np.float32(acc[col] + prod) if col in acc else prod
    return acc


def csrmm_reference(a_indptr, a_indices, a_weights, b_indptr, b_indices,
                    b_weights):
    a_ptr = a_indptr.detach().cpu().tolist()
    a_idx = a_indices.detach().cpu().tolist()
    b_ptr = b_indptr.detach().cpu().tolist()
    b_idx = b_indices.detach().cpu().tolist()
    a_w = a_weights.detach().cpu().numpy().astype(np.float32)
    b_w = b_weights.detach().cpu().numpy().astype(np.float32)

    num_rows = len(a_ptr) - 1
    c_ptr = [0]
    c_cols = []
    c_vals = []
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        for row in range(num_rows):
            acc = _accumulate_row(a_ptr, a_idx, a_w, b_ptr, b_idx, b_w, row)
            cols = sorted(acc)
            c_cols.extend(cols)
            c_vals.extend(float(acc[col]) for col in cols)
            c_ptr.append(len(c_cols))

    c_indptr = torch.tensor(c_ptr, dtype=a_indptr.dtype)
    c_indices = torch.tensor(c_cols, dtype=a_indices.dtype)
    c_weights = torch.tensor(
        np.array(c_vals, dtype=np.float32), dtype=a_weights.dtype)
    return c_indptr, c_indices, c_weights

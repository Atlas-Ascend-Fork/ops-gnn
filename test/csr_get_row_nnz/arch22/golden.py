# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Pure PyTorch CPU reference for CSR row entry counts."""

import torch


def csr_get_row_nnz_reference(indptr: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    bounds = indptr.detach().to("cpu", torch.int64)
    ids = rows.detach().to("cpu", torch.int64)
    num_rows = bounds.numel() - 1
    out = torch.empty_like(ids)
    for i, row in enumerate(ids.tolist()):
        out[i] = int(bounds[row + 1] - bounds[row]) if 0 <= row < num_rows else 0
    return out.to(rows.dtype)

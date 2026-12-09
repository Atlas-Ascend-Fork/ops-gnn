/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <optional>

#include <torch/extension.h>

namespace opsgnn {

// Resolve the data of a list of (row, col) queries against a CSR matrix.
//
// For every pair the operator scans the row range [indptr[row], indptr[row + 1])
// and returns the first entry whose column equals `col`, matching the DGL
// `CSRGetData` contract for duplicate edges. `rows` and `cols` must have the
// same length, or one of them may hold a single id that is broadcast.
//
// `data`, when given, holds one value per stored entry and selects the output
// dtype; otherwise the result is the global edge id of every hit. Requests that
// do not match, and rows outside [0, numRows), receive `fillValue`. The number
// of returned elements is max(len(rows), len(cols)); an empty query side yields
// an empty result.
torch::Tensor CsrGetData(const torch::Tensor& indptr, const torch::Tensor& indices,
                         const torch::Tensor& rows, const torch::Tensor& cols,
                         const std::optional<torch::Tensor>& data, double fillValue);

}  // namespace opsgnn

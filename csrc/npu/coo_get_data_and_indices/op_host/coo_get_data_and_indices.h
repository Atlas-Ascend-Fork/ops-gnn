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

#include <c10/util/Optional.h>
#include <torch/extension.h>

#include <vector>

namespace opsgnn {

// DGL `COOGetDataAndIndices` on Ascend NPU: every matching (row, col, data)
// entry, in query order then COO order. A size-1 rows/cols side broadcasts.
// Non-empty data replaces the edge index with the matched value.
std::vector<torch::Tensor> coo_get_data_and_indices(const torch::Tensor& row, const torch::Tensor& col,
                                                    const torch::Tensor& rows, const torch::Tensor& cols,
                                                    const c10::optional<torch::Tensor>& data = c10::nullopt);

}  // namespace opsgnn

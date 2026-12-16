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

#include <torch/extension.h>

namespace opsgnn {

// DGL `COOIsNonZero` on Ascend NPU: 1 when the matching (row, col) edge exists,
// 0 otherwise. rows/cols broadcast when either side has length 1.
torch::Tensor coo_is_nonzero(const torch::Tensor& row, const torch::Tensor& col, const torch::Tensor& rows,
                             const torch::Tensor& cols);

}  // namespace opsgnn

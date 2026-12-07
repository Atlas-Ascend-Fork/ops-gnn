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

// Same semantics as DGL's aten::IndexSelect(NDArray array, IdArray index):
// gather along the flattened leading dimension and return a 1-D result.
torch::Tensor index_select(torch::Tensor src, torch::Tensor index);

// Same semantics as DGL's aten::IndexSelect(NDArray array, int64_t index):
// read one element of a 1-D source into a 0-dim CPU tensor.
torch::Tensor index_select_scalar(torch::Tensor src, int64_t index);

}  // namespace opsgnn

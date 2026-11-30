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
#include <cstdint>
#include <string>
#include <torch/extension.h>

namespace opsgnn {

// dst[i] = (lhs[i] <op> scalar) ? 1 : 0, with the element dtype of `lhs`.
// `op` is one of "lt", "gt", "le", "ge", "eq", "ne"; `lhs` must be a 1-D NPU
// int32/int64 tensor. Launches asynchronously on the current NPU stream.
torch::Tensor binary_elewise_l(torch::Tensor lhs, int64_t scalar, const std::string &op);

}  // namespace opsgnn

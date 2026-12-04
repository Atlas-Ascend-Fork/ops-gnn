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
#include <optional>

namespace opsgnn {

// out[dst, :] = sum_{e in N(dst)} x[src_e, :] * edge[e, :]
torch::Tensor SpmmMulSumCsr(const torch::Tensor& indptr,
                            const torch::Tensor& indices,
                            const torch::Tensor& x,
                            const torch::Tensor& edge,
                            const std::optional<torch::Tensor>& out);

}  // namespace opsgnn

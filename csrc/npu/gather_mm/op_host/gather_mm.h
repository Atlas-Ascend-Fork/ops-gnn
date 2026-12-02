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

// C[r, :] = A[idx_a[r], :] @ B[idx_b[r], :, :]   (B is 3-D)
torch::Tensor GatherMm(const torch::Tensor& a, const torch::Tensor& b,
                       const std::optional<torch::Tensor>& idx_a,
                       const std::optional<torch::Tensor>& idx_b,
                       const std::optional<torch::Tensor>& out);

// B 3-D: C[idx_c[r], :] += A[idx_a[r], :] @ B[idx_b[r], :, :]
// B 2-D: C[idx_c[r], :, :] += outer(A[idx_a[r], :], B[idx_b[r], :])
torch::Tensor GatherMmScatter(const torch::Tensor& a, const torch::Tensor& b,
                              const std::optional<torch::Tensor>& idx_a,
                              const std::optional<torch::Tensor>& idx_b,
                              const std::optional<torch::Tensor>& idx_c,
                              std::optional<int64_t> num_c,
                              const std::optional<torch::Tensor>& out);

}  // namespace opsgnn

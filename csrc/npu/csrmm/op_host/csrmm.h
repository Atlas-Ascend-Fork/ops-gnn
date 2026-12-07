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
#include <vector>

namespace opsgnn {

// Sparse-sparse CSR matrix multiplication: C = A @ B where A is (m x k) CSR
// and B is (k x n) CSR. C keeps the structural union of the reached B columns
// (explicit zeros preserved) with rows sorted in ascending column order.
// Returns {c_indptr, c_indices, c_weights}.
std::vector<torch::Tensor> Csrmm(const torch::Tensor& aIndptr,
                                 const torch::Tensor& aIndices,
                                 const torch::Tensor& aWeights,
                                 const torch::Tensor& bIndptr,
                                 const torch::Tensor& bIndices,
                                 const torch::Tensor& bWeights,
                                 const std::optional<int64_t>& numCols);

}  // namespace opsgnn

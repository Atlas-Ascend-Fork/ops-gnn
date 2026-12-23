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

#include <tuple>

namespace opsgnn {

// Samples neighbors of `idx` from the CSR graph `(rowptr, col)` and returns
// `(out_rowptr, out_col, n_id, e_id)` on the input NPU device. The first
// `idx.numel()` entries of `n_id` equal `idx`; remaining unique sampled target
// nodes follow in ascending original node id order.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> sample_adj_npu(
    const torch::Tensor& rowptr,
    const torch::Tensor& col,
    const torch::Tensor& idx,
    int64_t num_neighbors,
    bool replace,
    int64_t seed);

}  // namespace opsgnn

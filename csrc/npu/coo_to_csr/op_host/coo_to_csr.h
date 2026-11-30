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
#include <tuple>

#include <torch/extension.h>

namespace opsgnn {

// Convert the (numRows x numCols) COO matrix described by `row`/`col` (and an
// optional per-edge `data`) into CSR.
//
// `row` and `col` must be 1-D NPU tensors of the same int32/int64 dtype; `data`,
// when given, must match that dtype and the edge count. The row ids must lie in
// [0, numRows). Edges that share a row keep their input order, so the result is
// deterministic and independent of the number of AI cores.
//
// Returns `(indptr, indices, data)` of shapes (numRows + 1, nnz, nnz), all on the
// same NPU and dtype as `row`. Without an input `data` the output data is the
// global edge id of every entry. Empty rows produce no entry; `nnz == 0` yields
// an all-zero indptr.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> CooToCsr(const torch::Tensor& row,
                                                                const torch::Tensor& col,
                                                                int64_t numRows,
                                                                const std::optional<torch::Tensor>& data);

}  // namespace opsgnn

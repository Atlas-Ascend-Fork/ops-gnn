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

// Segmented matrix multiplication.
//
// `a` is the concatenation of R row blocks, `b` holds one right operand per
// block and `seglen_a[r]` is the row count of block r. Consecutive blocks are
// multiplied independently and the results are concatenated again::
//
//   C[0:L0]       = a[0:L0]       @ b[0]
//   C[L0:L0+L1]   = a[L0:L0+L1]   @ b[1]
//   ...
//
// Inputs:
//   a        [N, k]      float32, NPU
//   b        [R, k, n]   float32, same device  (b_trans == false)
//            [R, n, k]   float32, same device  (b_trans == true, b[r] used transposed)
//   seglen_a [R]         int32 or int64, non-negative, on the CPU or the same NPU,
//                        sum(seglen_a) must equal N
//   out      [N, n]      optional pre-allocated output, must not alias an input
//
// Returns `[N, n]` float32 on the input device. Rows of a zero-length block and
// the whole result for `k == 0` are zeros.
torch::Tensor SegmentMm(const torch::Tensor& a, const torch::Tensor& b,
                        const torch::Tensor& seglen_a, bool b_trans,
                        const std::optional<torch::Tensor>& out);

}  // namespace opsgnn

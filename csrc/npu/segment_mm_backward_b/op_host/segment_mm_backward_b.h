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

// Gradient of the segmented product with respect to the right operands.
//
// `a` and `d_c` hold the concatenation of R row blocks, and `seglen_a[r]` is the
// row count of block r. Segment r contributes the outer product sum
//
//   dB[r] = a[off:off+len]^T @ d_c[off:off+len]      (dB[r] is [n, m])
//
// so the result stacks R matrices of size n x m:
//
//   a        [N, n]   float32, NPU
//   d_c      [N, m]   float32, same device
//   seglen_a [R]      int32 or int64, non-negative, on the CPU or the same NPU,
//                     sum(seglen_a) must equal N
//   out      [R, n, m] optional pre-allocated output, must not alias an input
//
// Returns `[R, n, m]` float32 on the input device. Segments without rows (and
// the whole result for `N == 0`) are zeros.
torch::Tensor SegmentMmBackwardB(const torch::Tensor& a, const torch::Tensor& d_c,
                                 const torch::Tensor& seglen_a,
                                 const std::optional<torch::Tensor>& out);

}  // namespace opsgnn

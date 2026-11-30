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
#include <ATen/ATen.h>
#include <tuple>

namespace opsgnn {

// Sparse addition of two coalesced COO matrices on Ascend A2/A3 and Ascend 950.
//
// ``indexA``/``indexB`` are int64 COO indices of shape ``[2, nnz]``; the values
// are 1-D and share one floating dtype. The result is ``A + alpha * B`` as a
// coalesced COO tensor in row-major, column-ascending order: the output pattern
// is the union of both patterns, a coordinate present in both operands holds
// ``valueA + alpha * valueB``, and a coordinate whose weights cancel to zero is
// kept as a structural zero.
std::tuple<at::Tensor, at::Tensor> SpaddForward(at::Tensor indexA, at::Tensor valueA,
                                                at::Tensor indexB, at::Tensor valueB, int64_t rows,
                                                int64_t cols, double alpha);

}  // namespace opsgnn

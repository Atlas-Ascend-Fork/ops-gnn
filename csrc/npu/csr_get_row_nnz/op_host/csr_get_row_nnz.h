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

// Number of stored entries of every requested CSR row.
//
//   out[i] = indptr[row + 1] - indptr[row]    when 0 <= rows[i] < numRows
//   out[i] = 0                                otherwise
//
// `indptr` is the 1-D boundary array of the matrix (numRows + 1 entries) and
// `rows` the requested row ids; both are int32 or int64, live on the same NPU
// device and must share one dtype. The result has the dtype of `rows` and the
// same length.
torch::Tensor CsrGetRowNnz(const torch::Tensor& indptr, const torch::Tensor& rows);

}  // namespace opsgnn

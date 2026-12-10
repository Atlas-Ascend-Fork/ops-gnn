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

// Return the stored values of a list of CSR rows, concatenated in `rows` order.
//
// `indptr` holds the numRows + 1 row boundaries and `indices` the stored
// columns; both are 1-D int32/int64 tensors on the NPU with the same dtype.
// `rows` holds the requested row ids with that same dtype: ids may repeat, be
// unsorted, or fall outside [0, numRows), in which case they contribute no
// entry. Rows are appended in the order of `rows`, so the result is exactly the
// row-wise concatenation of the selected rows rather than the whole matrix.
//
// `data`, when given, holds one value per stored entry and selects the output
// dtype; any real dtype with 1, 2, 4 or 8 byte elements is accepted. Without it
// the result is the global edge id of every selected entry, in the index dtype.
// The output length is the sum of the selected row lengths, so the call reads
// that total back from the device once to size the result.
torch::Tensor CsrGetRowData(const torch::Tensor& indptr, const torch::Tensor& indices,
                            const torch::Tensor& rows,
                            const std::optional<torch::Tensor>& data);

}  // namespace opsgnn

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

// Slice a contiguous row range [start, end) out of a CSR matrix.
//
// `indptr` holds the numRows + 1 row boundaries and `indices` the edge columns;
// both are 1-D int32/int64 tensors on the NPU with the same dtype. `data`, when
// given, holds one value per stored entry with the same dtype. The result is a
// CSR of (end - start) rows whose boundary array is shifted by indptr[start];
// `indices` and supplied `data` are sliced after making them contiguous.
//
// Returns `(indptr, indices, data)`; without an input `data` the output data is
// the global edge id of every entry (the same convention as coo_to_csr).
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> CsrSliceRowsRange(
    const torch::Tensor& indptr, const torch::Tensor& indices, int64_t start, int64_t end,
    const std::optional<torch::Tensor>& data);

// Slice an arbitrary row list out of a CSR matrix.
//
// Rows are concatenated in the order of `rows`; repeated ids are allowed and ids
// outside [0, numRows) contribute no entry. `indptr`, `indices`, `rows` and the
// optional `data` live on the same NPU and share one int32/int64 dtype.
//
// Returns `(indptr, indices, data)` of shapes (len(rows) + 1, nnz, nnz); without
// an input `data` the output data is the global edge id of every entry.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> CsrSliceRows(
    const torch::Tensor& indptr, const torch::Tensor& indices, const torch::Tensor& rows,
    const std::optional<torch::Tensor>& data);

}  // namespace opsgnn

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

// Resolve every stored entry that matches a list of (row, col) queries against a
// CSR matrix.
//
// For every pair the operator returns the global edge id and the stored value of
// each entry in [indptr[row], indptr[row + 1]) whose column equals `col`, in
// storage order. This is an ops_gnn extension that returns (edge ids, values); it
// is not the three-array DGL `CSRGetDataAndIndices`, though it keeps the same
// duplicate-edge semantics. `rows` and `cols` must have the same length, or
// exactly one of them may hold a single id that is broadcast.
//
// `data`, when given, holds one value per stored entry and selects the dtype of
// the second result; any real dtype with 1, 2, 4 or 8 byte elements is accepted,
// while complex types are rejected. Without it the second result repeats the edge
// ids in the index dtype. Requests without a matching entry, and rows outside
// [0, numRows), contribute nothing instead of raising (the DGL reference rejects
// out-of-range rows and columns).
//
// The two results are parallel arrays in query order: an element belongs to the
// first query whose match list still has an unseen entry, so the pairs of the
// i-th query are adjacent and the query order is preserved. Both lengths are the
// total number of matches, which the call reads back from the device once.
std::tuple<torch::Tensor, torch::Tensor> CsrGetDataAndIndices(
    const torch::Tensor& indptr, const torch::Tensor& indices, const torch::Tensor& rows,
    const torch::Tensor& cols, const std::optional<torch::Tensor>& data);

}  // namespace opsgnn

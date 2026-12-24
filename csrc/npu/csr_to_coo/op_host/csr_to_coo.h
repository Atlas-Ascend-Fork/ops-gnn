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

// Convert an (N, M) CSR matrix into COO form on Ascend 950.
//
// `indptr` holds the N + 1 row boundaries, `indices` the E stored column ids
// and `data` the optional per-entry values. `dataAsOrder=false` expands every
// edge position to its row id and returns `indices` / `data` unchanged (zero
// copy). `dataAsOrder=true` uses `data` as the destination slot of every edge
// and returns the reordered (row, col) pair with an empty data array; when
// `data` is absent this falls back to the plain conversion, matching DGL's
// `CSRToCOO(csr, data_as_order)`.
//
// Returns `(row, col, data)`; the third element is `nullopt` when the input
// carries no values or when `dataAsOrder` consumes them.
std::tuple<torch::Tensor, torch::Tensor, std::optional<torch::Tensor>> CsrToCoo(
    const torch::Tensor& indptr, const torch::Tensor& indices,
    const std::optional<torch::Tensor>& data, bool dataAsOrder);

}  // namespace opsgnn

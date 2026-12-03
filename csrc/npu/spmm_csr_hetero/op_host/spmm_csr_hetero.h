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
#include <string>
#include <torch/extension.h>

namespace opsgnn {

// Heterogeneous CSR SpMM: aggregate every relation of a heterogeneous graph in
// one launch. Relations are concatenated edge-type-major; ``indices`` holds
// source ids local to the relation's source node type and the kernel adds
// ``node_ptr[rel_src_type[r]]`` while it walks the segment. ``lhs`` holds node
// features for copy_lhs and binary messages, edge features for copy_rhs, and
// ``rhs`` holds the edge features of a binary message.
torch::Tensor SpmmCsrHetero(const torch::Tensor& indptr, const torch::Tensor& indices,
                            const std::optional<torch::Tensor>& x,
                            const torch::Tensor& relPtr, const torch::Tensor& dstPtr,
                            const torch::Tensor& nodePtr, const torch::Tensor& relSrcType,
                            const std::string& op, const std::string& reduce,
                            const std::optional<torch::Tensor>& out,
                            const std::optional<torch::Tensor>& rhs,
                            const std::optional<double>& emptyValue = std::nullopt);

}  // namespace opsgnn

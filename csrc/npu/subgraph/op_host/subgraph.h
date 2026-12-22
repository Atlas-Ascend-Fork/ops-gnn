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

#include <tuple>

namespace opsgnn {

// Induced CSR subgraph in `nodes` order. Returns
// `(out_rowptr, out_col, out_eid, out_count)`. `out_col` and `out_eid` are
// allocated to the input edge capacity; `out_count[0]` receives the logical
// number of retained edges so the Python layer can narrow the outputs after
// the asynchronous kernel completes.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> subgraph_npu(
    const torch::Tensor& rowptr,
    const torch::Tensor& col,
    const torch::Tensor& nodes);

}  // namespace opsgnn

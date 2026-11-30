/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gather_mm.h"
#include "gather_mm/op_kernel/arch22/gather_mm_k1.h"
#include "gather_mm/op_kernel/arch22/gather_mm_writeback_aiv.h"

#define OPSGNN_ENABLE_GATHER_MM_HOST
#include "common/gather_mm/gather_mm_utils.h"

namespace opsgnn {

torch::Tensor GatherMm(const torch::Tensor& a, const torch::Tensor& b,
                       const std::optional<torch::Tensor>& idx_a,
                       const std::optional<torch::Tensor>& idx_b,
                       const std::optional<torch::Tensor>& out)
{
    return ops_gnn::gather_mm::RunGatherMm(a, b, idx_a, idx_b, out,
                                           "gather_mm", GatherMmK1,
                                           GatherMmWritebackAiv);
}

}  // namespace opsgnn

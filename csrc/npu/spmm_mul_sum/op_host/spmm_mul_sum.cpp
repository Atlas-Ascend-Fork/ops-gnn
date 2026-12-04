/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "spmm_mul_sum.h"
#include "spmm_mul_sum/op_kernel/arch22/bspmm_mul_sum.h"
#include "spmm_mul_sum/op_kernel/arch22/spmm_mul_sum.h"

#define OPSGNN_ENABLE_SPMM_HOST
#include "common/spmm/spmm_mul_utils.h"

namespace opsgnn {

torch::Tensor SpmmMulSumCsr(const torch::Tensor& indptr,
                            const torch::Tensor& indices,
                            const torch::Tensor& x,
                            const torch::Tensor& edge,
                            const std::optional<torch::Tensor>& out)
{
    return ops_gnn::sparse::RunSpmmMul(indptr, indices, x, edge, out,
                                       "spmm_mul_sum_csr", SpmmMulSum,
                                       BspmmMulSum);
}

}  // namespace opsgnn

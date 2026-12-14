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

#include <cstdint>

// Reduction kinds of a COO SpMM.
static constexpr uint32_t SPMM_COO_REDUCE_SUM = 0;
static constexpr uint32_t SPMM_COO_REDUCE_MAX = 1;
static constexpr uint32_t SPMM_COO_REDUCE_MIN = 2;

// Message operators of a COO SpMM.
static constexpr uint32_t SPMM_COO_MSG_ADD = 0;
static constexpr uint32_t SPMM_COO_MSG_SUB = 1;
static constexpr uint32_t SPMM_COO_MSG_MUL = 2;
static constexpr uint32_t SPMM_COO_MSG_DIV = 3;
static constexpr uint32_t SPMM_COO_MSG_COPY_LHS = 4;
static constexpr uint32_t SPMM_COO_MSG_COPY_RHS = 5;

// Feature dtypes.
static constexpr uint32_t SPMM_COO_DTYPE_FP32 = 0;
static constexpr uint32_t SPMM_COO_DTYPE_FP16 = 1;

// Tiling shared by host and kernel. All fields are uint32 so the host can copy
// one contiguous int32 tensor to the device.
struct SpmmCooTilingData {
    uint32_t numDstRows;     // number of destination nodes (rows of out)
    uint32_t numSrcRows;     // number of source nodes (rows of the lhs feature)
    uint32_t featureWidth;   // flattened feature width (batch * dim)
    uint32_t nonZeroCount;   // number of COO edges
    uint32_t reduce;         // SPMM_COO_REDUCE_*
    uint32_t message;        // SPMM_COO_MSG_*
    uint32_t hasEdgeIds;     // 0: edge id is the CSR slot index, 1: read edgeIds
    uint32_t argFlags;       // bit0: write argX, bit1: write argY
    uint32_t ubBytes;        // total UB bytes of one vector core
    uint32_t dtype;          // SPMM_COO_DTYPE_*
};

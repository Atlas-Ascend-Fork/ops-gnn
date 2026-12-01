/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Mode codes and the shape descriptor shared by the arch35 SpMM host pipeline
// and its kernel. The header is plain C++ so both sides include it.
#pragma once
#include <cstdint>

namespace opsgnn {

constexpr int32_t SPMM_CSR_REDUCE_SUM = 0;
constexpr int32_t SPMM_CSR_REDUCE_MEAN = 1;
constexpr int32_t SPMM_CSR_REDUCE_MIN = 2;
constexpr int32_t SPMM_CSR_REDUCE_MAX = 3;

constexpr int32_t SPMM_CSR_COPY_LHS = 0;
constexpr int32_t SPMM_CSR_COPY_RHS = 1;
constexpr int32_t SPMM_CSR_ADD = 2;
constexpr int32_t SPMM_CSR_SUB = 3;
constexpr int32_t SPMM_CSR_MUL = 4;
constexpr int32_t SPMM_CSR_DIV = 5;

// SIMT threads per AIV block. One thread owns one output element.
constexpr int32_t SPMM_CSR_THREADS = 512;

// Feature tensors are item-major: the item axis is the source row for an
// unweighted message and the edge for a weighted one. Every middle dimension is
// flattened into ``batches``, so a rank-2 input has one batch and a rank-3 or
// higher input keeps its trailing feature axis. ``lhsBatches``/``lhsFeatures``
// and their rhs counterparts are the operand extents after flattening; a value
// of one broadcasts over that axis.
//
// ``edges`` is intentionally not stored: the edge range of row ``r`` is
// ``ptr[r + 1] - ptr[r]``. Five 64-bit VF pointers plus this struct must stay
// within the 28 x 32-bit SIMT parameter limit, so the struct may use at most
// 18 words (72 bytes).
struct SpmmCsrShape {
    int64_t rows;
    int64_t batches;
    int64_t features;
    int64_t lhsBatches;
    int64_t lhsFeatures;
    int64_t rhsBatches;
    int64_t rhsFeatures;
    float emptyValue;  // value of a row without edges under min/max
    int32_t reduce;
    int32_t message;
};

static_assert(sizeof(SpmmCsrShape) <= 18 * sizeof(int32_t),
              "SpmmCsrShape plus five VF pointers must fit the 28 x 32-bit limit");

}  // namespace opsgnn

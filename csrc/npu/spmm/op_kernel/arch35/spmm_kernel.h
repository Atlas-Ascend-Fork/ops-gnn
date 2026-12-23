/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Ascend 950 (arch35) CSR SpMM: one SIMT thread owns one output element.
//
// The output element of row ``r``, flattened batch ``b`` and feature ``k``
// reduces the messages of the CSR range ``[ptr[r], ptr[r + 1])``:
//
//   copy_lhs: x[col[e], b, k]      copy_rhs: x[e, b, k]
//   add/sub/mul/div: the lhs message combined with the rhs edge feature
//
// The accumulator follows the input dtype: float32 stays float32, and float16
// rounds after every addition, which keeps the sum and mean results bit for bit
// equal to the A2/A3 kernel and to the CPU reference. Rows without edges reduce
// to zero; for min/max a NaN message wins over every finite value, matching
// ``torch.max``/``torch.min`` and the arch22 NaN repair pass.
#pragma once
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "common/simt_utils.h"

#include "spmm_tiling.h"

namespace opsgnn {
namespace spmm_csr_detail {

// cp.async is unavailable here, so the message of one edge is read directly
// from global memory; the caller passes the already offset-corrected indexes.
template <typename T>
__simt_callee__ __aicore__ inline T MessageValue(__gm__ const T* lhs, __gm__ const T* rhs,
                                                 int64_t lhsOffset, int64_t rhsOffset,
                                                 int32_t message)
{
    if (message == SPMM_CSR_COPY_LHS) {
        return lhs[lhsOffset];
    }
    if (message == SPMM_CSR_COPY_RHS) {
        return rhs[rhsOffset];
    }
    const float left = opsgnn::simt::ToFloat(lhs[lhsOffset]);
    const float right = opsgnn::simt::ToFloat(rhs[rhsOffset]);
    if (message == SPMM_CSR_ADD) {
        return opsgnn::simt::FromFloat<T>(left + right);
    }
    if (message == SPMM_CSR_SUB) {
        return opsgnn::simt::FromFloat<T>(left - right);
    }
    if (message == SPMM_CSR_MUL) {
        return opsgnn::simt::FromFloat<T>(left * right);
    }
    return opsgnn::simt::FromFloat<T>(left / right);
}

}  // namespace spmm_csr_detail

// One output element: reduce the messages of the CSR range of `row`. `lhsInner`
// and `rhsInner` already select the (broadcast) batch/feature element, while
// `lhsRow`/`rhsRow` are the per-source and per-edge strides.
template <typename T, typename I>
__simt_callee__ __aicore__ inline T ReduceRow(__gm__ const int64_t* ptr, __gm__ const int64_t* col,
                                              __gm__ const T* lhs, __gm__ const T* rhs,
                                              SpmmCsrShape shape, I row, I lhsRow, I rhsRow,
                                              I lhsInner, I rhsInner)
{
    using namespace spmm_csr_detail;
    const I begin = static_cast<I>(ptr[row]);
    const I end = static_cast<I>(ptr[row + 1]);
    T acc = opsgnn::simt::FromFloat<T>(0.0f);
    T nanValue = acc;
    bool seen = false;
    bool hasNan = false;
    for (I edge = begin; edge < end; ++edge) {
        const I source = shape.message == SPMM_CSR_COPY_RHS ? edge : static_cast<I>(col[edge]);
        const T value = MessageValue<T>(lhs, rhs, static_cast<int64_t>(source) * lhsRow + lhsInner,
                                        static_cast<int64_t>(edge) * rhsRow + rhsInner,
                                        shape.message);
        const float valueF = opsgnn::simt::ToFloat(value);
        if (shape.reduce == SPMM_CSR_REDUCE_SUM || shape.reduce == SPMM_CSR_REDUCE_MEAN) {
            acc = opsgnn::simt::FromFloat<T>(opsgnn::simt::ToFloat(acc) + valueF);
            seen = true;
        } else if (valueF != valueF) {
            if (!hasNan) {
                nanValue = value;
                hasNan = true;
            }
        } else if (!seen ||
                   (shape.reduce == SPMM_CSR_REDUCE_MAX ? valueF > opsgnn::simt::ToFloat(acc)
                                                        : valueF < opsgnn::simt::ToFloat(acc))) {
            acc = value;
            seen = true;
        }
    }
    if (shape.reduce == SPMM_CSR_REDUCE_MEAN) {
        return end > begin ? opsgnn::simt::FromFloat<T>(opsgnn::simt::ToFloat(acc) / static_cast<float>(end - begin))
                           : opsgnn::simt::FromFloat<T>(0.0f);
    }
    if (shape.reduce == SPMM_CSR_REDUCE_SUM) {
        return acc;
    }
    return hasNan ? nanValue
                  : (seen ? acc : opsgnn::simt::FromFloat<T>(shape.emptyValue));
}

// ``I`` is int32 when every flattened offset fits int32 (chosen on the host)
// and int64 otherwise, so the inner loop stays narrow for ordinary graphs.
// The VF parameter block is five 64-bit pointers plus SpmmCsrShape; the shape
// deliberately stores no ``edges`` field (row ranges come from ``ptr``), which
// keeps the block within the 28 x 32-bit SIMT limit.
template <typename T, typename I>
__simt_vf__ __aicore__ __launch_bounds__(SPMM_CSR_THREADS) void SpmmCsrCompute(
    __gm__ const int64_t* ptr, __gm__ const int64_t* col, __gm__ const T* lhs,
    __gm__ const T* rhs, __gm__ T* out, SpmmCsrShape shape)
{
    const I features = static_cast<I>(shape.features);
    const I batches = static_cast<I>(shape.batches);
    const I lhsRow = static_cast<I>(shape.lhsBatches) * static_cast<I>(shape.lhsFeatures);
    const I rhsRow = static_cast<I>(shape.rhsBatches) * static_cast<I>(shape.rhsFeatures);
    const I work = static_cast<I>(shape.rows) * batches * features;
    for (I id = opsgnn::simt::ThreadId<I>(); id < work;
         id += opsgnn::simt::ThreadStride<I>()) {
        const I feature = id % features;
        const I rowBatch = id / features;
        const I batch = rowBatch % batches;
        const I row = rowBatch / batches;
        const I lhsInner = (shape.lhsBatches == 1 ? I(0) : batch) *
                               static_cast<I>(shape.lhsFeatures) +
                           (shape.lhsFeatures == 1 ? I(0) : feature);
        const I rhsInner = (shape.rhsBatches == 1 ? I(0) : batch) *
                               static_cast<I>(shape.rhsFeatures) +
                           (shape.rhsFeatures == 1 ? I(0) : feature);
        out[id] = ReduceRow<T, I>(ptr, col, lhs, rhs, shape, row, lhsRow, rhsRow, lhsInner,
                                  rhsInner);
    }
}

}  // namespace opsgnn

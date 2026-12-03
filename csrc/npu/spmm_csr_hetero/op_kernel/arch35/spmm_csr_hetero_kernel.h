/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Ascend 950 (arch35) heterogeneous CSR SpMM: one SIMT thread owns one output
// element.
//
// The output is the concatenation of the relations: row ``row`` belongs to the
// relation whose ``[dst_ptr[r], dst_ptr[r + 1])`` window contains it, its edges
// live in ``indptr[rel_ptr[r] : rel_ptr[r + 1]]`` and every edge reads the
// source row ``node_ptr[rel_src_type[r]] + indices[e]``. The relation is located
// by a binary search over the (at most a few dozen) output row boundaries, so a
// single launch covers every relation.
//
// Messages and the accumulator are float32 for both feature dtypes; a float16
// input is rounded once when the output is written. Rows without edges reduce
// to zero; for min/max a NaN message wins over every finite value, matching
// ``torch.max``/``torch.min`` and the arch22 NaN repair pass.
#pragma once
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

#include "../common/spmm_csr_hetero_common.h"

namespace opsgnn {
namespace spmm_csr_hetero_detail {

constexpr int32_t HETERO_THREADS = 512;

template <typename I>
__simt_callee__ __aicore__ inline I ThreadId()
{
    return static_cast<I>(AscendC::Simt::GetBlockIdx()) *
               static_cast<I>(AscendC::Simt::GetThreadNum()) +
           static_cast<I>(AscendC::Simt::GetThreadIdx());
}

template <typename I>
__simt_callee__ __aicore__ inline I ThreadStride()
{
    return static_cast<I>(AscendC::Simt::GetBlockNum()) *
           static_cast<I>(AscendC::Simt::GetThreadNum());
}

template <typename T>
__simt_callee__ __aicore__ inline float ToFloat(T value)
{
    return static_cast<float>(value);
}

// One rounding to the kernel dtype when the result is written.
template <typename T>
__simt_callee__ __aicore__ inline T FromFloat(float value)
{
    return static_cast<T>(value);
}

// Message of one edge in float32. ``lhsRow`` is the source row for
// copy_lhs/binary messages and the edge for copy_rhs, which is why the host
// passes the edge features in the ``lhs`` slot for that message kind.
template <typename T>
__simt_callee__ __aicore__ inline float MessageValue(__gm__ const T* lhs, __gm__ const T* rhs,
                                                     int64_t lhsOffset, int64_t rhsOffset,
                                                     int32_t message)
{
    const float left = ToFloat(lhs[lhsOffset]);
    if (message == HETERO_MSG_COPY_LHS || message == HETERO_MSG_COPY_RHS) {
        return left;
    }
    const float right = ToFloat(rhs[rhsOffset]);
    if (message == HETERO_MSG_ADD) {
        return left + right;
    }
    if (message == HETERO_MSG_SUB) {
        return left - right;
    }
    if (message == HETERO_MSG_MUL) {
        return left * right;
    }
    return left / right;
}

template <typename I>
__simt_callee__ __aicore__ inline I RelationOf(__gm__ const I* dstPtr, I row, I relations)
{
    I low = 0;
    I high = relations;
    while (low + 1 < high) {
        const I middle = (low + high) / 2;
        if (dstPtr[middle] <= row) {
            low = middle;
        } else {
            high = middle;
        }
    }
    return low;
}

}  // namespace spmm_csr_hetero_detail

// One output element of one relation segment. ``rowStride`` is the flattened
// trailing stride of the feature arrays and ``inner`` selects the element.
template <typename T, typename I>
__simt_callee__ __aicore__ inline T ReduceRow(__gm__ const I* indptr, __gm__ const I* indices,
                                              __gm__ const I* relPtr, __gm__ const I* dstPtr,
                                              __gm__ const I* nodePtr, __gm__ const I* relSrcType,
                                              __gm__ const T* lhs, __gm__ const T* rhs,
                                              SpmmCsrHeteroTiling tiling, I row,
                                              int64_t rowStride, int64_t inner)
{
    using namespace spmm_csr_hetero_detail;
    const I relation = RelationOf<I>(dstPtr, row, static_cast<I>(tiling.relations));
    const I localRow = row - dstPtr[relation];
    // Relation r owns indptr[dst_ptr[r] + r ...] and indices[rel_ptr[r] ...].
    const I pointerBase = dstPtr[relation] + relation;
    const I edgeBase = relPtr[relation];
    const I begin = indptr[pointerBase + localRow];
    const I end = indptr[pointerBase + localRow + 1];
    const I sourceBase = nodePtr[relSrcType[relation]];
    float accumulator = 0.0F;
    float nanValue = 0.0F;
    bool seen = false;
    bool hasNan = false;
    for (I edge = begin; edge < end; ++edge) {
        const int64_t globalEdge = static_cast<int64_t>(edgeBase) + edge;
        const int64_t source = tiling.message == HETERO_MSG_COPY_RHS
                                   ? globalEdge
                                   : static_cast<int64_t>(sourceBase) + indices[globalEdge];
        const float value = MessageValue<T>(lhs, rhs, source * rowStride + inner,
                                           globalEdge * rowStride + inner, tiling.message);
        if (tiling.reduce == HETERO_REDUCE_SUM || tiling.reduce == HETERO_REDUCE_MEAN) {
            accumulator += value;
            seen = true;
        } else if (value != value) {
            if (!hasNan) {
                nanValue = value;
                hasNan = true;
            }
        } else if (!seen ||
                   (tiling.reduce == HETERO_REDUCE_MAX ? value > accumulator
                                                       : value < accumulator)) {
            accumulator = value;
            seen = true;
        }
    }
    if (tiling.reduce == HETERO_REDUCE_MEAN) {
        return end > begin ? FromFloat<T>(accumulator / static_cast<float>(end - begin))
                           : FromFloat<T>(0.0F);
    }
    if (tiling.reduce == HETERO_REDUCE_SUM) {
        return FromFloat<T>(accumulator);
    }
    return hasNan ? FromFloat<T>(nanValue)
                  : FromFloat<T>(seen ? accumulator : tiling.emptyValue);
}

template <typename T, typename I>
__simt_vf__ __aicore__ __launch_bounds__(spmm_csr_hetero_detail::HETERO_THREADS)
void SpmmCsrHeteroCompute(__gm__ const I* indptr, __gm__ const I* indices,
                          __gm__ const I* relPtr, __gm__ const I* dstPtr,
                          __gm__ const I* nodePtr, __gm__ const I* relSrcType,
                          __gm__ const T* lhs, __gm__ const T* rhs, __gm__ T* out,
                          SpmmCsrHeteroTiling tiling)
{
    using namespace spmm_csr_hetero_detail;
    const int64_t features = tiling.features;
    const int64_t work = tiling.rows * features;
    for (int64_t id = ThreadId<int64_t>(); id < work; id += ThreadStride<int64_t>()) {
        const int64_t feature = id % features;
        const int64_t row = id / features;
        const int64_t inner = feature;
        out[id] = ReduceRow<T, I>(indptr, indices, relPtr, dstPtr, nodePtr, relSrcType,
                                  lhs, rhs, tiling, static_cast<I>(row), features, inner);
    }
}

}  // namespace opsgnn

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Ordered two-way merge of the arch35 spadd kernels. The shared helpers and the
// count/scan kernels live in ``spadd_kernel.h``, which includes this header after
// them; keeping the two device headers separate holds each file below the
// 500-line file limit.
#pragma once
#include "common/simt_utils.h"
#include "../common/spadd_common.h"
#include "spadd_tiling.h"

template <typename T>
__simt_callee__ __aicore__ inline float SpaddToFloat(T value)
{
    return static_cast<float>(value);
}

template <typename T>
__simt_callee__ __aicore__ inline T SpaddFromFloat(float value)
{
    return static_cast<T>(value);
}

// One thread owns one output row. Both operand rows are sorted, so a single
// ordered walk emits the union: a coordinate present in both holds
// ``valueA + alpha * valueB``, and every emitted coordinate keeps its slot even
// when the weights cancel to zero. ``rowPtrOut`` is the prefix sum of the union
// counts, so the thread writes its row contiguously into the result.
template <typename T>
__simt_vf__ __aicore__ __launch_bounds__(SPADD_THREADS) void MergeRowsSimt(
    __gm__ const int32_t* rowPtrA, __gm__ const int32_t* colIndA, __gm__ const T* valA,
    __gm__ const int32_t* rowPtrB, __gm__ const int32_t* colIndB, __gm__ const T* valB,
    __gm__ const int32_t* rowPtrOut, __gm__ int64_t* indexC, __gm__ T* valueC, int32_t numRows,
    int32_t total, float alpha)
{
    const int64_t tid = opsgnn::simt::ThreadId<int64_t>();
    const int64_t stride = opsgnn::simt::ThreadStride<int64_t>();
    for (int64_t row = tid; row < numRows; row += stride) {
        int32_t i = rowPtrA[row];
        const int32_t iEnd = rowPtrA[row + 1];
        int32_t j = rowPtrB[row];
        const int32_t jEnd = rowPtrB[row + 1];
        int64_t dst = rowPtrOut[row];
        while (i < iEnd || j < jEnd) {
            const int32_t aCol = i < iEnd ? colIndA[i] : SPADD_MAX_COL;
            const int32_t bCol = j < jEnd ? colIndB[j] : SPADD_MAX_COL;
            int32_t col = 0;
            float value = 0.0F;
            if (aCol <= bCol) {
                col = aCol;
                value = SpaddToFloat<T>(valA[i]);
                if (aCol == bCol) {
                    value += alpha * SpaddToFloat<T>(valB[j]);
                    ++j;
                }
                ++i;
            } else {
                col = bCol;
                value = alpha * SpaddToFloat<T>(valB[j]);
                ++j;
            }
            indexC[dst] = row;
            indexC[total + dst] = static_cast<int64_t>(col);
            valueC[dst] = SpaddFromFloat<T>(value);
            ++dst;
        }
    }
}

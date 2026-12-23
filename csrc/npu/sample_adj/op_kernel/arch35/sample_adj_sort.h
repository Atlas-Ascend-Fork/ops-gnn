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

#include "kernel_operator.h"

namespace opsgnn {
namespace sample_adj_a35 {

using namespace AscendC;

__simt_callee__ __aicore__ inline bool PairGreater(int32_t c1, int32_t e1, int32_t c2, int32_t e2)
{
    return c1 > c2 || (c1 == c2 && e1 > e2);
}

__simt_callee__ __aicore__ inline void SwapRowPair(__gm__ int32_t* col, __gm__ int32_t* eid,
                                                   uint64_t a, uint64_t b)
{
    const int32_t ca = col[a];
    const int32_t ea = eid[a];
    col[a] = col[b];
    eid[a] = eid[b];
    col[b] = ca;
    eid[b] = ea;
}

__simt_callee__ __aicore__ inline void SiftDownRow(__gm__ int32_t* col, __gm__ int32_t* eid,
                                                   uint64_t root, uint64_t size)
{
    uint64_t left = root * 2 + 1;
    while (left < size) {
        uint64_t largest = root;
        if (PairGreater(col[left], eid[left], col[largest], eid[largest])) {
            largest = left;
        }
        const uint64_t right = left + 1;
        if (right < size && PairGreater(col[right], eid[right], col[largest], eid[largest])) {
            largest = right;
        }
        if (largest == root) {
            return;
        }
        SwapRowPair(col, eid, root, largest);
        root = largest;
        left = root * 2 + 1;
    }
}

__simt_callee__ __aicore__ inline void SortRow(__gm__ int32_t* col, __gm__ int32_t* eid,
                                               uint64_t len)
{
    if (len <= 1u) {
        return;
    }
    if (len <= 32u) {
        for (uint64_t i = 1; i < len; ++i) {
            const int32_t key_col = col[i];
            const int32_t key_eid = eid[i];
            uint64_t j = i;
            while (j > 0u && PairGreater(col[j - 1], eid[j - 1], key_col, key_eid)) {
                col[j] = col[j - 1];
                eid[j] = eid[j - 1];
                --j;
            }
            col[j] = key_col;
            eid[j] = key_eid;
        }
        return;
    }
    for (int64_t start = static_cast<int64_t>(len / 2) - 1; start >= 0; --start) {
        SiftDownRow(col, eid, static_cast<uint64_t>(start), len);
    }
    for (uint64_t end = len - 1; end > 0u; --end) {
        SwapRowPair(col, eid, 0u, end);
        SiftDownRow(col, eid, 0u, end);
    }
}

}  // namespace sample_adj_a35
}  // namespace opsgnn

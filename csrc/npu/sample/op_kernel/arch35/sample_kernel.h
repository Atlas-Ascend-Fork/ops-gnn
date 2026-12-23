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

// Uniform neighbor sampling with replacement on Ascend 950 (arch35).
// Uses the same Mix32 counter hash as arch22 so both targets return identical
// values for the same input and seed.

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

namespace opsgnn {

using namespace AscendC;

__simt_callee__ inline uint32_t Mix32(uint32_t x)
{
    x += 0x9E3779B9u;
    x = (x ^ (x >> 16)) * 0x85EBCA6Bu;
    x = (x ^ (x >> 13)) * 0xC2B2AE35u;
    return x ^ (x >> 16);
}

template <class I>
__simt_vf__ __aicore__ inline void SampleStage(
    __gm__ I* rowptr, __gm__ I* col, __gm__ I* subset, __gm__ I* out,
    uint32_t num_nodes, uint32_t num_edges, uint32_t num_rows,
    uint32_t num_neighbors, uint32_t has_subset, uint32_t seed,
    uint32_t core, uint32_t cores)
{
    const uint32_t tid = core * blockDim.x + threadIdx.x;
    const uint32_t stride = cores * blockDim.x;
    const uint64_t total = static_cast<uint64_t>(num_rows) * num_neighbors;
    for (uint64_t idx = tid; idx < total; idx += stride) {
        const uint32_t row = static_cast<uint32_t>(idx / num_neighbors);
        const uint32_t j = static_cast<uint32_t>(idx % num_neighbors);
        const int64_t src = has_subset ? static_cast<int64_t>(subset[row])
                                       : static_cast<int64_t>(row);
        I value = 0;
        if (src >= 0 && src < static_cast<int64_t>(num_nodes)) {
            int64_t start = rowptr[src];
            int64_t finish = rowptr[src + 1];
            if (start < 0) {
                start = 0;
            }
            if (finish > static_cast<int64_t>(num_edges)) {
                finish = num_edges;
            }
            if (finish > start) {
                const uint32_t degree = static_cast<uint32_t>(finish - start);
                const uint32_t state = Mix32(seed ^ (row * 0x9E3779B1u) ^ (j * 0x85EBCA77u));
                const uint64_t local = (static_cast<uint64_t>(state) * degree) >> 32;
                value = col[start + static_cast<int64_t>(local)];
            }
        }
        out[idx] = value;
    }
}

}  // namespace opsgnn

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
#include "simt_api/asc_simt.h"

namespace opsgnn::simt {
template <typename I>
__simt_callee__ __aicore__ inline I ThreadId()
{
    return static_cast<I>(blockIdx.x) * static_cast<I>(blockDim.x) + static_cast<I>(threadIdx.x);
}

template <typename I>
__simt_callee__ __aicore__ inline I ThreadStride()
{
    return static_cast<I>(gridDim.x) * static_cast<I>(blockDim.x);
}

template <typename T>
__simt_callee__ __aicore__ inline float ToFloat(T value)
{
    return static_cast<float>(value);
}

template <typename T>
__simt_callee__ __aicore__ inline T FromFloat(float value)
{
    return static_cast<T>(value);
}

struct LaneStripe {
    uint32_t begin = 0;
    uint32_t end = 0;
};

__simt_callee__ __aicore__ inline LaneStripe StripeOf(uint32_t lane, uint32_t lanes, uint32_t count)
{
    LaneStripe stripe;
    if (lanes == 0) {
        stripe.begin = count;
        stripe.end = count;
        return stripe;
    }
    const uint64_t perLane = (static_cast<uint64_t>(count) + lanes - 1) / lanes;
    const uint64_t laneBegin = static_cast<uint64_t>(lane) * perLane;
    stripe.begin = laneBegin < count ? static_cast<uint32_t>(laneBegin) : count;
    const uint64_t laneEnd = laneBegin + perLane;
    stripe.end = laneEnd < count ? static_cast<uint32_t>(laneEnd) : count;
    return stripe;
}

template <uint32_t Threads>
__simt_callee__ __aicore__ inline bool LaneOfGrid(uint32_t& lane)
{
    const uint32_t thread = threadIdx.x;
    if (thread >= Threads) {
        return false;
    }
    lane = blockIdx.x * Threads + thread;
    return true;
}
}

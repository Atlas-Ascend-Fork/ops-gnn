/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Ascend 950 (arch35) coalesce segment reduction: one SIMT thread owns one
// output element of the (unique, channels) result.
//
// The Host sorts the PyG integer edge keys and gathers edge_attr into that
// order, so every duplicate group is a contiguous run. `indptr` delimits those
// runs; thread `(segment, channel)` folds [indptr[segment], indptr[segment + 1])
// of the (edges, channels) source into one output element.
//
// Arithmetic matches the arch22 kernel: float32 accumulates in float32 and
// float16 also accumulates in float32, narrowing once at the final store. For
// min/max a NaN wins over every finite value, matching torch/PyG extrema and
// the arch35 SpMM repair rule; equal values keep the first edge of the segment.
#pragma once
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

#include "coalesce_tiling.h"

namespace opsgnn {
namespace coalesce_simt_detail {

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

// One rounding to the kernel dtype, applied once per output element.
template <typename T>
__simt_callee__ __aicore__ inline T FromFloat(float value)
{
    return static_cast<T>(value);
}

}  // namespace coalesce_simt_detail

template <typename T, typename I, uint32_t Reduce>
__simt_callee__ __aicore__ inline T ReduceSegment(__gm__ const int64_t* indptr,
                                                  __gm__ const T* src, I segment,
                                                  I channel, I channels)
{
    using namespace coalesce_simt_detail;
    const I begin = static_cast<I>(indptr[segment]);
    const I end = static_cast<I>(indptr[segment + 1]);
    const int64_t offset = static_cast<int64_t>(channel);
    const int64_t stride = static_cast<int64_t>(channels);
    if constexpr (Reduce == kCoalesceSum || Reduce == kCoalesceMean) {
        float acc = 0.0f;
        for (I edge = begin; edge < end; ++edge) {
            acc += ToFloat(src[static_cast<int64_t>(edge) * stride + offset]);
        }
        if constexpr (Reduce == kCoalesceMean) {
            return end > begin ? FromFloat<T>(acc / static_cast<float>(end - begin))
                               : FromFloat<T>(0.0f);
        }
        return FromFloat<T>(acc);
    } else {
        T best = FromFloat<T>(0.0f);
        T nanValue = best;
        float bestF = 0.0f;
        bool seen = false;
        bool hasNan = false;
        for (I edge = begin; edge < end; ++edge) {
            const T value = src[static_cast<int64_t>(edge) * stride + offset];
            const float valueF = ToFloat(value);
            if (valueF != valueF) {
                if (!hasNan) {
                    nanValue = value;
                    hasNan = true;
                }
            } else if (!seen ||
                       (Reduce == kCoalesceMax ? valueF > bestF : valueF < bestF)) {
                best = value;
                bestF = valueF;
                seen = true;
            }
        }
        return hasNan ? nanValue : (seen ? best : FromFloat<T>(0.0f));
    }
}

// ``I`` is int32 when every flattened offset fits int32 (chosen on the host)
// and int64 otherwise, so the inner loop stays narrow for ordinary graphs.
template <typename T, typename I, uint32_t Reduce>
__simt_vf__ __aicore__ __launch_bounds__(COALESCE_THREADS) void CoalesceCompute(
    __gm__ const int64_t* indptr, __gm__ const T* src, __gm__ T* out, CoalesceShape shape)
{
    using namespace coalesce_simt_detail;
    const I channels = static_cast<I>(shape.channels);
    const I work = static_cast<I>(shape.unique) * channels;
    for (I id = ThreadId<I>(); id < work; id += ThreadStride<I>()) {
        const I segment = id / channels;
        const I channel = id % channels;
        out[id] = ReduceSegment<T, I, Reduce>(indptr, src, segment, channel, channels);
    }
}

}  // namespace opsgnn

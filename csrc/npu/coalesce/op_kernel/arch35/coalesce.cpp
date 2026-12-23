/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// arch35 (Ascend 950) compilation unit of coalesce: the typed SIMT entry points
// and the ``<<<>>>`` launches the host schedules on the current stream.
#include "simt_api/asc_simt.h"
#include "coalesce.h"

#include "coalesce_kernel.h"

namespace {

template <typename T, typename I, uint32_t R>
__attribute__((aiv)) __global__ __aicore__ void CoalesceKernel(
    __gm__ const int64_t* indptr, __gm__ const T* src, __gm__ T* out, opsgnn::CoalesceShape shape)
{
    asc_vf_call<opsgnn::CoalesceCompute<T, I, R>>(
        dim3{opsgnn::COALESCE_THREADS}, indptr, src, out, shape);
}

template <typename T, typename I>
void LaunchSwitch(uint32_t blocks, void* stream, const int64_t* indptr, const T* src, T* out,
                  opsgnn::CoalesceShape shape, uint32_t reduce)
{
#define LAUNCH(R)                                                                                       \
    CoalesceKernel<T, I, opsgnn::R>                                                                     \
        <<<blocks, nullptr, stream>>>(indptr, src, out, shape)
    switch (reduce) {
    case opsgnn::kCoalesceSum:
        LAUNCH(kCoalesceSum);
        break;
    case opsgnn::kCoalesceMean:
        LAUNCH(kCoalesceMean);
        break;
    case opsgnn::kCoalesceMin:
        LAUNCH(kCoalesceMin);
        break;
    case opsgnn::kCoalesceMax:
        LAUNCH(kCoalesceMax);
        break;
    default:
        break;
    }
#undef LAUNCH
}

template <typename T>
void LaunchTyped(uint32_t blocks, void* stream, const void* src, void* out, const void* indptr,
                 opsgnn::CoalesceShape shape, uint32_t reduce, bool small)
{
    const int64_t* indptrData = reinterpret_cast<const int64_t*>(indptr);
    const T* srcData = reinterpret_cast<const T*>(src);
    T* outData = reinterpret_cast<T*>(out);
    if (small) {
        LaunchSwitch<T, int32_t>(blocks, stream, indptrData, srcData, outData, shape, reduce);
    } else {
        LaunchSwitch<T, int64_t>(blocks, stream, indptrData, srcData, outData, shape, reduce);
    }
}

}  // namespace

namespace opsgnn {

aclError CoalesceSegmentReduce(void *src, int64_t *indptr, void *out,
                               const CoalesceShape &shape, uint32_t reduce, bool fp32,
                               bool small, uint32_t blocks, aclrtStream stream)
{
    if (blocks == 0 || shape.unique <= 0 || shape.channels <= 0) {
        return ACL_SUCCESS;
    }
    if (fp32) {
        LaunchTyped<float>(blocks, stream, src, out, indptr, shape, reduce, small);
    } else {
        LaunchTyped<half>(blocks, stream, src, out, indptr, shape, reduce, small);
    }
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

} // namespace opsgnn

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// arch35 (Ascend 950) compilation unit of SpMM: the typed device entry points
// and the ``<<<>>>`` launches the host schedules on the current stream.
#include "simt_api/asc_simt.h"
#include "spmm.h"

#include "spmm_kernel.h"

namespace {

template <typename T, typename I>
__attribute__((aiv)) __global__ __aicore__ void SpmmCsrKernel(
    __gm__ const int64_t* ptr, __gm__ const int64_t* col, __gm__ const T* lhs,
    __gm__ const T* rhs, __gm__ T* out, opsgnn::SpmmCsrShape shape)
{
    asc_vf_call<opsgnn::SpmmCsrCompute<T, I>>(
        dim3{opsgnn::SPMM_CSR_THREADS}, ptr, col, lhs, rhs, out, shape);
}

template <typename T>
void LaunchTyped(uint32_t blocks, void* stream, const void* lhs, const void* rhs, void* out,
                 const void* ptr, const void* col, opsgnn::SpmmCsrShape shape, bool small)
{
    const int64_t* ptrData = reinterpret_cast<const int64_t*>(ptr);
    const int64_t* colData = reinterpret_cast<const int64_t*>(col);
    const T* lhsData = reinterpret_cast<const T*>(lhs);
    const T* rhsData = reinterpret_cast<const T*>(rhs);
    T* outData = reinterpret_cast<T*>(out);
    if (small) {
        SpmmCsrKernel<T, int32_t><<<blocks, nullptr, stream>>>(ptrData, colData, lhsData, rhsData,
                                                               outData, shape);
    } else {
        SpmmCsrKernel<T, int64_t><<<blocks, nullptr, stream>>>(ptrData, colData, lhsData, rhsData,
                                                               outData, shape);
    }
}

}  // namespace

namespace opsgnn {

aclError SpmmCsrLaunch(uint32_t blocks, void* stream, const void* lhs, const void* rhs, void* out,
                       const void* ptr, const void* col, SpmmCsrShape shape, bool fp32, bool small)
{
    if (blocks == 0 || shape.rows <= 0 || shape.batches <= 0 || shape.features <= 0) {
        return ACL_SUCCESS;
    }
    if (fp32) {
        LaunchTyped<float>(blocks, stream, lhs, rhs, out, ptr, col, shape, small);
    } else {
        LaunchTyped<half>(blocks, stream, lhs, rhs, out, ptr, col, shape, small);
    }
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

}  // namespace opsgnn

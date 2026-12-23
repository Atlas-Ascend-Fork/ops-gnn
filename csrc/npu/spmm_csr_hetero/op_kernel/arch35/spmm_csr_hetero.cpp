/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// arch35 (Ascend 950) compilation unit of SpMMCsrHetero: the typed device entry
// points and the ``<<<>>>`` launches the Host schedules on the current stream.
#include "simt_api/asc_simt.h"
#include "spmm_csr_hetero_kernel.h"

namespace {

template <typename T, typename I>
__attribute__((aiv)) __global__ __aicore__ void SpmmCsrHeteroKernel(
    __gm__ const I* indptr, __gm__ const I* indices, __gm__ const I* relPtr,
    __gm__ const I* dstPtr, __gm__ const I* nodePtr, __gm__ const I* relSrcType,
    __gm__ const T* lhs, __gm__ const T* rhs, __gm__ T* out, opsgnn::SpmmCsrHeteroTiling tiling)
{
    asc_vf_call<opsgnn::SpmmCsrHeteroCompute<T, I>>(
        dim3{opsgnn::spmm_csr_hetero_detail::HETERO_THREADS},
        indptr, indices, relPtr, dstPtr, nodePtr, relSrcType, lhs, rhs, out, tiling);
}

template <typename T, typename I>
void LaunchTyped(uint32_t blocks, void* stream, const opsgnn::SpmmCsrHeteroProblem& problem)
{
    SpmmCsrHeteroKernel<T, I><<<blocks, nullptr, stream>>>(
        reinterpret_cast<const I*>(problem.indptr),
        reinterpret_cast<const I*>(problem.indices),
        reinterpret_cast<const I*>(problem.relPtr),
        reinterpret_cast<const I*>(problem.dstPtr),
        reinterpret_cast<const I*>(problem.nodePtr),
        reinterpret_cast<const I*>(problem.relSrcType),
        reinterpret_cast<const T*>(problem.lhs),
        reinterpret_cast<const T*>(problem.rhs), reinterpret_cast<T*>(problem.out),
        problem.tiling);
}

template <typename T>
void LaunchIndexed(uint32_t blocks, void* stream, const opsgnn::SpmmCsrHeteroProblem& problem)
{
    if (problem.indexType == opsgnn::HETERO_INDEX_INT32) {
        LaunchTyped<T, int32_t>(blocks, stream, problem);
    } else {
        LaunchTyped<T, int64_t>(blocks, stream, problem);
    }
}

}  // namespace

namespace opsgnn {

aclError SpmmCsrHeteroLaunchKernel(uint32_t blocks, void* stream,
                                   const SpmmCsrHeteroProblem& problem)
{
    if (problem.dtype == HETERO_DTYPE_FP32) {
        LaunchIndexed<float>(blocks, stream, problem);
    } else {
        LaunchIndexed<half>(blocks, stream, problem);
    }
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

}  // namespace opsgnn

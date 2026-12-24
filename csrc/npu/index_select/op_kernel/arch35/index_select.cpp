/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Index select kernels, arch35 (Ascend 950, dav-3510).
//
// One SIMT thread owns one output element and copies the source word at
// `index[i]`. The copy works on the raw 32-bit or 64-bit storage word so
// float32/float64/int32/int64 all share the same gather path; the host rejects
// out-of-range indices before the kernel is launched, exactly like arch22.

#include "index_select/op_kernel/common/index_select_launch.h"

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 310
#error "arch35/index_select.cpp must be compiled for dav-3510 (Ascend 950)"
#endif

namespace {

using namespace AscendC;

constexpr uint32_t kIndexSelectThreads = 256;

template <typename SrcT, typename IdxT>
__simt_vf__ __aicore__ LAUNCH_BOUND(kIndexSelectThreads) void IndexSelectSimt(
    __gm__ const SrcT *src, __gm__ const IdxT *idx, __gm__ SrcT *dst, uint64_t n)
{
    const uint64_t threadNum = static_cast<uint64_t>(blockDim.x);
    const uint64_t blockNum = static_cast<uint64_t>(gridDim.x);
    const uint64_t global =
        static_cast<uint64_t>(blockIdx.x) * threadNum +
        static_cast<uint64_t>(threadIdx.x);
    const uint64_t stride = blockNum * threadNum;
    for (uint64_t i = global; i < n; i += stride) {
        const uint64_t row =
            static_cast<uint64_t>(static_cast<int64_t>(idx[i]));
        dst[i] = src[row];
    }
}

template <typename SrcT, typename IdxT>
__attribute__((aiv)) __global__ __aicore__ void IndexSelectKernel(
    __gm__ const SrcT *src, __gm__ const IdxT *idx, __gm__ SrcT *dst, uint64_t n)
{
    asc_vf_call<IndexSelectSimt<SrcT, IdxT>>(
        dim3{kIndexSelectThreads, 1, 1}, src, idx, dst, n);
}

} // namespace

namespace opsgnn {

namespace {

template <typename SrcT, typename IdxT>
void LaunchIndexSelectTyped(const IndexSelectTiling &t, void *src, void *idx,
                            void *dst, aclrtStream stream)
{
    IndexSelectKernel<SrcT, IdxT><<<t.usedBlockNum, nullptr, stream>>>(
        static_cast<const SrcT *>(src), static_cast<const IdxT *>(idx),
        static_cast<SrcT *>(dst), t.n);
}

template <typename SrcT>
void DispatchIndexDtype(const IndexSelectTiling &t, void *src, void *idx,
                        void *dst, uint32_t indexDtype, aclrtStream stream,
                        aclError &status)
{
    if (indexDtype == kIndexSelectIndexInt32) {
        LaunchIndexSelectTyped<SrcT, int32_t>(t, src, idx, dst, stream);
    } else if (indexDtype == kIndexSelectIndexInt64) {
        LaunchIndexSelectTyped<SrcT, int64_t>(t, src, idx, dst, stream);
    } else {
        status = ACL_ERROR_INVALID_PARAM;
        return;
    }
    status = aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

} // namespace

aclError IndexSelect(void *src, void *idx, void *dst, const IndexSelectTiling &t,
                     uint32_t dataDtype, uint32_t indexDtype, aclrtStream stream)
{
    if (t.n == 0 || t.usedBlockNum == 0) {
        return ACL_SUCCESS;
    }
    aclError status = ACL_SUCCESS;
    switch (dataDtype) {
        case kIndexSelectDataInt32:
        case kIndexSelectDataFloat32:
            DispatchIndexDtype<uint32_t>(t, src, idx, dst, indexDtype, stream,
                                          status);
            break;
        case kIndexSelectDataInt64:
        case kIndexSelectDataFloat64:
            DispatchIndexDtype<uint64_t>(t, src, idx, dst, indexDtype, stream,
                                          status);
            break;
        default:
            return ACL_ERROR_INVALID_PARAM;
    }
    return status;
}

} // namespace opsgnn

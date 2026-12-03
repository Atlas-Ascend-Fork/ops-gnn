/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "disjoint_union_coo/op_kernel/common/disjoint_union_coo.h"

#include "kernel_operator.h"

#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 310
#error "arch35/disjoint_union_coo.cpp must be compiled for dav-3510 (Ascend 950)"
#endif

namespace {

// One SIMT thread per edge. The grid is sized by the host from the edge count,
// so small matrices still pay a small launch.
constexpr uint32_t kSimtThreads = 256;

// Concatenate one COO matrix into the disjoint-union result at its offset.
//
// The matrices are launched one after another on the same stream, and within a
// matrix every edge is independent: shifting an id or a payload by a constant
// needs no cross-thread state. A thread strides over its edges so a matrix that
// is larger than the grid stays covered.
template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(256) void DisjointUnionCooSimt(
    __gm__ const T* inRow, __gm__ const T* inCol, __gm__ const T* inData, __gm__ T* outRow,
    __gm__ T* outCol, __gm__ T* outData, int64_t offSrc, int64_t offDst, int64_t offElm,
    uint32_t n, uint32_t totalNnz, uint32_t hasDataLocal, uint32_t hasDataGlobal)
{
    const uint32_t thread = AscendC::Simt::GetBlockIdx() * AscendC::Simt::GetThreadNum() +
                            AscendC::Simt::GetThreadIdx();
    const uint32_t stride = AscendC::Simt::GetBlockNum() * AscendC::Simt::GetThreadNum();
    const T sourceOffset = static_cast<T>(offSrc);
    const T destOffset = static_cast<T>(offDst);
    const T edgeOffset = static_cast<T>(offElm);
    for (uint32_t edge = thread; edge < n; edge += stride) {
        const uint64_t destination = static_cast<uint64_t>(offElm) + edge;
        // The output extent is fixed by the host; clip defensively so a bad
        // offset can never write past the buffer.
        if (destination >= totalNnz) {
            break;
        }
        outRow[destination] = inRow[edge] + sourceOffset;
        outCol[destination] = inCol[edge] + destOffset;
        if (hasDataGlobal != 0) {
            // A matrix without an explicit payload contributes its global edge
            // index, which is exactly its destination position.
            outData[destination] = hasDataLocal != 0
                ? inData[edge] + edgeOffset
                : static_cast<T>(destination);
        }
    }
}

template <typename T>
__attribute__((aiv)) __global__ __aicore__ void DisjointUnionCooKernel(
    __gm__ const T* inRow, __gm__ const T* inCol, __gm__ const T* inData, __gm__ T* outRow,
    __gm__ T* outCol, __gm__ T* outData, int64_t offSrc, int64_t offDst, int64_t offElm,
    uint32_t n, uint32_t totalNnz, uint32_t hasDataLocal, uint32_t hasDataGlobal)
{
    AscendC::Simt::VF_CALL<DisjointUnionCooSimt<T>>(
        AscendC::Simt::Dim3{kSimtThreads}, inRow, inCol, inData, outRow, outCol, outData,
        offSrc, offDst, offElm, n, totalNnz, hasDataLocal, hasDataGlobal);
}

}  // namespace

namespace opsgnn {

void DisjointUnionCooInt32(uint32_t blocks, aclrtStream stream, const int32_t* inRow,
                           const int32_t* inCol, const int32_t* inData, int32_t* outRow,
                           int32_t* outCol, int32_t* outData, int64_t offSrc, int64_t offDst,
                           int64_t offElm, uint32_t n, uint32_t totalNnz, uint32_t hasDataLocal,
                           uint32_t hasDataGlobal, uint32_t /*ubBytes*/)
{
    DisjointUnionCooKernel<int32_t><<<blocks, nullptr, stream>>>(
        inRow, inCol, inData, outRow, outCol, outData, offSrc, offDst, offElm, n, totalNnz,
        hasDataLocal, hasDataGlobal);
}

void DisjointUnionCooInt64(uint32_t blocks, aclrtStream stream, const int64_t* inRow,
                           const int64_t* inCol, const int64_t* inData, int64_t* outRow,
                           int64_t* outCol, int64_t* outData, int64_t offSrc, int64_t offDst,
                           int64_t offElm, uint32_t n, uint32_t totalNnz, uint32_t hasDataLocal,
                           uint32_t hasDataGlobal, uint32_t /*ubBytes*/)
{
    DisjointUnionCooKernel<int64_t><<<blocks, nullptr, stream>>>(
        inRow, inCol, inData, outRow, outCol, outData, offSrc, offDst, offElm, n, totalNnz,
        hasDataLocal, hasDataGlobal);
}

}  // namespace opsgnn

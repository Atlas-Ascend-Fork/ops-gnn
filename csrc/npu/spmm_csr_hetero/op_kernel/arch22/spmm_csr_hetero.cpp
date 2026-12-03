/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// arch22 (Ascend A2/A3) compilation unit of SpMMCsrHetero: the typed device
// entry point and the ``<<<>>>`` launch the Host schedules on the current
// stream.
#include "spmm_csr_hetero_kernel.h"

namespace {

template <typename DType, typename I>
__aicore__ inline void RunHetero(GM_ADDR lhsData, GM_ADDR rhsData, GM_ADDR outputData,
                                 GM_ADDR indptrData, GM_ADDR indicesData,
                                 GM_ADDR relPtrData, GM_ADDR dstPtrData,
                                 GM_ADDR nodePtrData, GM_ADDR relSrcTypeData,
                                 opsgnn::SpmmCsrHeteroTiling tiling, uint32_t ubBytes,
                                 uint32_t lhsRows, uint32_t rhsRows, uint32_t indicesRows,
                                 uint32_t nodeTypes, uint32_t hasNan, AscendC::TPipe* pipe)
{
    opsgnn::SpmmCsrHeteroKernel<DType, I> processor;
    processor.Init(lhsData, rhsData, outputData, indptrData, indicesData, relPtrData,
                   dstPtrData, nodePtrData, relSrcTypeData, tiling, ubBytes, lhsRows,
                   rhsRows, indicesRows, nodeTypes, pipe);
    processor.SetHasNan(hasNan);
    processor.Process();
}

}  // namespace

extern "C" __global__ __aicore__ void spmm_csr_hetero(
    GM_ADDR lhsData, GM_ADDR rhsData, GM_ADDR outputData, GM_ADDR indptrData,
    GM_ADDR indicesData, GM_ADDR relPtrData, GM_ADDR dstPtrData, GM_ADDR nodePtrData,
    GM_ADDR relSrcTypeData, opsgnn::SpmmCsrHeteroTiling tiling, uint32_t ubBytes,
    uint32_t lhsRows, uint32_t rhsRows, uint32_t indicesRows, uint32_t nodeTypes,
    uint32_t dtype, uint32_t indexType, uint32_t hasNan)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    if (dtype == opsgnn::HETERO_DTYPE_FP32) {
        if (indexType == opsgnn::HETERO_INDEX_INT32) {
            RunHetero<float, int32_t>(lhsData, rhsData, outputData, indptrData, indicesData,
                                      relPtrData, dstPtrData, nodePtrData, relSrcTypeData,
                                      tiling, ubBytes, lhsRows, rhsRows, indicesRows,
                                      nodeTypes, hasNan, &pipe);
        } else {
            RunHetero<float, int64_t>(lhsData, rhsData, outputData, indptrData, indicesData,
                                      relPtrData, dstPtrData, nodePtrData, relSrcTypeData,
                                      tiling, ubBytes, lhsRows, rhsRows, indicesRows,
                                      nodeTypes, hasNan, &pipe);
        }
    } else {
        if (indexType == opsgnn::HETERO_INDEX_INT32) {
            RunHetero<half, int32_t>(lhsData, rhsData, outputData, indptrData, indicesData,
                                     relPtrData, dstPtrData, nodePtrData, relSrcTypeData,
                                     tiling, ubBytes, lhsRows, rhsRows, indicesRows,
                                     nodeTypes, hasNan, &pipe);
        } else {
            RunHetero<half, int64_t>(lhsData, rhsData, outputData, indptrData, indicesData,
                                     relPtrData, dstPtrData, nodePtrData, relSrcTypeData,
                                     tiling, ubBytes, lhsRows, rhsRows, indicesRows,
                                     nodeTypes, hasNan, &pipe);
        }
    }
}

namespace opsgnn {

aclError SpmmCsrHeteroLaunchKernel(uint32_t blocks, void* stream,
                                   const SpmmCsrHeteroProblem& problem)
{
    spmm_csr_hetero<<<blocks, nullptr, stream>>>(
        static_cast<uint8_t*>(const_cast<void*>(problem.lhs)),
        static_cast<uint8_t*>(const_cast<void*>(problem.rhs)),
        static_cast<uint8_t*>(problem.out),
        static_cast<uint8_t*>(const_cast<void*>(problem.indptr)),
        static_cast<uint8_t*>(const_cast<void*>(problem.indices)),
        static_cast<uint8_t*>(const_cast<void*>(problem.relPtr)),
        static_cast<uint8_t*>(const_cast<void*>(problem.dstPtr)),
        static_cast<uint8_t*>(const_cast<void*>(problem.nodePtr)),
        static_cast<uint8_t*>(const_cast<void*>(problem.relSrcType)), problem.tiling,
        static_cast<uint32_t>(problem.ubBytes), problem.lhsRows, problem.rhsRows,
        problem.indicesRows, problem.nodeTypes, static_cast<uint32_t>(problem.dtype),
        static_cast<uint32_t>(problem.indexType), problem.hasNan);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

}  // namespace opsgnn

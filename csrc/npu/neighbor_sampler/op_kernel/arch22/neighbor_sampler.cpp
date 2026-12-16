/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "neighbor_sampler/op_kernel/arch22/neighbor_sampler_kernel.h"

#include "neighbor_sampler/op_kernel/arch22/neighbor_sampler.h"

#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 220
#error "arch22/neighbor_sampler.cpp must be compiled for dav-2201 (A2/A3)"
#endif

#define NEIGHBOR_SAMPLER_KERNEL_ARGS                                                         \
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR numNeighbors,                         \
        GM_ADDR nodeTime, GM_ADDR edgeTime, GM_ADDR seedTime, GM_ADDR edgeWeight,            \
        GM_ADDR mapper, GM_ADDR outRow, GM_ADDR outCol, GM_ADDR outNode,                     \
        GM_ADDR outEdge, GM_ADDR outNumNodes, GM_ADDR outNumEdges,                           \
        opsgnn::neighbor_sampler::NeighborSamplerTiling tiling

#define NEIGHBOR_SAMPLER_KERNEL_BODY(indexType)                                              \
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                                          \
    AscendC::TPipe pipe;                                                                     \
    opsgnn::neighbor_sampler::KernelNeighborSampler<indexType> op;                           \
    op.Init(rowptr, col, seed, numNeighbors, nodeTime, edgeTime, seedTime,                   \
            edgeWeight, mapper, outRow, outCol, outNode, outEdge, outNumNodes,               \
            outNumEdges, tiling);                                                            \
    op.Process()

extern "C" __global__ __aicore__ void neighbor_sampler_int32_kernel(NEIGHBOR_SAMPLER_KERNEL_ARGS)
{
    NEIGHBOR_SAMPLER_KERNEL_BODY(int32_t);
}

extern "C" __global__ __aicore__ void neighbor_sampler_int64_kernel(NEIGHBOR_SAMPLER_KERNEL_ARGS)
{
    NEIGHBOR_SAMPLER_KERNEL_BODY(int64_t);
}

namespace opsgnn {
namespace neighbor_sampler {

namespace {

uint8_t* MutBytes(const void* pointer)
{
    return static_cast<uint8_t*>(const_cast<void*>(pointer));
}

}  // namespace

void LaunchNeighborSampler(aclrtStream stream, const NeighborSamplerLaunchArgs& args)
{
    const NeighborSamplerTiling& tiling = *args.tiling;
#define LAUNCH_NEIGHBOR_KERNEL(kernelName)                                                   \
    kernelName<<<1, nullptr, stream>>>(                                                      \
        MutBytes(args.rowptr), MutBytes(args.col), MutBytes(args.seed),                      \
        MutBytes(args.numNeighbors), MutBytes(args.nodeTime), MutBytes(args.edgeTime),       \
        MutBytes(args.seedTime), MutBytes(args.edgeWeight), static_cast<uint8_t*>(args.mapper), \
        static_cast<uint8_t*>(args.outRow), static_cast<uint8_t*>(args.outCol),              \
        static_cast<uint8_t*>(args.outNode), static_cast<uint8_t*>(args.outEdge),            \
        static_cast<uint8_t*>(args.outNumNodes), static_cast<uint8_t*>(args.outNumEdges),    \
        tiling)
    if (args.is64) {
        LAUNCH_NEIGHBOR_KERNEL(neighbor_sampler_int64_kernel);
    } else {
        LAUNCH_NEIGHBOR_KERNEL(neighbor_sampler_int32_kernel);
    }
#undef LAUNCH_NEIGHBOR_KERNEL
}

}  // namespace neighbor_sampler
}  // namespace opsgnn

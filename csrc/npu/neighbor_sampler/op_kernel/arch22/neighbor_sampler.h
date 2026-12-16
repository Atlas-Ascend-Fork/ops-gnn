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

#include <acl/acl.h>
#include <cstdint>

#include "neighbor_sampler/op_kernel/arch22/neighbor_sampler_tiling.h"

namespace opsgnn {
namespace neighbor_sampler {

struct NeighborSamplerLaunchArgs {
    const void* rowptr;
    const void* col;
    const void* seed;
    const void* numNeighbors;
    const void* nodeTime;
    const void* edgeTime;
    const void* seedTime;
    const void* edgeWeight;
    void* mapper;
    void* outRow;
    void* outCol;
    void* outNode;
    void* outEdge;
    void* outNumNodes;
    void* outNumEdges;
    const NeighborSamplerTiling* tiling;
    bool is64;
};

// Launch the single-AIV multi-hop neighbor sampler on the current stream.
void LaunchNeighborSampler(aclrtStream stream, const NeighborSamplerLaunchArgs& args);

}  // namespace neighbor_sampler
}  // namespace opsgnn

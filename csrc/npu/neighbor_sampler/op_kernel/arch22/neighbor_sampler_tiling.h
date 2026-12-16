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

#include <cstdint>

namespace opsgnn {
namespace neighbor_sampler {

// Scalar launch parameters copied to the arch22 neighbor-sampler kernel.
struct NeighborSamplerTiling {
    int64_t numNodes;
    int64_t numEdges;
    int64_t seedCount;
    int64_t numHops;
    int64_t mapSize;
    int64_t maxNodes;
    int64_t maxEdges;
    uint32_t replace;
    uint32_t disjoint;
    uint32_t csc;
    uint32_t returnEdgeId;
    uint32_t hasWeight;
    // 0: none, 1: node_time, 2: edge_time
    uint32_t temporalMode;
    uint32_t temporalLast;
    uint32_t hasSeedTime;
    uint32_t rngSeed;
};

}  // namespace neighbor_sampler
}  // namespace opsgnn

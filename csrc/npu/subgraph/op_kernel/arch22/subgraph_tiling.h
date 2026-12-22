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

#ifndef OPSGNN_SUBGRAPH_TILING_H
#define OPSGNN_SUBGRAPH_TILING_H

#include <cstdint>

namespace opsgnn {

// Per-launch scalar tiling passed by value to the arch22 kernel. The full
// struct fits in four 32-bit scalar arguments.
struct SubgraphTilingData {
    uint32_t numNodes;
    uint32_t numEdges;
    uint32_t subsetSize;
    uint32_t phase;
};

static_assert(sizeof(SubgraphTilingData) == 16, "unexpected subgraph tiling layout");

}  // namespace opsgnn

#endif  // OPSGNN_SUBGRAPH_TILING_H

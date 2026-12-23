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

// Scalar tiling passed by value to each sample_adj stage kernel.
struct SampleAdjTilingData {
    uint32_t numNodes;
    uint32_t domain;
    uint32_t numEdges;
    uint32_t numQueries;
    uint32_t capacity;
    uint32_t numNeighbors;
    uint32_t replace;
    uint32_t keepAll;
    uint32_t seed;
    uint32_t cores;
    uint32_t stage;
};

static_assert(sizeof(SampleAdjTilingData) == 44, "unexpected sample_adj tiling layout");

// Shared per-block scratch layout. Every block owns one 64-byte (16 int32)
// slot for its error mask and count so scalar stores from different AIVs do
// not share a cache line.
constexpr uint32_t kSampleAdjScratchStride = 16;
constexpr uint32_t kSampleAdjSortCapPairs = 16384;
constexpr int64_t kSampleAdjLimitI32 = 2147483647LL;

enum SampleAdjStage : uint32_t {
    kSampleAdjStagePlanRows = 0,
    kSampleAdjStagePrefix = 1,
    kSampleAdjStagePrepNodes = 2,
    kSampleAdjStageSample = 3,
    kSampleAdjStagePresence = 4,
    kSampleAdjStageScanBlocks = 5,
    kSampleAdjStageMapNodes = 6,
    kSampleAdjStageMapScatter = 7,
    kSampleAdjStageSortRows = 8,
    kSampleAdjStageSortLarge = 9,
};

constexpr int32_t kSampleAdjErrIdx = 1;
constexpr int32_t kSampleAdjErrRowptr = 2;
constexpr int32_t kSampleAdjErrCol = 4;
constexpr int32_t kSampleAdjErrSize = 8;
constexpr int32_t kSampleAdjErrTargetRange = 16;

inline uint64_t SampleAdjScratchWords(uint64_t cores, uint64_t queries, uint64_t domain)
{
    const uint64_t q_chunks = (queries + 255u) / 256u;
    const uint64_t n_chunks = (domain + 255u) / 256u;
    return cores * (2u * kSampleAdjScratchStride + 1u) + q_chunks + n_chunks + 8u;
}

inline uint64_t SampleAdjErrorOffset(uint64_t cores)
{
    (void)cores;
    return 0u;
}

inline uint64_t SampleAdjCountOffset(uint64_t cores)
{
    return cores * kSampleAdjScratchStride;
}

inline uint64_t SampleAdjBlockOffsetOffset(uint64_t cores)
{
    return cores * (2u * kSampleAdjScratchStride);
}

inline uint64_t SampleAdjQSumOffset(uint64_t cores)
{
    return cores * (2u * kSampleAdjScratchStride + 1u);
}

inline uint64_t SampleAdjNSumOffset(uint64_t cores, uint64_t queries)
{
    return SampleAdjQSumOffset(cores) + (queries + 255u) / 256u;
}

}  // namespace opsgnn

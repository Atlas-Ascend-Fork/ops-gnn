/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPSGNN_DAV_2201

#include "sample_adj.h"
#include "sample_adj_pipeline.h"
#include "sample_adj/op_kernel/arch35/sample_adj.h"

#include <acl/acl.h>
#include <cstdint>
#include <tuple>

namespace opsgnn {
namespace {

constexpr uint32_t kA35StageClear = 0;
constexpr uint32_t kA35StagePlanInit = 1;
constexpr uint32_t kA35StageScanQChunk = 2;
constexpr uint32_t kA35StageScanQTotal = 3;
constexpr uint32_t kA35StageSample = 4;
constexpr uint32_t kA35StagePresence = 5;
constexpr uint32_t kA35StageMapChunk = 6;
constexpr uint32_t kA35StageMapTotal = 7;
constexpr uint32_t kA35StageMapAssign = 8;
constexpr uint32_t kA35StageMapScatter = 9;
constexpr uint32_t kA35StageSort = 10;

struct SampleAdjA35Arch {
    static constexpr bool kPresyncWorkArrays = true;

    static void LaunchStage(const SampleAdjPrepared& prep, const SampleAdjBuffers& buffers,
                            int64_t domain, uint32_t cores, uint32_t stage, uint32_t blocks,
                            aclrtStream stream)
    {
        LaunchSampleAdjStage(prep, buffers, domain, cores, stage, blocks, stream,
                             LaunchSampleAdjA35);
    }

    static void LaunchTail(const SampleAdjPrepared& prep, const SampleAdjBuffers& buffers,
                           int64_t domain, uint32_t cores, aclrtStream stream)
    {
        LaunchStage(prep, buffers, domain, cores, kA35StageSample, cores, stream);
        LaunchStage(prep, buffers, domain, cores, kA35StagePresence, cores, stream);
        LaunchStage(prep, buffers, domain, cores, kA35StageMapChunk, cores, stream);
        LaunchStage(prep, buffers, domain, cores, kA35StageMapTotal, 1u, stream);
        LaunchStage(prep, buffers, domain, cores, kA35StageMapAssign, cores, stream);
        LaunchStage(prep, buffers, domain, cores, kA35StageMapScatter, cores, stream);
        LaunchStage(prep, buffers, domain, cores, kA35StageSort, cores, stream);
    }

    static void LaunchPrefix(const SampleAdjPrepared& prep, const SampleAdjBuffers& buffers,
                             int64_t domain, uint32_t cores, aclrtStream stream)
    {
        LaunchStage(prep, buffers, domain, cores, kA35StageClear, cores, stream);
        LaunchStage(prep, buffers, domain, cores, kA35StagePlanInit, cores, stream);
        LaunchStage(prep, buffers, domain, cores, kA35StageScanQChunk, cores, stream);
        LaunchStage(prep, buffers, domain, cores, kA35StageScanQTotal, 1u, stream);
    }

    static void LaunchNoSync(const SampleAdjPrepared& prep, const SampleAdjBuffers& buffers,
                             int64_t domain, uint32_t cores, aclrtStream stream)
    {
        LaunchPrefix(prep, buffers, domain, cores, stream);
        LaunchTail(prep, buffers, domain, cores, stream);
    }

    static void PreparePresyncBuffers(const SampleAdjPrepared&, SampleAdjBuffers&, int64_t) {}

    static void LaunchPreSyncTail(const SampleAdjPrepared& prep, const SampleAdjBuffers& buffers,
                                  int64_t domain, uint32_t cores, const SampleAdjReadback&,
                                  aclrtStream stream)
    {
        LaunchTail(prep, buffers, domain, cores, stream);
    }
};

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> sample_adj_npu(
    const torch::Tensor& rowptr, const torch::Tensor& col, const torch::Tensor& idx,
    int64_t num_neighbors, bool replace, int64_t seed)
{
    return RunSampleAdjPublic<SampleAdjA35Arch>(rowptr, col, idx, num_neighbors, replace, seed);
}

}  // namespace opsgnn

#endif  // OPSGNN_DAV_2201

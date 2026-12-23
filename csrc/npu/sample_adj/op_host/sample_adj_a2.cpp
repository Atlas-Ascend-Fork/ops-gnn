/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifdef OPSGNN_DAV_2201

#include "sample_adj.h"
#include "sample_adj_pipeline.h"
#include "sample_adj/op_kernel/arch22/sample_adj.h"

#include <acl/acl.h>
#include <cstdint>
#include <tuple>

namespace opsgnn {
namespace {

struct SampleAdjA2Arch {
    static constexpr bool kPresyncWorkArrays = false;

    static void LaunchStage(const SampleAdjPrepared& prep, const SampleAdjBuffers& buffers,
                            int64_t domain, uint32_t cores, uint32_t stage, uint32_t blocks,
                            aclrtStream stream)
    {
        LaunchSampleAdjStage(prep, buffers, domain, cores, stage, blocks, stream,
                             LaunchSampleAdj);
    }

    static void LaunchPrefix(const SampleAdjPrepared& prep, const SampleAdjBuffers& buffers,
                             int64_t domain, uint32_t cores, aclrtStream stream)
    {
        LaunchStage(prep, buffers, domain, cores, kSampleAdjStagePlanRows, cores, stream);
        LaunchStage(prep, buffers, domain, cores, kSampleAdjStagePrefix, 1u, stream);
    }

    static void LaunchNoSync(const SampleAdjPrepared& prep, const SampleAdjBuffers& buffers,
                             int64_t domain, uint32_t cores, aclrtStream stream)
    {
        LaunchPrefix(prep, buffers, domain, cores, stream);
        LaunchStage(prep, buffers, domain, cores, kSampleAdjStagePrepNodes, cores, stream);
        LaunchStage(prep, buffers, domain, cores, kSampleAdjStageSample, cores, stream);
        LaunchStage(prep, buffers, domain, cores, kSampleAdjStagePresence, cores, stream);
        LaunchStage(prep, buffers, domain, cores, kSampleAdjStageScanBlocks, 1u, stream);
        LaunchStage(prep, buffers, domain, cores, kSampleAdjStageMapNodes, cores, stream);
        LaunchStage(prep, buffers, domain, cores, kSampleAdjStageMapScatter, cores, stream);
        LaunchStage(prep, buffers, domain, cores, kSampleAdjStageSortRows, cores, stream);
    }

    static void PreparePresyncBuffers(const SampleAdjPrepared& prep, SampleAdjBuffers& buffers,
                                      int64_t domain)
    {
        const auto int32_options = prep.rowptr.options().dtype(at::kInt);
        buffers.map = at::empty({domain}, int32_options);
        buffers.seed_idx = at::empty({domain}, int32_options);
    }

    static void LaunchPreSyncTail(const SampleAdjPrepared& prep, const SampleAdjBuffers& buffers,
                                  int64_t domain, uint32_t cores,
                                  const SampleAdjReadback& prefix_status, aclrtStream stream)
    {
        LaunchStage(prep, buffers, domain, cores, kSampleAdjStagePrepNodes, cores, stream);
        LaunchStage(prep, buffers, domain, cores, kSampleAdjStageSample, cores, stream);
        LaunchStage(prep, buffers, domain, cores, kSampleAdjStagePresence, cores, stream);
        LaunchStage(prep, buffers, domain, cores, kSampleAdjStageScanBlocks, 1u, stream);
        LaunchStage(prep, buffers, domain, cores, kSampleAdjStageMapNodes, cores, stream);
        LaunchStage(prep, buffers, domain, cores, kSampleAdjStageMapScatter, cores, stream);
        LaunchStage(prep, buffers, domain, cores, kSampleAdjStageSortRows, cores, stream);
        if (prefix_status.max_row_len > kSampleAdjSortCapPairs) {
            LaunchStage(prep, buffers, domain, cores, kSampleAdjStageSortLarge, 1u, stream);
        }
    }
};

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> sample_adj_npu(
    const torch::Tensor& rowptr, const torch::Tensor& col, const torch::Tensor& idx,
    int64_t num_neighbors, bool replace, int64_t seed)
{
    return RunSampleAdjPublic<SampleAdjA2Arch>(rowptr, col, idx, num_neighbors, replace, seed);
}

}  // namespace opsgnn

#endif  // OPSGNN_DAV_2201

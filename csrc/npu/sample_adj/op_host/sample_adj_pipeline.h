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

#include "sample_adj_common.h"

#include <acl/acl.h>
#include <cstdint>
#include <tuple>

#include <c10/core/DeviceGuard.h>
#include "tiling/platform/platform_ascendc.h"

namespace opsgnn {

using SampleAdjOutput = std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>;

inline uint32_t QuerySampleAdjCores()
{
    const auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform != nullptr, kSampleAdjApi, ": platform information unavailable");
    const uint32_t cores = platform->GetCoreNumAiv();
    return cores == 0u ? 1u : cores;
}

inline void SynchronizeSampleAdj(aclrtStream stream)
{
    TORCH_CHECK(aclrtSynchronizeStream(stream) == ACL_SUCCESS, kSampleAdjApi,
                ": kernel synchronisation failed");
}

template <typename LaunchFn>
inline void LaunchSampleAdjStage(const SampleAdjPrepared& prep, const SampleAdjBuffers& buffers,
                                 int64_t domain, uint32_t cores, uint32_t stage,
                                 uint32_t blocks, aclrtStream stream, LaunchFn launch)
{
    const SampleAdjTilingData tiling =
        MakeSampleAdjTiling(prep, buffers.out_col.numel(), domain, cores, stage);
    launch(SampleAdjPtr(prep.rowptr), SampleAdjPtr(prep.col), SampleAdjPtr(prep.idx),
           SampleAdjPtr(buffers.row_len), SampleAdjPtr(buffers.out_rowptr),
           SampleAdjPtr(buffers.out_col), SampleAdjPtr(buffers.out_eid),
           SampleAdjPtr(buffers.n_id), SampleAdjPtr(buffers.tmp_target),
           SampleAdjPtr(buffers.tmp_eid), SampleAdjPtr(buffers.map),
           SampleAdjPtr(buffers.seed_idx), SampleAdjPtr(buffers.scratch),
           SampleAdjPtr(buffers.stats), tiling, prep.wide, blocks, stream);
}

inline SampleAdjOutput BuildSampleAdjResult(const SampleAdjPrepared& prep,
                                            SampleAdjBuffers& buffers,
                                            const SampleAdjReadback& status)
{
    CheckSampleAdjErrors(status.errors);
    const int64_t total_edges = status.total_edges;
    const int64_t total_nodes = status.total_new_nodes;
    TORCH_CHECK(total_edges >= 0 && total_edges <= buffers.out_col.numel(), kSampleAdjApi,
                ": sampled edge count exceeds allocated capacity");
    TORCH_CHECK(total_edges <= kSampleAdjMaxExtent, kSampleAdjApi,
                ": output edge count exceeds int32 range");
    TORCH_CHECK(total_nodes >= 0 && total_nodes <= total_edges, kSampleAdjApi,
                ": sampled node count exceeds edge count");
    return {buffers.out_rowptr,
            buffers.out_col.narrow(0, 0, total_edges),
            buffers.n_id.narrow(0, 0, prep.num_queries + total_nodes),
            buffers.out_eid.narrow(0, 0, total_edges)};
}

inline void ResizeSampleAdjEdgeBuffers(const SampleAdjPrepared& prep, SampleAdjBuffers& buffers,
                                       int64_t total_edges)
{
    const auto index_options = prep.rowptr.options();
    const auto int32_options = index_options.dtype(at::kInt);
    buffers.out_col = at::empty({total_edges}, index_options);
    buffers.out_eid = at::empty({total_edges}, index_options);
    buffers.n_id = at::empty({prep.num_queries + total_edges}, index_options);
    buffers.tmp_target = at::empty({total_edges}, int32_options);
    buffers.tmp_eid = at::empty({total_edges}, int32_options);
}

inline SampleAdjOutput FinishSampleAdjStages(const SampleAdjPrepared& prep,
                                             SampleAdjBuffers& buffers, uint32_t cores,
                                             aclrtStream stream, bool& retry)
{
    SynchronizeSampleAdj(stream);
    const SampleAdjReadback status = ReadSampleAdjStatus(buffers.stats, buffers.scratch, cores);
    if (status.errors == kSampleAdjErrTargetRange) {
        retry = true;
        return {};
    }
    retry = false;
    return BuildSampleAdjResult(prep, buffers, status);
}

template <typename Arch>
SampleAdjOutput RunSampleAdjNoSync(const SampleAdjPrepared& prep, int64_t capacity,
                                   int64_t domain, uint32_t cores, aclrtStream stream,
                                   bool& retry)
{
    SampleAdjBuffers buffers = AllocateSampleAdjBuffers(prep, capacity, domain, cores, true);
    Arch::LaunchNoSync(prep, buffers, domain, cores, stream);
    return FinishSampleAdjStages(prep, buffers, cores, stream, retry);
}

template <typename Arch>
SampleAdjOutput RunSampleAdjPreSync(const SampleAdjPrepared& prep, int64_t domain,
                                    uint32_t cores, aclrtStream stream, bool& retry)
{
    SampleAdjBuffers buffers =
        AllocateSampleAdjBuffers(prep, 0, domain, cores, Arch::kPresyncWorkArrays);
    Arch::LaunchPrefix(prep, buffers, domain, cores, stream);
    SynchronizeSampleAdj(stream);
    const SampleAdjReadback prefix_status =
        ReadSampleAdjStatus(buffers.stats, buffers.scratch, cores);
    CheckSampleAdjErrors(prefix_status.errors);
    const int64_t total_edges = prefix_status.total_edges;
    TORCH_CHECK(total_edges >= 0 && total_edges <= kSampleAdjMaxExtent, kSampleAdjApi,
                ": output edge count exceeds int32 range");
    if (total_edges == 0) {
        retry = false;
        auto empty = at::empty({0}, prep.rowptr.options());
        return {buffers.out_rowptr, empty, prep.idx.clone(), empty};
    }
    ResizeSampleAdjEdgeBuffers(prep, buffers, total_edges);
    Arch::PreparePresyncBuffers(prep, buffers, domain);
    Arch::LaunchPreSyncTail(prep, buffers, domain, cores, prefix_status, stream);
    return FinishSampleAdjStages(prep, buffers, cores, stream, retry);
}

template <typename Arch>
SampleAdjOutput RunSampleAdjPublic(const torch::Tensor& rowptr, const torch::Tensor& col,
                                   const torch::Tensor& idx, int64_t num_neighbors,
                                   bool replace, int64_t seed)
{
    const c10::DeviceGuard device_guard(rowptr.device());
    const SampleAdjPrepared prep = PrepareSampleAdjInputs(rowptr, col, idx, num_neighbors,
                                                          replace, seed);
    if (prep.num_queries == 0) {
        return EmptySampleAdjOutputs(prep);
    }
    const uint32_t cores = QuerySampleAdjCores();
    const aclrtStream stream = SampleAdjStream(prep.device_index);
    bool no_sync = false;
    int64_t capacity = 0;
    if (!prep.keep_all && prep.num_neighbors <= kSampleAdjSortCapPairs) {
        const __int128 product = static_cast<__int128>(prep.num_queries) *
                                 static_cast<__int128>(prep.num_neighbors);
        if (product <= kSampleAdjNoSyncCapacity) {
            no_sync = true;
            capacity = static_cast<int64_t>(product);
        }
    }
    int64_t domain = prep.num_nodes;
    for (uint32_t attempt = 0; attempt < 2u; ++attempt) {
        bool retry = false;
        auto result = no_sync
            ? RunSampleAdjNoSync<Arch>(prep, capacity, domain, cores, stream, retry)
            : RunSampleAdjPreSync<Arch>(prep, domain, cores, stream, retry);
        if (!retry) {
            return result;
        }
        TORCH_CHECK(attempt == 0u, kSampleAdjApi,
                    ": target node id range remains unresolved");
        domain = ResolveSampleAdjRetryDomain(prep, domain);
    }
    return {};
}

}  // namespace opsgnn

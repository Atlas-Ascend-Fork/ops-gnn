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
#include <algorithm>
#include <climits>
#include <cstdint>
#include <limits>
#include <tuple>
#include <vector>

#include <torch/extension.h>

#include "sample_adj/op_kernel/common/sample_adj_tiling.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace opsgnn {

constexpr const char* kSampleAdjApi = "sample_adj";
constexpr int64_t kSampleAdjMaxExtent = static_cast<int64_t>(INT32_MAX);
constexpr int64_t kSampleAdjNoSyncCapacity = 2LL * 1024LL * 1024LL;

struct SampleAdjPrepared {
    c10::DeviceIndex device_index = 0;
    torch::Tensor rowptr;
    torch::Tensor col;
    torch::Tensor idx;
    int64_t num_nodes = 0;
    int64_t num_edges = 0;
    int64_t num_queries = 0;
    uint32_t num_neighbors = 0;
    uint32_t seed = 0;
    bool keep_all = false;
    bool replace = false;
    bool wide = false;
};

inline aclrtStream SampleAdjStream(c10::DeviceIndex device_index)
{
    aclrtStream stream = c10_npu::getCurrentNPUStream(device_index).stream(true);
    TORCH_CHECK(stream != nullptr, kSampleAdjApi, ": a valid current NPU stream is required");
    return stream;
}

inline bool IsSampleAdjIndexDtype(const torch::Tensor& tensor)
{
    return tensor.scalar_type() == at::kInt || tensor.scalar_type() == at::kLong;
}

inline void CheckSampleAdjVector(const torch::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.defined(), kSampleAdjApi, ": ", name, " must be defined");
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1, kSampleAdjApi, ": ", name,
                " must be an NPU tensor");
    TORCH_CHECK(tensor.dim() == 1, kSampleAdjApi, ": ", name, " must be one-dimensional");
    TORCH_CHECK(IsSampleAdjIndexDtype(tensor), kSampleAdjApi, ": ", name,
                " must have dtype int32 or int64");
}

inline torch::Tensor AsSampleAdjContiguous(const torch::Tensor& tensor)
{
    return tensor.is_contiguous() ? tensor : tensor.contiguous();
}

inline void* SampleAdjPtr(const torch::Tensor& tensor)
{
    return tensor.defined() && tensor.numel() > 0 ? tensor.data_ptr() : nullptr;
}

inline SampleAdjPrepared PrepareSampleAdjInputs(const torch::Tensor& rowptr,
                                                const torch::Tensor& col,
                                                const torch::Tensor& idx,
                                                int64_t num_neighbors,
                                                bool replace,
                                                int64_t seed)
{
    CheckSampleAdjVector(rowptr, "rowptr");
    CheckSampleAdjVector(col, "col");
    CheckSampleAdjVector(idx, "idx");
    TORCH_CHECK(col.device() == rowptr.device() && idx.device() == rowptr.device(),
                kSampleAdjApi, ": rowptr, col and idx must share one NPU device");
    TORCH_CHECK(col.scalar_type() == rowptr.scalar_type() &&
                    idx.scalar_type() == rowptr.scalar_type(),
                kSampleAdjApi, ": rowptr, col and idx must have the same dtype");
    TORCH_CHECK(rowptr.numel() >= 1, kSampleAdjApi,
                ": rowptr must contain at least one element");
    TORCH_CHECK(seed >= 0 && seed <= std::numeric_limits<uint32_t>::max(), kSampleAdjApi,
                ": seed must be in [0, 2**32)");

    SampleAdjPrepared prep;
    prep.device_index = rowptr.device().index();
    prep.rowptr = AsSampleAdjContiguous(rowptr);
    prep.col = AsSampleAdjContiguous(col);
    prep.idx = AsSampleAdjContiguous(idx);
    prep.num_nodes = prep.rowptr.numel() - 1;
    prep.num_edges = prep.col.numel();
    prep.num_queries = prep.idx.numel();
    prep.wide = prep.rowptr.scalar_type() == at::kLong;
    prep.keep_all = num_neighbors < 0;
    prep.replace = replace;
    prep.seed = static_cast<uint32_t>(seed);
    TORCH_CHECK(prep.num_nodes <= kSampleAdjMaxExtent && prep.num_edges <= kSampleAdjMaxExtent &&
                    prep.num_queries <= kSampleAdjMaxExtent,
                kSampleAdjApi, ": node, edge and query counts must not exceed ",
                kSampleAdjMaxExtent);
    TORCH_CHECK(prep.num_queries + prep.num_nodes <= kSampleAdjMaxExtent,
                kSampleAdjApi, ": local node id range exceeds int32 range");
    if (!prep.keep_all) {
        TORCH_CHECK(num_neighbors >= 0 && num_neighbors <= kSampleAdjMaxExtent, kSampleAdjApi,
                    ": num_neighbors must be negative (all neighbors) or in [0, ", kSampleAdjMaxExtent,
                    "]");
        prep.num_neighbors = static_cast<uint32_t>(num_neighbors);
    }
    return prep;
}

inline int64_t ResolveSampleAdjRetryDomain(const SampleAdjPrepared& prep, int64_t current_domain)
{
    TORCH_CHECK(prep.col.numel() > 0, kSampleAdjApi,
                ": sampled target node id out of dense range");
    const int64_t max_col = prep.col.to(at::kLong).max().item<int64_t>();
    TORCH_CHECK(max_col >= 0, kSampleAdjApi, ": column index out of bounds (non-negative required)");
    TORCH_CHECK(max_col < kSampleAdjMaxExtent, kSampleAdjApi,
                ": target node id exceeds int32 range");
    const int64_t next = std::max(prep.num_nodes, max_col + 1);
    TORCH_CHECK(next > current_domain && next <= (1LL << 24), kSampleAdjApi,
                ": target node id range too large for dense mapping");
    return next;
}

inline void CheckSampleAdjErrors(int32_t error_mask)
{
    if (error_mask == 0) {
        return;
    }
    if ((error_mask & kSampleAdjErrIdx) != 0) {
        TORCH_CHECK(false, kSampleAdjApi, ": idx entry out of bounds (0 <= idx[i] < num_nodes)");
    }
    if ((error_mask & kSampleAdjErrRowptr) != 0) {
        TORCH_CHECK(false, kSampleAdjApi, ": Invalid rowptr range for selected row");
    }
    if ((error_mask & kSampleAdjErrCol) != 0) {
        TORCH_CHECK(false, kSampleAdjApi, ": column index out of bounds (non-negative required)");
    }
    if ((error_mask & kSampleAdjErrTargetRange) != 0) {
        TORCH_CHECK(false, kSampleAdjApi, ": sampled target node id out of dense range");
    }
    TORCH_CHECK(false, kSampleAdjApi, ": output edge count exceeds int32 range");
}

inline void ReadSampleAdjDevice(const torch::Tensor& tensor, void* host, size_t bytes, const char* what)
{
    if (bytes == 0) {
        return;
    }
    TORCH_CHECK(aclrtMemcpy(host, bytes, tensor.data_ptr(), bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
                kSampleAdjApi, ": ", what, " read-back failed");
}

struct SampleAdjReadback {
    int64_t total_edges = 0;
    int64_t max_row_len = 0;
    int64_t total_new_nodes = 0;
    int32_t errors = 0;
};

inline SampleAdjReadback ReadSampleAdjStatus(const torch::Tensor& stats,
                                             const torch::Tensor& scratch,
                                             uint32_t cores)
{
    std::vector<int64_t> host_stats(8, 0);
    ReadSampleAdjDevice(stats, host_stats.data(), host_stats.size() * sizeof(int64_t), "stats");

    std::vector<int32_t> host_errors(static_cast<size_t>(cores) * kSampleAdjScratchStride, 0);
    ReadSampleAdjDevice(scratch, host_errors.data(), host_errors.size() * sizeof(int32_t), "errors");
    int32_t error_mask = 0;
    for (uint32_t block = 0; block < cores; ++block) {
        error_mask |= host_errors[static_cast<size_t>(block) * kSampleAdjScratchStride];
    }

    SampleAdjReadback result;
    result.total_edges = host_stats[0];
    result.max_row_len = host_stats[1];
    result.total_new_nodes = host_stats[2];
    result.errors = error_mask;
    return result;
}

inline std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
EmptySampleAdjOutputs(const SampleAdjPrepared& prep)
{
    auto empty = at::empty({0}, prep.rowptr.options());
    auto rowptr_out = at::zeros({prep.num_queries + 1}, prep.rowptr.options());
    return {rowptr_out, empty, empty, empty};
}

struct SampleAdjBuffers {
    torch::Tensor row_len;
    torch::Tensor out_rowptr;
    torch::Tensor out_col;
    torch::Tensor out_eid;
    torch::Tensor n_id;
    torch::Tensor tmp_target;
    torch::Tensor tmp_eid;
    torch::Tensor map;
    torch::Tensor seed_idx;
    torch::Tensor scratch;
    torch::Tensor stats;
};

inline SampleAdjBuffers AllocateSampleAdjBuffers(const SampleAdjPrepared& prep,
                                                 int64_t capacity,
                                                 int64_t domain,
                                                 uint32_t cores,
                                                 bool with_work_arrays)
{
    SampleAdjBuffers buffers;
    auto index_options = prep.rowptr.options();
    auto int32_options = index_options.dtype(at::kInt);
    buffers.row_len = at::empty({prep.num_queries}, int32_options);
    buffers.out_rowptr = at::empty({prep.num_queries + 1}, index_options);
    buffers.out_col = at::empty({capacity}, index_options);
    buffers.out_eid = at::empty({capacity}, index_options);
    buffers.n_id = at::empty({prep.num_queries + capacity}, index_options);
    buffers.stats = at::empty({8}, index_options.dtype(at::kLong));
    const int64_t scratch_words = static_cast<int64_t>(
        SampleAdjScratchWords(cores, static_cast<uint64_t>(prep.num_queries),
                              static_cast<uint64_t>(domain)));
    buffers.scratch = at::empty({scratch_words}, int32_options);
    if (with_work_arrays) {
        buffers.tmp_target = at::empty({capacity}, int32_options);
        buffers.tmp_eid = at::empty({capacity}, int32_options);
        buffers.map = at::empty({domain}, int32_options);
        buffers.seed_idx = at::empty({domain}, int32_options);
    }
    return buffers;
}

inline SampleAdjTilingData MakeSampleAdjTiling(const SampleAdjPrepared& prep,
                                               int64_t capacity,
                                               int64_t domain,
                                               uint32_t cores,
                                               uint32_t stage)
{
    SampleAdjTilingData tiling{};
    tiling.numNodes = static_cast<uint32_t>(prep.num_nodes);
    tiling.domain = static_cast<uint32_t>(domain);
    tiling.numEdges = static_cast<uint32_t>(prep.num_edges);
    tiling.numQueries = static_cast<uint32_t>(prep.num_queries);
    tiling.capacity = static_cast<uint32_t>(capacity);
    tiling.numNeighbors = prep.num_neighbors;
    tiling.replace = prep.replace ? 1u : 0u;
    tiling.keepAll = prep.keep_all ? 1u : 0u;
    tiling.seed = prep.seed;
    tiling.cores = cores;
    tiling.stage = stage;
    return tiling;
}

}  // namespace opsgnn

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sample_adj.h"

#include <acl/acl.h>
#include <cstdint>

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

#include "sample_adj_kernel.h"

namespace opsgnn {
namespace sample_adj_a35 {

constexpr uint32_t kSampleAdjThreads = 256;

template <class I>
__simt_callee__ __aicore__ inline void PrepareCtx(
    SampleAdjCtx<I>& ctx, uint32_t q, uint32_t domain, uint32_t cores)
{
    const uint32_t block = static_cast<uint32_t>(blockIdx.x);
    const uint32_t threads = static_cast<uint32_t>(blockDim.x);
    ctx.cores = cores;
    ctx.core = block;
    ctx.tid = block * threads + static_cast<uint32_t>(threadIdx.x);
    ctx.stride = cores * threads;
    ctx.q_chunks = (static_cast<uint64_t>(q) + 255u) / 256u;
    ctx.n_chunks = (static_cast<uint64_t>(domain) + 255u) / 256u;
    ctx.offset_offset = static_cast<uint64_t>(cores) * 2u * kSampleAdjScratchStride;
    ctx.q_sum_offset = static_cast<uint64_t>(cores) * (2u * kSampleAdjScratchStride + 1u);
    ctx.n_sum_offset = ctx.q_sum_offset + ctx.q_chunks;
    ctx.scratch_words = ctx.offset_offset + cores + ctx.q_chunks + ctx.n_chunks + 8u;
}

template <class I>
__simt_vf__ __aicore__ LAUNCH_BOUND(kSampleAdjThreads) void SampleAdjMetaStage(
    __gm__ I* rowptr, __gm__ I* idx, __gm__ int32_t* row_len,
    __gm__ I* out_rowptr, __gm__ int32_t* seed_idx, __gm__ int32_t* map,
    __gm__ int32_t* scratch, __gm__ int64_t* stats,
    uint32_t n, uint32_t domain, uint32_t e, uint32_t q, uint32_t k,
    uint32_t replace, uint32_t keep_all, uint32_t cores, uint32_t stage)
{
    SampleAdjCtx<I> ctx{};
    ctx.rowptr = rowptr;
    ctx.idx = idx;
    ctx.row_len = row_len;
    ctx.out_rowptr = out_rowptr;
    ctx.seed_idx = seed_idx;
    ctx.map = map;
    ctx.scratch = scratch;
    ctx.stats = stats;
    ctx.n = n;
    ctx.domain = domain;
    ctx.e = e;
    ctx.q = q;
    ctx.k = k;
    ctx.replace = replace;
    ctx.keep_all = keep_all;
    ctx.stage = stage;
    PrepareCtx(ctx, q, domain, cores);
    if (stage == 0u) {
        StageClear(ctx);
    } else if (stage == 1u) {
        StagePlan(ctx);
    } else if (stage == 2u) {
        StageScanQChunk(ctx);
    } else if (stage == 3u) {
        StageScanQTotal(ctx);
    }
}

template <class I>
__simt_vf__ __aicore__ LAUNCH_BOUND(kSampleAdjThreads) void SampleAdjSampleStage(
    __gm__ I* rowptr, __gm__ I* col, __gm__ I* idx, __gm__ int32_t* row_len,
    __gm__ I* out_rowptr, __gm__ I* n_id, __gm__ int32_t* tmp_target,
    __gm__ int32_t* tmp_eid, __gm__ int32_t* seed_idx, __gm__ int32_t* scratch,
    uint32_t n, uint32_t domain, uint32_t e, uint32_t q, uint32_t k,
    uint32_t seed, uint32_t flags)
{
    SampleAdjCtx<I> ctx{};
    ctx.rowptr = rowptr;
    ctx.col = col;
    ctx.idx = idx;
    ctx.row_len = row_len;
    ctx.out_rowptr = out_rowptr;
    ctx.n_id = n_id;
    ctx.tmp_target = tmp_target;
    ctx.tmp_eid = tmp_eid;
    ctx.seed_idx = seed_idx;
    ctx.scratch = scratch;
    ctx.n = n;
    ctx.domain = domain;
    ctx.e = e;
    ctx.q = q;
    ctx.k = k;
    ctx.seed = seed;
    ctx.replace = flags & 1u;
    ctx.keep_all = (flags >> 1u) & 1u;
    PrepareCtx(ctx, q, domain, static_cast<uint32_t>(gridDim.x));
    StageSample(ctx);
}

template <class I>
__simt_vf__ __aicore__ LAUNCH_BOUND(kSampleAdjThreads) void SampleAdjPostStage(
    __gm__ int32_t* tmp_target, __gm__ int32_t* tmp_eid, __gm__ int32_t* map,
    __gm__ int32_t* seed_idx, __gm__ int32_t* scratch, __gm__ int64_t* stats,
    __gm__ I* out_rowptr, __gm__ I* out_col, __gm__ I* out_eid, __gm__ I* n_id,
    uint32_t domain, uint32_t q, uint32_t cores, uint32_t stage)
{
    SampleAdjCtx<I> ctx{};
    ctx.tmp_target = tmp_target;
    ctx.tmp_eid = tmp_eid;
    ctx.map = map;
    ctx.seed_idx = seed_idx;
    ctx.scratch = scratch;
    ctx.stats = stats;
    ctx.out_rowptr = out_rowptr;
    ctx.out_col = out_col;
    ctx.out_eid = out_eid;
    ctx.n_id = n_id;
    ctx.domain = domain;
    ctx.q = q;
    ctx.stage = stage;
    PrepareCtx(ctx, q, domain, cores);
    switch (stage) {
        case 5u: StagePresence(ctx); break;
        case 6u: StageMapChunk(ctx); break;
        case 7u: StageMapTotal(ctx); break;
        case 8u: StageMapAssign(ctx); break;
        case 9u: StageMapScatter(ctx); break;
        case 10u: StageSort(ctx); break;
        default: break;
    }
}

}  // namespace sample_adj_a35

using namespace AscendC;

namespace {

template <class I>
__attribute__((aiv)) __global__ __aicore__ void SampleAdjStageKernel(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR idx, GM_ADDR row_len, GM_ADDR out_rowptr,
    GM_ADDR out_col, GM_ADDR out_eid, GM_ADDR n_id, GM_ADDR tmp_target, GM_ADDR tmp_eid,
    GM_ADDR map, GM_ADDR seed_idx, GM_ADDR scratch, GM_ADDR stats,
    uint32_t n, uint32_t domain, uint32_t e, uint32_t q, uint32_t k,
    uint32_t replace, uint32_t keep_all, uint32_t seed, uint32_t cores, uint32_t stage)
{
    const dim3 threads{sample_adj_a35::kSampleAdjThreads, 1, 1};
    if (stage <= 3u) {
        asc_vf_call<sample_adj_a35::SampleAdjMetaStage<I>>(
            threads, (__gm__ I*)rowptr, (__gm__ I*)idx, (__gm__ int32_t*)row_len,
            (__gm__ I*)out_rowptr, (__gm__ int32_t*)seed_idx, (__gm__ int32_t*)map,
            (__gm__ int32_t*)scratch, (__gm__ int64_t*)stats,
            n, domain, e, q, k, replace, keep_all, cores, stage);
    } else if (stage == 4u) {
        const uint32_t flags = replace | (keep_all << 1u);
        asc_vf_call<sample_adj_a35::SampleAdjSampleStage<I>>(
            threads, (__gm__ I*)rowptr, (__gm__ I*)col, (__gm__ I*)idx,
            (__gm__ int32_t*)row_len, (__gm__ I*)out_rowptr, (__gm__ I*)n_id,
            (__gm__ int32_t*)tmp_target, (__gm__ int32_t*)tmp_eid,
            (__gm__ int32_t*)seed_idx, (__gm__ int32_t*)scratch,
            n, domain, e, q, k, seed, flags);
    } else {
        asc_vf_call<sample_adj_a35::SampleAdjPostStage<I>>(
            threads, (__gm__ int32_t*)tmp_target, (__gm__ int32_t*)tmp_eid,
            (__gm__ int32_t*)map, (__gm__ int32_t*)seed_idx, (__gm__ int32_t*)scratch,
            (__gm__ int64_t*)stats, (__gm__ I*)out_rowptr, (__gm__ I*)out_col,
            (__gm__ I*)out_eid, (__gm__ I*)n_id, domain, q, cores, stage);
    }
}

}  // namespace

void LaunchSampleAdjA35(const void* rowptr, const void* col, const void* idx,
                        void* row_len, void* out_rowptr, void* out_col, void* out_eid,
                        void* n_id, void* tmp_target, void* tmp_eid, void* map, void* seed_idx,
                        void* scratch, void* stats, const SampleAdjTilingData& tiling,
                        bool wide_index, uint32_t blocks, aclrtStream stream)
{
    if (wide_index) {
        SampleAdjStageKernel<int64_t><<<blocks, nullptr, stream>>>(
            (GM_ADDR)rowptr, (GM_ADDR)col, (GM_ADDR)idx, (GM_ADDR)row_len,
            (GM_ADDR)out_rowptr, (GM_ADDR)out_col, (GM_ADDR)out_eid, (GM_ADDR)n_id,
            (GM_ADDR)tmp_target, (GM_ADDR)tmp_eid, (GM_ADDR)map, (GM_ADDR)seed_idx,
            (GM_ADDR)scratch, (GM_ADDR)stats,
            tiling.numNodes, tiling.domain, tiling.numEdges, tiling.numQueries,
            tiling.numNeighbors, tiling.replace, tiling.keepAll,
            tiling.seed, tiling.cores, tiling.stage);
    } else {
        SampleAdjStageKernel<int32_t><<<blocks, nullptr, stream>>>(
            (GM_ADDR)rowptr, (GM_ADDR)col, (GM_ADDR)idx, (GM_ADDR)row_len,
            (GM_ADDR)out_rowptr, (GM_ADDR)out_col, (GM_ADDR)out_eid, (GM_ADDR)n_id,
            (GM_ADDR)tmp_target, (GM_ADDR)tmp_eid, (GM_ADDR)map, (GM_ADDR)seed_idx,
            (GM_ADDR)scratch, (GM_ADDR)stats,
            tiling.numNodes, tiling.domain, tiling.numEdges, tiling.numQueries,
            tiling.numNeighbors, tiling.replace, tiling.keepAll,
            tiling.seed, tiling.cores, tiling.stage);
    }
}

}  // namespace opsgnn

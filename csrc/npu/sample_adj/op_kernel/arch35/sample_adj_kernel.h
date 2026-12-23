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

// Stage-based SIMT implementation of sample_adj for Ascend 950 (arch35).
//
// Stages (launched sequentially on the current stream):
//   0 clear: zero scratch/status words.
//   1 plan/init: validate idx/rowptr, row lengths, init seed_idx/map.
//   2 scan-q chunk: per-256-row local prefix and chunk sums.
//   3 scan-q total: scan chunk sums, write out_rowptr[q] and total edges.
//   4 sample: per-row deterministic sampling, seed copy and n_id seed map.
//   5 presence: mark sampled targets in map.
//   6 map chunk: per-256-node local rank of non-seed present nodes.
//   7 map total: scan node chunk sums and write total new nodes.
//   8 map assign: final local id map and n_id tail.
//   9 map scatter: translate sampled targets to local columns.
//  10 sort: sort each row by (local col, edge id) and write final outputs.

#include <acl/acl.h>
#include <cstdint>

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/device_warp_functions.h"

#include "sample_adj/op_kernel/common/sample_adj_tiling.h"
#include "sample_adj_sort.h"

namespace opsgnn {
namespace sample_adj_a35 {

using namespace AscendC;

__simt_callee__ __aicore__ inline uint32_t Mix32(uint32_t x)
{
    x += 0x9E3779B9u;
    x = (x ^ (x >> 16)) * 0x85EBCA6Bu;
    x = (x ^ (x >> 13)) * 0xC2B2AE35u;
    return x ^ (x >> 16);
}


__simt_callee__ __aicore__ inline void AddError(__gm__ int32_t* scratch, uint32_t core,
                                                int32_t bit)
{
    asc_atomic_or(scratch + static_cast<uint64_t>(core) * kSampleAdjScratchStride, bit);
}

template <class I>
struct SampleAdjCtx {
    __gm__ I* rowptr;
    __gm__ I* col;
    __gm__ I* idx;
    __gm__ int32_t* row_len;
    __gm__ I* out_rowptr;
    __gm__ I* out_col;
    __gm__ I* out_eid;
    __gm__ I* n_id;
    __gm__ int32_t* tmp_target;
    __gm__ int32_t* tmp_eid;
    __gm__ int32_t* map;
    __gm__ int32_t* seed_idx;
    __gm__ int32_t* scratch;
    __gm__ int64_t* stats;
    uint32_t n;
    uint32_t domain;
    uint32_t e;
    uint32_t q;
    uint32_t k;
    uint32_t replace;
    uint32_t keep_all;
    uint32_t seed;
    uint32_t cores;
    uint32_t stage;
    uint32_t core;
    uint32_t tid;
    uint32_t stride;
    uint64_t offset_offset;
    uint64_t q_sum_offset;
    uint64_t q_chunks;
    uint64_t n_sum_offset;
    uint64_t n_chunks;
    uint64_t scratch_words;
};

template <class I>
__simt_callee__ __aicore__ inline int32_t CheckTarget(const SampleAdjCtx<I>& ctx, int64_t target)
{
    if (target < 0) {
        AddError(ctx.scratch, ctx.core, kSampleAdjErrCol);
        return 0;
    }
    if (target >= static_cast<int64_t>(ctx.domain)) {
        AddError(ctx.scratch, ctx.core, kSampleAdjErrTargetRange);
        return 0;
    }
    return static_cast<int32_t>(target);
}

template <class I>
__simt_callee__ __aicore__ inline void StageClear(const SampleAdjCtx<I>& ctx)
{
    for (uint64_t i = ctx.tid; i < ctx.scratch_words; i += ctx.stride) {
        ctx.scratch[i] = 0;
    }
    if (ctx.tid < 8u) {
        ctx.stats[ctx.tid] = 0;
    }
}

template <class I>
__simt_callee__ __aicore__ inline void PlanOneRow(const SampleAdjCtx<I>& ctx, uint64_t row)
{
    const int64_t src = static_cast<int64_t>(ctx.idx[row]);
    int32_t len = 0;
    int32_t error = 0;
    if (src < 0 || src >= static_cast<int64_t>(ctx.n)) {
        error |= kSampleAdjErrIdx;
    } else {
        const int64_t begin = static_cast<int64_t>(ctx.rowptr[src]);
        const int64_t finish = static_cast<int64_t>(ctx.rowptr[src + 1]);
        if (begin < 0 || begin > finish || finish > static_cast<int64_t>(ctx.e)) {
            error |= kSampleAdjErrRowptr;
        } else {
            const int64_t degree = finish - begin;
            if (ctx.keep_all != 0u) {
                len = static_cast<int32_t>(degree);
            } else if (degree > 0) {
                if (ctx.replace != 0u) {
                    len = static_cast<int32_t>(ctx.k);
                } else {
                    len = degree < static_cast<int64_t>(ctx.k)
                        ? static_cast<int32_t>(degree) : static_cast<int32_t>(ctx.k);
                }
            }
        }
    }
    if (error != 0) {
        AddError(ctx.scratch, ctx.core, error);
    }
    ctx.row_len[row] = len;
}

template <class I>
__simt_callee__ __aicore__ inline void StagePlan(const SampleAdjCtx<I>& ctx)
{
    for (uint64_t row = ctx.tid; row < ctx.q; row += ctx.stride) {
        PlanOneRow(ctx, row);
    }
    for (uint64_t node = ctx.tid; node < ctx.domain; node += ctx.stride) {
        ctx.seed_idx[node] = -1;
        ctx.map[node] = 0;
    }
}

template <class I>
__simt_callee__ __aicore__ inline void StageScanQChunk(const SampleAdjCtx<I>& ctx)
{
    const uint32_t lane = ctx.tid % 32u;
    for (uint64_t chunk = ctx.tid / 32u; chunk < ctx.q_chunks; chunk += ctx.stride / 32u) {
        int64_t values[8];
        int64_t total = 0;
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint64_t row = chunk * 256u + static_cast<uint64_t>(lane) * 8u + j;
            values[j] = total;
            if (row < ctx.q) {
                total += static_cast<int64_t>(ctx.row_len[row]);
            }
        }
        int64_t inclusive = total;
        for (uint32_t offset = 1u; offset < 32u; offset *= 2u) {
            const int64_t prev = asc_shfl_up(inclusive, offset);
            if (lane >= offset) {
                inclusive += prev;
            }
        }
        const int64_t prefix = inclusive - total;
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint64_t row = chunk * 256u + static_cast<uint64_t>(lane) * 8u + j;
            if (row < ctx.q) {
                ctx.out_rowptr[row] = static_cast<I>(prefix + values[j]);
            }
        }
        if (lane == 31u) {
            ctx.scratch[ctx.q_sum_offset + chunk] = static_cast<int32_t>(inclusive);
        }
    }
}

template <class I>
__simt_callee__ __aicore__ inline void ScanSums(__gm__ int32_t* sums, uint64_t chunks,
                                                 uint32_t lane, int64_t& carry)
{
    for (uint64_t base = 0; base < chunks; base += 32u) {
        const uint64_t index = base + lane;
        const int64_t value = index < chunks ? static_cast<int64_t>(sums[index]) : 0;
        int64_t inclusive = value;
        for (uint32_t offset = 1u; offset < 32u; offset *= 2u) {
            const int64_t prev = asc_shfl_up(inclusive, offset);
            if (lane >= offset) {
                inclusive += prev;
            }
        }
        if (index < chunks) {
            sums[index] = static_cast<int32_t>(carry + inclusive - value);
        }
        carry += asc_shfl(inclusive, 31);
    }
}

template <class I>
__simt_callee__ __aicore__ inline void StageScanQTotal(const SampleAdjCtx<I>& ctx)
{
    if (ctx.tid >= 32u) {
        return;
    }
    int64_t carry = 0;
    ScanSums<I>(ctx.scratch + ctx.q_sum_offset, ctx.q_chunks, ctx.tid, carry);
    if (ctx.tid == 0u) {
        ctx.stats[0] = carry;
        ctx.out_rowptr[ctx.q] = static_cast<I>(carry);
    }
}

template <class I>
__simt_callee__ __aicore__ inline void EmitSampled(const SampleAdjCtx<I>& ctx, uint64_t pos,
                                                    int64_t edge, int64_t target)
{
    ctx.tmp_eid[pos] = static_cast<int32_t>(edge);
    ctx.tmp_target[pos] = CheckTarget(ctx, target);
}

template <class I>
__simt_callee__ __aicore__ inline void SampleKeepAll(const SampleAdjCtx<I>& ctx, uint64_t start,
                                                      int64_t edge_begin, uint32_t len)
{
    for (uint32_t j = 0; j < len; ++j) {
        const int64_t edge = edge_begin + static_cast<int64_t>(j);
        EmitSampled(ctx, start + j, edge, static_cast<int64_t>(ctx.col[edge]));
    }
}

template <class I>
__simt_callee__ __aicore__ inline void SampleReplace(const SampleAdjCtx<I>& ctx, uint64_t row,
                                                      uint64_t start, int64_t edge_begin,
                                                      uint32_t len, uint64_t degree)
{
    for (uint32_t j = 0; j < len; ++j) {
        const uint32_t state = Mix32(
            ctx.seed ^ (static_cast<uint32_t>(row) * 0x9E3779B1u) ^ (j * 0x85EBCA77u));
        const uint64_t local = (static_cast<uint64_t>(state) * degree) >> 32;
        const int64_t edge = edge_begin + static_cast<int64_t>(local);
        EmitSampled(ctx, start + j, edge, static_cast<int64_t>(ctx.col[edge]));
    }
}

template <class I>
__simt_callee__ __aicore__ inline bool PickWithoutReplacement(const SampleAdjCtx<I>& ctx,
                                                               uint64_t row, uint64_t pos,
                                                               uint64_t remaining, uint32_t need)
{
    if (remaining <= static_cast<uint64_t>(need)) {
        return true;
    }
    const uint32_t state = Mix32(
        ctx.seed ^ ((static_cast<uint32_t>(row) + 1u) * 0x9E3779B1u) ^
        ((static_cast<uint32_t>(pos) + 1u) * 0x85EBCA77u));
    const uint64_t draw = (static_cast<uint64_t>(state) * remaining) >> 32;
    return draw < static_cast<uint64_t>(need);
}

template <class I>
__simt_callee__ __aicore__ inline void SampleNoReplace(const SampleAdjCtx<I>& ctx, uint64_t row,
                                                        uint64_t start, int64_t edge_begin,
                                                        uint32_t len, uint64_t degree)
{
    uint64_t remaining = degree;
    uint32_t need = len;
    uint32_t produced = 0;
    for (uint64_t pos = 0; pos < degree && need > 0u; ++pos) {
        if (PickWithoutReplacement(ctx, row, pos, remaining, need)) {
            const int64_t edge = edge_begin + static_cast<int64_t>(pos);
            EmitSampled(ctx, start + produced, edge, static_cast<int64_t>(ctx.col[edge]));
            ++produced;
            --need;
        }
        --remaining;
    }
}

template <class I>
__simt_callee__ __aicore__ inline void SampleOneRow(const SampleAdjCtx<I>& ctx, uint64_t row)
{
    const int64_t src = static_cast<int64_t>(ctx.idx[row]);
    if (src >= 0 && src < static_cast<int64_t>(ctx.n)) {
        ctx.n_id[row] = ctx.idx[row];
        asc_atomic_max(ctx.seed_idx + static_cast<uint64_t>(src), static_cast<int32_t>(row));
    }
    const int64_t local_prefix = static_cast<int64_t>(ctx.out_rowptr[row]);
    const int64_t chunk_offset = static_cast<int64_t>(ctx.scratch[ctx.q_sum_offset + row / 256u]);
    const uint64_t start = static_cast<uint64_t>(local_prefix + chunk_offset);
    ctx.out_rowptr[row] = static_cast<I>(start);
    const int32_t len = ctx.row_len[row];
    if (len <= 0 || src < 0 || src >= static_cast<int64_t>(ctx.n)) {
        return;
    }
    const int64_t edge_begin = static_cast<int64_t>(ctx.rowptr[src]);
    const int64_t edge_end = static_cast<int64_t>(ctx.rowptr[src + 1]);
    if (edge_begin < 0 || edge_begin >= edge_end || edge_end > static_cast<int64_t>(ctx.e)) {
        return;
    }
    const uint64_t degree = static_cast<uint64_t>(edge_end - edge_begin);
    if (ctx.keep_all != 0u) {
        SampleKeepAll(ctx, start, edge_begin, static_cast<uint32_t>(len));
    } else if (ctx.replace != 0u) {
        SampleReplace(ctx, row, start, edge_begin, static_cast<uint32_t>(len), degree);
    } else {
        SampleNoReplace(ctx, row, start, edge_begin, static_cast<uint32_t>(len), degree);
    }
}

template <class I>
__simt_callee__ __aicore__ inline void StageSample(const SampleAdjCtx<I>& ctx)
{
    for (uint64_t row = ctx.tid; row < ctx.q; row += ctx.stride) {
        SampleOneRow(ctx, row);
    }
}

template <class I>
__simt_callee__ __aicore__ inline void StagePresence(const SampleAdjCtx<I>& ctx)
{
    const uint64_t total = static_cast<uint64_t>(ctx.stats[0]);
    for (uint64_t pos = ctx.tid; pos < total; pos += ctx.stride) {
        const int32_t target = ctx.tmp_target[pos];
        if (target >= 0 && static_cast<uint32_t>(target) < ctx.domain) {
            ctx.map[target] = 1;
        } else {
            AddError(ctx.scratch, ctx.core,
                     target < 0 ? kSampleAdjErrCol : kSampleAdjErrTargetRange);
        }
    }
}

template <class I>
__simt_callee__ __aicore__ inline void StageMapChunk(const SampleAdjCtx<I>& ctx)
{
    const uint32_t lane = ctx.tid % 32u;
    for (uint64_t chunk = ctx.tid / 32u; chunk < ctx.n_chunks; chunk += ctx.stride / 32u) {
        int32_t present[8];
        int32_t lane_total = 0;
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint64_t node = chunk * 256u + static_cast<uint64_t>(lane) * 8u + j;
            int32_t flag = 0;
            if (node < ctx.domain && ctx.map[node] == 1 && ctx.seed_idx[node] < 0) {
                flag = 1;
            }
            present[j] = flag;
            lane_total += flag;
        }
        int32_t inclusive = lane_total;
        for (uint32_t offset = 1u; offset < 32u; offset *= 2u) {
            const int32_t prev = asc_shfl_up(inclusive, offset);
            if (lane >= offset) {
                inclusive += prev;
            }
        }
        int32_t rank = inclusive - lane_total;
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint64_t node = chunk * 256u + static_cast<uint64_t>(lane) * 8u + j;
            if (node < ctx.domain) {
                ctx.map[node] = present[j] != 0 ? rank : -1;
            }
            rank += present[j];
        }
        if (lane == 31u) {
            ctx.scratch[ctx.n_sum_offset + chunk] = inclusive;
        }
    }
}

template <class I>
__simt_callee__ __aicore__ inline void StageMapTotal(const SampleAdjCtx<I>& ctx)
{
    if (ctx.tid >= 32u) {
        return;
    }
    int64_t carry = 0;
    ScanSums<I>(ctx.scratch + ctx.n_sum_offset, ctx.n_chunks, ctx.tid, carry);
    if (ctx.tid == 0u) {
        ctx.stats[2] = carry;
    }
}

template <class I>
__simt_callee__ __aicore__ inline void StageMapAssign(const SampleAdjCtx<I>& ctx)
{
    for (uint64_t node = ctx.tid; node < ctx.domain; node += ctx.stride) {
        const int32_t seed_pos = ctx.seed_idx[node];
        if (seed_pos >= 0) {
            ctx.map[node] = seed_pos;
            continue;
        }
        const int32_t rank = ctx.map[node];
        if (rank < 0) {
            ctx.map[node] = -1;
            continue;
        }
        const int64_t local = static_cast<int64_t>(ctx.q) +
            static_cast<int64_t>(ctx.scratch[ctx.n_sum_offset + node / 256u]) + rank;
        ctx.map[node] = static_cast<int32_t>(local);
        ctx.n_id[local] = static_cast<I>(node);
    }
}

template <class I>
__simt_callee__ __aicore__ inline void StageMapScatter(const SampleAdjCtx<I>& ctx)
{
    const uint64_t total = static_cast<uint64_t>(ctx.stats[0]);
    for (uint64_t pos = ctx.tid; pos < total; pos += ctx.stride) {
        const int32_t target = ctx.tmp_target[pos];
        const int32_t mapped = (target >= 0 && static_cast<uint32_t>(target) < ctx.domain)
            ? ctx.map[target] : -1;
        ctx.tmp_target[pos] = mapped;
    }
}

template <class I>
__simt_callee__ __aicore__ inline void StageSort(const SampleAdjCtx<I>& ctx)
{
    for (uint64_t row = ctx.tid; row < ctx.q; row += ctx.stride) {
        const uint64_t start = static_cast<uint64_t>(ctx.out_rowptr[row]);
        const uint64_t end = static_cast<uint64_t>(ctx.out_rowptr[row + 1u]);
        if (end > start) {
            SortRow(ctx.tmp_target + start, ctx.tmp_eid + start, end - start);
            for (uint64_t pos = start; pos < end; ++pos) {
                ctx.out_col[pos] = static_cast<I>(ctx.tmp_target[pos]);
                ctx.out_eid[pos] = static_cast<I>(ctx.tmp_eid[pos]);
            }
        }
    }
}

}  // namespace sample_adj_a35
}  // namespace opsgnn

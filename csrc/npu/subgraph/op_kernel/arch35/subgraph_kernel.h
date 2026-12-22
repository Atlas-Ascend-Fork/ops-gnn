/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Induced CSR subgraph SIMT stages for Ascend 950 (arch35).
//
// Each of the six kernel launches performs one stage on the current stream:
//   0 initialize mapping to -1
//   1 map selected node -> position in `nodes`
//   2 count kept edges per selected row (out_rowptr[i])
//   3 256-row chunked exclusive scan of row counts (sums[chunk] = chunk total)
//   4 exclusive scan of chunk sums and total count
//   5 scatter destinations/edge ids and add chunk sums to row offsets
//
// Stage bit 3 (`thread_rows`) selects 32-rows-per-warp (one row per lane) with
// degree > 16 rows handled by the whole warp; otherwise one warp owns a row.

#pragma once

#include "kernel_operator.h"

namespace opsgnn {

using namespace AscendC;

template <class I>
__simt_callee__ __aicore__ inline void SubgraphCountHeavyRows(
    __gm__ I* col, __gm__ int32_t* map, __gm__ I* out_rowptr,
    uint32_t group, uint32_t lane, I begin, I end, bool heavy)
{
    uint32_t mask = Simt::WarpBallotSync(heavy);
    while (mask) {
        uint32_t owner = 0;
        while (!(mask & (1u << owner))) {
            ++owner;
        }
        const I first = Simt::WarpShflSync(begin, owner);
        const I last = Simt::WarpShflSync(end, owner);
        I total = 0;
        for (I base = first; base < last; base += 32) {
            const I j = base + lane;
            total += Simt::Popc(Simt::WarpBallotSync(j < last && map[col[j]] >= 0));
        }
        if (lane == 0) {
            out_rowptr[group + owner] = total;
        }
        mask &= mask - 1;
    }
}

template <class I>
__simt_callee__ __aicore__ inline void SubgraphStageCount(
    __gm__ I* rowptr, __gm__ I* col, __gm__ I* nodes, __gm__ int32_t* map,
    __gm__ I* out_rowptr, uint32_t q, uint32_t tid, uint32_t stride, bool thread_rows)
{
    const uint32_t lane = tid % 32;
    if (thread_rows) {
        for (uint32_t group = tid - lane; group < q; group += stride) {
            const uint32_t i = group + lane;
            I begin = 0;
            I end = 0;
            if (i < q) {
                const I u = nodes[i];
                begin = rowptr[u];
                end = rowptr[u + 1];
            }
            const bool heavy = end - begin > 16;
            if (i < q && !heavy) {
                I total = 0;
                for (I j = begin; j < end; ++j) {
                    total += map[col[j]] >= 0;
                }
                out_rowptr[i] = total;
            }
            SubgraphCountHeavyRows(col, map, out_rowptr, group, lane, begin, end, heavy);
        }
        return;
    }
    for (uint32_t i = tid / 32; i < q; i += stride / 32) {
        I total = 0;
        const I u = nodes[i];
        const I begin = rowptr[u];
        const I end = rowptr[u + 1];
        for (I base = begin; base < end; base += 32) {
            const I j = base + lane;
            const int keep = j < end && map[col[j]] >= 0;
            total += Simt::Popc(Simt::WarpBallotSync(keep));
        }
        if (lane == 0) {
            out_rowptr[i] = total;
        }
    }
}

template <class I>
__simt_callee__ __aicore__ inline void SubgraphStageChunkScan(
    __gm__ I* out_rowptr, __gm__ I* sums, uint32_t q, uint32_t tid, uint32_t stride)
{
    const uint32_t lane = tid % 32;
    const uint32_t chunks = (q + 255) / 256;
    for (uint32_t chunk = tid / 32; chunk < chunks; chunk += stride / 32) {
        I values[8];
        I total = 0;
        for (uint32_t j = 0; j < 8; ++j) {
            const uint32_t i = chunk * 256 + lane * 8 + j;
            values[j] = total;
            if (i < q) {
                total += out_rowptr[i];
            }
        }
        I inclusive = total;
        for (uint32_t offset = 1; offset < 32; offset *= 2) {
            const I prev = Simt::WarpShflUpSync(inclusive, offset);
            if (lane >= offset) {
                inclusive += prev;
            }
        }
        const I prefix = inclusive - total;
        for (uint32_t j = 0; j < 8; ++j) {
            const uint32_t i = chunk * 256 + lane * 8 + j;
            if (i < q) {
                out_rowptr[i] = prefix + values[j];
            }
        }
        if (lane == 31) {
            sums[chunk] = inclusive;
        }
    }
}

template <class I>
__simt_callee__ __aicore__ inline void SubgraphStageTotalScan(
    __gm__ I* out_rowptr, __gm__ I* count, __gm__ I* sums, uint32_t q, uint32_t tid)
{
    if (tid >= 32) {
        return;
    }
    I total = 0;
    const uint32_t chunks = (q + 255) / 256;
    for (uint32_t base = 0; base < chunks; base += 32) {
        const uint32_t i = base + tid;
        const I value = i < chunks ? sums[i] : 0;
        I inclusive = value;
        for (uint32_t offset = 1; offset < 32; offset *= 2) {
            const I prev = Simt::WarpShflUpSync(inclusive, offset);
            if (tid >= offset) {
                inclusive += prev;
            }
        }
        if (i < chunks) {
            sums[i] = total + inclusive - value;
        }
        total += Simt::WarpShflSync(inclusive, 31);
    }
    if (tid == 0) {
        count[0] = total;
        out_rowptr[q] = total;
    }
}

template <class I>
__simt_callee__ __aicore__ inline void SubgraphScatterWarpRange(
    __gm__ I* col, __gm__ int32_t* map, __gm__ I* out_col, __gm__ I* out_eid,
    I first, I last, I destination, uint32_t lane)
{
    for (I base = first; base < last; base += 32) {
        const I j = base + lane;
        const int32_t mapped = j < last ? map[col[j]] : -1;
        const uint32_t mask = Simt::WarpBallotSync(mapped >= 0);
        const uint32_t rank = Simt::Popc(mask & ((1u << lane) - 1));
        if (mapped >= 0) {
            out_col[destination + rank] = mapped;
            out_eid[destination + rank] = j;
        }
        destination += Simt::Popc(mask);
    }
}

template <class I>
__simt_callee__ __aicore__ inline void SubgraphScatterHeavyRows(
    __gm__ I* col, __gm__ int32_t* map, __gm__ I* out_col, __gm__ I* out_eid,
    uint32_t lane, I begin, I end, I pos, bool heavy)
{
    uint32_t mask = Simt::WarpBallotSync(heavy);
    while (mask) {
        uint32_t owner = 0;
        while (!(mask & (1u << owner))) {
            ++owner;
        }
        const I first = Simt::WarpShflSync(begin, owner);
        const I last = Simt::WarpShflSync(end, owner);
        const I destination = Simt::WarpShflSync(pos, owner);
        SubgraphScatterWarpRange(col, map, out_col, out_eid, first, last, destination, lane);
        mask &= mask - 1;
    }
}

template <class I>
__simt_callee__ __aicore__ inline void SubgraphScatterLightRow(
    __gm__ I* col, __gm__ int32_t* map, __gm__ I* out_col, __gm__ I* out_eid,
    I begin, I end, I pos)
{
    for (I j = begin; j < end; ++j) {
        const int32_t mapped = map[col[j]];
        if (mapped >= 0) {
            out_col[pos] = mapped;
            out_eid[pos] = j;
            ++pos;
        }
    }
}

template <class I>
__simt_callee__ __aicore__ inline void SubgraphStageScatter(
    __gm__ I* rowptr, __gm__ I* col, __gm__ I* nodes, __gm__ int32_t* map,
    __gm__ I* out_rowptr, __gm__ I* out_col, __gm__ I* out_eid, __gm__ I* sums,
    uint32_t q, uint32_t tid, uint32_t stride, bool thread_rows)
{
    const uint32_t lane = tid % 32;
    if (thread_rows) {
        for (uint32_t group = tid - lane; group < q; group += stride) {
            const uint32_t i = group + lane;
            I pos = 0;
            I begin = 0;
            I end = 0;
            if (i < q) {
                pos = out_rowptr[i] + sums[i / 256];
                out_rowptr[i] = pos;
                const I u = nodes[i];
                begin = rowptr[u];
                end = rowptr[u + 1];
            }
            const bool heavy = end - begin > 16;
            if (i < q && !heavy) {
                SubgraphScatterLightRow(col, map, out_col, out_eid, begin, end, pos);
            }
            SubgraphScatterHeavyRows(col, map, out_col, out_eid, lane, begin, end, pos, heavy);
        }
        return;
    }
    for (uint32_t i = tid / 32; i < q; i += stride / 32) {
        I pos = 0;
        if (lane == 0) {
            pos = out_rowptr[i] + sums[i / 256];
            out_rowptr[i] = pos;
        }
        pos = Simt::WarpShflSync(pos, 0);
        const I u = nodes[i];
        SubgraphScatterWarpRange(col, map, out_col, out_eid, rowptr[u], rowptr[u + 1], pos, lane);
    }
}

template <class I>
__simt_vf__ __aicore__ void SubgraphStage(
    __gm__ I* rowptr, __gm__ I* col, __gm__ I* nodes, __gm__ int32_t* map,
    __gm__ I* out_rowptr, __gm__ I* out_col, __gm__ I* out_eid, __gm__ I* out_count,
    __gm__ I* sums, uint32_t n, uint32_t q, uint32_t stage,
    uint32_t core, uint32_t cores)
{
    const uint32_t tid = core * Simt::GetThreadNum() + Simt::GetThreadIdx();
    const uint32_t stride = cores * Simt::GetThreadNum();
    const bool thread_rows = stage >= 8;
    stage &= 7;
    if (stage == 0) {
        for (uint32_t i = tid; i < n; i += stride) {
            map[i] = -1;
        }
    } else if (stage == 1) {
        for (uint32_t i = tid; i < q; i += stride) {
            map[nodes[i]] = static_cast<int32_t>(i);
        }
    } else if (stage == 2) {
        SubgraphStageCount(rowptr, col, nodes, map, out_rowptr, q, tid, stride, thread_rows);
    } else if (stage == 3) {
        SubgraphStageChunkScan(out_rowptr, sums, q, tid, stride);
    } else if (stage == 4) {
        SubgraphStageTotalScan(out_rowptr, out_count, sums, q, tid);
    } else {
        SubgraphStageScatter(rowptr, col, nodes, map, out_rowptr, out_col, out_eid, sums,
                             q, tid, stride, thread_rows);
    }
}

}  // namespace opsgnn

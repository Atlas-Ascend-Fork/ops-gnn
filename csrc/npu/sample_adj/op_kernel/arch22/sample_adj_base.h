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

#include "sample_adj_utils.h"

namespace opsgnn {
namespace sample_adj {

using namespace AscendC;

template <typename IndexT>
class SampleAdjKernelBase {
public:
    __aicore__ inline void Init(
        GM_ADDR rowptr, GM_ADDR col, GM_ADDR idx, GM_ADDR row_len,
        GM_ADDR out_rowptr, GM_ADDR out_col, GM_ADDR out_eid, GM_ADDR n_id,
        GM_ADDR tmp_target, GM_ADDR tmp_eid, GM_ADDR map, GM_ADDR seed_idx,
        GM_ADDR scratch, GM_ADDR stats, const SampleAdjTilingData& tiling)
    {
        tiling_ = tiling;
        stage_ = tiling_.stage;
        num_nodes_ = tiling_.numNodes;
        domain_ = tiling_.domain;
        num_edges_ = tiling_.numEdges;
        num_queries_ = tiling_.numQueries;
        capacity_ = tiling_.capacity;
        cores_ = tiling_.cores ? tiling_.cores : 1u;
        block_ = GetBlockIdx();
        rowptr_.SetGlobalBuffer((__gm__ IndexT*)rowptr, static_cast<uint64_t>(num_nodes_) + 1u);
        col_.SetGlobalBuffer((__gm__ IndexT*)col, num_edges_);
        idx_.SetGlobalBuffer((__gm__ IndexT*)idx, num_queries_);
        row_len_.SetGlobalBuffer((__gm__ int32_t*)row_len, num_queries_);
        out_rowptr_.SetGlobalBuffer((__gm__ IndexT*)out_rowptr, static_cast<uint64_t>(num_queries_) + 1u);
        out_col_.SetGlobalBuffer((__gm__ IndexT*)out_col, capacity_);
        out_eid_.SetGlobalBuffer((__gm__ IndexT*)out_eid, capacity_);
        n_id_.SetGlobalBuffer((__gm__ IndexT*)n_id,
                              static_cast<uint64_t>(num_queries_) + capacity_);
        tmp_target_.SetGlobalBuffer((__gm__ int32_t*)tmp_target, capacity_);
        tmp_eid_.SetGlobalBuffer((__gm__ int32_t*)tmp_eid, capacity_);
        map_.SetGlobalBuffer((__gm__ int32_t*)map, domain_);
        seed_idx_.SetGlobalBuffer((__gm__ int32_t*)seed_idx, domain_);
        const uint64_t q_chunks = (static_cast<uint64_t>(num_queries_) + 255u) / 256u;
        const uint64_t n_chunks = (static_cast<uint64_t>(domain_) + 255u) / 256u;
        const uint64_t scratch_words =
            static_cast<uint64_t>(cores_) * (2u * kSampleAdjScratchStride + 1u) +
            q_chunks + n_chunks + 8u;
        scratch_.SetGlobalBuffer((__gm__ int32_t*)scratch, scratch_words);
        stats_.SetGlobalBuffer((__gm__ int64_t*)stats, 8u);
        InitStageBuffers();
    }

protected:
    __aicore__ inline void InitStageBuffers()
    {
        if (stage_ == kSampleAdjStagePrefix) {
            pipe_.InitBuffer(len_buf_, kChunk * sizeof(int32_t));
            pipe_.InitBuffer(ptr_buf_, kChunk * sizeof(IndexT));
        } else if (stage_ == kSampleAdjStagePrepNodes) {
            pipe_.InitBuffer(idx_buf_, kChunk * sizeof(IndexT));
        } else if (stage_ == kSampleAdjStageSample) {
            pipe_.InitBuffer(e_buf_, kChunk * sizeof(int32_t));
            pipe_.InitBuffer(t_buf_, kChunk * sizeof(int32_t));
        } else if (stage_ == kSampleAdjStagePresence) {
            pipe_.InitBuffer(t_buf_, kChunk * sizeof(int32_t));
        } else if (stage_ == kSampleAdjStageMapNodes) {
            pipe_.InitBuffer(nid_buf_, kMapChunk * sizeof(IndexT));
        } else if (stage_ == kSampleAdjStageMapScatter) {
            pipe_.InitBuffer(chunk_buf_, kChunk * sizeof(int32_t));
        } else if (stage_ == kSampleAdjStageSortRows) {
            pipe_.InitBuffer(sort_col_buf_, kSampleAdjSortCapPairs * sizeof(int32_t));
            pipe_.InitBuffer(sort_eid_buf_, kSampleAdjSortCapPairs * sizeof(int32_t));
            pipe_.InitBuffer(out_col_buf_, kOutChunk * sizeof(IndexT));
            pipe_.InitBuffer(out_eid_buf_, kOutChunk * sizeof(IndexT));
        }
    }

    __aicore__ inline void FlushSampleChunk(const LocalTensor<int32_t>& e_local,
                                            const LocalTensor<int32_t>& t_local,
                                            uint32_t count, uint64_t base)
    {
        if (count == 0u) {
            return;
        }
        SyncS2Mte3();
        const DataCopyExtParams cp{1, count * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
        DataCopyPad(tmp_eid_[base], e_local, cp);
        DataCopyPad(tmp_target_[base], t_local, cp);
        SyncMte3S();
    }

    __aicore__ inline void EmitSample(const LocalTensor<int32_t>& e_local,
                                      const LocalTensor<int32_t>& t_local,
                                      uint32_t& staged, uint64_t flush_base,
                                      uint64_t& emitted, int64_t edge, int64_t target,
                                      int32_t& error)
    {
        if (target < 0) {
            error |= kSampleAdjErrCol;
            target = 0;
        } else if (target >= static_cast<int64_t>(domain_)) {
            error |= kSampleAdjErrTargetRange;
            target = 0;
        }
        e_local.SetValue(staged, static_cast<int32_t>(edge));
        t_local.SetValue(staged, static_cast<int32_t>(target));
        ++staged;
        if (staged == kChunk) {
            FlushSampleChunk(e_local, t_local, staged, flush_base + emitted);
            emitted += staged;
            staged = 0;
        }
    }

    __aicore__ inline void SampleKeepAllRow(uint64_t row, uint64_t out_start,
                                             int64_t edge_begin, int64_t edge_end,
                                             uint32_t len, LocalTensor<int32_t>& e_local,
                                             LocalTensor<int32_t>& t_local, int32_t& error)
    {
        (void)row;
        (void)edge_end;
        uint32_t staged = 0;
        uint64_t emitted = 0;
        const uint64_t flush_base = out_start;
        for (uint32_t j = 0; j < len; ++j) {
            const int64_t edge = edge_begin + static_cast<int64_t>(j);
            EmitSample(e_local, t_local, staged, flush_base, emitted, edge,
                       static_cast<int64_t>(col_.GetValue(edge)), error);
        }
        FlushSampleChunk(e_local, t_local, staged, flush_base + emitted);
    }

    __aicore__ inline void SampleReplaceRow(uint64_t row, uint64_t out_start,
                                            int64_t edge_begin, int64_t edge_end,
                                            uint32_t len, LocalTensor<int32_t>& e_local,
                                            LocalTensor<int32_t>& t_local, int32_t& error)
    {
        uint32_t staged = 0;
        uint64_t emitted = 0;
        const uint64_t flush_base = out_start;
        const uint64_t degree = static_cast<uint64_t>(edge_end - edge_begin);
        for (uint32_t j = 0; j < len; ++j) {
            const uint32_t state = Mix32(
                tiling_.seed ^ (static_cast<uint32_t>(row) * 0x9E3779B1u) ^
                (j * 0x85EBCA77u));
            const uint64_t local = (static_cast<uint64_t>(state) * degree) >> 32;
            const int64_t edge = edge_begin + static_cast<int64_t>(local);
            EmitSample(e_local, t_local, staged, flush_base, emitted, edge,
                       static_cast<int64_t>(col_.GetValue(edge)), error);
        }
        FlushSampleChunk(e_local, t_local, staged, flush_base + emitted);
    }

    __aicore__ inline bool PickNoReplace(uint64_t row, uint64_t pos, uint64_t remaining,
                                         uint32_t need) const
    {
        if (remaining <= static_cast<uint64_t>(need)) {
            return true;
        }
        const uint32_t state = Mix32(
            tiling_.seed ^ ((static_cast<uint32_t>(row) + 1u) * 0x9E3779B1u) ^
            ((static_cast<uint32_t>(pos) + 1u) * 0x85EBCA77u));
        const uint64_t draw = (static_cast<uint64_t>(state) * remaining) >> 32;
        return draw < static_cast<uint64_t>(need);
    }

    __aicore__ inline void SampleNoReplaceRow(uint64_t row, uint64_t out_start,
                                              int64_t edge_begin, int64_t edge_end,
                                              uint32_t len, LocalTensor<int32_t>& e_local,
                                              LocalTensor<int32_t>& t_local, int32_t& error)
    {
        uint32_t staged = 0;
        uint64_t emitted = 0;
        const uint64_t flush_base = out_start;
        const uint64_t degree = static_cast<uint64_t>(edge_end - edge_begin);
        uint64_t remaining = degree;
        uint32_t need = len;
        for (uint64_t pos = 0; pos < degree && need > 0u; ++pos) {
            if (PickNoReplace(row, pos, remaining, need)) {
                const int64_t edge = edge_begin + static_cast<int64_t>(pos);
                EmitSample(e_local, t_local, staged, flush_base, emitted, edge,
                           static_cast<int64_t>(col_.GetValue(edge)), error);
                --need;
            }
            --remaining;
        }
        FlushSampleChunk(e_local, t_local, staged, flush_base + emitted);
    }

    __aicore__ inline void SampleRowRange(uint64_t row_begin, uint64_t row_end,
                                          LocalTensor<int32_t>& e_local,
                                          LocalTensor<int32_t>& t_local, int32_t& error)
    {
        for (uint64_t row = row_begin; row < row_end; ++row) {
            const int64_t out_start = static_cast<int64_t>(out_rowptr_.GetValue(row));
            const int64_t out_end = static_cast<int64_t>(out_rowptr_.GetValue(row + 1u));
            if (out_end <= out_start) {
                continue;
            }
            const int64_t src = static_cast<int64_t>(idx_.GetValue(row));
            if (src < 0 || src >= static_cast<int64_t>(num_nodes_)) {
                continue;
            }
            const int64_t edge_begin = static_cast<int64_t>(rowptr_.GetValue(src));
            const int64_t edge_end = static_cast<int64_t>(rowptr_.GetValue(src + 1u));
            if (edge_begin < 0 || edge_begin >= edge_end ||
                edge_end > static_cast<int64_t>(num_edges_)) {
                continue;
            }
            const uint32_t len = static_cast<uint32_t>(out_end - out_start);
            if (tiling_.keepAll != 0u) {
                SampleKeepAllRow(row, out_start, edge_begin, edge_end, len,
                                 e_local, t_local, error);
            } else if (tiling_.replace != 0u) {
                SampleReplaceRow(row, out_start, edge_begin, edge_end, len,
                                 e_local, t_local, error);
            } else {
                SampleNoReplaceRow(row, out_start, edge_begin, edge_end, len,
                                   e_local, t_local, error);
            }
        }
    }

    SampleAdjTilingData tiling_{};
    uint32_t stage_ = 0;
    uint32_t num_nodes_ = 0;
    uint32_t domain_ = 0;
    uint32_t num_edges_ = 0;
    uint32_t num_queries_ = 0;
    uint32_t capacity_ = 0;
    uint32_t cores_ = 1;
    uint32_t block_ = 0;
    TPipe pipe_;
    TBuf<QuePosition::VECCALC> len_buf_;
    TBuf<QuePosition::VECCALC> ptr_buf_;
    TBuf<QuePosition::VECCALC> idx_buf_;
    TBuf<QuePosition::VECCALC> e_buf_;
    TBuf<QuePosition::VECCALC> t_buf_;
    TBuf<QuePosition::VECCALC> nid_buf_;
    TBuf<QuePosition::VECCALC> chunk_buf_;
    TBuf<QuePosition::VECCALC> sort_col_buf_;
    TBuf<QuePosition::VECCALC> sort_eid_buf_;
    TBuf<QuePosition::VECCALC> out_col_buf_;
    TBuf<QuePosition::VECCALC> out_eid_buf_;
    GlobalTensor<IndexT> rowptr_, col_, idx_, out_rowptr_, out_col_, out_eid_, n_id_;
    GlobalTensor<int32_t> row_len_, tmp_target_, tmp_eid_, map_, seed_idx_, scratch_;
    GlobalTensor<int64_t> stats_;
};

}  // namespace sample_adj
}  // namespace opsgnn

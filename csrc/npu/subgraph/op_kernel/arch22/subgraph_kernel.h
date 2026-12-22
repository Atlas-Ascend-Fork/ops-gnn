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

// Induced CSR subgraph kernel for A2/A3 (arch22).
//
// Given a CSR graph (rowptr, col) and a unique node subset `nodes`, emit the
// induced subgraph in `nodes` order:
//   out_rowptr[i]..out_rowptr[i+1] holds the kept edges of row i,
//   out_col[p] is the destination relabelled to its position in `nodes`,
//   out_eid[p] is the original `col` index of the edge.
// Duplicate edges keep their input order.
//
// Large subgraphs run four phases (build map / count / prefix / scatter) so
// multiple AIVs share the work; tiny subgraphs use a single-block single-pass
// path with lower launch overhead. When n and q fit in 16 bits the node map is
// replicated in UB as uint16 bit patterns (0xFFFF = absent), avoiding random
// global-memory lookups per edge.

#include "kernel_operator.h"

#include "subgraph_tiling.h"

namespace opsgnn {

using namespace AscendC;

template <typename IndexT>
class SubgraphKernel {
public:
    __aicore__ inline void Init(GM_ADDR rowptr, GM_ADDR col, GM_ADDR nodes,
                                GM_ADDR mapping, GM_ADDR out_rowptr, GM_ADDR out_col,
                                GM_ADDR out_eid, GM_ADDR out_count,
                                uint32_t num_nodes, uint32_t num_edges,
                                uint32_t num_selected, uint32_t phase)
    {
        num_nodes_ = num_nodes;
        num_edges_capacity_ = num_edges;
        num_selected_ = num_selected;
        phase_ = phase;
        rowptr_.SetGlobalBuffer((__gm__ IndexT*)rowptr, num_nodes + 1);
        col_.SetGlobalBuffer((__gm__ IndexT*)col);
        nodes_.SetGlobalBuffer((__gm__ IndexT*)nodes, num_selected);
        mapping_.SetGlobalBuffer((__gm__ int32_t*)mapping, num_nodes);
        out_rowptr_.SetGlobalBuffer((__gm__ IndexT*)out_rowptr, num_selected + 1);
        out_col_.SetGlobalBuffer((__gm__ IndexT*)out_col);
        out_eid_.SetGlobalBuffer((__gm__ IndexT*)out_eid);
        out_count_.SetGlobalBuffer((__gm__ IndexT*)out_count, 1);

        // Single-block fallback can cache a medium-sized int32 map in UB.
        use_local_map_ = phase == 4 && num_nodes >= 4096 && num_nodes <= 16384;
        // UB uint16 map: positions are in [0, 65535], 0xFFFF is the absent
        // sentinel. When q == n every node is selected, so the full range fits.
        use_local16_ = num_selected > 0 && num_selected <= 65536 && num_nodes <= 65536;
        dense16_ = num_selected == num_nodes;

        pipe_.InitBuffer(fill_buffer_, 4096 * sizeof(int32_t));
        if (use_local_map_) {
            pipe_.InitBuffer(local_map_buffer_, 16384 * sizeof(int32_t));
        }
        if (use_local16_) {
            pipe_.InitBuffer(local16_buffer_, ((num_nodes + 31u) / 32u) * 32u * sizeof(int16_t));
        }
    }

    __aicore__ inline void Process()
    {
        // Flush scalar GM writes from the previous phase and read fresh data.
        DataCacheCleanAndInvalid<IndexT, CacheLine::ENTIRE_DATA_CACHE>(out_rowptr_);
        if (phase_ == 0) {
            BuildMap();
        } else if (phase_ == 1) {
            if (use_local16_) {
                BuildLocal16();
            }
            CountRows();
        } else if (phase_ == 2) {
            PrefixRows();
        } else if (phase_ == 3) {
            if (use_local16_) {
                BuildLocal16();
            }
            ScatterOutputs();
        } else {
            if (use_local16_) {
                BuildLocal16();
            }
            SinglePass();
        }
        DataCacheCleanAndInvalid<IndexT, CacheLine::ENTIRE_DATA_CACHE>(out_rowptr_);
    }

private:
    // Build the replicated UB map from the requested node list (nodes unique).
    __aicore__ inline void BuildLocal16()
    {
        map16_ = local16_buffer_.Get<int16_t>();
        const uint32_t length = ((num_nodes_ + 31u) / 32u) * 32u;
        Duplicate(map16_, static_cast<int16_t>(-1), length);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t i = 0; i < num_selected_; ++i) {
            const int32_t node = static_cast<int32_t>(nodes_.GetValue(i));
            map16_.SetValue(node, static_cast<int16_t>(i));
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline int32_t Lookup(int64_t node)
    {
        if (use_local16_) {
            const uint16_t raw = static_cast<uint16_t>(map16_.GetValue(node));
            if (dense16_) {
                return static_cast<int32_t>(raw);
            }
            return raw == 0xFFFFu ? -1 : static_cast<int32_t>(raw);
        }
        return use_local_map_ ? local_map_.GetValue(node) : mapping_.GetValue(node);
    }

    // Phase 0: initialize the global int32 mapping to -1 and write selected
    // node positions. Blocks own complete 64-byte cache lines.
    __aicore__ inline void BuildMap()
    {
        uint32_t map_begin = 0;
        uint32_t map_end = num_nodes_;
        if (GetBlockNum() > 1) {
            const uint64_t groups = (static_cast<uint64_t>(num_nodes_) + 15) / 16;
            map_begin = static_cast<uint32_t>(16 * (groups * GetBlockIdx() / GetBlockNum()));
            const uint64_t boundary = 16 * (groups * (GetBlockIdx() + 1) / GetBlockNum());
            map_end = boundary < static_cast<uint64_t>(num_nodes_)
                ? static_cast<uint32_t>(boundary) : num_nodes_;
        }
        if (use_local_map_) {
            local_map_ = local_map_buffer_.Get<int32_t>();
            Duplicate(local_map_, -1, (num_nodes_ + 7) / 8 * 8);
            PipeBarrier<PIPE_ALL>();
        } else if (num_nodes_ < 4096) {
            for (uint32_t i = map_begin; i < map_end; ++i) {
                mapping_.SetValue(i, -1);
            }
        } else {
            auto fill = fill_buffer_.Get<int32_t>();
            Duplicate(fill, -1, 4096);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t off = map_begin; off < map_end; off += 4096) {
                const uint32_t length = map_end - off < 4096 ? map_end - off : 4096;
                DataCopyExtParams params{1, static_cast<uint32_t>(length * sizeof(int32_t)), 0, 0, 0};
                DataCopyPad(mapping_[off], fill, params);
            }
            PipeBarrier<PIPE_ALL>();
        }
        for (uint32_t i = 0; i < num_selected_; ++i) {
            const int64_t node = nodes_.GetValue(i);
            if (node >= map_begin && node < map_end) {
                if (use_local_map_) {
                    local_map_.SetValue(node, i);
                } else {
                    mapping_.SetValue(node, i);
                }
            }
        }
    }

    // Clamp a CSR row interval to the graph extents.
    __aicore__ inline void RowBounds(int64_t node, int64_t& begin, int64_t& end)
    {
        begin = rowptr_.GetValue(node);
        end = rowptr_.GetValue(node + 1);
        if (begin < 0) {
            begin = 0;
        }
        const int64_t capacity = static_cast<int64_t>(num_edges_capacity_);
        if (end > capacity) {
            end = capacity;
        }
    }

    // Phase 1: count kept edges of every selected row into out_rowptr[0..q).
    __aicore__ inline void CountRows()
    {
        constexpr uint32_t kLineElements = 64 / sizeof(IndexT);
        const uint32_t groups = (num_selected_ + kLineElements - 1) / kLineElements;
        const uint32_t first =
            kLineElements * static_cast<uint32_t>(static_cast<uint64_t>(groups) * GetBlockIdx() / GetBlockNum());
        const uint32_t last = kLineElements * static_cast<uint32_t>(
            static_cast<uint64_t>(groups) * (GetBlockIdx() + 1) / GetBlockNum());
        for (uint32_t i = first; i < last && i < num_selected_; ++i) {
            int64_t count = 0;
            const int64_t node = nodes_.GetValue(i);
            if (node >= 0 && node < num_nodes_) {
                int64_t begin = 0;
                int64_t end = 0;
                RowBounds(node, begin, end);
                for (int64_t edge = begin; edge < end; ++edge) {
                    const int64_t dst = col_.GetValue(edge);
                    if (dst >= 0 && dst < num_nodes_ && Lookup(dst) >= 0) {
                        ++count;
                    }
                }
            }
            out_rowptr_.SetValue(i, count);
        }
    }

    // Phase 2: exclusive prefix sum of row counts; single block owns the order.
    __aicore__ inline void PrefixRows()
    {
        int64_t total = 0;
        for (uint32_t i = 0; i < num_selected_; ++i) {
            const int64_t count = out_rowptr_.GetValue(i);
            out_rowptr_.SetValue(i, total);
            total += count;
        }
        out_rowptr_.SetValue(num_selected_, total);
        out_count_.SetValue(0, total);
    }

    // Locate the first selected row contributing to output position `first`.
    __aicore__ inline uint32_t FindFirstRow(uint64_t first)
    {
        uint32_t lo = 0;
        uint32_t hi = num_selected_;
        while (lo < hi) {
            const uint32_t mid = lo + (hi - lo) / 2;
            if (static_cast<uint64_t>(out_rowptr_.GetValue(mid + 1)) <= first) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo;
    }

    __aicore__ inline void ScatterRow(uint32_t row, uint64_t first, uint64_t last)
    {
        if (static_cast<uint64_t>(out_rowptr_.GetValue(row + 1)) <= first) {
            return;
        }
        const int64_t node = nodes_.GetValue(row);
        if (node < 0 || node >= num_nodes_) {
            return;
        }
        int64_t begin = 0;
        int64_t end = 0;
        RowBounds(node, begin, end);
        uint64_t position = static_cast<uint64_t>(out_rowptr_.GetValue(row));
        for (int64_t edge = begin; edge < end && position < last; ++edge) {
            const int64_t dst = col_.GetValue(edge);
            if (dst < 0 || dst >= num_nodes_) {
                continue;
            }
            const int32_t mapped = Lookup(dst);
            if (mapped < 0) {
                continue;
            }
            if (position >= first) {
                out_col_.SetValue(position, mapped);
                out_eid_.SetValue(position, edge);
            }
            ++position;
        }
    }

    // Phase 3: scatter kept destinations and edge ids into their output slots.
    __aicore__ inline void ScatterOutputs()
    {
        const uint64_t total = static_cast<uint64_t>(out_count_.GetValue(0));
        constexpr uint32_t kLineElements = 64 / sizeof(IndexT);
        const uint64_t groups = (total + kLineElements - 1) / kLineElements;
        const uint64_t first = kLineElements * (groups * GetBlockIdx() / GetBlockNum());
        const uint64_t boundary = kLineElements * (groups * (GetBlockIdx() + 1) / GetBlockNum());
        const uint64_t last = boundary < total ? boundary : total;
        if (first >= last) {
            return;
        }
        for (uint32_t row = FindFirstRow(first); row < num_selected_; ++row) {
            if (static_cast<uint64_t>(out_rowptr_.GetValue(row)) >= last) {
                break;
            }
            ScatterRow(row, first, last);
        }
    }

    __aicore__ inline void EmitSingleRow(int64_t node, int64_t& count)
    {
        if (node < 0 || node >= static_cast<int64_t>(num_nodes_)) {
            return;
        }
        int64_t begin = 0;
        int64_t end = 0;
        RowBounds(node, begin, end);
        for (int64_t edge = begin; edge < end; ++edge) {
            const int64_t dst = col_.GetValue(edge);
            if (dst < 0 || dst >= static_cast<int64_t>(num_nodes_)) {
                continue;
            }
            const int32_t mapped = Lookup(dst);
            if (mapped >= 0) {
                out_col_.SetValue(count, mapped);
                out_eid_.SetValue(count, edge);
                ++count;
            }
        }
    }

    // Single-block single-pass path for small subgraphs (phase 4).
    __aicore__ inline void SinglePass()
    {
        BuildMap();
        int64_t count = 0;
        out_rowptr_.SetValue(0, 0);
        for (uint32_t i = 0; i < num_selected_; ++i) {
            EmitSingleRow(nodes_.GetValue(i), count);
            out_rowptr_.SetValue(i + 1, count);
        }
        out_count_.SetValue(0, count);
    }

    uint32_t num_nodes_ = 0;
    uint32_t num_edges_capacity_ = 0;
    uint32_t num_selected_ = 0;
    uint32_t phase_ = 0;
    bool use_local_map_ = false;
    bool use_local16_ = false;
    bool dense16_ = false;
    TPipe pipe_;
    TBuf<QuePosition::VECCALC> fill_buffer_;
    TBuf<QuePosition::VECCALC> local_map_buffer_;
    TBuf<QuePosition::VECCALC> local16_buffer_;
    LocalTensor<int32_t> local_map_;
    LocalTensor<int16_t> map16_;
    GlobalTensor<IndexT> rowptr_, col_, nodes_, out_rowptr_, out_col_, out_eid_, out_count_;
    GlobalTensor<int32_t> mapping_;
};

}  // namespace opsgnn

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

#include "sample_adj_base.h"

namespace opsgnn {
namespace sample_adj {

using namespace AscendC;

template <typename IndexT>
class SampleAdjKernel : public SampleAdjKernelBase<IndexT> {
    using Base = SampleAdjKernelBase<IndexT>;
    using Base::tiling_;
    using Base::stage_;
    using Base::num_nodes_;
    using Base::domain_;
    using Base::num_edges_;
    using Base::num_queries_;
    using Base::capacity_;
    using Base::cores_;
    using Base::block_;
    using Base::pipe_;
    using Base::len_buf_;
    using Base::ptr_buf_;
    using Base::idx_buf_;
    using Base::e_buf_;
    using Base::t_buf_;
    using Base::nid_buf_;
    using Base::chunk_buf_;
    using Base::sort_col_buf_;
    using Base::sort_eid_buf_;
    using Base::out_col_buf_;
    using Base::out_eid_buf_;
    using Base::rowptr_;
    using Base::col_;
    using Base::idx_;
    using Base::out_rowptr_;
    using Base::out_col_;
    using Base::out_eid_;
    using Base::n_id_;
    using Base::row_len_;
    using Base::tmp_target_;
    using Base::tmp_eid_;
    using Base::map_;
    using Base::seed_idx_;
    using Base::scratch_;
    using Base::stats_;
    using Base::SampleRowRange;

public:
    __aicore__ inline void Process()
    {
        DataCacheCleanAndInvalid<IndexT, CacheLine::ENTIRE_DATA_CACHE>(out_rowptr_);
        if (stage_ == kSampleAdjStagePlanRows) {
            PlanRows();
        } else if (stage_ == kSampleAdjStagePrefix) {
            PrefixRows();
        } else if (stage_ == kSampleAdjStagePrepNodes) {
            PrepNodes();
        } else if (stage_ == kSampleAdjStageSample) {
            SampleRows();
        } else if (stage_ == kSampleAdjStagePresence) {
            MarkPresence();
        } else if (stage_ == kSampleAdjStageScanBlocks) {
            ScanBlocks();
        } else if (stage_ == kSampleAdjStageMapNodes) {
            MapNodes();
        } else if (stage_ == kSampleAdjStageMapScatter) {
            MapScatter();
        } else if (stage_ == kSampleAdjStageSortRows) {
            SortRows();
        } else if (stage_ == kSampleAdjStageSortLarge) {
            SortLarge();
        }
        DataCacheCleanAndInvalid<IndexT, CacheLine::ENTIRE_DATA_CACHE>(out_rowptr_);
    }

private:
    __aicore__ inline int32_t RowLengthForDegree(int64_t degree) const
    {
        if (tiling_.keepAll != 0u) {
            return static_cast<int32_t>(degree);
        }
        if (degree <= 0) {
            return 0;
        }
        if (tiling_.replace != 0u) {
            return static_cast<int32_t>(tiling_.numNeighbors);
        }
        const uint32_t count = degree < static_cast<int64_t>(tiling_.numNeighbors)
            ? static_cast<uint32_t>(degree) : tiling_.numNeighbors;
        return static_cast<int32_t>(count);
    }

    __aicore__ inline void PlanRows()
    {
        uint64_t row_begin = 0;
        uint64_t row_end = 0;
        AlignedUnitRange(num_queries_, block_, cores_, row_begin, row_end);
        int32_t error = 0;
        for (uint64_t row = row_begin; row < row_end; ++row) {
            const int64_t src = static_cast<int64_t>(idx_.GetValue(row));
            int32_t len = 0;
            if (src < 0 || src >= static_cast<int64_t>(num_nodes_)) {
                error |= kSampleAdjErrIdx;
            } else {
                const int64_t start = static_cast<int64_t>(rowptr_.GetValue(src));
                const int64_t finish = static_cast<int64_t>(rowptr_.GetValue(src + 1));
                if (start < 0 || start > finish || finish > static_cast<int64_t>(num_edges_)) {
                    error |= kSampleAdjErrRowptr;
                } else {
                    len = RowLengthForDegree(finish - start);
                }
            }
            row_len_.SetValue(row, len);
        }
        scratch_.SetValue(static_cast<uint64_t>(block_) * kSampleAdjScratchStride, error);
    }
    __aicore__ inline void PrefixWriteEmpty()
    {
        auto ptr_local = ptr_buf_.template Get<IndexT>();
        ptr_local.SetValue(0, static_cast<IndexT>(0));
        SyncS2Mte3();
        DataCopyExtParams cp{1, static_cast<uint32_t>(sizeof(IndexT)), 0, 0, 0};
        DataCopyPad(out_rowptr_[0], ptr_local, cp);
        SyncMte3S();
        stats_.SetValue(0, 0);
        stats_.SetValue(1, 0);
    }

    __aicore__ inline void PrefixChunk(uint64_t base, uint32_t count,
                                       LocalTensor<int32_t>& len_local,
                                       LocalTensor<IndexT>& ptr_local,
                                       uint64_t& total, int32_t& max_len, bool& overflow)
    {
        const DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
        DataCopyExtParams load{1, count * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
        DataCopyPad(len_local, row_len_[base], load, pad);
        SyncMte2S();
        for (uint32_t j = 0; j < count; ++j) {
            int32_t len = len_local.GetValue(j);
            if (len < 0) {
                len = 0;
            }
            if (len > max_len) {
                max_len = len;
            }
            total += static_cast<uint64_t>(static_cast<uint32_t>(len));
            if (total > static_cast<uint64_t>(kSampleAdjLimitI32)) {
                overflow = true;
            }
            const uint64_t value = overflow
                ? static_cast<uint64_t>(kSampleAdjLimitI32) : total;
            ptr_local.SetValue(j, static_cast<IndexT>(value));
        }
        SyncS2Mte3();
        DataCopyExtParams store{1, count * static_cast<uint32_t>(sizeof(IndexT)), 0, 0, 0};
        DataCopyPad(out_rowptr_[base + 1u], ptr_local, store);
        SyncMte3S();
        SyncS2Mte2();
    }

    __aicore__ inline void PrefixRows()
    {
        auto len_local = len_buf_.template Get<int32_t>();
        if (num_queries_ == 0u) {
            PrefixWriteEmpty();
            return;
        }
        auto ptr_local = ptr_buf_.template Get<IndexT>();
        ptr_local.SetValue(0, static_cast<IndexT>(0));
        SyncS2Mte3();
        DataCopyExtParams one{1, static_cast<uint32_t>(sizeof(IndexT)), 0, 0, 0};
        DataCopyPad(out_rowptr_[0], ptr_local, one);
        SyncMte3S();

        uint64_t total = 0;
        int32_t max_len = 0;
        bool overflow = false;
        for (uint64_t base = 0; base < num_queries_; base += kChunk) {
            const uint32_t count = static_cast<uint32_t>(
                (num_queries_ - base) < kChunk ? (num_queries_ - base) : kChunk);
            PrefixChunk(base, count, len_local, ptr_local, total, max_len, overflow);
        }
        stats_.SetValue(0, static_cast<int64_t>(total));
        stats_.SetValue(1, static_cast<int64_t>(max_len));
        if (overflow) {
            int32_t error = scratch_.GetValue(0u);
            scratch_.SetValue(0u, error | kSampleAdjErrSize);
        }
    }
    __aicore__ inline void PrepNodes()
    {
        uint64_t node_begin = 0;
        uint64_t node_end = 0;
        AlignedUnitRange(domain_, block_, cores_, node_begin, node_end);
        for (uint64_t node = node_begin; node < node_end; ++node) {
            seed_idx_.SetValue(node, -1);
            map_.SetValue(node, 0);
        }
        if (node_begin < node_end) {
            auto idx_local = idx_buf_.template Get<IndexT>();
            const DataCopyPadExtParams<IndexT> pad{false, 0, 0, 0};
            for (uint64_t base = 0; base < num_queries_; base += kChunk) {
                const uint32_t count = static_cast<uint32_t>(
                    (num_queries_ - base) < kChunk ? (num_queries_ - base) : kChunk);
                DataCopyExtParams load{1, count * static_cast<uint32_t>(sizeof(IndexT)), 0, 0, 0};
                DataCopyPad(idx_local, idx_[base], load, pad);
                SyncMte2S();
                for (uint32_t j = 0; j < count; ++j) {
                    const int64_t src = static_cast<int64_t>(idx_local.GetValue(j));
                    if (src >= static_cast<int64_t>(node_begin) &&
                        src < static_cast<int64_t>(node_end)) {
                        seed_idx_.SetValue(static_cast<uint64_t>(src),
                                           static_cast<int32_t>(base + j));
                    }
                }
                SyncS2Mte2();
            }
        }
        // Copy seed ids into n_id[0..Q) using byte-granular MTE3 stores.
        auto idx_local = idx_buf_.template Get<IndexT>();
        const DataCopyPadExtParams<IndexT> pad{false, 0, 0, 0};
        for (uint64_t base = static_cast<uint64_t>(block_) * kChunk;
             base < num_queries_; base += static_cast<uint64_t>(cores_) * kChunk) {
            const uint32_t count = static_cast<uint32_t>(
                (num_queries_ - base) < kChunk ? (num_queries_ - base) : kChunk);
            DataCopyExtParams load{1, count * static_cast<uint32_t>(sizeof(IndexT)), 0, 0, 0};
            DataCopyPad(idx_local, idx_[base], load, pad);
            SyncMte2Mte3();
            DataCopyExtParams store{1, count * static_cast<uint32_t>(sizeof(IndexT)), 0, 0, 0};
            DataCopyPad(n_id_[base], idx_local, store);
            SyncMte3Mte2();
        }
    }
    __aicore__ inline void SampleRows()
    {
        uint64_t row_begin = 0;
        uint64_t row_end = 0;
        SimpleRowRange(num_queries_, block_, cores_, row_begin, row_end);
        auto e_local = e_buf_.template Get<int32_t>();
        auto t_local = t_buf_.template Get<int32_t>();
        int32_t error = 0;
        SampleRowRange(row_begin, row_end, e_local, t_local, error);
        const uint64_t slot = static_cast<uint64_t>(block_) * kSampleAdjScratchStride;
        const int32_t previous = scratch_.GetValue(slot);
        scratch_.SetValue(slot, previous | error);
    }

    __aicore__ inline void MarkPresence()
    {
        uint64_t node_begin = 0;
        uint64_t node_end = 0;
        AlignedUnitRange(domain_, block_, cores_, node_begin, node_end);
        const uint64_t total_edges = static_cast<uint64_t>(stats_.GetValue(0));
        if (node_begin < node_end && total_edges > 0u) {
            auto t_local = t_buf_.template Get<int32_t>();
            const DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
            for (uint64_t base = 0; base < total_edges; base += kChunk) {
                const uint32_t count = static_cast<uint32_t>(
                    (total_edges - base) < kChunk ? (total_edges - base) : kChunk);
                DataCopyExtParams load{1, count * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
                DataCopyPad(t_local, tmp_target_[base], load, pad);
                SyncMte2S();
                for (uint32_t j = 0; j < count; ++j) {
                    const int64_t target = static_cast<int64_t>(t_local.GetValue(j));
                    if (target >= static_cast<int64_t>(node_begin) &&
                        target < static_cast<int64_t>(node_end)) {
                        map_.SetValue(static_cast<uint64_t>(target), 1);
                    }
                }
                SyncS2Mte2();
            }
        }
        int64_t count = 0;
        for (uint64_t node = node_begin; node < node_end; ++node) {
            if (map_.GetValue(node) == 1 && seed_idx_.GetValue(node) < 0) {
                ++count;
            }
        }
        scratch_.SetValue(static_cast<uint64_t>(cores_) * kSampleAdjScratchStride +
                              static_cast<uint64_t>(block_) * kSampleAdjScratchStride,
                          static_cast<int32_t>(count));
    }

    __aicore__ inline void ScanBlocks()
    {
        const uint64_t count_offset = static_cast<uint64_t>(cores_) * kSampleAdjScratchStride;
        const uint64_t offset_offset = static_cast<uint64_t>(cores_) * 2u * kSampleAdjScratchStride;
        int64_t total = 0;
        for (uint32_t block = 0; block < cores_; ++block) {
            const int32_t count = scratch_.GetValue(
                count_offset + static_cast<uint64_t>(block) * kSampleAdjScratchStride);
            scratch_.SetValue(offset_offset + block, static_cast<int32_t>(total));
            total += static_cast<int64_t>(count);
        }
        stats_.SetValue(2, total);
    }

    __aicore__ inline void MapNodes()
    {
        uint64_t node_begin = 0;
        uint64_t node_end = 0;
        AlignedUnitRange(domain_, block_, cores_, node_begin, node_end);
        const int64_t base_offset = static_cast<int64_t>(
            scratch_.GetValue(static_cast<uint64_t>(cores_) * 2u * kSampleAdjScratchStride + block_));
        auto nid_local = nid_buf_.template Get<IndexT>();
        uint32_t staged = 0;
        uint32_t flushed = 0;
        const uint64_t base_local = static_cast<uint64_t>(num_queries_) +
                                    static_cast<uint64_t>(base_offset);
        for (uint64_t node = node_begin; node < node_end; ++node) {
            const int32_t seed = seed_idx_.GetValue(node);
            if (seed >= 0) {
                map_.SetValue(node, seed);
                continue;
            }
            if (map_.GetValue(node) != 1) {
                map_.SetValue(node, -1);
                continue;
            }
            const int64_t local = static_cast<int64_t>(base_local) + staged + flushed;
            map_.SetValue(node, static_cast<int32_t>(local));
            nid_local.SetValue(staged, static_cast<IndexT>(node));
            ++staged;
            if (staged == kMapChunk) {
                SyncS2Mte3();
                const DataCopyExtParams cp{1, staged * static_cast<uint32_t>(sizeof(IndexT)), 0, 0, 0};
                DataCopyPad(n_id_[base_local + flushed], nid_local, cp);
                SyncMte3S();
                flushed += staged;
                staged = 0;
            }
        }
        if (staged > 0u) {
            SyncS2Mte3();
            const DataCopyExtParams cp{1, staged * static_cast<uint32_t>(sizeof(IndexT)), 0, 0, 0};
            DataCopyPad(n_id_[base_local + flushed], nid_local, cp);
            SyncMte3S();
        }
    }

    __aicore__ inline void MapScatter()
    {
        const uint64_t total_edges = static_cast<uint64_t>(stats_.GetValue(0));
        if (total_edges == 0u) {
            return;
        }
        uint64_t begin = 0;
        uint64_t end = 0;
        SimpleRowRange(total_edges, block_, cores_, begin, end);
        if (begin >= end) {
            return;
        }
        auto local = chunk_buf_.template Get<int32_t>();
        const DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
        for (uint64_t base = begin; base < end; base += kChunk) {
            const uint32_t count = static_cast<uint32_t>(
                (end - base) < kChunk ? (end - base) : kChunk);
            DataCopyExtParams load{1, count * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(local, tmp_target_[base], load, pad);
            SyncMte2S();
            for (uint32_t j = 0; j < count; ++j) {
                const int32_t target = local.GetValue(j);
                const int32_t mapped = (target >= 0 &&
                                        static_cast<uint32_t>(target) < domain_)
                    ? map_.GetValue(static_cast<uint64_t>(target)) : -1;
                local.SetValue(j, mapped);
            }
            SyncS2Mte3();
            DataCopyExtParams store{1, count * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(tmp_target_[base], local, store);
            SyncMte3S();
            SyncS2Mte2();
        }
    }

    __aicore__ inline void SortOneRow(uint64_t row, LocalTensor<int32_t>& col_local,
                                      LocalTensor<int32_t>& eid_local,
                                      LocalTensor<IndexT>& out_col_local,
                                      LocalTensor<IndexT>& out_eid_local)
    {
        const int64_t start = static_cast<int64_t>(out_rowptr_.GetValue(row));
        const int64_t end = static_cast<int64_t>(out_rowptr_.GetValue(row + 1u));
        if (end <= start) {
            return;
        }
        const uint64_t len = static_cast<uint64_t>(end - start);
        if (len > kSampleAdjSortCapPairs) {
            return;
        }
        const DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
        const uint32_t bytes = static_cast<uint32_t>(len * sizeof(int32_t));
        const DataCopyExtParams load{1, bytes, 0, 0, 0};
        DataCopyPad(col_local, tmp_target_[start], load, pad);
        DataCopyPad(eid_local, tmp_eid_[start], load, pad);
        SyncMte2S();
        SortLocal(col_local, eid_local, static_cast<uint32_t>(len));
        for (uint64_t off = 0; off < len; off += kOutChunk) {
            const uint32_t count = static_cast<uint32_t>(
                (len - off) < kOutChunk ? (len - off) : kOutChunk);
            for (uint32_t j = 0; j < count; ++j) {
                out_col_local.SetValue(j, static_cast<IndexT>(col_local.GetValue(off + j)));
                out_eid_local.SetValue(j, static_cast<IndexT>(eid_local.GetValue(off + j)));
            }
            SyncS2Mte3();
            const DataCopyExtParams store{1, count * static_cast<uint32_t>(sizeof(IndexT)), 0, 0, 0};
            DataCopyPad(out_col_[start + off], out_col_local, store);
            DataCopyPad(out_eid_[start + off], out_eid_local, store);
            SyncMte3S();
        }
        SyncS2Mte2();
    }

    __aicore__ inline void SortRows()
    {
        uint64_t row_begin = 0;
        uint64_t row_end = 0;
        SimpleRowRange(num_queries_, block_, cores_, row_begin, row_end);
        auto col_local = sort_col_buf_.template Get<int32_t>();
        auto eid_local = sort_eid_buf_.template Get<int32_t>();
        auto out_col_local = out_col_buf_.template Get<IndexT>();
        auto out_eid_local = out_eid_buf_.template Get<IndexT>();
        for (uint64_t row = row_begin; row < row_end; ++row) {
            SortOneRow(row, col_local, eid_local, out_col_local, out_eid_local);
        }
    }

    __aicore__ inline void SortLarge()
    {
        for (uint64_t row = 0; row < num_queries_; ++row) {
            const int64_t start = static_cast<int64_t>(out_rowptr_.GetValue(row));
            const int64_t end = static_cast<int64_t>(out_rowptr_.GetValue(row + 1u));
            if (end <= start) {
                continue;
            }
            const uint64_t len = static_cast<uint64_t>(end - start);
            if (len <= kSampleAdjSortCapPairs) {
                continue;
            }
            SortGlobal(tmp_target_, tmp_eid_, static_cast<uint64_t>(start), len);
            for (uint64_t k = 0; k < len; ++k) {
                out_col_.SetValue(static_cast<uint64_t>(start) + k,
                                  static_cast<IndexT>(tmp_target_.GetValue(
                                      static_cast<uint64_t>(start) + k)));
                out_eid_.SetValue(static_cast<uint64_t>(start) + k,
                                  static_cast<IndexT>(tmp_eid_.GetValue(
                                      static_cast<uint64_t>(start) + k)));
            }
        }
    }
};

}  // namespace sample_adj
}  // namespace opsgnn

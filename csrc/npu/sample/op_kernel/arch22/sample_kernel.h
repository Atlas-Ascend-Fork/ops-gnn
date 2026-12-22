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

// Uniform neighbor sampling with replacement on Ascend A2/A3 (arch22).
//
// Each output row samples `num_neighbors` neighbor node ids from the CSR row
// selected by `subset` (or row 0..N-1 when subset is absent). The RNG is a
// counter-based Mix32 hash over (seed, row index, sample index), so the same
// inputs and seed produce identical outputs independently of core scheduling.

#include "kernel_operator.h"

namespace opsgnn {

using namespace AscendC;

// Ascend A2/A3 (arch22) scalar DCache line is 64 bytes; concurrent scalar
// stores from different blocks to the same line can overwrite each other.
constexpr uint32_t kDcacheLineBytes = 64;

__aicore__ inline uint32_t Mix32(uint32_t x)
{
    x += 0x9E3779B9u;
    x = (x ^ (x >> 16)) * 0x85EBCA6Bu;
    x = (x ^ (x >> 13)) * 0xC2B2AE35u;
    return x ^ (x >> 16);
}

template <typename IndexT>
class SampleKernel {
public:
    __aicore__ inline void Init(GM_ADDR rowptr, GM_ADDR col, GM_ADDR subset, GM_ADDR out,
                                uint32_t num_nodes, uint32_t num_edges, uint32_t num_rows,
                                uint32_t num_neighbors, bool has_subset, uint32_t seed)
    {
        num_nodes_ = num_nodes;
        num_edges_ = num_edges;
        num_rows_ = num_rows;
        num_neighbors_ = num_neighbors;
        has_subset_ = has_subset;
        seed_ = seed;
        row_group_ = ComputeRowGroup(num_neighbors);
        rowptr_.SetGlobalBuffer((__gm__ IndexT*)rowptr, num_nodes + 1);
        col_.SetGlobalBuffer((__gm__ IndexT*)col);
        if (has_subset) {
            subset_.SetGlobalBuffer((__gm__ IndexT*)subset, num_rows);
        }
        out_.SetGlobalBuffer((__gm__ IndexT*)out, static_cast<uint64_t>(num_rows) * num_neighbors);
    }

    __aicore__ inline void Process()
    {
        const uint32_t blocks = GetBlockNum() ? GetBlockNum() : 1;
        const uint32_t groups = (num_rows_ + row_group_ - 1) / row_group_;
        const uint32_t group_begin = static_cast<uint32_t>(
            static_cast<uint64_t>(groups) * GetBlockIdx() / blocks);
        const uint32_t group_end = static_cast<uint32_t>(
            static_cast<uint64_t>(groups) * (GetBlockIdx() + 1) / blocks);
        const uint32_t begin = group_begin * row_group_;
        const uint32_t end = group_end * row_group_ < num_rows_
            ? group_end * row_group_ : num_rows_;
        for (uint32_t row = begin; row < end; ++row) {
            SampleRow(row);
        }
        DataCacheCleanAndInvalid<IndexT, CacheLine::ENTIRE_DATA_CACHE>(out_);
    }

private:
    // Group enough rows so every block starts on a DCache-line output boundary;
    // concurrent scalar DCache writes to one line must stay on one core.
    __aicore__ static inline uint32_t ComputeRowGroup(uint32_t num_neighbors)
    {
        uint64_t row_bytes = static_cast<uint64_t>(num_neighbors) * sizeof(IndexT);
        uint32_t a = kDcacheLineBytes;
        uint32_t b = static_cast<uint32_t>(row_bytes % kDcacheLineBytes);
        while (b != 0) {
            const uint32_t rem = a % b;
            a = b;
            b = rem;
        }
        return kDcacheLineBytes / a;
    }
    __aicore__ inline void SampleRow(uint32_t row)
    {
        const int64_t src = has_subset_ ? static_cast<int64_t>(subset_.GetValue(row))
                                        : static_cast<int64_t>(row);
        const uint64_t out_base = static_cast<uint64_t>(row) * num_neighbors_;
        if (src < 0 || src >= static_cast<int64_t>(num_nodes_)) {
            FillZero(out_base);
            return;
        }
        int64_t start = rowptr_.GetValue(src);
        int64_t finish = rowptr_.GetValue(src + 1);
        if (start < 0) {
            start = 0;
        }
        if (finish > static_cast<int64_t>(num_edges_)) {
            finish = num_edges_;
        }
        if (finish <= start) {
            FillZero(out_base);
            return;
        }
        const uint32_t degree = static_cast<uint32_t>(finish - start);
        for (uint32_t j = 0; j < num_neighbors_; ++j) {
            const uint32_t state = Mix32(seed_ ^ (row * 0x9E3779B1u) ^ (j * 0x85EBCA77u));
            const uint64_t local = (static_cast<uint64_t>(state) * degree) >> 32;
            out_.SetValue(out_base + j, col_.GetValue(start + static_cast<int64_t>(local)));
        }
    }

    __aicore__ inline void FillZero(uint64_t out_base)
    {
        for (uint32_t j = 0; j < num_neighbors_; ++j) {
            out_.SetValue(out_base + j, static_cast<IndexT>(0));
        }
    }

    uint32_t num_nodes_ = 0;
    uint32_t num_edges_ = 0;
    uint32_t num_rows_ = 0;
    uint32_t num_neighbors_ = 0;
    uint32_t row_group_ = 1;
    uint32_t seed_ = 0;
    bool has_subset_ = false;
    GlobalTensor<IndexT> rowptr_, col_, subset_, out_;
};

}  // namespace opsgnn

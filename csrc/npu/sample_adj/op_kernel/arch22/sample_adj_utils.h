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
#include <cstdint>

#include "kernel_operator.h"

#include "sample_adj/op_kernel/common/sample_adj_tiling.h"

namespace opsgnn {
namespace sample_adj {

using namespace AscendC;

constexpr uint32_t kChunk = 4096;
constexpr uint32_t kMapChunk = 1024;
constexpr uint32_t kOutChunk = 512;

__aicore__ inline uint32_t Mix32(uint32_t x)
{
    x += 0x9E3779B9u;
    x = (x ^ (x >> 16)) * 0x85EBCA6Bu;
    x = (x ^ (x >> 13)) * 0xC2B2AE35u;
    return x ^ (x >> 16);
}

__aicore__ inline void SyncS2Mte3()
{
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
}

__aicore__ inline void SyncMte2S()
{
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
}

__aicore__ inline void SyncMte3S()
{
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

__aicore__ inline void SyncS2Mte2()
{
    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
}

__aicore__ inline void SyncMte2Mte3()
{
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
}

__aicore__ inline void SyncMte3Mte2()
{
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
}

__aicore__ inline void AlignedUnitRange(uint64_t total, uint32_t block, uint32_t blocks,
                                         uint64_t& begin, uint64_t& end)
{
    begin = total;
    end = total;
    if (blocks == 0u) {
        return;
    }
    const uint64_t units = (total + 15u) / 16u;
    const uint64_t first = units * block / blocks;
    const uint64_t last = units * (block + 1u) / blocks;
    begin = first * 16u;
    end = last * 16u;
    if (begin > total) {
        begin = total;
    }
    if (end > total) {
        end = total;
    }
}

__aicore__ inline void SimpleRowRange(uint64_t total, uint32_t block, uint32_t blocks,
                                      uint64_t& begin, uint64_t& end)
{
    begin = 0;
    end = total;
    if (blocks == 0u) {
        return;
    }
    begin = total * block / blocks;
    end = total * (block + 1u) / blocks;
}

__aicore__ inline bool PairGreater(int32_t c1, int32_t e1, int32_t c2, int32_t e2)
{
    return c1 > c2 || (c1 == c2 && e1 > e2);
}

__aicore__ inline void SwapPair(const LocalTensor<int32_t>& col, const LocalTensor<int32_t>& eid,
                                int64_t a, int64_t b)
{
    const int32_t ca = col.GetValue(a);
    const int32_t ea = eid.GetValue(a);
    col.SetValue(a, col.GetValue(b));
    eid.SetValue(a, eid.GetValue(b));
    col.SetValue(b, ca);
    eid.SetValue(b, ea);
}

__aicore__ inline void SiftDownLocal(const LocalTensor<int32_t>& col,
                                     const LocalTensor<int32_t>& eid,
                                     int64_t root, int64_t size)
{
    int64_t left = root * 2 + 1;
    while (left < size) {
        int64_t largest = root;
        if (PairGreater(col.GetValue(left), eid.GetValue(left),
                        col.GetValue(largest), eid.GetValue(largest))) {
            largest = left;
        }
        const int64_t right = left + 1;
        if (right < size &&
            PairGreater(col.GetValue(right), eid.GetValue(right),
                        col.GetValue(largest), eid.GetValue(largest))) {
            largest = right;
        }
        if (largest == root) {
            return;
        }
        SwapPair(col, eid, root, largest);
        root = largest;
        left = root * 2 + 1;
    }
}

__aicore__ inline void SortLocal(LocalTensor<int32_t>& col, LocalTensor<int32_t>& eid, uint32_t len)
{
    if (len <= 32u) {
        for (uint32_t i = 1; i < len; ++i) {
            const int32_t key_col = col.GetValue(i);
            const int32_t key_eid = eid.GetValue(i);
            uint32_t j = i;
            while (j > 0 && PairGreater(col.GetValue(j - 1), eid.GetValue(j - 1), key_col, key_eid)) {
                col.SetValue(j, col.GetValue(j - 1));
                eid.SetValue(j, eid.GetValue(j - 1));
                --j;
            }
            col.SetValue(j, key_col);
            eid.SetValue(j, key_eid);
        }
        return;
    }
    const int64_t count = static_cast<int64_t>(len);
    for (int64_t start = count / 2 - 1; start >= 0; --start) {
        SiftDownLocal(col, eid, start, count);
    }
    for (int64_t end = count - 1; end > 0; --end) {
        SwapPair(col, eid, 0, end);
        SiftDownLocal(col, eid, 0, end);
    }
}

__aicore__ inline void SwapPairGlobal(GlobalTensor<int32_t>& col,
                                      GlobalTensor<int32_t>& eid,
                                      uint64_t a, uint64_t b)
{
    const int32_t ca = col.GetValue(a);
    const int32_t ea = eid.GetValue(a);
    col.SetValue(a, col.GetValue(b));
    eid.SetValue(a, eid.GetValue(b));
    col.SetValue(b, ca);
    eid.SetValue(b, ea);
}

__aicore__ inline void SiftDownGlobal(GlobalTensor<int32_t>& col,
                                      GlobalTensor<int32_t>& eid,
                                      uint64_t base, uint64_t root, uint64_t size)
{
    uint64_t left = root * 2 + 1;
    while (left < size) {
        uint64_t largest = root;
        if (PairGreater(col.GetValue(base + left), eid.GetValue(base + left),
                        col.GetValue(base + largest), eid.GetValue(base + largest))) {
            largest = left;
        }
        const uint64_t right = left + 1;
        if (right < size &&
            PairGreater(col.GetValue(base + right), eid.GetValue(base + right),
                        col.GetValue(base + largest), eid.GetValue(base + largest))) {
            largest = right;
        }
        if (largest == root) {
            return;
        }
        SwapPairGlobal(col, eid, base + root, base + largest);
        root = largest;
        left = root * 2 + 1;
    }
}

__aicore__ inline void SortGlobal(GlobalTensor<int32_t>& col,
                                  GlobalTensor<int32_t>& eid,
                                  uint64_t base, uint64_t len)
{
    if (len <= 1u) {
        return;
    }
    for (int64_t start = static_cast<int64_t>(len / 2) - 1; start >= 0; --start) {
        SiftDownGlobal(col, eid, base, static_cast<uint64_t>(start), len);
    }
    for (uint64_t end = len - 1; end > 0; --end) {
        SwapPairGlobal(col, eid, base, base + end);
        SiftDownGlobal(col, eid, base, 0u, end);
    }
}

}  // namespace sample_adj
}  // namespace opsgnn

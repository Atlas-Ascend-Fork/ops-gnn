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

#include "csrmm_kernel_common.h"

namespace {

// ---------------------------------------------------------------------------
// Pass 1: count the per-row union sizes.
// ---------------------------------------------------------------------------
class CsrMmCountKernel : public CsrMmKernelBase<CsrMmCountKernel> {
public:
    __aicore__ inline void Init(
        GM_ADDR aIndptr, GM_ADDR aIndices, GM_ADDR bIndptr, GM_ADDR bIndices,
        GM_ADDR bandTable, GM_ADDR groupOffsets, GM_ADDR counts, GM_ADDR tiling,
        AscendC::TPipe* pipe)
    {
        InitBase(bIndptr, bIndices, bandTable, groupOffsets, tiling);
        (void)aIndptr;
        aIndicesGm_.SetGlobalBuffer((__gm__ int32_t*)aIndices, nnzA_);
        countsGm_.SetGlobalBuffer((__gm__ uint32_t*)counts, numRows_);

        // Buffers are sized by the tiling caps; the host guarantees they fit
        // ubAvailable before the launch.
        const uint32_t aChunkBytes = 4 * aChunkElems_;
        const uint32_t markBytes = 4 * numCols_;
        const uint32_t countBytes = 4 * bandRowsCap_;
        if (SharedUbBytes() + aChunkBytes + markBytes + countBytes >
            ubAvailable_) {
            // Defensive: never exceed UB. An out-of-budget configuration
            // would corrupt UB; the host cap check should have caught it.
            initialized_ = false;
            return;
        }
        InitSharedBuffers(pipe);
        pipe->InitBuffer(aChunkBuf_, aChunkBytes);
        pipe->InitBuffer(markBuf_, markBytes);
        pipe->InitBuffer(countBuf_, countBytes);
        initialized_ = true;

        // Row ids are 1-based and strictly increase across every row this
        // block serves, so one zero-fill before the first row is enough.
        AscendC::Duplicate(markBuf_.Get<uint32_t>(), static_cast<uint32_t>(0),
                           numCols_);
    }

    __aicore__ inline void ProcessGroup(uint32_t g)
    {
        CsrMmGroup grp;
        if (!ResolveGroup(g, grp)) return;
        const AscendC::LocalTensor<uint32_t> mark = markBuf_.Get<uint32_t>();
        const AscendC::LocalTensor<uint32_t> countBuf =
            countBuf_.Get<uint32_t>();
        uint32_t b = grp.b0;
        uint32_t i = 0;
        while (b < grp.b1) {
            CsrMmBandEntry e = LoadBandEntry(bandTable_, b);
            const uint32_t rowId = e.row + 1;
            uint32_t len = 0;
            do {
                CountSegment(e, rowId, len, mark);
            } while (NextSegment(b, grp.b1, e));
            countBuf.SetValue(i, len);
            ++i;
        }
        FlushCounts(grp, countBuf);
    }

private:
    // Count this segment's union contributions into the row marker.
    __aicore__ inline void CountSegment(
        const CsrMmBandEntry& e, uint32_t rowId, uint32_t& len,
        const AscendC::LocalTensor<uint32_t>& mark)
    {
        LoadBSlice(e);
        if (e.aLen > 0) {
            AscendC::DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
            AscendC::DataCopyExtParams cp{
                1, static_cast<uint32_t>(e.aLen * sizeof(int32_t)), 0, 0, 0};
            AscendC::DataCopyPad(aChunkBuf_.Get<int32_t>(),
                                 aIndicesGm_[e.aStart], cp, pad);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        const AscendC::LocalTensor<int32_t> bIndptr =
            bIndptrBuf_.Get<int32_t>();
        const AscendC::LocalTensor<int32_t> bIndices =
            bIndicesBuf_.Get<int32_t>();
        const AscendC::LocalTensor<int32_t> aChunk =
            aChunkBuf_.Get<int32_t>();
        for (uint32_t u = 0; u < e.aLen; ++u) {
            const int32_t w = aChunk.GetValue(u);
            const int32_t bw0 = bIndptr.GetValue(w - (int32_t)e.wmin);
            const int32_t bw1 = bIndptr.GetValue(w - (int32_t)e.wmin + 1);
            for (int32_t v = bw0; v < bw1; ++v) {
                const int32_t col = bIndices.GetValue(v - (int32_t)e.bStart);
                VisitCol(mark, len, static_cast<uint32_t>(col), rowId);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void FlushCounts(
        const CsrMmGroup& grp,
        const AscendC::LocalTensor<uint32_t>& countBuf)
    {
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyExtParams outCp{
            1, static_cast<uint32_t>(grp.groupRows * sizeof(uint32_t)), 0, 0, 0};
        AscendC::DataCopyPad(countsGm_[grp.rowStart], countBuf, outCp);
    }

    AscendC::GlobalTensor<int32_t> aIndicesGm_;
    AscendC::GlobalTensor<uint32_t> countsGm_;
    AscendC::TBuf<AscendC::TPosition::VECIN> aChunkBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> markBuf_, countBuf_;
};

}  // namespace

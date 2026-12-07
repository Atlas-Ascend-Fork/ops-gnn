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

// UB buffer sizes of the fill pass (the widest of the two passes).
struct CsrMmUbLayout {
    uint32_t cIndptr = 0;
    uint32_t bW = 0;
    uint32_t bWF32 = 0;
    uint32_t aIdx = 0;
    uint32_t aW = 0;
    uint32_t aWF32 = 0;
    uint32_t mark = 0;
    uint32_t unionVals = 0;
    uint32_t outIdx = 0;
    uint32_t outVals = 0;
    uint32_t total = 0;
};

// ---------------------------------------------------------------------------
// Pass 2: fill the output indices/weights row runs.
// ---------------------------------------------------------------------------
template <typename OutIdT, typename VInT>
class CsrMmFillKernel
    : public CsrMmKernelBase<CsrMmFillKernel<OutIdT, VInT>> {
public:
    static constexpr bool kIsFp16 = sizeof(VInT) == 2;

    __aicore__ inline void Init(
        GM_ADDR aIndptr, GM_ADDR aIndices, GM_ADDR aWeights, GM_ADDR bIndptr,
        GM_ADDR bIndices, GM_ADDR bWeights, GM_ADDR cIndptr, GM_ADDR cIndices,
        GM_ADDR cWeights, GM_ADDR bandTable, GM_ADDR groupOffsets,
        GM_ADDR tiling, AscendC::TPipe* pipe)
    {
        this->InitBase(bIndptr, bIndices, bandTable, groupOffsets, tiling);
        (void)aIndptr;
        SetGlobalBuffers(aIndices, aWeights, bWeights, cIndptr, cIndices,
                         cWeights);
        const CsrMmUbLayout layout = ComputeLayout();
        if (layout.total > this->ubAvailable_) {
            this->initialized_ = false;
            return;
        }
        AllocateBuffers(layout, pipe);
        this->initialized_ = true;

        AscendC::Duplicate(this->markBuf_.template Get<uint32_t>(),
                           static_cast<uint32_t>(0), this->numCols_);
    }

    __aicore__ inline void ProcessGroup(uint32_t g)
    {
        CsrMmGroup grp;
        if (!this->ResolveGroup(g, grp)) return;
        LoadCIndptrWindow(grp);
        const AscendC::LocalTensor<OutIdT> cIndptr =
            this->cIndptrBuf_.template Get<OutIdT>();
        const AscendC::LocalTensor<uint32_t> mark =
            this->markBuf_.template Get<uint32_t>();
        const AscendC::LocalTensor<float> unionVals =
            this->unionValsBuf_.template Get<float>();
        uint32_t b = grp.b0;
        uint32_t i = 0;
        while (b < grp.b1) {
            CsrMmBandEntry e = LoadBandEntry(this->bandTable_, b);
            const uint32_t rowId = e.row + 1;
            do {
                MergeSegment(e, rowId, mark, unionVals);
            } while (this->NextSegment(b, grp.b1, e));
            EmitRowRun(cIndptr.GetValue(i), rowId, mark, unionVals);
            ++i;
        }
    }

private:
    __aicore__ inline void SetGlobalBuffers(GM_ADDR aIndices, GM_ADDR aWeights,
                                            GM_ADDR bWeights, GM_ADDR cIndptr,
                                            GM_ADDR cIndices, GM_ADDR cWeights)
    {
        aIndicesGm_.SetGlobalBuffer((__gm__ int32_t*)aIndices, this->nnzA_);
        aWeightsGm_.SetGlobalBuffer((__gm__ VInT*)aWeights, this->nnzA_);
        bWeightsGm_.SetGlobalBuffer((__gm__ VInT*)bWeights, this->nnzB_);
        cIndptrGm_.SetGlobalBuffer((__gm__ OutIdT*)cIndptr, this->numRows_ + 1);
        // Size hint only; numRows * numCols upper-bounds a row run since a run
        // is a subset of the column space [0, numCols).
        const uint64_t outCap = static_cast<uint64_t>(this->numRows_) *
                                static_cast<uint64_t>(this->numCols_);
        cIndicesGm_.SetGlobalBuffer((__gm__ OutIdT*)cIndices, outCap);
        cWeightsGm_.SetGlobalBuffer((__gm__ VInT*)cWeights, outCap);
    }

    __aicore__ inline CsrMmUbLayout ComputeLayout() const
    {
        CsrMmUbLayout l;
        l.cIndptr = sizeof(OutIdT) * (this->bandRowsCap_ + 1);
        l.bW = sizeof(VInT) * this->bLenCap_;
        l.bWF32 = kIsFp16 ? 4 * this->bLenCap_ : 0;
        l.aIdx = 4 * this->aChunkElems_;
        l.aW = sizeof(VInT) * this->aChunkElems_;
        l.aWF32 = kIsFp16 ? 4 * this->aChunkElems_ : 0;
        l.mark = 4 * this->numCols_;
        l.unionVals = 4 * this->numCols_;
        l.outIdx = sizeof(OutIdT) * this->numCols_;
        l.outVals = kIsFp16 ? 2 * this->numCols_ : 0;
        l.total = this->SharedUbBytes() + l.cIndptr + l.bW + l.bWF32 + l.aIdx +
                  l.aW + l.aWF32 + l.mark + l.unionVals + l.outIdx + l.outVals;
        return l;
    }

    __aicore__ inline void AllocateBuffers(const CsrMmUbLayout& l,
                                           AscendC::TPipe* pipe)
    {
        this->InitSharedBuffers(pipe);
        pipe->InitBuffer(this->cIndptrBuf_, l.cIndptr);
        pipe->InitBuffer(this->bWeightsBuf_, l.bW);
        pipe->InitBuffer(this->aIdxChunkBuf_, l.aIdx);
        pipe->InitBuffer(this->aWChunkBuf_, l.aW);
        pipe->InitBuffer(this->markBuf_, l.mark);
        pipe->InitBuffer(this->unionValsBuf_, l.unionVals);
        pipe->InitBuffer(this->outIdxBuf_, l.outIdx);
        if constexpr (kIsFp16) {
            pipe->InitBuffer(this->bWeightsF32Buf_, l.bWF32);
            pipe->InitBuffer(this->aWF32ChunkBuf_, l.aWF32);
            pipe->InitBuffer(this->outValsBuf_, l.outVals);
        }
    }

    __aicore__ inline void LoadCIndptrWindow(const CsrMmGroup& grp)
    {
        AscendC::DataCopyPadExtParams<OutIdT> pad{false, 0, 0, 0};
        AscendC::DataCopyExtParams cp{
            1, static_cast<uint32_t>((grp.groupRows + 1) * sizeof(OutIdT)), 0, 0,
            0};
        AscendC::DataCopyPad(this->cIndptrBuf_.template Get<OutIdT>(),
                             this->cIndptrGm_[grp.rowStart], cp, pad);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // Segment-level MTE2: B indptr window + B indices/weights slices + the A
    // index/weight slice, with the FP16 values promoted to FP32 staging.
    __aicore__ inline void LoadSegment(const CsrMmBandEntry& e)
    {
        this->LoadBSlice(e);
        AscendC::DataCopyPadExtParams<int32_t> padI32{false, 0, 0, 0};
        AscendC::DataCopyPadExtParams<VInT> padV{false, 0, 0, 0};
        if (e.bLen > 0) {
            AscendC::DataCopyExtParams cp{
                1, static_cast<uint32_t>(e.bLen * sizeof(VInT)), 0, 0, 0};
            AscendC::DataCopyPad(this->bWeightsBuf_.template Get<VInT>(),
                                 this->bWeightsGm_[e.bStart], cp, padV);
        }
        if (e.aLen > 0) {
            AscendC::DataCopyExtParams cp{
                1, static_cast<uint32_t>(e.aLen * sizeof(int32_t)), 0, 0, 0};
            AscendC::DataCopyPad(this->aIdxChunkBuf_.template Get<int32_t>(),
                                 this->aIndicesGm_[e.aStart], cp, padI32);
            AscendC::DataCopyExtParams cpW{
                1, static_cast<uint32_t>(e.aLen * sizeof(VInT)), 0, 0, 0};
            AscendC::DataCopyPad(this->aWChunkBuf_.template Get<VInT>(),
                                 this->aWeightsGm_[e.aStart], cpW, padV);
        }
        if constexpr (kIsFp16) {
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast<float, half>(
                this->bWeightsF32Buf_.template Get<float>(),
                this->bWeightsBuf_.template Get<half>(),
                AscendC::RoundMode::CAST_NONE, e.bLen);
            AscendC::Cast<float, half>(this->aWF32ChunkBuf_.template Get<float>(),
                                       this->aWChunkBuf_.template Get<half>(),
                                       AscendC::RoundMode::CAST_NONE, e.aLen);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // Accumulate this segment's contributions into the row markers.
    __aicore__ inline void MergeSegment(
        const CsrMmBandEntry& e, uint32_t rowId,
        const AscendC::LocalTensor<uint32_t>& mark,
        const AscendC::LocalTensor<float>& unionVals)
    {
        LoadSegment(e);
        const AscendC::LocalTensor<int32_t> bIndptr =
            this->bIndptrBuf_.template Get<int32_t>();
        const AscendC::LocalTensor<int32_t> bIndices =
            this->bIndicesBuf_.template Get<int32_t>();
        const AscendC::LocalTensor<int32_t> aIdx =
            this->aIdxChunkBuf_.template Get<int32_t>();
        const AscendC::LocalTensor<VInT> bW = this->bWeightsBuf_.template Get<VInT>();
        const AscendC::LocalTensor<VInT> aW = this->aWChunkBuf_.template Get<VInT>();
        for (uint32_t u = 0; u < e.aLen; ++u) {
            const int32_t w = aIdx.GetValue(u);
            const float vA = GetAWeight(aW, u);
            const int32_t bw0 = bIndptr.GetValue(w - (int32_t)e.wmin);
            const int32_t bw1 = bIndptr.GetValue(w - (int32_t)e.wmin + 1);
            for (int32_t v = bw0; v < bw1; ++v) {
                const int32_t voff = v - (int32_t)e.bStart;
                VisitMerge(mark, unionVals,
                           static_cast<uint32_t>(bIndices.GetValue(voff)),
                           vA * GetBWeight(bW, voff), rowId);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // Emit the finished row run at C_indptr[row]. The marker/accumulator state
    // is complete after the last segment; scan [0, numCols) once so the emitted
    // indices are ascending. Values are compacted in place (len <= col on every
    // write, so nothing unread is overwritten).
    __aicore__ inline void EmitRowRun(
        OutIdT runBase, uint32_t rowId,
        const AscendC::LocalTensor<uint32_t>& mark,
        const AscendC::LocalTensor<float>& unionVals)
    {
        const AscendC::LocalTensor<OutIdT> outIdx =
            this->outIdxBuf_.template Get<OutIdT>();
        uint32_t len = 0;
        for (uint32_t col = 0; col < this->numCols_; ++col) {
            if (mark.GetValue(col) == rowId) {
                unionVals.SetValue(len, unionVals.GetValue(col));
                outIdx.SetValue(len, static_cast<OutIdT>(col));
                ++len;
            }
        }
        if (len > 0) {
            StoreRun(runBase, len, outIdx, unionVals);
        }
    }

    __aicore__ inline void StoreRun(
        OutIdT runBase, uint32_t len,
        const AscendC::LocalTensor<OutIdT>& outIdx,
        const AscendC::LocalTensor<float>& unionVals)
    {
        AscendC::PipeBarrier<PIPE_ALL>();
        if constexpr (kIsFp16) {
            AscendC::Cast<half, float>(this->outValsBuf_.template Get<half>(),
                                       unionVals,
                                       AscendC::RoundMode::CAST_ROUND, len);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyExtParams cpIdx{
            1, static_cast<uint32_t>(len * sizeof(OutIdT)), 0, 0, 0};
        AscendC::DataCopyPad(this->cIndicesGm_[runBase], outIdx, cpIdx);
        AscendC::DataCopyExtParams cpW{
            1, static_cast<uint32_t>(len * sizeof(VInT)), 0, 0, 0};
        if constexpr (kIsFp16) {
            AscendC::DataCopyPad(this->cWeightsGm_[runBase],
                                 this->outValsBuf_.template Get<half>(), cpW);
        } else {
            AscendC::DataCopyPad(this->cWeightsGm_[runBase], unionVals, cpW);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // FP32 scalar accessor for the A weight chunk (FP16 reads the FP32 cast
    // staging buffer; FP32 reads the raw chunk).
    __aicore__ inline float GetAWeight(
        const AscendC::LocalTensor<VInT>& chunk, uint32_t u)
    {
        if constexpr (kIsFp16) {
            return this->aWF32ChunkBuf_.template Get<float>().GetValue(u);
        } else {
            return static_cast<float>(chunk.GetValue(u));
        }
    }

    // FP32 scalar accessor for the B weight slice.
    __aicore__ inline float GetBWeight(
        const AscendC::LocalTensor<VInT>& slice, uint32_t v)
    {
        if constexpr (kIsFp16) {
            return this->bWeightsF32Buf_.template Get<float>().GetValue(v);
        } else {
            return static_cast<float>(slice.GetValue(v));
        }
    }

    AscendC::GlobalTensor<int32_t> aIndicesGm_;
    AscendC::GlobalTensor<VInT> aWeightsGm_, bWeightsGm_, cWeightsGm_;
    AscendC::GlobalTensor<OutIdT> cIndptrGm_, cIndicesGm_;
    AscendC::TBuf<AscendC::TPosition::VECIN> bWeightsBuf_, aIdxChunkBuf_,
        aWChunkBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bWeightsF32Buf_,
        aWF32ChunkBuf_, markBuf_, unionValsBuf_, outIdxBuf_, outValsBuf_,
        cIndptrBuf_;
};

}  // namespace

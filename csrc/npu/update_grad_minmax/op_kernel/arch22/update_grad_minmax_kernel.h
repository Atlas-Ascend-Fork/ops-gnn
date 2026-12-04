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

#include "kernel_operator.h"

#include "update_grad_minmax_tiling.h"

using namespace AscendC;

namespace {

constexpr uint32_t UPDATE_GRAD_BUFFER_NUM = 2;
constexpr uint32_t UPDATE_GRAD_BYTE_ALIGN = 32;
constexpr uint32_t UPDATE_GRAD_BLOCK_COUNT_MAX = 4095;
constexpr uint32_t UPDATE_GRAD_UB_RESERVED = 2048;
// Each emitted element is staged in its own 32-byte aligned scratch slot, so a
// group of writes only needs one S->MTE3 / MTE3->S event pair instead of one
// pair per element.
constexpr uint32_t UPDATE_GRAD_SCRATCH_SLOT_BYTES = 32;
constexpr uint32_t UPDATE_GRAD_SCRATCH_SLOT_FLOATS = UPDATE_GRAD_SCRATCH_SLOT_BYTES / sizeof(float);
constexpr uint32_t UPDATE_GRAD_SCRATCH_SLOTS = 64;

__aicore__ inline uint32_t UpdateGradAlignUp(uint32_t bytes)
{
    return (bytes + UPDATE_GRAD_BYTE_ALIGN - 1) / UPDATE_GRAD_BYTE_ALIGN * UPDATE_GRAD_BYTE_ALIGN;
}

// out[idx[r, c], c] += feat[r, c] whenever idxEtype[r, c] == type (atomic +=).
// The caller pre-zeros out; the kernel never resets it.
template <typename IdType>
class KernelUpdateGradMinMax {
public:
    __aicore__ inline void Init(__gm__ float* feat, __gm__ IdType* idx, __gm__ IdType* idxEtype,
                                __gm__ float* out, const UpdateGradMinMaxTilingData& tiling, TPipe* pipe)
    {
        pipe_ = pipe;
        n_ = tiling.n;
        m_ = tiling.m;
        featDim_ = tiling.featDim;
        type_ = tiling.type;

        rowBytes_ = featDim_ * sizeof(float);
        rowAlignedBytes_ = UpdateGradAlignUp(rowBytes_);
        rowAlignedElems_ = rowAlignedBytes_ / sizeof(float);
        rightPadding_ = rowAlignedElems_ - featDim_;
        idRowBytes_ = featDim_ * sizeof(IdType);
        idRowAlignedBytes_ = UpdateGradAlignUp(idRowBytes_);
        idRowAlignedElems_ = idRowAlignedBytes_ / sizeof(IdType);
        idRightPadding_ = idRowAlignedElems_ - featDim_;

        const uint64_t coreNum = tiling.activeCoreNum == 0 ? 1 : tiling.activeCoreNum;
        const uint64_t rowsPerCore = (n_ + coreNum - 1) / coreNum;
        startRow_ = static_cast<uint64_t>(GetBlockIdx()) * rowsPerCore;
        endRow_ = startRow_ + rowsPerCore > n_ ? n_ : startRow_ + rowsPerCore;
        myRows_ = endRow_ > startRow_ ? endRow_ - startRow_ : 0;

        featGm_.SetGlobalBuffer(feat, n_ * featDim_);
        idxGm_.SetGlobalBuffer(idx, n_ * featDim_);
        idxEtypeGm_.SetGlobalBuffer(idxEtype, n_ * featDim_);
        outGm_.SetGlobalBuffer(out, m_ * featDim_);

        const uint32_t scratchBytes = UPDATE_GRAD_SCRATCH_SLOTS * UPDATE_GRAD_SCRATCH_SLOT_BYTES;
        uint32_t ubAvailable = tiling.ubBytes > UPDATE_GRAD_UB_RESERVED + scratchBytes
            ? tiling.ubBytes - UPDATE_GRAD_UB_RESERVED - scratchBytes : 0;
        bufferNum_ = UPDATE_GRAD_BUFFER_NUM;
        batchItems_ = BatchItems(ubAvailable, bufferNum_);
        if (batchItems_ == 0) {
            // A single double-buffered row group does not fit; retry without
            // double buffering before giving up (host validates the worst case).
            bufferNum_ = 1;
            batchItems_ = BatchItems(ubAvailable, bufferNum_);
        }
        if (batchItems_ == 0) {
            batchItems_ = 1;
        }
        if (batchItems_ > UPDATE_GRAD_BLOCK_COUNT_MAX) {
            batchItems_ = UPDATE_GRAD_BLOCK_COUNT_MAX;
        }

        pipe_->InitBuffer(featQueue_, bufferNum_, batchItems_ * rowAlignedBytes_);
        pipe_->InitBuffer(idxBuf_, batchItems_ * idRowAlignedBytes_);
        pipe_->InitBuffer(idxEtypeBuf_, batchItems_ * idRowAlignedBytes_);
        pipe_->InitBuffer(scratchBuf_, scratchBytes);

        evSMte3_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::S_MTE3>());
        evMte3S_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE3_S>());
    }

    __aicore__ inline void Process()
    {
        if (myRows_ == 0) {
            return;
        }
        SetAtomicAdd<float>();
        for (uint64_t row = startRow_; row < endRow_; row += batchItems_) {
            const uint64_t remaining = endRow_ - row;
            const uint32_t itemCount = remaining > batchItems_ ? batchItems_
                : static_cast<uint32_t>(remaining);
            ProcessBatch(row, itemCount);
        }
        PipeBarrier<PIPE_ALL>();
        SetAtomicNone();
        pipe_->ReleaseEventID<HardEvent::S_MTE3>(evSMte3_);
        pipe_->ReleaseEventID<HardEvent::MTE3_S>(evMte3S_);
    }

private:
    __aicore__ inline uint32_t BatchItems(uint32_t ubAvailable, uint32_t bufferNum) const
    {
        const uint32_t denom = bufferNum * rowAlignedBytes_ + 2 * idRowAlignedBytes_;
        return denom == 0 ? 0 : ubAvailable / denom;
    }

    __aicore__ inline void ProcessBatch(uint64_t row, uint32_t itemCount)
    {
        LocalTensor<float> featBatch = featQueue_.AllocTensor<float>();
        DataCopyExtParams copyParams = {static_cast<uint16_t>(itemCount), rowBytes_, 0, 0, 0};
        DataCopyPadExtParams<float> padParams = {true, 0, static_cast<uint8_t>(rightPadding_), 0.0f};
        DataCopyPad<float>(featBatch, featGm_[row * featDim_], copyParams, padParams);

        LocalTensor<IdType> idxLocal = idxBuf_.Get<IdType>();
        LocalTensor<IdType> idxEtypeLocal = idxEtypeBuf_.Get<IdType>();
        DataCopyExtParams idParams = {static_cast<uint16_t>(itemCount), idRowBytes_, 0, 0, 0};
        DataCopyPadExtParams<IdType> idPad = {true, 0, static_cast<uint8_t>(idRightPadding_), 0};
        DataCopyPad<IdType>(idxLocal, idxGm_[row * featDim_], idParams, idPad);
        DataCopyPad<IdType>(idxEtypeLocal, idxEtypeGm_[row * featDim_], idParams, idPad);

        featQueue_.EnQue(featBatch);
        LocalTensor<float> featBuf = featQueue_.DeQue<float>();
        // MTE2->S: the scalar loop reads feat/idx/idxEtype through GetValue.
        PipeBarrier<PIPE_MTE2>();

        LocalTensor<float> scratch = scratchBuf_.Get<float>();
        uint32_t slots = 0;
        for (uint32_t i = 0; i < itemCount; ++i) {
            const uint32_t featBase = i * rowAlignedElems_;
            const uint32_t idBase = i * idRowAlignedElems_;
            for (uint32_t col = 0; col < featDim_; ++col) {
                if (idxEtypeLocal.GetValue(idBase + col) != static_cast<IdType>(type_)) {
                    continue;
                }
                const IdType writeRow = idxLocal.GetValue(idBase + col);
                scratch.SetValue(slots * UPDATE_GRAD_SCRATCH_SLOT_FLOATS, featBuf.GetValue(featBase + col));
                gmOffsets_[slots] = static_cast<uint64_t>(writeRow) * featDim_ + col;
                ++slots;
                if (slots == UPDATE_GRAD_SCRATCH_SLOTS) {
                    Flush(scratch, slots);
                    slots = 0;
                }
            }
        }
        if (slots > 0) {
            Flush(scratch, slots);
        }
        // Multi-queue convergence: drain MTE3 atomic writes and scalar reads
        // before the MTE2 buffers are reused.
        PipeBarrier<PIPE_ALL>();
        featQueue_.FreeTensor(featBuf);
    }

    __aicore__ inline void Flush(const LocalTensor<float>& scratch, uint32_t count)
    {
        DataCopyExtParams outParams = {1, sizeof(float), 0, 0, 0};
        // S->MTE3: the copies must observe the SetValue results in scratch.
        SetFlag<HardEvent::S_MTE3>(evSMte3_);
        WaitFlag<HardEvent::S_MTE3>(evSMte3_);
        for (uint32_t j = 0; j < count; ++j) {
            DataCopyPad<float>(outGm_[gmOffsets_[j]],
                               scratch[j * UPDATE_GRAD_SCRATCH_SLOT_FLOATS], outParams);
        }
        // MTE3->S: scratch slots are reused by the next group (WAR hazard).
        SetFlag<HardEvent::MTE3_S>(evMte3S_);
        WaitFlag<HardEvent::MTE3_S>(evMte3S_);
    }

    TPipe* pipe_;
    TQue<TPosition::VECIN, UPDATE_GRAD_BUFFER_NUM> featQueue_;
    TBuf<TPosition::VECCALC> idxBuf_;
    TBuf<TPosition::VECCALC> idxEtypeBuf_;
    TBuf<TPosition::VECCALC> scratchBuf_;
    GlobalTensor<float> featGm_;
    GlobalTensor<IdType> idxGm_;
    GlobalTensor<IdType> idxEtypeGm_;
    GlobalTensor<float> outGm_;
    uint64_t gmOffsets_[UPDATE_GRAD_SCRATCH_SLOTS];
    event_t evSMte3_ = static_cast<event_t>(0);
    event_t evMte3S_ = static_cast<event_t>(0);
    uint64_t n_ = 0;
    uint64_t m_ = 0;
    uint64_t startRow_ = 0;
    uint64_t endRow_ = 0;
    uint64_t myRows_ = 0;
    uint32_t featDim_ = 0;
    uint32_t type_ = 0;
    uint32_t rowBytes_ = 0;
    uint32_t rowAlignedBytes_ = 0;
    uint32_t rowAlignedElems_ = 0;
    uint32_t rightPadding_ = 0;
    uint32_t idRowBytes_ = 0;
    uint32_t idRowAlignedBytes_ = 0;
    uint32_t idRowAlignedElems_ = 0;
    uint32_t idRightPadding_ = 0;
    uint32_t batchItems_ = 0;
    uint32_t bufferNum_ = UPDATE_GRAD_BUFFER_NUM;
};

}  // namespace

__attribute__((aiv)) __global__ __aicore__ void update_grad_minmax_kernel_i32(
    __gm__ float* feat, __gm__ int32_t* idx, __gm__ int32_t* idxEtype, __gm__ float* out,
    const UpdateGradMinMaxTilingData tiling)
{
    TPipe pipe;
    KernelUpdateGradMinMax<int32_t> op;
    op.Init(feat, idx, idxEtype, out, tiling, &pipe);
    op.Process();
}

__attribute__((aiv)) __global__ __aicore__ void update_grad_minmax_kernel_i64(
    __gm__ float* feat, __gm__ int64_t* idx, __gm__ int64_t* idxEtype, __gm__ float* out,
    const UpdateGradMinMaxTilingData tiling)
{
    TPipe pipe;
    KernelUpdateGradMinMax<int64_t> op;
    op.Init(feat, idx, idxEtype, out, tiling, &pipe);
    op.Process();
}

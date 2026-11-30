/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Cube(AIC) body shared by the segmented matrix products of the
// common/segment_mm family.
//
// The kernel computes the blocks of one segmented product
//
//   C[rows, cols] = L[rows, innerK] @ R[innerK, cols]
//
// where either operand may be stored transposed:
//
//   leftTransposed  == 0: L is [rows, innerK] with row stride innerK
//   leftTransposed  == 1: L is [innerK, rows] with row stride rows
//   rightTransposed == 0: R is [innerK, cols] with row stride cols
//   rightTransposed == 1: R is [cols, innerK] with row stride innerK
//
// A segment of the forward product uses (rows = seglen, cols = n,
// innerK = k, leftTransposed = 0), and a segment of the right-operand gradient
// uses (rows = n, cols = m, innerK = seglen, leftTransposed = 1).

#pragma once

#include "kernel_operator.h"

namespace ops_gnn {
namespace segment_mm {

constexpr uint32_t kBlockLen = 16;         // Cube M/N fractal side (elements)
constexpr uint32_t kC0Float = 8;           // 32 B / sizeof(float)
constexpr uint32_t kFractalSize = 16 * 8;  // elements per float fractal
constexpr uint32_t kBufferNum = 2;         // double buffering
constexpr uint32_t kL0ABufferBytes = 32 * 1024;
constexpr uint32_t kL0BBufferBytes = 32 * 1024;
constexpr uint32_t kL0CBufferBytes = 64 * 1024;

// One output block split over a (mGrid, nGrid) grid of Cube cores; core
// (mIdx, nIdx) walks its whole 16-row slices and its nPerCore-wide column strip
// one nTile chunk at a time, accumulating over K in kTile steps.
//
// Both operands arrive as row-major ND buffers. Nd2Nz moves each tile into L1 as
// NZ; the Cube unit then wants the left operand in ZZ and the right operand in
// ZN, so both pass through a second conversion. A stored layout that already
// matches the target orientation only needs a plain fractal copy, otherwise the
// tile goes through the 3D load path with transpose enabled.
class SegmentMmCubeKernel {
public:
    __aicore__ inline void Init(GM_ADDR leftData, GM_ADDR rightData, GM_ADDR outData,
                                uint32_t rows, uint32_t cols, uint32_t innerK, uint32_t mGrid,
                                uint32_t nGrid, uint32_t nTile, uint32_t kTile,
                                uint32_t leftTransposed, uint32_t rightTransposed,
                                AscendC::TPipe* pipe)
    {
        // The host driver always passes at least one block in each direction. A
        // zero grid is unschedulable: keep every member at its zero initial value
        // (Process then returns immediately) instead of dividing by it below.
        if (mGrid == 0 || nGrid == 0) {
            return;
        }
        rows_ = rows;
        cols_ = cols;
        innerK_ = innerK;
        mGrid_ = mGrid;
        nGrid_ = nGrid;
        nTile_ = nTile;
        kTile_ = kTile;
        leftTransposed_ = leftTransposed != 0;
        rightTransposed_ = rightTransposed != 0;

        const uint32_t blockIdx = AscendC::GetBlockIdx();
        nIdx_ = blockIdx % nGrid;
        mIdx_ = blockIdx / nGrid;

        leftGm_.SetGlobalBuffer((__gm__ float*)leftData, static_cast<uint64_t>(rows) * innerK);
        rightGm_.SetGlobalBuffer((__gm__ float*)rightData,
                                 static_cast<uint64_t>(innerK) * cols);
        outGm_.SetGlobalBuffer((__gm__ float*)outData, static_cast<uint64_t>(rows) * cols);

        pipe->InitBuffer(a1Queue_, kBufferNum, kL0ABufferBytes);
        pipe->InitBuffer(b1Queue_, kBufferNum, kL0BBufferBytes);
        pipe->InitBuffer(a2Queue_, kBufferNum, kL0ABufferBytes);
        pipe->InitBuffer(b2Queue_, kBufferNum, kL0BBufferBytes);
        pipe->InitBuffer(co1Queue_, kBufferNum, kL0CBufferBytes);
    }

    __aicore__ inline void Process()
    {
        if (mIdx_ >= mGrid_) {
            return;
        }
        uint32_t mBlockLo = 0;
        uint32_t mBlockHi = 0;
        uint32_t nLo = 0;
        uint32_t nHi = 0;
        if (!ResolveRange(mBlockLo, mBlockHi, nLo, nHi)) {
            return;
        }
        for (uint32_t mBlock = mBlockLo; mBlock < mBlockHi; ++mBlock) {
            const uint32_t mOff = mBlock * kBlockLen;
            const uint32_t rows = Min(kBlockLen, rows_ - mOff);
            for (uint32_t nOff = nLo; nOff < nHi; nOff += nTile_) {
                ComputeTile(mOff, nOff, rows);
            }
        }
    }

private:
    // Output row blocks and column strip owned by this core.
    __aicore__ inline bool ResolveRange(uint32_t& mBlockLo, uint32_t& mBlockHi, uint32_t& nLo,
                                        uint32_t& nHi)
    {
        const uint32_t mBlocks = CeilDiv(rows_, kBlockLen);
        const uint32_t blocksPerCore = CeilDiv(mBlocks, mGrid_);
        mBlockLo = mIdx_ * blocksPerCore;
        mBlockHi = Min(mBlockLo + blocksPerCore, mBlocks);
        if (mBlockLo >= mBlockHi) {
            return false;
        }
        const uint32_t nPerCore = CeilDiv(cols_, nGrid_);
        nLo = nIdx_ * nPerCore;
        nHi = Min(nLo + nPerCore, cols_);
        return nLo < nHi;
    }

    // One [rows, nChunk] output tile: K is walked in kTile steps and accumulated
    // in the CO1 buffer, then written back through Fixpipe.
    __aicore__ inline void ComputeTile(uint32_t mOff, uint32_t nOff, uint32_t rows)
    {
        const uint32_t nChunk = Min(nTile_, cols_ - nOff);
        AscendC::LocalTensor<float> co1Local = co1Queue_.AllocTensor<float>();
        bool initC = true;
        for (uint32_t kOff = 0; kOff < innerK_; kOff += kTile_) {
            const uint32_t kChunk = Min(kTile_, innerK_ - kOff);
            LoadLeft(mOff, kOff, rows, kChunk);
            if (leftTransposed_) {
                SplitLeftTransposed(kChunk, rows);
            } else {
                SplitLeft(kChunk);
            }
            LoadRight(kOff, nOff, kChunk, nChunk);
            if (rightTransposed_) {
                SplitRightTransposed(kChunk, nChunk);
            } else {
                SplitRight(kChunk, nChunk);
            }
            Compute(rows, nChunk, kChunk, initC, co1Local);
            initC = false;
        }
        co1Queue_.EnQue(co1Local);
        AscendC::LocalTensor<float> co1Out = co1Queue_.DeQue<float>();
        CopyOut(mOff, nOff, rows, nChunk, co1Out);
        co1Queue_.FreeTensor(co1Out);
    }

    // Left tile -> NZ in L1. The stored orientation decides both the ND extent
    // and the GM offset of the tile.
    __aicore__ inline void LoadLeft(uint32_t mOff, uint32_t kOff, uint32_t rows, uint32_t kChunk)
    {
        AscendC::LocalTensor<float> a1Local = a1Queue_.AllocTensor<float>();
        AscendC::Nd2NzParams p;
        p.ndNum = 1;
        p.srcNdMatrixStride = 0;
        p.dstNzNStride = 1;
        p.dstNzMatrixStride = 0;
        uint64_t offset = 0;
        if (leftTransposed_) {
            // Stored [innerK, rows] with row stride rows: tile [kChunk, rows].
            p.nValue = static_cast<uint16_t>(kChunk);
            p.dValue = static_cast<uint16_t>(rows);
            p.srcDValue = static_cast<uint16_t>(rows_);
            p.dstNzC0Stride = static_cast<uint16_t>(CeilAlign(kChunk, kBlockLen));
            offset = static_cast<uint64_t>(kOff) * rows_ + mOff;
        } else {
            // Stored [rows, innerK] with row stride innerK: tile [rows, kChunk].
            p.nValue = static_cast<uint16_t>(rows);
            p.dValue = static_cast<uint16_t>(kChunk);
            p.srcDValue = static_cast<uint16_t>(innerK_);
            p.dstNzC0Stride = static_cast<uint16_t>(CeilAlign(rows, kBlockLen));
            offset = static_cast<uint64_t>(mOff) * innerK_ + kOff;
        }
        AscendC::DataCopy(a1Local, leftGm_[offset], p);
        a1Queue_.EnQue(a1Local);
    }

    // Left operand already in row-major [rows, innerK]: NZ -> ZZ with a plain
    // 2-D fractal copy.
    __aicore__ inline void SplitLeft(uint32_t kChunk)
    {
        AscendC::LocalTensor<float> a1Local = a1Queue_.DeQue<float>();
        AscendC::LocalTensor<float> a2Local = a2Queue_.AllocTensor<float>();
        AscendC::LoadData2DParams p;
        p.repeatTimes = static_cast<uint8_t>(CeilDiv(kChunk, kC0Float));
        p.srcStride = 1;
        p.dstGap = 0;
        p.ifTranspose = false;
        AscendC::LoadData(a2Local, a1Local, p);
        a2Queue_.EnQue<float>(a2Local);
        a1Queue_.FreeTensor(a1Local);
    }

    // Both operands reach the Cube through the same 3D transpose path; only the
    // channel extent differs (the left tile transposes `rows`, the right tile
    // `nChunk`).
    __aicore__ inline void LoadDataTransposed(AscendC::LocalTensor<float>& dst,
                                              AscendC::LocalTensor<float>& src,
                                              uint32_t kChunk, uint32_t channels)
    {
        AscendC::LoadData3DParamsV2<float> p;
        p.l1H = static_cast<uint16_t>(CeilAlign(kChunk, kBlockLen));
        p.l1W = 1;
        p.channelSize = static_cast<uint16_t>(CeilAlign(channels, kC0Float));
        p.kExtension = static_cast<uint16_t>(CeilAlign(channels, kC0Float));
        p.mExtension = static_cast<uint16_t>(CeilAlign(kChunk, kBlockLen));
        p.strideW = 1;
        p.strideH = 1;
        p.filterW = 1;
        p.filterH = 1;
        p.dilationFilterW = 1;
        p.dilationFilterH = 1;
        p.filterSizeW = false;
        p.filterSizeH = false;
        p.enTranspose = true;
        p.fMatrixCtrl = false;
        AscendC::LoadData(dst, src, p);
    }

    // Left operand stored transposed as [innerK, rows]: NZ -> ZZ of
    // [rows, innerK] is a semantic transpose, done through the 3D load path.
    // Mmad then has to align in the K direction.
    __aicore__ inline void SplitLeftTransposed(uint32_t kChunk, uint32_t rows)
    {
        AscendC::LocalTensor<float> a1Local = a1Queue_.DeQue<float>();
        AscendC::LocalTensor<float> a2Local = a2Queue_.AllocTensor<float>();
        LoadDataTransposed(a2Local, a1Local, kChunk, rows);
        a2Queue_.EnQue<float>(a2Local);
        a1Queue_.FreeTensor(a1Local);
    }

    // Right tile -> NZ in L1. A transposed [cols, innerK] layout already carries
    // the Cube's ZN orientation, a [innerK, cols] layout does not.
    __aicore__ inline void LoadRight(uint32_t kOff, uint32_t nOff, uint32_t kChunk,
                                     uint32_t nChunk)
    {
        AscendC::LocalTensor<float> b1Local = b1Queue_.AllocTensor<float>();
        AscendC::Nd2NzParams p;
        p.ndNum = 1;
        p.srcNdMatrixStride = 0;
        p.dstNzNStride = 1;
        p.dstNzMatrixStride = 0;
        uint64_t offset = 0;
        if (rightTransposed_) {
            // Stored [cols, innerK] with row stride innerK: tile [nChunk, kChunk].
            p.nValue = static_cast<uint16_t>(nChunk);
            p.dValue = static_cast<uint16_t>(kChunk);
            p.srcDValue = static_cast<uint16_t>(innerK_);
            p.dstNzC0Stride = static_cast<uint16_t>(CeilAlign(nChunk, kBlockLen));
            offset = static_cast<uint64_t>(nOff) * innerK_ + kOff;
        } else {
            // Stored [innerK, cols] with row stride cols: tile [kChunk, nChunk].
            p.nValue = static_cast<uint16_t>(kChunk);
            p.dValue = static_cast<uint16_t>(nChunk);
            p.srcDValue = static_cast<uint16_t>(cols_);
            p.dstNzC0Stride = static_cast<uint16_t>(CeilAlign(kChunk, kBlockLen));
            offset = static_cast<uint64_t>(kOff) * cols_ + nOff;
        }
        AscendC::DataCopy(b1Local, rightGm_[offset], p);
        b1Queue_.EnQue(b1Local);
    }

    // Right operand stored transposed: the NZ fractals of [cols, innerK] already
    // match ZN, so each K fractal moves with a plain 2-D copy.
    __aicore__ inline void SplitRightTransposed(uint32_t kChunk, uint32_t nChunk)
    {
        AscendC::LocalTensor<float> b1Local = b1Queue_.DeQue<float>();
        AscendC::LocalTensor<float> b2Local = b2Queue_.AllocTensor<float>();
        const uint32_t nFractals = CeilDiv(nChunk, kBlockLen);
        const uint32_t kFractals = CeilDiv(kChunk, kC0Float);
        AscendC::LoadData2DParams p;
        p.repeatTimes = static_cast<uint8_t>(nFractals);
        p.srcStride = 1;
        p.dstGap = 0;
        p.ifTranspose = false;
        const uint32_t stride = nFractals * kFractalSize;
        for (uint32_t i = 0; i < kFractals; ++i) {
            AscendC::LoadData(b2Local[i * stride], b1Local[i * stride], p);
        }
        b2Queue_.EnQue<float>(b2Local);
        b1Queue_.FreeTensor(b1Local);
    }

    // Right operand stored [innerK, cols]: NZ -> ZN needs a fractal transpose.
    __aicore__ inline void SplitRight(uint32_t kChunk, uint32_t nChunk)
    {
        AscendC::LocalTensor<float> b1Local = b1Queue_.DeQue<float>();
        AscendC::LocalTensor<float> b2Local = b2Queue_.AllocTensor<float>();
        LoadDataTransposed(b2Local, b1Local, kChunk, nChunk);
        b2Queue_.EnQue<float>(b2Local);
        b1Queue_.FreeTensor(b1Local);
    }

    __aicore__ inline void Compute(uint32_t rows, uint32_t nChunk, uint32_t kChunk, bool initC,
                                   AscendC::LocalTensor<float>& co1Local)
    {
        AscendC::LocalTensor<float> a2Local = a2Queue_.DeQue<float>();
        AscendC::LocalTensor<float> b2Local = b2Queue_.DeQue<float>();
        AscendC::MmadParams p;
        // A one-row M tile makes the Cube consume only the first K fractal, so
        // the tile is computed as two rows and Fixpipe drops the extra row by
        // writing mSize = rows.
        p.m = static_cast<uint16_t>(rows == 1 ? 2 : rows);
        p.n = static_cast<uint16_t>(nChunk);
        p.k = static_cast<uint16_t>(kChunk);
        p.cmatrixInitVal = initC;
        p.kDirectionAlign = leftTransposed_;  // required when the left tile is transposed
        AscendC::Mmad(co1Local, a2Local, b2Local, p);
        AscendC::PipeBarrier<PIPE_M>();
        a2Queue_.FreeTensor(a2Local);
        b2Queue_.FreeTensor(b2Local);
    }

    __aicore__ inline void CopyOut(uint32_t mOff, uint32_t nOff, uint32_t rows, uint32_t nChunk,
                                   AscendC::LocalTensor<float>& co1Local)
    {
        AscendC::FixpipeParamsV220 p;
        p.nSize = static_cast<uint16_t>(nChunk);
        p.mSize = static_cast<uint16_t>(rows);
        p.srcStride = static_cast<uint16_t>(CeilAlign(rows, kBlockLen));
        p.dstStride = static_cast<uint16_t>(cols_);
        p.ndNum = 1;
        p.srcNdStride = 0;
        p.dstNdStride = 0;
        p.quantPre = QuantMode_t::NoQuant;  // float in, float out
        AscendC::Fixpipe(outGm_[static_cast<uint64_t>(mOff) * cols_ + nOff], co1Local, p);
    }

    __aicore__ inline uint32_t CeilDiv(uint32_t a, uint32_t b)
    {
        if (b == 0) {
            return 0;
        }
        return (a + b - 1) / b;
    }
    __aicore__ inline uint32_t CeilAlign(uint32_t a, uint32_t b) { return CeilDiv(a, b) * b; }
    __aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }

    uint32_t rows_ = 0;
    uint32_t cols_ = 0;
    uint32_t innerK_ = 0;
    uint32_t mGrid_ = 0;
    uint32_t nGrid_ = 0;
    uint32_t nTile_ = 0;
    uint32_t kTile_ = 0;
    uint32_t mIdx_ = 0;
    uint32_t nIdx_ = 0;
    bool leftTransposed_ = false;
    bool rightTransposed_ = false;

    AscendC::TQue<AscendC::TPosition::A1, kBufferNum> a1Queue_;
    AscendC::TQue<AscendC::TPosition::B1, kBufferNum> b1Queue_;
    AscendC::TQue<AscendC::TPosition::A2, kBufferNum> a2Queue_;
    AscendC::TQue<AscendC::TPosition::B2, kBufferNum> b2Queue_;
    AscendC::TQue<AscendC::TPosition::CO1, kBufferNum> co1Queue_;
    AscendC::GlobalTensor<float> leftGm_;
    AscendC::GlobalTensor<float> rightGm_;
    AscendC::GlobalTensor<float> outGm_;
};

}  // namespace segment_mm
}  // namespace ops_gnn

// The body only issues Cube work; the mixed schedule still reserves one AIV per
// block, which returns immediately. `leftTransposed`/`rightTransposed` select
// the stored orientation of the two operands (see the header comment).
#define OPSGNN_DEFINE_SEGMENT_MM_CUBE_KERNEL(functionName)                           \
    extern "C" __global__ __aicore__ void functionName(                              \
        GM_ADDR leftData, GM_ADDR rightData, GM_ADDR outData, uint32_t rows,         \
        uint32_t cols, uint32_t innerK, uint32_t mGrid, uint32_t nGrid,              \
        uint32_t nTile, uint32_t kTile, uint32_t leftTransposed,                     \
        uint32_t rightTransposed)                                                    \
    {                                                                                \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);                           \
        AscendC::TPipe pipe;                                                         \
        if ASCEND_IS_AIV {                                                           \
            return;                                                                  \
        }                                                                            \
        ops_gnn::segment_mm::SegmentMmCubeKernel processor;                          \
        processor.Init(leftData, rightData, outData, rows, cols, innerK, mGrid,      \
                       nGrid, nTile, kTile, leftTransposed, rightTransposed, &pipe); \
        processor.Process();                                                         \
    }

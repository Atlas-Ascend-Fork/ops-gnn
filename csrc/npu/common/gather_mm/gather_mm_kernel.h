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
#include "common/gather_mm/gather_mm_utils.h"

namespace ops_gnn {
namespace gather_mm {


// ===========================================================================
// K1 processor: GatherMM / GatherMMScatter (B is 3-D)
//   Per group g (grouped by idx_b):
//     C_ws[group_offset + mOff, nOff] = A_gathered[mOff, :] @ B[idxBGroup[g]]
//   A rows are gathered per row by idx_a_perm; B slice is loaded via Nd2Nz.
// ===========================================================================
class GatherMmK1Kernel {
public:
    __aicore__ inline void Init(GM_ADDR aData, GM_ADDR bData, GM_ADDR cWsData,
                                GM_ADDR seglenData, GM_ADDR groupOffsetsData,
                                GM_ADDR idxAPermData, GM_ADDR idxBGroupData,
                                uint32_t m, uint32_t k, uint32_t n,
                                uint32_t numGroups, uint32_t nTile,
                                uint32_t kTile, AscendC::TPipe *pipe)
    {
        this->M = m;
        this->K = k;
        this->N = n;
        this->numGroups = numGroups;
        this->nTile = nTile;
        this->kTile = kTile;

        aGm.SetGlobalBuffer((__gm__ float *)aData,
                            static_cast<uint64_t>(m) * k);
        bGm.SetGlobalBuffer((__gm__ float *)bData);
        cWsGm.SetGlobalBuffer((__gm__ float *)cWsData,
                              static_cast<uint64_t>(m) * n);
        seglenGm.SetGlobalBuffer((__gm__ uint32_t *)seglenData, numGroups);
        groupOffsetsGm.SetGlobalBuffer((__gm__ uint32_t *)groupOffsetsData,
                                       numGroups);
        idxAPermGm.SetGlobalBuffer((__gm__ uint32_t *)idxAPermData, m);
        idxBGroupGm.SetGlobalBuffer((__gm__ uint32_t *)idxBGroupData, numGroups);

        pipe->InitBuffer(a1Queue, GMM_BUFFER_NUM, GMM_L0A_BUFFER_BYTES);
        pipe->InitBuffer(b1Queue, GMM_BUFFER_NUM, GMM_L0B_BUFFER_BYTES);
        pipe->InitBuffer(a2Queue, GMM_BUFFER_NUM, GMM_L0A_BUFFER_BYTES);
        pipe->InitBuffer(b2Queue, GMM_BUFFER_NUM, GMM_L0B_BUFFER_BYTES);
        pipe->InitBuffer(co1Queue, GMM_BUFFER_NUM, GMM_L0C_BUFFER_BYTES);
    }

    __aicore__ inline void Process()
    {
        const uint32_t blockIdx = AscendC::GetBlockIdx();
        const uint32_t blockNum = AscendC::GetBlockNum();
        if (numGroups == 0 || blockNum == 0) return;

        const uint32_t groupsPerCore = CeilDiv(numGroups, blockNum);
        const uint32_t gLo = blockIdx * groupsPerCore;
        const uint32_t gHi = Min(gLo + groupsPerCore, numGroups);
        if (gLo >= gHi) return;

        for (uint32_t g = gLo; g < gHi; ++g) {
            const uint32_t Mg = seglenGm.GetValue(g);
            const uint32_t groupOffset = groupOffsetsGm.GetValue(g);
            const uint32_t bIdx = idxBGroupGm.GetValue(g);
            if (Mg == 0 || K == 0 || N == 0) continue;
            ProcessGroup(Mg, groupOffset, bIdx);
        }
    }

private:
    __aicore__ inline void ProcessGroup(uint32_t Mg, uint32_t groupOffset,
                                        uint32_t bIdx)
    {
        const uint32_t mBlocks = CeilDiv(Mg, GMM_BLOCK_LENGTH);
        for (uint32_t mBlk = 0; mBlk < mBlocks; ++mBlk) {
            const uint32_t mOff = mBlk * GMM_BLOCK_LENGTH;
            const uint32_t actualRows = Min(GMM_BLOCK_LENGTH, Mg - mOff);

            for (uint32_t nOff = 0; nOff < N; nOff += nTile) {
                const uint32_t nChunk = Min(nTile, N - nOff);
                AscendC::LocalTensor<float> co1Local = co1Queue.AllocTensor<float>();
                bool initC = true;

                for (uint32_t kOff = 0; kOff < K; kOff += kTile) {
                    const uint32_t kChunk = Min(kTile, K - kOff);
                    LoadA1(groupOffset + mOff, kOff, actualRows, kChunk);
                    SplitA(kChunk);
                    LoadB1(bIdx, kOff, nOff, kChunk, nChunk);
                    SplitBTranspose(kChunk, nChunk);
                    Compute(actualRows, nChunk, kChunk, initC, co1Local);
                    initC = false;
                }

                co1Queue.EnQue(co1Local);
                AscendC::LocalTensor<float> co1Out = co1Queue.DeQue<float>();
                CopyOut(groupOffset + mOff, nOff, actualRows, nChunk, co1Out);
                co1Queue.FreeTensor(co1Out);
            }
        }
    }

    // Per-row gather A[idxAPerm[row]] -> A1 NZ buffer (float fractal [16, C0=8]).
    __aicore__ inline void LoadA1(uint32_t cwsRowStart, uint32_t kOff,
                                  uint32_t actualRows, uint32_t kChunk)
    {
        AscendC::LocalTensor<float> a1Local = a1Queue.AllocTensor<float>();
        const uint32_t mBlocks = CeilDiv(actualRows, GMM_BLOCK_LENGTH);
        const uint32_t kBlocks = CeilDiv(kChunk, GMM_C0_FLOAT);
        AscendC::DataCopyParams copyParams;
        copyParams.blockCount = static_cast<uint16_t>(kBlocks);
        copyParams.blockLen = 1;  // 1 x 32B = 8 floats per block
        copyParams.srcGap = 0;
        copyParams.dstGap = static_cast<uint16_t>(mBlocks * GMM_BLOCK_LENGTH - 1);

        for (uint32_t i = 0; i < actualRows; ++i) {
            const uint32_t mBlock = i / GMM_BLOCK_LENGTH;
            const uint32_t r = i % GMM_BLOCK_LENGTH;
            const uint32_t srcRowIdx = idxAPermGm.GetValue(cwsRowStart + i);
            const uint64_t srcOffset = static_cast<uint64_t>(srcRowIdx) * K + kOff;
            const uint32_t dstOffset = mBlock * GMM_FRACTAL_SIZE + r * GMM_C0_FLOAT;
            AscendC::DataCopy(a1Local[dstOffset], aGm[srcOffset], copyParams);
        }
        a1Queue.EnQue<float>(a1Local);
    }

    __aicore__ inline void SplitA(uint32_t kChunk)
    {
        AscendC::LocalTensor<float> a1Local = a1Queue.DeQue<float>();
        AscendC::LocalTensor<float> a2Local = a2Queue.AllocTensor<float>();
        AscendC::LoadData2DParams lp;
        lp.repeatTimes = static_cast<uint8_t>(CeilDiv(kChunk, GMM_C0_FLOAT));
        lp.srcStride = 1;
        lp.dstGap = 0;
        lp.ifTranspose = false;
        AscendC::LoadData(a2Local, a1Local, lp);
        a2Queue.EnQue<float>(a2Local);
        a1Queue.FreeTensor(a1Local);
    }

    __aicore__ inline void LoadB1(uint32_t bIdx, uint32_t kOff, uint32_t nOff,
                                  uint32_t kChunk, uint32_t nChunk)
    {
        AscendC::LocalTensor<float> b1Local = b1Queue.AllocTensor<float>();
        AscendC::Nd2NzParams p;
        p.ndNum = 1;
        p.nValue = static_cast<uint16_t>(kChunk);
        p.dValue = static_cast<uint16_t>(nChunk);
        p.srcNdMatrixStride = 0;
        p.srcDValue = static_cast<uint16_t>(N);  // B[bIdx] row stride = N
        p.dstNzC0Stride = static_cast<uint16_t>(CeilAlign(kChunk, GMM_BLOCK_LENGTH));
        p.dstNzNStride = 1;
        p.dstNzMatrixStride = 0;
        const uint64_t bOffset = static_cast<uint64_t>(bIdx) * K * N +
                                 static_cast<uint64_t>(kOff) * N + nOff;
        AscendC::DataCopy(b1Local, bGm[bOffset], p);
        b1Queue.EnQue<float>(b1Local);
    }

    __aicore__ inline void SplitBTranspose(uint32_t kChunk, uint32_t nChunk)
    {
        AscendC::LocalTensor<float> b1Local = b1Queue.DeQue<float>();
        AscendC::LocalTensor<float> b2Local = b2Queue.AllocTensor<float>();
        AscendC::LoadData3DParamsV2<float> lp;
        lp.l1H = static_cast<uint16_t>(CeilAlign(kChunk, GMM_BLOCK_LENGTH));
        lp.l1W = 1;
        lp.channelSize = static_cast<uint16_t>(CeilAlign(nChunk, GMM_C0_FLOAT));
        lp.kExtension = static_cast<uint16_t>(CeilAlign(nChunk, GMM_C0_FLOAT));
        lp.mExtension = static_cast<uint16_t>(CeilAlign(kChunk, GMM_BLOCK_LENGTH));
        lp.strideW = 1;
        lp.strideH = 1;
        lp.filterW = 1;
        lp.filterH = 1;
        lp.dilationFilterW = 1;
        lp.dilationFilterH = 1;
        lp.filterSizeW = false;
        lp.filterSizeH = false;
        lp.enTranspose = true;
        lp.fMatrixCtrl = false;
        AscendC::LoadData(b2Local, b1Local, lp);
        b2Queue.EnQue<float>(b2Local);
        b1Queue.FreeTensor(b1Local);
    }

    __aicore__ inline void Compute(uint32_t actualRows, uint32_t nChunk,
                                   uint32_t kChunk, bool initC,
                                   AscendC::LocalTensor<float> &co1Local)
    {
        AscendC::LocalTensor<float> a2Local = a2Queue.DeQue<float>();
        AscendC::LocalTensor<float> b2Local = b2Queue.DeQue<float>();
        AscendC::MmadParams mp;
        // Mmad with m == 1 drops the K fractals beyond the first one; compute a
        // 2-row tile instead and let Fixpipe copy only the real rows
        // (fm.mSize == actualRows). Rows past actualRows are discarded.
        mp.m = static_cast<uint16_t>(actualRows == 1 ? 2 : actualRows);
        mp.n = static_cast<uint16_t>(nChunk);
        mp.k = static_cast<uint16_t>(kChunk);
        mp.cmatrixInitVal = initC;
        mp.kDirectionAlign = false;  // A not transposed
        AscendC::Mmad(co1Local, a2Local, b2Local, mp);
        AscendC::PipeBarrier<PIPE_M>();
        a2Queue.FreeTensor(a2Local);
        b2Queue.FreeTensor(b2Local);
    }

    __aicore__ inline void CopyOut(uint32_t cwsRowOff, uint32_t nOff,
                                   uint32_t actualRows, uint32_t nChunk,
                                   AscendC::LocalTensor<float> &co1Local)
    {
        AscendC::FixpipeParamsV220 fp;
        fp.nSize = static_cast<uint16_t>(nChunk);
        fp.mSize = static_cast<uint16_t>(actualRows);
        fp.srcStride = static_cast<uint16_t>(CeilAlign(actualRows, GMM_BLOCK_LENGTH));
        fp.dstStride = N;
        fp.ndNum = 1;
        fp.srcNdStride = 0;
        fp.dstNdStride = 0;
        fp.quantPre = QuantMode_t::NoQuant;
        AscendC::Fixpipe(cWsGm[static_cast<uint64_t>(cwsRowOff) * N + nOff],
                         co1Local, fp);
    }

    __aicore__ inline uint32_t CeilDiv(uint32_t a, uint32_t b)
    {
        if (b == 0) return 0;
        return (a + b - 1) / b;
    }
    __aicore__ inline uint32_t CeilAlign(uint32_t a, uint32_t b) { return CeilDiv(a, b) * b; }
    __aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }

    uint32_t M = 0;
    uint32_t K = 0;
    uint32_t N = 0;
    uint32_t numGroups = 0;
    uint32_t nTile = 0;
    uint32_t kTile = 0;

    AscendC::TQue<AscendC::TPosition::A1, GMM_BUFFER_NUM> a1Queue;
    AscendC::TQue<AscendC::TPosition::B1, GMM_BUFFER_NUM> b1Queue;
    AscendC::TQue<AscendC::TPosition::A2, GMM_BUFFER_NUM> a2Queue;
    AscendC::TQue<AscendC::TPosition::B2, GMM_BUFFER_NUM> b2Queue;
    AscendC::TQue<AscendC::TPosition::CO1, GMM_BUFFER_NUM> co1Queue;

    AscendC::GlobalTensor<float> aGm;
    AscendC::GlobalTensor<float> bGm;
    AscendC::GlobalTensor<float> cWsGm;
    AscendC::GlobalTensor<uint32_t> seglenGm;
    AscendC::GlobalTensor<uint32_t> groupOffsetsGm;
    AscendC::GlobalTensor<uint32_t> idxAPermGm;
    AscendC::GlobalTensor<uint32_t> idxBGroupGm;
};

// ===========================================================================
// AIV write-back: C[rowPerm[i], :] = C_ws[i, :] for every gathered row.
// Runs after the grouped Cube GEMM; the workspace rows are in group order and
// are restored to the caller's row order here.
// ===========================================================================
class GatherMmWritebackAivKernel {
public:
    __aicore__ inline void Init(GM_ADDR cWsData, GM_ADDR cData,
                                GM_ADDR rowPermData, uint32_t m, uint32_t n,
                                AscendC::TPipe *pipe)
    {
        this->M = m;
        this->N = n;
        this->pipe = pipe;
        cWsGm.SetGlobalBuffer((__gm__ float *)cWsData,
                              static_cast<uint64_t>(m) * n);
        cGm.SetGlobalBuffer((__gm__ float *)cData);
        rowPermGm.SetGlobalBuffer((__gm__ uint32_t *)rowPermData, m);
    }

    __aicore__ inline void Process()
    {
        uint32_t rLo = 0;
        uint32_t rHi = 0;
        uint32_t ubElements = 0;
        if (!ResolveRange(rLo, rHi, ubElements)) return;

        const uint32_t myRows = rHi - rLo;
        uint32_t permElems = myRows;
        if (permElems < 8) permElems = 8;
        permElems = (permElems + 7) / 8 * 8;
        AscendC::TBuf<AscendC::TPosition::VECCALC> permBuf;
        pipe->InitBuffer(permBuf, permElems * sizeof(uint32_t));
        AscendC::LocalTensor<uint32_t> permLocal = permBuf.Get<uint32_t>();
        AscendC::DataCopyExtParams permLoad;
        permLoad.blockCount = 1;
        permLoad.blockLen = static_cast<uint32_t>(myRows * sizeof(uint32_t));
        permLoad.srcStride = 0;
        permLoad.dstStride = 0;
        permLoad.rsv = 0;
        AscendC::DataCopyPadExtParams<uint32_t> permPad{false, 0, 0, 0};
        AscendC::DataCopyPad(permLocal, rowPermGm[rLo], permLoad, permPad);
        AscendC::PipeBarrier<PIPE_MTE2>();

        CopyRows(rLo, rHi, permLocal, ubElements);
    }

private:
    __aicore__ inline bool ResolveRange(uint32_t &rLo, uint32_t &rHi,
                                        uint32_t &ubElements)
    {
        const uint32_t blockNum = AscendC::GetBlockNum();
        if (blockNum == 0 || N == 0) return false;

        ubElements = N < 8 ? 8 : N;
        ubElements = (ubElements + 7) / 8 * 8;  // 32B alignment
        const uint32_t rowsPerCore = (M + blockNum - 1) / blockNum;
        rLo = AscendC::GetBlockIdx() * rowsPerCore;
        rHi = rLo + rowsPerCore;
        if (rHi > M) rHi = M;
        if (rLo >= rHi) return false;
        // The row-permutation buffer is sized by the rows this block owns, so a
        // narrow N does not make the whole budget safe when M is large.
        const uint32_t permElems = ((rowsPerCore > 8 ? rowsPerCore : 8) + 7) / 8 * 8;
        const uint64_t ubAlloc = 4ULL * ubElements * sizeof(float) +
                                 static_cast<uint64_t>(permElems) * sizeof(uint32_t);
        return ubAlloc <= GMM_UB_AVAILABLE;
    }

    __aicore__ inline void CopyRows(uint32_t rLo, uint32_t rHi,
                                    AscendC::LocalTensor<uint32_t> &permLocal,
                                    uint32_t ubElements)
    {
        AscendC::TQue<AscendC::TPosition::VECIN, 2> inQueue;
        AscendC::TQue<AscendC::TPosition::VECOUT, 2> outQueue;
        pipe->InitBuffer(inQueue, 2, ubElements * sizeof(float));
        pipe->InitBuffer(outQueue, 2, ubElements * sizeof(float));

        AscendC::DataCopyExtParams loadParams;
        loadParams.blockCount = 1;
        loadParams.blockLen = static_cast<uint32_t>(N * sizeof(float));
        loadParams.srcStride = 0;
        loadParams.dstStride = 0;
        loadParams.rsv = 0;
        AscendC::DataCopyPadExtParams<float> padParams{false, 0, 0, 0};

        AscendC::DataCopyExtParams storeParams;
        storeParams.blockCount = 1;
        storeParams.blockLen = static_cast<uint32_t>(N * sizeof(float));
        storeParams.srcStride = 0;
        storeParams.dstStride = 0;
        storeParams.rsv = 0;

        for (uint32_t i = rLo; i < rHi; ++i) {
            const uint32_t target = permLocal.GetValue(i - rLo);
            AscendC::LocalTensor<float> rowLocal = inQueue.AllocTensor<float>();
            AscendC::DataCopyPad(rowLocal, cWsGm[static_cast<uint64_t>(i) * N],
                                 loadParams, padParams);
            inQueue.EnQue<float>(rowLocal);
            AscendC::LocalTensor<float> rowIn = inQueue.DeQue<float>();
            AscendC::LocalTensor<float> outLocal = outQueue.AllocTensor<float>();
            AscendC::DataCopy(outLocal, rowIn, ubElements);
            outQueue.EnQue<float>(outLocal);
            AscendC::LocalTensor<float> outReady = outQueue.DeQue<float>();
            AscendC::DataCopyPad(cGm[static_cast<uint64_t>(target) * N], outReady,
                                 storeParams);
            outQueue.FreeTensor(outReady);
            inQueue.FreeTensor(rowIn);
        }
    }

private:
    uint32_t M = 0;
    uint32_t N = 0;
    AscendC::TPipe *pipe = nullptr;

    AscendC::GlobalTensor<float> cWsGm;
    AscendC::GlobalTensor<float> cGm;
    AscendC::GlobalTensor<uint32_t> rowPermGm;
};

}  // namespace gather_mm
}  // namespace ops_gnn


// MIX_AIC_1_1 keeps blockDim == AIC blocks == AIV blocks; the unused core type
// returns immediately.
#define OPSGNN_DEFINE_GATHER_MM_K1_KERNEL(functionName)                       \
extern "C" __global__ __aicore__ void functionName(                        \
    GM_ADDR aData, GM_ADDR bData, GM_ADDR cWsData, GM_ADDR seglenData,     \
    GM_ADDR groupOffsetsData, GM_ADDR idxAPermData, GM_ADDR idxBGroupData, \
    uint32_t m, uint32_t k, uint32_t n, uint32_t numGroups, uint32_t nTile, \
    uint32_t kTile)                                                        \
{                                                                          \
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);                     \
    AscendC::TPipe pipe;                                                   \
    if ASCEND_IS_AIV {                                                     \
        return;                                                            \
    }                                                                      \
    ops_gnn::gather_mm::GatherMmK1Kernel processor;                      \
    processor.Init(aData, bData, cWsData, seglenData, groupOffsetsData,     \
                   idxAPermData, idxBGroupData, m, k, n, numGroups, nTile,  \
                   kTile, &pipe);                                          \
    processor.Process();                                                   \
}

#define OPSGNN_DEFINE_GATHER_MM_WRITEBACK_KERNEL(functionName)                 \
extern "C" __global__ __aicore__ void functionName(                        \
    GM_ADDR cWsData, GM_ADDR cData, GM_ADDR rowPermData, uint32_t m,       \
    uint32_t n)                                                            \
{                                                                          \
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);                     \
    if ASCEND_IS_AIC {                                                     \
        return;                                                            \
    }                                                                      \
    AscendC::TPipe pipe;                                                   \
    ops_gnn::gather_mm::GatherMmWritebackAivKernel processor;           \
    processor.Init(cWsData, cData, rowPermData, m, n, &pipe);              \
    processor.Process();                                                   \
}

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

class GatherMmK2Kernel {
public:
    __aicore__ inline void Init(GM_ADDR aData, GM_ADDR bData, GM_ADDR cData,
                                GM_ADDR seglenData, GM_ADDR groupOffsetsData,
                                GM_ADDR idxAPermData, GM_ADDR idxBPermData,
                                GM_ADDR idxCGroupData, uint32_t m, uint32_t k,
                                uint32_t n, uint32_t numGroups, uint32_t nTile,
                                AscendC::TPipe *pipe)
    {
        this->M = m;
        this->K = k;
        this->N = n;
        this->numGroups = numGroups;
        this->nTile = nTile;

        aGm.SetGlobalBuffer((__gm__ float *)aData,
                            static_cast<uint64_t>(m) * k);
        bGm.SetGlobalBuffer((__gm__ float *)bData);
        cGm.SetGlobalBuffer((__gm__ float *)cData);
        seglenGm.SetGlobalBuffer((__gm__ uint32_t *)seglenData, numGroups);
        groupOffsetsGm.SetGlobalBuffer((__gm__ uint32_t *)groupOffsetsData,
                                       numGroups);
        idxAPermGm.SetGlobalBuffer((__gm__ uint32_t *)idxAPermData, m);
        idxBPermGm.SetGlobalBuffer((__gm__ uint32_t *)idxBPermData, m);
        idxCGroupGm.SetGlobalBuffer((__gm__ uint32_t *)idxCGroupData, numGroups);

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
            const uint32_t cIdx = idxCGroupGm.GetValue(g);
            if (Mg == 0 || K == 0 || N == 0) continue;

            uint32_t innerKtile = Min(GMM_MAX_KTILE, Mg);
            innerKtile = (innerKtile / GMM_C0_FLOAT) * GMM_C0_FLOAT;
            if (innerKtile == 0) innerKtile = GMM_C0_FLOAT;
            ProcessGroup(Mg, groupOffset, cIdx, innerKtile);
        }
    }

private:
    __aicore__ inline void ProcessGroup(uint32_t Mg, uint32_t groupOffset,
                                        uint32_t cIdx, uint32_t innerKtile)
    {
        const uint32_t mBlocks = CeilDiv(K, GMM_BLOCK_LENGTH);
        for (uint32_t mBlk = 0; mBlk < mBlocks; ++mBlk) {
            const uint32_t mOffK = mBlk * GMM_BLOCK_LENGTH;
            const uint32_t actualRowsK = Min(GMM_BLOCK_LENGTH, K - mOffK);

            for (uint32_t nOff = 0; nOff < N; nOff += nTile) {
                const uint32_t nChunk = Min(nTile, N - nOff);
                AscendC::LocalTensor<float> co1Local = co1Queue.AllocTensor<float>();
                bool initC = true;

                for (uint32_t kOff = 0; kOff < Mg; kOff += innerKtile) {
                    const uint32_t kChunk = Min(innerKtile, Mg - kOff);
                    LoadA1(groupOffset + kOff, mOffK, kChunk, actualRowsK);
                    SplitATranspose(kChunk, actualRowsK);
                    LoadB1(groupOffset + kOff, nOff, kChunk, nChunk);
                    SplitBTranspose(kChunk, nChunk);
                    Compute(actualRowsK, nChunk, kChunk, initC, co1Local);
                    initC = false;
                }

                co1Queue.EnQue(co1Local);
                AscendC::LocalTensor<float> co1Out = co1Queue.DeQue<float>();
                CopyOut(cIdx, mOffK, nOff, actualRowsK, nChunk, co1Out);
                co1Queue.FreeTensor(co1Out);
            }
        }
    }

    __aicore__ inline void LoadA1(uint32_t cwsRowStart, uint32_t mOffK,
                                  uint32_t kChunk, uint32_t actualRowsK)
    {
        AscendC::LocalTensor<float> a1Local = a1Queue.AllocTensor<float>();
        const uint32_t nBlocks = CeilDiv(kChunk, GMM_BLOCK_LENGTH);
        const uint32_t dBlocks = CeilDiv(actualRowsK, GMM_C0_FLOAT);
        AscendC::DataCopyParams copyParams;
        copyParams.blockCount = static_cast<uint16_t>(dBlocks);
        copyParams.blockLen = 1;
        copyParams.srcGap = 0;
        copyParams.dstGap = static_cast<uint16_t>(nBlocks * GMM_BLOCK_LENGTH - 1);

        for (uint32_t i = 0; i < kChunk; ++i) {
            const uint32_t nBlock = i / GMM_BLOCK_LENGTH;
            const uint32_t r = i % GMM_BLOCK_LENGTH;
            const uint32_t srcRowIdx = idxAPermGm.GetValue(cwsRowStart + i);
            const uint64_t srcOffset = static_cast<uint64_t>(srcRowIdx) * K + mOffK;
            const uint32_t dstOffset = nBlock * GMM_FRACTAL_SIZE + r * GMM_C0_FLOAT;
            AscendC::DataCopy(a1Local[dstOffset], aGm[srcOffset], copyParams);
        }
        a1Queue.EnQue<float>(a1Local);
    }

    // One NZ tile -> the Cube's transposed orientation through the 3D load path;
    // `channels` is the row extent of the transposed output.
    __aicore__ inline void LoadDataTransposed(AscendC::LocalTensor<float> &dst,
                                              AscendC::LocalTensor<float> &src,
                                              uint32_t kChunk, uint32_t channels)
    {
        AscendC::LoadData3DParamsV2<float> lp;
        lp.l1H = static_cast<uint16_t>(CeilAlign(kChunk, GMM_BLOCK_LENGTH));
        lp.l1W = 1;
        lp.channelSize = static_cast<uint16_t>(CeilAlign(channels, GMM_C0_FLOAT));
        lp.kExtension = static_cast<uint16_t>(CeilAlign(channels, GMM_C0_FLOAT));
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
        AscendC::LoadData(dst, src, lp);
    }

    __aicore__ inline void SplitATranspose(uint32_t kChunk, uint32_t actualRowsK)
    {
        AscendC::LocalTensor<float> a1Local = a1Queue.DeQue<float>();
        AscendC::LocalTensor<float> a2Local = a2Queue.AllocTensor<float>();
        LoadDataTransposed(a2Local, a1Local, kChunk, actualRowsK);
        a2Queue.EnQue<float>(a2Local);
        a1Queue.FreeTensor(a1Local);
    }

    __aicore__ inline void LoadB1(uint32_t cwsRowStart, uint32_t nOff,
                                  uint32_t kChunk, uint32_t nChunk)
    {
        AscendC::LocalTensor<float> b1Local = b1Queue.AllocTensor<float>();
        const uint32_t nBlocks = CeilDiv(kChunk, GMM_BLOCK_LENGTH);
        const uint32_t dBlocks = CeilDiv(nChunk, GMM_C0_FLOAT);
        AscendC::DataCopyParams copyParams;
        copyParams.blockCount = static_cast<uint16_t>(dBlocks);
        copyParams.blockLen = 1;
        copyParams.srcGap = 0;
        copyParams.dstGap = static_cast<uint16_t>(nBlocks * GMM_BLOCK_LENGTH - 1);

        for (uint32_t i = 0; i < kChunk; ++i) {
            const uint32_t nBlock = i / GMM_BLOCK_LENGTH;
            const uint32_t r = i % GMM_BLOCK_LENGTH;
            const uint32_t srcRowIdx = idxBPermGm.GetValue(cwsRowStart + i);
            const uint64_t srcOffset = static_cast<uint64_t>(srcRowIdx) * N + nOff;
            const uint32_t dstOffset = nBlock * GMM_FRACTAL_SIZE + r * GMM_C0_FLOAT;
            AscendC::DataCopy(b1Local[dstOffset], bGm[srcOffset], copyParams);
        }
        b1Queue.EnQue<float>(b1Local);
    }

    __aicore__ inline void SplitBTranspose(uint32_t kChunk, uint32_t nChunk)
    {
        AscendC::LocalTensor<float> b1Local = b1Queue.DeQue<float>();
        AscendC::LocalTensor<float> b2Local = b2Queue.AllocTensor<float>();
        LoadDataTransposed(b2Local, b1Local, kChunk, nChunk);
        b2Queue.EnQue<float>(b2Local);
        b1Queue.FreeTensor(b1Local);
    }

    __aicore__ inline void Compute(uint32_t actualRowsK, uint32_t nChunk,
                                   uint32_t kChunk, bool initC,
                                   AscendC::LocalTensor<float> &co1Local)
    {
        AscendC::LocalTensor<float> a2Local = a2Queue.DeQue<float>();
        AscendC::LocalTensor<float> b2Local = b2Queue.DeQue<float>();
        AscendC::MmadParams mp;
        // Same workaround as Kernel 1: Mmad with m == 1 drops the K fractals
        // beyond the first one, so compute a 2-row tile and let Fixpipe copy
        // only the real rows (fp.mSize == actualRowsK).
        mp.m = static_cast<uint16_t>(actualRowsK == 1 ? 2 : actualRowsK);
        mp.n = static_cast<uint16_t>(nChunk);
        mp.k = static_cast<uint16_t>(kChunk);
        mp.cmatrixInitVal = initC;
        mp.kDirectionAlign = true;  // A is transposed
        AscendC::Mmad(co1Local, a2Local, b2Local, mp);
        AscendC::PipeBarrier<PIPE_M>();
        a2Queue.FreeTensor(a2Local);
        b2Queue.FreeTensor(b2Local);
    }

    __aicore__ inline void CopyOut(uint32_t cIdx, uint32_t mOffK, uint32_t nOff,
                                   uint32_t actualRowsK, uint32_t nChunk,
                                   AscendC::LocalTensor<float> &co1Local)
    {
        AscendC::FixpipeParamsV220 fp;
        fp.nSize = static_cast<uint16_t>(nChunk);
        fp.mSize = static_cast<uint16_t>(actualRowsK);
        fp.srcStride = static_cast<uint16_t>(CeilAlign(actualRowsK, GMM_BLOCK_LENGTH));
        fp.dstStride = N;
        fp.ndNum = 1;
        fp.srcNdStride = 0;
        fp.dstNdStride = 0;
        fp.quantPre = QuantMode_t::NoQuant;
        const uint64_t dstOffset = static_cast<uint64_t>(cIdx) * K * N +
                                   static_cast<uint64_t>(mOffK) * N + nOff;
        AscendC::Fixpipe(cGm[dstOffset], co1Local, fp);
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

    AscendC::TQue<AscendC::TPosition::A1, GMM_BUFFER_NUM> a1Queue;
    AscendC::TQue<AscendC::TPosition::B1, GMM_BUFFER_NUM> b1Queue;
    AscendC::TQue<AscendC::TPosition::A2, GMM_BUFFER_NUM> a2Queue;
    AscendC::TQue<AscendC::TPosition::B2, GMM_BUFFER_NUM> b2Queue;
    AscendC::TQue<AscendC::TPosition::CO1, GMM_BUFFER_NUM> co1Queue;

    AscendC::GlobalTensor<float> aGm;
    AscendC::GlobalTensor<float> bGm;
    AscendC::GlobalTensor<float> cGm;
    AscendC::GlobalTensor<uint32_t> seglenGm;
    AscendC::GlobalTensor<uint32_t> groupOffsetsGm;
    AscendC::GlobalTensor<uint32_t> idxAPermGm;
    AscendC::GlobalTensor<uint32_t> idxBPermGm;
    AscendC::GlobalTensor<uint32_t> idxCGroupGm;
};

}  // namespace gather_mm
}  // namespace ops_gnn

#define OPSGNN_DEFINE_GATHER_MM_K2_KERNEL(functionName)                       \
extern "C" __global__ __aicore__ void functionName(                        \
    GM_ADDR aData, GM_ADDR bData, GM_ADDR cData, GM_ADDR seglenData,       \
    GM_ADDR groupOffsetsData, GM_ADDR idxAPermData, GM_ADDR idxBPermData,  \
    GM_ADDR idxCGroupData, uint32_t m, uint32_t k, uint32_t n,             \
    uint32_t numGroups, uint32_t nTile)                                    \
{                                                                          \
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);                     \
    AscendC::TPipe pipe;                                                   \
    if ASCEND_IS_AIV {                                                     \
        return;                                                            \
    }                                                                      \
    ops_gnn::gather_mm::GatherMmK2Kernel processor;                        \
    processor.Init(aData, bData, cData, seglenData, groupOffsetsData,       \
                   idxAPermData, idxBPermData, idxCGroupData, m, k, n,     \
                   numGroups, nTile, &pipe);                               \
    processor.Process();                                                   \
}

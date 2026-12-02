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

class GatherMmAtomicAivKernel {
public:
    __aicore__ inline void Init(GM_ADDR cWsData, GM_ADDR cData,
                                GM_ADDR scatterIdxData, uint32_t m, uint32_t n,
                                AscendC::TPipe *pipe)
    {
        this->M = m;
        this->N = n;
        this->pipe = pipe;
        cWsGm.SetGlobalBuffer((__gm__ float *)cWsData,
                              static_cast<uint64_t>(m) * n);
        cGm.SetGlobalBuffer((__gm__ float *)cData);
        scatterIdxGm.SetGlobalBuffer((__gm__ uint32_t *)scatterIdxData, m);
    }

    __aicore__ inline void Process()
    {
        const uint32_t blockIdx = AscendC::GetBlockIdx();
        const uint32_t blockNum = AscendC::GetBlockNum();
        if (blockNum == 0 || N == 0) return;

        uint32_t ubElements = N;
        if (ubElements < 8) ubElements = 8;
        ubElements = (ubElements + 7) / 8 * 8;  // 32B alignment

        const uint32_t rowsPerCore = CeilDiv(M, blockNum);
        const uint32_t rLo = blockIdx * rowsPerCore;
        uint32_t rHi = rLo + rowsPerCore;
        if (rHi > M) rHi = M;
        if (rLo >= rHi) return;
        const uint32_t myRows = rHi - rLo;

        uint32_t idxElems = myRows;
        if (idxElems < 8) idxElems = 8;
        idxElems = (idxElems + 7) / 8 * 8;

        AscendC::TBuf<AscendC::TPosition::VECCALC> idxBuf;
        pipe->InitBuffer(idxBuf, idxElems * sizeof(uint32_t));
        AscendC::LocalTensor<uint32_t> idxLocal = idxBuf.Get<uint32_t>();
        AscendC::DataCopyExtParams idxLoadParams;
        idxLoadParams.blockCount = 1;
        idxLoadParams.blockLen = static_cast<uint32_t>(myRows * sizeof(uint32_t));
        idxLoadParams.srcStride = 0;
        idxLoadParams.dstStride = 0;
        idxLoadParams.rsv = 0;
        AscendC::DataCopyPadExtParams<uint32_t> idxPadParams{false, 0, 0, 0};
        AscendC::DataCopyPad(idxLocal, scatterIdxGm[rLo], idxLoadParams, idxPadParams);
        AscendC::PipeBarrier<PIPE_MTE2>();

        ProcessAtomicScatter(idxLocal, rLo, rHi, myRows, idxElems, ubElements);
    }

private:
    __aicore__ inline void ProcessAtomicScatter(AscendC::LocalTensor<uint32_t> &idxLocal,
                                                uint32_t rLo, uint32_t rHi,
                                                uint32_t myRows, uint32_t idxElems,
                                                uint32_t ubElements)
    {
        const uint32_t ubAlloc = 5 * ubElements * sizeof(float) +
                                 2 * myRows * sizeof(uint32_t) + 256;
        if (ubAlloc > GMM_UB_AVAILABLE) {
            return;
        }
        AscendC::TQue<AscendC::TPosition::VECIN, 2> inQueue;
        AscendC::TQue<AscendC::TPosition::VECOUT, 2> outQueue;
        AscendC::TBuf<AscendC::TPosition::VECCALC> aggBufCalc;
        pipe->InitBuffer(inQueue, 2, ubElements * sizeof(float));
        pipe->InitBuffer(outQueue, 2, ubElements * sizeof(float));
        pipe->InitBuffer(aggBufCalc, ubElements * sizeof(float));
        AscendC::LocalTensor<float> aggBuf = aggBufCalc.Get<float>();

        AscendC::TBuf<AscendC::TPosition::VECCALC> rowPermBufCalc;
        pipe->InitBuffer(rowPermBufCalc, idxElems * sizeof(uint32_t));
        AscendC::LocalTensor<uint32_t> rowPermBuf = rowPermBufCalc.Get<uint32_t>();

        AscendC::DataCopyExtParams loadParams;
        AscendC::DataCopyExtParams storeParams;
        AscendC::DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
        BuildCopyParams(loadParams, storeParams);

        InitAndSort(idxLocal, rowPermBuf, myRows);
        AscendC::SetAtomicAdd<float>();
        AccumulateTargets(idxLocal, rowPermBuf, inQueue, outQueue, aggBuf,
                          loadParams, padParams, storeParams, rLo, myRows,
                          ubElements);
        AscendC::SetAtomicNone();
    }

private:
    __aicore__ inline uint32_t CeilDiv(uint32_t a, uint32_t b)
    {
        if (b == 0) return 0;
        return (a + b - 1) / b;
    }

    __aicore__ inline void BuildCopyParams(AscendC::DataCopyExtParams &loadParams,
                                           AscendC::DataCopyExtParams &storeParams)
    {
        loadParams.blockCount = 1;
        loadParams.blockLen = static_cast<uint32_t>(N * sizeof(float));
        loadParams.srcStride = 0;
        loadParams.dstStride = 0;
        loadParams.rsv = 0;
        storeParams = loadParams;
    }

    __aicore__ inline void InitAndSort(AscendC::LocalTensor<uint32_t> &idxLocal,
                                       AscendC::LocalTensor<uint32_t> &rowPermBuf,
                                       uint32_t myRows)
    {
        for (uint32_t j = 0; j < myRows; ++j) {
            rowPermBuf.SetValue(j, j);
        }
        // Insertion sort by target inside the chunk.
        for (uint32_t i = 1; i < myRows; ++i) {
            const uint32_t key = idxLocal.GetValue(i);
            const uint32_t keyRow = rowPermBuf.GetValue(i);
            int32_t j = static_cast<int32_t>(i) - 1;
            while (j >= 0) {
                const uint32_t uj = static_cast<uint32_t>(j);
                const uint32_t val = idxLocal.GetValue(uj);
                if (val <= key) break;
                idxLocal.SetValue(uj + 1, val);
                rowPermBuf.SetValue(uj + 1, rowPermBuf.GetValue(uj));
                --j;
            }
            const uint32_t insertPos = static_cast<uint32_t>(j + 1);
            idxLocal.SetValue(insertPos, key);
            rowPermBuf.SetValue(insertPos, keyRow);
        }
    }

    __aicore__ inline void FlushRow(
        AscendC::TQue<AscendC::TPosition::VECOUT, 2> &outQueue,
        AscendC::LocalTensor<float> &aggBuf, uint32_t target,
        AscendC::DataCopyExtParams &storeParams, uint32_t ubElements)
    {
        auto outBuf = outQueue.AllocTensor<float>();
        AscendC::DataCopy(outBuf, aggBuf, ubElements);
        outQueue.EnQue<float>(outBuf);
        auto outReady = outQueue.DeQue<float>();
        AscendC::DataCopyPad(cGm[static_cast<uint64_t>(target) * N], outReady,
                             storeParams);
        outQueue.FreeTensor(outReady);
    }

    __aicore__ inline void AccumulateTargets(
        AscendC::LocalTensor<uint32_t> &idxLocal,
        AscendC::LocalTensor<uint32_t> &rowPermBuf,
        AscendC::TQue<AscendC::TPosition::VECIN, 2> &inQueue,
        AscendC::TQue<AscendC::TPosition::VECOUT, 2> &outQueue,
        AscendC::LocalTensor<float> &aggBuf,
        AscendC::DataCopyExtParams &loadParams,
        AscendC::DataCopyPadExtParams<float> &padParams,
        AscendC::DataCopyExtParams &storeParams, uint32_t rLo,
        uint32_t myRows, uint32_t ubElements)
    {
        uint32_t prevTarget = idxLocal.GetValue(0);
        const uint32_t firstOrigRow = rowPermBuf.GetValue(0);
        auto firstRow = inQueue.AllocTensor<float>();
        AscendC::DataCopyPad(
            firstRow, cWsGm[static_cast<uint64_t>(rLo + firstOrigRow) * N],
            loadParams, padParams);
        inQueue.EnQue<float>(firstRow);
        firstRow = inQueue.DeQue<float>();
        AscendC::DataCopy(aggBuf, firstRow, ubElements);
        inQueue.FreeTensor(firstRow);

        for (uint32_t si = 1; si < myRows; ++si) {
            const uint32_t target = idxLocal.GetValue(si);
            const uint32_t origRowIdx = rowPermBuf.GetValue(si);
            auto nextRow = inQueue.AllocTensor<float>();
            AscendC::DataCopyPad(
                nextRow, cWsGm[static_cast<uint64_t>(rLo + origRowIdx) * N],
                loadParams, padParams);
            inQueue.EnQue<float>(nextRow);
            nextRow = inQueue.DeQue<float>();
            if (target == prevTarget) {
                AscendC::Add(aggBuf, aggBuf, nextRow, static_cast<int32_t>(N));
            } else {
                FlushRow(outQueue, aggBuf, prevTarget, storeParams, ubElements);
                AscendC::DataCopy(aggBuf, nextRow, ubElements);
                prevTarget = target;
            }
            inQueue.FreeTensor(nextRow);
        }
        if (myRows > 0) {
            FlushRow(outQueue, aggBuf, prevTarget, storeParams, ubElements);
        }
    }

    uint32_t M = 0;
    uint32_t N = 0;
    AscendC::TPipe *pipe = nullptr;

    AscendC::GlobalTensor<float> cWsGm;
    AscendC::GlobalTensor<float> cGm;
    AscendC::GlobalTensor<uint32_t> scatterIdxGm;
};

}  // namespace gather_mm
}  // namespace ops_gnn

#define OPSGNN_DEFINE_GATHER_MM_ATOMIC_KERNEL(functionName)                   \
extern "C" __global__ __aicore__ void functionName(                        \
    GM_ADDR cWsData, GM_ADDR cData, GM_ADDR scatterIdxData, uint32_t m,    \
    uint32_t n)                                                            \
{                                                                          \
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);                     \
    if ASCEND_IS_AIC {                                                     \
        return;                                                            \
    }                                                                      \
    AscendC::TPipe pipe;                                                   \
    ops_gnn::gather_mm::GatherMmAtomicAivKernel processor;                 \
    processor.Init(cWsData, cData, scatterIdxData, m, n, &pipe);           \
    processor.Process();                                                   \
}

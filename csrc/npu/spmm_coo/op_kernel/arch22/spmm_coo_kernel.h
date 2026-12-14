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

#include "spmm_coo_tiling.h"

#include <cstdint>

#include "kernel_operator.h"

namespace opsgnn {

namespace {

constexpr uint32_t kCooBufferNum = 2;
constexpr uint32_t kCooUbReserved = 2048;
constexpr uint32_t kCooAlignBytes = 32;
constexpr uint32_t kCooCmpRepeat = 64;

__aicore__ inline uint32_t CooAlignUp(uint32_t value, uint32_t align)
{
    if (align == 0) return value;
    return (value + align - 1) / align * align;
}

}  // namespace

// Fused COO SpMM: for every destination row it streams the incident edges,
// builds the message op(feat[src], edge_feat[eid]) and reduces it in place.
// The CSR arrays are the dst-major view produced by CooToCsr: indptr is indexed
// by destination rows, indices holds the source node of every slot and edge ids
// hold the original edge id (or the slot index when no data was supplied).
template <typename DType>
class SpmmCooKernel {
public:
    __aicore__ inline void Init(GM_ADDR lhsData, GM_ADDR rhsData,
                                GM_ADDR indptrData, GM_ADDR indicesData,
                                GM_ADDR edgeIdsData, GM_ADDR outData,
                                GM_ADDR argXData, GM_ADDR argYData,
                                GM_ADDR tilingData, AscendC::TPipe* pipe)
    {
        const __gm__ SpmmCooTilingData* tiling =
            reinterpret_cast<const __gm__ SpmmCooTilingData*>(tilingData);
        M_ = tiling->numDstRows;
        K_ = tiling->numSrcRows;
        N_ = tiling->featureWidth;
        nnz_ = tiling->nonZeroCount;
        reduce_ = tiling->reduce;
        message_ = tiling->message;
        hasEdgeIds_ = tiling->hasEdgeIds != 0;
        argFlags_ = tiling->argFlags;
        useLhs_ = message_ != SPMM_COO_MSG_COPY_RHS;
        useRhs_ = message_ != SPMM_COO_MSG_COPY_LHS;
        startRow_ = 0;
        localRowCount_ = 0;
        const uint32_t ubBytes = tiling->ubBytes;
        if (IsInvalidTiling(ubBytes) || !InitLocalBuffers(ubBytes, pipe)) return;
        if (!InitWorkRange()) return;
        InitGlobalBuffers(lhsData, rhsData, indptrData, indicesData, edgeIdsData,
                          outData, argXData, argYData);
    }

    __aicore__ inline void Process()
    {
        const uint32_t endRow = startRow_ + localRowCount_;
        for (uint32_t row = startRow_; row < endRow; ++row) {
            const uint32_t begin = indptrGm_.GetValue(row);
            const uint32_t end = indptrGm_.GetValue(row + 1);
            for (uint32_t offset = 0; offset < N_; offset += tileElems_) {
                uint32_t count = N_ - offset;
                if (count > tileElems_) count = tileElems_;
                ProcessChunk(row, begin, end, offset, count);
            }
        }
    }

private:
    __aicore__ inline bool IsInvalidTiling(uint32_t ubBytes) const
    {
        if (ubBytes <= kCooUbReserved || N_ == 0) return true;
        const uint64_t limit = 0xffffffffULL;
        if (M_ == 0xffffffffU || K_ > limit / N_ || M_ > limit / N_) return true;
        return static_cast<uint64_t>(K_) * N_ > limit ||
               static_cast<uint64_t>(M_) * N_ > limit ||
               static_cast<uint64_t>(nnz_) > limit;
    }

    __aicore__ inline bool InitWorkRange()
    {
        const uint32_t block = AscendC::GetBlockIdx();
        const uint32_t blocks = AscendC::GetBlockNum();
        startRow_ = (blocks > 0)
            ? static_cast<uint32_t>(static_cast<uint64_t>(M_) * block / blocks) : 0;
        const uint32_t endRow = (blocks > 0)
            ? static_cast<uint32_t>(static_cast<uint64_t>(M_) * (block + 1) / blocks) : 0;
        if (endRow < startRow_ || endRow > M_) return false;
        localRowCount_ = endRow - startRow_;
        return true;
    }

    __aicore__ inline void InitGlobalBuffers(GM_ADDR lhsData, GM_ADDR rhsData,
                                             GM_ADDR indptrData,
                                             GM_ADDR indicesData,
                                             GM_ADDR edgeIdsData,
                                             GM_ADDR outData, GM_ADDR argXData,
                                             GM_ADDR argYData)
    {
        if (useLhs_) {
            lhsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DType*>(lhsData),
                                   static_cast<uint64_t>(K_) * N_);
        }
        if (useRhs_) {
            rhsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DType*>(rhsData),
                                   static_cast<uint64_t>(nnz_) * N_);
        }
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DType*>(outData),
                               static_cast<uint64_t>(M_) * N_);
        indptrGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(indptrData),
                                  static_cast<uint64_t>(M_) + 1);
        indicesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(indicesData),
                                   nnz_);
        if (hasEdgeIds_) {
            edgeIdsGm_.SetGlobalBuffer(
                reinterpret_cast<__gm__ uint32_t*>(edgeIdsData), nnz_);
        }
        if (argFlags_ & 1) {
            argXGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(argXData),
                                    static_cast<uint64_t>(M_) * N_);
        }
        if (argFlags_ & 2) {
            argYGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(argYData),
                                    static_cast<uint64_t>(M_) * N_);
        }
    }

    __aicore__ inline uint64_t PerElementBytes() const
    {
        uint64_t bytes = 4 * sizeof(DType)      // lhs queue (double buffered)
                       + 4 * sizeof(DType)      // rhs queue (double buffered)
                       + 2 * sizeof(DType)      // out queue (double buffered)
                       + sizeof(float)          // accumulator
                       + 2 * sizeof(int32_t)    // argX / argY
                       + sizeof(int32_t)        // duplicate lane
                       + sizeof(float)          // message staging
                       + 1;                     // compare mask
        if constexpr (sizeof(DType) == sizeof(half)) {
            bytes += 2 * sizeof(float);  // lhs/rhs float staging
        }
        return bytes;
    }

    __aicore__ inline bool InitLocalBuffers(uint32_t ubBytes, AscendC::TPipe* pipe)
    {
        const uint64_t budget = static_cast<uint64_t>(ubBytes) * 3 / 4;
        if (budget <= kCooUbReserved) return false;
        uint64_t tile = (budget - kCooUbReserved) / PerElementBytes();
        tile = tile / kCooCmpRepeat * kCooCmpRepeat;
        if (tile == 0) return false;
        const uint64_t widthRounded =
            (static_cast<uint64_t>(N_) + kCooCmpRepeat - 1) / kCooCmpRepeat *
            kCooCmpRepeat;
        if (tile > widthRounded) tile = widthRounded;
        tileElems_ = static_cast<uint32_t>(tile);
        tileBytes_ = CooAlignUp(
            static_cast<uint32_t>(tileElems_ * sizeof(DType)), kCooAlignBytes);
        tileF32Bytes_ = static_cast<uint32_t>(tileElems_ * sizeof(float));
        tileIntBytes_ = static_cast<uint32_t>(tileElems_ * sizeof(int32_t));
        maskBytes_ = CooAlignUp(tileElems_ / 8, kCooAlignBytes);

        pipe->InitBuffer(lhsQueue_, kCooBufferNum, tileBytes_);
        pipe->InitBuffer(rhsQueue_, kCooBufferNum, tileBytes_);
        pipe->InitBuffer(outQueue_, kCooBufferNum, tileBytes_);
        pipe->InitBuffer(accumBuf_, tileF32Bytes_);
        pipe->InitBuffer(msgF32Buf_, tileF32Bytes_);
        if (argFlags_ != 0) {
            pipe->InitBuffer(argXBuf_, tileIntBytes_);
            pipe->InitBuffer(argYBuf_, tileIntBytes_);
            pipe->InitBuffer(argDupBuf_, tileIntBytes_);
            pipe->InitBuffer(argMaskBuf_, maskBytes_);
        }
        if constexpr (sizeof(DType) == sizeof(half)) {
            pipe->InitBuffer(lhsF32Buf_, tileF32Bytes_);
            pipe->InitBuffer(rhsF32Buf_, tileF32Bytes_);
        }
        return true;
    }

    __aicore__ inline float InitValue() const
    {
        if (reduce_ == SPMM_COO_REDUCE_SUM) return 0.0f;
        if (reduce_ == SPMM_COO_REDUCE_MAX) return -__builtin_huge_valf();
        return __builtin_huge_valf();
    }

    __aicore__ inline void ProcessChunk(uint32_t row, uint32_t begin,
                                        uint32_t end, uint32_t offset,
                                        uint32_t count)
    {
        AscendC::LocalTensor<float> accum = accumBuf_.Get<float>();
        AscendC::LocalTensor<int32_t> argX;
        AscendC::LocalTensor<int32_t> argY;
        AscendC::Duplicate<float>(accum, InitValue(), count);
        if (argFlags_ != 0) {
            argX = argXBuf_.Get<int32_t>();
            argY = argYBuf_.Get<int32_t>();
            AscendC::Duplicate<int32_t>(argX, 0, count);
            AscendC::Duplicate<int32_t>(argY, 0, count);
        }

        for (uint32_t slot = begin; slot < end; ++slot) {
            const uint32_t srcId = indicesGm_.GetValue(slot);
            const uint32_t edgeId = hasEdgeIds_ ? edgeIdsGm_.GetValue(slot) : slot;
            AccumulateSlot(accum, srcId, edgeId, offset, count, argX, argY);
        }

        WriteRow(row, offset, count, accum, argX, argY);
    }

    __aicore__ inline AscendC::LocalTensor<DType> FetchOperand(
        AscendC::TQue<AscendC::TPosition::VECIN, kCooBufferNum>& queue,
        AscendC::GlobalTensor<DType>& gm, uint32_t id, uint32_t offset,
        uint32_t count, uint32_t alignedElems)
    {
        const AscendC::DataCopyExtParams copyParams = {
            1, count * static_cast<uint32_t>(sizeof(DType)), 0, 0, 0};
        const AscendC::DataCopyPadExtParams<DType> padParams = {
            true, 0, static_cast<uint8_t>(alignedElems - count), DType(0.0f)};
        AscendC::LocalTensor<DType> ub = queue.AllocTensor<DType>();
        AscendC::DataCopyPad<DType>(ub,
            gm[static_cast<uint64_t>(id) * N_ + offset], copyParams, padParams);
        queue.EnQue(ub);
        return queue.DeQue<DType>();
    }

    __aicore__ inline AscendC::LocalTensor<float> WidenOperand(
        AscendC::LocalTensor<DType>& raw,
        AscendC::TBuf<AscendC::TPosition::VECCALC>& staging, uint32_t count)
    {
        if constexpr (sizeof(DType) == sizeof(half)) {
            AscendC::LocalTensor<float> wide = staging.Get<float>();
            AscendC::Cast<float, DType>(wide, raw,
                                        AscendC::RoundMode::CAST_NONE, count);
            return wide;
        } else {
            return raw;
        }
    }

    __aicore__ inline void ReduceMessage(AscendC::LocalTensor<float>& accum,
                                         AscendC::LocalTensor<float>& msg,
                                         uint32_t srcId, uint32_t edgeId,
                                         uint32_t count,
                                         AscendC::LocalTensor<int32_t>& argX,
                                         AscendC::LocalTensor<int32_t>& argY)
    {
        if (reduce_ == SPMM_COO_REDUCE_SUM) {
            AscendC::Add<float>(accum, accum, msg, count);
        } else if (argFlags_ == 0) {
            if (reduce_ == SPMM_COO_REDUCE_MAX) {
                AscendC::Max<float>(accum, accum, msg, count);
            } else {
                AscendC::Min<float>(accum, accum, msg, count);
            }
        } else {
            UpdateExtremeWithArgs(accum, msg, srcId, edgeId, count, argX, argY);
        }
    }

    __aicore__ inline void AccumulateSlot(AscendC::LocalTensor<float>& accum,
                                          uint32_t srcId, uint32_t edgeId,
                                          uint32_t offset, uint32_t count,
                                          AscendC::LocalTensor<int32_t>& argX,
                                          AscendC::LocalTensor<int32_t>& argY)
    {
        const uint32_t alignedElems =
            CooAlignUp(count * sizeof(DType), kCooAlignBytes) / sizeof(DType);

        AscendC::LocalTensor<DType> lhsUb;
        AscendC::LocalTensor<float> lhsF;
        if (useLhs_) {
            lhsUb = FetchOperand(lhsQueue_, lhsGm_, srcId, offset, count,
                                 alignedElems);
            lhsF = WidenOperand(lhsUb, lhsF32Buf_, count);
        }
        AscendC::LocalTensor<DType> rhsUb;
        AscendC::LocalTensor<float> rhsF;
        if (useRhs_) {
            rhsUb = FetchOperand(rhsQueue_, rhsGm_, edgeId, offset, count,
                                 alignedElems);
            rhsF = WidenOperand(rhsUb, rhsF32Buf_, count);
        }

        AscendC::LocalTensor<float> msg;
        if (message_ == SPMM_COO_MSG_COPY_LHS) {
            msg = lhsF;
        } else if (message_ == SPMM_COO_MSG_COPY_RHS) {
            msg = rhsF;
        } else {
            msg = msgF32Buf_.Get<float>();
            ComputeMessage(msg, lhsF, rhsF, count);
        }

        ReduceMessage(accum, msg, srcId, edgeId, count, argX, argY);

        if (useLhs_) lhsQueue_.FreeTensor(lhsUb);
        if (useRhs_) rhsQueue_.FreeTensor(rhsUb);
    }

    __aicore__ inline void ComputeMessage(AscendC::LocalTensor<float>& msg,
                                          AscendC::LocalTensor<float>& lhs,
                                          AscendC::LocalTensor<float>& rhs,
                                          uint32_t count)
    {
        if (message_ == SPMM_COO_MSG_ADD) {
            AscendC::Add<float>(msg, lhs, rhs, count);
        } else if (message_ == SPMM_COO_MSG_SUB) {
            AscendC::Sub<float>(msg, lhs, rhs, count);
        } else if (message_ == SPMM_COO_MSG_MUL) {
            AscendC::Mul<float>(msg, lhs, rhs, count);
        } else {
            AscendC::Div<float>(msg, lhs, rhs, count);
        }
    }

    // Strict comparison, like the CPU reference: max keeps the first strict
    // winner (accum < value), min keeps the first minimum (accum > value).
    // int32 argument lanes are reinterpreted as float only for the 32-bit lane
    // select; values are never interpreted numerically.
    __aicore__ inline void UpdateExtremeWithArgs(
        AscendC::LocalTensor<float>& accum, AscendC::LocalTensor<float>& msg,
        uint32_t srcId, uint32_t edgeId, uint32_t count,
        AscendC::LocalTensor<int32_t>& argX,
        AscendC::LocalTensor<int32_t>& argY)
    {
        // Compare/Select process whole 64-element repeats; lanes past `count`
        // hold padding and never reach the output.
        const uint32_t cmpCount = CooAlignUp(count, kCooCmpRepeat);
        AscendC::LocalTensor<uint8_t> mask = argMaskBuf_.Get<uint8_t>();
        AscendC::LocalTensor<int32_t> dup = argDupBuf_.Get<int32_t>();
        if (reduce_ == SPMM_COO_REDUCE_MAX) {
            AscendC::Compare<float, uint8_t>(mask, accum, msg,
                                             AscendC::CMPMODE::LT, cmpCount);
        } else {
            AscendC::Compare<float, uint8_t>(mask, accum, msg,
                                             AscendC::CMPMODE::GT, cmpCount);
        }
        AscendC::Select<float, uint8_t>(accum, mask, msg, accum,
                                        AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
                                        cmpCount);
        if (argFlags_ & 1) {
            AscendC::Duplicate<int32_t>(dup, static_cast<int32_t>(srcId), cmpCount);
            AscendC::Select<float, uint8_t>(
                argX.ReinterpretCast<float>(), mask, dup.ReinterpretCast<float>(),
                argX.ReinterpretCast<float>(),
                AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, cmpCount);
        }
        if (argFlags_ & 2) {
            AscendC::Duplicate<int32_t>(dup, static_cast<int32_t>(edgeId), cmpCount);
            AscendC::Select<float, uint8_t>(
                argY.ReinterpretCast<float>(), mask, dup.ReinterpretCast<float>(),
                argY.ReinterpretCast<float>(),
                AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, cmpCount);
        }
    }

    __aicore__ inline void WriteRow(uint32_t row, uint32_t offset, uint32_t count,
                                    AscendC::LocalTensor<float>& accum,
                                    AscendC::LocalTensor<int32_t>& argX,
                                    AscendC::LocalTensor<int32_t>& argY)
    {
        const uint64_t base = static_cast<uint64_t>(row) * N_ + offset;
        const AscendC::DataCopyExtParams copyParams = {
            1, count * static_cast<uint32_t>(sizeof(DType)), 0, 0, 0};
        AscendC::LocalTensor<DType> outUb = outQueue_.AllocTensor<DType>();
        if constexpr (sizeof(DType) == sizeof(half)) {
            AscendC::Cast<DType, float>(outUb, accum,
                                        AscendC::RoundMode::CAST_ROUND, count);
        } else {
            AscendC::Adds<float>(outUb, accum, 0.0f, count);
        }
        outQueue_.EnQue(outUb);
        outUb = outQueue_.DeQue<DType>();
        AscendC::DataCopyPad<DType>(outGm_[base], outUb, copyParams);
        outQueue_.FreeTensor(outUb);

        if (argFlags_ != 0) {
            const AscendC::DataCopyExtParams argParams = {
                1, count * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
            if (argFlags_ & 1) {
                AscendC::DataCopyPad<int32_t>(argXGm_[base], argX, argParams);
            }
            if (argFlags_ & 2) {
                AscendC::DataCopyPad<int32_t>(argYGm_[base], argY, argParams);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

    uint32_t M_ = 0;
    uint32_t K_ = 0;
    uint32_t N_ = 0;
    uint32_t nnz_ = 0;
    uint32_t reduce_ = SPMM_COO_REDUCE_SUM;
    uint32_t message_ = SPMM_COO_MSG_COPY_LHS;
    uint32_t argFlags_ = 0;
    bool hasEdgeIds_ = false;
    bool useLhs_ = true;
    bool useRhs_ = false;
    uint32_t startRow_ = 0;
    uint32_t localRowCount_ = 0;
    uint32_t tileElems_ = 0;
    uint32_t tileBytes_ = 0;
    uint32_t tileF32Bytes_ = 0;
    uint32_t tileIntBytes_ = 0;
    uint32_t maskBytes_ = 0;

    AscendC::TQue<AscendC::TPosition::VECIN, kCooBufferNum> lhsQueue_;
    AscendC::TQue<AscendC::TPosition::VECIN, kCooBufferNum> rhsQueue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, kCooBufferNum> outQueue_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> accumBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> argXBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> argYBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> argDupBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> argMaskBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> lhsF32Buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> rhsF32Buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> msgF32Buf_;

    AscendC::GlobalTensor<DType> lhsGm_;
    AscendC::GlobalTensor<DType> rhsGm_;
    AscendC::GlobalTensor<DType> outGm_;
    AscendC::GlobalTensor<uint32_t> indptrGm_;
    AscendC::GlobalTensor<uint32_t> indicesGm_;
    AscendC::GlobalTensor<uint32_t> edgeIdsGm_;
    AscendC::GlobalTensor<int32_t> argXGm_;
    AscendC::GlobalTensor<int32_t> argYGm_;
};

}  // namespace opsgnn

extern "C" __global__ __aicore__ void spmm_coo(
    GM_ADDR lhsData, GM_ADDR rhsData, GM_ADDR indptrData, GM_ADDR indicesData,
    GM_ADDR edgeIdsData, GM_ADDR outData, GM_ADDR argXData, GM_ADDR argYData,
    GM_ADDR tilingData)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    const __gm__ SpmmCooTilingData* tiling =
        reinterpret_cast<const __gm__ SpmmCooTilingData*>(tilingData);
    if (tiling->dtype == SPMM_COO_DTYPE_FP32) {
        opsgnn::SpmmCooKernel<float> processor;
        processor.Init(lhsData, rhsData, indptrData, indicesData, edgeIdsData,
                       outData, argXData, argYData, tilingData, &pipe);
        processor.Process();
    } else {
        opsgnn::SpmmCooKernel<half> processor;
        processor.Init(lhsData, rhsData, indptrData, indicesData, edgeIdsData,
                       outData, argXData, argYData, tilingData, &pipe);
        processor.Process();
    }
}

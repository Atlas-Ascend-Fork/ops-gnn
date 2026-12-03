/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Ascend A2/A3 (arch22) heterogeneous CSR SpMM.
//
// Every block owns a contiguous range of the concatenated output rows. Because
// the rows are ordered by relation, a block walks the ``dst_ptr`` boundaries
// once and then keeps the current relation while it stays inside that window;
// the edge range of row ``i`` of relation ``r`` is
// ``indptr[dst_ptr[r] + r + i : dst_ptr[r] + r + i + 1]`` and edge ``e`` reads
// the local source id ``indices[rel_ptr[r] + e]``. Adding
// ``node_ptr[rel_src_type[r]]`` turns that id into the global source row, so no
// per-relation launch and no caller-side index shift are needed.
//
// The per-row accumulation follows the feature dtype: float16 rows are widened
// to float32, every message is rounded once to the kernel dtype, the reduction
// runs in float32 and the result is rounded back once. Messages and the
// reduction therefore match the float32 accumulation policy of the unified
// arch22 SpMM. Rows without edges write zero, or ``empty_value`` for min/max.
#pragma once

#include <cstdint>

#include "kernel_operator.h"

#include "../common/spmm_csr_hetero_common.h"

namespace opsgnn {

constexpr uint32_t HETERO_BUFFER_NUM = 2;
constexpr uint32_t HETERO_UB_RESERVED = 2048;
constexpr uint32_t HETERO_ALIGN_BYTES = 32;

template <typename DType, typename I>
class SpmmCsrHeteroKernel {
public:
    __aicore__ inline void Init(GM_ADDR lhsData, GM_ADDR rhsData, GM_ADDR outputData,
                                GM_ADDR indptrData, GM_ADDR indicesData,
                                GM_ADDR relPtrData, GM_ADDR dstPtrData,
                                GM_ADDR nodePtrData, GM_ADDR relSrcTypeData,
                                SpmmCsrHeteroTiling tiling, uint32_t ubBytes,
                                uint32_t lhsRows, uint32_t rhsRows, uint32_t indicesRows,
                                uint32_t nodeTypes, AscendC::TPipe* pipe)
    {
        M = static_cast<uint32_t>(tiling.rows);
        N = static_cast<uint32_t>(tiling.features);
        batchCount = 1;
        relations = static_cast<uint32_t>(tiling.relations);
        message = tiling.message;
        reduce = tiling.reduce;
        emptyValue = tiling.emptyValue;
        this->lhsRows = lhsRows;
        this->rhsRows = rhsRows;
        this->indicesRows = indicesRows;
        this->nodeTypes = nodeTypes;
        hasNan = 0;
        startRow = 0;
        localRowCount = 0;
        relationCursor = 0;
        relationStart = 0;
        relationEnd = 0;
        pointerBase = 0;
        edgeBase = 0;
        sourceBase = 0;
        if (IsInvalidTiling(ubBytes) || !InitWorkRange()) return;
        InitGlobalBuffers(lhsData, rhsData, outputData, indptrData, indicesData,
                          relPtrData, dstPtrData, nodePtrData, relSrcTypeData);
        InitLocalBuffers(ubBytes, pipe);
    }

    // The host sets the NaN flag only for a min/max reduction; sum and mean do
    // not need the scalar repair pass.
    __aicore__ inline void SetHasNan(uint32_t value)
    {
        hasNan = value;
    }

    __aicore__ inline void Process()
    {
        const uint32_t endRow = startRow + localRowCount;
        if (startRow >= endRow) return;
        // The rows are ordered by relation, so the per-relation metadata is read
        // once when the cursor crosses a ``dst_ptr`` boundary instead of once per
        // row. Only the two ``indptr`` entries stay per-row.
        relationCursor = 0;
        RefreshRelation();
        while (relationCursor + 1 < relations && startRow >= relationEnd) {
            ++relationCursor;
            RefreshRelation();
        }
        for (uint32_t row = startRow; row < endRow; ++row) {
            while (row >= relationEnd) {
                ++relationCursor;
                RefreshRelation();
            }
            const uint32_t localRow = row - relationStart;
            const uint32_t begin =
                static_cast<uint32_t>(indptrGm.GetValue(pointerBase + localRow));
            const uint32_t end =
                static_cast<uint32_t>(indptrGm.GetValue(pointerBase + localRow + 1));
            for (uint32_t batch = 0; batch < batchCount; ++batch) {
                ProcessRow(row, edgeBase, begin, end, sourceBase, batch);
            }
        }
    }

private:
    // Read the metadata of ``relationCursor`` into the cached scalars.
    __aicore__ inline void RefreshRelation()
    {
        relationStart = static_cast<uint32_t>(dstPtrGm.GetValue(relationCursor));
        relationEnd = static_cast<uint32_t>(dstPtrGm.GetValue(relationCursor + 1));
        pointerBase = relationStart + relationCursor;
        edgeBase = static_cast<uint32_t>(relPtrGm.GetValue(relationCursor));
        sourceBase = static_cast<uint32_t>(
            nodePtrGm.GetValue(relSrcTypeGm.GetValue(relationCursor)));
    }

    __aicore__ inline bool IsBinary() const
    {
        return message != HETERO_MSG_COPY_LHS && message != HETERO_MSG_COPY_RHS;
    }

    __aicore__ inline bool IsInvalidTiling(uint32_t ubBytes) const
    {
        if (ubBytes <= HETERO_UB_RESERVED || N == 0 || relations == 0) {
            return true;
        }
        const uint32_t maxAlignedN =
            (0xffffffffU - (HETERO_ALIGN_BYTES - 1)) / sizeof(DType);
        return N > maxAlignedN || batchCount > 0xffffffffU / N ||
               M > 0xffffffffU / N || M == 0xffffffffU;
    }

    __aicore__ inline bool InitWorkRange()
    {
        const uint32_t blockIdx = AscendC::GetBlockIdx();
        const uint32_t blockNum = AscendC::GetBlockNum();
        startRow = (blockNum > 0)
            ? static_cast<uint32_t>(static_cast<uint64_t>(M) * blockIdx / blockNum) : 0;
        const uint32_t endRow = (blockNum > 0)
            ? static_cast<uint32_t>(static_cast<uint64_t>(M) * (blockIdx + 1) / blockNum) : 0;
        if (endRow < startRow || endRow > M) return false;
        localRowCount = endRow - startRow;
        return true;
    }

    __aicore__ inline void InitGlobalBuffers(GM_ADDR lhsData, GM_ADDR rhsData,
                                             GM_ADDR outputData, GM_ADDR indptrData,
                                             GM_ADDR indicesData, GM_ADDR relPtrData,
                                             GM_ADDR dstPtrData, GM_ADDR nodePtrData,
                                             GM_ADDR relSrcTypeData)
    {
        featureGm.SetGlobalBuffer((__gm__ DType*)lhsData, lhsRows * batchCount * N);
        outputGm.SetGlobalBuffer((__gm__ DType*)outputData, M * batchCount * N);
        indptrGm.SetGlobalBuffer((__gm__ I*)indptrData, M + relations);
        indicesGm.SetGlobalBuffer((__gm__ I*)indicesData, indicesRows);
        relPtrGm.SetGlobalBuffer((__gm__ I*)relPtrData, relations + 1);
        dstPtrGm.SetGlobalBuffer((__gm__ I*)dstPtrData, relations + 1);
        nodePtrGm.SetGlobalBuffer((__gm__ I*)nodePtrData, nodeTypes + 1);
        relSrcTypeGm.SetGlobalBuffer((__gm__ I*)relSrcTypeData, relations);
        if (IsBinary()) {
            edgeGm.SetGlobalBuffer((__gm__ DType*)rhsData, rhsRows * batchCount * N);
        }
    }

    __aicore__ inline void InitLocalBuffers(uint32_t ubBytes, AscendC::TPipe* pipe)
    {
        rowBytes = N * sizeof(DType);
        rowAlignedBytes = (rowBytes + HETERO_ALIGN_BYTES - 1) /
                          HETERO_ALIGN_BYTES * HETERO_ALIGN_BYTES;
        rowAlignedElems = rowAlignedBytes / sizeof(DType);
        rightPadding = static_cast<uint8_t>(rowAlignedElems - N);
        // Local buffers: the accumulator queue holds HETERO_BUFFER_NUM rows; the
        // per-edge queues hold HETERO_BUFFER_NUM rows for every operand.
        uint64_t fixedBytes = static_cast<uint64_t>(HETERO_BUFFER_NUM) * rowAlignedBytes;
        const uint64_t perEdgeBytes =
            static_cast<uint64_t>(HETERO_BUFFER_NUM) * rowAlignedBytes *
            (IsBinary() ? 2ULL : 1ULL);
        if constexpr (sizeof(DType) == sizeof(uint16_t)) {
            f32RowBytes = rowAlignedElems * sizeof(float);
            fixedBytes += 3ULL * f32RowBytes;
        }
        if (reduce == HETERO_REDUCE_MEAN) {
            divisorBytes = rowAlignedElems * sizeof(float);
            fixedBytes += divisorBytes;
        }
        const uint64_t available = ubBytes - HETERO_UB_RESERVED;
        if (fixedBytes + perEdgeBytes > available) {
            localRowCount = 0;
            return;
        }
        chunkSize = static_cast<uint32_t>((available - fixedBytes) / perEdgeBytes);
        if (chunkSize == 0) {
            chunkSize = 1;
        }
        pipe->InitBuffer(accumQueue, HETERO_BUFFER_NUM, rowAlignedBytes);
        pipe->InitBuffer(lhsQueue, HETERO_BUFFER_NUM, chunkSize * rowAlignedBytes);
        if (IsBinary()) {
            pipe->InitBuffer(rhsQueue, HETERO_BUFFER_NUM, chunkSize * rowAlignedBytes);
        }
        if constexpr (sizeof(DType) == sizeof(uint16_t)) {
            pipe->InitBuffer(accumF32Buffer, f32RowBytes);
            pipe->InitBuffer(lhsF32Buffer, f32RowBytes);
            if (IsBinary()) {
                pipe->InitBuffer(rhsF32Buffer, f32RowBytes);
            }
        }
        if (reduce == HETERO_REDUCE_MEAN) {
            pipe->InitBuffer(divisorBuffer, divisorBytes);
        }
    }

    __aicore__ inline DType EmptyRowValue() const
    {
        return (reduce == HETERO_REDUCE_MIN || reduce == HETERO_REDUCE_MAX)
                   ? static_cast<DType>(emptyValue) : static_cast<DType>(0.0F);
    }

    __aicore__ inline DType InitialValue() const
    {
        if (reduce == HETERO_REDUCE_MAX) return static_cast<DType>(-__builtin_huge_valf());
        if (reduce == HETERO_REDUCE_MIN) return static_cast<DType>(__builtin_huge_valf());
        return static_cast<DType>(0.0F);
    }

    __aicore__ inline void ProcessRow(uint32_t row, uint32_t edgeBase, uint32_t begin,
                                      uint32_t end, uint32_t sourceBase, uint32_t batch)
    {
        AscendC::LocalTensor<DType> accumulator = accumQueue.AllocTensor<DType>();
        if (end == begin) {
            AscendC::Duplicate<DType>(accumulator, EmptyRowValue(), rowAlignedElems);
        } else if constexpr (sizeof(DType) == sizeof(uint16_t)) {
            ProcessFp16(accumulator, edgeBase, begin, end, sourceBase, batch);
        } else {
            ProcessFp32(accumulator, edgeBase, begin, end, sourceBase, batch);
        }
        RepairNan(accumulator, edgeBase, begin, end, sourceBase, batch);
        accumQueue.EnQue(accumulator);
        CopyOut(row, batch);
    }

    __aicore__ inline void ProcessFp16(AscendC::LocalTensor<DType>& accumulator,
                                       uint32_t edgeBase, uint32_t begin, uint32_t end,
                                       uint32_t sourceBase, uint32_t batch)
    {
        AscendC::LocalTensor<float> accumF32 = accumF32Buffer.Get<float>();
        AscendC::Duplicate<float>(accumF32, static_cast<float>(InitialValue()),
                                  rowAlignedElems);
        for (uint32_t edge = begin; edge < end; edge += chunkSize) {
            const uint32_t count = chunkSize < end - edge ? chunkSize : end - edge;
            CopyIn(edgeBase, edge, count, sourceBase, batch);
            AscendC::LocalTensor<DType> lhs = lhsQueue.DeQue<DType>();
            AscendC::LocalTensor<DType> rhs;
            if (IsBinary()) rhs = rhsQueue.DeQue<DType>();
            AscendC::LocalTensor<float> lhsF32 = lhsF32Buffer.Get<float>();
            for (uint32_t i = 0; i < count; ++i) {
                AscendC::Cast<float, DType>(lhsF32, lhs[i * rowAlignedElems],
                                            AscendC::RoundMode::CAST_NONE, rowAlignedElems);
                if (IsBinary()) {
                    AscendC::LocalTensor<float> rhsF32 = rhsF32Buffer.Get<float>();
                    AscendC::Cast<float, DType>(rhsF32, rhs[i * rowAlignedElems],
                                                AscendC::RoundMode::CAST_NONE,
                                                rowAlignedElems);
                    ApplyBinary(lhsF32, rhsF32, rowAlignedElems);
                }
                ReduceF32(accumF32, lhsF32, rowAlignedElems);
            }
            lhsQueue.FreeTensor(lhs);
            if (IsBinary()) rhsQueue.FreeTensor(rhs);
        }
        if (reduce == HETERO_REDUCE_MEAN) {
            DivideByDegree(accumF32, end - begin, rowAlignedElems);
        }
        AscendC::Cast<DType, float>(accumulator, accumF32,
                                    AscendC::RoundMode::CAST_ROUND, rowAlignedElems);
    }

    __aicore__ inline void ProcessFp32(AscendC::LocalTensor<DType>& accumulator,
                                       uint32_t edgeBase, uint32_t begin, uint32_t end,
                                       uint32_t sourceBase, uint32_t batch)
    {
        AscendC::Duplicate<DType>(accumulator, InitialValue(), rowAlignedElems);
        for (uint32_t edge = begin; edge < end; edge += chunkSize) {
            const uint32_t count = chunkSize < end - edge ? chunkSize : end - edge;
            CopyIn(edgeBase, edge, count, sourceBase, batch);
            AscendC::LocalTensor<DType> lhs = lhsQueue.DeQue<DType>();
            if (IsBinary()) {
                AscendC::LocalTensor<DType> rhs = rhsQueue.DeQue<DType>();
                for (uint32_t i = 0; i < count; ++i) {
                    ApplyBinary(lhs[i * rowAlignedElems], rhs[i * rowAlignedElems],
                                rowAlignedElems);
                }
                rhsQueue.FreeTensor(rhs);
            }
            for (uint32_t i = 0; i < count; ++i) {
                ReduceDType(accumulator, lhs[i * rowAlignedElems], rowAlignedElems);
            }
            lhsQueue.FreeTensor(lhs);
        }
        if (reduce == HETERO_REDUCE_MEAN) {
            DivideByDegree(accumulator, end - begin, rowAlignedElems);
        }
    }

    __aicore__ inline void CopyIn(uint32_t edgeBase, uint32_t edgeBegin, uint32_t count,
                                  uint32_t sourceBase, uint32_t batch)
    {
        AscendC::LocalTensor<DType> lhs = lhsQueue.AllocTensor<DType>();
        AscendC::LocalTensor<DType> rhs;
        if (IsBinary()) rhs = rhsQueue.AllocTensor<DType>();
        AscendC::DataCopyExtParams copy = {1, rowBytes, 0, 0, 0};
        AscendC::DataCopyPadExtParams<DType> pad = {true, 0, rightPadding,
                                                    static_cast<DType>(0.0F)};
        if (message == HETERO_MSG_COPY_RHS) {
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t globalEdge = edgeBase + edgeBegin + i;
                AscendC::DataCopyPad<DType>(
                    lhs[i * rowAlignedElems],
                    featureGm[(globalEdge * batchCount + batch) * N], copy, pad);
            }
        } else {
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t globalEdge = edgeBase + edgeBegin + i;
                const uint32_t source =
                    sourceBase + static_cast<uint32_t>(indicesGm.GetValue(globalEdge));
                AscendC::DataCopyPad<DType>(
                    lhs[i * rowAlignedElems],
                    featureGm[(source * batchCount + batch) * N], copy, pad);
                if (IsBinary()) {
                    AscendC::DataCopyPad<DType>(
                        rhs[i * rowAlignedElems],
                        edgeGm[(globalEdge * batchCount + batch) * N], copy, pad);
                }
            }
        }
        lhsQueue.EnQue(lhs);
        if (IsBinary()) rhsQueue.EnQue(rhs);
    }

    template <typename E>
    __aicore__ inline void ApplyBinary(AscendC::LocalTensor<E> destination,
                                      const AscendC::LocalTensor<E>& rhs,
                                      uint32_t count)
    {
        if (message == HETERO_MSG_ADD) {
            AscendC::Add<E>(destination, destination, rhs, count);
        } else if (message == HETERO_MSG_SUB) {
            AscendC::Sub<E>(destination, destination, rhs, count);
        } else if (message == HETERO_MSG_MUL) {
            AscendC::Mul<E>(destination, destination, rhs, count);
        } else {
            AscendC::Div<E>(destination, destination, rhs, count);
        }
    }

    // AICore forbids a direct unsigned-integer to float cast, so the degree is
    // split into its high bit and the signed remainder.
    __aicore__ inline float DegreeFloat(uint32_t degree) const
    {
        return static_cast<float>(static_cast<int32_t>(degree & 0x7fffffffU)) +
               ((degree & 0x80000000U) ? 2147483648.0F : 0.0F);
    }

    __aicore__ inline void DivideByDegree(AscendC::LocalTensor<float>& accumulator,
                                          uint32_t degree, uint32_t count)
    {
        AscendC::LocalTensor<float> divisor = divisorBuffer.Get<float>();
        AscendC::Duplicate<float>(divisor, DegreeFloat(degree), count);
        AscendC::Div<float>(accumulator, accumulator, divisor, count);
    }

    __aicore__ inline void ReduceF32(AscendC::LocalTensor<float>& accumulator,
                                     const AscendC::LocalTensor<float>& value, uint32_t count)
    {
        if (reduce == HETERO_REDUCE_MAX) {
            AscendC::Max(accumulator, accumulator, value, count);
        } else if (reduce == HETERO_REDUCE_MIN) {
            AscendC::Min(accumulator, accumulator, value, count);
        } else {
            AscendC::Add(accumulator, accumulator, value, count);
        }
    }

    __aicore__ inline void ReduceDType(AscendC::LocalTensor<DType>& accumulator,
                                       const AscendC::LocalTensor<DType>& value, uint32_t count)
    {
        if (reduce == HETERO_REDUCE_MAX) {
            AscendC::Max(accumulator, accumulator, value, count);
        } else if (reduce == HETERO_REDUCE_MIN) {
            AscendC::Min(accumulator, accumulator, value, count);
        } else {
            AscendC::Add(accumulator, accumulator, value, count);
        }
    }

    __aicore__ inline DType MessageAt(uint32_t edge, uint32_t edgeBase,
                                      uint32_t sourceBase, uint32_t batch,
                                      uint32_t feature)
    {
        const uint32_t globalEdge = edgeBase + edge;
        uint32_t source;
        if (message == HETERO_MSG_COPY_RHS) {
            source = globalEdge;
        } else {
            source = sourceBase + static_cast<uint32_t>(indicesGm.GetValue(globalEdge));
        }
        const float left = static_cast<float>(
            featureGm.GetValue((source * batchCount + batch) * N + feature));
        if (!IsBinary()) return static_cast<DType>(left);
        const float right = static_cast<float>(
            edgeGm.GetValue((globalEdge * batchCount + batch) * N + feature));
        if (message == HETERO_MSG_ADD) return static_cast<DType>(left + right);
        if (message == HETERO_MSG_SUB) return static_cast<DType>(left - right);
        if (message == HETERO_MSG_MUL) return static_cast<DType>(left * right);
        return static_cast<DType>(left / right);
    }

    // Vector max/min do not propagate NaN, so a row that contains one is
    // repaired element by element after the vector reduction.
    __aicore__ inline void RepairNan(AscendC::LocalTensor<DType>& accumulator,
                                     uint32_t edgeBase, uint32_t begin, uint32_t end,
                                     uint32_t sourceBase, uint32_t batch)
    {
        if (!hasNan || begin == end) return;
        if (reduce != HETERO_REDUCE_MAX && reduce != HETERO_REDUCE_MIN) return;
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t edge = begin; edge < end; ++edge) {
            for (uint32_t feature = 0; feature < N; ++feature) {
                const DType value = MessageAt(edge, edgeBase, sourceBase, batch, feature);
                if (static_cast<float>(value) != static_cast<float>(value)) {
                    accumulator.SetValue(feature, value);
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void CopyOut(uint32_t row, uint32_t batch)
    {
        AscendC::LocalTensor<DType> accumulator = accumQueue.DeQue<DType>();
        AscendC::DataCopyExtParams copy = {1, rowBytes, 0, 0, 0};
        AscendC::DataCopyPad<DType>(outputGm[(row * batchCount + batch) * N],
                                    accumulator, copy);
        accumQueue.FreeTensor(accumulator);
    }

    uint32_t M, N, batchCount, relations, message, reduce, hasNan;
    uint32_t lhsRows, rhsRows, nodeTypes, indicesRows;
    uint32_t startRow, localRowCount, relationCursor;
    uint32_t relationStart, relationEnd, pointerBase, edgeBase, sourceBase;
    uint32_t rowBytes, rowAlignedBytes, rowAlignedElems, chunkSize;
    uint8_t rightPadding;
    uint32_t f32RowBytes, divisorBytes;
    float emptyValue;
    AscendC::TQue<AscendC::TPosition::VECOUT, HETERO_BUFFER_NUM> accumQueue;
    AscendC::TQue<AscendC::TPosition::VECIN, HETERO_BUFFER_NUM> lhsQueue;
    AscendC::TQue<AscendC::TPosition::VECIN, HETERO_BUFFER_NUM> rhsQueue;
    AscendC::TBuf<AscendC::TPosition::VECCALC> accumF32Buffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> lhsF32Buffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> rhsF32Buffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> divisorBuffer;
    AscendC::GlobalTensor<DType> featureGm, edgeGm, outputGm;
    AscendC::GlobalTensor<I> indptrGm, indicesGm, relPtrGm, dstPtrGm, nodePtrGm, relSrcTypeGm;
};

}  // namespace opsgnn

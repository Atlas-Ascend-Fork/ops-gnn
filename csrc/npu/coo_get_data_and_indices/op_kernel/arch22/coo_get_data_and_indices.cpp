/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Ported from DGL AscendC src/array/ascend/coo_get_data_and_indices_kernel.cpp.
// Return every (row, col, data) COO entry matching a queried pair. The output
// length is data dependent, so this uses the two-pass count + scatter pattern.
// int32 predicates are vectorized with CompareScalar + Select + ReduceSum; A2/A3
// has no int64 vector arithmetic, so int64 ids are viewed as 2 x int32 lanes,
// split with byte-offset Gather, compared per half and AND-ed.

#include "coo_get_data_and_indices/op_kernel/arch22/coo_get_data_and_indices.h"

#include <cstdint>
#include <type_traits>

#include "common/aiv_launch_utils.h"
#include "kernel_operator.h"

#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 220
#error "arch22/coo_get_data_and_indices.cpp must be compiled for dav-2201 (A2/A3)"
#endif

namespace {

using namespace AscendC;

constexpr uint32_t kTileInt32 = 4096;   // one int32 COO chunk
constexpr uint32_t kTileInt64 = 1024;   // one int64 COO chunk
constexpr uint32_t kLanesInt64 = kTileInt64 * 2;
constexpr uint32_t kStageElems = 1024;
constexpr uint64_t kComparisonsPerCore = 262144;
constexpr uint32_t kMaxBlocks = 0xffffffffU;

__aicore__ inline void QueryRange(uint32_t numQueries, uint32_t blockNum, uint32_t blockIdx, uint32_t& begin,
                                  uint32_t& end)
{
    const uint32_t blocks = (blockNum == 0U) ? 1U : blockNum;
    const uint32_t chunk = (numQueries + blocks - 1) / blocks;
    begin = blockIdx * chunk;
    end = (begin + chunk > numQueries) ? numQueries : begin + chunk;
}

// Vectorized int64 match for one full COO tile: the two int64 arrays are loaded
// as 2 x int32 lanes (lane 2i = lo_i, lane 2i+1 = hi_i), de-interleaved with
// Gather into contiguous lo/hi tiles, compared per half and AND-ed through the
// float Select/Mul pipeline. On return frlo[k] is 1.0 iff COO entry j0+k
// matches (rowId, colId). Requires a following V->S sync before scalar reads.
__aicore__ inline void MatchTileInt64(GlobalTensor<int32_t>& cooRowLane, GlobalTensor<int32_t>& cooColLane,
                                      TQue<TPosition::VECIN, 2>& rowQ, TQue<TPosition::VECIN, 2>& colQ,
                                      const LocalTensor<uint32_t>& evenOff, const LocalTensor<uint32_t>& oddOff,
                                      const LocalTensor<int32_t>& gatherLo, const LocalTensor<int32_t>& gatherHi,
                                      const LocalTensor<uint8_t>& maskRlo, const LocalTensor<uint8_t>& maskRhi,
                                      const LocalTensor<uint8_t>& maskClo, const LocalTensor<uint8_t>& maskChi,
                                      const LocalTensor<float>& frlo, const LocalTensor<float>& frhi,
                                      const LocalTensor<float>& fclo, const LocalTensor<float>& fchi,
                                      const LocalTensor<float>& fone, const LocalTensor<float>& fzero, uint32_t j0,
                                      int32_t rowLo, int32_t rowHi, int32_t colLo, int32_t colHi)
{
    constexpr uint32_t kTile = kTileInt64;
    DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
    DataCopyExtParams cp{1, static_cast<uint32_t>(kLanesInt64 * sizeof(int32_t)), 0, 0, 0};

    LocalTensor<int32_t> rb = rowQ.AllocTensor<int32_t>();
    DataCopyPad(rb, cooRowLane[static_cast<uint64_t>(j0) * 2], cp, pad);
    rowQ.EnQue(rb);
    rb = rowQ.DeQue<int32_t>();
    LocalTensor<int32_t> cb = colQ.AllocTensor<int32_t>();
    DataCopyPad(cb, cooColLane[static_cast<uint64_t>(j0) * 2], cp, pad);
    colQ.EnQue(cb);
    cb = colQ.DeQue<int32_t>();

    AscendC::Gather(gatherLo, rb, evenOff, static_cast<uint32_t>(0), kTile);
    AscendC::Gather(gatherHi, rb, oddOff, static_cast<uint32_t>(0), kTile);
    AscendC::CompareScalar<int32_t, uint8_t>(maskRlo, gatherLo, rowLo, CMPMODE::EQ, kTile);
    AscendC::CompareScalar<int32_t, uint8_t>(maskRhi, gatherHi, rowHi, CMPMODE::EQ, kTile);
    AscendC::Select<float, uint8_t>(frlo, maskRlo, fone, fzero, SELMODE::VSEL_TENSOR_TENSOR_MODE, kTile);
    AscendC::Select<float, uint8_t>(frhi, maskRhi, fone, fzero, SELMODE::VSEL_TENSOR_TENSOR_MODE, kTile);
    AscendC::Mul<float>(frlo, frlo, frhi, kTile);

    AscendC::Gather(gatherLo, cb, evenOff, static_cast<uint32_t>(0), kTile);
    AscendC::Gather(gatherHi, cb, oddOff, static_cast<uint32_t>(0), kTile);
    AscendC::CompareScalar<int32_t, uint8_t>(maskClo, gatherLo, colLo, CMPMODE::EQ, kTile);
    AscendC::CompareScalar<int32_t, uint8_t>(maskChi, gatherHi, colHi, CMPMODE::EQ, kTile);
    AscendC::Select<float, uint8_t>(fclo, maskClo, fone, fzero, SELMODE::VSEL_TENSOR_TENSOR_MODE, kTile);
    AscendC::Select<float, uint8_t>(fchi, maskChi, fone, fzero, SELMODE::VSEL_TENSOR_TENSOR_MODE, kTile);
    AscendC::Mul<float>(fclo, fclo, fchi, kTile);
    AscendC::Mul<float>(frlo, frlo, fclo, kTile);

    rowQ.FreeTensor(rb);
    colQ.FreeTensor(cb);
}

// Build the byte-offset tables used by Gather to split interleaved int32 lanes
// back into even (lo) and odd (hi) tiles: [0,8,16,...] and [4,12,20,...].
__aicore__ inline void BuildSplitOffsets(const LocalTensor<int32_t>& evenInt, const LocalTensor<int32_t>& oddInt)
{
    constexpr uint32_t kTile = kTileInt64;
    CreateVecIndex(evenInt, 0, kTile);
    AscendC::Muls(evenInt, evenInt, static_cast<int32_t>(2 * sizeof(int32_t)), kTile);
    AscendC::Adds(oddInt, evenInt, static_cast<int32_t>(sizeof(int32_t)), kTile);
}

// Matches are staged in UB and written with DataCopyPad. Adjacent blocks own
// adjacent output ranges, so their boundary usually falls inside a 64-byte GM
// cache line; concurrent scalar GM stores from two AIVs into one line can drop
// writes. The MTE3 copy engine performs byte-granular, coherent writes instead.
template <typename IdT>
class OutputStage {
public:
    __aicore__ inline void Init(TPipe* pipe, __gm__ IdT* outRows, __gm__ IdT* outCols, __gm__ IdT* outData,
                                int64_t total, uint32_t start)
    {
        outRows_.SetGlobalBuffer(outRows, total);
        outCols_.SetGlobalBuffer(outCols, total);
        outData_.SetGlobalBuffer(outData, total);
        written_ = start;
        pipe->InitBuffer(rowsBuf_, kStageElems * sizeof(IdT));
        pipe->InitBuffer(colsBuf_, kStageElems * sizeof(IdT));
        pipe->InitBuffer(dataBuf_, kStageElems * sizeof(IdT));
        rows_ = rowsBuf_.Get<IdT>();
        cols_ = colsBuf_.Get<IdT>();
        data_ = dataBuf_.Get<IdT>();
    }

    __aicore__ inline void Append(IdT row, IdT col, IdT value)
    {
        rows_.SetValue(staged_, row);
        cols_.SetValue(staged_, col);
        data_.SetValue(staged_, value);
        if (++staged_ == kStageElems) {
            Flush();
        }
    }

    __aicore__ inline void Finish()
    {
        Flush();
    }

private:
    __aicore__ inline void Flush()
    {
        if (staged_ == 0) {
            return;
        }
        // Scalar stores fill the UB stage, so order them before the outbound copy.
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        const DataCopyExtParams cp{1, static_cast<uint32_t>(staged_ * sizeof(IdT)), 0, 0, 0};
        DataCopyPad(outRows_[written_], rows_, cp);
        DataCopyPad(outCols_[written_], cols_, cp);
        DataCopyPad(outData_[written_], data_, cp);
        // The next stage reuses the buffers, so wait for the copy to finish.
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        written_ += staged_;
        staged_ = 0;
    }

    GlobalTensor<IdT> outRows_;
    GlobalTensor<IdT> outCols_;
    GlobalTensor<IdT> outData_;
    TBuf<TPosition::VECCALC> rowsBuf_;
    TBuf<TPosition::VECCALC> colsBuf_;
    TBuf<TPosition::VECCALC> dataBuf_;
    LocalTensor<IdT> rows_;
    LocalTensor<IdT> cols_;
    LocalTensor<IdT> data_;
    uint64_t written_ = 0;
    uint32_t staged_ = 0;
};

// int32 predicate pipeline over one full COO tile.
class Int32Scanner {
public:
    static constexpr uint32_t kTile = kTileInt32;
    __aicore__ inline void Init(TPipe* pipe, __gm__ const int32_t* row, __gm__ const int32_t* col, uint32_t nnz)
    {
        rowGm_.SetGlobalBuffer(const_cast<__gm__ int32_t*>(row), nnz);
        colGm_.SetGlobalBuffer(const_cast<__gm__ int32_t*>(col), nnz);
        pipe->InitBuffer(rowQ_, 2, kTileInt32 * sizeof(int32_t));
        pipe->InitBuffer(colQ_, 2, kTileInt32 * sizeof(int32_t));
        pipe->InitBuffer(mask1Buf_, kTileInt32 * sizeof(uint8_t));
        pipe->InitBuffer(mask2Buf_, kTileInt32 * sizeof(uint8_t));
        pipe->InitBuffer(foneBuf_, kTileInt32 * sizeof(float));
        pipe->InitBuffer(fzeroBuf_, kTileInt32 * sizeof(float));
        pipe->InitBuffer(f1Buf_, kTileInt32 * sizeof(float));
        pipe->InitBuffer(f2Buf_, kTileInt32 * sizeof(float));
        pipe->InitBuffer(dstBuf_, 32);
        pipe->InitBuffer(tmpBuf_, 32 * 1024);
        fone_ = foneBuf_.Get<float>();
        fzero_ = fzeroBuf_.Get<float>();
        f1_ = f1Buf_.Get<float>();
        f2_ = f2Buf_.Get<float>();
        dst_ = dstBuf_.Get<float>();
        tmp_ = tmpBuf_.Get<float>();
        mask1_ = mask1Buf_.Get<uint8_t>();
        mask2_ = mask2Buf_.Get<uint8_t>();
        AscendC::Duplicate<float>(fone_, 1.0f, kTileInt32);
        AscendC::Duplicate<float>(fzero_, 0.0f, kTileInt32);
        evtVToS_ = pipe->AllocEventID<HardEvent::V_S>();
    }

    __aicore__ inline uint32_t CountTile(uint32_t j0, int32_t rowId, int32_t colId)
    {
        ComputeFlags(j0, rowId, colId);
        AscendC::ReduceSum<float>(dst_, f1_, tmp_, static_cast<int32_t>(kTileInt32));
        // dst_ lives in a TBuf, so TQue does not order the reduce against the
        // scalar read below; an explicit V->S event is required.
        AscendC::SetFlag<AscendC::HardEvent::V_S>(evtVToS_);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(evtVToS_);
        return static_cast<uint32_t>(static_cast<int32_t>(dst_.GetValue(0)));
    }

    __aicore__ inline void ScatterTile(OutputStage<int32_t>& stage, GlobalTensor<int32_t>& dataGm, int32_t hasData,
                                       uint32_t j0, int32_t rowId, int32_t colId)
    {
        ComputeFlags(j0, rowId, colId);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t k = 0; k < kTileInt32; ++k) {
            if (f1_.GetValue(k) != 0.0f) {
                stage.Append(rowId, colId, hasData != 0 ? dataGm.GetValue(j0 + k) : static_cast<int32_t>(j0 + k));
            }
        }
    }

    __aicore__ inline bool MatchAt(uint32_t j, int32_t rowId, int32_t colId) const
    {
        return rowGm_.GetValue(j) == rowId && colGm_.GetValue(j) == colId;
    }

private:
    __aicore__ inline void ComputeFlags(uint32_t j0, int32_t rowId, int32_t colId)
    {
        constexpr uint32_t kTile = kTileInt32;
        DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
        const DataCopyExtParams cp{1, static_cast<uint32_t>(kTile * sizeof(int32_t)), 0, 0, 0};
        LocalTensor<int32_t> rb = rowQ_.AllocTensor<int32_t>();
        DataCopyPad(rb, rowGm_[j0], cp, pad);
        rowQ_.EnQue(rb);
        rb = rowQ_.DeQue<int32_t>();
        LocalTensor<int32_t> cb = colQ_.AllocTensor<int32_t>();
        DataCopyPad(cb, colGm_[j0], cp, pad);
        colQ_.EnQue(cb);
        cb = colQ_.DeQue<int32_t>();
        AscendC::CompareScalar<int32_t, uint8_t>(mask1_, rb, rowId, CMPMODE::EQ, kTile);
        AscendC::CompareScalar<int32_t, uint8_t>(mask2_, cb, colId, CMPMODE::EQ, kTile);
        // vsel: mask bit set -> src0, cleared -> src1.
        AscendC::Select<float, uint8_t>(f1_, mask1_, fone_, fzero_, SELMODE::VSEL_TENSOR_TENSOR_MODE, kTile);
        AscendC::Select<float, uint8_t>(f2_, mask2_, fone_, fzero_, SELMODE::VSEL_TENSOR_TENSOR_MODE, kTile);
        AscendC::Mul<float>(f1_, f1_, f2_, kTile);
        rowQ_.FreeTensor(rb);
        colQ_.FreeTensor(cb);
    }

    GlobalTensor<int32_t> rowGm_;
    GlobalTensor<int32_t> colGm_;
    TQue<TPosition::VECIN, 2> rowQ_;
    TQue<TPosition::VECIN, 2> colQ_;
    TBuf<TPosition::VECCALC> mask1Buf_;
    TBuf<TPosition::VECCALC> mask2Buf_;
    TBuf<TPosition::VECCALC> foneBuf_;
    TBuf<TPosition::VECCALC> fzeroBuf_;
    TBuf<TPosition::VECCALC> f1Buf_;
    TBuf<TPosition::VECCALC> f2Buf_;
    TBuf<TPosition::VECCALC> dstBuf_;
    TBuf<TPosition::VECCALC> tmpBuf_;
    LocalTensor<uint8_t> mask1_;
    LocalTensor<uint8_t> mask2_;
    LocalTensor<float> fone_;
    LocalTensor<float> fzero_;
    LocalTensor<float> f1_;
    LocalTensor<float> f2_;
    LocalTensor<float> dst_;
    LocalTensor<float> tmp_;
    int32_t evtVToS_ = 0;
};

// int64 works on 2 x int32 lanes; see MatchTileInt64.
class Int64Scanner {
public:
    static constexpr uint32_t kTile = kTileInt64;
    __aicore__ inline void Init(TPipe* pipe, __gm__ const int64_t* row, __gm__ const int64_t* col, uint32_t nnz)
    {
        rowGm_.SetGlobalBuffer(const_cast<__gm__ int64_t*>(row), nnz);
        colGm_.SetGlobalBuffer(const_cast<__gm__ int64_t*>(col), nnz);
        rowLane_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(const_cast<__gm__ int64_t*>(row)),
                                 static_cast<uint64_t>(nnz) * 2);
        colLane_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(const_cast<__gm__ int64_t*>(col)),
                                 static_cast<uint64_t>(nnz) * 2);
        pipe->InitBuffer(rowQ_, 2, kLanesInt64 * sizeof(int32_t));
        pipe->InitBuffer(colQ_, 2, kLanesInt64 * sizeof(int32_t));
        pipe->InitBuffer(maskBuf_, 4 * kTileInt64 * sizeof(uint8_t));
        pipe->InitBuffer(fBuf_, 4 * kTileInt64 * sizeof(float));
        pipe->InitBuffer(foneBuf_, kTileInt64 * sizeof(float));
        pipe->InitBuffer(fzeroBuf_, kTileInt64 * sizeof(float));
        pipe->InitBuffer(offBuf_, 2 * kTileInt64 * sizeof(int32_t));
        pipe->InitBuffer(gatherBuf_, 2 * kTileInt64 * sizeof(int32_t));
        pipe->InitBuffer(dstBuf_, 32);
        pipe->InitBuffer(tmpBuf_, 32 * 1024);
        maskRlo_ = maskBuf_.Get<uint8_t>();
        maskRhi_ = maskBuf_.Get<uint8_t>()[kTileInt64];
        maskClo_ = maskBuf_.Get<uint8_t>()[2 * kTileInt64];
        maskChi_ = maskBuf_.Get<uint8_t>()[3 * kTileInt64];
        frlo_ = fBuf_.Get<float>();
        frhi_ = fBuf_.Get<float>()[kTileInt64];
        fclo_ = fBuf_.Get<float>()[2 * kTileInt64];
        fchi_ = fBuf_.Get<float>()[3 * kTileInt64];
        fone_ = foneBuf_.Get<float>();
        fzero_ = fzeroBuf_.Get<float>();
        evenInt_ = offBuf_.Get<int32_t>();
        oddInt_ = offBuf_.Get<int32_t>()[kTileInt64];
        gatherLo_ = gatherBuf_.Get<int32_t>();
        gatherHi_ = gatherBuf_.Get<int32_t>()[kTileInt64];
        dst_ = dstBuf_.Get<float>();
        tmp_ = tmpBuf_.Get<float>();
        BuildSplitOffsets(evenInt_, oddInt_);
        AscendC::Duplicate<float>(fone_, 1.0f, kTileInt64);
        AscendC::Duplicate<float>(fzero_, 0.0f, kTileInt64);
        evtVToS_ = pipe->AllocEventID<HardEvent::V_S>();
    }

    __aicore__ inline uint32_t CountTile(uint32_t j0, int64_t rowId, int64_t colId)
    {
        ComputeFlags(j0, rowId, colId);
        AscendC::ReduceSum<float>(dst_, frlo_, tmp_, static_cast<int32_t>(kTileInt64));
        AscendC::SetFlag<AscendC::HardEvent::V_S>(evtVToS_);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(evtVToS_);
        return static_cast<uint32_t>(static_cast<int32_t>(dst_.GetValue(0)));
    }

    __aicore__ inline void ScatterTile(OutputStage<int64_t>& stage, GlobalTensor<int64_t>& dataGm, int32_t hasData,
                                       uint32_t j0, int64_t rowId, int64_t colId)
    {
        ComputeFlags(j0, rowId, colId);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(evtVToS_);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(evtVToS_);
        for (uint32_t k = 0; k < kTileInt64; ++k) {
            if (frlo_.GetValue(k) != 0.0f) {
                stage.Append(rowId, colId, hasData != 0 ? dataGm.GetValue(j0 + k) : static_cast<int64_t>(j0 + k));
            }
        }
    }

    __aicore__ inline bool MatchAt(uint32_t j, int64_t rowId, int64_t colId) const
    {
        return rowGm_.GetValue(j) == rowId && colGm_.GetValue(j) == colId;
    }

private:
    __aicore__ inline void ComputeFlags(uint32_t j0, int64_t rowId, int64_t colId)
    {
        const int32_t rowLo = static_cast<int32_t>(static_cast<uint64_t>(rowId) & 0xffffffffu);
        const int32_t rowHi = static_cast<int32_t>(static_cast<uint64_t>(rowId) >> 32);
        const int32_t colLo = static_cast<int32_t>(static_cast<uint64_t>(colId) & 0xffffffffu);
        const int32_t colHi = static_cast<int32_t>(static_cast<uint64_t>(colId) >> 32);
        MatchTileInt64(rowLane_, colLane_, rowQ_, colQ_, evenInt_.ReinterpretCast<uint32_t>(),
                       oddInt_.ReinterpretCast<uint32_t>(), gatherLo_, gatherHi_, maskRlo_, maskRhi_, maskClo_,
                       maskChi_, frlo_, frhi_, fclo_, fchi_, fone_, fzero_, j0, rowLo, rowHi, colLo, colHi);
    }

    GlobalTensor<int64_t> rowGm_;
    GlobalTensor<int64_t> colGm_;
    GlobalTensor<int32_t> rowLane_;
    GlobalTensor<int32_t> colLane_;
    TQue<TPosition::VECIN, 2> rowQ_;
    TQue<TPosition::VECIN, 2> colQ_;
    TBuf<TPosition::VECCALC> maskBuf_;
    TBuf<TPosition::VECCALC> fBuf_;
    TBuf<TPosition::VECCALC> foneBuf_;
    TBuf<TPosition::VECCALC> fzeroBuf_;
    TBuf<TPosition::VECCALC> offBuf_;
    TBuf<TPosition::VECCALC> gatherBuf_;
    TBuf<TPosition::VECCALC> dstBuf_;
    TBuf<TPosition::VECCALC> tmpBuf_;
    LocalTensor<uint8_t> maskRlo_;
    LocalTensor<uint8_t> maskRhi_;
    LocalTensor<uint8_t> maskClo_;
    LocalTensor<uint8_t> maskChi_;
    LocalTensor<float> frlo_;
    LocalTensor<float> frhi_;
    LocalTensor<float> fclo_;
    LocalTensor<float> fchi_;
    LocalTensor<float> fone_;
    LocalTensor<float> fzero_;
    LocalTensor<int32_t> evenInt_;
    LocalTensor<int32_t> oddInt_;
    LocalTensor<int32_t> gatherLo_;
    LocalTensor<int32_t> gatherHi_;
    LocalTensor<float> dst_;
    LocalTensor<float> tmp_;
    int32_t evtVToS_ = 0;
};

template <typename Scanner, typename IdT>
__aicore__ inline uint32_t CountRemainder(Scanner& scanner, uint32_t j0, uint32_t nnz, IdT rowId, IdT colId)
{
    uint32_t count = 0;
    for (uint32_t j = j0; j < nnz; ++j) {
        if (scanner.MatchAt(j, rowId, colId)) {
            ++count;
        }
    }
    return count;
}

template <typename Scanner, typename IdT>
__aicore__ inline void ScatterRemainder(Scanner& scanner, OutputStage<IdT>& stage, GlobalTensor<IdT>& dataGm,
                                        int32_t hasData, uint32_t j0, uint32_t nnz, IdT rowId, IdT colId)
{
    for (uint32_t j = j0; j < nnz; ++j) {
        if (scanner.MatchAt(j, rowId, colId)) {
            stage.Append(rowId, colId, hasData != 0 ? dataGm.GetValue(j) : static_cast<IdT>(j));
        }
    }
}

template <typename Scanner, typename IdT>
__aicore__ inline uint32_t CountRange(Scanner& scanner, GlobalTensor<IdT>& rowsGm, GlobalTensor<IdT>& colsGm,
                                      uint32_t begin, uint32_t end, uint32_t nnz, uint32_t rowStride,
                                      uint32_t colStride)
{
    uint32_t count = 0;
    for (uint32_t i = begin; i < end; ++i) {
        const IdT rowId = rowsGm.GetValue(i * rowStride);
        const IdT colId = colsGm.GetValue(i * colStride);
        for (uint32_t j0 = 0; j0 < nnz; j0 += Scanner::kTile) {
            if (nnz - j0 >= Scanner::kTile) {
                count += scanner.CountTile(j0, rowId, colId);
            } else {
                count += CountRemainder(scanner, j0, nnz, rowId, colId);
            }
        }
    }
    return count;
}

template <typename Scanner, typename IdT>
__aicore__ inline void ScatterRange(Scanner& scanner, OutputStage<IdT>& stage, GlobalTensor<IdT>& dataGm,
                                    int32_t hasData, GlobalTensor<IdT>& rowsGm, GlobalTensor<IdT>& colsGm,
                                    uint32_t begin, uint32_t end, uint32_t nnz, uint32_t rowStride,
                                    uint32_t colStride)
{
    for (uint32_t i = begin; i < end; ++i) {
        const IdT rowId = rowsGm.GetValue(i * rowStride);
        const IdT colId = colsGm.GetValue(i * colStride);
        for (uint32_t j0 = 0; j0 < nnz; j0 += Scanner::kTile) {
            if (nnz - j0 >= Scanner::kTile) {
                scanner.ScatterTile(stage, dataGm, hasData, j0, rowId, colId);
            } else {
                ScatterRemainder(scanner, stage, dataGm, hasData, j0, nnz, rowId, colId);
            }
        }
    }
}

template <typename IdT>
struct RangeContext {
    uint32_t nnz = 0;
    uint32_t numQueries = 0;
    uint32_t rowStride = 1;
    uint32_t colStride = 1;
    uint32_t blockNum = 1;
    uint32_t bid = 0;
    uint32_t begin = 0;
    uint32_t end = 0;
    GlobalTensor<IdT> rowsGm;
    GlobalTensor<IdT> colsGm;
};

template <typename IdT>
__aicore__ inline bool InitRange(__gm__ const IdT* rows, __gm__ const IdT* cols, int64_t nnzArg,
                                 int64_t numQueriesArg, int64_t rowStrideArg, int64_t colStrideArg,
                                 RangeContext<IdT>& ctx)
{
    ctx.nnz = static_cast<uint32_t>(nnzArg);
    ctx.numQueries = static_cast<uint32_t>(numQueriesArg);
    ctx.rowStride = static_cast<uint32_t>(rowStrideArg);
    ctx.colStride = static_cast<uint32_t>(colStrideArg);
    ctx.blockNum = GetBlockNum();
    ctx.bid = GetBlockIdx();
    QueryRange(ctx.numQueries, ctx.blockNum, ctx.bid, ctx.begin, ctx.end);
    if (ctx.begin >= ctx.end) {
        return false;
    }
    ctx.rowsGm.SetGlobalBuffer(const_cast<__gm__ IdT*>(rows), (ctx.rowStride == 0U) ? 1 : ctx.numQueries);
    ctx.colsGm.SetGlobalBuffer(const_cast<__gm__ IdT*>(cols), (ctx.colStride == 0U) ? 1 : ctx.numQueries);
    return true;
}

template <typename Scanner, typename IdT>
__aicore__ inline uint32_t RunCount(__gm__ const IdT* cooRow, __gm__ const IdT* cooCol, RangeContext<IdT>& ctx)
{
    TPipe pipe;
    Scanner scanner;
    scanner.Init(&pipe, cooRow, cooCol, ctx.nnz);
    return CountRange(scanner, ctx.rowsGm, ctx.colsGm, ctx.begin, ctx.end, ctx.nnz, ctx.rowStride, ctx.colStride);
}

template <typename Scanner, typename IdT>
__aicore__ inline void RunScatter(__gm__ const IdT* cooRow, __gm__ const IdT* cooCol, __gm__ IdT* outRows,
                                  __gm__ IdT* outCols, __gm__ IdT* outData, RangeContext<IdT>& ctx,
                                  GlobalTensor<IdT>& dataGm, int32_t hasData, int64_t total, uint32_t start)
{
    TPipe pipe;
    Scanner scanner;
    scanner.Init(&pipe, cooRow, cooCol, ctx.nnz);
    OutputStage<IdT> stage;
    stage.Init(&pipe, outRows, outCols, outData, total, start);
    ScatterRange(scanner, stage, dataGm, hasData, ctx.rowsGm, ctx.colsGm, ctx.begin, ctx.end, ctx.nnz,
                 ctx.rowStride, ctx.colStride);
    stage.Finish();
}

template <typename IdT>
__aicore__ void CountKernel(__gm__ const IdT* cooRow, __gm__ const IdT* cooCol, __gm__ const IdT* rows,
                            __gm__ const IdT* cols, __gm__ uint32_t* partial, int64_t nnzArg, int64_t numQueriesArg,
                            int64_t rowStrideArg, int64_t colStrideArg)
{
    RangeContext<IdT> ctx;
    if (!InitRange(rows, cols, nnzArg, numQueriesArg, rowStrideArg, colStrideArg, ctx)) {
        return;
    }
    uint32_t count = 0;
    if constexpr (std::is_same<IdT, int32_t>::value) {
        count = RunCount<Int32Scanner>(cooRow, cooCol, ctx);
    } else {
        count = RunCount<Int64Scanner>(cooRow, cooCol, ctx);
    }
    GlobalTensor<uint32_t> partialGm;
    partialGm.SetGlobalBuffer(partial, static_cast<uint64_t>(ctx.blockNum) * opsgnn::kCooGetDataAndIndicesScratchStride);
    partialGm.SetValue(ctx.bid * opsgnn::kCooGetDataAndIndicesScratchStride, count);
}

template <typename IdT>
__aicore__ void ScatterKernel(__gm__ const IdT* cooRow, __gm__ const IdT* cooCol, __gm__ const IdT* cooData,
                              __gm__ const IdT* rows, __gm__ const IdT* cols, __gm__ IdT* outRows,
                              __gm__ IdT* outCols, __gm__ IdT* outData, __gm__ const uint32_t* offsets, int64_t nnzArg,
                              int64_t numQueriesArg, int64_t rowStrideArg, int64_t colStrideArg, int32_t hasData,
                              int64_t totalArg)
{
    RangeContext<IdT> ctx;
    if (!InitRange(rows, cols, nnzArg, numQueriesArg, rowStrideArg, colStrideArg, ctx)) {
        return;
    }
    GlobalTensor<IdT> dataGm;
    dataGm.SetGlobalBuffer(const_cast<__gm__ IdT*>(cooData), ctx.nnz);
    const uint32_t start = offsets[ctx.bid * opsgnn::kCooGetDataAndIndicesScratchStride];
    if constexpr (std::is_same<IdT, int32_t>::value) {
        RunScatter<Int32Scanner>(cooRow, cooCol, outRows, outCols, outData, ctx, dataGm, hasData, totalArg, start);
    } else {
        RunScatter<Int64Scanner>(cooRow, cooCol, outRows, outCols, outData, ctx, dataGm, hasData, totalArg, start);
    }
}

}  // namespace

extern "C" __global__ __aicore__ void coo_get_data_and_indices_count_int32(
    __gm__ const int32_t* cooRow, __gm__ const int32_t* cooCol, __gm__ const int32_t* rows,
    __gm__ const int32_t* cols, __gm__ uint32_t* partial, int64_t nnz, int64_t numQueries, int64_t rowStride,
    int64_t colStride)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    CountKernel<int32_t>(cooRow, cooCol, rows, cols, partial, nnz, numQueries, rowStride, colStride);
}

extern "C" __global__ __aicore__ void coo_get_data_and_indices_count_int64(
    __gm__ const int64_t* cooRow, __gm__ const int64_t* cooCol, __gm__ const int64_t* rows,
    __gm__ const int64_t* cols, __gm__ uint32_t* partial, int64_t nnz, int64_t numQueries, int64_t rowStride,
    int64_t colStride)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    CountKernel<int64_t>(cooRow, cooCol, rows, cols, partial, nnz, numQueries, rowStride, colStride);
}

extern "C" __global__ __aicore__ void coo_get_data_and_indices_scatter_int32(
    __gm__ const int32_t* cooRow, __gm__ const int32_t* cooCol, __gm__ const int32_t* cooData,
    __gm__ const int32_t* rows, __gm__ const int32_t* cols, __gm__ int32_t* outRows, __gm__ int32_t* outCols,
    __gm__ int32_t* outData, __gm__ const uint32_t* offsets, int64_t nnz, int64_t numQueries, int64_t rowStride,
    int64_t colStride, int32_t hasData, int64_t total)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ScatterKernel<int32_t>(cooRow, cooCol, cooData, rows, cols, outRows, outCols, outData, offsets, nnz, numQueries,
                           rowStride, colStride, hasData, total);
}

extern "C" __global__ __aicore__ void coo_get_data_and_indices_scatter_int64(
    __gm__ const int64_t* cooRow, __gm__ const int64_t* cooCol, __gm__ const int64_t* cooData,
    __gm__ const int64_t* rows, __gm__ const int64_t* cols, __gm__ int64_t* outRows, __gm__ int64_t* outCols,
    __gm__ int64_t* outData, __gm__ const uint32_t* offsets, int64_t nnz, int64_t numQueries, int64_t rowStride,
    int64_t colStride, int32_t hasData, int64_t total)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ScatterKernel<int64_t>(cooRow, cooCol, cooData, rows, cols, outRows, outCols, outData, offsets, nnz, numQueries,
                           rowStride, colStride, hasData, total);
}

namespace opsgnn {

uint32_t CooGetDataAndIndicesBlockCount(int64_t numQueries, int64_t nnz)
{
    if (numQueries <= 0 || nnz <= 0) {
        return 1;
    }
    // Work is Q x E comparisons per pass, so a small query set over a large COO
    // still spreads across AIVs instead of pinning the scan to one core. A block
    // must own at least one query, which caps the grid at numQueries.
    const uint64_t comparisons = static_cast<uint64_t>(numQueries) * static_cast<uint64_t>(nnz);
    const uint64_t byWork = (comparisons + kComparisonsPerCore - 1) / kComparisonsPerCore;
    uint64_t wanted = byWork < static_cast<uint64_t>(numQueries) ? byWork : static_cast<uint64_t>(numQueries);
    if (wanted == 0) {
        wanted = 1;
    }
    const uint32_t requested = wanted > kMaxBlocks ? kMaxBlocks : static_cast<uint32_t>(wanted);
    // ResolveAivCoreNum caps the request at the platform AIV count. Without that
    // second min, Q = E = 1e6 would ask for 1e6 blocks (and a matching scratch
    // slab) on a device with roughly 40 AIVs.
    return ops_gnn::sparse::ResolveAivCoreNum(requested);
}

void CooGetDataAndIndicesCount(const void* row, const void* col, const void* rows, const void* cols, void* partial,
                               int64_t nnz, int64_t numQueries, int64_t rowStride, int64_t colStride, bool is64,
                               aclrtStream stream)
{
    const uint32_t blocks = CooGetDataAndIndicesBlockCount(numQueries, nnz);
    if (is64) {
        coo_get_data_and_indices_count_int64<<<blocks, nullptr, stream>>>(
            static_cast<const int64_t*>(row), static_cast<const int64_t*>(col), static_cast<const int64_t*>(rows),
            static_cast<const int64_t*>(cols), static_cast<uint32_t*>(partial), nnz, numQueries, rowStride,
            colStride);
    } else {
        coo_get_data_and_indices_count_int32<<<blocks, nullptr, stream>>>(
            static_cast<const int32_t*>(row), static_cast<const int32_t*>(col), static_cast<const int32_t*>(rows),
            static_cast<const int32_t*>(cols), static_cast<uint32_t*>(partial), nnz, numQueries, rowStride,
            colStride);
    }
}

void CooGetDataAndIndicesScatter(const void* row, const void* col, const void* data, const void* rows,
                                 const void* cols, void* outRows, void* outCols, void* outData, const void* offsets,
                                 int64_t nnz, int64_t numQueries, int64_t rowStride, int64_t colStride,
                                 int32_t hasData, int64_t total, bool is64, aclrtStream stream)
{
    const uint32_t blocks = CooGetDataAndIndicesBlockCount(numQueries, nnz);
    if (is64) {
        coo_get_data_and_indices_scatter_int64<<<blocks, nullptr, stream>>>(
            static_cast<const int64_t*>(row), static_cast<const int64_t*>(col), static_cast<const int64_t*>(data),
            static_cast<const int64_t*>(rows), static_cast<const int64_t*>(cols), static_cast<int64_t*>(outRows),
            static_cast<int64_t*>(outCols), static_cast<int64_t*>(outData), static_cast<const uint32_t*>(offsets),
            nnz, numQueries, rowStride, colStride, hasData, total);
    } else {
        coo_get_data_and_indices_scatter_int32<<<blocks, nullptr, stream>>>(
            static_cast<const int32_t*>(row), static_cast<const int32_t*>(col), static_cast<const int32_t*>(data),
            static_cast<const int32_t*>(rows), static_cast<const int32_t*>(cols), static_cast<int32_t*>(outRows),
            static_cast<int32_t*>(outCols), static_cast<int32_t*>(outData), static_cast<const uint32_t*>(offsets),
            nnz, numQueries, rowStride, colStride, hasData, total);
    }
}

}  // namespace opsgnn

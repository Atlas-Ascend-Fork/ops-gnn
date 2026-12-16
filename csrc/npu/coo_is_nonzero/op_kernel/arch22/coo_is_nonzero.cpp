/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "coo_is_nonzero/op_kernel/arch22/coo_is_nonzero.h"

#include <cstdint>

#include "common/aiv_launch_utils.h"
#include "kernel_operator.h"

#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 220
#error "arch22/coo_is_nonzero.cpp must be compiled for dav-2201 (A2/A3)"
#endif

namespace {

using namespace AscendC;

// One AIV per ~256K (query, edge) comparisons; splitting by total work keeps
// small-query / large-COO lookups multi-core instead of using a single AIV.
constexpr uint64_t kComparisonsPerCore = 262144;
constexpr uint32_t kMaxBlocks = 0xffffffffU;

// Results are staged in UB and flushed with block copies. AIV scalar GM stores
// from different cores are not coherent inside one cache line, so adjacent block
// boundaries would race on the shared line; csr_get_data_and_indices and
// coo_get_data_and_indices stage the same way. S_MTE3/MTE3_S order the scalar
// writes against the copy and the buffer reuse.
constexpr uint32_t kStageElements = 1024;
constexpr int32_t kEventId = EVENT_ID0;

template <typename T>
class CooIsNonzeroKernel {
public:
    __aicore__ inline void Init(__gm__ const T* cooRow, __gm__ const T* cooCol, __gm__ const T* rows,
                                __gm__ const T* cols, __gm__ T* out, int64_t nnz, int64_t numQueries,
                                int64_t rowStride, int64_t colStride, AscendC::TPipe* pipe)
    {
        cooRowGm_.SetGlobalBuffer(const_cast<__gm__ T*>(cooRow), nnz);
        cooColGm_.SetGlobalBuffer(const_cast<__gm__ T*>(cooCol), nnz);
        rowsGm_.SetGlobalBuffer(const_cast<__gm__ T*>(rows), numQueries * rowStride + 1);
        colsGm_.SetGlobalBuffer(const_cast<__gm__ T*>(cols), numQueries * colStride + 1);
        outGm_.SetGlobalBuffer(out, numQueries);
        pipe->InitBuffer(outBuf_, kStageElements * sizeof(T));
        nnz_ = nnz;
        numQueries_ = numQueries;
        rowStride_ = rowStride;
        colStride_ = colStride;
    }

    __aicore__ inline void Process()
    {
        const uint32_t launched = AscendC::GetBlockNum();
        const uint32_t blocks = launched == 0 ? 1U : launched;
        const int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
        const int64_t begin = blockIdx * numQueries_ / static_cast<int64_t>(blocks);
        const int64_t end = (blockIdx + 1) * numQueries_ / static_cast<int64_t>(blocks);
        AscendC::LocalTensor<T> tile = outBuf_.Get<T>();
        uint32_t staged = 0;
        int64_t flushBase = begin;
        for (int64_t i = begin; i < end; ++i) {
            const T rowId = rowsGm_.GetValue(i * rowStride_);
            const T colId = colsGm_.GetValue(i * colStride_);
            T found = 0;
            for (int64_t j = 0; j < nnz_; ++j) {
                if (cooRowGm_.GetValue(j) == rowId && cooColGm_.GetValue(j) == colId) {
                    found = 1;
                    break;
                }
            }
            tile.SetValue(staged, found);
            ++staged;
            if (staged == kStageElements) {
                Flush(tile, flushBase, staged);
                flushBase += static_cast<int64_t>(staged);
                staged = 0;
            }
        }
        if (staged > 0) {
            Flush(tile, flushBase, staged);
        }
    }

private:
    __aicore__ inline void Flush(AscendC::LocalTensor<T>& tile, int64_t index, uint32_t count)
    {
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(kEventId);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(kEventId);
        AscendC::DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        AscendC::DataCopyPad(outGm_[index], tile, params);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(kEventId);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(kEventId);
    }
    GlobalTensor<T> cooRowGm_;
    GlobalTensor<T> cooColGm_;
    GlobalTensor<T> rowsGm_;
    GlobalTensor<T> colsGm_;
    GlobalTensor<T> outGm_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> outBuf_;
    int64_t nnz_ = 0;
    int64_t numQueries_ = 0;
    int64_t rowStride_ = 1;
    int64_t colStride_ = 1;
};

template <typename T>
__aicore__ inline void CooIsNonzeroEntry(__gm__ const T* cooRow, __gm__ const T* cooCol, __gm__ const T* rows,
                                         __gm__ const T* cols, __gm__ T* out, int64_t nnz, int64_t numQueries,
                                         int64_t rowStride, int64_t colStride)
{
    AscendC::TPipe pipe;
    CooIsNonzeroKernel<T> kernel;
    kernel.Init(cooRow, cooCol, rows, cols, out, nnz, numQueries, rowStride, colStride, &pipe);
    kernel.Process();
}

}  // namespace

extern "C" __global__ __aicore__ void coo_is_nonzero_int32(__gm__ const int32_t* cooRow,
                                                           __gm__ const int32_t* cooCol,
                                                           __gm__ const int32_t* rows,
                                                           __gm__ const int32_t* cols, __gm__ int32_t* out,
                                                           int64_t nnz, int64_t numQueries, int64_t rowStride,
                                                           int64_t colStride)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    CooIsNonzeroEntry<int32_t>(cooRow, cooCol, rows, cols, out, nnz, numQueries, rowStride, colStride);
}

extern "C" __global__ __aicore__ void coo_is_nonzero_int64(__gm__ const int64_t* cooRow,
                                                           __gm__ const int64_t* cooCol,
                                                           __gm__ const int64_t* rows,
                                                           __gm__ const int64_t* cols, __gm__ int64_t* out,
                                                           int64_t nnz, int64_t numQueries, int64_t rowStride,
                                                           int64_t colStride)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    CooIsNonzeroEntry<int64_t>(cooRow, cooCol, rows, cols, out, nnz, numQueries, rowStride, colStride);
}

namespace opsgnn {

void CooIsNonzero(const void* row, const void* col, const void* rows, const void* cols, void* out, int64_t nnz,
                  int64_t numQueries, int64_t rowStride, int64_t colStride, bool is64, aclrtStream stream)
{
    const uint64_t comparisons =
        numQueries > 0 && nnz > 0 ? static_cast<uint64_t>(numQueries) * static_cast<uint64_t>(nnz) : 0;
    const uint64_t wantedByWork = comparisons == 0 ? 0 : (comparisons + kComparisonsPerCore - 1) / kComparisonsPerCore;
    const uint64_t wanted =
        wantedByWork < static_cast<uint64_t>(numQueries) ? wantedByWork : static_cast<uint64_t>(numQueries);
    const uint32_t bounded = wanted > kMaxBlocks ? kMaxBlocks : static_cast<uint32_t>(wanted);
    const uint32_t blocks = ops_gnn::sparse::ResolveAivCoreNum(bounded);
    if (is64) {
        coo_is_nonzero_int64<<<blocks, nullptr, stream>>>(
            static_cast<const int64_t*>(row), static_cast<const int64_t*>(col), static_cast<const int64_t*>(rows),
            static_cast<const int64_t*>(cols), static_cast<int64_t*>(out), nnz, numQueries, rowStride, colStride);
    } else {
        coo_is_nonzero_int32<<<blocks, nullptr, stream>>>(
            static_cast<const int32_t*>(row), static_cast<const int32_t*>(col), static_cast<const int32_t*>(rows),
            static_cast<const int32_t*>(cols), static_cast<int32_t*>(out), nnz, numQueries, rowStride, colStride);
    }
}

}  // namespace opsgnn

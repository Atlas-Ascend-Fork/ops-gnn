/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "coo_get_data/op_kernel/arch22/coo_get_data.h"

#include <cstdint>

#include "common/aiv_launch_utils.h"
#include "kernel_operator.h"

#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 220
#error "arch22/coo_get_data.cpp must be compiled for dav-2201 (A2/A3)"
#endif

namespace {

using namespace AscendC;

// One AIV per ~256K (query, edge) comparisons; splitting by total work keeps
// small-query / large-COO lookups multi-core instead of using a single AIV.
constexpr uint64_t kComparisonsPerCore = 262144;
constexpr uint32_t kMaxBlocks = 0xffffffffU;

// Each AIV scans its query range in COO storage order and keeps the first
// (row, col) match; misses stay -1. Direct GM scalar writes are used: master
// kernels such as csr_slice_rows and csr_row_wise_sampling also write GM from
// any block, and #368 removed its earlier "not reliably visible" note.
template <typename T>
class CooGetDataKernel {
public:
    __aicore__ inline void Init(__gm__ const T* cooRow, __gm__ const T* cooCol, __gm__ const T* cooData,
                                __gm__ const T* rows, __gm__ const T* cols, __gm__ T* out, int64_t nnz,
                                int64_t numQueries, int64_t rowStride, int64_t colStride, int32_t hasData)
    {
        cooRowGm_.SetGlobalBuffer(const_cast<__gm__ T*>(cooRow), nnz);
        cooColGm_.SetGlobalBuffer(const_cast<__gm__ T*>(cooCol), nnz);
        cooDataGm_.SetGlobalBuffer(const_cast<__gm__ T*>(cooData), nnz);
        rowsGm_.SetGlobalBuffer(const_cast<__gm__ T*>(rows), numQueries * rowStride + 1);
        colsGm_.SetGlobalBuffer(const_cast<__gm__ T*>(cols), numQueries * colStride + 1);
        outGm_.SetGlobalBuffer(out, numQueries);
        nnz_ = nnz;
        numQueries_ = numQueries;
        rowStride_ = rowStride;
        colStride_ = colStride;
        hasData_ = hasData;
    }

    __aicore__ inline void Process()
    {
        const uint32_t launched = AscendC::GetBlockNum();
        const uint32_t blocks = launched == 0 ? 1U : launched;
        const int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
        const int64_t begin = blockIdx * numQueries_ / static_cast<int64_t>(blocks);
        const int64_t end = (blockIdx + 1) * numQueries_ / static_cast<int64_t>(blocks);
        for (int64_t i = begin; i < end; ++i) {
            const T rowId = rowsGm_.GetValue(i * rowStride_);
            const T colId = colsGm_.GetValue(i * colStride_);
            T result = static_cast<T>(-1);
            for (int64_t j = 0; j < nnz_; ++j) {
                if (cooRowGm_.GetValue(j) == rowId && cooColGm_.GetValue(j) == colId) {
                    result = (hasData_ != 0) ? cooDataGm_.GetValue(j) : static_cast<T>(j);
                    break;
                }
            }
            outGm_.SetValue(i, result);
        }
    }

private:
    GlobalTensor<T> cooRowGm_;
    GlobalTensor<T> cooColGm_;
    GlobalTensor<T> cooDataGm_;
    GlobalTensor<T> rowsGm_;
    GlobalTensor<T> colsGm_;
    GlobalTensor<T> outGm_;
    int64_t nnz_ = 0;
    int64_t numQueries_ = 0;
    int64_t rowStride_ = 1;
    int64_t colStride_ = 1;
    int32_t hasData_ = 0;
};

template <typename T>
__aicore__ inline void CooGetDataEntry(__gm__ const T* cooRow, __gm__ const T* cooCol, __gm__ const T* cooData,
                                       __gm__ const T* rows, __gm__ const T* cols, __gm__ T* out, int64_t nnz,
                                       int64_t numQueries, int64_t rowStride, int64_t colStride, int32_t hasData)
{
    CooGetDataKernel<T> kernel;
    kernel.Init(cooRow, cooCol, cooData, rows, cols, out, nnz, numQueries, rowStride, colStride, hasData);
    kernel.Process();
}

}  // namespace

extern "C" __global__ __aicore__ void coo_get_data_int32(__gm__ const int32_t* cooRow, __gm__ const int32_t* cooCol,
                                                         __gm__ const int32_t* cooData, __gm__ const int32_t* rows,
                                                         __gm__ const int32_t* cols, __gm__ int32_t* out, int64_t nnz,
                                                         int64_t numQueries, int64_t rowStride, int64_t colStride,
                                                         int32_t hasData)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    CooGetDataEntry<int32_t>(cooRow, cooCol, cooData, rows, cols, out, nnz, numQueries, rowStride, colStride, hasData);
}

extern "C" __global__ __aicore__ void coo_get_data_int64(__gm__ const int64_t* cooRow, __gm__ const int64_t* cooCol,
                                                         __gm__ const int64_t* cooData, __gm__ const int64_t* rows,
                                                         __gm__ const int64_t* cols, __gm__ int64_t* out, int64_t nnz,
                                                         int64_t numQueries, int64_t rowStride, int64_t colStride,
                                                         int32_t hasData)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    CooGetDataEntry<int64_t>(cooRow, cooCol, cooData, rows, cols, out, nnz, numQueries, rowStride, colStride, hasData);
}

namespace opsgnn {

void CooGetData(const void* row, const void* col, const void* data, const void* rows, const void* cols, void* out,
                int64_t nnz, int64_t numQueries, int64_t rowStride, int64_t colStride, int32_t hasData, bool is64,
                aclrtStream stream)
{
    const uint64_t comparisons =
        numQueries > 0 && nnz > 0 ? static_cast<uint64_t>(numQueries) * static_cast<uint64_t>(nnz) : 0;
    const uint64_t wantedByWork = comparisons == 0 ? 0 : (comparisons + kComparisonsPerCore - 1) / kComparisonsPerCore;
    // Never launch more AIVs than queries: every block needs at least one query.
    const uint64_t wanted =
        wantedByWork < static_cast<uint64_t>(numQueries) ? wantedByWork : static_cast<uint64_t>(numQueries);
    const uint32_t bounded = wanted > kMaxBlocks ? kMaxBlocks : static_cast<uint32_t>(wanted);
    const uint32_t blocks = ops_gnn::sparse::ResolveAivCoreNum(bounded);
    if (is64) {
        coo_get_data_int64<<<blocks, nullptr, stream>>>(
            static_cast<const int64_t*>(row), static_cast<const int64_t*>(col), static_cast<const int64_t*>(data),
            static_cast<const int64_t*>(rows), static_cast<const int64_t*>(cols), static_cast<int64_t*>(out), nnz,
            numQueries, rowStride, colStride, hasData);
    } else {
        coo_get_data_int32<<<blocks, nullptr, stream>>>(
            static_cast<const int32_t*>(row), static_cast<const int32_t*>(col), static_cast<const int32_t*>(data),
            static_cast<const int32_t*>(rows), static_cast<const int32_t*>(cols), static_cast<int32_t*>(out), nnz,
            numQueries, rowStride, colStride, hasData);
    }
}

}  // namespace opsgnn

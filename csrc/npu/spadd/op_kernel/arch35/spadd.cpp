/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// arch35 (Ascend 950) compilation unit of spadd: device entry points and the
// ``<<<>>>`` launches the Host schedules on the current stream.
#include "spadd_kernel.h"

#include "common/aiv_launch_utils.h"

namespace {

uint32_t BlocksFor(uint64_t workItems)
{
    const uint64_t blocks = (workItems + SPADD_THREADS - 1) / SPADD_THREADS;
    return ops_gnn::sparse::ResolveAivCoreNum(static_cast<uint32_t>(blocks == 0 ? 1 : blocks));
}

__attribute__((aiv)) __global__ __aicore__ void SpaddConvertKernel(
    __gm__ const int64_t* rowA, __gm__ const int64_t* colA, __gm__ const int64_t* rowB,
    __gm__ const int64_t* colB, __gm__ int32_t* rowA32, __gm__ int32_t* colA32,
    __gm__ int32_t* rowB32, __gm__ int32_t* colB32, SpaddShape shape, __gm__ int32_t* status)
{
    AscendC::Simt::VF_CALL<ConvertIndicesSimt>(AscendC::Simt::Dim3{SPADD_THREADS}, rowA, colA, rowB,
                                               colB, rowA32, colA32, rowB32, colB32, shape,
                                               status);
}

__attribute__((aiv)) __global__ __aicore__ void SpaddRowPtrKernel(
    __gm__ const int32_t* rows, __gm__ const int32_t* colInd, __gm__ int32_t* rowPtr,
    int32_t edges, int32_t rowsTotal, __gm__ int32_t* status)
{
    AscendC::Simt::VF_CALL<BuildRowPtrSimt>(AscendC::Simt::Dim3{SPADD_THREADS}, rows, colInd,
                                            rowPtr, edges, rowsTotal, status);
}

__attribute__((aiv)) __global__ __aicore__ void SpaddCountKernel(
    __gm__ const int32_t* rowPtrA, __gm__ const int32_t* colIndA, __gm__ const int32_t* rowPtrB,
    __gm__ const int32_t* colIndB, __gm__ int32_t* counts, int32_t numRows)
{
    AscendC::Simt::VF_CALL<CountRowsSimt>(AscendC::Simt::Dim3{SPADD_THREADS}, rowPtrA, colIndA,
                                          rowPtrB, colIndB, counts, numRows);
}

__attribute__((aiv)) __global__ __aicore__ void SpaddScanLocalKernel(
    __gm__ const int32_t* counts, __gm__ int32_t* offsets, __gm__ int32_t* chunkSums,
    int32_t count, int32_t chunkSize, int32_t numChunks)
{
    AscendC::Simt::VF_CALL<ScanLocalSimt>(AscendC::Simt::Dim3{SPADD_THREADS}, counts, offsets,
                                          chunkSums, count, chunkSize, numChunks);
}

__attribute__((aiv)) __global__ __aicore__ void SpaddScanChunksKernel(
    __gm__ const int32_t* chunkSums, __gm__ int32_t* chunkPrefix, __gm__ int32_t* offsets,
    int32_t count, int32_t numChunks)
{
    AscendC::Simt::VF_CALL<ScanChunksSimt>(AscendC::Simt::Dim3{SPADD_THREADS}, chunkSums,
                                           chunkPrefix, offsets, count, numChunks);
}

__attribute__((aiv)) __global__ __aicore__ void SpaddScanAddKernel(
    __gm__ int32_t* offsets, __gm__ const int32_t* chunkPrefix, int32_t count, int32_t chunkSize,
    int32_t numChunks)
{
    AscendC::Simt::VF_CALL<ScanAddSimt>(AscendC::Simt::Dim3{SPADD_THREADS}, offsets, chunkPrefix,
                                        count, chunkSize, numChunks);
}

template <typename T>
__attribute__((aiv)) __global__ __aicore__ void SpaddMergeKernel(
    __gm__ const int32_t* rowPtrA, __gm__ const int32_t* colIndA, __gm__ const T* valA,
    __gm__ const int32_t* rowPtrB, __gm__ const int32_t* colIndB, __gm__ const T* valB,
    __gm__ const int32_t* rowPtrOut, __gm__ int64_t* indexC, __gm__ T* valueC, int32_t numRows,
    int32_t total, float alpha)
{
    AscendC::Simt::VF_CALL<MergeRowsSimt<T>>(AscendC::Simt::Dim3{SPADD_THREADS}, rowPtrA, colIndA,
                                             valA, rowPtrB, colIndB, valB, rowPtrOut, indexC, valueC,
                                             numRows, total, alpha);
}

}  // namespace

namespace opsgnn {

aclError SpaddConvertIndices(const void* indexA, void* rowA32, void* colA32, const void* indexB,
                             void* rowB32, void* colB32, SpaddShape shape, void* status,
                             void* stream)
{
    const SpaddLaunch launch = SpaddPrepareLaunch(indexA, rowA32, colA32, indexB, rowB32,
                                                  colB32, shape);
    if (!launch.valid) {
        return ACL_SUCCESS;
    }
    const uint64_t work =
        static_cast<uint64_t>(shape.nnzA) + static_cast<uint64_t>(shape.nnzB);
    SpaddConvertKernel<<<BlocksFor(work), nullptr, stream>>>(
        launch.baseA, launch.baseA + shape.nnzA, launch.baseB, launch.baseB + shape.nnzB,
        launch.rowA, launch.colA, launch.rowB, launch.colB, shape,
        static_cast<int32_t*>(status));
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

aclError SpaddBuildRowPtr(const void* rows, const void* colInd, void* rowPtr, int32_t side,
                          SpaddShape shape, void* status, void* stream)
{
    const int32_t edges = side == 0 ? shape.nnzA : shape.nnzB;
    if (shape.rows <= 0) {
        return ACL_SUCCESS;
    }
    const uint64_t work = static_cast<uint64_t>(shape.rows) > static_cast<uint64_t>(edges)
                              ? static_cast<uint64_t>(shape.rows)
                              : static_cast<uint64_t>(edges);
    SpaddRowPtrKernel<<<BlocksFor(work), nullptr, stream>>>(
        reinterpret_cast<const int32_t*>(rows), reinterpret_cast<const int32_t*>(colInd),
        reinterpret_cast<int32_t*>(rowPtr), edges, shape.rows,
        reinterpret_cast<int32_t*>(status));
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

aclError SpaddCountRows(const void* rowPtrA, const void* colIndA, const void* rowPtrB,
                        const void* colIndB, void* counts, SpaddShape shape, void* stream)
{
    const int32_t rows = shape.rows;
    if (rows <= 0) {
        return ACL_SUCCESS;
    }
    SpaddCountKernel<<<BlocksFor(static_cast<uint64_t>(rows)), nullptr, stream>>>(
        reinterpret_cast<const int32_t*>(rowPtrA), reinterpret_cast<const int32_t*>(colIndA),
        reinterpret_cast<const int32_t*>(rowPtrB), reinterpret_cast<const int32_t*>(colIndB),
        reinterpret_cast<int32_t*>(counts), rows);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

aclError SpaddScanInt32(const void* counts, void* offsets, void* chunkSums, void* chunkPrefix,
                        int32_t count, void* stream)
{
    if (count <= 0) {
        return ACL_SUCCESS;
    }
    const int32_t chunks = static_cast<int32_t>(
        (static_cast<int64_t>(count) + SPADD_SCAN_CHUNK - 1) / SPADD_SCAN_CHUNK);
    const uint32_t blocks = BlocksFor(static_cast<uint64_t>(chunks));
    SpaddScanLocalKernel<<<blocks, nullptr, stream>>>(
        reinterpret_cast<const int32_t*>(counts), reinterpret_cast<int32_t*>(offsets),
        reinterpret_cast<int32_t*>(chunkSums), count, SPADD_SCAN_CHUNK, chunks);
    aclError launchStatus = aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    if (launchStatus != ACL_SUCCESS) {
        return launchStatus;
    }
    SpaddScanChunksKernel<<<1, nullptr, stream>>>(
        reinterpret_cast<const int32_t*>(chunkSums), reinterpret_cast<int32_t*>(chunkPrefix),
        reinterpret_cast<int32_t*>(offsets), count, chunks);
    launchStatus = aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    if (launchStatus != ACL_SUCCESS) {
        return launchStatus;
    }
    SpaddScanAddKernel<<<blocks, nullptr, stream>>>(reinterpret_cast<int32_t*>(offsets),
                                                    reinterpret_cast<const int32_t*>(chunkPrefix),
                                                    count, SPADD_SCAN_CHUNK, chunks);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

aclError SpaddMergeRows(const void* rowPtrA, const void* colIndA, const void* valA,
                        const void* rowPtrB, const void* colIndB, const void* valB,
                        const void* rowPtrOut, void* indexC, void* valueC, int32_t total,
                        SpaddShape shape, void* stream)
{
    const int32_t rows = shape.rows;
    if (rows <= 0 || total <= 0) {
        return ACL_SUCCESS;
    }
    const uint32_t blocks = BlocksFor(static_cast<uint64_t>(rows));
    if (shape.dtype == 0) {
        SpaddMergeKernel<float><<<blocks, nullptr, stream>>>(
            reinterpret_cast<const int32_t*>(rowPtrA), reinterpret_cast<const int32_t*>(colIndA),
            reinterpret_cast<const float*>(valA), reinterpret_cast<const int32_t*>(rowPtrB),
            reinterpret_cast<const int32_t*>(colIndB), reinterpret_cast<const float*>(valB),
            reinterpret_cast<const int32_t*>(rowPtrOut), reinterpret_cast<int64_t*>(indexC),
            reinterpret_cast<float*>(valueC), rows, total, shape.alpha);
    } else {
        SpaddMergeKernel<half><<<blocks, nullptr, stream>>>(
            reinterpret_cast<const int32_t*>(rowPtrA), reinterpret_cast<const int32_t*>(colIndA),
            reinterpret_cast<const half*>(valA), reinterpret_cast<const int32_t*>(rowPtrB),
            reinterpret_cast<const int32_t*>(colIndB), reinterpret_cast<const half*>(valB),
            reinterpret_cast<const int32_t*>(rowPtrOut), reinterpret_cast<int64_t*>(indexC),
            reinterpret_cast<half*>(valueC), rows, total, shape.alpha);
    }
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

}  // namespace opsgnn

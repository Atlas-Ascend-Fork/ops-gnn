/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// arch22 (A2/A3) compilation unit of spadd: device entry points and the
// ``<<<>>>`` launches the Host schedules on the current stream.
#include "spadd_kernel.h"

#include "common/aiv_launch_utils.h"

#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 220
#error "arch22/spadd.cpp must be compiled for dav-2201 (A2/A3)"
#endif

namespace {

using namespace opsgnn::spadd_a2;

// AIV count of the widest parallel phase; A2 and A3 expose fewer units, so the
// launch helper clamps it to the hardware.
constexpr uint32_t kBlocks = 40;

uint32_t BlocksFor(uint64_t workItems)
{
    const uint64_t wanted = workItems == 0 ? 1 : workItems;
    return ops_gnn::sparse::ResolveAivCoreNum(
        static_cast<uint32_t>(wanted < kBlocks ? wanted : kBlocks));
}

int32_t ChunksOf(int32_t count)
{
    return static_cast<int32_t>(
        (static_cast<int64_t>(count) + SPADD_SCAN_CHUNK - 1) / SPADD_SCAN_CHUNK);
}

}  // namespace

extern "C" __global__ __aicore__ void spadd_convert(
    __gm__ const int64_t* rowA, __gm__ const int64_t* colA, __gm__ const int64_t* rowB,
    __gm__ const int64_t* colB, __gm__ int32_t* rowA32, __gm__ int32_t* colA32,
    __gm__ int32_t* rowB32, __gm__ int32_t* colB32, SpaddShape shape, __gm__ int32_t* status)
{
    using namespace opsgnn::spadd_a2;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> rowInBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> colInBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> rowOutBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> colOutBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> flagBuf;
    pipe.InitBuffer(rowInBuf, kEdgeTile * sizeof(int64_t));
    pipe.InitBuffer(colInBuf, kEdgeTile * sizeof(int64_t));
    pipe.InitBuffer(rowOutBuf, kEdgeTile * sizeof(int32_t));
    pipe.InitBuffer(colOutBuf, kEdgeTile * sizeof(int32_t));
    pipe.InitBuffer(flagBuf, SPADD_ERROR_WORDS * sizeof(int32_t));

    AscendC::GlobalTensor<int64_t> rowInA;
    AscendC::GlobalTensor<int64_t> colInA;
    AscendC::GlobalTensor<int64_t> rowInB;
    AscendC::GlobalTensor<int64_t> colInB;
    AscendC::GlobalTensor<int32_t> rowOutA;
    AscendC::GlobalTensor<int32_t> colOutA;
    AscendC::GlobalTensor<int32_t> rowOutB;
    AscendC::GlobalTensor<int32_t> colOutB;
    AscendC::GlobalTensor<int32_t> statusT;
    rowInA.SetGlobalBuffer(const_cast<__gm__ int64_t*>(rowA), shape.nnzA);
    colInA.SetGlobalBuffer(const_cast<__gm__ int64_t*>(colA), shape.nnzA);
    rowInB.SetGlobalBuffer(const_cast<__gm__ int64_t*>(rowB), shape.nnzB);
    colInB.SetGlobalBuffer(const_cast<__gm__ int64_t*>(colB), shape.nnzB);
    rowOutA.SetGlobalBuffer(rowA32, shape.nnzA);
    colOutA.SetGlobalBuffer(colA32, shape.nnzA);
    rowOutB.SetGlobalBuffer(rowB32, shape.nnzB);
    colOutB.SetGlobalBuffer(colB32, shape.nnzB);
    statusT.SetGlobalBuffer(status, SPADD_ERROR_WORDS);

    const uint32_t blocks = LaunchBlocks();
    const uint32_t block = AscendC::GetBlockIdx();
    const int64_t a0 = AlignedBoundary<kInt32Group>(shape.nnzA, block, blocks);
    const int64_t a1 = AlignedBoundary<kInt32Group>(shape.nnzA, block + 1, blocks);
    bool failed = ConvertSide(rowInA, colInA, rowOutA, colOutA, shape.rows, shape.cols, a0, a1,
                              rowInBuf.Get<int64_t>(), colInBuf.Get<int64_t>(),
                              rowOutBuf.Get<int32_t>(), colOutBuf.Get<int32_t>());
    const int64_t b0 = AlignedBoundary<kInt32Group>(shape.nnzB, block, blocks);
    const int64_t b1 = AlignedBoundary<kInt32Group>(shape.nnzB, block + 1, blocks);
    failed = ConvertSide(rowInB, colInB, rowOutB, colOutB, shape.rows, shape.cols, b0, b1,
                         rowInBuf.Get<int64_t>(), colInBuf.Get<int64_t>(),
                         rowOutBuf.Get<int32_t>(), colOutBuf.Get<int32_t>()) ||
             failed;
    if (failed) {
        RaiseError(statusT, flagBuf.Get<int32_t>());
    }
}

extern "C" __global__ __aicore__ void spadd_rowptr(__gm__ const int32_t* rows,
                                                  __gm__ const int32_t* colInd,
                                                  __gm__ int32_t* rowPtr, int32_t edges,
                                                  int32_t rowsTotal, __gm__ int32_t* status)
{
    using namespace opsgnn::spadd_a2;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tileBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> flagBuf;
    pipe.InitBuffer(tileBuf, kRowTile * sizeof(int32_t));
    pipe.InitBuffer(flagBuf, SPADD_ERROR_WORDS * sizeof(int32_t));

    AscendC::GlobalTensor<int32_t> rowsT;
    AscendC::GlobalTensor<int32_t> colT;
    AscendC::GlobalTensor<int32_t> rowPtrT;
    AscendC::GlobalTensor<int32_t> statusT;
    rowsT.SetGlobalBuffer(const_cast<__gm__ int32_t*>(rows), edges);
    colT.SetGlobalBuffer(const_cast<__gm__ int32_t*>(colInd), edges);
    rowPtrT.SetGlobalBuffer(rowPtr, rowsTotal + 1);
    statusT.SetGlobalBuffer(status, SPADD_ERROR_WORDS);

    const uint32_t blocks = LaunchBlocks();
    const uint32_t block = AscendC::GetBlockIdx();
    const int64_t begin = AlignedBoundary<kInt32Group>(rowsTotal, block, blocks);
    const int64_t end = AlignedBoundary<kInt32Group>(rowsTotal, block + 1, blocks);
    if (BuildRowPtr(rowsT, colT, rowPtrT, edges, rowsTotal, begin, end, tileBuf.Get<int32_t>())) {
        RaiseError(statusT, flagBuf.Get<int32_t>());
    }
}

extern "C" __global__ __aicore__ void spadd_count(__gm__ const int32_t* rowPtrA,
                                                 __gm__ const int32_t* colIndA,
                                                 __gm__ const int32_t* rowPtrB,
                                                 __gm__ const int32_t* colIndB,
                                                 __gm__ int32_t* counts, SpaddShape shape)
{
    using namespace opsgnn::spadd_a2;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tileBuf;
    pipe.InitBuffer(tileBuf, kInt32Group * sizeof(int32_t));

    AscendC::GlobalTensor<int32_t> rowPtrAT;
    AscendC::GlobalTensor<int32_t> rowPtrBT;
    AscendC::GlobalTensor<int32_t> countsT;
    rowPtrAT.SetGlobalBuffer(const_cast<__gm__ int32_t*>(rowPtrA), shape.rows + 1);
    rowPtrBT.SetGlobalBuffer(const_cast<__gm__ int32_t*>(rowPtrB), shape.rows + 1);
    countsT.SetGlobalBuffer(counts, shape.rows);

    const uint32_t blocks = LaunchBlocks();
    const uint32_t block = AscendC::GetBlockIdx();
    const int64_t begin = AlignedBoundary<kInt32Group>(shape.rows, block, blocks);
    const int64_t end = AlignedBoundary<kInt32Group>(shape.rows, block + 1, blocks);
    CountRows(rowPtrAT, colIndA, rowPtrBT, colIndB, countsT, begin, end,
              tileBuf.Get<int32_t>());
}

extern "C" __global__ __aicore__ void spadd_scan_local(__gm__ const int32_t* counts,
                                                       __gm__ int32_t* offsets,
                                                       __gm__ int32_t* chunkSums, int32_t count,
                                                       int32_t chunks)
{
    using namespace opsgnn::spadd_a2;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> countBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> offBuf;
    pipe.InitBuffer(countBuf, kScanTile * sizeof(int32_t));
    pipe.InitBuffer(offBuf, kScanTile * sizeof(int32_t));

    AscendC::GlobalTensor<int32_t> countsT;
    AscendC::GlobalTensor<int32_t> offsetsT;
    AscendC::GlobalTensor<int32_t> sumsT;
    countsT.SetGlobalBuffer(const_cast<__gm__ int32_t*>(counts), count);
    offsetsT.SetGlobalBuffer(offsets, count + 1);
    sumsT.SetGlobalBuffer(chunkSums, chunks * SPADD_CHUNK_SUM_STRIDE_INT32);
    ScanLocal(countsT, offsetsT, sumsT, count, chunks, countBuf.Get<int32_t>(),
              offBuf.Get<int32_t>());
}

extern "C" __global__ __aicore__ void spadd_scan_chunks(__gm__ const int32_t* chunkSums,
                                                        __gm__ int32_t* chunkPrefix,
                                                        __gm__ int32_t* offsets, int32_t count,
                                                        int32_t chunks)
{
    using namespace opsgnn::spadd_a2;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> prefixBuf;
    pipe.InitBuffer(prefixBuf, kScanTile * sizeof(int32_t));

    AscendC::GlobalTensor<int32_t> sumsT;
    AscendC::GlobalTensor<int32_t> prefixT;
    AscendC::GlobalTensor<int32_t> offsetsT;
    sumsT.SetGlobalBuffer(const_cast<__gm__ int32_t*>(chunkSums),
                          chunks * SPADD_CHUNK_SUM_STRIDE_INT32);
    prefixT.SetGlobalBuffer(chunkPrefix, chunks);
    offsetsT.SetGlobalBuffer(offsets, count + 1);
    ScanChunks(sumsT, prefixT, offsetsT, count, chunks, prefixBuf.Get<int32_t>());
}

extern "C" __global__ __aicore__ void spadd_scan_add(__gm__ int32_t* offsets,
                                                     __gm__ const int32_t* chunkPrefix,
                                                     int32_t count, int32_t chunks)
{
    using namespace opsgnn::spadd_a2;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> offBuf;
    pipe.InitBuffer(offBuf, kScanTile * sizeof(int32_t));

    AscendC::GlobalTensor<int32_t> offsetsT;
    AscendC::GlobalTensor<int32_t> prefixT;
    offsetsT.SetGlobalBuffer(offsets, count + 1);
    prefixT.SetGlobalBuffer(const_cast<__gm__ int32_t*>(chunkPrefix), chunks);
    ScanAdd(offsetsT, prefixT, count, chunks, offBuf.Get<int32_t>());
}

// Shared body of the two dtype variants of the merge launch.
template <typename T>
__aicore__ inline void MergeEntry(__gm__ const int32_t* rowPtrA, __gm__ const int32_t* colIndA,
                                  __gm__ const T* valA, __gm__ const int32_t* rowPtrB,
                                  __gm__ const int32_t* colIndB, __gm__ const T* valB,
                                  __gm__ const int32_t* rowPtrOut, __gm__ int64_t* indexC,
                                  __gm__ T* valueC, int32_t total, SpaddShape shape)
{
    using namespace opsgnn::spadd_a2;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> rowBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> colBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> valBuf;
    pipe.InitBuffer(rowBuf, kOutputGroup * sizeof(int64_t));
    pipe.InitBuffer(colBuf, kOutputGroup * sizeof(int64_t));
    pipe.InitBuffer(valBuf, kOutputGroup * sizeof(T));

    AscendC::GlobalTensor<int32_t> rowPtrAT;
    AscendC::GlobalTensor<int32_t> colIndAT;
    AscendC::GlobalTensor<T> valAT;
    AscendC::GlobalTensor<int32_t> rowPtrBT;
    AscendC::GlobalTensor<int32_t> colIndBT;
    AscendC::GlobalTensor<T> valBT;
    AscendC::GlobalTensor<int32_t> rowPtrOutT;
    AscendC::GlobalTensor<int64_t> indexT;
    AscendC::GlobalTensor<T> valueT;
    rowPtrAT.SetGlobalBuffer(const_cast<__gm__ int32_t*>(rowPtrA), shape.rows + 1);
    colIndAT.SetGlobalBuffer(const_cast<__gm__ int32_t*>(colIndA), shape.nnzA);
    valAT.SetGlobalBuffer(const_cast<__gm__ T*>(valA), shape.nnzA);
    rowPtrBT.SetGlobalBuffer(const_cast<__gm__ int32_t*>(rowPtrB), shape.rows + 1);
    colIndBT.SetGlobalBuffer(const_cast<__gm__ int32_t*>(colIndB), shape.nnzB);
    valBT.SetGlobalBuffer(const_cast<__gm__ T*>(valB), shape.nnzB);
    rowPtrOutT.SetGlobalBuffer(const_cast<__gm__ int32_t*>(rowPtrOut), shape.rows + 1);
    indexT.SetGlobalBuffer(indexC, static_cast<int64_t>(total) * 2);
    valueT.SetGlobalBuffer(valueC, total);

    const uint32_t blocks = LaunchBlocks();
    const uint32_t block = AscendC::GetBlockIdx();
    const int64_t begin = AlignedBoundary<kOutputGroup>(total, block, blocks);
    const int64_t end = AlignedBoundary<kOutputGroup>(total, block + 1, blocks);
    MergeRange<T>(rowPtrAT, colIndAT, valAT, rowPtrBT, colIndBT, valBT, rowPtrOutT, indexT, valueT,
                  shape.rows, total, shape.alpha, begin, end, rowBuf.Get<int64_t>(),
                  colBuf.Get<int64_t>(), valBuf.Get<T>());
}

extern "C" __global__ __aicore__ void spadd_merge_f32(
    __gm__ const int32_t* rowPtrA, __gm__ const int32_t* colIndA, __gm__ const float* valA,
    __gm__ const int32_t* rowPtrB, __gm__ const int32_t* colIndB, __gm__ const float* valB,
    __gm__ const int32_t* rowPtrOut, __gm__ int64_t* indexC, __gm__ float* valueC, int32_t total,
    SpaddShape shape)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    MergeEntry<float>(rowPtrA, colIndA, valA, rowPtrB, colIndB, valB, rowPtrOut, indexC, valueC,
                      total, shape);
}

extern "C" __global__ __aicore__ void spadd_merge_f16(
    __gm__ const int32_t* rowPtrA, __gm__ const int32_t* colIndA, __gm__ const half* valA,
    __gm__ const int32_t* rowPtrB, __gm__ const int32_t* colIndB, __gm__ const half* valB,
    __gm__ const int32_t* rowPtrOut, __gm__ int64_t* indexC, __gm__ half* valueC, int32_t total,
    SpaddShape shape)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    MergeEntry<half>(rowPtrA, colIndA, valA, rowPtrB, colIndB, valB, rowPtrOut, indexC, valueC,
                     total, shape);
}

namespace opsgnn {

aclError SpaddConvertIndices(const void* indexA, void* rowA32, void* colA32, const void* indexB,
                             void* rowB32, void* colB32, SpaddShape shape, void* status,
                             void* stream)
{
    const SpaddLaunch launch =
        SpaddPrepareLaunch(indexA, rowA32, colA32, indexB, rowB32, colB32, shape);
    if (!launch.valid) {
        return ACL_SUCCESS;
    }
    const uint32_t blocks = BlocksFor(static_cast<uint64_t>(shape.nnzA) + shape.nnzB);
    spadd_convert<<<blocks, nullptr, stream>>>(launch.baseA, launch.baseA + shape.nnzA,
                                               launch.baseB, launch.baseB + shape.nnzB,
                                               launch.rowA, launch.colA, launch.rowB, launch.colB,
                                               shape, static_cast<int32_t*>(status));
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

aclError SpaddBuildRowPtr(const void* rows, const void* colInd, void* rowPtr, int32_t side,
                          SpaddShape shape, void* status, void* stream)
{
    const int32_t edges = side == 0 ? shape.nnzA : shape.nnzB;
    if (shape.rows <= 0) {
        return ACL_SUCCESS;
    }
    const uint32_t blocks = BlocksFor(static_cast<uint64_t>(shape.rows));
    spadd_rowptr<<<blocks, nullptr, stream>>>(reinterpret_cast<const int32_t*>(rows),
                                              reinterpret_cast<const int32_t*>(colInd),
                                              reinterpret_cast<int32_t*>(rowPtr), edges, shape.rows,
                                              reinterpret_cast<int32_t*>(status));
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

aclError SpaddCountRows(const void* rowPtrA, const void* colIndA, const void* rowPtrB,
                        const void* colIndB, void* counts, SpaddShape shape, void* stream)
{
    if (shape.rows <= 0) {
        return ACL_SUCCESS;
    }
    const uint32_t blocks = BlocksFor(static_cast<uint64_t>(shape.rows));
    spadd_count<<<blocks, nullptr, stream>>>(
        reinterpret_cast<const int32_t*>(rowPtrA), reinterpret_cast<const int32_t*>(colIndA),
        reinterpret_cast<const int32_t*>(rowPtrB), reinterpret_cast<const int32_t*>(colIndB),
        reinterpret_cast<int32_t*>(counts), shape);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

aclError SpaddScanInt32(const void* counts, void* offsets, void* chunkSums, void* chunkPrefix,
                        int32_t count, void* stream)
{
    if (count <= 0) {
        return ACL_SUCCESS;
    }
    const int32_t chunks = ChunksOf(count);
    const uint32_t blocks = BlocksFor(static_cast<uint64_t>(chunks));
    spadd_scan_local<<<blocks, nullptr, stream>>>(reinterpret_cast<const int32_t*>(counts),
                                                  reinterpret_cast<int32_t*>(offsets),
                                                  reinterpret_cast<int32_t*>(chunkSums), count,
                                                  chunks);
    aclError launchStatus = aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    if (launchStatus != ACL_SUCCESS) {
        return launchStatus;
    }
    spadd_scan_chunks<<<1, nullptr, stream>>>(reinterpret_cast<const int32_t*>(chunkSums),
                                              reinterpret_cast<int32_t*>(chunkPrefix),
                                              reinterpret_cast<int32_t*>(offsets), count, chunks);
    launchStatus = aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    if (launchStatus != ACL_SUCCESS) {
        return launchStatus;
    }
    spadd_scan_add<<<blocks, nullptr, stream>>>(reinterpret_cast<int32_t*>(offsets),
                                                reinterpret_cast<const int32_t*>(chunkPrefix), count,
                                                chunks);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

aclError SpaddMergeRows(const void* rowPtrA, const void* colIndA, const void* valA,
                        const void* rowPtrB, const void* colIndB, const void* valB,
                        const void* rowPtrOut, void* indexC, void* valueC, int32_t total,
                        SpaddShape shape, void* stream)
{
    if (shape.rows <= 0 || total <= 0) {
        return ACL_SUCCESS;
    }
    const uint32_t blocks = BlocksFor(static_cast<uint64_t>(total));
    if (shape.dtype == 0) {
        spadd_merge_f32<<<blocks, nullptr, stream>>>(
            reinterpret_cast<const int32_t*>(rowPtrA), reinterpret_cast<const int32_t*>(colIndA),
            reinterpret_cast<const float*>(valA), reinterpret_cast<const int32_t*>(rowPtrB),
            reinterpret_cast<const int32_t*>(colIndB), reinterpret_cast<const float*>(valB),
            reinterpret_cast<const int32_t*>(rowPtrOut), reinterpret_cast<int64_t*>(indexC),
            reinterpret_cast<float*>(valueC), total, shape);
    } else {
        spadd_merge_f16<<<blocks, nullptr, stream>>>(
            reinterpret_cast<const int32_t*>(rowPtrA), reinterpret_cast<const int32_t*>(colIndA),
            reinterpret_cast<const half*>(valA), reinterpret_cast<const int32_t*>(rowPtrB),
            reinterpret_cast<const int32_t*>(colIndB), reinterpret_cast<const half*>(valB),
            reinterpret_cast<const int32_t*>(rowPtrOut), reinterpret_cast<int64_t*>(indexC),
            reinterpret_cast<half*>(valueC), total, shape);
    }
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

}  // namespace opsgnn

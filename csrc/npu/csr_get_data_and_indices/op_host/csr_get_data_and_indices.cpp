/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "csr_get_data_and_indices/op_host/csr_get_data_and_indices.h"

#include "csr_get_data_and_indices/op_kernel/common/csr_get_data_and_indices_launch.h"

#include <algorithm>
#include <cstdint>
#include <limits>

#include "c10/core/DeviceGuard.h"
#include "common/aiv_launch_utils.h"
#include "common/csr_lookup_host.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace opsgnn {
namespace {

const char* const API_NAME = "csr_get_data_and_indices";

// The CSR point-query operators share their host validation, value-spec and
// staging helpers; the operator name below keeps the error messages explicit.
using csr_lookup::CheckCsrMetadata;
using csr_lookup::CheckInputs;
using csr_lookup::ContiguousInputs;
using csr_lookup::MakeContiguous;
using csr_lookup::ResolveValue;
using csr_lookup::ValueSpec;

template <typename IdxT>
void LaunchCountWidth(uint32_t blocks, aclrtStream stream, const ContiguousInputs& inputs,
                      int64_t* lengths, torch::Tensor& laneSums, int64_t count,
                      int64_t numRows, int64_t rowStride, int64_t colStride)
{
    LaunchCsrGetDataAndIndicesCount<IdxT>(
        blocks, stream, inputs.bounds.data_ptr<IdxT>(), inputs.columns.data_ptr<IdxT>(),
        inputs.rowIds.data_ptr<IdxT>(), inputs.colIds.data_ptr<IdxT>(),
        lengths, laneSums.data_ptr<int64_t>(), static_cast<uint32_t>(count),
        static_cast<uint32_t>(numRows), static_cast<uint32_t>(rowStride),
        static_cast<uint32_t>(colStride));
}

// Width dispatch of the copy pass: the value type only fixes the element width,
// because the values themselves are opaque bit patterns all the way to `out`.
template <typename IdxT>
void LaunchCopyWidth(uint32_t blocks, aclrtStream stream, const ContiguousInputs& inputs,
                     const ValueSpec& value, torch::Tensor& outEdge, torch::Tensor& outData,
                     const int64_t* lengths, torch::Tensor& laneBases, int64_t count,
                     int64_t numRows, int64_t rowStride, int64_t colStride, int64_t outElems)
{
    const void* dataPtr = value.hasData ? inputs.values->data_ptr() : nullptr;
    switch (value.bytes) {
        case 1:
            LaunchCsrGetDataAndIndicesCopy<IdxT, uint8_t>(
                blocks, stream, inputs.bounds.data_ptr<IdxT>(), inputs.columns.data_ptr<IdxT>(),
                inputs.rowIds.data_ptr<IdxT>(), inputs.colIds.data_ptr<IdxT>(),
                lengths, laneBases.data_ptr<int64_t>(), dataPtr,
                outEdge.data_ptr(), outData.data_ptr(), static_cast<uint32_t>(count),
                static_cast<uint32_t>(numRows), static_cast<uint32_t>(rowStride),
                static_cast<uint32_t>(colStride), value.hasData ? 1U : 0U,
                static_cast<uint32_t>(outElems));
            break;
        case 2:
            LaunchCsrGetDataAndIndicesCopy<IdxT, uint16_t>(
                blocks, stream, inputs.bounds.data_ptr<IdxT>(), inputs.columns.data_ptr<IdxT>(),
                inputs.rowIds.data_ptr<IdxT>(), inputs.colIds.data_ptr<IdxT>(),
                lengths, laneBases.data_ptr<int64_t>(), dataPtr,
                outEdge.data_ptr(), outData.data_ptr(), static_cast<uint32_t>(count),
                static_cast<uint32_t>(numRows), static_cast<uint32_t>(rowStride),
                static_cast<uint32_t>(colStride), value.hasData ? 1U : 0U,
                static_cast<uint32_t>(outElems));
            break;
        case 4:
            LaunchCsrGetDataAndIndicesCopy<IdxT, uint32_t>(
                blocks, stream, inputs.bounds.data_ptr<IdxT>(), inputs.columns.data_ptr<IdxT>(),
                inputs.rowIds.data_ptr<IdxT>(), inputs.colIds.data_ptr<IdxT>(),
                lengths, laneBases.data_ptr<int64_t>(), dataPtr,
                outEdge.data_ptr(), outData.data_ptr(), static_cast<uint32_t>(count),
                static_cast<uint32_t>(numRows), static_cast<uint32_t>(rowStride),
                static_cast<uint32_t>(colStride), value.hasData ? 1U : 0U,
                static_cast<uint32_t>(outElems));
            break;
        case 8:
            LaunchCsrGetDataAndIndicesCopy<IdxT, uint64_t>(
                blocks, stream, inputs.bounds.data_ptr<IdxT>(), inputs.columns.data_ptr<IdxT>(),
                inputs.rowIds.data_ptr<IdxT>(), inputs.colIds.data_ptr<IdxT>(),
                lengths, laneBases.data_ptr<int64_t>(), dataPtr,
                outEdge.data_ptr(), outData.data_ptr(), static_cast<uint32_t>(count),
                static_cast<uint32_t>(numRows), static_cast<uint32_t>(rowStride),
                static_cast<uint32_t>(colStride), value.hasData ? 1U : 0U,
                static_cast<uint32_t>(outElems));
            break;
        default:
            TORCH_CHECK(false, API_NAME, ": unsupported data element size ", value.bytes,
                        " bytes; expected 1, 2, 4 or 8");
    }
}

// Three device passes: the per-query match counts, the per-lane output bases and
// the materialization of the pairs. The output length is only known after the
// lane sums are scanned, so the routine reads that total back once and sizes both
// results itself.
std::tuple<torch::Tensor, torch::Tensor> RunDevicePasses(const torch::Tensor& indices,
                                                         const ContiguousInputs& inputs,
                                                         const ValueSpec& value,
                                                         aclrtStream stream, uint32_t blocks,
                                                         int64_t lanes, int64_t count,
                                                         int64_t numRows, int64_t rowStride,
                                                         int64_t colStride)
{
    const auto scratchOptions = indices.options().dtype(at::kLong);
    // The scratch arrays live in this frame while the three launches are still
    // running: the only read-back is the output length, so they are released right
    // after the copy launch and reused by later calls. That is safe because the
    // caching allocator hands a freed block back only to work queued on the same
    // stream, and every launch here runs on the stream of this call; a caller that
    // switches streams must synchronize first.
    //
    // arch35 needs both halves: [0, count) is the match count of every query and
    // [count, 2 * count) the offset of the query inside its lane. arch22 places a
    // query through the base of its block and reads neither half, so it passes no
    // buffer at all.
#ifdef OPSGNN_DAV_2201
    int64_t* lengthsPtr = nullptr;
#else
    auto lengths = torch::empty({2 * count}, scratchOptions);
    int64_t* lengthsPtr = lengths.data_ptr<int64_t>();
#endif
    auto laneSums = torch::empty({lanes}, scratchOptions);
    auto laneBases = torch::empty({lanes}, scratchOptions);
    auto total = torch::empty({1}, scratchOptions);

    const bool intIndex = indices.scalar_type() == at::kInt;
    if (intIndex) {
        LaunchCountWidth<int32_t>(blocks, stream, inputs, lengthsPtr, laneSums, count, numRows,
                                  rowStride, colStride);
    } else {
        LaunchCountWidth<int64_t>(blocks, stream, inputs, lengthsPtr, laneSums, count, numRows,
                                  rowStride, colStride);
    }
    LaunchCsrGetDataAndIndicesBases(1, stream, laneSums.data_ptr<int64_t>(),
                                    laneBases.data_ptr<int64_t>(), total.data_ptr<int64_t>(),
                                    static_cast<uint32_t>(lanes));
    // The exact output length is only known once the match counts are summed, so
    // both results are sized from a single device read-back before the copy pass.
    const int64_t numElements = total.item<int64_t>();
    TORCH_CHECK(numElements >= 0, API_NAME, ": the queries expand to ", numElements,
                " entries, which is not a valid output length");
    TORCH_CHECK(numElements <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
                API_NAME, ": the queries expand to ", numElements,
                " entries, which exceeds the 32-bit kernel arguments");
    auto outEdge = torch::empty({numElements}, indices.options());
    auto outData = torch::empty({numElements}, indices.options().dtype(value.dtype));
    if (numElements == 0) {
        return std::make_tuple(outEdge, outData);
    }
    if (intIndex) {
        LaunchCopyWidth<int32_t>(blocks, stream, inputs, value, outEdge, outData, lengthsPtr,
                                 laneBases, count, numRows, rowStride, colStride, numElements);
    } else {
        LaunchCopyWidth<int64_t>(blocks, stream, inputs, value, outEdge, outData, lengthsPtr,
                                 laneBases, count, numRows, rowStride, colStride, numElements);
    }
    return std::make_tuple(outEdge, outData);
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> CsrGetDataAndIndices(
    const torch::Tensor& indptr, const torch::Tensor& indices, const torch::Tensor& rows,
    const torch::Tensor& cols, const std::optional<torch::Tensor>& data)
{
    CheckInputs(indptr, indices, rows, cols, API_NAME);
    const int64_t rowLen = rows.numel();
    const int64_t colLen = cols.numel();
    TORCH_CHECK(rowLen == colLen || rowLen == 1 || colLen == 1, API_NAME,
                ": rows and cols must have the same length, or one side must hold a single id, got ",
                rowLen, " and ", colLen);
    const ValueSpec value = ResolveValue(data, indices, API_NAME);
    const int64_t count = (rowLen == 0 || colLen == 0) ? 0 : std::max(rowLen, colLen);
    TORCH_CHECK(count <= std::numeric_limits<uint32_t>::max(), API_NAME,
                ": the query list is too long for the 32-bit kernel arguments");
    // The device scan accumulates the match total in int64: every query can match
    // at most indices.numel() entries, so count * nnz bounds that sum. Reject the
    // inputs whose bound does not fit before any kernel runs, so the per-lane sums
    // and the lane scan stay defined instead of wrapping around.
    const int64_t nnz = indices.numel();
    TORCH_CHECK(nnz == 0 || count <= std::numeric_limits<int64_t>::max() / nnz, API_NAME,
                ": the queries can match up to ", count, " * ", nnz,
                " entries, which overflows the 64-bit match counters");

    c10::DeviceGuard guard(indices.device());
    CheckCsrMetadata(indptr, indices, API_NAME);

    const int64_t numRows = indptr.numel() - 1;
    if (count == 0 || numRows == 0 || indices.numel() == 0) {
        return std::make_tuple(torch::empty({0}, indices.options()),
                               torch::empty({0}, indices.options().dtype(value.dtype)));
    }

    const auto stream = c10_npu::getCurrentNPUStream(indices.get_device()).stream();
    const ContiguousInputs inputs = MakeContiguous(indptr, indices, rows, cols, value);
    const int64_t rowStride = (rowLen == 1 && colLen != 1) ? 0 : 1;
    const int64_t colStride = (colLen == 1 && rowLen != 1) ? 0 : 1;
    // A non-contiguous input is copied into a temporary; wait for that copy
    // before the kernels read it. On this stack the copy is not always ordered
    // against a launch on the same stream.
    if (inputs.copied) {
        c10_npu::npuSynchronizeDevice();
    }

#ifdef OPSGNN_DAV_2201
    // arch22 gives every AIV a stripe of the queries, so the query count sizes the
    // grid, and it publishes one match sum per AIV.
    const uint32_t blocks = ops_gnn::sparse::ResolveAivCoreNum(static_cast<uint32_t>(count));
    const int64_t lanes = static_cast<int64_t>(blocks);
#else
    // arch35 stripes both the count and the copy pass by query and publishes one
    // match sum per SIMT lane, so the query count sizes the grid.
    const uint32_t blocks = ops_gnn::sparse::ResolveAivCoreNum(
        static_cast<uint32_t>(std::min<int64_t>(count, std::numeric_limits<uint32_t>::max())));
    const int64_t lanes = static_cast<int64_t>(blocks) * CSR_GET_DATA_AND_INDICES_SIMT_THREADS;
#endif
    auto result = RunDevicePasses(indices, inputs, value, stream, blocks, lanes, count, numRows,
                                  rowStride, colStride);
    // The scratch arrays and any contiguous copy belong to this scope, and the
    // launches are asynchronous, so wait before they are released.
    if (inputs.copied) {
        c10_npu::npuSynchronizeDevice();
    }
    return result;
}

}  // namespace opsgnn

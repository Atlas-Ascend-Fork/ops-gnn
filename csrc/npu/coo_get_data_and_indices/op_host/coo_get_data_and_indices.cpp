/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "coo_get_data_and_indices/op_host/coo_get_data_and_indices.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include <acl/acl.h>
#include <c10/core/DeviceType.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include "coo_get_data_and_indices/op_kernel/arch22/coo_get_data_and_indices.h"

namespace opsgnn {

namespace {

const char* const kApi = "coo_get_data_and_indices";

bool IsIndexDtype(const torch::Tensor& tensor)
{
    return tensor.scalar_type() == at::kInt || tensor.scalar_type() == at::kLong;
}

void CheckIndexTensor(const torch::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.defined(), kApi, ": ", name, " must be defined");
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1, kApi, ": ", name, " must be an NPU tensor");
    TORCH_CHECK(tensor.dim() == 1, kApi, ": ", name, " must be 1-D");
    TORCH_CHECK(IsIndexDtype(tensor), kApi, ": ", name, " must be int32 or int64");
}

torch::Tensor AsContiguous(const torch::Tensor& tensor)
{
    return tensor.is_contiguous() ? tensor : tensor.contiguous();
}

struct CooGetDataAndIndicesInfo {
    int64_t nnz = 0;
    int64_t numQueries = 0;
    int64_t rowStride = 1;
    int64_t colStride = 1;
    bool hasData = false;
    bool is64 = false;
};

CooGetDataAndIndicesInfo InspectInputs(const torch::Tensor& row, const torch::Tensor& col,
                                       const torch::Tensor& rows, const torch::Tensor& cols,
                                       const c10::optional<torch::Tensor>& data)
{
    CheckIndexTensor(row, "row");
    CheckIndexTensor(col, "col");
    CheckIndexTensor(rows, "rows");
    CheckIndexTensor(cols, "cols");

    const auto indexType = row.scalar_type();
    TORCH_CHECK(col.scalar_type() == indexType && rows.scalar_type() == indexType && cols.scalar_type() == indexType,
                kApi, ": row, col, rows and cols must share one integer dtype");
    TORCH_CHECK(row.device() == col.device() && row.device() == rows.device() && row.device() == cols.device(), kApi,
                ": row, col, rows and cols must be on the same NPU");

    const int64_t nnz = row.numel();
    TORCH_CHECK(col.numel() == nnz, kApi, ": row and col must have the same length, got ", nnz, " and ", col.numel());
    TORCH_CHECK(nnz <= std::numeric_limits<int32_t>::max(), kApi, ": the edge count must not exceed ",
                std::numeric_limits<int32_t>::max());

    const int64_t rowLen = rows.numel();
    const int64_t colLen = cols.numel();
    TORCH_CHECK(rowLen == colLen || rowLen == 1 || colLen == 1, kApi,
                ": rows and cols must have the same length or either one may broadcast, got ", rowLen, " and ", colLen);
    // A size-1 side only broadcasts against a non-empty side: an empty side with
    // a non-empty one would read past the empty array, so reject it explicitly.
    TORCH_CHECK((rowLen == 0) == (colLen == 0), kApi, ": rows and cols must both be empty or both be non-empty, got ",
                rowLen, " and ", colLen);

    const int64_t numQueries = std::max(rowLen, colLen);
    TORCH_CHECK(numQueries <= std::numeric_limits<int32_t>::max(), kApi, ": the query count must not exceed ",
                std::numeric_limits<int32_t>::max());

    bool hasData = false;
    if (data.has_value() && data->defined()) {
        CheckIndexTensor(*data, "data");
        TORCH_CHECK(data->device() == row.device(), kApi, ": data must be on the same NPU as row and col");
        TORCH_CHECK(data->scalar_type() == indexType, kApi, ": data dtype must match row and col");
        TORCH_CHECK(data->numel() == nnz || data->numel() == 0, kApi, ": data must hold one value per edge, expected ",
                    nnz, " got ", data->numel());
        // DGL treats empty data as "no data"; fall back to the edge index.
        hasData = data->numel() > 0;
    }

    return CooGetDataAndIndicesInfo{nnz, numQueries, rowLen == 1 && colLen != 1 ? 0 : 1,
                                    colLen == 1 && rowLen != 1 ? 0 : 1, hasData, indexType == at::kLong};
}


struct CountScanResult {
    torch::Tensor scratch;
    int32_t* offsets = nullptr;
    uint64_t total = 0;
};

// Run the count pass, scan its per-block counts on the host and upload the
// scanned offsets into the same device scratch buffer. The caller keeps the
// returned tensor alive until the scatter launch.
CountScanResult RunCountAndScan(const torch::Tensor& options, const void* row, const void* col, const void* rows,
                                const void* cols, const CooGetDataAndIndicesInfo& info, aclrtStream stream)
{
    const uint32_t blocks = CooGetDataAndIndicesBlockCount(info.numQueries, info.nnz);
    const uint32_t stride = kCooGetDataAndIndicesScratchStride;
    // [0, blocks*stride) holds per-block counts, [blocks*stride, ...) the offsets.
    // Each block owns one 64-byte cache line of the count region.
    const int64_t scratchWords = static_cast<int64_t>(blocks) * stride;
    CountScanResult result;
    result.scratch = torch::empty({scratchWords * 2}, options.options().dtype(at::kInt));
    CooGetDataAndIndicesCount(row, col, rows, cols, result.scratch.data_ptr(), info.nnz, info.numQueries,
                              info.rowStride, info.colStride, info.is64, stream);
    // The host scan below reads the counts, so the count pass must complete first
    // (same pattern as coo_to_csr).
    TORCH_CHECK(aclrtSynchronizeStream(stream) == ACL_SUCCESS, kApi, ": count pass synchronisation failed");
    const size_t countBytes = static_cast<size_t>(scratchWords) * sizeof(int32_t);
    std::vector<int32_t> rawCounts(scratchWords);
    TORCH_CHECK(aclrtMemcpy(rawCounts.data(), countBytes, result.scratch.data_ptr(), countBytes,
                           ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
                kApi, ": count read-back failed");
    std::vector<int32_t> offsets(scratchWords, 0);
    for (uint32_t block = 0; block < blocks; ++block) {
        const int32_t count = rawCounts[block * stride];
        TORCH_CHECK(count >= 0, kApi, ": negative match count in block ", block);
        offsets[block * stride] = static_cast<int32_t>(result.total);
        result.total += static_cast<uint64_t>(static_cast<uint32_t>(count));
    }
    TORCH_CHECK(result.total <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()), kApi,
                ": the matched entry count must not exceed ", std::numeric_limits<int32_t>::max());
    result.offsets = static_cast<int32_t*>(result.scratch.data_ptr()) + scratchWords;
    TORCH_CHECK(aclrtMemcpy(result.offsets, countBytes, offsets.data(), countBytes, ACL_MEMCPY_HOST_TO_DEVICE) ==
                    ACL_SUCCESS,
                kApi, ": offset upload failed");
    return result;
}

}  // namespace

// Validate inputs, run count + host scan, then scatter every match on the current NPU stream.
std::vector<torch::Tensor> coo_get_data_and_indices(const torch::Tensor& row, const torch::Tensor& col,
                                                    const torch::Tensor& rows, const torch::Tensor& cols,
                                                    const c10::optional<torch::Tensor>& data)
{
    const CooGetDataAndIndicesInfo info = InspectInputs(row, col, rows, cols, data);

    c10_npu::OptionalNPUGuard deviceGuard(row.device());
    if (info.numQueries == 0 || info.nnz == 0) {
        return {torch::empty({0}, rows.options()), torch::empty({0}, rows.options()),
                torch::empty({0}, rows.options())};
    }

    const torch::Tensor rowContiguous = AsContiguous(row);
    const torch::Tensor colContiguous = AsContiguous(col);
    const torch::Tensor rowsContiguous = AsContiguous(rows);
    const torch::Tensor colsContiguous = AsContiguous(cols);
    torch::Tensor dataContiguous;
    const void* dataPtr = nullptr;
    if (info.hasData) {
        dataContiguous = AsContiguous(*data);
        dataPtr = dataContiguous.data_ptr();
    }

    auto stream = c10_npu::getCurrentNPUStream(row.device().index());
    const CountScanResult scan = RunCountAndScan(row, rowContiguous.data_ptr(), colContiguous.data_ptr(),
                                                 rowsContiguous.data_ptr(), colsContiguous.data_ptr(), info, stream);

    const int64_t totalEntries = static_cast<int64_t>(scan.total);
    auto outRows = torch::empty({totalEntries}, row.options());
    auto outCols = torch::empty({totalEntries}, row.options());
    auto outData = torch::empty({totalEntries}, row.options());
    if (totalEntries == 0) {
        return {outRows, outCols, outData};
    }

    CooGetDataAndIndicesScatter(rowContiguous.data_ptr(), colContiguous.data_ptr(),
                                info.hasData ? dataPtr : rowContiguous.data_ptr(), rowsContiguous.data_ptr(),
                                colsContiguous.data_ptr(), outRows.data_ptr(), outCols.data_ptr(),
                                outData.data_ptr(), scan.offsets, info.nnz, info.numQueries, info.rowStride,
                                info.colStride, info.hasData ? 1 : 0, totalEntries, info.is64, stream);
    return {outRows, outCols, outData};
}

}  // namespace opsgnn

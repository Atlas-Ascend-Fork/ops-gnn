/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cstdint>
#include <limits>

#include <c10/core/DeviceType.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include "coo_is_nonzero/op_host/coo_is_nonzero.h"
#include "coo_is_nonzero/op_kernel/arch22/coo_is_nonzero.h"

namespace opsgnn {

namespace {

const char* const kApi = "coo_is_nonzero";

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

struct CooIsNonzeroInfo {
    int64_t nnz = 0;
    int64_t numQueries = 0;
    int64_t rowStride = 1;
    int64_t colStride = 1;
    bool is64 = false;
};

CooIsNonzeroInfo InspectInputs(const torch::Tensor& row, const torch::Tensor& col, const torch::Tensor& rows,
                               const torch::Tensor& cols)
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
    TORCH_CHECK((rowLen == 0) == (colLen == 0), kApi, ": rows and cols must both be empty or both be non-empty, got ",
                rowLen, " and ", colLen);

    const int64_t numQueries = std::max(rowLen, colLen);
    TORCH_CHECK(numQueries <= std::numeric_limits<int32_t>::max(), kApi, ": the query count must not exceed ",
                std::numeric_limits<int32_t>::max());

    return CooIsNonzeroInfo{nnz, numQueries, rowLen == 1 && colLen != 1 ? 0 : 1,
                            colLen == 1 && rowLen != 1 ? 0 : 1, indexType == at::kLong};
}

}  // namespace

// Validate inputs, allocate the output and launch on the current NPU stream.
torch::Tensor coo_is_nonzero(const torch::Tensor& row, const torch::Tensor& col, const torch::Tensor& rows,
                             const torch::Tensor& cols)
{
    const CooIsNonzeroInfo info = InspectInputs(row, col, rows, cols);

    c10_npu::OptionalNPUGuard deviceGuard(row.device());
    auto out = torch::empty({info.numQueries}, rows.options());
    if (info.numQueries == 0) {
        return out;
    }

    const torch::Tensor rowContiguous = AsContiguous(row);
    const torch::Tensor colContiguous = AsContiguous(col);
    const torch::Tensor rowsContiguous = AsContiguous(rows);
    const torch::Tensor colsContiguous = AsContiguous(cols);

    auto stream = c10_npu::getCurrentNPUStream(row.device().index());
    CooIsNonzero(rowContiguous.data_ptr(), colContiguous.data_ptr(), rowsContiguous.data_ptr(),
                 colsContiguous.data_ptr(), out.data_ptr(), info.nnz, info.numQueries, info.rowStride,
                 info.colStride, info.is64, stream);
    return out;
}

}  // namespace opsgnn

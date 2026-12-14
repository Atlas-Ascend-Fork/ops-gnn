/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "csr_get_row_nnz/op_host/csr_get_row_nnz.h"

#include "csr_get_row_nnz/op_kernel/common/csr_get_row_nnz_launch.h"

#include <cstdint>
#include <limits>

#include "c10/core/DeviceGuard.h"
#include "common/aiv_launch_utils.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace opsgnn {
namespace {

const char* const API_NAME = "csr_get_row_nnz";

bool IsIndexDtype(const torch::Tensor& tensor)
{
    return tensor.scalar_type() == at::kInt || tensor.scalar_type() == at::kLong;
}

void CheckInputs(const torch::Tensor& indptr, const torch::Tensor& rows)
{
    TORCH_CHECK(indptr.dim() == 1, API_NAME, ": indptr must be a 1-D tensor");
    TORCH_CHECK(rows.dim() == 1, API_NAME, ": rows must be a 1-D tensor");
    TORCH_CHECK(IsIndexDtype(indptr) && indptr.scalar_type() == rows.scalar_type(), API_NAME,
                ": indptr and rows must share one int32 or int64 dtype");
    TORCH_CHECK(indptr.device().type() == c10::DeviceType::PrivateUse1, API_NAME,
                ": indptr must be on the NPU device");
    TORCH_CHECK(indptr.device() == rows.device(), API_NAME,
                ": indptr and rows must be on the same NPU device");
    TORCH_CHECK(indptr.numel() >= 1, API_NAME, ": indptr must hold at least one boundary");
    const int64_t num_rows = indptr.numel() - 1;
    TORCH_CHECK(num_rows <= std::numeric_limits<uint32_t>::max(), API_NAME,
                ": the matrix has too many rows for the 32-bit kernel tiling");
    TORCH_CHECK(rows.numel() <= std::numeric_limits<uint32_t>::max(), API_NAME,
                ": len(rows) exceeds the 32-bit kernel tiling");
}

}  // namespace

torch::Tensor CsrGetRowNnz(const torch::Tensor& indptr, const torch::Tensor& rows)
{
    CheckInputs(indptr, rows);
    c10::DeviceGuard guard(indptr.device());
    auto stream = c10_npu::getCurrentNPUStream(indptr.get_device()).stream();

    auto boundaries = indptr.contiguous();
    auto row_ids = rows.contiguous();
    auto result = torch::empty_like(row_ids);
    if (row_ids.numel() == 0) {
        return result;
    }
    if (boundaries.data_ptr() != indptr.data_ptr() || row_ids.data_ptr() != rows.data_ptr()) {
        // The raw AscendC launch is invisible to PyTorch's copy machinery, so an
        // implicit strided copy has to land before the kernel reads it.
        c10_npu::npuSynchronizeDevice();
    }

    const uint32_t count = static_cast<uint32_t>(row_ids.numel());
    const uint32_t num_rows = static_cast<uint32_t>(boundaries.numel() - 1);
    const uint32_t blocks = ops_gnn::sparse::ResolveAivCoreNum(count);
    if (row_ids.scalar_type() == at::kInt) {
        LaunchCsrGetRowNnz<int32_t>(blocks, stream, boundaries.data_ptr<int32_t>(),
                                    row_ids.data_ptr<int32_t>(), result.data_ptr<int32_t>(),
                                    count, num_rows);
    } else {
        LaunchCsrGetRowNnz<int64_t>(blocks, stream, boundaries.data_ptr<int64_t>(),
                                    row_ids.data_ptr<int64_t>(), result.data_ptr<int64_t>(),
                                    count, num_rows);
    }
    return result;
}

}  // namespace opsgnn

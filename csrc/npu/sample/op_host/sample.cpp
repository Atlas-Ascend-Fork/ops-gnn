/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sample.h"
#include "sample/op_kernel/common/sample_launch.h"

#include <algorithm>
#include <climits>
#include <cstdint>

#include <c10/core/DeviceGuard.h>
#include "tiling/platform/platform_ascendc.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace opsgnn {
namespace {

constexpr const char* kApi = "sample";
constexpr int64_t kMaxExtent = static_cast<int64_t>(INT32_MAX);
constexpr int64_t kMinRowsPerCoreA2 = 64;

struct SamplePrepared {
    c10::DeviceIndex device_index = 0;
    torch::Tensor rowptr;
    torch::Tensor col;
    torch::Tensor subset;
    int64_t num_nodes = 0;
    int64_t num_edges = 0;
    int64_t num_rows = 0;
    bool has_subset = false;
};

bool IsIndexDtype(const torch::Tensor& tensor)
{
    return tensor.scalar_type() == at::kInt || tensor.scalar_type() == at::kLong;
}

torch::Tensor AsContiguous(const torch::Tensor& tensor)
{
    return tensor.is_contiguous() ? tensor : tensor.contiguous();
}

void CheckVector(const torch::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.defined(), kApi, ": ", name, " must be defined");
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1, kApi, ": ", name,
                " must be an NPU tensor");
    TORCH_CHECK(tensor.dim() == 1, kApi, ": ", name, " must be one-dimensional");
    TORCH_CHECK(IsIndexDtype(tensor), kApi, ": ", name, " must have dtype int32 or int64");
}

void CheckInputs(const torch::Tensor& rowptr, const torch::Tensor& col,
                 const std::optional<torch::Tensor>& subset, int64_t num_neighbors)
{
    CheckVector(rowptr, "rowptr");
    CheckVector(col, "col");
    TORCH_CHECK(col.device() == rowptr.device(), kApi,
                ": rowptr and col must share one NPU device");
    TORCH_CHECK(col.scalar_type() == rowptr.scalar_type(), kApi,
                ": rowptr and col must have the same dtype");
    TORCH_CHECK(rowptr.numel() >= 1, kApi, ": rowptr must contain at least one element");
    TORCH_CHECK(rowptr.numel() - 1 <= kMaxExtent, kApi, ": node count exceeds int32 range");
    TORCH_CHECK(col.numel() <= kMaxExtent, kApi, ": edge count exceeds int32 range");
    TORCH_CHECK(num_neighbors >= 0 && num_neighbors <= kMaxExtent, kApi,
                ": num_neighbors must be in [0, ", kMaxExtent, "]");
    if (!subset.has_value() || !subset->defined()) {
        return;
    }
    CheckVector(*subset, "subset");
    TORCH_CHECK(subset->device() == rowptr.device(), kApi,
                ": subset must be on the same NPU as rowptr");
    TORCH_CHECK(subset->scalar_type() == rowptr.scalar_type(), kApi,
                ": subset dtype must match rowptr");
    TORCH_CHECK(subset->numel() <= kMaxExtent, kApi, ": subset size exceeds int32 range");
}

SamplePrepared Prepare(const torch::Tensor& rowptr, const torch::Tensor& col,
                       const std::optional<torch::Tensor>& subset, int64_t num_neighbors)
{
    CheckInputs(rowptr, col, subset, num_neighbors);
    SamplePrepared prep;
    prep.device_index = rowptr.device().index();
    prep.rowptr = AsContiguous(rowptr);
    prep.col = AsContiguous(col);
    prep.num_nodes = prep.rowptr.numel() - 1;
    prep.num_edges = prep.col.numel();
    prep.has_subset = subset.has_value() && subset->defined();
    if (prep.has_subset) {
        prep.subset = AsContiguous(*subset);
        prep.num_rows = prep.subset.numel();
    } else {
        prep.num_rows = prep.num_nodes;
    }
    return prep;
}

uint32_t QueryCores()
{
    const auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform != nullptr, kApi, ": platform information unavailable");
    const uint32_t cores = platform->GetCoreNumAiv();
    return cores == 0 ? 1u : cores;
}

aclrtStream GetStream(c10::DeviceIndex device_index)
{
    const aclrtStream stream = c10_npu::getCurrentNPUStream(device_index).stream(true);
    TORCH_CHECK(stream != nullptr, kApi, ": a valid current NPU stream is required");
    return stream;
}

}  // namespace

torch::Tensor sample_npu(const torch::Tensor& rowptr, const torch::Tensor& col,
                         int64_t num_neighbors, const std::optional<torch::Tensor>& subset,
                         uint32_t seed)
{
    const c10::DeviceGuard device_guard(rowptr.device());
    const SamplePrepared prep = Prepare(rowptr, col, subset, num_neighbors);
    auto out = at::empty({prep.num_rows, num_neighbors}, prep.col.options());
    if (prep.num_rows == 0 || num_neighbors == 0) {
        return out;
    }
    const uint32_t n32 = static_cast<uint32_t>(prep.num_nodes);
    const uint32_t e32 = static_cast<uint32_t>(prep.num_edges);
    const uint32_t q32 = static_cast<uint32_t>(prep.num_rows);
    const uint32_t k32 = static_cast<uint32_t>(num_neighbors);
    const bool wide = prep.rowptr.scalar_type() == at::kLong;
    const void* subset_ptr = prep.has_subset ? prep.subset.data_ptr() : nullptr;
    const aclrtStream stream = GetStream(prep.device_index);
    const uint32_t cores = QueryCores();
#ifdef OPSGNN_DAV_2201
    const uint64_t row_groups = (static_cast<uint64_t>(prep.num_rows) + kMinRowsPerCoreA2 - 1) /
                                kMinRowsPerCoreA2;
    const uint32_t blocks = static_cast<uint32_t>(std::min<uint64_t>(cores, std::max<uint64_t>(1, row_groups)));
#else
    const uint64_t total = static_cast<uint64_t>(q32) * static_cast<uint64_t>(k32);
    const uint64_t thread_groups = (total + 255) / 256;
    const uint32_t blocks = static_cast<uint32_t>(std::min<uint64_t>(cores, std::max<uint64_t>(1, thread_groups)));
#endif
    LaunchSample(prep.rowptr.data_ptr(), prep.col.data_ptr(), subset_ptr, out.data_ptr(),
                 n32, e32, q32, k32, prep.has_subset, seed, wide, blocks, stream);
    return out;
}

}  // namespace opsgnn

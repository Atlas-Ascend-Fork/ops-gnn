/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "update_grad_minmax.h"

#include <algorithm>
#include <cstdint>
#include <limits>

#include "tiling/platform/platform_ascendc.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "update_grad_minmax/op_kernel/arch22/update_grad_minmax.h"

namespace opsgnn {

namespace {

constexpr int64_t kMaxRank = 8;
constexpr uint32_t kUbReserved = 2048;
constexpr uint32_t kScratchBytes = 64 * 32;

void CheckNpuTensor(const torch::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.defined(), "update_grad_minmax: ", name, " must be defined");
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1,
                "update_grad_minmax: ", name, " must be an NPU tensor");
}

uint64_t FeatureDim(const torch::Tensor& feat)
{
    uint64_t dim = 1;
    for (int64_t axis = 1; axis < feat.dim(); ++axis) {
        const auto size = feat.size(axis);
        TORCH_CHECK(size >= 0, "update_grad_minmax: feat contains a negative dimension");
        if (size == 0) {
            return 0;
        }
        TORCH_CHECK(static_cast<uint64_t>(size) <= std::numeric_limits<uint64_t>::max() / dim,
                    "update_grad_minmax: feature dimension overflows uint64");
        dim *= static_cast<uint64_t>(size);
    }
    return dim;
}

void ValidateArguments(const torch::Tensor& feat, const torch::Tensor& idx,
                       const torch::Tensor& idxEtype, int64_t type, const torch::Tensor& out)
{
    CheckNpuTensor(feat, "feat");
    CheckNpuTensor(idx, "idx");
    CheckNpuTensor(idxEtype, "idxEtype");
    CheckNpuTensor(out, "out");
    TORCH_CHECK(feat.device() == idx.device() && feat.device() == idxEtype.device() &&
                feat.device() == out.device(),
                "update_grad_minmax: feat, idx, idxEtype and out must be on the same NPU");
    TORCH_CHECK(feat.scalar_type() == at::ScalarType::Float,
                "update_grad_minmax: feat dtype must be float32");
    TORCH_CHECK(out.scalar_type() == at::ScalarType::Float,
                "update_grad_minmax: out dtype must be float32");
    const auto idType = idx.scalar_type();
    TORCH_CHECK(idType == at::ScalarType::Int || idType == at::ScalarType::Long,
                "update_grad_minmax: idx dtype must be int32 or int64");
    TORCH_CHECK(idxEtype.scalar_type() == idType,
                "update_grad_minmax: idxEtype dtype must match idx dtype");
    TORCH_CHECK(feat.dim() >= 1 && feat.dim() <= kMaxRank,
                "update_grad_minmax: feat rank must be in [1, ", kMaxRank, "], got ", feat.dim());
    TORCH_CHECK(idx.sizes() == feat.sizes() && idxEtype.sizes() == feat.sizes(),
                "update_grad_minmax: idx and idxEtype must have the same shape as feat");
    TORCH_CHECK(out.dim() == feat.dim(), "update_grad_minmax: out rank must match feat rank");
    for (int64_t axis = 1; axis < feat.dim(); ++axis) {
        TORCH_CHECK(out.size(axis) == feat.size(axis),
                    "update_grad_minmax: out shape must match feat outside dimension 0");
    }
    TORCH_CHECK(type >= 0 && static_cast<uint64_t>(type) <= std::numeric_limits<uint32_t>::max(),
                "update_grad_minmax: type must be in [0, 2^32)");
    at::assert_no_internal_overlap(out);
    TORCH_CHECK(!out.is_alias_of(feat) && !out.is_alias_of(idx) && !out.is_alias_of(idxEtype),
                "update_grad_minmax: out must not alias feat, idx or idxEtype");
    if (out.size(0) == 0) {
        TORCH_CHECK(feat.size(0) == 0,
                    "update_grad_minmax: an empty out requires an empty feat");
    }

    const uint64_t featDim = FeatureDim(feat);
    TORCH_CHECK(featDim <= std::numeric_limits<uint32_t>::max() / sizeof(int64_t),
                "update_grad_minmax: feature dimension is too large for the kernel");
}

void CheckUbCapacity(uint64_t featDim, uint32_t idBytes, uint64_t ubBytes)
{
    const auto alignUp = [](uint64_t bytes) {
        return (bytes + 31) / 32 * 32;
    };
    const uint64_t rowBytes = alignUp(featDim * sizeof(float));
    const uint64_t idRowBytes = alignUp(featDim * idBytes);
    const uint64_t required = rowBytes + 2 * idRowBytes + kScratchBytes + kUbReserved;
    TORCH_CHECK(required <= ubBytes,
                "update_grad_minmax: feature dimension ", featDim,
                " does not fit into the unified buffer");
}

}  // namespace

torch::Tensor update_grad_minmax(const torch::Tensor& feat, const torch::Tensor& idx,
                                 const torch::Tensor& idxEtype, int64_t type,
                                 const torch::Tensor& out)
{
    ValidateArguments(feat, idx, idxEtype, type, out);
    const uint64_t featDim = FeatureDim(feat);
    if (feat.numel() == 0 || featDim == 0 || out.numel() == 0) {
        return out;
    }

    const auto inputsFeat = feat.contiguous();
    const auto inputsIdx = idx.contiguous();
    const auto inputsIdxEtype = idxEtype.contiguous();
    torch::Tensor kernelOut = out.is_contiguous() ? out : out.clone(at::MemoryFormat::Contiguous);

    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform != nullptr, "update_grad_minmax: failed to initialize AscendC platform information");
    const uint32_t cores = std::max<uint32_t>(platform->GetCoreNumAiv(), 1);
    uint64_t ubBytes = 0;
    platform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    TORCH_CHECK(ubBytes <= std::numeric_limits<uint32_t>::max(),
                "update_grad_minmax: unexpected UB capacity");
    const uint32_t idBytes = static_cast<uint32_t>(idx.element_size());
    CheckUbCapacity(featDim, idBytes, ubBytes);

    UpdateGradMinMaxTilingData tiling{};
    tiling.n = static_cast<uint64_t>(feat.size(0));
    tiling.m = static_cast<uint64_t>(out.size(0));
    tiling.featDim = static_cast<uint32_t>(featDim);
    tiling.type = static_cast<uint32_t>(type);
    tiling.ubBytes = static_cast<uint32_t>(ubBytes);
    tiling.activeCoreNum = static_cast<uint32_t>(std::min<uint64_t>(tiling.n, cores));

    aclrtStream stream = c10_npu::getCurrentNPUStream(feat.get_device()).stream();
    UpdateGradMinMax(inputsFeat.data_ptr(), inputsIdx.data_ptr(), inputsIdxEtype.data_ptr(),
                     kernelOut.data_ptr(), tiling, idx.scalar_type() == at::ScalarType::Long, stream);

    if (!out.is_contiguous()) {
        out.copy_(kernelOut);
    }
    return out;
}

}  // namespace opsgnn

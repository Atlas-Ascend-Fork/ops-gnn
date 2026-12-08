/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "backward_segment_cmp.h"

#include <algorithm>
#include <cstdint>
#include <limits>

#include "tiling/platform/platform_ascendc.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "backward_segment_cmp/op_kernel/arch22/backward_segment_cmp.h"

namespace opsgnn {

namespace {

constexpr uint32_t kUbReserved = 2048;
constexpr uint32_t kScratchBytes = 64 * 32;

void CheckNpuTensor(const torch::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.defined(), "backward_segment_cmp: ", name, " must be defined");
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1,
                "backward_segment_cmp: ", name, " must be an NPU tensor");
}

uint64_t FeatureDim(const torch::Tensor& feat)
{
    uint64_t dim = 1;
    for (int64_t axis = 1; axis < feat.dim(); ++axis) {
        const auto size = feat.size(axis);
        if (size == 0) {
            return 0;
        }
        TORCH_CHECK(static_cast<uint64_t>(size) <= std::numeric_limits<uint64_t>::max() / dim,
                    "backward_segment_cmp: feature dimension overflows uint64");
        dim *= static_cast<uint64_t>(size);
    }
    return dim;
}

void ValidateArguments(const torch::Tensor& feat, const torch::Tensor& arg, const torch::Tensor& out)
{
    TORCH_CHECK(feat.scalar_type() == at::ScalarType::Float,
                "backward_segment_cmp: feat dtype must be float32");
    CheckNpuTensor(feat, "feat");
    CheckNpuTensor(arg, "arg");
    CheckNpuTensor(out, "out");
    TORCH_CHECK(feat.device() == arg.device() && feat.device() == out.device(),
                "backward_segment_cmp: feat, arg and out must be on the same NPU");
    TORCH_CHECK(out.scalar_type() == at::ScalarType::Float,
                "backward_segment_cmp: out dtype must be float32");
    const auto idType = arg.scalar_type();
    TORCH_CHECK(idType == at::ScalarType::Int || idType == at::ScalarType::Long,
                "backward_segment_cmp: arg dtype must be int32 or int64");
    TORCH_CHECK(feat.dim() >= 1, "backward_segment_cmp: feat must have rank at least 1");
    TORCH_CHECK(arg.sizes() == feat.sizes(),
                "backward_segment_cmp: arg must have the same shape as feat");
    TORCH_CHECK(out.dim() == feat.dim(), "backward_segment_cmp: out rank must match feat rank");
    for (int64_t axis = 1; axis < feat.dim(); ++axis) {
        TORCH_CHECK(out.size(axis) == feat.size(axis),
                    "backward_segment_cmp: out shape must match feat outside dimension 0");
    }
    at::assert_no_internal_overlap(out);
    TORCH_CHECK(!out.is_alias_of(feat) && !out.is_alias_of(arg),
                "backward_segment_cmp: out must not alias feat or arg");

    const uint64_t featDim = FeatureDim(feat);
    TORCH_CHECK(featDim <= std::numeric_limits<uint32_t>::max() / sizeof(int64_t),
                "backward_segment_cmp: feature dimension is too large for the kernel");
}

uint64_t AlignUp(uint64_t bytes)
{
    return (bytes + 31) / 32 * 32;
}

void CheckUbCapacity(uint64_t featDim, uint32_t idBytes, uint64_t ubBytes)
{
    const uint64_t rowBytes = AlignUp(featDim * sizeof(float));
    const uint64_t idRowBytes = AlignUp(featDim * idBytes);
    const uint64_t required = rowBytes + idRowBytes + kScratchBytes + kUbReserved;
    TORCH_CHECK(required <= ubBytes,
                "backward_segment_cmp: feature dimension ", featDim,
                " does not fit into the unified buffer");
}

}  // namespace

torch::Tensor backward_segment_cmp(const torch::Tensor& feat, const torch::Tensor& arg,
                                   const torch::Tensor& out)
{
    ValidateArguments(feat, arg, out);
    const uint64_t featDim = FeatureDim(feat);
    if (feat.numel() == 0 || featDim == 0 || out.numel() == 0) {
        return out;
    }

    const auto inputsFeat = feat.contiguous();
    const auto inputsArg = arg.contiguous();
    torch::Tensor kernelOut = out.is_contiguous() ? out : out.clone(at::MemoryFormat::Contiguous);

    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform != nullptr, "backward_segment_cmp: failed to initialize AscendC platform information");
    const uint32_t cores = std::max<uint32_t>(platform->GetCoreNumAiv(), 1);
    uint64_t ubBytes = 0;
    platform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    TORCH_CHECK(ubBytes <= std::numeric_limits<uint32_t>::max(),
                "backward_segment_cmp: unexpected UB capacity");
    const uint32_t idBytes = static_cast<uint32_t>(arg.element_size());
    CheckUbCapacity(featDim, idBytes, ubBytes);

    BackwardSegmentCmpTilingData tiling{};
    tiling.n = static_cast<uint64_t>(feat.size(0));
    tiling.m = static_cast<uint64_t>(out.size(0));
    tiling.featDim = static_cast<uint32_t>(featDim);
    tiling.ubBytes = static_cast<uint32_t>(ubBytes);
    tiling.activeCoreNum = static_cast<uint32_t>(std::min<uint64_t>(tiling.n, cores));

    aclrtStream stream = c10_npu::getCurrentNPUStream(feat.get_device()).stream();
    BackwardSegmentCmp(inputsFeat.data_ptr(), inputsArg.data_ptr(), kernelOut.data_ptr(), tiling,
                       arg.scalar_type() == at::ScalarType::Long, stream);

    if (!out.is_contiguous()) {
        out.copy_(kernelOut);
    }
    return out;
}

}  // namespace opsgnn

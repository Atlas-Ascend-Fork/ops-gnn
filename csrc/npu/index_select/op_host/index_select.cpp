/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "index_select/op_host/index_select.h"

#include <algorithm>
#include <cstdint>

#include <c10/core/DeviceGuard.h>
#include "index_select/op_kernel/common/index_select_launch.h"
#include "tiling/platform/platform_ascendc.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace opsgnn {
namespace {

const char *const kApi = "index_select";

// Elements handed to one AIV before the grid grows; keeps small gathers on a
// single block while large ones spread over all AIV cores.
constexpr uint64_t kElementsPerBlock = 8192;

uint32_t ResolveDataDtype(at::ScalarType dtype)
{
    switch (dtype) {
        case at::kInt:
            return kIndexSelectDataInt32;
        case at::kLong:
            return kIndexSelectDataInt64;
        case at::kFloat:
            return kIndexSelectDataFloat32;
        case at::kDouble:
            return kIndexSelectDataFloat64;
        default:
            TORCH_CHECK(false, kApi, ": src dtype must be int32, int64, float32 or float64, got ",
                        dtype);
            return 0;
    }
}

uint32_t ResolveIndexDtype(at::ScalarType dtype)
{
    switch (dtype) {
        case at::kInt:
            return kIndexSelectIndexInt32;
        case at::kLong:
            return kIndexSelectIndexInt64;
        default:
            TORCH_CHECK(false, kApi, ": index dtype must be int32 or int64, got ", dtype);
            return 0;
    }
}

void CheckNpuTensor(const torch::Tensor &tensor, const char *name)
{
    TORCH_CHECK(tensor.defined(), kApi, ": ", name, " must be defined");
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1, kApi, ": ", name,
                " must be an NPU tensor");
    TORCH_CHECK(tensor.layout() == at::kStrided, kApi, ": ", name, " must be a strided tensor");
}

// The kernel indexes GM with the raw index value, so an out-of-range entry
// turns into an out-of-bounds read that can corrupt the stream instead of
// merely returning a wrong value (507035 on A2). Validate on the host first,
// mirroring gather_coo's ValidateIndexValues.
template <typename IdxT>
void CheckIndexRange(const torch::Tensor &hostIndex, uint64_t srcRows)
{
    const IdxT *values = hostIndex.data_ptr<IdxT>();
    const int64_t count = hostIndex.numel();
    for (int64_t i = 0; i < count; ++i) {
        TORCH_CHECK(values[i] >= 0 && static_cast<uint64_t>(values[i]) < srcRows,
                    kApi, ": index[", i, "]=", values[i], " is out of range [0, ", srcRows, ")");
    }
}

void ValidateIndexValues(const torch::Tensor &index, uint64_t srcRows)
{
    const torch::Tensor hostIndex = index.cpu();
    if (hostIndex.scalar_type() == at::kInt) {
        CheckIndexRange<int32_t>(hostIndex, srcRows);
    } else {
        CheckIndexRange<int64_t>(hostIndex, srcRows);
    }
}

uint32_t ChooseBlocks(uint64_t n)
{
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform != nullptr, kApi, ": failed to initialize AscendC platform information");
    const uint32_t cores = std::max<uint32_t>(platform->GetCoreNumAiv(), 1);
    const uint64_t wanted = (n + kElementsPerBlock - 1) / kElementsPerBlock;
    const uint64_t blocks = std::min<uint64_t>(wanted == 0 ? 1 : wanted, cores);
    return static_cast<uint32_t>(blocks);
}

}  // namespace

torch::Tensor index_select(torch::Tensor src, torch::Tensor index)
{
    CheckNpuTensor(src, "src");
    CheckNpuTensor(index, "index");
    TORCH_CHECK(src.device() == index.device(), kApi,
                ": src and index must be on the same NPU");
    TORCH_CHECK(src.dim() >= 1, kApi, ": src must have at least one dimension");
    TORCH_CHECK(src.numel() == src.size(0), kApi,
                ": only support src whose first dimension equals its element count, e.g. (5,) or (5, 1)");
    TORCH_CHECK(index.dim() == 1, kApi, ": index must be 1-D, got ", index.dim(), "-D");
    const uint32_t dataDtype = ResolveDataDtype(src.scalar_type());
    const uint32_t indexDtype = ResolveIndexDtype(index.scalar_type());

    auto flatSrc = src.is_contiguous() ? src : src.contiguous();
    auto flatIndex = index.is_contiguous() ? index : index.contiguous();
    auto out = torch::empty({flatIndex.numel()}, src.options());
    if (flatIndex.numel() == 0) {
        return out;
    }
    TORCH_CHECK(flatSrc.numel() > 0, kApi, ": non-empty index requires a non-empty src");
    ValidateIndexValues(flatIndex, static_cast<uint64_t>(flatSrc.numel()));

    IndexSelectTiling tiling{};
    tiling.n = static_cast<uint64_t>(flatIndex.numel());
    tiling.srcRows = static_cast<uint64_t>(flatSrc.numel());
    tiling.usedBlockNum = ChooseBlocks(tiling.n);

    c10::DeviceGuard guard(src.device());
    const aclrtStream stream = c10_npu::getCurrentNPUStream(src.get_device()).stream();
    const aclError status = IndexSelect(flatSrc.data_ptr(), flatIndex.data_ptr(),
                                        out.data_ptr(), tiling, dataDtype, indexDtype, stream);
    TORCH_CHECK(status == ACL_SUCCESS, kApi, ": kernel launch failed, acl status ", status);
    return out;
}

torch::Tensor index_select_scalar(torch::Tensor src, int64_t index)
{
    CheckNpuTensor(src, "src");
    TORCH_CHECK(src.dim() == 1, kApi, ": scalar select requires a 1-D src, got ", src.dim(), "-D");
    (void)ResolveDataDtype(src.scalar_type());
    TORCH_CHECK(index >= 0 && index < src.numel(), kApi, ": index ", index,
                " is out of range [0, ", src.numel(), ")");
    // Single-element device-to-host copy, mirroring DGL's synchronous read.
    return src.narrow(0, index, 1).cpu().squeeze(0);
}

}  // namespace opsgnn

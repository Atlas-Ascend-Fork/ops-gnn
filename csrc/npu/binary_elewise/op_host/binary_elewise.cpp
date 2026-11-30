/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "binary_elewise/op_host/binary_elewise.h"

#include <algorithm>
#include <cstdint>
#include <string>

#include <c10/core/DeviceGuard.h>
#include "binary_elewise/op_kernel/arch22/binary_elewise.h"
#include "tiling/platform/platform_ascendc.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace opsgnn {
namespace {

const char *const kApi = "binary_elewise_l";

// Elements handed to one AIV before the grid grows; keeps tiny inputs on a
// single block while large tensors spread over all AIV cores.
constexpr uint64_t kElementsPerBlock = 8192;

int64_t ResolveOp(const std::string &op)
{
    if (op == "lt") {
        return kBinaryLt;
    }
    if (op == "gt") {
        return kBinaryGt;
    }
    if (op == "le") {
        return kBinaryLe;
    }
    if (op == "ge") {
        return kBinaryGe;
    }
    if (op == "eq") {
        return kBinaryEq;
    }
    if (op == "ne") {
        return kBinaryNe;
    }
    TORCH_CHECK(false, kApi, ": unsupported op '", op, "'; expected lt, gt, le, ge, eq or ne");
    return -1;
}

void ValidateLhs(const torch::Tensor &lhs)
{
    TORCH_CHECK(lhs.defined(), kApi, ": lhs must be defined");
    TORCH_CHECK(lhs.device().type() == c10::DeviceType::PrivateUse1, kApi,
                ": lhs must be an NPU tensor");
    TORCH_CHECK(lhs.layout() == at::kStrided, kApi, ": lhs must be a strided tensor");
    TORCH_CHECK(lhs.dim() == 1, kApi, ": lhs must be 1-D, got ", lhs.dim(), "-D");
    TORCH_CHECK(lhs.scalar_type() == at::kInt || lhs.scalar_type() == at::kLong, kApi,
                ": lhs dtype must be int32 or int64, got ", lhs.scalar_type());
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

torch::Tensor binary_elewise_l(torch::Tensor lhs, int64_t scalar, const std::string &op)
{
    ValidateLhs(lhs);
    const int64_t opCode = ResolveOp(op);
    auto input = lhs.is_contiguous() ? lhs : lhs.contiguous();
    auto out = torch::empty_like(input);
    if (input.numel() == 0) {
        return out;
    }

    BinaryElewiseTiling tiling{};
    tiling.n = static_cast<uint64_t>(input.numel());
    tiling.scalar = scalar;
    tiling.usedBlockNum = ChooseBlocks(tiling.n);
    const uint32_t dtype = input.scalar_type() == at::kInt ? kBinaryInt32 : kBinaryInt64;

    c10::DeviceGuard guard(input.device());
    const aclrtStream stream = c10_npu::getCurrentNPUStream(input.get_device()).stream();
    const aclError status = BinaryElewiseL(input.data_ptr(), out.data_ptr(), tiling, dtype,
                                           static_cast<uint32_t>(opCode), stream);
    TORCH_CHECK(status == ACL_SUCCESS, kApi, ": kernel launch failed, acl status ", status);
    return out;
}

}  // namespace opsgnn

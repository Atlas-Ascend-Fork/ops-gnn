/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "segment_mm/op_host/segment_mm.h"

#include "segment_mm/op_kernel/arch22/segment_mm.h"

#include <vector>

#include <c10/core/DeviceGuard.h>

#include "common/segment_mm/segment_mm_host.h"

namespace opsgnn {
namespace {

using ops_gnn::segment_mm::CheckFeature;
using ops_gnn::segment_mm::CheckLimit;
using ops_gnn::segment_mm::CheckOut;
using ops_gnn::segment_mm::CheckUnit16;
using ops_gnn::segment_mm::ComputeTiling;
using ops_gnn::segment_mm::CubeCores;
using ops_gnn::segment_mm::LoadBlockRows;
using ops_gnn::segment_mm::MemsetTensor;
using ops_gnn::segment_mm::Tiling;

const char* const kApi = "segment_mm";

struct Dims {
    int64_t rows;
    int64_t innerK;
    int64_t cols;
    int64_t segments;
};

Dims CheckInputs(const torch::Tensor& a, const torch::Tensor& b,
                 const torch::Tensor& seglen_a, bool b_trans,
                 const std::optional<torch::Tensor>& out)
{
    TORCH_CHECK(a.dim() == 2, kApi, ": a must be a 2-D tensor");
    TORCH_CHECK(b.dim() == 3, kApi, ": b must be a 3-D tensor");
    CheckFeature(a, "a", kApi);
    CheckFeature(b, "b", kApi);
    TORCH_CHECK(a.device() == b.device(), kApi, ": a and b must be on the same NPU device");
    TORCH_CHECK(!a.requires_grad() && !b.requires_grad(), kApi,
                ": autograd is not supported");

    TORCH_CHECK(seglen_a.dim() == 1, kApi, ": seglen_a must be a 1-D tensor");
    TORCH_CHECK(seglen_a.scalar_type() == at::kInt || seglen_a.scalar_type() == at::kLong, kApi,
                ": seglen_a must be int32 or int64");
    TORCH_CHECK(seglen_a.device().is_cpu() || seglen_a.device() == a.device(), kApi,
                ": seglen_a must be on the CPU or the same NPU device as a");

    const int64_t segments = b.size(0);
    const int64_t innerK = b_trans ? b.size(2) : b.size(1);
    const int64_t cols = b_trans ? b.size(1) : b.size(2);
    TORCH_CHECK(a.size(1) == innerK, kApi, ": a.size(1) must equal ", innerK,
                " for this b layout, got ", a.size(1));
    TORCH_CHECK(seglen_a.numel() == segments, kApi, ": len(seglen_a) must equal b.size(0) = ",
                segments, ", got ", seglen_a.numel());
    CheckLimit(a.size(0), "a.size(0)", kApi);
    CheckLimit(innerK, "k", kApi);
    CheckLimit(cols, "n", kApi);
    CheckUnit16(innerK, "k", kApi);
    CheckUnit16(cols, "n", kApi);
    CheckOut(out, {a.size(0), cols}, a, b, kApi);
    return Dims{a.size(0), innerK, cols, segments};
}

void LaunchBlocks(const float* leftData, const float* rightData, float* outData,
                  const std::vector<uint32_t>& blockRows, const Dims& dims, bool rightTransposed,
                  aclrtStream stream)
{
    const uint32_t cores = CubeCores();
    const uint32_t cols = static_cast<uint32_t>(dims.cols);
    const uint32_t innerK = static_cast<uint32_t>(dims.innerK);
    const uint32_t rightFlag = rightTransposed ? 1U : 0U;
    const int64_t rightStride = dims.innerK * dims.cols;
    int64_t leftOffset = 0;
    int64_t rightOffset = 0;
    int64_t outOffset = 0;
    for (int64_t e = 0; e < dims.segments; ++e) {
        const uint32_t rows = blockRows[static_cast<size_t>(e)];
        if (rows != 0) {
            const Tiling tiling = ComputeTiling(rows, cols, innerK, cores);
            void* leftPtr = const_cast<void*>(static_cast<const void*>(leftData + leftOffset));
            void* rightPtr = const_cast<void*>(static_cast<const void*>(rightData + rightOffset));
            void* outPtr = static_cast<void*>(outData + outOffset);
            LaunchSegmentMm(tiling.blocks, stream, leftPtr, rightPtr, outPtr, rows, cols, innerK,
                            tiling.mGrid, tiling.nGrid, tiling.nTile, tiling.kTile, rightFlag);
        }
        leftOffset += static_cast<int64_t>(rows) * dims.innerK;
        rightOffset += rightStride;
        outOffset += static_cast<int64_t>(rows) * dims.cols;
    }
}

}  // namespace

torch::Tensor SegmentMm(const torch::Tensor& a, const torch::Tensor& b,
                        const torch::Tensor& seglen_a, bool b_trans,
                        const std::optional<torch::Tensor>& out)
{
    const Dims dims = CheckInputs(a, b, seglen_a, b_trans, out);
    c10::DeviceGuard guard(a.device());
    auto stream = c10_npu::getCurrentNPUStream(a.get_device()).stream();
    // Block lengths are validated before the degenerate-shape shortcuts, so the
    // same metadata is accepted or rejected regardless of k and n.
    const std::vector<uint32_t> blockRows = LoadBlockRows(seglen_a, dims.rows, kApi);
    auto result = out ? *out : torch::empty({dims.rows, dims.cols}, a.options());

    if (dims.rows == 0 || dims.cols == 0) {
        return result;
    }
    if (dims.innerK == 0) {
        MemsetTensor(result, stream, kApi);
        return result;
    }

    auto left = a.contiguous();
    auto right = b.contiguous();
    if (left.data_ptr() != a.data_ptr() || right.data_ptr() != b.data_ptr()) {
        // The raw AscendC launches are invisible to PyTorch's copy machinery, so
        // an implicit strided copy has to land before the kernel reads it.
        c10_npu::npuSynchronizeDevice();
    }
    LaunchBlocks(left.data_ptr<float>(), right.data_ptr<float>(), result.data_ptr<float>(),
                 blockRows, dims, b_trans, stream);
    return result;
}

}  // namespace opsgnn

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "segment_mm_backward_b/op_host/segment_mm_backward_b.h"

#include "segment_mm_backward_b/op_kernel/arch22/segment_mm_backward_b.h"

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
using ops_gnn::segment_mm::MemsetAsync;
using ops_gnn::segment_mm::MemsetTensor;
using ops_gnn::segment_mm::Tiling;

const char* const kApi = "segment_mm_backward_b";

struct Dims {
    int64_t rows;
    int64_t n;
    int64_t m;
    int64_t segments;
};

Dims CheckInputs(const torch::Tensor& a, const torch::Tensor& d_c,
                 const torch::Tensor& seglen_a, const std::optional<torch::Tensor>& out)
{
    TORCH_CHECK(a.dim() == 2, kApi, ": a must be a 2-D tensor");
    TORCH_CHECK(d_c.dim() == 2, kApi, ": d_c must be a 2-D tensor");
    CheckFeature(a, "a", kApi);
    CheckFeature(d_c, "d_c", kApi);
    TORCH_CHECK(a.device() == d_c.device(), kApi,
                ": a and d_c must be on the same NPU device");
    TORCH_CHECK(a.size(0) == d_c.size(0), kApi,
                ": a.size(0) must equal d_c.size(0) = ", d_c.size(0), ", got ", a.size(0));
    TORCH_CHECK(!a.requires_grad() && !d_c.requires_grad(), kApi,
                ": autograd is not supported");

    TORCH_CHECK(seglen_a.dim() == 1, kApi, ": seglen_a must be a 1-D tensor");
    TORCH_CHECK(seglen_a.scalar_type() == at::kInt || seglen_a.scalar_type() == at::kLong, kApi,
                ": seglen_a must be int32 or int64");
    TORCH_CHECK(seglen_a.device().is_cpu() || seglen_a.device() == a.device(), kApi,
                ": seglen_a must be on the CPU or the same NPU device as a");

    const int64_t n = a.size(1);
    const int64_t m = d_c.size(1);
    const int64_t segments = seglen_a.numel();
    CheckLimit(a.size(0), "a.size(0)", kApi);
    CheckLimit(n, "n", kApi);
    CheckLimit(m, "m", kApi);
    CheckUnit16(n, "n", kApi);
    CheckUnit16(m, "m", kApi);
    CheckOut(out, {segments, n, m}, a, d_c, kApi);
    return Dims{a.size(0), n, m, segments};
}

void LaunchBlocks(const float* leftData, const float* rightData, float* outData,
                  const std::vector<uint32_t>& blockRows, const Dims& dims,
                  aclrtStream stream)
{
    const uint32_t cores = CubeCores();
    const uint32_t outRows = static_cast<uint32_t>(dims.n);
    const uint32_t outCols = static_cast<uint32_t>(dims.m);
    const int64_t leftStride = dims.n;
    const int64_t rightStride = dims.m;
    const int64_t outStride = dims.n * dims.m;
    int64_t leftOffset = 0;
    int64_t rightOffset = 0;
    int64_t outOffset = 0;
    for (int64_t e = 0; e < dims.segments; ++e) {
        const uint32_t innerK = blockRows[static_cast<size_t>(e)];
        if (innerK == 0) {
            // An empty segment still owns a zero [n, m] slice of the output and
            // no kernel is launched for it, so the slice is cleared explicitly.
            MemsetAsync(outData + outOffset, static_cast<size_t>(outStride) * sizeof(float),
                        stream, kApi);
        } else {
            const Tiling tiling = ComputeTiling(outRows, outCols, innerK, cores);
            void* leftPtr = const_cast<void*>(static_cast<const void*>(leftData + leftOffset));
            void* rightPtr = const_cast<void*>(static_cast<const void*>(rightData + rightOffset));
            void* outPtr = static_cast<void*>(outData + outOffset);
            LaunchSegmentMmBackwardB(tiling.blocks, stream, leftPtr, rightPtr, outPtr, outRows,
                                     outCols, innerK, tiling.mGrid, tiling.nGrid, tiling.nTile,
                                     tiling.kTile);
        }
        leftOffset += leftStride * innerK;
        rightOffset += rightStride * innerK;
        outOffset += outStride;
    }
}

}  // namespace

torch::Tensor SegmentMmBackwardB(const torch::Tensor& a, const torch::Tensor& d_c,
                                 const torch::Tensor& seglen_a,
                                 const std::optional<torch::Tensor>& out)
{
    const Dims dims = CheckInputs(a, d_c, seglen_a, out);
    c10::DeviceGuard guard(a.device());
    auto stream = c10_npu::getCurrentNPUStream(a.get_device()).stream();
    // Segment lengths are validated before the degenerate-shape shortcuts, so the
    // same metadata is accepted or rejected regardless of n and m.
    const std::vector<uint32_t> blockRows = LoadBlockRows(seglen_a, dims.rows, kApi);
    auto result = out ? *out : torch::empty({dims.segments, dims.n, dims.m}, a.options());

    if (dims.segments == 0 || dims.n == 0 || dims.m == 0) {
        return result;
    }
    if (dims.rows == 0) {
        MemsetTensor(result, stream, kApi);
        return result;
    }

    auto left = a.contiguous();
    auto right = d_c.contiguous();
    if (left.data_ptr() != a.data_ptr() || right.data_ptr() != d_c.data_ptr()) {
        // The raw AscendC launches are invisible to PyTorch's copy machinery, so
        // an implicit strided copy has to land before the kernel reads it.
        c10_npu::npuSynchronizeDevice();
    }
    LaunchBlocks(left.data_ptr<float>(), right.data_ptr<float>(), result.data_ptr<float>(),
                 blockRows, dims, stream);
    return result;
}

}  // namespace opsgnn

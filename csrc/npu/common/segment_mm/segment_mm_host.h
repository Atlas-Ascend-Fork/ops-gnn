/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Host-side helpers shared by the segmented matrix products of the
// common/segment_mm family. Every helper is `inline`, so the header can be
// included by more than one operator's op_host translation unit.

#ifndef OPS_GNN_SEGMENT_MM_HOST_H
#define OPS_GNN_SEGMENT_MM_HOST_H

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include <torch/extension.h>

#include "acl/acl.h"
#include "tiling/platform/platform_ascendc.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace ops_gnn {
namespace segment_mm {

// Cube tile geometry: M and N are consumed in 16-element fractals, K in
// 8-element C0 lines (32 B of float).
constexpr uint32_t kBlockLen = 16;
constexpr uint32_t kC0Float = 8;
constexpr uint32_t kMaxNTile = 64;
constexpr uint32_t kMaxKTile = 64;
// A2/A3 expose 20 Cube cores; the block grid never exceeds the core count.
constexpr uint32_t kCubeCoreCap = 20;

// Nd2Nz row strides and the Fixpipe destination stride are 16-bit fields, so
// the operands must stay below 65536 in the directions they address.
constexpr int64_t kMaxUnit16 = std::numeric_limits<uint16_t>::max();
constexpr int64_t kMaxUnit32 = std::numeric_limits<uint32_t>::max();

// Tile split of one (outRows, outCols, innerK) product over the Cube cores.
struct Tiling {
    uint32_t mGrid = 0;
    uint32_t nGrid = 0;
    uint32_t nTile = 0;
    uint32_t kTile = 0;
    uint32_t blocks = 0;
};

inline void CheckFeature(const torch::Tensor& tensor, const char* name, const char* api)
{
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1, api, ": ", name,
                " must be on the NPU device");
    TORCH_CHECK(tensor.scalar_type() == at::kFloat, api, ": ", name, " must be float32");
}

inline void CheckLimit(int64_t value, const char* name, const char* api)
{
    TORCH_CHECK(value >= 0 && value <= kMaxUnit32, api, ": ", name, " = ", value,
                " exceeds the 32-bit kernel limit");
}

inline void CheckUnit16(int64_t value, const char* name, const char* api)
{
    TORCH_CHECK(value <= kMaxUnit16, api, ": ", name, " = ", value,
                " exceeds the 16-bit kernel limit");
}

inline void CheckOut(const std::optional<torch::Tensor>& out, const std::vector<int64_t>& shape,
                     const torch::Tensor& lhs, const torch::Tensor& rhs, const char* api)
{
    if (!out) {
        return;
    }
    TORCH_CHECK(out->sizes().vec() == shape, api, ": out must have shape ",
                c10::IntArrayRef(shape));
    TORCH_CHECK(out->scalar_type() == at::kFloat, api, ": out must be float32");
    TORCH_CHECK(out->device() == lhs.device(), api,
                ": out must live on the same NPU device as the inputs");
    TORCH_CHECK(out->is_contiguous(), api, ": out must be contiguous");
    TORCH_CHECK(!out->requires_grad(), api,
                ": out must not require gradients (forward-only operator)");
    TORCH_CHECK(!out->is_alias_of(lhs) && !out->is_alias_of(rhs), api,
                ": out must not alias the input tensors");
}

// Read the block lengths into host memory. Every caller drives one launch per
// block, so the values are needed on the host regardless of where the tensor
// lives.
template <typename IdT>
std::vector<uint32_t> ToBlockRows(const torch::Tensor& cpu, int64_t rows, const char* api)
{
    const IdT* src = cpu.data_ptr<IdT>();
    const int64_t segments = cpu.numel();
    std::vector<uint32_t> blocks(static_cast<size_t>(segments));
    int64_t total = 0;
    for (int64_t i = 0; i < segments; ++i) {
        const int64_t count = static_cast<int64_t>(src[i]);
        TORCH_CHECK(count >= 0, api, ": seglen_a[", i, "] = ", count, " must be non-negative");
        TORCH_CHECK(count <= rows - total, api, ": sum(seglen_a) must equal the input row count ",
                    rows, ", but the prefix up to index ", i, " already exceeds it");
        blocks[static_cast<size_t>(i)] = static_cast<uint32_t>(count);
        total += count;
    }
    TORCH_CHECK(total == rows, api, ": sum(seglen_a) must equal the input row count ", rows,
                ", got ", total);
    return blocks;
}

inline std::vector<uint32_t> LoadBlockRows(const torch::Tensor& seglen_a, int64_t rows,
                                           const char* api)
{
    auto cpu = seglen_a.device().is_cpu() ? seglen_a.contiguous()
                                          : seglen_a.to(torch::kCPU).contiguous();
    if (cpu.scalar_type() == at::kInt) {
        return ToBlockRows<int32_t>(cpu, rows, api);
    }
    return ToBlockRows<int64_t>(cpu, rows, api);
}

inline uint32_t CubeCores()
{
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    uint32_t cores = platform == nullptr ? 0 : platform->GetCoreNumAic();
    if (cores == 0) {
        cores = kCubeCoreCap;
    }
    return std::min(cores, kCubeCoreCap);
}

// Split one product over a 2-D grid of Cube cores. The grid never exceeds the
// core count, and each core owns whole 16-row blocks of the output.
inline Tiling ComputeTiling(uint32_t outRows, uint32_t outCols, uint32_t innerK, uint32_t cores)
{
    Tiling tiling;
    // Both grid dimensions are non-zero by construction; keep the guards so the
    // divisions below never depend on the caller's arithmetic.
    const uint32_t coreCount = cores == 0 ? 1 : cores;
    const uint32_t mBlocks = (outRows + kBlockLen - 1) / kBlockLen;
    tiling.mGrid = std::min(std::max(mBlocks, 1u), coreCount);
    if (tiling.mGrid == 0) {
        tiling.mGrid = 1;
    }
    uint32_t nGrid = coreCount / tiling.mGrid;
    const uint32_t nBlocks = (outCols + kBlockLen - 1) / kBlockLen;
    if (nBlocks > 0 && nGrid > nBlocks) {
        nGrid = nBlocks;
    }
    if (nGrid == 0) {
        nGrid = 1;
    }
    tiling.nGrid = nGrid;
    tiling.blocks = tiling.mGrid * nGrid;

    const uint32_t perCore = (outCols + nGrid - 1) / nGrid;
    const uint32_t nt = std::min(kMaxNTile, perCore) / kBlockLen * kBlockLen;
    tiling.nTile = nt == 0 ? kBlockLen : nt;

    const uint32_t kt = std::min(kMaxKTile, innerK) / kC0Float * kC0Float;
    tiling.kTile = kt == 0 ? kC0Float : kt;
    return tiling;
}

// Clear a device range on the given stream. Used for the parts of the output
// that no kernel is launched for.
inline void MemsetAsync(void* ptr, size_t bytes, aclrtStream stream, const char* api)
{
    if (bytes == 0) {
        return;
    }
    const aclError err = aclrtMemsetAsync(ptr, bytes, 0, bytes, stream);
    TORCH_CHECK(err == ACL_SUCCESS, api, ": aclrtMemsetAsync failed, error code ", err);
}

inline void MemsetTensor(const torch::Tensor& tensor, aclrtStream stream, const char* api)
{
    MemsetAsync(tensor.data_ptr(), static_cast<size_t>(tensor.numel()) *
                                        static_cast<size_t>(tensor.element_size()),
                stream, api);
}

}  // namespace segment_mm
}  // namespace ops_gnn

#endif  // OPS_GNN_SEGMENT_MM_HOST_H

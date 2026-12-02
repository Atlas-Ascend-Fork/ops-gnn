/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_GNN_GATHER_MM_SCATTER_UTILS_H
#define OPS_GNN_GATHER_MM_SCATTER_UTILS_H

#ifdef OPSGNN_ENABLE_GATHER_MM_HOST

#include <cstdint>
#include <optional>
#include <vector>
#include <c10/core/DeviceGuard.h>
#include <torch/extension.h>
#include "acl/acl.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "common/gather_mm/gather_mm_utils.h"

#endif

namespace ops_gnn {
namespace gather_mm {
namespace detail {

#ifdef OPSGNN_ENABLE_GATHER_MM_HOST

using GatherMmAtomicLauncher = void (*)(uint32_t, aclrtStream, void *, void *,
                                        void *, uint32_t, uint32_t);
using GatherMmK2Launcher = void (*)(uint32_t, aclrtStream, void *, void *, void *,
                                    void *, void *, void *, void *, void *,
                                    uint32_t, uint32_t, uint32_t, uint32_t,
                                    uint32_t);

struct ScatterDims {
    int64_t m = 0;
    int64_t k = 0;
    int64_t n = 0;
    bool b3d = false;
    int64_t numC = 0;
};

struct ScatterGroups {
    std::vector<uint32_t> seqlens;
    std::vector<uint32_t> groupOffsets;
    std::vector<uint32_t> idxAPerm;
    std::vector<uint32_t> idxBOrCGroup;
    std::vector<uint32_t> scatterIdx;
    uint32_t numGroups = 0;
};

inline int64_t ResolveScatterNumC(const std::optional<torch::Tensor> &idx_c,
                                  int64_t m,
                                  const std::optional<int64_t> &num_c,
                                  const std::optional<torch::Tensor> &out,
                                  bool b3d, const char *api)
{
    if (out) {
        TORCH_CHECK(out->dim() == (b3d ? 2 : 3), api,
                    ": out rank must match the gather_mm_scatter output rank");
        return out->size(0);
    }
    if (num_c) return *num_c;
    if (idx_c) {
        auto cpu = idx_c->to(torch::kCPU).to(torch::kLong);
        return cpu.numel() == 0 ? 0 : cpu.max().item<int64_t>() + 1;
    }
    return m;
}

// The atomic write-back stage keeps two row queues, an aggregation tile and a
// row-permutation buffer in UB. It returns silently when the footprint does not
// fit, which would leave the output zeroed, so the budget is validated here.
inline void CheckScatterAtomicUb(int64_t m, int64_t n, const char *api)
{
    // The atomic stage writes a whole row with DataCopyPad + SetAtomicAdd.
    // Atomic GM writes require 32-byte alignment, and row `t` starts at
    // t * n floats; only n % 8 == 0 keeps every row start aligned.
    TORCH_CHECK(n % 8 == 0, api,
                ": the 3-D b path accumulates with atomic writes and requires "
                "n % 8 == 0 for 32-byte row alignment, got n = ", n);
    const uint32_t blocks = VectorBlocks(m);
    const uint32_t rowsPerBlock =
        static_cast<uint32_t>((m + static_cast<int64_t>(blocks) - 1) / blocks);
    const uint32_t ubElements =
        AlignUp8(std::max<uint32_t>(static_cast<uint32_t>(n), 8U));
    const uint64_t need = 5ULL * ubElements * sizeof(float) +
                          static_cast<uint64_t>(2) * rowsPerBlock * sizeof(uint32_t) +
                          256ULL;
    TORCH_CHECK(need <= GMM_UB_AVAILABLE, api,
                ": gather_mm_scatter accumulation needs ", need,
                " bytes of UB for m = ", m, ", n = ", n, " (limit ",
                GMM_UB_AVAILABLE, "); reduce n or m");
}

inline ScatterDims CheckScatterInputs(
    const torch::Tensor &a, const torch::Tensor &b,
    const std::optional<torch::Tensor> &idx_a,
    const std::optional<torch::Tensor> &idx_b,
    const std::optional<torch::Tensor> &idx_c,
    const std::optional<int64_t> &num_c,
    const std::optional<torch::Tensor> &out, const char *api)
{
    TORCH_CHECK(a.dim() == 2, api, ": a must be a 2-D tensor");
    TORCH_CHECK(b.dim() == 2 || b.dim() == 3, api,
                ": b must be 2-D [R, N] or 3-D [R, K, N]");
    CheckFeature(a, "a", api);
    CheckFeature(b, "b", api);
    TORCH_CHECK(a.device() == b.device(), api,
                ": a and b must be on the same NPU device");

    ScatterDims dims;
    dims.m = a.size(0);
    dims.k = a.size(1);
    dims.b3d = b.dim() == 3;
    dims.n = dims.b3d ? b.size(2) : b.size(1);
    if (dims.b3d) {
        TORCH_CHECK(b.size(1) == dims.k, api,
                    ": b.size(1) must equal a.size(1) = ", dims.k);
    }

    CheckIndex(idx_a, a, dims.m, "idx_a", api);
    CheckIndex(idx_b, a, dims.m, "idx_b", api);
    CheckIndex(idx_c, a, dims.m, "idx_c", api);
    if (!idx_b) {
        // A null idx_b means arange(m), so b must provide at least m slices;
        // otherwise the kernel would read past the end of b.
        TORCH_CHECK(b.size(0) >= dims.m, api,
                    ": idx_b is omitted, so b.size(0) must be at least m = ",
                    dims.m, ", got ", b.size(0));
    }
    CheckLimit(dims.m, "m", api);
    CheckLimit(dims.k, "k", api);
    CheckLimit(dims.n, "n", api);

    dims.numC = ResolveScatterNumC(idx_c, dims.m, num_c, out, dims.b3d, api);
    TORCH_CHECK(dims.numC >= 0, api, ": num_c must be non-negative");
    if (!idx_c) {
        // A null idx_c means arange(m), so every target row has to exist.
        TORCH_CHECK(dims.numC >= dims.m, api,
                    ": idx_c is omitted, so num_c must be at least m = ", dims.m,
                    ", got ", dims.numC);
    }
    CheckLimit(dims.numC, "num_c", api);
    if (dims.b3d) {
        // The 3-D path finishes with the atomic AIV stage, which bails out
        // silently when its UB footprint does not fit; reject such shapes here.
        CheckScatterAtomicUb(dims.m, dims.n, api);
        if (out) {
            // Row offsets are aligned by the n % 8 check above; the base address
            // must be 32-byte aligned as well, which excludes contiguous views
            // that carry a non-zero storage offset.
            TORCH_CHECK(reinterpret_cast<uintptr_t>(out->data_ptr()) % 32 == 0, api,
                        ": out must be 32-byte aligned for the 3-D atomic write-back");
        }
    }
    const std::vector<int64_t> shape = dims.b3d
        ? std::vector<int64_t>{dims.numC, dims.n}
        : std::vector<int64_t>{dims.numC, dims.k, dims.n};
    CheckOut(out, shape, a, b, idx_a, idx_b, idx_c, api);
    return dims;
}

// Host copies of the three index vectors. Both scatter paths read the same set,
// only their grouping key differs.
struct ScatterIndices {
    std::vector<uint32_t> idxA;
    std::vector<uint32_t> idxB;
    std::vector<uint32_t> idxC;
};

inline ScatterIndices LoadScatterIndices(const torch::Tensor &a,
                                         const torch::Tensor &b,
                                         const std::optional<torch::Tensor> &idx_a,
                                         const std::optional<torch::Tensor> &idx_b,
                                         const std::optional<torch::Tensor> &idx_c,
                                         const ScatterDims &dims, const char *api)
{
    ScatterIndices indices;
    indices.idxA = LoadIndex(idx_a, dims.m, a.size(0), "idx_a", api);
    indices.idxB = LoadIndex(idx_b, dims.m, b.size(0), "idx_b", api);
    indices.idxC = LoadIndex(idx_c, dims.m, dims.numC, "idx_c", api);
    return indices;
}

inline ScatterGroups BuildScatterGroups(
    const torch::Tensor &a, const torch::Tensor &b,
    const std::optional<torch::Tensor> &idx_a,
    const std::optional<torch::Tensor> &idx_b,
    const std::optional<torch::Tensor> &idx_c,
    const ScatterDims &dims, const char *api)
{
    const ScatterIndices indices =
        LoadScatterIndices(a, b, idx_a, idx_b, idx_c, dims, api);
    ScatterGroups groups;
    std::vector<uint32_t> rowPerm;
    std::vector<uint32_t> idxBPerm;
    if (dims.b3d) {
        // 3-D path: group by the b slice, then map every row to its idx_c target.
        BuildGrouping(indices.idxB, indices.idxA, indices.idxB, groups.seqlens,
                      groups.groupOffsets, rowPerm, groups.idxAPerm, idxBPerm,
                      groups.idxBOrCGroup, groups.numGroups);
        groups.scatterIdx.resize(static_cast<size_t>(dims.m));
        for (int64_t i = 0; i < dims.m; ++i) {
            groups.scatterIdx[static_cast<size_t>(i)] =
                indices.idxC[static_cast<size_t>(rowPerm[static_cast<size_t>(i)])];
        }
    } else {
        // 2-D path: group by the target row and keep the permuted idx_b per row.
        BuildGrouping(indices.idxC, indices.idxA, indices.idxB, groups.seqlens,
                      groups.groupOffsets, rowPerm, groups.idxAPerm, idxBPerm,
                      groups.idxBOrCGroup, groups.numGroups);
        groups.scatterIdx = idxBPerm;
    }
    return groups;
}

inline void LaunchScatterK1(const torch::Tensor &a, const torch::Tensor &b,
                            const ScatterDims &dims,
                            const ScatterGroups &groups,
                            const torch::Tensor &result, aclrtStream stream,
                            GatherMmK1Launcher launchK1,
                            GatherMmAtomicLauncher launchAtomic)
{
    auto seglenDev = ToDeviceInt32(groups.seqlens, a.device());
    auto offsetsDev = ToDeviceInt32(groups.groupOffsets, a.device());
    auto idxAPermDev = ToDeviceInt32(groups.idxAPerm, a.device());
    auto idxBGroupDev = ToDeviceInt32(groups.idxBOrCGroup, a.device());
    auto scatterIdxDev = ToDeviceInt32(groups.scatterIdx, a.device());
    auto workspace = torch::empty({dims.m, dims.n}, a.options());

    auto featuresA = a.contiguous();
    auto featuresB = b.contiguous();
    if (featuresA.data_ptr() != a.data_ptr() ||
        featuresB.data_ptr() != b.data_ptr()) {
        c10_npu::npuSynchronizeDevice();
    }

    const uint32_t m = static_cast<uint32_t>(dims.m);
    const uint32_t k = static_cast<uint32_t>(dims.k);
    const uint32_t n = static_cast<uint32_t>(dims.n);
    uint32_t nTile = 0;
    uint32_t kTile = 0;
    ComputeNarrowTiling(dims.n, dims.k, nTile, kTile);
    launchK1(CubeBlocks(groups.numGroups), stream, featuresA.data_ptr(),
             featuresB.data_ptr(), workspace.data_ptr(), seglenDev.data_ptr(),
             offsetsDev.data_ptr(), idxAPermDev.data_ptr(),
             idxBGroupDev.data_ptr(), m, k, n, groups.numGroups, nTile, kTile);
    launchAtomic(VectorBlocks(dims.m), stream, workspace.data_ptr(),
                 result.data_ptr(), scatterIdxDev.data_ptr(), m, n);
}

inline void LaunchScatterK2(const torch::Tensor &a, const torch::Tensor &b,
                            const ScatterDims &dims,
                            const ScatterGroups &groups,
                            const torch::Tensor &result, aclrtStream stream,
                            GatherMmK2Launcher launchK2)
{
    auto seglenDev = ToDeviceInt32(groups.seqlens, a.device());
    auto offsetsDev = ToDeviceInt32(groups.groupOffsets, a.device());
    auto idxAPermDev = ToDeviceInt32(groups.idxAPerm, a.device());
    auto idxBPermDev = ToDeviceInt32(groups.scatterIdx, a.device());
    auto idxCGroupDev = ToDeviceInt32(groups.idxBOrCGroup, a.device());

    auto featuresA = a.contiguous();
    auto featuresB = b.contiguous();
    if (featuresA.data_ptr() != a.data_ptr() ||
        featuresB.data_ptr() != b.data_ptr()) {
        c10_npu::npuSynchronizeDevice();
    }

    uint32_t nTile = 0;
    uint32_t kTile = 0;
    ComputeNarrowTiling(dims.n, dims.k, nTile, kTile);
    launchK2(CubeBlocks(groups.numGroups), stream, featuresA.data_ptr(),
             featuresB.data_ptr(), result.data_ptr(), seglenDev.data_ptr(),
             offsetsDev.data_ptr(), idxAPermDev.data_ptr(),
             idxBPermDev.data_ptr(), idxCGroupDev.data_ptr(),
             static_cast<uint32_t>(dims.m), static_cast<uint32_t>(dims.k),
             static_cast<uint32_t>(dims.n), groups.numGroups, nTile);
}

// ---------------------------------------------------------------------------
// GatherMMScatter:
//   B 3-D: C[idx_c[r], :] += A[idx_a[r], :] @ B[idx_b[r], :, :]  (atomic)
//   B 2-D: C[idx_c[r], :, :] += outer(A[idx_a[r], :], B[idx_b[r], :])
// ---------------------------------------------------------------------------
inline torch::Tensor RunGatherMmScatter(
    const torch::Tensor &a, const torch::Tensor &b,
    const std::optional<torch::Tensor> &idx_a,
    const std::optional<torch::Tensor> &idx_b,
    const std::optional<torch::Tensor> &idx_c,
    const std::optional<int64_t> &num_c,
    const std::optional<torch::Tensor> &out, const char *api,
    GatherMmK1Launcher launchK1, GatherMmAtomicLauncher launchAtomic,
    GatherMmK2Launcher launchK2)
{
    const ScatterDims dims =
        CheckScatterInputs(a, b, idx_a, idx_b, idx_c, num_c, out, api);
    c10::DeviceGuard guard(a.device());
    auto stream = c10_npu::getCurrentNPUStream(a.get_device()).stream();
    const std::vector<int64_t> shape = dims.b3d
        ? std::vector<int64_t>{dims.numC, dims.n}
        : std::vector<int64_t>{dims.numC, dims.k, dims.n};
    auto result = MakeOut(out, shape, a);
    MemsetAsync(result, stream, api);
    if (dims.m == 0 || dims.k == 0 || dims.n == 0) return result;

    const ScatterGroups groups =
        BuildScatterGroups(a, b, idx_a, idx_b, idx_c, dims, api);
    if (dims.b3d) {
        LaunchScatterK1(a, b, dims, groups, result, stream, launchK1,
                        launchAtomic);
    } else {
        LaunchScatterK2(a, b, dims, groups, result, stream, launchK2);
    }
    return result;
}

#endif  // OPSGNN_ENABLE_GATHER_MM_HOST

}  // namespace detail
}  // namespace gather_mm
}  // namespace ops_gnn

#endif  // OPS_GNN_GATHER_MM_SCATTER_UTILS_H

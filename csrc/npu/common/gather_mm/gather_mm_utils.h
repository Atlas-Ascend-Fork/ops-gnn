/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_GNN_GATHER_MM_UTILS_H
#define OPS_GNN_GATHER_MM_UTILS_H

#include <cstdint>

#ifdef OPSGNN_ENABLE_GATHER_MM_HOST
#include <algorithm>
#include <limits>
#include <optional>
#include <vector>
#include <c10/core/DeviceGuard.h>
#include <torch/extension.h>
#include "acl/acl.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "tiling/platform/platform_ascendc.h"
#endif

namespace ops_gnn {
namespace gather_mm {

constexpr uint32_t GMM_BLOCK_LENGTH = 16;
constexpr uint32_t GMM_C0_FLOAT = 8;
constexpr uint32_t GMM_FRACTAL_SIZE = 16 * 8;
constexpr uint32_t GMM_BUFFER_NUM = 2;
constexpr uint32_t GMM_L0A_BUFFER_BYTES = 32 * 1024;
constexpr uint32_t GMM_L0B_BUFFER_BYTES = 32 * 1024;
constexpr uint32_t GMM_L0C_BUFFER_BYTES = 64 * 1024;
constexpr uint32_t GMM_MAX_KTILE = 64;
constexpr uint32_t GMM_MAX_NTILE = 64;
constexpr uint32_t GMM_UB_AVAILABLE = 192 * 1024;

#ifdef OPSGNN_ENABLE_GATHER_MM_HOST

using GatherMmK1Launcher = void (*)(uint32_t, aclrtStream, void *, void *, void *,
                                    void *, void *, void *, void *, uint32_t,
                                    uint32_t, uint32_t, uint32_t, uint32_t,
                                    uint32_t);
using GatherMmWritebackLauncher = void (*)(uint32_t, aclrtStream, void *, void *,
                                           void *, uint32_t, uint32_t);

namespace detail {

inline void CheckFeature(const torch::Tensor &tensor, const char *name, const char *api)
{
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1, api,
                ": ", name, " must be on the NPU device");
    TORCH_CHECK(tensor.scalar_type() == at::kFloat, api, ": ", name,
                " must be float32; GatherMM on Ascend supports fp32 only");
}

inline void CheckIndex(const std::optional<torch::Tensor> &idx, const torch::Tensor &feature,
                       int64_t length, const char *name, const char *api)
{
    if (!idx) return;
    TORCH_CHECK(idx->device().type() == c10::DeviceType::PrivateUse1 &&
                    idx->get_device() == feature.get_device(),
                api, ": ", name, " must be on the same NPU device as the features");
    TORCH_CHECK(idx->dim() == 1, api, ": ", name, " must be a 1-D tensor");
    TORCH_CHECK(idx->numel() == length, api, ": len(", name, ") must equal ",
                length, ", got ", idx->numel());
    TORCH_CHECK(idx->scalar_type() == at::kInt || idx->scalar_type() == at::kLong,
                api, ": ", name, " must be int32 or int64");
}

inline void CheckOut(const std::optional<torch::Tensor> &out,
                     const std::vector<int64_t> &shape, const torch::Tensor &a,
                     const torch::Tensor &b,
                     const std::optional<torch::Tensor> &idx_a,
                     const std::optional<torch::Tensor> &idx_b,
                     const std::optional<torch::Tensor> &idx_c, const char *api)
{
    if (!out) return;
    TORCH_CHECK(out->sizes().vec() == shape, api, ": out must have shape ",
                c10::IntArrayRef(shape));
    TORCH_CHECK(out->scalar_type() == at::kFloat, api,
                ": out must be float32");
    TORCH_CHECK(out->device() == a.device(), api,
                ": out must live on the same NPU device as the inputs");
    TORCH_CHECK(out->is_contiguous(), api, ": out must be contiguous");
    TORCH_CHECK(!out->requires_grad(), api,
                ": out must not require gradients (forward-only operator)");
    TORCH_CHECK(!out->is_alias_of(a) && !out->is_alias_of(b), api,
                ": out must not alias the feature tensors");
    if (idx_a) TORCH_CHECK(!out->is_alias_of(*idx_a), api, ": out must not alias idx_a");
    if (idx_b) TORCH_CHECK(!out->is_alias_of(*idx_b), api, ": out must not alias idx_b");
    if (idx_c) TORCH_CHECK(!out->is_alias_of(*idx_c), api, ": out must not alias idx_c");
}

template <typename IdT>
inline std::vector<uint32_t> LoadIndexValues(const torch::Tensor &cpu, int64_t length,
                                             int64_t limit, const char *name,
                                             const char *api)
{
    const IdT *ptr = cpu.data_ptr<IdT>();
    std::vector<uint32_t> values(static_cast<size_t>(length));
    for (int64_t i = 0; i < length; ++i) {
        const int64_t v = static_cast<int64_t>(ptr[i]);
        TORCH_CHECK(v >= 0 && v < limit, api, ": ", name, "[", i, "] = ", v,
                    " is out of range [0, ", limit, ")");
        values[static_cast<size_t>(i)] = static_cast<uint32_t>(v);
    }
    return values;
}

inline std::vector<uint32_t> LoadIndex(const std::optional<torch::Tensor> &idx,
                                       int64_t length, int64_t limit,
                                       const char *name, const char *api)
{
    if (!idx) {
        std::vector<uint32_t> arange(static_cast<size_t>(length));
        for (int64_t i = 0; i < length; ++i) {
            arange[static_cast<size_t>(i)] = static_cast<uint32_t>(i);
        }
        return arange;
    }
    auto cpu = idx->to(torch::kCPU).contiguous();
    if (cpu.scalar_type() == at::kInt) {
        return LoadIndexValues<int32_t>(cpu, length, limit, name, api);
    }
    return LoadIndexValues<int64_t>(cpu, length, limit, name, api);
}

inline torch::Tensor ToDeviceInt32(const std::vector<uint32_t> &values,
                                   const torch::Device &device)
{
    const int64_t count = static_cast<int64_t>(values.size());
    auto cpu = torch::from_blob(const_cast<uint32_t *>(values.data()),
                                {count},
                                torch::TensorOptions().dtype(torch::kInt32))
                   .clone();
    return cpu.to(device);
}

struct GroupEntry {
    uint32_t key;
    uint32_t row;
};

inline bool GroupEntryCmp(const GroupEntry &lhs, const GroupEntry &rhs)
{
    return lhs.key < rhs.key;
}

// Stable-sort rows by group key and build contiguous-group metadata.
inline void BuildGrouping(const std::vector<uint32_t> &keys,
                          const std::vector<uint32_t> &idx_a,
                          const std::vector<uint32_t> &idx_b,
                          std::vector<uint32_t> &seglen,
                          std::vector<uint32_t> &groupOffsets,
                          std::vector<uint32_t> &rowPerm,
                          std::vector<uint32_t> &idxAPerm,
                          std::vector<uint32_t> &idxBPerm,
                          std::vector<uint32_t> &keyGroup,
                          uint32_t &numGroups)
{
    const uint32_t m = static_cast<uint32_t>(keys.size());
    std::vector<GroupEntry> entries(m);
    for (uint32_t i = 0; i < m; ++i) {
        entries[i].key = keys[i];
        entries[i].row = i;
    }
    std::stable_sort(entries.begin(), entries.end(), GroupEntryCmp);

    rowPerm.resize(m);
    idxAPerm.resize(m);
    idxBPerm.resize(m);

    seglen.clear();
    groupOffsets.clear();
    keyGroup.clear();
    uint32_t offset = 0;
    numGroups = 0;
    uint32_t i = 0;
    while (i < m) {
        const uint32_t curKey = entries[i].key;
        uint32_t j = i;
        while (j < m && entries[j].key == curKey) ++j;
        seglen.push_back(j - i);
        groupOffsets.push_back(offset);
        keyGroup.push_back(curKey);
        for (uint32_t r = i; r < j; ++r) {
            const uint32_t origRow = entries[r].row;
            rowPerm[offset] = origRow;
            idxAPerm[offset] = idx_a[origRow];
            idxBPerm[offset] = idx_b[origRow];
            ++offset;
        }
        ++numGroups;
        i = j;
    }
}

// Tiling policy: nTile <= 64 and a multiple of 16, kTile <= 64 and a multiple
// of 8 (float C0).
inline void ComputeNarrowTiling(int64_t n, int64_t k, uint32_t &nTile, uint32_t &kTile)
{
    uint32_t nt = GMM_MAX_NTILE;
    if (nt > static_cast<uint32_t>(std::min<int64_t>(n, std::numeric_limits<uint32_t>::max()))) {
        nt = static_cast<uint32_t>(n);
    }
    nt = (nt / GMM_BLOCK_LENGTH) * GMM_BLOCK_LENGTH;
    if (nt == 0) nt = GMM_BLOCK_LENGTH;
    nTile = nt;

    uint32_t kt = GMM_MAX_KTILE;
    if (kt > static_cast<uint32_t>(std::min<int64_t>(k, std::numeric_limits<uint32_t>::max()))) {
        kt = static_cast<uint32_t>(k);
    }
    kt = (kt / GMM_C0_FLOAT) * GMM_C0_FLOAT;
    if (kt == 0) kt = GMM_C0_FLOAT;
    kTile = kt;
}

inline uint32_t AicCores()
{
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    uint32_t cores = 0;
    if (platform != nullptr) {
        cores = platform->GetCoreNumAic();
    }
    return cores;
}

// Kernels are launched as MIX_AIC_1_1, so a block is one AIC + one AIV and the
// block count is bounded by the AIC count (20 cores on A2/A3).
inline uint32_t MixBlockCap()
{
    const uint32_t cores = AicCores();
    const uint32_t cap = cores == 0 ? 20U : std::min<uint32_t>(cores, 20U);
    return cap == 0 ? 1U : cap;
}

inline uint32_t CubeBlocks(uint32_t numGroups)
{
    if (numGroups == 0) return 1;
    return std::min<uint32_t>(numGroups, MixBlockCap());
}

inline uint32_t VectorBlocks(int64_t rows)
{
    if (rows <= 0) return 1;
    const uint32_t rowsU = static_cast<uint32_t>(
        std::min<int64_t>(rows, std::numeric_limits<uint32_t>::max()));
    return std::min<uint32_t>(rowsU, MixBlockCap());
}

inline uint32_t AlignUp8(uint32_t value)
{
    return (value + 7U) / 8U * 8U;
}

// The AIV write-back stage keeps a row-permutation buffer plus double-buffered
// in/out row queues in UB. Both the feature width N and the rows owned by one
// block, ceil(M / blocks), contribute to the footprint, so a narrow N can still
// overflow when M is large. Validate the combined budget here: otherwise every
// AIV returns silently from the kernel and leaves the output unwritten.
inline void CheckWritebackUb(int64_t m, int64_t n, const char *api)
{
    const uint32_t blocks = VectorBlocks(m);
    const uint32_t rowsPerBlock =
        static_cast<uint32_t>((m + static_cast<int64_t>(blocks) - 1) / blocks);
    const uint32_t permElems = AlignUp8(std::max<uint32_t>(rowsPerBlock, 8U));
    const uint32_t ubElements = AlignUp8(std::max<uint32_t>(
        static_cast<uint32_t>(n), 8U));
    const uint64_t need = 4ULL * ubElements * sizeof(float) +
                          static_cast<uint64_t>(permElems) * sizeof(uint32_t);
    TORCH_CHECK(need <= GMM_UB_AVAILABLE, api,
                ": gather_mm write-back needs ", need, " bytes of UB for m = ",
                m, ", n = ", n, " (limit ", GMM_UB_AVAILABLE,
                "); reduce m or n");
}

inline void MemsetAsync(const torch::Tensor &tensor, aclrtStream stream, const char *api)
{
    const size_t bytes = static_cast<size_t>(tensor.numel()) *
                         static_cast<size_t>(tensor.element_size());
    if (bytes == 0) return;
    const aclError err = aclrtMemsetAsync(tensor.data_ptr(), bytes, 0, bytes, stream);
    TORCH_CHECK(err == ACL_SUCCESS, api, ": aclrtMemsetAsync failed, error code ", err);
}

inline void CheckLimit(int64_t value, const char *name, const char *api)
{
    TORCH_CHECK(value >= 0 && value <= std::numeric_limits<uint32_t>::max(), api,
                ": ", name, " = ", value, " exceeds the uint32 kernel limit");
}

inline std::vector<int64_t> GatherMmOutShape(int64_t m, int64_t n)
{
    return {m, n};
}

inline torch::Tensor MakeOut(const std::optional<torch::Tensor> &out,
                             const std::vector<int64_t> &shape,
                             const torch::Tensor &like)
{
    return out ? *out : torch::empty(shape, like.options());
}

}  // namespace detail

// ---------------------------------------------------------------------------
// GatherMM: C[r, :] = A[idx_a[r], :] @ B[idx_b[r], :, :]   (B is 3-D)
// ---------------------------------------------------------------------------
namespace detail {

struct GatherMmDims {
    int64_t m = 0;
    int64_t k = 0;
    int64_t n = 0;
};

struct GatherMmGroups {
    std::vector<uint32_t> seqlens;
    std::vector<uint32_t> groupOffsets;
    std::vector<uint32_t> rowPerm;
    std::vector<uint32_t> idxAPerm;
    std::vector<uint32_t> idxBGroup;
    uint32_t numGroups = 0;
};

inline GatherMmDims CheckGatherMmInputs(const torch::Tensor &a,
                                        const torch::Tensor &b,
                                        const std::optional<torch::Tensor> &idx_a,
                                        const std::optional<torch::Tensor> &idx_b,
                                        const std::optional<torch::Tensor> &out,
                                        const char *api)
{
    TORCH_CHECK(a.dim() == 2, api, ": a must be a 2-D tensor");
    TORCH_CHECK(b.dim() == 3, api, ": b must be a 3-D tensor [R, K, N]");
    CheckFeature(a, "a", api);
    CheckFeature(b, "b", api);
    TORCH_CHECK(a.device() == b.device(), api,
                ": a and b must be on the same NPU device");

    const int64_t m = a.size(0);
    const int64_t k = a.size(1);
    const int64_t n = b.size(2);
    TORCH_CHECK(b.size(1) == k, api, ": b.size(1) must equal a.size(1) = ", k);
    CheckIndex(idx_a, a, m, "idx_a", api);
    CheckIndex(idx_b, a, m, "idx_b", api);
    if (!idx_b) {
        // A null idx_b means arange(m), so B must provide at least m slices;
        // otherwise the Cube kernel would read past the end of B.
        TORCH_CHECK(b.size(0) >= m, api,
                    ": idx_b is omitted, so b.size(0) must be at least m = ", m,
                    ", got ", b.size(0));
    }
    CheckLimit(m, "m", api);
    CheckLimit(k, "k", api);
    CheckLimit(n, "n", api);
    CheckWritebackUb(m, n, api);
    CheckOut(out, GatherMmOutShape(m, n), a, b, idx_a, idx_b, std::nullopt, api);
    return GatherMmDims{m, k, n};
}

inline GatherMmGroups BuildGatherMmGroups(const torch::Tensor &a,
                                          const torch::Tensor &b,
                                          const std::optional<torch::Tensor> &idx_a,
                                          const std::optional<torch::Tensor> &idx_b,
                                          const GatherMmDims &dims, const char *api)
{
    const std::vector<uint32_t> idx_a_host =
        LoadIndex(idx_a, dims.m, a.size(0), "idx_a", api);
    const std::vector<uint32_t> idx_b_host =
        LoadIndex(idx_b, dims.m, b.size(0), "idx_b", api);

    GatherMmGroups groups;
    std::vector<uint32_t> idxBPerm;
    BuildGrouping(idx_b_host, idx_a_host, idx_b_host, groups.seqlens,
                  groups.groupOffsets, groups.rowPerm, groups.idxAPerm,
                  idxBPerm, groups.idxBGroup, groups.numGroups);
    return groups;
}

inline void LaunchGatherMm(const torch::Tensor &a, const torch::Tensor &b,
                           const GatherMmDims &dims,
                           const GatherMmGroups &groups,
                           const torch::Tensor &result, aclrtStream stream,
                           GatherMmK1Launcher launchK1,
                           GatherMmWritebackLauncher launchWriteback)
{
    auto seglenDev = ToDeviceInt32(groups.seqlens, a.device());
    auto groupOffsetsDev = ToDeviceInt32(groups.groupOffsets, a.device());
    auto idxAPermDev = ToDeviceInt32(groups.idxAPerm, a.device());
    auto idxBGroupDev = ToDeviceInt32(groups.idxBGroup, a.device());
    auto rowPermDev = ToDeviceInt32(groups.rowPerm, a.device());

    auto workspace = torch::empty({dims.m, dims.n}, a.options());
    uint32_t nTile = 0;
    uint32_t kTile = 0;
    ComputeNarrowTiling(dims.n, dims.k, nTile, kTile);

    auto featuresA = a.contiguous();
    auto featuresB = b.contiguous();
    if (featuresA.data_ptr() != a.data_ptr() ||
        featuresB.data_ptr() != b.data_ptr()) {
        // The raw AscendC launches are invisible to PyTorch's copy machinery;
        // make sure an implicit strided copy landed before the kernel reads it.
        c10_npu::npuSynchronizeDevice();
    }

    const uint32_t m = static_cast<uint32_t>(dims.m);
    const uint32_t k = static_cast<uint32_t>(dims.k);
    const uint32_t n = static_cast<uint32_t>(dims.n);
    launchK1(CubeBlocks(groups.numGroups), stream, featuresA.data_ptr(),
             featuresB.data_ptr(), workspace.data_ptr(), seglenDev.data_ptr(),
             groupOffsetsDev.data_ptr(), idxAPermDev.data_ptr(),
             idxBGroupDev.data_ptr(), m, k, n, groups.numGroups, nTile, kTile);
    launchWriteback(VectorBlocks(dims.m), stream, workspace.data_ptr(),
                    result.data_ptr(), rowPermDev.data_ptr(), m, n);
}

}  // namespace detail

// ---------------------------------------------------------------------------
// GatherMM: C[r, :] = A[idx_a[r], :] @ B[idx_b[r], :, :]   (B is 3-D)
// ---------------------------------------------------------------------------
inline torch::Tensor RunGatherMm(const torch::Tensor &a, const torch::Tensor &b,
                                 const std::optional<torch::Tensor> &idx_a,
                                 const std::optional<torch::Tensor> &idx_b,
                                 const std::optional<torch::Tensor> &out,
                                 const char *api, GatherMmK1Launcher launchK1,
                                 GatherMmWritebackLauncher launchWriteback)
{
    const detail::GatherMmDims dims =
        detail::CheckGatherMmInputs(a, b, idx_a, idx_b, out, api);
    c10::DeviceGuard guard(a.device());
    auto stream = c10_npu::getCurrentNPUStream(a.get_device()).stream();
    auto result = detail::MakeOut(out, detail::GatherMmOutShape(dims.m, dims.n), a);

    if (dims.m == 0 || dims.k == 0 || dims.n == 0) {
        detail::MemsetAsync(result, stream, api);
        return result;
    }

    const detail::GatherMmGroups groups =
        detail::BuildGatherMmGroups(a, b, idx_a, idx_b, dims, api);
    detail::LaunchGatherMm(a, b, dims, groups, result, stream, launchK1,
                          launchWriteback);
    return result;
}

#endif  // OPSGNN_ENABLE_GATHER_MM_HOST

}  // namespace gather_mm
}  // namespace ops_gnn

#endif  // OPS_GNN_GATHER_MM_UTILS_H

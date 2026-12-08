/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sddmm_coo.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <c10/core/DeviceGuard.h>
#include "tiling/platform/platform_ascendc.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

#include "sddmm_coo/op_kernel/arch22/sddmm_coo.h"
#include "sddmm_coo/op_kernel/arch22/sddmm_coo_tiling.h"

namespace opsgnn {

namespace {

constexpr uint32_t kSddmmUbReserved = 2 * 1024;
constexpr uint32_t kSddmmAlignBytes = 32;
constexpr uint32_t kSddmmMaxDotBatch = 255;
constexpr uint32_t kSddmmMaxBatch = 4095;

struct SddmmCooOpInfo {
    uint32_t code;
    bool useLhs;
    bool useRhs;
};

SddmmCooOpInfo ResolveOp(const std::string& op)
{
    if (op == "dot") return {SDDMM_COO_OP_DOT, true, true};
    if (op == "add") return {SDDMM_COO_OP_ADD, true, true};
    if (op == "sub") return {SDDMM_COO_OP_SUB, true, true};
    if (op == "mul") return {SDDMM_COO_OP_MUL, true, true};
    if (op == "div") return {SDDMM_COO_OP_DIV, true, true};
    if (op == "copy_lhs") return {SDDMM_COO_OP_COPY_LHS, true, false};
    if (op == "copy_rhs") return {SDDMM_COO_OP_COPY_RHS, false, true};
    TORCH_CHECK(false, "sddmm_coo: op must be dot, add, sub, mul, div, copy_lhs or copy_rhs");
    return {SDDMM_COO_OP_DOT, true, true};
}

uint32_t ResolveTarget(int64_t target, const char* name)
{
    TORCH_CHECK(target >= 0 && target <= 2,
                "sddmm_coo: ", name, " must be 0 (src), 1 (edge) or 2 (dst)");
    return static_cast<uint32_t>(target);
}

uint32_t AlignElementCount(int64_t dim, int64_t elementBytes)
{
    const uint64_t safeElementBytes =
        elementBytes > 0 ? static_cast<uint64_t>(elementBytes) : 1;
    const uint64_t bytes = static_cast<uint64_t>(dim) * safeElementBytes;
    const uint64_t aligned = (bytes + kSddmmAlignBytes - 1) / kSddmmAlignBytes * kSddmmAlignBytes;
    return static_cast<uint32_t>(aligned / safeElementBytes);
}

void CheckTensor(const torch::Tensor& tensor, const c10::Device& device, const char* name)
{
    TORCH_CHECK(tensor.defined(), "sddmm_coo: ", name, " must be defined");
    TORCH_CHECK(tensor.device() == device, "sddmm_coo: ", name, " must be on the same NPU");
}

void CheckIndexPair(const torch::Tensor& row, const torch::Tensor& col)
{
    TORCH_CHECK(row.dim() == 1 && col.dim() == 1,
                "sddmm_coo: row and col must be one-dimensional");
    TORCH_CHECK(row.numel() == col.numel(),
                "sddmm_coo: row and col must have the same number of edges");
    TORCH_CHECK((row.scalar_type() == at::kInt || row.scalar_type() == at::kLong) &&
                col.scalar_type() == row.scalar_type(),
                "sddmm_coo: row and col must have the same int32/int64 dtype");
}

bool AnyTargetUsesIndex(uint32_t lhsTarget, uint32_t rhsTarget)
{
    return lhsTarget != SDDMM_COO_TARGET_EDGE || rhsTarget != SDDMM_COO_TARGET_EDGE;
}

torch::Tensor IndexUpperBound(const torch::Tensor& row, const torch::Tensor& col)
{
    return at::maximum(row.max(), col.max());
}

void AccumulateTargetBound(torch::Tensor& valid, const torch::Tensor& row,
                           const torch::Tensor& col, const torch::Tensor* feature,
                           uint32_t target)
{
    if (feature == nullptr) {
        return;
    }
    if (target == SDDMM_COO_TARGET_EDGE) {
        return;
    }
    const torch::Tensor& index = target == SDDMM_COO_TARGET_SRC ? row : col;
    valid = valid.logical_and(index.lt(feature->size(0)).all());
}

void CheckTargetBound(const torch::Tensor& row, const torch::Tensor& col,
                      const torch::Tensor* feature, uint32_t target, const char* name)
{
    if (feature == nullptr || target == SDDMM_COO_TARGET_EDGE) {
        return;
    }
    const bool isSrc = target == SDDMM_COO_TARGET_SRC;
    const torch::Tensor& index = isSrc ? row : col;
    TORCH_CHECK(index.lt(feature->size(0)).all().item<bool>(),
                "sddmm_coo: ", isSrc ? "row" : "col", " index is out of range for ", name);
}

void CheckCooIndices(const torch::Tensor& row, const torch::Tensor& col,
                     const torch::Tensor* lhsPtr, uint32_t lhsTarget,
                     const torch::Tensor* rhsPtr, uint32_t rhsTarget, int64_t nnz)
{
    if (nnz == 0) {
        return;
    }
    const bool isInt64 = row.scalar_type() == at::kLong;
    torch::Tensor rangeOk;
    if (isInt64) {
        rangeOk = IndexUpperBound(row, col).le(std::numeric_limits<int32_t>::max());
    }

    torch::Tensor valid = row.ge(0).all().logical_and(col.ge(0).all());
    AccumulateTargetBound(valid, row, col, lhsPtr, lhsTarget);
    AccumulateTargetBound(valid, row, col, rhsPtr, rhsTarget);
    if (isInt64) {
        valid = valid.logical_and(rangeOk);
    }
    if (valid.item<bool>()) {
        return;
    }

    if (isInt64) {
        TORCH_CHECK(rangeOk.item<bool>(),
                    "sddmm_coo: indices exceed the int32 range");
    }
    TORCH_CHECK(row.ge(0).all().item<bool>() && col.ge(0).all().item<bool>(),
                "sddmm_coo: indices must be non-negative");
    CheckTargetBound(row, col, lhsPtr, lhsTarget, "lhs");
    CheckTargetBound(row, col, rhsPtr, rhsTarget, "rhs");
    TORCH_CHECK(false, "sddmm_coo: invalid COO indices");
}

void CheckTargetRange(const torch::Tensor& feature, uint32_t target,
                      int64_t nnz, const char* name)
{
    if (target != SDDMM_COO_TARGET_EDGE) {
        return;
    }
    TORCH_CHECK(feature.size(0) >= nnz,
                "sddmm_coo: ", name, " has fewer rows than the number of edges");
}

uint32_t ComputeBatchSize(uint32_t opCode, int64_t featDim, int64_t elementBytes,
                          uint32_t alignedNative, uint32_t alignedF32,
                          uint32_t ubBytes)
{
    const uint64_t available = ubBytes - kSddmmUbReserved;
    if (opCode == SDDMM_COO_OP_DOT) {
        uint64_t fixed = 0;
        if (elementBytes == 4) {
            fixed = 4ull * alignedNative * 4;
        } else {
            fixed = 4ull * alignedNative * 2 + 2ull * alignedF32 * 4;
        }
        const uint64_t perBatch = static_cast<uint64_t>(alignedF32) * 4 + 8 +
                                  static_cast<uint64_t>(elementBytes) + 4 +
                                  (elementBytes == 2 ? 4 : 0);
        TORCH_CHECK(fixed + perBatch <= available,
                    "sddmm_coo: feature_dim exceeds UB limit");
        uint64_t batch = (available - fixed) / perBatch;
        batch = std::max<uint64_t>(batch, 1);
        batch = std::min<uint64_t>(batch, kSddmmMaxDotBatch);
        return static_cast<uint32_t>(batch);
    }

    if (opCode == SDDMM_COO_OP_COPY_LHS || opCode == SDDMM_COO_OP_COPY_RHS) {
        const uint64_t fixed = 2ull * alignedNative * elementBytes;
        const uint64_t bufBytes = static_cast<uint64_t>(alignedNative) * elementBytes;
        TORCH_CHECK(fixed + 8 <= available,
                    "sddmm_coo: feature_dim exceeds UB limit");
        uint64_t batch = available / bufBytes;
        batch = std::max<uint64_t>(batch, 1);
        batch = std::min<uint64_t>(batch, kSddmmMaxBatch);
        TORCH_CHECK(fixed + 8ull * batch <= available,
                    "sddmm_coo: feature_dim exceeds UB limit");
        return static_cast<uint32_t>(batch);
    }

    const uint64_t fixed = 6ull * alignedNative * elementBytes +
                           (elementBytes == 2 ? 3ull * alignedF32 * 4 : 0);
    const uint64_t bufBytes = elementBytes == 2
                                  ? static_cast<uint64_t>(alignedF32) * 4
                                  : static_cast<uint64_t>(alignedNative) * elementBytes;
    TORCH_CHECK(fixed + 8 <= available,
                "sddmm_coo: feature_dim exceeds UB limit");
    uint64_t batch = available / (bufBytes * 2);
    batch = std::max<uint64_t>(batch, 1);
    batch = std::min<uint64_t>(batch, kSddmmMaxBatch);
    TORCH_CHECK(fixed + 8ull * batch <= available,
                "sddmm_coo: feature_dim exceeds UB limit");
    return static_cast<uint32_t>(batch);
}

struct SddmmCooFeatures {
    const torch::Tensor* primary;
    int64_t featDim;
    at::ScalarType dtype;
    int64_t elementBytes;
};

std::pair<const torch::Tensor*, const torch::Tensor*> ValidateOperands(
    const SddmmCooOpInfo& info, const std::string& op,
    const std::optional<torch::Tensor>& lhs,
    const std::optional<torch::Tensor>& rhs,
    const c10::Device& device)
{
    const torch::Tensor* lhsPtr = nullptr;
    const torch::Tensor* rhsPtr = nullptr;
    if (info.useLhs) {
        TORCH_CHECK(lhs.has_value(), "sddmm_coo: lhs is required for op ", op);
        CheckTensor(*lhs, device, "lhs");
        lhsPtr = &*lhs;
    } else {
        TORCH_CHECK(!lhs.has_value(), "sddmm_coo: lhs is not used by op ", op);
    }
    if (info.useRhs) {
        TORCH_CHECK(rhs.has_value(), "sddmm_coo: rhs is required for op ", op);
        CheckTensor(*rhs, device, "rhs");
        rhsPtr = &*rhs;
    } else {
        TORCH_CHECK(!rhs.has_value(), "sddmm_coo: rhs is not used by op ", op);
    }
    return {lhsPtr, rhsPtr};
}

SddmmCooFeatures ResolveFeatures(const torch::Tensor* lhsPtr,
                                 const torch::Tensor* rhsPtr)
{
    const torch::Tensor* primary = lhsPtr != nullptr ? lhsPtr : rhsPtr;
    TORCH_CHECK(primary != nullptr, "sddmm_coo: at least one feature tensor is required");
    const at::ScalarType dtype = primary->scalar_type();
    TORCH_CHECK(dtype == at::kHalf || dtype == at::kFloat,
                "sddmm_coo: features must be float16 or float32");
    int64_t featDim = 0;
    for (const torch::Tensor* feature : {lhsPtr, rhsPtr}) {
        if (feature == nullptr) continue;
        TORCH_CHECK(feature->dim() == 2 && feature->size(1) > 0,
                    "sddmm_coo: features must be two-dimensional with a positive feature dim");
        TORCH_CHECK(feature->scalar_type() == dtype,
                    "sddmm_coo: lhs and rhs must have the same dtype");
        TORCH_CHECK(!feature->requires_grad(),
                    "sddmm_coo: autograd is not supported");
        if (featDim == 0) {
            featDim = feature->size(1);
        } else {
            TORCH_CHECK(featDim == feature->size(1),
                        "sddmm_coo: lhs and rhs must have the same feature dim");
        }
    }
    return {primary, featDim, dtype, dtype == at::kFloat ? 4 : 2};
}

void ValidateLimits(int64_t nnz, int64_t featDim,
                    const torch::Tensor* lhsPtr, const torch::Tensor* rhsPtr)
{
    const uint64_t offsetLimit = std::numeric_limits<uint32_t>::max();
    const int64_t dimensionLimit = std::numeric_limits<int32_t>::max();
    TORCH_CHECK(nnz <= dimensionLimit && featDim <= dimensionLimit,
                "sddmm_coo: dimensions exceed int32 limits");
    uint64_t maxRows = static_cast<uint64_t>(nnz);
    for (const torch::Tensor* feature : {lhsPtr, rhsPtr}) {
        if (feature != nullptr) {
            maxRows = std::max<uint64_t>(maxRows, static_cast<uint64_t>(feature->size(0)));
        }
    }
    TORCH_CHECK(maxRows * static_cast<uint64_t>(featDim) <= offsetLimit &&
                static_cast<uint64_t>(nnz) * static_cast<uint64_t>(featDim) <= offsetLimit,
                "sddmm_coo: feature or output offsets exceed uint32 limits");
    TORCH_CHECK(static_cast<uint64_t>(nnz) * sizeof(int32_t) <= offsetLimit,
                "sddmm_coo: COO indices exceed uint32 limits");
}

torch::Tensor BuildOutput(const std::vector<int64_t>& outShape,
                          const std::optional<torch::Tensor>& out,
                          const torch::Tensor& row, const torch::Tensor& col,
                          const torch::Tensor* lhsPtr, const torch::Tensor* rhsPtr,
                          const torch::Tensor& primary, at::ScalarType dtype,
                          const c10::Device& device)
{
    if (!out.has_value()) {
        return torch::empty(outShape, primary.options());
    }
    const torch::Tensor& candidate = *out;
    TORCH_CHECK(candidate.defined(), "sddmm_coo: out must be defined");
    TORCH_CHECK(candidate.device() == device && candidate.scalar_type() == dtype,
                "sddmm_coo: out must match the feature device and dtype");
    TORCH_CHECK(candidate.dim() == static_cast<int64_t>(outShape.size()),
                "sddmm_coo: out has the wrong rank");
    for (size_t i = 0; i < outShape.size(); ++i) {
        TORCH_CHECK(candidate.size(static_cast<int64_t>(i)) == outShape[i],
                    "sddmm_coo: out has the wrong shape");
    }
    TORCH_CHECK(candidate.is_contiguous(), "sddmm_coo: out must be contiguous");
    TORCH_CHECK(!candidate.requires_grad(),
                "sddmm_coo: out must not require gradients");
    TORCH_CHECK(!candidate.is_alias_of(row) && !candidate.is_alias_of(col),
                "sddmm_coo: out must not alias any input storage");
    for (const torch::Tensor* feature : {lhsPtr, rhsPtr}) {
        if (feature != nullptr) {
            TORCH_CHECK(!candidate.is_alias_of(*feature),
                        "sddmm_coo: out must not alias any input storage");
        }
    }
    return candidate;
}

struct SddmmCooLaunchConfig {
    uint32_t blocks;
    uint32_t edgesPerCore;
    uint32_t batchSize;
    uint32_t alignedNative;
    uint32_t alignedF32;
    uint64_t ubBytes;
};

SddmmCooLaunchConfig ComputeLaunchConfig(const SddmmCooOpInfo& info,
                                         int64_t featDim, int64_t elementBytes,
                                         int64_t nnz)
{
    const uint64_t offsetLimit = std::numeric_limits<uint32_t>::max();
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform != nullptr, "sddmm_coo: platform information unavailable");
    uint64_t ubBytes = 0;
    platform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    TORCH_CHECK(ubBytes > kSddmmUbReserved && ubBytes <= offsetLimit,
                "sddmm_coo: invalid platform UB capacity");
    const uint32_t cores = platform->GetCoreNumAiv();
    TORCH_CHECK(cores > 0, "sddmm_coo: no AIV cores available");

    const uint32_t alignedNative = AlignElementCount(featDim, elementBytes);
    const uint32_t alignedF32 = AlignElementCount(featDim, 4);
    const uint32_t batchSize = ComputeBatchSize(
        info.code, featDim, elementBytes, alignedNative, alignedF32,
        static_cast<uint32_t>(ubBytes));

    const uint32_t blocks = static_cast<uint32_t>(std::min<int64_t>(cores, nnz));
    const uint32_t edgesPerCore = static_cast<uint32_t>(
        (nnz + static_cast<int64_t>(blocks) - 1) / static_cast<int64_t>(blocks));
    return {blocks, edgesPerCore, batchSize, alignedNative, alignedF32, ubBytes};
}

void LaunchSddmmCoo(const torch::Tensor& row, const torch::Tensor& col,
                    const torch::Tensor* lhsPtr, const torch::Tensor* rhsPtr,
                    const torch::Tensor& primary, const torch::Tensor& result,
                    const SddmmCooOpInfo& info, int64_t nnz, int64_t featDim,
                    uint32_t lhsTargetCode, uint32_t rhsTargetCode,
                    at::ScalarType dtype, const SddmmCooLaunchConfig& config)
{
    torch::Tensor lhsContiguous;
    torch::Tensor rhsContiguous;
    void* lhsData = nullptr;
    void* rhsData = nullptr;
    if (lhsPtr != nullptr) {
        lhsContiguous = lhsPtr->contiguous();
        lhsData = lhsContiguous.data_ptr();
    }
    if (rhsPtr != nullptr) {
        rhsContiguous = rhsPtr->contiguous();
        rhsData = rhsContiguous.data_ptr();
    }

    torch::Tensor rowIdx = row.contiguous().to(at::kInt).contiguous();
    torch::Tensor colIdx = col.contiguous().to(at::kInt).contiguous();

    std::vector<int32_t> hostTiling = {
        static_cast<int32_t>(nnz),
        static_cast<int32_t>(featDim),
        static_cast<int32_t>(config.blocks),
        static_cast<int32_t>(config.edgesPerCore),
        static_cast<int32_t>(config.batchSize),
        static_cast<int32_t>(dtype == at::kFloat ? SDDMM_COO_DTYPE_FP32 : SDDMM_COO_DTYPE_FP16),
        static_cast<int32_t>(info.code),
        static_cast<int32_t>(lhsTargetCode),
        static_cast<int32_t>(rhsTargetCode),
        static_cast<int32_t>(config.alignedNative),
        static_cast<int32_t>(config.alignedF32),
        static_cast<int32_t>(config.ubBytes)};
    auto tiling = torch::tensor(hostTiling, torch::TensorOptions().dtype(at::kInt)).to(row.device());

    auto npuStream = c10_npu::getCurrentNPUStream(primary.get_device());
    SddmmCoo(config.blocks, npuStream.stream(), lhsData, rhsData,
             rowIdx.data_ptr(), colIdx.data_ptr(), result.data_ptr(), tiling.data_ptr());
}

}  // namespace

torch::Tensor SddmmCooForward(const torch::Tensor& row, const torch::Tensor& col,
                              const std::optional<torch::Tensor>& lhs,
                              const std::optional<torch::Tensor>& rhs,
                              const std::string& op, int64_t lhsTarget, int64_t rhsTarget,
                              const std::optional<torch::Tensor>& out)
{
    const SddmmCooOpInfo info = ResolveOp(op);
    const uint32_t lhsTargetCode = ResolveTarget(lhsTarget, "lhs_target");
    const uint32_t rhsTargetCode = ResolveTarget(rhsTarget, "rhs_target");

    TORCH_CHECK(row.defined() && col.defined(),
                "sddmm_coo: row and col must be defined");
    TORCH_CHECK(row.device().type() == c10::DeviceType::PrivateUse1 &&
                col.device().type() == c10::DeviceType::PrivateUse1,
                "sddmm_coo: row and col must be NPU tensors");
    const c10::Device device = row.device();
    CheckTensor(col, device, "col");
    CheckIndexPair(row, col);

    const auto [lhsPtr, rhsPtr] = ValidateOperands(info, op, lhs, rhs, device);
    const int64_t nnz = row.numel();
    const SddmmCooFeatures features = ResolveFeatures(lhsPtr, rhsPtr);
    const int64_t featDim = features.featDim;
    const at::ScalarType dtype = features.dtype;
    ValidateLimits(nnz, featDim, lhsPtr, rhsPtr);

    c10::DeviceGuard guard(device);
    if (AnyTargetUsesIndex(lhsTargetCode, rhsTargetCode)) {
        CheckCooIndices(row, col, lhsPtr, lhsTargetCode, rhsPtr, rhsTargetCode, nnz);
    }
    if (lhsPtr != nullptr) {
        CheckTargetRange(*lhsPtr, lhsTargetCode, nnz, "lhs");
    }
    if (rhsPtr != nullptr) {
        CheckTargetRange(*rhsPtr, rhsTargetCode, nnz, "rhs");
    }

    const bool isDot = info.code == SDDMM_COO_OP_DOT;
    const std::vector<int64_t> outShape =
        isDot ? std::vector<int64_t>{nnz} : std::vector<int64_t>{nnz, featDim};
    torch::Tensor result = BuildOutput(outShape, out, row, col, lhsPtr, rhsPtr,
                                       *features.primary, dtype, device);
    if (nnz == 0) {
        return result;
    }

    const SddmmCooLaunchConfig config =
        ComputeLaunchConfig(info, featDim, features.elementBytes, nnz);
    LaunchSddmmCoo(row, col, lhsPtr, rhsPtr, *features.primary, result,
                   info, nnz, featDim, lhsTargetCode, rhsTargetCode, dtype, config);
    return result;
}

}  // namespace opsgnn

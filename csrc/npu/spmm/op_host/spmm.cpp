/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Host pipeline of the arch35 (Ascend 950) CSR SpMM family.
//
// ``ops_gnn.spmm``/``bspmm`` reach ``SpmmCsr`` with the operands as the caller
// passed them; this file validates them, folds every middle axis into the batch
// axis of one SIMT launch and maps the result back to the public shape. The
// reduce-specific legacy entry points keep the arch22 signatures and delegate to
// the same pass so both builds share one validation path.
#include "spmm.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <acl/acl.h>
#include <c10/core/DeviceGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include "common/aiv_launch_utils.h"
#include "spmm/op_kernel/arch35/spmm.h"

namespace opsgnn {
namespace {

using at::Tensor;

constexpr int64_t kInt32Limit = 2147483647LL;

// Item, flattened-batch and feature extents of one operand. A rank-1 tensor is
// one scalar per item, so both trailing extents are one.
struct OperandLayout {
    int64_t items;
    int64_t batches;
    int64_t features;
};

int MessageCode(const std::string& op)
{
    if (op == "copy_lhs") return SPMM_CSR_COPY_LHS;
    if (op == "copy_rhs") return SPMM_CSR_COPY_RHS;
    if (op == "add") return SPMM_CSR_ADD;
    if (op == "sub") return SPMM_CSR_SUB;
    if (op == "mul") return SPMM_CSR_MUL;
    if (op == "div") return SPMM_CSR_DIV;
    TORCH_CHECK(false, "spmm_csr: op must be copy_lhs, copy_rhs, add, sub, mul or div");
    return SPMM_CSR_COPY_LHS;
}

int ReduceCode(const std::string& reduce)
{
    if (reduce == "sum") return SPMM_CSR_REDUCE_SUM;
    if (reduce == "mean") return SPMM_CSR_REDUCE_MEAN;
    if (reduce == "min") return SPMM_CSR_REDUCE_MIN;
    if (reduce == "max") return SPMM_CSR_REDUCE_MAX;
    TORCH_CHECK(false, "spmm_csr: reduce must be sum, max, min or mean");
    return SPMM_CSR_REDUCE_SUM;
}

int UnifiedReduceCode(const std::string& reduce)
{
    if (reduce == "sum") return SPMM_CSR_REDUCE_SUM;
    if (reduce == "max") return SPMM_CSR_REDUCE_MAX;
    if (reduce == "min") return SPMM_CSR_REDUCE_MIN;
    TORCH_CHECK(false, "unified_spmm_csr: reduce must be 'sum', 'max' or 'min'");
    return SPMM_CSR_REDUCE_SUM;
}

OperandLayout GetLayout(const Tensor& value)
{
    if (value.dim() == 1) {
        return {value.size(0), 1, 1};
    }
    int64_t batches = 1;
    for (int64_t axis = 1; axis + 1 < value.dim(); ++axis) {
        batches *= value.size(axis);
    }
    return {value.size(0), batches, value.size(-1)};
}

std::vector<int64_t> Trailing(const Tensor& value)
{
    return std::vector<int64_t>(value.sizes().begin() + 1, value.sizes().end());
}

// Broadcasting of the two feature shapes. The kernel can express the result
// when each middle/feature extent of an operand is either one or the output
// extent, which is exactly what the Python layer checks before it calls in.
std::vector<int64_t> BroadcastTrailing(const std::vector<int64_t>& left,
                                       const std::vector<int64_t>& right,
                                       const char* api)
{
    const size_t rank = std::max(left.size(), right.size());
    std::vector<int64_t> out(rank, 1);
    for (size_t axis = 0; axis < rank; ++axis) {
        const int64_t leftSize =
            axis + left.size() >= rank ? left[axis + left.size() - rank] : 1;
        const int64_t rightSize =
            axis + right.size() >= rank ? right[axis + right.size() - rank] : 1;
        TORCH_CHECK(leftSize == rightSize || leftSize == 1 || rightSize == 1,
                    api, ": feature tensors are not broadcastable");
        out[axis] = std::max(leftSize, rightSize);
    }
    return out;
}

void CheckFeature(const Tensor& value, const char* api)
{
    TORCH_CHECK(value.defined() && value.device().type() == c10::DeviceType::PrivateUse1,
                api, ": inputs must be NPU tensors");
    TORCH_CHECK(value.dim() >= 1, api, ": feature tensors must have at least one dimension");
    TORCH_CHECK(value.scalar_type() == at::kHalf || value.scalar_type() == at::kFloat,
                api, ": features must use float16 or float32");
    TORCH_CHECK(!value.requires_grad(), api, ": autograd is not supported");
}

void CheckInputs(const Tensor& indptr, const Tensor& indices, const Tensor& reference,
                 const std::optional<Tensor>& lhs, const std::optional<Tensor>& rhs,
                 const char* api)
{
    TORCH_CHECK(indptr.defined() && indices.defined() &&
                    indptr.device().type() == c10::DeviceType::PrivateUse1 &&
                    indices.device().type() == c10::DeviceType::PrivateUse1,
                api, ": CSR tensors must be NPU tensors");
    TORCH_CHECK(indptr.dim() == 1 && indices.dim() == 1 && indptr.numel() >= 1,
                api, ": CSR tensors must be one-dimensional; indptr must be nonempty");
    CheckFeature(reference, api);
    if (lhs) CheckFeature(*lhs, api);
    if (rhs) CheckFeature(*rhs, api);
    TORCH_CHECK(indptr.device() == reference.device() && indices.device() == reference.device(),
                api, ": CSR tensors and features must be on the same NPU");
    TORCH_CHECK((!lhs || lhs->device() == reference.device()) &&
                    (!rhs || rhs->device() == reference.device()),
                api, ": inputs must be on the same NPU");
    TORCH_CHECK(!lhs || !rhs || lhs->scalar_type() == rhs->scalar_type(),
                api, ": x and rhs must have the same dtype");
}

void CheckOut(const std::optional<Tensor>& out, const Tensor& reference,
              const std::vector<int64_t>& outShape, const Tensor& indptr,
              const Tensor& indices, const std::optional<Tensor>& lhs,
              const std::optional<Tensor>& rhs, const char* api)
{
    if (!out) return;
    TORCH_CHECK(out->defined() && out->is_contiguous() && !out->requires_grad(),
                api, ": out must be contiguous and must not require gradients");
    TORCH_CHECK(out->device() == reference.device() &&
                    out->scalar_type() == reference.scalar_type() &&
                    out->sizes().vec() == outShape,
                api, ": out must match output shape, dtype and device");
    // ``reference`` is only one of the two feature operands; a binary message
    // also reads ``rhs``, so aliasing it would let the kernel overwrite values
    // another output row still has to read.
    TORCH_CHECK(!out->is_alias_of(reference) && !out->is_alias_of(indptr) &&
                    !out->is_alias_of(indices) &&
                    (!lhs || !out->is_alias_of(*lhs)) &&
                    (!rhs || !out->is_alias_of(*rhs)),
                api, ": out must not alias any input storage");
}

void CheckCsr(const Tensor& indptr, const Tensor& indices, int64_t rows, int64_t edges,
              int64_t sources, bool checkIndices, const char* api)
{
    TORCH_CHECK((indptr.scalar_type() == at::kInt || indptr.scalar_type() == at::kLong) &&
                    indices.scalar_type() == indptr.scalar_type(),
                api, ": CSR tensors must have the same int32/int64 dtype");
    // Every invariant is folded into one device reduction so the host pays a
    // single synchronisation instead of one per check; only a violated input
    // takes the slow path below, which keeps the precise error messages.
    std::vector<Tensor> checks;
    checks.push_back(indptr.select(0, 0).eq(0).logical_and(
        indptr.select(0, rows).eq(edges)).reshape({1}));
    checks.push_back(indptr.ge(0).logical_and(indptr.le(edges)).all().reshape({1}));
    if (rows) {
        checks.push_back(
            indptr.slice(0, 1).ge(indptr.slice(0, 0, rows)).all().reshape({1}));
    }
    if (checkIndices && edges) {
        checks.push_back(
            indices.ge(0).logical_and(indices.lt(sources)).all().reshape({1}));
    }
    if (at::cat(checks).all().item<bool>()) {
        return;
    }
    TORCH_CHECK(indptr.select(0, 0).item<int64_t>() == 0 &&
                    indptr.select(0, rows).item<int64_t>() == edges,
                api, ": indptr must start at zero and end at nnz");
    TORCH_CHECK(indptr.ge(0).logical_and(indptr.le(edges)).all().item<bool>(),
                api, ": indptr values out of range");
    if (rows) {
        TORCH_CHECK(indptr.slice(0, 1).ge(indptr.slice(0, 0, rows)).all().item<bool>(),
                    api, ": indptr must be non-decreasing");
    }
    if (checkIndices && edges) {
        TORCH_CHECK(indices.ge(0).logical_and(indices.lt(sources)).all().item<bool>(),
                    api, ": indices out of range");
    }
}

// One flattened kernel operand: [items, batches, features] holding the same
// values as the public tensor. ``contiguous`` also materialises a view.
Tensor Flatten(const std::optional<Tensor>& value, const OperandLayout& layout)
{
    if (!value) {
        return Tensor();
    }
    return value->reshape({layout.items, layout.batches, layout.features}).contiguous();
}

// Schedule one pass and return the public output. ``blocks`` caps the grid at
// the AIV cores, and int32 indexing is selected only when every offset of the
// pass (including the grid stride) fits int32.
Tensor Launch(const Tensor& indptr, const Tensor& indices, const Tensor& reference,
              const std::optional<Tensor>& lhs, const std::optional<Tensor>& rhs,
              const OperandLayout& lhsLayout, const OperandLayout& rhsLayout,
              const std::vector<int64_t>& outShape, const SpmmCsrShape& shape,
              const std::optional<Tensor>& out, int64_t rowElements, int64_t work,
              const char* api)
{
    auto result = out ? *out : at::empty(outShape, reference.options());
    if (work == 0) {
        return result;
    }
    auto ptr = indptr.to(at::kLong).contiguous();
    auto idx = indices.to(at::kLong).contiguous();
    auto lhsFlat = Flatten(lhs, lhsLayout);
    auto rhsFlat = Flatten(rhs, rhsLayout);

    const uint64_t needed = (static_cast<uint64_t>(work) + SPMM_CSR_THREADS - 1) /
                            static_cast<uint64_t>(SPMM_CSR_THREADS);
    const uint32_t blocks = ops_gnn::sparse::ResolveAivCoreNum(
        static_cast<uint32_t>(std::min<uint64_t>(needed, std::numeric_limits<uint32_t>::max())));
    const int64_t smallLimit = kInt32Limit - static_cast<int64_t>(blocks) * SPMM_CSR_THREADS;
    const int64_t edges = indices.numel();
    const bool small = work <= smallLimit && shape.rows <= smallLimit &&
                       edges <= smallLimit && rowElements <= smallLimit &&
                       lhsLayout.items <= smallLimit && rhsLayout.items <= smallLimit;
    auto stream = c10_npu::getCurrentNPUStream(reference.get_device()).stream();
    const aclError status = SpmmCsrLaunch(
        blocks, stream, lhsFlat.defined() ? lhsFlat.data_ptr() : nullptr,
        rhsFlat.defined() ? rhsFlat.data_ptr() : nullptr, result.data_ptr(), ptr.data_ptr(),
        idx.data_ptr(), shape, reference.scalar_type() == at::kFloat, small);
    TORCH_CHECK(status == ACL_SUCCESS, api, ": kernel launch failed, error code ",
                static_cast<int>(status));
    return result;
}

// Shape of one launch: the public output shape, the flattened kernel shape and
// the number of elements one output row owns.
struct SpmmPlan {
    std::vector<int64_t> outShape;
    SpmmCsrShape shape;
    int64_t rowElements;
};

// Broadcast the operands, flatten their middle axes and derive the output
// shape; every operand check that does not depend on `out` lives here.
SpmmPlan MakePlan(const std::optional<Tensor>& lhs, const std::optional<Tensor>& rhs,
                  int32_t message, int32_t reduce, const char* api)
{
    const OperandLayout lhsLayout = lhs ? GetLayout(*lhs) : OperandLayout{0, 1, 1};
    const OperandLayout rhsLayout = rhs ? GetLayout(*rhs) : OperandLayout{0, 1, 1};
    std::vector<int64_t> trailing;
    if (lhs && rhs) {
        trailing = BroadcastTrailing(Trailing(*lhs), Trailing(*rhs), api);
    } else if (lhs) {
        trailing = Trailing(*lhs);
    } else {
        trailing = Trailing(*rhs);
    }
    int64_t batches = 1;
    for (size_t axis = 0; axis + 1 < trailing.size(); ++axis) {
        batches *= trailing[axis];
    }
    const int64_t features = trailing.empty() ? 1 : trailing.back();
    TORCH_CHECK(features > 0, api, ": feature_dim must be positive");
    TORCH_CHECK((!lhs || (lhsLayout.batches == 1 || lhsLayout.batches == batches)) &&
                    (!lhs || lhsLayout.features == 1 || lhsLayout.features == features) &&
                    (!rhs || (rhsLayout.batches == 1 || rhsLayout.batches == batches)) &&
                    (!rhs || rhsLayout.features == 1 || rhsLayout.features == features),
                api, ": batch/feature axes of the operands cannot be broadcast by the kernel");

    SpmmPlan plan;
    plan.outShape.reserve(trailing.size() + 1);
    plan.outShape.push_back(0);  // filled with `rows` by the caller
    plan.outShape.insert(plan.outShape.end(), trailing.begin(), trailing.end());
    plan.shape.batches = batches;
    plan.shape.features = features;
    plan.shape.lhsBatches = lhsLayout.batches;
    plan.shape.lhsFeatures = lhsLayout.features;
    plan.shape.rhsBatches = rhsLayout.batches;
    plan.shape.rhsFeatures = rhsLayout.features;
    plan.shape.reduce = reduce;
    plan.shape.message = message;
    plan.shape.emptyValue = 0.0F;
    plan.rowElements = batches == 0 ? 0 : batches * features;
    TORCH_CHECK(batches == 0 || features <= std::numeric_limits<int64_t>::max() / batches,
                api, ": output size exceeds int64 limits");
    return plan;
}

Tensor RunSpmm(const Tensor& indptr, const Tensor& indices,
               const std::optional<Tensor>& lhs, const std::optional<Tensor>& rhs,
               int32_t message, int32_t reduce, const std::optional<Tensor>& out,
               bool rhsFloatOnly, const std::optional<double>& emptyValue, const char* api)
{
    TORCH_CHECK(lhs.has_value() || rhs.has_value(), api,
                ": at least one feature tensor is required");
    const Tensor& reference = lhs ? *lhs : *rhs;
    CheckInputs(indptr, indices, reference, lhs, rhs, api);
    TORCH_CHECK(!rhsFloatOnly || reference.scalar_type() == at::kFloat,
                api, ": copy_rhs supports only float32");
    const double empty = emptyValue.value_or(0.0);
    TORCH_CHECK(empty == 0.0 ||
                    ((reduce == SPMM_CSR_REDUCE_MAX || reduce == SPMM_CSR_REDUCE_MIN) &&
                     std::isinf(empty)),
                api, ": empty_value must be 0, inf or -inf and is only supported for "
                     "reduce max or min");

    const int64_t rows = indptr.numel() - 1;
    const int64_t edges = indices.numel();
    SpmmPlan plan = MakePlan(lhs, rhs, message, reduce, api);
    plan.outShape.front() = rows;
    plan.shape.rows = rows;
    plan.shape.emptyValue = static_cast<float>(empty);
    const int64_t sources = lhs ? lhs->size(0) : 0;
    TORCH_CHECK(!rhs || rhs->size(0) == edges, api,
                ": rhs.size(0) must equal indices.numel()");

    CheckOut(out, reference, plan.outShape, indptr, indices, lhs, rhs, api);
    CheckCsr(indptr, indices, rows, edges, sources, message != SPMM_CSR_COPY_RHS, api);
    TORCH_CHECK(plan.rowElements == 0 || rows <= std::numeric_limits<int64_t>::max() / plan.rowElements,
                api, ": output size exceeds int64 limits");
    const int64_t work = rows * plan.rowElements;

    const OperandLayout lhsLayout = lhs ? GetLayout(*lhs) : OperandLayout{0, 1, 1};
    const OperandLayout rhsLayout = rhs ? GetLayout(*rhs) : OperandLayout{0, 1, 1};
    c10::DeviceGuard guard(reference.device());
    return Launch(indptr, indices, reference, lhs, rhs, lhsLayout, rhsLayout, plan.outShape,
                  plan.shape, out, plan.rowElements, work, api);
}

Tensor RunCopyLhs(const Tensor& indptr, const Tensor& indices, const Tensor& x,
                  const std::optional<Tensor>& out, int32_t reduce, const char* api)
{
    TORCH_CHECK(x.defined() && (x.dim() == 2 || x.dim() == 3) &&
                    x.scalar_type() == at::kHalf,
                api, ": x must be a two- or three-dimensional float16 tensor");
    return RunSpmm(indptr, indices, x, std::nullopt, SPMM_CSR_COPY_LHS, reduce, out, false,
                   std::nullopt, api);
}

}  // namespace

torch::Tensor SpmmSumCsr(const torch::Tensor& indptr, const torch::Tensor& indices,
                         const torch::Tensor& x, const std::optional<torch::Tensor>& out)
{
    return RunCopyLhs(indptr, indices, x, out, SPMM_CSR_REDUCE_SUM, "spmm_sum_csr");
}

torch::Tensor SpmmMaxCsr(const torch::Tensor& indptr, const torch::Tensor& indices,
                         const torch::Tensor& x, const std::optional<torch::Tensor>& out)
{
    return RunCopyLhs(indptr, indices, x, out, SPMM_CSR_REDUCE_MAX, "spmm_max_csr");
}

torch::Tensor SpmmMinCsr(const torch::Tensor& indptr, const torch::Tensor& indices,
                         const torch::Tensor& x, const std::optional<torch::Tensor>& out)
{
    return RunCopyLhs(indptr, indices, x, out, SPMM_CSR_REDUCE_MIN, "spmm_min_csr");
}

torch::Tensor UnifiedSpmmCsr(const torch::Tensor& indptr, const torch::Tensor& indices,
                             const torch::Tensor& x, const std::string& op,
                             const std::string& reduce,
                             const std::optional<torch::Tensor>& out,
                             const std::optional<double>& emptyValue)
{
    // ``copy_lhs`` also accepts a rank-3 ``x`` whose middle axis is the batch
    // axis, which is what the arch22 entry point allows.
    TORCH_CHECK(op == "copy_lhs" || op == "copy_rhs",
                "unified_spmm_csr: op must be 'copy_lhs' or 'copy_rhs'");
    const bool copyRhs = op == "copy_rhs";
    TORCH_CHECK(x.defined() && (x.dim() == 2 || (x.dim() == 3 && !copyRhs)) &&
                    (x.scalar_type() == at::kHalf || x.scalar_type() == at::kFloat),
                "unified_spmm_csr: x must be a two- or three-dimensional float16/float32 "
                "tensor");
    const int32_t reduceCode = UnifiedReduceCode(reduce);
    const std::optional<Tensor> lhs = copyRhs ? std::nullopt : std::optional<Tensor>(x);
    const std::optional<Tensor> rhs = copyRhs ? std::optional<Tensor>(x) : std::nullopt;
    return RunSpmm(indptr, indices, lhs, rhs, copyRhs ? SPMM_CSR_COPY_RHS : SPMM_CSR_COPY_LHS,
                   reduceCode, out, copyRhs, emptyValue, "unified_spmm_csr");
}

torch::Tensor SpmmCsr(const torch::Tensor& indptr, const torch::Tensor& indices,
                      const std::optional<torch::Tensor>& x,
                      const std::optional<torch::Tensor>& rhs, const std::string& op,
                      const std::string& reduce, const std::optional<torch::Tensor>& out,
                      const std::optional<double>& emptyValue)
{
    const int32_t message = MessageCode(op);
    const int32_t reduceCode = ReduceCode(reduce);
    if (message == SPMM_CSR_COPY_LHS) {
        TORCH_CHECK(x.has_value() && !rhs.has_value(),
                    "spmm_csr: copy_lhs requires x and does not accept rhs");
    } else if (message == SPMM_CSR_COPY_RHS) {
        TORCH_CHECK(!x.has_value() && rhs.has_value(),
                    "spmm_csr: copy_rhs requires rhs and does not accept x");
    } else {
        TORCH_CHECK(x.has_value() && rhs.has_value(), "spmm_csr: ", op,
                    " requires both x and rhs");
    }
    return RunSpmm(indptr, indices, x, rhs, message, reduceCode, out,
                   message == SPMM_CSR_COPY_RHS, emptyValue, "spmm_csr");
}

}  // namespace opsgnn

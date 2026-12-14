/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "spmm_coo/op_host/spmm_coo.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <c10/core/DeviceGuard.h>
#include "tiling/platform/platform_ascendc.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

#include "common/spmm/host_proof_cache.h"
#include "coo_to_csr/op_host/coo_to_csr.h"
#include "spmm_coo/op_kernel/arch22/spmm_coo.h"
#include "spmm_coo/op_kernel/arch22/spmm_coo_tiling.h"

namespace opsgnn {

namespace {

const char* const kApi = "spmm_coo";

uint32_t ReduceCode(const std::string& reduce)
{
    if (reduce == "sum") return SPMM_COO_REDUCE_SUM;
    if (reduce == "max") return SPMM_COO_REDUCE_MAX;
    if (reduce == "min") return SPMM_COO_REDUCE_MIN;
    TORCH_CHECK(false, kApi, ": reduce must be 'sum', 'max' or 'min'");
    return SPMM_COO_REDUCE_SUM;
}

uint32_t MessageCode(const std::string& op)
{
    if (op == "add") return SPMM_COO_MSG_ADD;
    if (op == "sub") return SPMM_COO_MSG_SUB;
    if (op == "mul") return SPMM_COO_MSG_MUL;
    if (op == "div") return SPMM_COO_MSG_DIV;
    if (op == "copy_lhs") return SPMM_COO_MSG_COPY_LHS;
    if (op == "copy_rhs") return SPMM_COO_MSG_COPY_RHS;
    TORCH_CHECK(false,
                kApi, ": op must be add, sub, mul, div, copy_lhs or copy_rhs");
    return SPMM_COO_MSG_COPY_LHS;
}

void CheckFeature(const torch::Tensor& feat)
{
    TORCH_CHECK(feat.defined() &&
                feat.device().type() == c10::DeviceType::PrivateUse1,
                kApi, ": features must be NPU tensors");
    TORCH_CHECK(feat.dim() == 2 || feat.dim() == 3,
                kApi, ": features must be two- or three-dimensional");
    TORCH_CHECK(feat.scalar_type() == at::kHalf || feat.scalar_type() == at::kFloat,
                kApi, ": features must be float16 or float32");
    TORCH_CHECK(!feat.requires_grad(), kApi, ": autograd is not supported");
}

void CheckIndex(const torch::Tensor& index, const torch::Tensor& feat,
                const char* name)
{
    TORCH_CHECK(index.defined() &&
                index.device().type() == c10::DeviceType::PrivateUse1,
                kApi, ": ", name, " must be an NPU tensor");
    TORCH_CHECK(index.device() == feat.device(),
                kApi, ": ", name, " and features must be on the same NPU");
    TORCH_CHECK(index.dim() == 1, kApi, ": ", name, " must be 1-D");
    TORCH_CHECK(index.scalar_type() == at::kInt ||
                index.scalar_type() == at::kLong,
                kApi, ": ", name, " dtype must be int32 or int64");
}

void CheckOut(const std::optional<torch::Tensor>& out, const torch::Tensor& feat,
              const std::vector<int64_t>& shape,
              const std::vector<torch::Tensor>& inputs)
{
    if (!out) return;
    TORCH_CHECK(out->defined(), kApi, ": out must be defined");
    TORCH_CHECK(out->device() == feat.device() &&
                out->scalar_type() == feat.scalar_type(),
                kApi, ": out must match the feature device and dtype");
    TORCH_CHECK(out->sizes().equals(shape),
                kApi, ": out must match the output shape");
    TORCH_CHECK(out->is_contiguous() && !out->requires_grad(),
                kApi, ": out must be contiguous and must not require gradients");
    for (const auto& input : inputs) {
        if (input.defined()) {
            TORCH_CHECK(!out->is_alias_of(input),
                        kApi, ": out must not alias any input storage");
        }
    }
}

uint64_t QueryUbBytes()
{
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform != nullptr, kApi, ": platform information unavailable");
    uint64_t ubBytes = 0;
    platform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    TORCH_CHECK(ubBytes > 2048 &&
                ubBytes <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()),
                kApi, ": invalid platform UB capacity");
    return ubBytes;
}

void CheckUbCapacity(uint64_t ubBytes, int64_t elementBytes)
{
    const uint64_t alignElems = 64;
    uint64_t perElement = 4 * elementBytes + 4 * elementBytes +
                          2 * elementBytes + 4 + 8 + 4 + 4 + 1;
    if (elementBytes == 2) perElement += 8;
    const uint64_t budget = ubBytes * 3 / 4;
    TORCH_CHECK(budget > 2048 &&
                (budget - 2048) / perElement >= alignElems,
                kApi, ": UB capacity is too small for the operator tiling");
}

uint32_t ResolveMessageFlags(const std::string& op, bool& useLhs, bool& useRhs)
{
    const uint32_t messageCode = MessageCode(op);
    useLhs = messageCode != SPMM_COO_MSG_COPY_RHS;
    useRhs = messageCode != SPMM_COO_MSG_COPY_LHS;
    return messageCode;
}

const torch::Tensor& SelectFeature(const std::optional<torch::Tensor>& x,
                                   const std::optional<torch::Tensor>& rhs,
                                   bool useLhs, bool useRhs,
                                   const std::string& op)
{
    const bool hasX = x.has_value() && x->defined();
    const bool hasRhs = rhs.has_value() && rhs->defined();
    TORCH_CHECK(useLhs == hasX, kApi, ": ", op,
                " requires lhs features exactly when it uses them");
    TORCH_CHECK(useRhs == hasRhs, kApi, ": ", op,
                " requires rhs features exactly when it uses them");
    return useLhs ? *x : *rhs;
}

void CheckBothFeatures(const std::optional<torch::Tensor>& rhs,
                       const torch::Tensor& feat)
{
    TORCH_CHECK(rhs->device() == feat.device() &&
                rhs->scalar_type() == feat.scalar_type(),
                kApi, ": lhs and rhs must share device and dtype");
    TORCH_CHECK(rhs->dim() == feat.dim() &&
                rhs->sizes().slice(1).equals(feat.sizes().slice(1)),
                kApi, ": lhs and rhs must share the trailing feature shape");
    TORCH_CHECK(!rhs->requires_grad(), kApi, ": autograd is not supported");
}

void CheckEdgeIndex(const torch::Tensor& row, const torch::Tensor& col,
                    const torch::Tensor& feat, int64_t& nnz)
{
    CheckIndex(row, feat, "row");
    CheckIndex(col, feat, "col");
    TORCH_CHECK(row.scalar_type() == col.scalar_type(),
                kApi, ": row and col must share one index dtype");
    TORCH_CHECK(row.numel() == col.numel(),
                kApi, ": row and col must have the same length");
    nnz = row.numel();
}

int64_t ResolveDestinationCount(const std::optional<torch::Tensor>& out,
                                const std::optional<int64_t>& num_cols,
                                const torch::Tensor& feat)
{
    int64_t M = -1;
    if (out) {
        TORCH_CHECK(out->defined() && out->dim() == feat.dim(),
                    kApi, ": out must have the feature rank");
        M = out->size(0);
    }
    if (num_cols) {
        TORCH_CHECK(*num_cols >= 0, kApi, ": num_cols must be non-negative");
        if (M >= 0) {
            TORCH_CHECK(M == *num_cols, kApi, ": num_cols and out.size(0) disagree");
        } else {
            M = *num_cols;
        }
    }
    TORCH_CHECK(M >= 0, kApi, ": num_cols is required when out is omitted");
    return M;
}

int64_t ResolveSourceCount(const std::optional<torch::Tensor>& x,
                           const std::optional<int64_t>& num_rows, bool useLhs)
{
    if (!useLhs) return 1;
    const int64_t K = x->size(0);
    if (num_rows) {
        TORCH_CHECK(*num_rows == K, kApi, ": num_rows and x.size(0) disagree");
    }
    return K;
}

int64_t FeatureWidth(const torch::Tensor& feat)
{
    int64_t N = 1;
    for (int64_t dim = 1; dim < feat.dim(); ++dim) N *= feat.size(dim);
    TORCH_CHECK(N > 0, kApi, ": feature width must be positive");
    return N;
}

void CheckRhsLength(const std::optional<torch::Tensor>& rhs, int64_t nnz,
                    bool useRhs)
{
    if (useRhs) {
        TORCH_CHECK(rhs->size(0) == nnz,
                    kApi, ": rhs.size(0) must equal the number of COO edges");
    }
}

std::vector<int64_t> MakeOutShape(int64_t M, const torch::Tensor& feat)
{
    std::vector<int64_t> outShape{M};
    for (int64_t dim = 1; dim < feat.dim(); ++dim) outShape.push_back(feat.size(dim));
    return outShape;
}

void CheckData(const std::optional<torch::Tensor>& data,
               const torch::Tensor& feat, const torch::Tensor& row, int64_t nnz)
{
    if (!data) return;
    TORCH_CHECK(data->defined() && data->device() == feat.device(),
                kApi, ": data must be an NPU tensor on the feature device");
    TORCH_CHECK(data->dim() == 1 && data->numel() == nnz,
                kApi, ": data must be 1-D with one entry per COO edge");
    TORCH_CHECK(data->scalar_type() == row.scalar_type(),
                kApi, ": data must share the row index dtype");
}

void CheckLimits(int64_t M, int64_t K, int64_t N, int64_t nnz)
{
    const uint64_t limit = std::numeric_limits<uint32_t>::max();
    TORCH_CHECK(M <= static_cast<int64_t>(limit) &&
                K <= static_cast<int64_t>(limit) &&
                N <= static_cast<int64_t>(limit) &&
                nnz <= static_cast<int64_t>(limit),
                kApi, ": dimensions exceed uint32 limits");
    TORCH_CHECK(static_cast<uint64_t>(M) * N <= limit &&
                static_cast<uint64_t>(K) * N <= limit &&
                static_cast<uint64_t>(nnz) * N <= limit &&
                static_cast<uint64_t>(M + 1) * sizeof(uint32_t) <= limit,
                kApi, ": element or address offsets exceed uint32 limits");
}

uint32_t ResolveArgFlags(bool return_arg, uint32_t reduceCode, bool useLhs,
                         bool useRhs)
{
    if (!return_arg || reduceCode == SPMM_COO_REDUCE_SUM) return 0;
    return (useLhs ? 1U : 0U) | (useRhs ? 2U : 0U);
}

struct CooCsr {
    torch::Tensor indptr;
    torch::Tensor indices;
    torch::Tensor edgeIds;
};

CooCsr BuildCsr(const torch::Tensor& row, const torch::Tensor& col,
                const std::optional<torch::Tensor>& data,
                int64_t M, int64_t K, int64_t nnz, bool useLhs, bool useRhs)
{
    if (nnz == 0) {
        return {torch::zeros({M + 1}, row.options().dtype(at::kInt)),
                torch::empty({0}, row.options().dtype(at::kInt)),
                torch::empty({0}, row.options().dtype(at::kInt))};
    }
    auto row32 = ops_gnn::sparse::CachedCsrInt32(row);
    auto col32 = ops_gnn::sparse::CachedCsrInt32(col);
    std::optional<torch::Tensor> data32;
    if (data) data32 = ops_gnn::sparse::CachedCsrInt32(*data);
    // Group edges by destination: COO(row=src, col=dst) becomes the
    // dst-major COO(row=dst, col=src) that CooToCsr converts.
    auto csr = CooToCsr(col32, row32, M, data32);
    CooCsr result{std::get<0>(csr), std::get<1>(csr), std::get<2>(csr)};
    if (useLhs) {
        TORCH_CHECK(result.indices.ge(0)
                        .logical_and(result.indices.lt(K)).all().item<bool>(),
                    kApi, ": COO row ids out of range for the lhs features");
    }
    if (useRhs && data) {
        TORCH_CHECK(result.edgeIds.ge(0)
                        .logical_and(result.edgeIds.lt(nnz)).all().item<bool>(),
                    kApi, ": data values out of range for the rhs features");
    }
    return result;
}

struct CooLaunchJob {
    torch::Tensor lhs;
    torch::Tensor edge;
    torch::Tensor result;
    torch::Tensor argX32;
    torch::Tensor argY32;
    CooCsr csr;
    int64_t M = 0;
    int64_t K = 1;
    int64_t N = 1;
    int64_t nnz = 0;
    int64_t elementBytes = 0;
    uint32_t reduceCode = SPMM_COO_REDUCE_SUM;
    uint32_t messageCode = SPMM_COO_MSG_COPY_LHS;
    uint32_t argFlags = 0;
};

void LaunchKernel(const CooLaunchJob& job)
{
    const uint64_t ubBytes = QueryUbBytes();
    CheckUbCapacity(ubBytes, job.elementBytes);
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    const uint32_t cores = platform->GetCoreNumAiv();
    TORCH_CHECK(cores > 0, kApi, ": no AIV cores available");
    const uint32_t blocks = static_cast<uint32_t>(std::min<int64_t>(cores, job.M));

    std::vector<int32_t> hostTiling = {
        static_cast<int32_t>(job.M), static_cast<int32_t>(job.K),
        static_cast<int32_t>(job.N), static_cast<int32_t>(job.nnz),
        static_cast<int32_t>(job.reduceCode), static_cast<int32_t>(job.messageCode),
        1, static_cast<int32_t>(job.argFlags), static_cast<int32_t>(ubBytes),
        job.result.scalar_type() == at::kFloat ? SPMM_COO_DTYPE_FP32
                                               : SPMM_COO_DTYPE_FP16};
    auto tiling = torch::tensor(hostTiling,
                                torch::TensorOptions().dtype(at::kInt))
                      .to(job.result.device());

    auto stream = c10_npu::getCurrentNPUStream(job.result.get_device()).stream();
    SpmmCoo(blocks, stream, job.lhs.defined() ? job.lhs.data_ptr() : nullptr,
            job.edge.defined() ? job.edge.data_ptr() : nullptr,
            job.csr.indptr.data_ptr(), job.csr.indices.data_ptr(),
            job.csr.edgeIds.data_ptr(), job.result.data_ptr(),
            (job.argFlags & 1) ? job.argX32.data_ptr() : nullptr,
            (job.argFlags & 2) ? job.argY32.data_ptr() : nullptr,
            tiling.data_ptr());
}

CooLaunchJob MakeJob(const torch::Tensor& row, const torch::Tensor& col,
                     const std::optional<torch::Tensor>& x,
                     const std::optional<torch::Tensor>& rhs,
                     const std::optional<torch::Tensor>& data,
                     const torch::Tensor& result, const torch::Tensor& argX32,
                     const torch::Tensor& argY32, int64_t M, int64_t K,
                     int64_t N, int64_t nnz, int64_t elementBytes,
                     uint32_t reduceCode, uint32_t messageCode, uint32_t argFlags,
                     bool useLhs, bool useRhs)
{
    CooLaunchJob job;
    job.csr = BuildCsr(row, col, data, M, K, nnz, useLhs, useRhs);
    job.lhs = useLhs ? x->contiguous() : torch::Tensor();
    job.edge = useRhs ? rhs->contiguous() : torch::Tensor();
    job.result = result;
    job.argX32 = argX32;
    job.argY32 = argY32;
    job.M = M;
    job.K = K;
    job.N = N;
    job.nnz = nnz;
    job.elementBytes = elementBytes;
    job.reduceCode = reduceCode;
    job.messageCode = messageCode;
    job.argFlags = argFlags;
    return job;
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<torch::Tensor>>
MakeResult(torch::Tensor result, const torch::Tensor& row,
           const torch::Tensor& argX32, const torch::Tensor& argY32,
           uint32_t argFlags, const std::vector<int64_t>& outShape)
{
    std::optional<torch::Tensor> argX;
    std::optional<torch::Tensor> argY;
    if (argFlags & 1) {
        argX = (row.scalar_type() == at::kLong ? argX32.to(at::kLong) : argX32)
                   .view(outShape);
    }
    if (argFlags & 2) {
        argY = (row.scalar_type() == at::kLong ? argY32.to(at::kLong) : argY32)
                   .view(outShape);
    }
    return {result, argX, argY};
}

}  // namespace

std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<torch::Tensor>>
SpmmCoo(const torch::Tensor& row, const torch::Tensor& col,
        const std::optional<torch::Tensor>& x,
        const std::optional<torch::Tensor>& rhs,
        const std::optional<int64_t>& num_rows,
        const std::optional<int64_t>& num_cols,
        const std::optional<torch::Tensor>& data, const std::string& op,
        const std::string& reduce, const std::optional<torch::Tensor>& out,
        bool return_arg)
{
    const uint32_t reduceCode = ReduceCode(reduce);
    bool useLhs = false;
    bool useRhs = false;
    const uint32_t messageCode = ResolveMessageFlags(op, useLhs, useRhs);
    const torch::Tensor& feat = SelectFeature(x, rhs, useLhs, useRhs, op);
    CheckFeature(feat);
    if (useLhs && useRhs) CheckBothFeatures(rhs, feat);

    int64_t nnz = 0;
    CheckEdgeIndex(row, col, feat, nnz);
    const int64_t M = ResolveDestinationCount(out, num_cols, feat);
    const int64_t K = ResolveSourceCount(x, num_rows, useLhs);
    const int64_t N = FeatureWidth(feat);
    CheckRhsLength(rhs, nnz, useRhs);
    const std::vector<int64_t> outShape = MakeOutShape(M, feat);
    CheckData(data, feat, row, nnz);
    CheckLimits(M, K, N, nnz);
    CheckOut(out, feat, outShape, {x.value_or(torch::Tensor()),
                                   rhs.value_or(torch::Tensor()), row, col,
                                   data.value_or(torch::Tensor())});

    c10::DeviceGuard guard(feat.device());
    ops_gnn::sparse::SpmmProofScope proofs(out.has_value());

    auto result = out ? *out : torch::empty(outShape, feat.options());
    const uint32_t argFlags = ResolveArgFlags(return_arg, reduceCode, useLhs, useRhs);
    auto argX32 = (argFlags & 1)
        ? torch::zeros({M, N}, row.options().dtype(at::kInt)) : torch::Tensor();
    auto argY32 = (argFlags & 2)
        ? torch::zeros({M, N}, row.options().dtype(at::kInt)) : torch::Tensor();

    if (M == 0) {
        TORCH_CHECK(nnz == 0, kApi, ": col ids outside [0, 0) detected (",
                    nnz, " edges)");
        return MakeResult(result, row, argX32, argY32, argFlags, outShape);
    }

    LaunchKernel(MakeJob(row, col, x, rhs, data, result, argX32, argY32,
                         M, K, N, nnz, feat.element_size(), reduceCode,
                         messageCode, argFlags, useLhs, useRhs));
    return MakeResult(result, row, argX32, argY32, argFlags, outShape);
}

}  // namespace opsgnn

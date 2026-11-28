/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "csr_row_wise_sampling_biased.h"

#include <acl/acl.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <vector>

#include "csr_row_wise_sampling_biased/op_kernel/arch22/csr_row_wise_sampling_biased.h"
#include "csr_row_wise_sampling_biased/op_kernel/arch22/csr_row_wise_sampling_biased_tiling.h"
#include "tiling/platform/platform_ascendc.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace opsgnn {
namespace csr_biased {
namespace {

void CheckNpuTensor(const torch::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.defined(), "csr_row_wise_sampling_biased: ", name, " must be defined");
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1,
                "csr_row_wise_sampling_biased: ", name, " must be an NPU tensor");
}

std::vector<uint32_t> BuildBalancedPartitions(
    const std::vector<uint32_t>& weights, uint32_t numParts)
{
    std::vector<uint32_t> boundaries(numParts + 1, 0);
    if (numParts == 0) {
        return boundaries;
    }
    const uint32_t itemCount = static_cast<uint32_t>(weights.size());
    boundaries[numParts] = itemCount;
    if (itemCount == 0) {
        return boundaries;
    }
    if (itemCount <= numParts) {
        for (uint32_t i = 0; i <= itemCount; ++i) {
            boundaries[i] = i;
        }
        for (uint32_t i = itemCount + 1; i <= numParts; ++i) {
            boundaries[i] = itemCount;
        }
        return boundaries;
    }
    std::vector<double> prefix(itemCount + 1, 0.0);
    for (uint32_t i = 0; i < itemCount; ++i) {
        prefix[i + 1] = prefix[i] + weights[i];
    }
    const double totalWeight = prefix[itemCount];
    if (totalWeight <= 0.0) {
        for (uint32_t part = 1; part < numParts; ++part) {
            boundaries[part] = part * itemCount / numParts;
        }
        return boundaries;
    }
    for (uint32_t part = 1; part < numParts; ++part) {
        const double target = totalWeight * part / numParts;
        auto it = std::lower_bound(prefix.begin(), prefix.end(), target);
        boundaries[part] = static_cast<uint32_t>(it - prefix.begin());
    }
    for (uint32_t part = 1; part < numParts; ++part) {
        if (boundaries[part] < boundaries[part - 1]) {
            boundaries[part] = boundaries[part - 1];
        }
        if (boundaries[part] > itemCount) {
            boundaries[part] = itemCount;
        }
    }
    return boundaries;
}

template <typename T>
torch::Tensor Uint32ToTensor(const std::vector<uint32_t>& values, const torch::Tensor& like)
{
    auto options = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU);
    auto cpu = torch::from_blob(const_cast<uint32_t*>(values.data()),
        {static_cast<int64_t>(values.size())}, options).clone();
    return cpu.to(like.options().dtype(c10::CppTypeToScalarType<T>::value));
}

torch::Tensor MakeTiling(const std::array<uint32_t, kTilingHeaderWordsBiased>& values,
    const torch::Tensor& like)
{
    auto cpu = torch::from_blob(const_cast<uint32_t*>(values.data()),
        {static_cast<int64_t>(values.size())},
        torch::TensorOptions().dtype(torch::kInt32)).clone();
    return cpu.to(like.device());
}

struct BiasedContext {
    int64_t numRows = 0;
    int64_t numTotalRows = 0;
    int64_t numSamples = 0;
    int64_t numTags = 0;
    bool selectAll = false;
    bool doReplace = false;
    bool hasData = false;
    bool isInt32 = false;
    uint32_t fanout = 0;
    uint32_t blocks = 1;
    uint32_t ubAvailable = 0;
    aclrtStream stream = nullptr;
    void* dataPtr = nullptr;
};

bool CheckOptionalBiasedData(const c10::optional<torch::Tensor>& data,
    const torch::Tensor& indptr, int64_t numIndices)
{
    if (!data.has_value()) {
        return false;
    }
    CheckNpuTensor(data.value(), "data");
    TORCH_CHECK(data.value().dim() == 1, "csr_row_wise_sampling_biased: data must be 1-D");
    TORCH_CHECK(data.value().scalar_type() == indptr.scalar_type(),
                "csr_row_wise_sampling_biased: data dtype must match indptr");
    TORCH_CHECK(data.value().device() == indptr.device(),
                "csr_row_wise_sampling_biased: data must be on the same NPU");
    TORCH_CHECK(data.value().numel() == numIndices,
                "csr_row_wise_sampling_biased: data length must match indices");
    return true;
}

void ValidateBiasedInputs(const torch::Tensor& indptr, const torch::Tensor& indices,
    const torch::Tensor& rows, int64_t numSamples, const torch::Tensor& tagOffset,
    const torch::Tensor& bias, bool replace, const c10::optional<torch::Tensor>& data,
    BiasedContext& ctx)
{
    CheckNpuTensor(indptr, "indptr");
    CheckNpuTensor(indices, "indices");
    CheckNpuTensor(rows, "rows");
    CheckNpuTensor(tagOffset, "tag_offset");
    CheckNpuTensor(bias, "bias");
    TORCH_CHECK(indptr.dim() == 1 && indices.dim() == 1 && rows.dim() == 1,
                "csr_row_wise_sampling_biased: indptr/indices/rows must be 1-D");
    TORCH_CHECK(indptr.scalar_type() == at::ScalarType::Int ||
                indptr.scalar_type() == at::ScalarType::Long,
                "csr_row_wise_sampling_biased: indptr dtype must be int32 or int64");
    TORCH_CHECK(indices.scalar_type() == indptr.scalar_type() &&
                rows.scalar_type() == indptr.scalar_type() &&
                tagOffset.scalar_type() == indptr.scalar_type(),
                "csr_row_wise_sampling_biased: indptr/indices/rows/tag_offset dtypes must match");
    TORCH_CHECK(indptr.device() == indices.device() &&
                indptr.device() == rows.device() &&
                indptr.device() == tagOffset.device() &&
                indptr.device() == bias.device(),
                "csr_row_wise_sampling_biased: all inputs must be on the same NPU");
    TORCH_CHECK(bias.scalar_type() == at::ScalarType::Float,
                "csr_row_wise_sampling_biased: bias must be float32");
    TORCH_CHECK(numSamples >= -1,
                "csr_row_wise_sampling_biased: num_samples must be >= -1");
    TORCH_CHECK(numSamples <= std::numeric_limits<int32_t>::max(),
                "csr_row_wise_sampling_biased: num_samples must be <= ",
                std::numeric_limits<int32_t>::max());
    TORCH_CHECK(tagOffset.dim() == 2,
                "csr_row_wise_sampling_biased: tag_offset must be 2-D [num_nodes, num_tags + 1]");
    ctx.numTags = bias.numel();
    TORCH_CHECK(tagOffset.size(1) == ctx.numTags + 1,
                "csr_row_wise_sampling_biased: tag_offset second dim must equal num_tags + 1");
    TORCH_CHECK(ctx.numTags <= static_cast<int64_t>(kMaxTagCount),
                "csr_row_wise_sampling_biased: at most ", kMaxTagCount, " tag buckets are supported");
    ctx.numSamples = numSamples;
    ctx.selectAll = numSamples == -1;
    ctx.doReplace = replace && !ctx.selectAll;
    ctx.numRows = rows.numel();
    ctx.numTotalRows = indptr.numel() - 1;
    TORCH_CHECK(ctx.numTotalRows >= 0,
                "csr_row_wise_sampling_biased: indptr must have at least one element");
    TORCH_CHECK(tagOffset.size(0) >= ctx.numTotalRows,
                "csr_row_wise_sampling_biased: tag_offset must cover every graph row");
    ctx.hasData = CheckOptionalBiasedData(data, indptr, indices.numel());
}

void PrepareBiasedLaunch(const torch::Tensor& indptr,
    const c10::optional<torch::Tensor>& data, BiasedContext& ctx)
{
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform != nullptr,
                "csr_row_wise_sampling_biased: failed to initialize AscendC platform");
    ctx.blocks = std::max<uint32_t>(platform->GetCoreNumAiv(), 1);
    uint64_t ubBytes = 0;
    platform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    ctx.ubAvailable = ubBytes > kUbReservedBytesBiased
        ? static_cast<uint32_t>(ubBytes - kUbReservedBytesBiased) : 0;
    TORCH_CHECK(ctx.ubAvailable > 0, "csr_row_wise_sampling_biased: invalid UB size");
    ctx.isInt32 = indptr.scalar_type() == at::ScalarType::Int;
    ctx.stream = c10_npu::getCurrentNPUStream(indptr.get_device()).stream();
    ctx.dataPtr = ctx.hasData ? data.value().data_ptr() : nullptr;
    ctx.fanout = ctx.selectAll ? 0u : static_cast<uint32_t>(ctx.numSamples);
}

std::vector<uint32_t> CountPicksPerRow(const torch::Tensor& indptr,
    const torch::Tensor& rows, const torch::Tensor& tagOffset,
    const torch::Tensor& bias, const BiasedContext& ctx)
{
    auto options = indptr.options();
    auto picks = torch::empty({ctx.numRows}, options.dtype(torch::kInt32));
    std::array<uint32_t, kTilingHeaderWordsBiased> pickTiling = {
        static_cast<uint32_t>(ctx.numRows), ctx.fanout,
        static_cast<uint32_t>(ctx.doReplace ? 1 : 0),
        static_cast<uint32_t>(ctx.hasData ? 1 : 0), 0u,
        static_cast<uint32_t>(ctx.selectAll ? 1 : 0),
        static_cast<uint32_t>(ctx.numTotalRows), 0u,
        static_cast<uint32_t>(ctx.numTags),
    };
    auto pickTilingDev = MakeTiling(pickTiling, indptr);
    TORCH_CHECK(aclrtSynchronizeDevice() == ACL_SUCCESS,
                "csr_row_wise_sampling_biased: pre-launch sync failed");
    LaunchNumPicks(ctx.isInt32, ctx.blocks, ctx.stream, rows.data_ptr(), tagOffset.data_ptr(),
        bias.data_ptr(), picks.data_ptr(), pickTilingDev.data_ptr());
    TORCH_CHECK(aclrtSynchronizeStream(ctx.stream) == ACL_SUCCESS,
                "csr_row_wise_sampling_biased: num-picks sync failed");

    auto picksCpu = picks.to(torch::kCPU).contiguous();
    const int32_t* pickPtr = picksCpu.data_ptr<int32_t>();
    std::vector<uint32_t> pickVec(static_cast<size_t>(ctx.numRows));
    for (int64_t i = 0; i < ctx.numRows; ++i) {
        pickVec[static_cast<size_t>(i)] = static_cast<uint32_t>(pickPtr[i]);
    }
    return pickVec;
}

void BuildRowPlan(const std::vector<uint32_t>& pickVec, uint32_t blocks,
    std::vector<uint32_t>& rowSplitVec, std::vector<uint32_t>& prefix,
    uint64_t& maxOutput)
{
    rowSplitVec = BuildBalancedPartitions(pickVec, blocks);
    std::vector<uint64_t> prefix64(pickVec.size() + 1, 0);
    for (size_t i = 0; i < pickVec.size(); ++i) {
        prefix64[i + 1] = prefix64[i] + pickVec[i];
    }
    maxOutput = prefix64.back();
    TORCH_CHECK(maxOutput <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()),
                "csr_row_wise_sampling_biased: output size exceeds int32 range");
    prefix.assign(prefix64.begin(), prefix64.end());
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> LaunchBiased(
    const torch::Tensor& indptr, const torch::Tensor& indices, const torch::Tensor& rows,
    const torch::Tensor& tagOffset, const torch::Tensor& bias, int64_t seed,
    const BiasedContext& ctx, const std::vector<uint32_t>& rowSplitVec,
    const std::vector<uint32_t>& prefix, uint64_t maxOutput)
{
    auto options = indptr.options();
    auto empty = torch::empty({0}, options);
    if (maxOutput == 0) {
        return std::make_tuple(empty, torch::empty({0}, options), torch::empty({0}, options));
    }
    auto rowSplit = Uint32ToTensor<uint32_t>(rowSplitVec, indptr);
    auto outStartsTensor = Uint32ToTensor<uint32_t>(prefix, indptr);
    auto outRows = torch::zeros({static_cast<int64_t>(maxOutput)}, options);
    auto outCols = torch::zeros({static_cast<int64_t>(maxOutput)}, options);
    auto outData = torch::zeros({static_cast<int64_t>(maxOutput)}, options);
    std::array<uint32_t, kTilingHeaderWordsBiased> mainTiling = {
        static_cast<uint32_t>(ctx.numRows), ctx.fanout,
        static_cast<uint32_t>(ctx.doReplace ? 1 : 0),
        static_cast<uint32_t>(ctx.hasData ? 1 : 0),
        static_cast<uint32_t>(seed),
        static_cast<uint32_t>(ctx.selectAll ? 1 : 0),
        static_cast<uint32_t>(ctx.numTotalRows), ctx.ubAvailable,
        static_cast<uint32_t>(ctx.numTags),
    };
    auto mainTilingDev = MakeTiling(mainTiling, indptr);
    TORCH_CHECK(aclrtSynchronizeDevice() == ACL_SUCCESS,
                "csr_row_wise_sampling_biased: pre-launch sync failed");
    LaunchBiasedSampling(ctx.isInt32, ctx.blocks, ctx.stream, indptr.data_ptr(), indices.data_ptr(),
        ctx.dataPtr, rows.data_ptr(), tagOffset.data_ptr(), bias.data_ptr(),
        outRows.data_ptr(), outCols.data_ptr(), outData.data_ptr(),
        rowSplit.data_ptr(), outStartsTensor.data_ptr(), mainTilingDev.data_ptr());
    TORCH_CHECK(aclrtSynchronizeStream(ctx.stream) == ACL_SUCCESS,
                "csr_row_wise_sampling_biased: sampler sync failed");
    return std::make_tuple(outRows, outCols, outData);
}

}  // namespace
}  // namespace csr_biased

using namespace csr_biased;

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
CsrRowWiseSamplingBiased(const torch::Tensor& indptr, const torch::Tensor& indices,
    const torch::Tensor& rows, int64_t numSamples, const torch::Tensor& tagOffset,
    const torch::Tensor& bias, bool replace,
    const c10::optional<torch::Tensor>& data, int64_t seed)
{
    BiasedContext ctx;
    ValidateBiasedInputs(indptr, indices, rows, numSamples, tagOffset, bias, replace,
                         data, ctx);
    auto options = indptr.options();
    auto empty = torch::empty({0}, options);
    if (ctx.numRows == 0 || ctx.numTotalRows <= 0 || ctx.numSamples == 0) {
        return std::make_tuple(empty, torch::empty({0}, options), torch::empty({0}, options));
    }
    PrepareBiasedLaunch(indptr, data, ctx);
    const auto pickVec = CountPicksPerRow(indptr, rows, tagOffset, bias, ctx);
    std::vector<uint32_t> rowSplitVec;
    std::vector<uint32_t> prefix;
    uint64_t maxOutput = 0;
    BuildRowPlan(pickVec, ctx.blocks, rowSplitVec, prefix, maxOutput);
    return LaunchBiased(indptr, indices, rows, tagOffset, bias, seed, ctx,
                        rowSplitVec, prefix, maxOutput);
}

}  // namespace opsgnn

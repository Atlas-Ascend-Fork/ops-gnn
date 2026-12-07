/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "csrmm/op_host/csrmm.h"
#include "csrmm/op_host/csrmm_band.h"
#include "csrmm/op_kernel/arch22/csrmm.h"

#include <acl/acl.h>
#include <acl/acl_rt.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include <c10/core/DeviceGuard.h>
#include "tiling/platform/platform_ascendc.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace opsgnn {
namespace {

#define CSRMM_ASCEND_CALL(func)                                                       \
    do {                                                                              \
        aclError _csrmmErr = (func);                                                  \
        TORCH_CHECK(_csrmmErr == ACL_SUCCESS, "csrmm: Ascend call failed, code: ",    \
                    _csrmmErr);                                                       \
    } while (0)

constexpr uint32_t kUbReservedBytes = 2 * 1024;
constexpr int64_t kId32Max = std::numeric_limits<int32_t>::max();
constexpr int64_t kTilingWords = 14;

// All state for one CSRMM call: shapes, lowered tensors, host structures, the
// device workspaces and the outputs.
struct CsrMmDesc {
    int64_t numRows = 0;
    int64_t numInner = 0;
    int64_t nnzA = 0;
    int64_t nnzB = 0;
    int64_t numCols = 0;
    int64_t nnz = 0;
    uint32_t numBands = 0;
    uint32_t numGroups = 0;
    uint32_t blocks = 0;
    uint32_t coreNum = 0;
    uint32_t ubAvailable = 0;
    bool isFp16 = false;
    bool outId64 = false;
    CsrMmCaps caps{};
    aclrtStream stream = nullptr;
    torch::TensorOptions idOptions;
    torch::TensorOptions indexOptions;
    torch::TensorOptions weightOptions;
    torch::Tensor aPtr, aIdx, aW, bPtr, bIdx, bW;
    torch::Tensor counts, bandTable, groupOffsetsDev, tilingDev;
    torch::Tensor cIndptr, cIndices, cWeights;
    std::vector<int32_t> aIndptrHost, aIndicesHost, bIndptrHost;
    std::vector<CsrMmBand> bands;
    std::vector<uint32_t> groupOffsets;
    std::vector<int32_t> bandFlat;
    std::vector<int32_t> tilingHost;
};

void CheckIndptr(const std::vector<int32_t>& indptr, int64_t rows,
                 int64_t nnz, const char* name)
{
    TORCH_CHECK(rows >= 0 && static_cast<int64_t>(indptr.size()) == rows + 1,
                "csrmm: ", name, " length mismatch");
    TORCH_CHECK(indptr.front() == 0 && indptr.back() == nnz,
                "csrmm: ", name, " must start at 0 and end at nnz");
    for (int64_t i = 0; i < rows; ++i) {
        TORCH_CHECK(indptr[i] <= indptr[i + 1],
                    "csrmm: ", name, " must be non-decreasing at row ", i);
    }
}

void ValidateInputs(const torch::Tensor& aIndptr, const torch::Tensor& aIndices,
                    const torch::Tensor& aWeights, const torch::Tensor& bIndptr,
                    const torch::Tensor& bIndices, const torch::Tensor& bWeights)
{
    for (const auto& t : {aIndptr, aIndices, aWeights, bIndptr, bIndices, bWeights}) {
        TORCH_CHECK(t.defined() && t.device().type() == c10::DeviceType::PrivateUse1,
                    "csrmm: inputs must be NPU tensors");
        TORCH_CHECK(t.device() == aIndptr.device(),
                    "csrmm: inputs must be on the same NPU");
    }
    TORCH_CHECK(aIndptr.dim() == 1 && aIndices.dim() == 1 &&
                bIndptr.dim() == 1 && bIndices.dim() == 1,
                "csrmm: CSR indptr/indices must be one-dimensional");
    TORCH_CHECK(aWeights.dim() == 1 && bWeights.dim() == 1,
                "csrmm: weights must be one-dimensional");
    TORCH_CHECK(aIndptr.numel() >= 1 && bIndptr.numel() >= 1,
                "csrmm: indptr must be nonempty");
    const auto idType = aIndptr.scalar_type();
    TORCH_CHECK((idType == at::kInt || idType == at::kLong) &&
                aIndices.scalar_type() == idType &&
                bIndptr.scalar_type() == idType &&
                bIndices.scalar_type() == idType,
                "csrmm: CSR tensors must share the same int32/int64 dtype");
    const auto valType = aWeights.scalar_type();
    TORCH_CHECK((valType == at::kFloat || valType == at::kHalf) &&
                bWeights.scalar_type() == valType,
                "csrmm: weights must be float16 or float32 with the same dtype");
    TORCH_CHECK(!aWeights.requires_grad() && !bWeights.requires_grad(),
                "csrmm: autograd is not supported");
}

CsrMmDesc MakeDesc(const torch::Tensor& aIndptr, const torch::Tensor& aIndices,
                   const torch::Tensor& aWeights, const torch::Tensor& bIndptr,
                   const torch::Tensor& bIndices, const torch::Tensor& bWeights)
{
    CsrMmDesc d;
    d.numRows = aIndptr.numel() - 1;
    d.numInner = bIndptr.numel() - 1;
    d.nnzA = aIndices.numel();
    d.nnzB = bIndices.numel();
    d.isFp16 = aWeights.scalar_type() == at::kHalf;
    d.outId64 = aIndptr.scalar_type() == at::kLong;
    d.idOptions = aIndptr.options();
    d.indexOptions = aIndices.options();
    d.weightOptions = aWeights.options();
    TORCH_CHECK(d.numRows <= kId32Max && d.numInner <= kId32Max &&
                d.nnzA <= kId32Max && d.nnzB <= kId32Max,
                "csrmm: dimensions or nnz exceed the int32 limit");
    TORCH_CHECK(aWeights.numel() == d.nnzA,
                "csrmm: a_weights.numel() must equal a_indices.numel()");
    TORCH_CHECK(bWeights.numel() == d.nnzB,
                "csrmm: b_weights.numel() must equal b_indices.numel()");
    return d;
}

std::vector<torch::Tensor> EmptyResult(const CsrMmDesc& d)
{
    return {torch::zeros({d.numRows + 1}, d.idOptions),
            torch::empty({0}, d.indexOptions),
            torch::empty({0}, d.weightOptions)};
}

int64_t ResolveNumCols(const torch::Tensor& bIndices,
                       const std::optional<int64_t>& numCols)
{
    const int64_t minB = bIndices.min().item<int64_t>();
    const int64_t maxB = bIndices.max().item<int64_t>();
    TORCH_CHECK(minB >= 0,
                "csrmm: b_indices contains a negative column");
    const int64_t resolved = numCols.has_value() ? *numCols : maxB + 1;
    TORCH_CHECK(resolved > 0 && resolved <= kId32Max,
                "csrmm: num_cols must be positive and fit int32");
    TORCH_CHECK(maxB < resolved,
                "csrmm: b_indices contains a column >= num_cols");
    return resolved;
}

void FetchHostCsr(CsrMmDesc* d)
{
    const auto aPtrHost = d->aPtr.cpu();
    const auto aIdxHost = d->aIdx.cpu();
    const auto bPtrHost = d->bPtr.cpu();
    const int32_t* aPtrData = aPtrHost.data_ptr<int32_t>();
    const int32_t* aIdxData = aIdxHost.data_ptr<int32_t>();
    const int32_t* bPtrData = bPtrHost.data_ptr<int32_t>();
    d->aIndptrHost.assign(aPtrData, aPtrData + d->numRows + 1);
    d->aIndicesHost.assign(aIdxData, aIdxData + d->nnzA);
    d->bIndptrHost.assign(bPtrData, bPtrData + d->numInner + 1);
}

void CheckHostCsr(const CsrMmDesc& d)
{
    CheckIndptr(d.aIndptrHost, d.numRows, d.nnzA, "a_indptr");
    CheckIndptr(d.bIndptrHost, d.numInner, d.nnzB, "b_indptr");
    for (int64_t u = 0; u < d.nnzA; ++u) {
        TORCH_CHECK(d.aIndicesHost[u] >= 0 && d.aIndicesHost[u] < d.numInner,
                    "csrmm: a_indices[", u, "]=", d.aIndicesHost[u],
                    " out of range [0, ", d.numInner, ")");
    }
}

void InitPlatform(CsrMmDesc* d)
{
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform != nullptr, "csrmm: platform information unavailable");
    uint64_t ubBytes = 0;
    platform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    TORCH_CHECK(ubBytes > kUbReservedBytes &&
                    ubBytes <= std::numeric_limits<uint32_t>::max(),
                "csrmm: invalid platform UB capacity");
    d->ubAvailable = static_cast<uint32_t>(ubBytes - kUbReservedBytes);
    d->coreNum = platform->GetCoreNumAiv();
    TORCH_CHECK(d->coreNum > 0, "csrmm: no AIV cores available");
}

void FillBandTable(CsrMmDesc* d)
{
    d->bandFlat.resize(static_cast<size_t>(d->numBands) * 8);
    for (uint32_t i = 0; i < d->numBands; ++i) {
        const CsrMmBand& band = d->bands[i];
        int32_t* flat = &d->bandFlat[static_cast<size_t>(i) * 8];
        flat[0] = static_cast<int32_t>(band.row);
        flat[1] = static_cast<int32_t>(band.wmin);
        flat[2] = static_cast<int32_t>(band.wmax);
        flat[3] = static_cast<int32_t>(band.bStart);
        flat[4] = static_cast<int32_t>(band.bLen);
        flat[5] = static_cast<int32_t>(band.aStart);
        flat[6] = static_cast<int32_t>(band.aLen);
        flat[7] = band.isLastSeg ? 1 : 0;
    }
    d->tilingHost = {
        static_cast<int32_t>(d->numRows),
        static_cast<int32_t>(d->numInner),
        static_cast<int32_t>(d->numCols),
        static_cast<int32_t>(d->nnzA),
        static_cast<int32_t>(d->nnzB),
        static_cast<int32_t>(d->numBands),
        static_cast<int32_t>(d->numGroups),
        static_cast<int32_t>(d->ubAvailable),
        static_cast<int32_t>(d->caps.bandRowsCap),
        static_cast<int32_t>(d->caps.wspanCap),
        static_cast<int32_t>(d->caps.bLenCap),
        static_cast<int32_t>(d->caps.aChunkElems),
        d->isFp16 ? 1 : 0,
        d->outId64 ? 1 : 0};
}

void BuildBands(CsrMmDesc* d)
{
    d->caps = ComputeCsrMmCaps(d->ubAvailable, d->isFp16, d->outId64,
                               static_cast<uint32_t>(d->numCols));
    const bool built = d->caps.feasible &&
                       BuildCsrMmBands(d->aIndptrHost, d->aIndicesHost,
                                       d->bIndptrHost, d->caps, d->coreNum,
                                       &d->bands, &d->groupOffsets);
    TORCH_CHECK(built,
                "csrmm: a row's referenced B slice exceeds the UB budget on "
                "this device; the CPU fallback is not supported");
    d->numBands = static_cast<uint32_t>(d->bands.size());
    d->numGroups = static_cast<uint32_t>(d->groupOffsets.size() - 1);
    d->blocks = std::min<uint32_t>(d->coreNum, d->numGroups);
    FillBandTable(d);
}

void PreparePlan(CsrMmDesc* d, const torch::Tensor& aIndptr,
                 const torch::Tensor& aIndices, const torch::Tensor& aWeights,
                 const torch::Tensor& bIndptr, const torch::Tensor& bIndices,
                 const torch::Tensor& bWeights,
                 const std::optional<int64_t>& numCols)
{
    d->numCols = ResolveNumCols(bIndices, numCols);
    // Device kernels index with 32-bit ids, so lower and pack the inputs first.
    d->aPtr = aIndptr.to(at::kInt).contiguous();
    d->aIdx = aIndices.to(at::kInt).contiguous();
    d->bPtr = bIndptr.to(at::kInt).contiguous();
    d->bIdx = bIndices.to(at::kInt).contiguous();
    d->aW = aWeights.contiguous();
    d->bW = bWeights.contiguous();
    FetchHostCsr(d);
    CheckHostCsr(*d);
    InitPlatform(d);
    BuildBands(d);
}

template <typename T>
void CopyHostToDevice(const torch::Tensor& dst, const std::vector<T>& src)
{
    if (src.empty()) {
        return;
    }
    const size_t bytes = src.size() * sizeof(T);
    CSRMM_ASCEND_CALL(aclrtMemcpy(dst.data_ptr(), bytes, src.data(), bytes,
                                  ACL_MEMCPY_HOST_TO_DEVICE));
}

void UploadMetadata(CsrMmDesc* d)
{
    const auto optsI32 =
        torch::TensorOptions().dtype(at::kInt).device(d->aPtr.device());
    d->counts = torch::empty({d->numRows}, optsI32);
    d->bandTable = torch::empty({static_cast<int64_t>(d->numBands) * 8}, optsI32);
    d->groupOffsetsDev =
        torch::empty({static_cast<int64_t>(d->numGroups) + 1}, optsI32);
    d->tilingDev = torch::empty({kTilingWords}, optsI32);
    CopyHostToDevice(d->bandTable, d->bandFlat);
    CopyHostToDevice(d->groupOffsetsDev, d->groupOffsets);
    CopyHostToDevice(d->tilingDev, d->tilingHost);
}

std::vector<int64_t> ScanCounts(const std::vector<uint32_t>& counts,
                                int64_t numRows)
{
    std::vector<int64_t> cIndptr(static_cast<size_t>(numRows) + 1, 0);
    for (int64_t i = 0; i < numRows; ++i) {
        cIndptr[i + 1] = cIndptr[i] + counts[i];
    }
    return cIndptr;
}

void UploadCIndptr(CsrMmDesc* d, const std::vector<int64_t>& cIndptrHost)
{
    const size_t num = static_cast<size_t>(d->numRows) + 1;
    d->cIndptr = torch::empty({d->numRows + 1}, d->idOptions);
    if (d->outId64) {
        CSRMM_ASCEND_CALL(aclrtMemcpy(
            d->cIndptr.data_ptr(), num * sizeof(int64_t), cIndptrHost.data(),
            num * sizeof(int64_t), ACL_MEMCPY_HOST_TO_DEVICE));
        return;
    }
    std::vector<int32_t> cIndptr32(num);
    for (size_t i = 0; i < num; ++i) {
        cIndptr32[i] = static_cast<int32_t>(cIndptrHost[i]);
    }
    CSRMM_ASCEND_CALL(aclrtMemcpy(
        d->cIndptr.data_ptr(), num * sizeof(int32_t), cIndptr32.data(),
        num * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE));
}

void RunCountPass(CsrMmDesc* d)
{
    d->stream = c10_npu::getCurrentNPUStream(d->aPtr.device().index()).stream();
    CsrmmCount(d->blocks, d->stream, d->aPtr.data_ptr(), d->aIdx.data_ptr(),
               d->bPtr.data_ptr(), d->bIdx.data_ptr(), d->bandTable.data_ptr(),
               d->groupOffsetsDev.data_ptr(), d->counts.data_ptr(),
               d->tilingDev.data_ptr());

    std::vector<uint32_t> countsHost(static_cast<size_t>(d->numRows));
    const size_t countsBytes = countsHost.size() * sizeof(uint32_t);
    CSRMM_ASCEND_CALL(aclrtMemcpyAsync(countsHost.data(), countsBytes,
                                       d->counts.data_ptr(), countsBytes,
                                       ACL_MEMCPY_DEVICE_TO_HOST, d->stream));
    CSRMM_ASCEND_CALL(aclrtSynchronizeStream(d->stream));

    const std::vector<int64_t> cIndptrHost = ScanCounts(countsHost, d->numRows);
    d->nnz = cIndptrHost.back();
    TORCH_CHECK(d->outId64 || d->nnz <= kId32Max,
                "csrmm: output nnz exceeds int32 and cannot be represented by "
                "the int32 output index dtype");
    UploadCIndptr(d, cIndptrHost);
}

void RunFillPass(CsrMmDesc* d)
{
    d->cIndices = torch::empty({d->nnz}, d->indexOptions);
    d->cWeights = torch::empty({d->nnz}, d->weightOptions);
    CsrmmFill(d->blocks, d->stream, d->isFp16, d->outId64,
              d->aPtr.data_ptr(), d->aIdx.data_ptr(), d->aW.data_ptr(),
              d->bPtr.data_ptr(), d->bIdx.data_ptr(), d->bW.data_ptr(),
              d->cIndptr.data_ptr(), d->cIndices.data_ptr(),
              d->cWeights.data_ptr(), d->bandTable.data_ptr(),
              d->groupOffsetsDev.data_ptr(), d->tilingDev.data_ptr());
    // The fill kernel reads the temporary metadata tensors; wait for it before
    // they are released.
    CSRMM_ASCEND_CALL(aclrtSynchronizeStream(d->stream));
}

}  // namespace

std::vector<torch::Tensor> Csrmm(const torch::Tensor& aIndptr,
                                 const torch::Tensor& aIndices,
                                 const torch::Tensor& aWeights,
                                 const torch::Tensor& bIndptr,
                                 const torch::Tensor& bIndices,
                                 const torch::Tensor& bWeights,
                                 const std::optional<int64_t>& numCols)
{
    ValidateInputs(aIndptr, aIndices, aWeights, bIndptr, bIndices, bWeights);
    c10::DeviceGuard guard(aIndptr.device());

    CsrMmDesc d = MakeDesc(aIndptr, aIndices, aWeights, bIndptr, bIndices,
                           bWeights);
    if (d.numRows == 0 || d.nnzA == 0 || d.nnzB == 0) {
        return EmptyResult(d);
    }

    PreparePlan(&d, aIndptr, aIndices, aWeights, bIndptr, bIndices, bWeights,
                numCols);
    UploadMetadata(&d);
    RunCountPass(&d);
    if (d.nnz == 0) {
        return {d.cIndptr, torch::empty({0}, d.indexOptions),
                torch::empty({0}, d.weightOptions)};
    }
    RunFillPass(&d);
    return {d.cIndptr, d.cIndices, d.cWeights};
}

}  // namespace opsgnn

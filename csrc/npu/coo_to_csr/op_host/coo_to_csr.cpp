/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "coo_to_csr/op_host/coo_to_csr.h"

#include <acl/acl.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "coo_to_csr/op_kernel/arch22/coo_to_csr.h"
#include "coo_to_csr/op_kernel/arch22/coo_to_csr_tiling.h"
#include "common/aiv_launch_utils.h"
#include "tiling/platform/platform_ascendc.h"
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace opsgnn {

namespace {

const char* const kApi = "coo_to_csr";

void CheckAcl(aclError error, const char* what)
{
    TORCH_CHECK(error == ACL_SUCCESS, kApi, ": ", what, " failed with ACL error ", static_cast<int>(error));
}

void CheckIdTensor(const torch::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.defined(), kApi, ": ", name, " must be defined");
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1,
                kApi, ": ", name, " must be an NPU tensor");
    TORCH_CHECK(tensor.dim() == 1, kApi, ": ", name, " must be 1-D");
    TORCH_CHECK(tensor.scalar_type() == at::kInt || tensor.scalar_type() == at::kLong,
                kApi, ": ", name, " dtype must be int32 or int64, got ", tensor.scalar_type());
}

// UB bytes usable by one AIV after the pipe head room is removed.
uint32_t QueryUbAvailable()
{
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform != nullptr, kApi, ": platform information unavailable");
    uint64_t ubBytes = 0;
    platform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    TORCH_CHECK(ubBytes > COO_TO_CSR_UB_RESERVED_BYTES && ubBytes <= std::numeric_limits<uint32_t>::max(),
                kApi, ": invalid platform UB capacity ", ubBytes);
    return static_cast<uint32_t>(ubBytes - COO_TO_CSR_UB_RESERVED_BYTES);
}

// Even row-range split of one band across activeBlocks. The table is extended to
// blockNum + 1 entries (tail repeated) so idle AIVs read an empty range.
std::vector<uint32_t> BuildRowSplit(int64_t bandBegin, int64_t bandEnd, uint32_t activeBlocks, uint32_t blocks)
{
    TORCH_CHECK(activeBlocks > 0, kApi, ": internal error: empty row band");
    const int64_t bandRows = bandEnd - bandBegin;
    std::vector<uint32_t> split(activeBlocks + 1, 0);
    for (uint32_t b = 0; b <= activeBlocks; ++b) {
        const int64_t position =
            bandBegin + (bandRows * static_cast<int64_t>(b) + activeBlocks - 1) / activeBlocks;
        split[b] = static_cast<uint32_t>(std::min<int64_t>(position, bandEnd));
    }
    split.resize(static_cast<size_t>(blocks) + 1, split.back());
    return split;
}

// How the rows are cut into bands for one conversion.
struct BandPlan {
    int64_t rowsPerBand;
    int64_t numBands;
    int64_t splitWidth;
};

// The rows of one band and their even split across the AIVs.
struct BandRange {
    int64_t begin;
    int64_t end;
    uint32_t rows;
    uint32_t activeBlocks;
    std::vector<uint32_t> split;
};

// Per-conversion buffers and launch parameters shared by both passes.
struct PassContext {
    const void* row;
    uint32_t* counts;
    uint32_t* reduces;
    uint32_t* rowSplit;
    uint32_t blocks;
    BandPlan plan;
    int64_t numRows;
    CooToCsrTilingData tiling;
    aclrtStream stream;
};

// The UB budget applies to one AIV's row range, not to the whole band: each
// block owns rowsPerBand / blocks rows and keeps either a uint32 histogram
// (count pass) or an IdT cursor (scatter pass). The scatter budget leaves half
// of the UB to the staging and stream buffers, so a block's cursor stays small
// while the band stays wide.
BandPlan PlanBands(int64_t numRows, uint32_t blocks, uint32_t ubAvailable, int64_t elementBytes)
{
    const int64_t countRowLimit = (static_cast<int64_t>(ubAvailable) -
                                   2 * static_cast<int64_t>(COO_TO_CSR_MIN_CHUNK_ELEMS) * elementBytes) /
                                  static_cast<int64_t>(sizeof(uint32_t));
    const int64_t scatterRowLimit = static_cast<int64_t>(ubAvailable) / (2 * elementBytes);
    TORCH_CHECK(countRowLimit > 0, kApi, ": UB capacity too small for COO -> CSR");
    const int64_t perBlockRows = std::max<int64_t>(std::min(countRowLimit, scatterRowLimit), 1);
    const int64_t rowsPerBand =
        std::min<int64_t>(numRows, perBlockRows * static_cast<int64_t>(blocks));
    const int64_t numBands = (numRows + rowsPerBand - 1) / rowsPerBand;
    return BandPlan{rowsPerBand, numBands, static_cast<int64_t>(blocks) + 1};
}

BandRange MakeBand(const PassContext& ctx, int64_t band)
{
    BandRange range;
    range.begin = band * ctx.plan.rowsPerBand;
    range.end = std::min<int64_t>(range.begin + ctx.plan.rowsPerBand, ctx.numRows);
    range.rows = static_cast<uint32_t>(range.end - range.begin);
    range.activeBlocks = std::min<uint32_t>(ctx.blocks, range.rows);
    range.split = BuildRowSplit(range.begin, range.end, range.activeBlocks, ctx.blocks);
    return range;
}

// A band owns its split slice, so the scatter launches of neighbouring bands
// never race on the buffer.
void UploadBandSplit(const PassContext& ctx, int64_t band, const BandRange& range)
{
    uint32_t* device = ctx.rowSplit + band * ctx.plan.splitWidth;
    const size_t bytes = static_cast<size_t>(ctx.blocks + 1) * sizeof(uint32_t);
    CheckAcl(aclrtMemcpy(device, bytes, range.split.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE),
             "row split upload");
}

// An AIV whose observed [min, max] escapes its assigned range means the kernel
// filter broke; the caller's total check is the authoritative out-of-range test.
void VerifyBandReductions(const BandRange& range, const std::vector<uint32_t>& reducesHost)
{
    for (uint32_t b = 0; b < range.activeBlocks; ++b) {
        const uint32_t low = reducesHost[b * COO_TO_CSR_REDUCE_WORDS];
        const uint32_t high = reducesHost[b * COO_TO_CSR_REDUCE_WORDS + 1];
        if (low == COO_TO_CSR_REDUCE_EMPTY) {
            continue;
        }
        TORCH_CHECK(low >= range.split[b] && high < range.split[b + 1],
                    kApi, ": count pass range invariant violated");
    }
}

// Pass 1 per band plus the host-side exclusive scan into the CSR pointers.
template <typename IdT>
std::vector<IdT> RunCountPass(const PassContext& ctx)
{
    std::vector<IdT> indptrHost;
    indptrHost.reserve(static_cast<size_t>(ctx.numRows) + 1);
    std::vector<uint32_t> countsHost;
    std::vector<uint32_t> reducesHost;
    for (int64_t band = 0; band < ctx.plan.numBands; ++band) {
        const BandRange range = MakeBand(ctx, band);
        UploadBandSplit(ctx, band, range);
        CooToCsrCount<IdT>(ctx.blocks, ctx.stream, static_cast<const IdT*>(ctx.row), ctx.counts,
                           ctx.reduces, ctx.rowSplit + band * ctx.plan.splitWidth, ctx.tiling);
        // The scan below reads the histogram on the host, so the count pass of
        // the band has to complete before the read-back.
        CheckAcl(aclrtSynchronizeStream(ctx.stream), "count pass synchronisation");

        countsHost.resize(range.rows);
        CheckAcl(aclrtMemcpy(countsHost.data(), static_cast<size_t>(range.rows) * sizeof(uint32_t),
                             ctx.counts + range.begin,
                             static_cast<size_t>(range.rows) * sizeof(uint32_t),
                             ACL_MEMCPY_DEVICE_TO_HOST),
                 "count read-back");
        reducesHost.resize(static_cast<size_t>(range.activeBlocks) * COO_TO_CSR_REDUCE_WORDS);
        CheckAcl(aclrtMemcpy(reducesHost.data(), reducesHost.size() * sizeof(uint32_t), ctx.reduces,
                             reducesHost.size() * sizeof(uint32_t), ACL_MEMCPY_DEVICE_TO_HOST),
                 "reduction read-back");
        VerifyBandReductions(range, reducesHost);
        if (band == 0) {
            indptrHost.push_back(0);
        }
        for (uint32_t r = 0; r < range.rows; ++r) {
            indptrHost.push_back(static_cast<IdT>(indptrHost.back() + countsHost[r]));
        }
    }
    return indptrHost;
}

// Pass 2 per band: replay the edges in global order and place them at the
// scanned cursors. Each band owns its split, so no sync is needed here.
template <typename IdT>
void RunScatterPass(const PassContext& ctx, const IdT* col, const IdT* data, IdT* indptr,
                    IdT* indices, IdT* outData)
{
    for (int64_t band = 0; band < ctx.plan.numBands; ++band) {
        const BandRange range = MakeBand(ctx, band);
        UploadBandSplit(ctx, band, range);
        CooToCsrScatter<IdT>(ctx.blocks, ctx.stream, static_cast<const IdT*>(ctx.row), col, data,
                             indptr, indices, outData,
                             ctx.rowSplit + band * ctx.plan.splitWidth, ctx.tiling);
    }
}

template <typename IdT>
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> CooToCsrImpl(const torch::Tensor& row,
                                                                     const torch::Tensor& col,
                                                                     int64_t numRows,
                                                                     bool hasData,
                                                                     const torch::Tensor& data)
{
    const int64_t nnz = row.numel();
    torch::Tensor indptr = torch::empty({numRows + 1}, row.options());
    torch::Tensor indices = torch::empty({nnz}, row.options());
    torch::Tensor outData = torch::empty({nnz}, row.options());
    if (nnz == 0) {
        // No edge means no row carries one: every boundary is zero.
        indptr.zero_();
        return {indptr, indices, outData};
    }
    TORCH_CHECK(numRows > 0, kApi, ": row ids outside [0, 0) detected (", nnz, " edges)");

    const int64_t wantedBlocks = std::min<int64_t>(numRows, std::numeric_limits<uint32_t>::max());
    const uint32_t blocks = ops_gnn::sparse::ResolveAivCoreNum(static_cast<uint32_t>(wantedBlocks));
    const uint32_t ubAvailable = QueryUbAvailable();
    const BandPlan plan = PlanBands(numRows, blocks, ubAvailable, static_cast<int64_t>(sizeof(IdT)));

    // Scratch: the per-row histogram, the per-AIV [min, max] pairs and one row
    // split per band (a band owns its split so the scatter launches never race
    // on a shared buffer).
    const auto countOptions = row.options().dtype(at::kInt);
    torch::Tensor counts = torch::empty({numRows}, countOptions);
    torch::Tensor reduces =
        torch::empty({static_cast<int64_t>(blocks) * COO_TO_CSR_REDUCE_WORDS}, countOptions);
    torch::Tensor rowSplit = torch::empty({plan.numBands * plan.splitWidth}, countOptions);

    CooToCsrTilingData tiling;
    tiling.nnz = nnz;
    tiling.numRows = static_cast<uint32_t>(numRows);
    tiling.ubAvailable = ubAvailable;
    tiling.hasData = hasData ? 1u : 0u;

    PassContext ctx;
    ctx.row = row.data_ptr();
    ctx.counts = reinterpret_cast<uint32_t*>(counts.data_ptr<int32_t>());
    ctx.reduces = reinterpret_cast<uint32_t*>(reduces.data_ptr<int32_t>());
    ctx.rowSplit = reinterpret_cast<uint32_t*>(rowSplit.data_ptr<int32_t>());
    ctx.blocks = blocks;
    ctx.plan = plan;
    ctx.numRows = numRows;
    ctx.tiling = tiling;
    ctx.stream = c10_npu::getCurrentNPUStream(row.device().index()).stream();

    const std::vector<IdT> indptrHost = RunCountPass<IdT>(ctx);
    // Every valid edge was counted exactly once: a short total means some row id
    // fell outside [0, numRows).
    TORCH_CHECK(static_cast<int64_t>(indptrHost.back()) == nnz,
                kApi, ": row ids outside [0, num_rows) detected (counted ", indptrHost.back(),
                " of ", nnz, " edges)");
    CheckAcl(aclrtMemcpy(indptr.data_ptr<IdT>(), static_cast<size_t>(numRows + 1) * sizeof(IdT),
                         indptrHost.data(), static_cast<size_t>(numRows + 1) * sizeof(IdT),
                         ACL_MEMCPY_HOST_TO_DEVICE),
             "indptr upload");

    const IdT* dataPtr = hasData ? data.data_ptr<IdT>() : nullptr;
    RunScatterPass<IdT>(ctx, col.data_ptr<IdT>(), dataPtr, indptr.data_ptr<IdT>(),
                        indices.data_ptr<IdT>(), outData.data_ptr<IdT>());
    // The operator is not fully asynchronous: the host scan above already waits
    // for the count pass, and the scatter kernels read the band row splits and
    // the input arrays until they finish. Waiting here keeps those borrowed
    // buffers (and the caller's COO arrays) valid until the conversion is done.
    CheckAcl(aclrtSynchronizeStream(ctx.stream), "scatter pass synchronisation");
    return {indptr, indices, outData};
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> CooToCsr(const torch::Tensor& row,
                                                                const torch::Tensor& col,
                                                                int64_t numRows,
                                                                const std::optional<torch::Tensor>& data)
{
    CheckIdTensor(row, "row");
    CheckIdTensor(col, "col");
    TORCH_CHECK(row.device() == col.device(), kApi, ": row and col must be on the same NPU");
    TORCH_CHECK(row.scalar_type() == col.scalar_type(), kApi, ": row and col dtype must match");
    TORCH_CHECK(row.numel() == col.numel(),
                kApi, ": row and col must have the same length, got ", row.numel(), " and ", col.numel());
    TORCH_CHECK(numRows >= 0, kApi, ": num_rows must be non-negative, got ", numRows);
    TORCH_CHECK(numRows <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
                kApi, ": num_rows ", numRows, " exceeds uint32 addressing");

    const int64_t nnz = row.numel();
    bool hasData = false;
    torch::Tensor dataTensor;
    if (data.has_value() && data->defined()) {
        CheckIdTensor(*data, "data");
        TORCH_CHECK(data->device() == row.device(), kApi, ": data and row must be on the same NPU");
        TORCH_CHECK(data->scalar_type() == row.scalar_type(), kApi, ": data dtype must match row dtype");
        TORCH_CHECK(data->numel() == nnz,
                    kApi, ": data must have one entry per edge, got ", data->numel(), " and ", nnz);
        hasData = true;
        dataTensor = *data;
    }
    if (row.scalar_type() == at::kInt) {
        TORCH_CHECK(nnz <= std::numeric_limits<int32_t>::max(),
                    kApi, ": nnz ", nnz, " exceeds int32 index range");
    }

    const c10_npu::OptionalNPUGuard deviceGuard(row.device());
    const torch::Tensor rowContiguous = row.is_contiguous() ? row : row.contiguous();
    const torch::Tensor colContiguous = col.is_contiguous() ? col : col.contiguous();
    if (hasData && !dataTensor.is_contiguous()) {
        dataTensor = dataTensor.contiguous();
    }

    if (row.scalar_type() == at::kInt) {
        return CooToCsrImpl<int32_t>(rowContiguous, colContiguous, numRows, hasData, dataTensor);
    }
    return CooToCsrImpl<int64_t>(rowContiguous, colContiguous, numRows, hasData, dataTensor);
}

}  // namespace opsgnn

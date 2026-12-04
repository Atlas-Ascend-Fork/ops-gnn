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

#include "coo_to_csr/op_kernel/common/coo_to_csr_launch.h"
#include "coo_to_csr/op_kernel/common/coo_to_csr_tiling.h"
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

// How the rows are cut into bands for one pass.
struct BandPlan {
    int64_t rowsPerBand;
    int64_t numBands;
};

// Device table holding one (blocks + 1)-entry row split per band.
struct SplitTable {
    uint32_t* device;
    int64_t width;
};

// One pass of the conversion: how its rows are banded and which grid runs it.
struct PassPlan {
    BandPlan bands;
    uint32_t blocks;
    SplitTable split;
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
    void* laneSplit;        // arch35 lane cursors, one band-sized slab shared by all bands
    int64_t numRows;
    CooToCsrTilingData tiling;
    aclrtStream stream;
    PassPlan count;
    PassPlan scatter;
};

// Cuts `numRows` into bands of at most `rowsPerBand` rows. `divisor` is clamped
// to at least one so the division below can never see a zero, whatever capacity
// the platform reports.
BandPlan PlanBands(int64_t numRows, int64_t rowsPerBand)
{
    const int64_t rows = std::min<int64_t>(numRows, rowsPerBand);
    const int64_t divisor = rows > 0 ? rows : 1;
    return BandPlan{divisor, (numRows + divisor - 1) / divisor};
}

// Rows-per-band and grid geometry resolved once per conversion.
struct ConversionPlan {
    uint32_t countBlocks;
    uint32_t scatterBlocks;
    BandPlan countBands;
    BandPlan scatterBands;
    int64_t laneStride;     // lane cursor elements of one band (0 for arch22)
};

// Both passes filter the edge array once per block, so their bands are planned
// apart. The count keeps only a row histogram in UB; the scatter keeps a
// per-row cursor for every row of its band. The count limit leaves room for the
// two stream chunks and the 64-byte reduction line the arch22 kernel allocates
// next to its histogram.
ConversionPlan PlanConversion(int64_t numRows, uint32_t aivBlocks, uint32_t ubAvailable,
                              int64_t elementBytes)
{
    const int64_t countRowLimit =
        (static_cast<int64_t>(ubAvailable) -
         2 * static_cast<int64_t>(COO_TO_CSR_MIN_CHUNK_ELEMS) * elementBytes -
         static_cast<int64_t>(COO_TO_CSR_CACHE_LINE_BYTES)) /
        static_cast<int64_t>(sizeof(uint32_t));
    TORCH_CHECK(countRowLimit > 0, kApi, ": UB capacity too small for COO -> CSR");

    ConversionPlan plan;
    plan.countBlocks = aivBlocks;
    plan.scatterBlocks = aivBlocks;
    plan.laneStride = 0;
#ifdef OPSGNN_DAV_2201
    const int64_t scatterRowLimit = static_cast<int64_t>(ubAvailable) / (2 * elementBytes);
    plan.countBands = PlanBands(numRows, countRowLimit * static_cast<int64_t>(plan.countBlocks));
    plan.scatterBands = PlanBands(numRows, scatterRowLimit * static_cast<int64_t>(plan.scatterBlocks));
#else
    const int64_t countRowsPerBlock =
        std::min<int64_t>(countRowLimit, COO_TO_CSR_SIMT_COUNT_ROWS);
    const int64_t laneRowLimit =
        COO_TO_CSR_SIMT_LANE_BYTES / (static_cast<int64_t>(COO_TO_CSR_SCATTER_LANES) * elementBytes);
    plan.countBands = PlanBands(numRows, countRowsPerBlock * static_cast<int64_t>(plan.countBlocks));
    plan.scatterBands = PlanBands(numRows, laneRowLimit);
    plan.laneStride = static_cast<int64_t>(COO_TO_CSR_SCATTER_LANES) * plan.scatterBands.rowsPerBand;
#endif
    return plan;
}

// Device scratch of one conversion. Each band owns its split table; the lane
// cursor slab is shared by every band because scatter launches are serialized on
// one stream and each band clears its own cursor rows before use.
struct Scratch {
    torch::Tensor counts;
    torch::Tensor reduces;
    torch::Tensor countSplit;
    torch::Tensor scatterSplit;
    torch::Tensor laneSplit;
};

Scratch MakeScratch(const torch::Tensor& row, const ConversionPlan& plan, int64_t numRows)
{
    const auto countOptions = row.options().dtype(at::kInt);
    Scratch scratch;
    scratch.counts = torch::empty({numRows}, countOptions);
    scratch.reduces =
        torch::empty({static_cast<int64_t>(plan.countBlocks) * COO_TO_CSR_REDUCE_WORDS}, countOptions);
    scratch.countSplit = torch::empty(
        {plan.countBands.numBands * (static_cast<int64_t>(plan.countBlocks) + 1)}, countOptions);
    scratch.scatterSplit = torch::empty(
        {plan.scatterBands.numBands * (static_cast<int64_t>(plan.scatterBlocks) + 1)}, countOptions);
#ifndef OPSGNN_DAV_2201
    scratch.laneSplit = torch::empty({plan.laneStride}, row.options());
#endif
    return scratch;
}

PassContext MakePassContext(const torch::Tensor& row, const Scratch& scratch, const ConversionPlan& plan,
                            int64_t numRows, int64_t nnz, bool hasData, uint32_t ubAvailable)
{
    CooToCsrTilingData tiling;
    tiling.nnz = nnz;
    tiling.numRows = static_cast<uint32_t>(numRows);
    tiling.ubAvailable = ubAvailable;
    tiling.hasData = hasData ? 1u : 0u;
    tiling.bandRows = 0;
    tiling.rowsPerBlock = 0;

    PassContext ctx;
    ctx.row = row.data_ptr();
    ctx.counts = reinterpret_cast<uint32_t*>(scratch.counts.data_ptr<int32_t>());
    ctx.reduces = reinterpret_cast<uint32_t*>(scratch.reduces.data_ptr<int32_t>());
    ctx.laneSplit = nullptr;
#ifndef OPSGNN_DAV_2201
    ctx.laneSplit = scratch.laneSplit.data_ptr();
#endif
    ctx.numRows = numRows;
    ctx.tiling = tiling;
    ctx.stream = c10_npu::getCurrentNPUStream(row.device().index()).stream();
    ctx.count.bands = plan.countBands;
    ctx.count.blocks = plan.countBlocks;
    ctx.count.split = {reinterpret_cast<uint32_t*>(scratch.countSplit.data_ptr<int32_t>()),
                       static_cast<int64_t>(plan.countBlocks) + 1};
    ctx.scatter.bands = plan.scatterBands;
    ctx.scatter.blocks = plan.scatterBlocks;
    ctx.scatter.split = {reinterpret_cast<uint32_t*>(scratch.scatterSplit.data_ptr<int32_t>()),
                         static_cast<int64_t>(plan.scatterBlocks) + 1};
    return ctx;
}

BandRange MakeBand(const PassPlan& plan, int64_t numRows, int64_t band)
{
    BandRange range;
    range.begin = band * plan.bands.rowsPerBand;
    range.end = std::min<int64_t>(range.begin + plan.bands.rowsPerBand, numRows);
    range.rows = static_cast<uint32_t>(range.end - range.begin);
    range.activeBlocks = std::min<uint32_t>(plan.blocks, range.rows);
    range.split = BuildRowSplit(range.begin, range.end, range.activeBlocks, plan.blocks);
    return range;
}

// A band owns its split slice, so the launches of neighbouring bands never race
// on the buffer.
void UploadBandSplit(const PassPlan& plan, int64_t band, const BandRange& range)
{
    uint32_t* device = plan.split.device + band * plan.split.width;
    const size_t bytes = static_cast<size_t>(plan.blocks + 1) * sizeof(uint32_t);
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
    for (int64_t band = 0; band < ctx.count.bands.numBands; ++band) {
        const BandRange range = MakeBand(ctx.count, ctx.numRows, band);
        UploadBandSplit(ctx.count, band, range);
        CooToCsrTilingData bandTiling = ctx.tiling;
        bandTiling.bandRows = range.rows;
        bandTiling.rowsPerBlock = (range.rows + ctx.count.blocks - 1) / ctx.count.blocks;
        CooToCsrCount<IdT>(ctx.count.blocks, ctx.stream, static_cast<const IdT*>(ctx.row), ctx.counts,
                           ctx.reduces, ctx.count.split.device + band * ctx.count.split.width, bandTiling);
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
// scanned cursors. Bands share one lane slab; the launches are ordered on
// `ctx.stream`, so the next band only starts after the current one has finished.
template <typename IdT>
void RunScatterPass(const PassContext& ctx, const IdT* col, const IdT* data, IdT* indptr,
                    IdT* indices, IdT* outData)
{
    for (int64_t band = 0; band < ctx.scatter.bands.numBands; ++band) {
        const BandRange range = MakeBand(ctx.scatter, ctx.numRows, band);
        UploadBandSplit(ctx.scatter, band, range);
        CooToCsrTilingData bandTiling = ctx.tiling;
        bandTiling.bandRows = range.rows;
        bandTiling.rowsPerBlock = (range.rows + ctx.scatter.blocks - 1) / ctx.scatter.blocks;
        CooToCsrScatter<IdT>(ctx.scatter.blocks, ctx.stream, static_cast<const IdT*>(ctx.row), col, data,
                             indptr, indices, outData,
                             ctx.scatter.split.device + band * ctx.scatter.split.width, ctx.laneSplit,
                             bandTiling);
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
    const uint32_t aivBlocks = ops_gnn::sparse::ResolveAivCoreNum(static_cast<uint32_t>(wantedBlocks));
    const uint32_t ubAvailable = QueryUbAvailable();
    const ConversionPlan plan =
        PlanConversion(numRows, aivBlocks, ubAvailable, static_cast<int64_t>(sizeof(IdT)));
    const Scratch scratch = MakeScratch(row, plan, numRows);
    const PassContext ctx = MakePassContext(row, scratch, plan, numRows, nnz, hasData, ubAvailable);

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

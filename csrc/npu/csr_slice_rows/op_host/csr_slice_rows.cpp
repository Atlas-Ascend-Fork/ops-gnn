/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "csr_slice_rows/op_host/csr_slice_rows.h"

#include "csr_slice_rows/op_kernel/arch22/csr_slice_rows.h"

#include <cstdint>
#include <limits>
#include <type_traits>

#include "c10/core/DeviceGuard.h"
#include "common/aiv_launch_utils.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace opsgnn {
namespace {

const char* const API_NAME = "csr_slice_rows";

bool IsIndexDtype(const torch::Tensor& tensor)
{
    return tensor.scalar_type() == at::kInt || tensor.scalar_type() == at::kLong;
}

void CheckBase(const torch::Tensor& indptr, const torch::Tensor& indices,
               const std::optional<torch::Tensor>& data)
{
    TORCH_CHECK(indptr.dim() == 1, API_NAME, ": indptr must be a 1-D tensor");
    TORCH_CHECK(indices.dim() == 1, API_NAME, ": indices must be a 1-D tensor");
    TORCH_CHECK(IsIndexDtype(indptr) && indptr.scalar_type() == indices.scalar_type(), API_NAME,
                ": indptr and indices must share one int32 or int64 dtype");
    TORCH_CHECK(indptr.device().type() == c10::DeviceType::PrivateUse1, API_NAME,
                ": indptr must be on the NPU device");
    TORCH_CHECK(indptr.device() == indices.device(), API_NAME,
                ": indptr and indices must be on the same NPU device");
    TORCH_CHECK(indptr.numel() >= 1, API_NAME, ": indptr must hold at least one boundary");
    TORCH_CHECK(indptr.numel() - 1 <= std::numeric_limits<uint32_t>::max(), API_NAME,
                ": the matrix has too many rows for the 32-bit kernel arguments");
    TORCH_CHECK(indices.numel() <= std::numeric_limits<uint32_t>::max(), API_NAME,
                ": the matrix has too many stored entries for the 32-bit kernel arguments");
    if (!data) {
        return;
    }
    TORCH_CHECK(data->dim() == 1, API_NAME, ": data must be a 1-D tensor");
    TORCH_CHECK(data->scalar_type() == indptr.scalar_type(), API_NAME,
                ": data must share the int32/int64 dtype of indptr");
    TORCH_CHECK(data->device() == indptr.device(), API_NAME,
                ": data must be on the same NPU device as indptr");
    TORCH_CHECK(data->numel() == indices.numel(), API_NAME,
                ": data must hold one value per stored entry, got ", data->numel(),
                " for ", indices.numel(), " entries");
}

// Validate the CSR metadata before the kernels index into `indices`: a boundary
// array that starts elsewhere, ends past the entry count, or decreases would
// make the row copy read out of bounds or compute a wrapped row length.
void CheckCsrMetadata(const torch::Tensor& indptr, const torch::Tensor& indices)
{
    const int64_t numRows = indptr.numel() - 1;
    const int64_t first = indptr[0].item<int64_t>();
    const int64_t last = indptr[numRows].item<int64_t>();
    TORCH_CHECK(first == 0, API_NAME, ": indptr must start at 0, got ", first);
    TORCH_CHECK(last == indices.numel(), API_NAME,
                ": indptr must end at indices.numel() = ", indices.numel(), ", got ", last);
    if (numRows > 0) {
        const bool ordered = (indptr.narrow(0, 1, numRows) >=
                              indptr.narrow(0, 0, numRows)).all().item<int64_t>() != 0;
        TORCH_CHECK(ordered, API_NAME, ": indptr must be non-decreasing");
    }
}

template <typename IdxT>
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> SliceRange(
    const torch::Tensor& boundaries, const torch::Tensor& columns,
    const std::optional<torch::Tensor>& values, int64_t start, int64_t end,
    aclrtStream stream)
{
    const int64_t rows = end - start;
    const int64_t base = boundaries[start].item<int64_t>();
    const int64_t stop = boundaries[end].item<int64_t>();
    TORCH_CHECK(base >= 0 && base <= stop && stop <= columns.numel(), API_NAME,
                ": indptr[", start, "] = ", base, " and indptr[", end, "] = ", stop,
                " do not describe a valid slice of ", columns.numel(), " entries");
    auto outIndptr = torch::empty({rows + 1}, boundaries.options());
    if (rows > 0) {
        const uint32_t blocks =
            ops_gnn::sparse::ResolveAivCoreNum(static_cast<uint32_t>(rows) + 1U);
        LaunchCsrSliceRowsRange<IdxT>(blocks, stream, boundaries.data_ptr<IdxT>(),
                                      outIndptr.data_ptr<IdxT>(),
                                      static_cast<uint32_t>(start),
                                      static_cast<uint32_t>(rows));
    } else {
        outIndptr.zero_();
    }
    auto outIndices = columns.narrow(0, base, stop - base);
    auto outData = values ? values->narrow(0, base, stop - base)
                          : torch::arange(base, stop, columns.options());
    return {outIndptr, outIndices, outData};
}

template <typename IdxT>
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> SliceList(
    const torch::Tensor& boundaries, const torch::Tensor& columns,
    const std::optional<torch::Tensor>& values, const torch::Tensor& rowIds,
    uint32_t numRows, aclrtStream stream)
{
    const uint32_t count = static_cast<uint32_t>(rowIds.numel());
    auto options = columns.options();
    auto outIndptr = torch::empty({static_cast<int64_t>(count) + 1}, options);
    if (count == 0) {
        outIndptr.zero_();
        return {outIndptr, torch::empty({0}, options), torch::empty({0}, options)};
    }
    // A repeated row contributes its entries again, so the output size is not
    // bounded by the matrix nnz. Build the boundary array first, then allocate
    // the exact output size before the copy pass fills it.
    auto total = torch::empty({1}, boundaries.options().dtype(torch::kInt64));
    LaunchCsrSliceRowsPrefix<IdxT>(1, stream, boundaries.data_ptr<IdxT>(),
                                   rowIds.data_ptr<IdxT>(), outIndptr.data_ptr<IdxT>(),
                                   total.data_ptr<int64_t>(), count, numRows);
    const int64_t nnz = total.item<int64_t>();
    // The index dtype caps how many entries the returned indptr can describe.
    // Reject an overflowing result instead of sizing the output from a wrapped
    // prefix sum and then copying past its end.
    const int64_t maxNnz = std::is_same<IdxT, int32_t>::value
                               ? static_cast<int64_t>(std::numeric_limits<int32_t>::max())
                               : std::numeric_limits<int64_t>::max();
    TORCH_CHECK(nnz >= 0 && nnz <= maxNnz, API_NAME, ": selected rows expand to ", nnz,
                " entries, which exceeds the ",
                std::is_same<IdxT, int32_t>::value ? "int32" : "int64",
                " range of indptr");
    auto outIndices = torch::empty({nnz}, options);
    auto outData = torch::empty({nnz}, options);
    if (nnz > 0) {
        LaunchCsrSliceRowsCopy<IdxT>(1, stream, boundaries.data_ptr<IdxT>(),
                                     columns.data_ptr<IdxT>(),
                                     values ? values->data_ptr<IdxT>() : nullptr,
                                     rowIds.data_ptr<IdxT>(), outIndptr.data_ptr<IdxT>(),
                                     outIndices.data_ptr<IdxT>(), outData.data_ptr<IdxT>(),
                                     count, numRows, values ? 1U : 0U);
    }
    return {outIndptr, outIndices, outData};
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> CsrSliceRowsRange(
    const torch::Tensor& indptr, const torch::Tensor& indices, int64_t start, int64_t end,
    const std::optional<torch::Tensor>& data)
{
    CheckBase(indptr, indices, data);
    const int64_t numRows = indptr.numel() - 1;
    TORCH_CHECK(start >= 0 && start <= end && end <= numRows, API_NAME,
                ": the range [", start, ", ", end, ") must lie inside [0, ", numRows, ")");
    c10::DeviceGuard guard(indptr.device());
    CheckCsrMetadata(indptr, indices);
    auto stream = c10_npu::getCurrentNPUStream(indptr.get_device()).stream();

    auto boundaries = indptr.contiguous();
    auto columns = indices.contiguous();
    std::optional<torch::Tensor> values;
    if (data) {
        values = data->contiguous();
    }
    if (boundaries.data_ptr() != indptr.data_ptr() || columns.data_ptr() != indices.data_ptr() ||
        (values && values->data_ptr() != data->data_ptr())) {
        c10_npu::npuSynchronizeDevice();
    }
    if (indptr.scalar_type() == at::kInt) {
        return SliceRange<int32_t>(boundaries, columns, values, start, end, stream);
    }
    return SliceRange<int64_t>(boundaries, columns, values, start, end, stream);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> CsrSliceRows(
    const torch::Tensor& indptr, const torch::Tensor& indices, const torch::Tensor& rows,
    const std::optional<torch::Tensor>& data)
{
    CheckBase(indptr, indices, data);
    TORCH_CHECK(rows.dim() == 1, API_NAME, ": rows must be a 1-D tensor");
    TORCH_CHECK(rows.scalar_type() == indptr.scalar_type(), API_NAME,
                ": rows must share the int32/int64 dtype of indptr");
    TORCH_CHECK(rows.device() == indptr.device(), API_NAME,
                ": rows must be on the same NPU device as indptr");
    TORCH_CHECK(rows.numel() <= std::numeric_limits<uint32_t>::max(), API_NAME,
                ": len(rows) exceeds the 32-bit kernel arguments");
    c10::DeviceGuard guard(indptr.device());
    CheckCsrMetadata(indptr, indices);
    auto stream = c10_npu::getCurrentNPUStream(indptr.get_device()).stream();

    auto boundaries = indptr.contiguous();
    auto columns = indices.contiguous();
    auto rowIds = rows.contiguous();
    std::optional<torch::Tensor> values;
    if (data) {
        values = data->contiguous();
    }
    if (boundaries.data_ptr() != indptr.data_ptr() || columns.data_ptr() != indices.data_ptr() ||
        rowIds.data_ptr() != rows.data_ptr() ||
        (values && values->data_ptr() != data->data_ptr())) {
        c10_npu::npuSynchronizeDevice();
    }
    const uint32_t numRows = static_cast<uint32_t>(boundaries.numel() - 1);
    if (indptr.scalar_type() == at::kInt) {
        return SliceList<int32_t>(boundaries, columns, values, rowIds, numRows, stream);
    }
    return SliceList<int64_t>(boundaries, columns, values, rowIds, numRows, stream);
}

}  // namespace opsgnn

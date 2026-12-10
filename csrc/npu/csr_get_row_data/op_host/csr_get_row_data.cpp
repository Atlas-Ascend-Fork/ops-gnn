/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "csr_get_row_data/op_host/csr_get_row_data.h"

#include "csr_get_row_data/op_kernel/common/csr_get_row_data_launch.h"

#include <algorithm>
#include <cstdint>
#include <limits>

#include "c10/core/DeviceGuard.h"
#include "common/aiv_launch_utils.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace opsgnn {
namespace {

const char* const API_NAME = "csr_get_row_data";

bool IsIndexDtype(const torch::Tensor& tensor)
{
    return tensor.scalar_type() == at::kInt || tensor.scalar_type() == at::kLong;
}

void CheckIndexTensor(const torch::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.dim() == 1, API_NAME, ": ", name, " must be a 1-D tensor");
    TORCH_CHECK(IsIndexDtype(tensor), API_NAME, ": ", name,
                " must use an int32 or int64 dtype");
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1, API_NAME, ": ", name,
                " must be on the NPU device");
}

// Shape, dtype and device of the CSR metadata and of the row list.
void CheckInputs(const torch::Tensor& indptr, const torch::Tensor& indices,
                 const torch::Tensor& rows)
{
    CheckIndexTensor(indptr, "indptr");
    CheckIndexTensor(indices, "indices");
    CheckIndexTensor(rows, "rows");
    TORCH_CHECK(indptr.scalar_type() == indices.scalar_type(), API_NAME,
                ": indptr and indices must share one int32 or int64 dtype");
    TORCH_CHECK(rows.scalar_type() == indices.scalar_type(), API_NAME,
                ": rows must share the int32/int64 dtype of indices");
    TORCH_CHECK(indptr.device() == indices.device() && rows.device() == indices.device(),
                API_NAME, ": indptr, indices and rows must be on the same NPU device");
    TORCH_CHECK(indptr.numel() >= 1, API_NAME, ": indptr must hold at least one boundary");
    TORCH_CHECK(indptr.numel() - 1 <= std::numeric_limits<uint32_t>::max(), API_NAME,
                ": the matrix has too many rows for the 32-bit kernel arguments");
    TORCH_CHECK(indices.numel() <= std::numeric_limits<uint32_t>::max(), API_NAME,
                ": the matrix has too many stored entries for the 32-bit kernel arguments");
    TORCH_CHECK(rows.numel() <= std::numeric_limits<uint32_t>::max(), API_NAME,
                ": rows holds too many ids for the 32-bit kernel arguments");
    if (indices.scalar_type() == at::kInt) {
        TORCH_CHECK(indices.numel() <= std::numeric_limits<int32_t>::max(), API_NAME,
                    ": nnz ", indices.numel(), " exceeds the int32 index range");
    }
}

// Type of one output element: the `data` dtype when present, else the index dtype.
struct ValueSpec {
    bool hasData = false;
    torch::Tensor tensor;
    at::ScalarType dtype;
    int64_t bytes;
};

ValueSpec ResolveValue(const std::optional<torch::Tensor>& data, const torch::Tensor& indices)
{
    ValueSpec spec{false, torch::Tensor(), indices.scalar_type(), indices.element_size()};
    if (!data.has_value() || !data->defined()) {
        return spec;
    }
    const torch::Tensor& tensor = *data;
    TORCH_CHECK(tensor.dim() == 1, API_NAME, ": data must be a 1-D tensor");
    TORCH_CHECK(tensor.device() == indices.device(), API_NAME,
                ": data must be on the same NPU device as indices");
    TORCH_CHECK(tensor.numel() == indices.numel(), API_NAME,
                ": data must hold one value per stored entry, got ", tensor.numel(),
                " for ", indices.numel(), " entries");
    TORCH_CHECK(tensor.scalar_type() != at::kComplexFloat &&
                    tensor.scalar_type() != at::kComplexDouble,
                API_NAME, ": data must use a real dtype");
    TORCH_CHECK(!tensor.requires_grad(), API_NAME, ": autograd is not supported for data");
    const int64_t valueBytes = tensor.element_size();
    TORCH_CHECK(valueBytes == 1 || valueBytes == 2 || valueBytes == 4 || valueBytes == 8,
                API_NAME, ": unsupported data element size ", valueBytes,
                " bytes; expected 1, 2, 4 or 8");
    spec.hasData = true;
    spec.tensor = tensor;
    spec.dtype = tensor.scalar_type();
    spec.bytes = valueBytes;
    return spec;
}

// A malformed boundary array would let the kernels read `entries` out of bounds
// or compute a wrapped row length, so reject it on the host before launching.
// The boundary values and the ordering flag are gathered on the device first, so
// a single host read-back covers every check instead of one synchronization per
// value.
void CheckCsrMetadata(const torch::Tensor& indptr, const torch::Tensor& indices)
{
    const int64_t numRows = indptr.numel() - 1;
    torch::Tensor summary;
    if (numRows > 0) {
        const auto first = indptr.narrow(0, 0, 1).to(at::kLong);
        const auto last = indptr.narrow(0, numRows, 1).to(at::kLong);
        const auto ordered = (indptr.narrow(0, 1, numRows) >= indptr.narrow(0, 0, numRows))
                                 .all().to(at::kLong).reshape({1});
        summary = at::stack({first, last, ordered}).cpu();
    } else {
        const auto only = indptr.narrow(0, 0, 1).to(at::kLong);
        summary = at::stack({only, only, at::ones({1}, only.options())}).cpu();
    }
    const int64_t* values = summary.data_ptr<int64_t>();
    TORCH_CHECK(values[0] == 0, API_NAME, ": indptr must start at 0, got ", values[0]);
    TORCH_CHECK(values[1] == indices.numel(), API_NAME,
                ": indptr must end at indices.numel() = ", indices.numel(), ", got ", values[1]);
    TORCH_CHECK(values[2] != 0, API_NAME, ": indptr must be non-decreasing");
}

// The kernels read plain contiguous pointers, so non-contiguous inputs are
// copied into temporaries owned by this call.
struct ContiguousInputs {
    torch::Tensor bounds;
    torch::Tensor rowIds;
    std::optional<torch::Tensor> values;
    bool copied = false;
};

ContiguousInputs MakeContiguous(const torch::Tensor& indptr, const torch::Tensor& rows,
                                const ValueSpec& value)
{
    ContiguousInputs inputs;
    auto keep = [&inputs](const torch::Tensor& tensor) {
        if (tensor.is_contiguous()) {
            return tensor;
        }
        inputs.copied = true;
        return tensor.contiguous();
    };
    inputs.bounds = keep(indptr);
    inputs.rowIds = keep(rows);
    if (value.hasData) {
        inputs.values = keep(value.tensor);
    }
    return inputs;
}

template <typename IdxT>
void LaunchCount(uint32_t blocks, aclrtStream stream, const ContiguousInputs& inputs,
                 torch::Tensor& lengths, torch::Tensor& laneSums, int64_t numRows,
                 int64_t count)
{
    LaunchCsrGetRowDataCount<IdxT>(
        blocks, stream, inputs.bounds.data_ptr<IdxT>(), inputs.rowIds.data_ptr<IdxT>(),
        lengths.data_ptr<int64_t>(), laneSums.data_ptr<int64_t>(),
        static_cast<uint32_t>(count), static_cast<uint32_t>(numRows));
}

// Width dispatch of the copy pass: the value type only fixes the element width,
// because the values themselves are opaque bit patterns all the way to `out`.
template <typename IdxT>
void LaunchCopyWidth(uint32_t blocks, aclrtStream stream, const ContiguousInputs& inputs,
                     const ValueSpec& value, torch::Tensor& out, torch::Tensor& lengths,
                     torch::Tensor& laneBases, int64_t numRows, int64_t count,
                     int64_t outElems)
{
    const void* dataPtr = value.hasData ? inputs.values->data_ptr() : nullptr;
    switch (value.bytes) {
        case 1:
            LaunchCsrGetRowDataCopy<IdxT, uint8_t>(
                blocks, stream, inputs.bounds.data_ptr<IdxT>(), inputs.rowIds.data_ptr<IdxT>(),
                lengths.data_ptr<int64_t>(), laneBases.data_ptr<int64_t>(), dataPtr,
                out.data_ptr(), static_cast<uint32_t>(count), static_cast<uint32_t>(numRows),
                value.hasData ? 1U : 0U, static_cast<uint32_t>(outElems));
            break;
        case 2:
            LaunchCsrGetRowDataCopy<IdxT, uint16_t>(
                blocks, stream, inputs.bounds.data_ptr<IdxT>(), inputs.rowIds.data_ptr<IdxT>(),
                lengths.data_ptr<int64_t>(), laneBases.data_ptr<int64_t>(), dataPtr,
                out.data_ptr(), static_cast<uint32_t>(count), static_cast<uint32_t>(numRows),
                value.hasData ? 1U : 0U, static_cast<uint32_t>(outElems));
            break;
        case 4:
            LaunchCsrGetRowDataCopy<IdxT, uint32_t>(
                blocks, stream, inputs.bounds.data_ptr<IdxT>(), inputs.rowIds.data_ptr<IdxT>(),
                lengths.data_ptr<int64_t>(), laneBases.data_ptr<int64_t>(), dataPtr,
                out.data_ptr(), static_cast<uint32_t>(count), static_cast<uint32_t>(numRows),
                value.hasData ? 1U : 0U, static_cast<uint32_t>(outElems));
            break;
        case 8:
            LaunchCsrGetRowDataCopy<IdxT, uint64_t>(
                blocks, stream, inputs.bounds.data_ptr<IdxT>(), inputs.rowIds.data_ptr<IdxT>(),
                lengths.data_ptr<int64_t>(), laneBases.data_ptr<int64_t>(), dataPtr,
                out.data_ptr(), static_cast<uint32_t>(count), static_cast<uint32_t>(numRows),
                value.hasData ? 1U : 0U, static_cast<uint32_t>(outElems));
            break;
        default:
            TORCH_CHECK(false, API_NAME, ": unsupported data element size ", value.bytes,
                        " bytes; expected 1, 2, 4 or 8");
    }
}

// Three device passes: the per-row entry counts, the per-lane output bases and
// the copy of the stored values. The output length is only known after the lane
// sums are scanned, so the routine reads that total back once and sizes the
// result itself.
torch::Tensor RunDevicePasses(const torch::Tensor& indices, const ContiguousInputs& inputs,
                              const ValueSpec& value, aclrtStream stream, uint32_t blocks,
                              int64_t lanes, int64_t count, int64_t numRows)
{
    const auto scratchOptions = indices.options().dtype(at::kLong);
    // [0, count) is the entry count of every query; arch35 also keeps the local
    // offset of every query in [count, 2 * count), which lets it stripe the copy
    // pass by output element. arch22 only uses the first half.
    auto lengths = torch::empty({2 * count}, scratchOptions);
    auto laneSums = torch::empty({lanes}, scratchOptions);
    auto laneBases = torch::empty({lanes}, scratchOptions);
    auto total = torch::empty({1}, scratchOptions);

    const bool intIndex = indices.scalar_type() == at::kInt;
    if (intIndex) {
        LaunchCount<int32_t>(blocks, stream, inputs, lengths, laneSums, numRows, count);
    } else {
        LaunchCount<int64_t>(blocks, stream, inputs, lengths, laneSums, numRows, count);
    }
    LaunchCsrGetRowDataBases(1, stream, laneSums.data_ptr<int64_t>(),
                             laneBases.data_ptr<int64_t>(), total.data_ptr<int64_t>(),
                             static_cast<uint32_t>(lanes));
    // The exact output length is only known once the row lengths are summed, so
    // the result is sized from a single device read-back before the copy pass.
    const int64_t numElements = total.item<int64_t>();
    TORCH_CHECK(numElements >= 0, API_NAME, ": the selected rows expand to ", numElements,
                " entries, which is not a valid output length");
    auto out = torch::empty({numElements}, indices.options().dtype(value.dtype));
    if (numElements == 0) {
        return out;
    }
    if (intIndex) {
        LaunchCopyWidth<int32_t>(blocks, stream, inputs, value, out, lengths, laneBases,
                                 numRows, count, numElements);
    } else {
        LaunchCopyWidth<int64_t>(blocks, stream, inputs, value, out, lengths, laneBases,
                                 numRows, count, numElements);
    }
    return out;
}

}  // namespace

torch::Tensor CsrGetRowData(const torch::Tensor& indptr, const torch::Tensor& indices,
                            const torch::Tensor& rows,
                            const std::optional<torch::Tensor>& data)
{
    CheckInputs(indptr, indices, rows);
    const ValueSpec value = ResolveValue(data, indices);

    c10::DeviceGuard guard(indices.device());
    CheckCsrMetadata(indptr, indices);

    const int64_t count = rows.numel();
    const int64_t numRows = indptr.numel() - 1;
    if (count == 0 || numRows == 0 || indices.numel() == 0) {
        return torch::empty({0}, indices.options().dtype(value.dtype));
    }

    const auto stream = c10_npu::getCurrentNPUStream(indices.get_device()).stream();
    const ContiguousInputs inputs = MakeContiguous(indptr, rows, value);
    // A non-contiguous input is copied into a temporary; wait for that copy
    // before the kernels read it. On this stack the copy is not always ordered
    // against a launch on the same stream.
    if (inputs.copied) {
        c10_npu::npuSynchronizeDevice();
    }

#ifdef OPSGNN_DAV_2201
    // arch22 gives every AIV a stripe of the queries, so the query count sizes the
    // grid, and it publishes one row-length sum per AIV.
    const uint32_t blocks = ops_gnn::sparse::ResolveAivCoreNum(static_cast<uint32_t>(count));
    const int64_t lanes = static_cast<int64_t>(blocks);
#else
    // arch35 stripes the copy pass by output element and one query can expand to the
    // whole edge list, so the grid is sized for the larger of the two passes; it
    // publishes one row-length sum per SIMT lane.
    const int64_t widest = std::max<int64_t>(count, indices.numel());
    const uint32_t blocks = ops_gnn::sparse::ResolveAivCoreNum(static_cast<uint32_t>(
        std::min<int64_t>(widest, std::numeric_limits<uint32_t>::max())));
    const int64_t lanes = static_cast<int64_t>(blocks) * CSR_GET_ROW_DATA_SIMT_THREADS;
#endif
    auto out = RunDevicePasses(indices, inputs, value, stream, blocks, lanes, count, numRows);
    // The scratch arrays and any contiguous copy belong to this scope, and the
    // launches are asynchronous, so wait before they are released.
    if (inputs.copied) {
        c10_npu::npuSynchronizeDevice();
    }
    return out;
}

}  // namespace opsgnn

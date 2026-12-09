/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "csr_get_data/op_host/csr_get_data.h"

#include "csr_get_data/op_kernel/common/csr_get_data_launch.h"

#include <algorithm>
#include <cstdint>
#include <limits>

#include "c10/core/DeviceGuard.h"
#include "common/aiv_launch_utils.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace opsgnn {
namespace {

const char* const API_NAME = "csr_get_data";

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

// Shape, dtype and device of the four index arrays and of the stored entries.
void CheckInputs(const torch::Tensor& indptr, const torch::Tensor& indices,
                 const torch::Tensor& rows, const torch::Tensor& cols)
{
    CheckIndexTensor(indptr, "indptr");
    CheckIndexTensor(indices, "indices");
    CheckIndexTensor(rows, "rows");
    CheckIndexTensor(cols, "cols");
    TORCH_CHECK(indptr.scalar_type() == indices.scalar_type(), API_NAME,
                ": indptr and indices must share one int32 or int64 dtype");
    TORCH_CHECK(rows.scalar_type() == indices.scalar_type(), API_NAME,
                ": rows must share the int32/int64 dtype of indices");
    TORCH_CHECK(cols.scalar_type() == indices.scalar_type(), API_NAME,
                ": cols must share the int32/int64 dtype of indices");
    TORCH_CHECK(indptr.device() == indices.device() && rows.device() == indices.device() &&
                    cols.device() == indices.device(),
                API_NAME, ": indptr, indices, rows and cols must be on the same NPU device");
    TORCH_CHECK(indptr.numel() >= 1, API_NAME, ": indptr must hold at least one boundary");
    TORCH_CHECK(indptr.numel() - 1 <= std::numeric_limits<uint32_t>::max(), API_NAME,
                ": the matrix has too many rows for the 32-bit kernel arguments");
    TORCH_CHECK(indices.numel() <= std::numeric_limits<uint32_t>::max(), API_NAME,
                ": the matrix has too many stored entries for the 32-bit kernel arguments");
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

ValueSpec ResolveValue(const std::optional<torch::Tensor>& data,
                       const torch::Tensor& indices)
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

// A malformed boundary array would let the kernel read `indices` out of bounds
// or walk a negative row range, so reject it on the host before launching. The
// boundary values and the ordering flag are gathered on the device first, so a
// single host read-back covers every check instead of one synchronization per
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

// Bit pattern of `fillValue` in the output element type. Integer dtypes wrap
// like a C cast instead of going through the checked tensor conversion, so the
// default -1 also works for unsigned data; floating dtypes keep the usual
// conversion, including half and bfloat16.
uint64_t FillBits(at::ScalarType valueDtype, int64_t valueBytes, double fillValue)
{
    if (valueDtype == at::kBool) {
        return fillValue != 0.0 ? 1U : 0U;
    }
    if (at::isIntegralType(valueDtype, /*includeBool=*/false)) {
        // The cast below is only defined inside the int64 range; a fill value
        // outside it would silently wrap in an implementation-defined way.
        TORCH_CHECK(fillValue >= -9223372036854775808.0 && fillValue < 9223372036854775808.0,
                    API_NAME, ": fill_value ", fillValue, " is out of range for integer data");
        const int64_t integer = static_cast<int64_t>(fillValue);
        switch (valueBytes) {
            case 1:
                return static_cast<uint8_t>(integer);
            case 2:
                return static_cast<uint16_t>(integer);
            case 4:
                return static_cast<uint32_t>(integer);
            case 8:
                return static_cast<uint64_t>(integer);
            default:
                break;
        }
        TORCH_CHECK(false, API_NAME, ": unsupported data element size ", valueBytes,
                    " bytes; expected 1, 2, 4 or 8");
    }
    auto cpu = at::empty({1}, at::TensorOptions().dtype(valueDtype));
    cpu.fill_(fillValue);
    const uint8_t* raw = static_cast<const uint8_t*>(cpu.const_data_ptr());
    switch (valueBytes) {
        case 1:
            return raw[0];
        case 2:
            return *reinterpret_cast<const uint16_t*>(raw);
        case 4:
            return *reinterpret_cast<const uint32_t*>(raw);
        case 8:
            return *reinterpret_cast<const uint64_t*>(raw);
        default:
            TORCH_CHECK(false, API_NAME, ": unsupported data element size ", valueBytes,
                        " bytes; expected 1, 2, 4 or 8");
    }
    return 0;
}

// The kernel reads plain contiguous pointers, so non-contiguous inputs are
// copied into temporaries owned by this call.
struct ContiguousInputs {
    torch::Tensor bounds;
    torch::Tensor columns;
    torch::Tensor rowIds;
    torch::Tensor colIds;
    std::optional<torch::Tensor> values;
    bool copied = false;
};

ContiguousInputs MakeContiguous(const torch::Tensor& indptr, const torch::Tensor& indices,
                                const torch::Tensor& rows, const torch::Tensor& cols,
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
    inputs.columns = keep(indices);
    inputs.rowIds = keep(rows);
    inputs.colIds = keep(cols);
    if (value.hasData) {
        inputs.values = keep(value.tensor);
    }
    return inputs;
}

template <typename IdxT, typename ValT>
void LaunchTyped(uint32_t blocks, aclrtStream stream, const ContiguousInputs& inputs,
                 const ValueSpec& value, torch::Tensor& out, int64_t numRows, int64_t nnz,
                 int64_t numQueries, int64_t rowLen, int64_t colLen, int64_t rowStride,
                 int64_t colStride, uint64_t fillBits)
{
    const void* dataPtr = value.hasData ? inputs.values->data_ptr() : nullptr;
    LaunchCsrGetData<IdxT, ValT>(
        blocks, stream, inputs.bounds.data_ptr<IdxT>(), inputs.columns.data_ptr<IdxT>(),
        inputs.rowIds.data_ptr<IdxT>(), inputs.colIds.data_ptr<IdxT>(), dataPtr,
        out.data_ptr(), static_cast<uint32_t>(numRows), static_cast<uint32_t>(nnz),
        static_cast<uint32_t>(numQueries), static_cast<uint32_t>(rowLen),
        static_cast<uint32_t>(colLen), static_cast<uint32_t>(rowStride),
        static_cast<uint32_t>(colStride), fillBits, value.hasData ? 1U : 0U);
}

template <typename IdxT>
void LaunchWidth(uint32_t blocks, aclrtStream stream, const ContiguousInputs& inputs,
                 const ValueSpec& value, torch::Tensor& out, int64_t numRows, int64_t nnz,
                 int64_t numQueries, int64_t rowLen, int64_t colLen, int64_t rowStride,
                 int64_t colStride, uint64_t fillBits)
{
    switch (value.bytes) {
        case 1:
            LaunchTyped<IdxT, uint8_t>(blocks, stream, inputs, value, out, numRows, nnz,
                                       numQueries, rowLen, colLen, rowStride, colStride,
                                       fillBits);
            break;
        case 2:
            LaunchTyped<IdxT, uint16_t>(blocks, stream, inputs, value, out, numRows, nnz,
                                        numQueries, rowLen, colLen, rowStride, colStride,
                                        fillBits);
            break;
        case 4:
            LaunchTyped<IdxT, uint32_t>(blocks, stream, inputs, value, out, numRows, nnz,
                                        numQueries, rowLen, colLen, rowStride, colStride,
                                        fillBits);
            break;
        case 8:
            LaunchTyped<IdxT, uint64_t>(blocks, stream, inputs, value, out, numRows, nnz,
                                        numQueries, rowLen, colLen, rowStride, colStride,
                                        fillBits);
            break;
        default:
            TORCH_CHECK(false, API_NAME, ": unsupported data element size ", value.bytes,
                        " bytes; expected 1, 2, 4 or 8");
    }
}

void Dispatch(uint32_t blocks, aclrtStream stream, const ContiguousInputs& inputs,
              const ValueSpec& value, torch::Tensor& out, const torch::Tensor& indices,
              int64_t numRows, int64_t nnz, int64_t numQueries, int64_t rowLen,
              int64_t colLen, int64_t rowStride, int64_t colStride, uint64_t fillBits)
{
    if (indices.scalar_type() == at::kInt) {
        LaunchWidth<int32_t>(blocks, stream, inputs, value, out, numRows, nnz, numQueries,
                             rowLen, colLen, rowStride, colStride, fillBits);
    } else {
        LaunchWidth<int64_t>(blocks, stream, inputs, value, out, numRows, nnz, numQueries,
                             rowLen, colLen, rowStride, colStride, fillBits);
    }
}

}  // namespace

torch::Tensor CsrGetData(const torch::Tensor& indptr, const torch::Tensor& indices,
                         const torch::Tensor& rows, const torch::Tensor& cols,
                         const std::optional<torch::Tensor>& data, double fillValue)
{
    CheckInputs(indptr, indices, rows, cols);
    const int64_t rowLen = rows.numel();
    const int64_t colLen = cols.numel();
    TORCH_CHECK(rowLen == colLen || rowLen == 1 || colLen == 1, API_NAME,
                ": rows and cols must have the same length, or one side must hold a single id, got ",
                rowLen, " and ", colLen);
    const ValueSpec value = ResolveValue(data, indices);
    const int64_t numQueries =
        (rowLen == 0 || colLen == 0) ? 0 : std::max(rowLen, colLen);
    TORCH_CHECK(numQueries <= std::numeric_limits<uint32_t>::max(), API_NAME,
                ": the query list is too long for the 32-bit kernel arguments");

    c10::DeviceGuard guard(indices.device());
    CheckCsrMetadata(indptr, indices);

    auto out = torch::empty({numQueries}, indices.options().dtype(value.dtype));
    if (numQueries == 0) {
        return out;
    }

    const auto stream = c10_npu::getCurrentNPUStream(indices.get_device()).stream();
    const ContiguousInputs inputs = MakeContiguous(indptr, indices, rows, cols, value);
    const int64_t rowStride = (rowLen == 1 && colLen != 1) ? 0 : 1;
    const int64_t colStride = (colLen == 1 && rowLen != 1) ? 0 : 1;
    // A non-contiguous input is copied into a temporary; wait for that copy
    // before the query kernel reads it. On this stack the copy is not always
    // ordered against a launch on the same stream.
    if (inputs.copied) {
        c10_npu::npuSynchronizeDevice();
    }
    const uint64_t fillBits = FillBits(value.dtype, value.bytes, fillValue);
    const uint32_t blocks =
        ops_gnn::sparse::ResolveAivCoreNum(static_cast<uint32_t>(numQueries));
    Dispatch(blocks, stream, inputs, value, out, indices, inputs.bounds.numel() - 1,
             inputs.columns.numel(), numQueries, rowLen, colLen, rowStride, colStride,
             fillBits);
    // Non-contiguous inputs are copied into temporaries owned by this scope; the
    // launch is asynchronous, so wait before those buffers are released.
    if (inputs.copied) {
        c10_npu::npuSynchronizeDevice();
    }
    return out;
}

}  // namespace opsgnn

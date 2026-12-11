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
#include "common/csr_lookup_host.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace opsgnn {
namespace {

const char* const API_NAME = "csr_get_data";

// The CSR point-query operators share their host validation, value-spec and
// staging helpers; the operator name below keeps the error messages explicit.
using csr_lookup::CheckCsrMetadata;
using csr_lookup::CheckInputs;
using csr_lookup::ContiguousInputs;
using csr_lookup::MakeContiguous;
using csr_lookup::ResolveValue;
using csr_lookup::ValueSpec;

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
    CheckInputs(indptr, indices, rows, cols, API_NAME);
    const int64_t rowLen = rows.numel();
    const int64_t colLen = cols.numel();
    TORCH_CHECK(rowLen == colLen || rowLen == 1 || colLen == 1, API_NAME,
                ": rows and cols must have the same length, or one side must hold a single id, got ",
                rowLen, " and ", colLen);
    const ValueSpec value = ResolveValue(data, indices, API_NAME);
    const int64_t numQueries =
        (rowLen == 0 || colLen == 0) ? 0 : std::max(rowLen, colLen);
    TORCH_CHECK(numQueries <= std::numeric_limits<uint32_t>::max(), API_NAME,
                ": the query list is too long for the 32-bit kernel arguments");

    c10::DeviceGuard guard(indices.device());
    CheckCsrMetadata(indptr, indices, API_NAME);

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

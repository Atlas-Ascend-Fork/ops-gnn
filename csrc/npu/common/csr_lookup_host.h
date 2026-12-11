/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * Host-side helpers shared by the CSR point-query operators (`csr_get_data` and
 * `csr_get_data_and_indices`): index validation, value-spec resolution, the CSR
 * metadata check and the staging of non-contiguous inputs. Every helper takes the
 * public operator name so the error messages keep pointing at the operator the
 * caller used.
 */

#pragma once

#include <limits>
#include <optional>
#include <torch/extension.h>

#include <c10/core/DeviceType.h>

namespace opsgnn {
namespace csr_lookup {

inline bool IsIndexDtype(const torch::Tensor& tensor)
{
    return tensor.scalar_type() == at::kInt || tensor.scalar_type() == at::kLong;
}

inline void CheckIndexTensor(const torch::Tensor& tensor, const char* name, const char* api)
{
    TORCH_CHECK(tensor.dim() == 1, api, ": ", name, " must be a 1-D tensor");
    TORCH_CHECK(IsIndexDtype(tensor), api, ": ", name,
                " must use an int32 or int64 dtype");
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1, api, ": ", name,
                " must be on the NPU device");
}

// Shape, dtype and device of the four index arrays.
inline void CheckInputs(const torch::Tensor& indptr, const torch::Tensor& indices,
                        const torch::Tensor& rows, const torch::Tensor& cols,
                        const char* api)
{
    CheckIndexTensor(indptr, "indptr", api);
    CheckIndexTensor(indices, "indices", api);
    CheckIndexTensor(rows, "rows", api);
    CheckIndexTensor(cols, "cols", api);
    TORCH_CHECK(indptr.scalar_type() == indices.scalar_type(), api,
                ": indptr and indices must share one int32 or int64 dtype");
    TORCH_CHECK(rows.scalar_type() == indices.scalar_type(), api,
                ": rows must share the int32/int64 dtype of indices");
    TORCH_CHECK(cols.scalar_type() == indices.scalar_type(), api,
                ": cols must share the int32/int64 dtype of indices");
    TORCH_CHECK(indptr.device() == indices.device() && rows.device() == indices.device() &&
                    cols.device() == indices.device(),
                api, ": indptr, indices, rows and cols must be on the same NPU device");
    TORCH_CHECK(indptr.numel() >= 1, api, ": indptr must hold at least one boundary");
    TORCH_CHECK(indptr.numel() - 1 <= std::numeric_limits<uint32_t>::max(), api,
                ": the matrix has too many rows for the 32-bit kernel arguments");
    TORCH_CHECK(indices.numel() <= std::numeric_limits<uint32_t>::max(), api,
                ": the matrix has too many stored entries for the 32-bit kernel arguments");
    if (indices.scalar_type() == at::kInt) {
        TORCH_CHECK(indices.numel() <= std::numeric_limits<int32_t>::max(), api,
                    ": nnz ", indices.numel(), " exceeds the int32 index range");
    }
}

// Dtype and element width of the value half of the result: the `data` dtype when
// present, else the index dtype.
struct ValueSpec {
    bool hasData = false;
    torch::Tensor tensor;
    at::ScalarType dtype;
    int64_t bytes;
};

inline ValueSpec ResolveValue(const std::optional<torch::Tensor>& data,
                              const torch::Tensor& indices, const char* api)
{
    ValueSpec spec{false, torch::Tensor(), indices.scalar_type(), indices.element_size()};
    if (!data.has_value() || !data->defined()) {
        return spec;
    }
    const torch::Tensor& tensor = *data;
    TORCH_CHECK(tensor.dim() == 1, api, ": data must be a 1-D tensor");
    TORCH_CHECK(tensor.device() == indices.device(), api,
                ": data must be on the same NPU device as indices");
    TORCH_CHECK(tensor.numel() == indices.numel(), api,
                ": data must hold one value per stored entry, got ", tensor.numel(),
                " for ", indices.numel(), " entries");
    TORCH_CHECK(!tensor.is_complex(), api, ": data must use a real dtype");
    TORCH_CHECK(!tensor.requires_grad(), api, ": autograd is not supported for data");
    const int64_t valueBytes = tensor.element_size();
    TORCH_CHECK(valueBytes == 1 || valueBytes == 2 || valueBytes == 4 || valueBytes == 8,
                api, ": unsupported data element size ", valueBytes,
                " bytes; expected 1, 2, 4 or 8");
    spec.hasData = true;
    spec.tensor = tensor;
    spec.dtype = tensor.scalar_type();
    spec.bytes = valueBytes;
    return spec;
}

// A malformed boundary array would let the kernels read `indices` out of bounds
// or walk a negative row range, so reject it on the host before launching. The
// boundary values and the ordering flag are gathered on the device first, so a
// single host read-back covers every check instead of one synchronization per
// value.
inline void CheckCsrMetadata(const torch::Tensor& indptr, const torch::Tensor& indices,
                             const char* api)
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
    TORCH_CHECK(values[0] == 0, api, ": indptr must start at 0, got ", values[0]);
    TORCH_CHECK(values[1] == indices.numel(), api,
                ": indptr must end at indices.numel() = ", indices.numel(), ", got ", values[1]);
    TORCH_CHECK(values[2] != 0, api, ": indptr must be non-decreasing");
}

// The kernels read plain contiguous pointers, so non-contiguous inputs are
// copied into temporaries owned by this call.
struct ContiguousInputs {
    torch::Tensor bounds;
    torch::Tensor columns;
    torch::Tensor rowIds;
    torch::Tensor colIds;
    std::optional<torch::Tensor> values;
    bool copied = false;
};

inline ContiguousInputs MakeContiguous(const torch::Tensor& indptr, const torch::Tensor& indices,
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

} // namespace csr_lookup
} // namespace opsgnn

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "csr_to_coo/op_host/csr_to_coo.h"

#include "csr_to_coo/op_kernel/arch35/csr_to_coo.h"

#include <cstdint>
#include <limits>

#include "c10/core/DeviceGuard.h"
#include "common/csr_lookup_host.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace opsgnn {
namespace {

const char* const API_NAME = "csr_to_coo";

void CheckInputs(const torch::Tensor& indptr, const torch::Tensor& indices,
                 const std::optional<torch::Tensor>& data, bool& hasData)
{
    using csr_lookup::CheckIndexTensor;
    CheckIndexTensor(indptr, "indptr", API_NAME);
    CheckIndexTensor(indices, "indices", API_NAME);
    TORCH_CHECK(indptr.scalar_type() == indices.scalar_type(), API_NAME,
                ": indptr and indices must share one int32 or int64 dtype");
    TORCH_CHECK(indptr.device() == indices.device(), API_NAME,
                ": indptr and indices must be on the same NPU device");
    TORCH_CHECK(indptr.numel() >= 1, API_NAME, ": indptr must hold at least one boundary");

    hasData = data.has_value() && data->defined();
    if (!hasData) {
        return;
    }
    CheckIndexTensor(*data, "data", API_NAME);
    TORCH_CHECK(data->scalar_type() == indices.scalar_type(), API_NAME,
                ": data must share the int32/int64 dtype of indices");
    TORCH_CHECK(data->device() == indices.device(), API_NAME,
                ": data must be on the same NPU device as indices");
    TORCH_CHECK(data->numel() == indices.numel(), API_NAME,
                ": data must hold one value per stored entry, got ", data->numel(), " for ",
                indices.numel(), " entries");
    TORCH_CHECK(!data->requires_grad(), API_NAME, ": autograd is not supported for data");
}

void CheckLimits(const torch::Tensor& indices, int64_t numRows, int64_t nnz, bool dataAsOrder)
{
    TORCH_CHECK(numRows <= std::numeric_limits<uint32_t>::max(), API_NAME,
                ": the matrix has too many rows for the 32-bit kernel arguments");
    TORCH_CHECK(nnz <= std::numeric_limits<uint32_t>::max(), API_NAME,
                ": the matrix has too many stored entries for the 32-bit kernel arguments");
    if (indices.scalar_type() == at::kInt) {
        TORCH_CHECK(nnz <= std::numeric_limits<int32_t>::max(), API_NAME,
                    ": nnz ", nnz, " exceeds the int32 index range");
    }
    if (dataAsOrder) {
        // DGL enters CSRToCOODataAsOrder for the whole flag=true branch, even
        // when data is absent and the conversion falls back to the plain path.
        TORCH_CHECK(numRows <= std::numeric_limits<int32_t>::max(), API_NAME,
                    ": data_as_order requires num_rows <= INT32_MAX, got ", numRows);
        TORCH_CHECK(nnz <= std::numeric_limits<int32_t>::max(), API_NAME,
                    ": data_as_order requires nnz <= INT32_MAX, got ", nnz);
    }
}

torch::Tensor ContiguousOrCopy(const torch::Tensor& tensor, bool& copied)
{
    if (tensor.is_contiguous()) {
        return tensor;
    }
    copied = true;
    return tensor.contiguous();
}

template <typename IdT>
void LaunchPlain(aclrtStream stream, const torch::Tensor& indptr, torch::Tensor& row,
                 int64_t numRows, int64_t nnz)
{
    LaunchCsrToCoo<IdT>(stream, indptr.data_ptr<IdT>(), row.data_ptr<IdT>(), numRows, nnz);
}

template <typename IdT>
void LaunchScatter(aclrtStream stream, const torch::Tensor& indptr, const torch::Tensor& indices,
                   const torch::Tensor& data, torch::Tensor& row, torch::Tensor& col,
                   int64_t numRows, int64_t nnz)
{
    LaunchCsrToCooDataAsOrder<IdT>(stream, indptr.data_ptr<IdT>(), indices.data_ptr<IdT>(),
                                   data.data_ptr<IdT>(), row.data_ptr<IdT>(), col.data_ptr<IdT>(),
                                   numRows, nnz);
}

std::tuple<torch::Tensor, torch::Tensor, std::optional<torch::Tensor>> RunScatter(
    const torch::Tensor& bounds, const torch::Tensor& indices, const torch::Tensor& data,
    torch::Tensor& row, int64_t numRows, int64_t nnz, bool copied)
{
    torch::Tensor columns = ContiguousOrCopy(indices, copied);
    torch::Tensor order = ContiguousOrCopy(data, copied);
    torch::Tensor col = torch::empty({nnz}, indices.options());
    row.fill_(-1);
    // Take the stream only after every torch op above. .stream() drains
    // torch_npu's host dispatch queue, while a raw AscendC launch bypasses it;
    // otherwise the sentinel fill could be submitted after the scatter kernel.
    const aclrtStream stream = c10_npu::getCurrentNPUStream(indices.get_device()).stream();
    if (copied) {
        c10_npu::npuSynchronizeDevice();
    }
    if (indices.scalar_type() == at::kInt) {
        LaunchScatter<int32_t>(stream, bounds, columns, order, row, col, numRows, nnz);
    } else {
        LaunchScatter<int64_t>(stream, bounds, columns, order, row, col, numRows, nnz);
    }
    // nnz guarded writes into nnz slots leave at least one sentinel when a
    // duplicate or an out-of-range destination exists.
    const bool incomplete = row.eq(-1).any().item<bool>();
    TORCH_CHECK(!incomplete, API_NAME,
                ": data must be a permutation of [0, nnz); found a duplicate or "
                "out-of-range destination");
    return {row, col, std::optional<torch::Tensor>()};
}

void RunPlain(const torch::Tensor& bounds, const torch::Tensor& indices, torch::Tensor& row,
              int64_t numRows, int64_t nnz, bool copied)
{
    // Take the stream only after every torch op above. .stream() drains
    // torch_npu's host dispatch queue, while a raw AscendC launch bypasses it.
    const aclrtStream stream = c10_npu::getCurrentNPUStream(indices.get_device()).stream();
    if (copied) {
        // The raw kernel launch is invisible to PyTorch's copy bookkeeping, so
        // implicit copies must land before the kernel reads them.
        c10_npu::npuSynchronizeDevice();
    }
    if (indices.scalar_type() == at::kInt) {
        LaunchPlain<int32_t>(stream, bounds, row, numRows, nnz);
    } else {
        LaunchPlain<int64_t>(stream, bounds, row, numRows, nnz);
    }
    if (copied) {
        // Temporaries (and the bounds copy of a non-contiguous indptr) live only
        // until this call returns, so wait for the asynchronous kernel.
        c10_npu::npuSynchronizeDevice();
    }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, std::optional<torch::Tensor>> CsrToCoo(
    const torch::Tensor& indptr, const torch::Tensor& indices,
    const std::optional<torch::Tensor>& data, bool dataAsOrder)
{
    bool hasData = false;
    CheckInputs(indptr, indices, data, hasData);

    c10::DeviceGuard guard(indices.device());
    csr_lookup::CheckCsrMetadata(indptr, indices, API_NAME);

    const int64_t numRows = indptr.numel() - 1;
    const int64_t nnz = indices.numel();
    CheckLimits(indices, numRows, nnz, dataAsOrder);
    const std::optional<torch::Tensor> values =
        hasData ? data : std::optional<torch::Tensor>();

    bool copied = false;
    const torch::Tensor bounds = ContiguousOrCopy(indptr, copied);
    torch::Tensor row = torch::empty({nnz}, indices.options());

    if (nnz == 0) {
        if (dataAsOrder) {
            // The data-as-order branch returns two fresh empty arrays and no
            // data array; an empty data tensor is a valid permutation of the
            // empty range.
            return {row, torch::empty({0}, indices.options()),
                    std::optional<torch::Tensor>()};
        }
        return {row, indices, values};
    }

    if (dataAsOrder && hasData) {
        return RunScatter(bounds, indices, *data, row, numRows, nnz, copied);
    }
    RunPlain(bounds, indices, row, numRows, nnz, copied);
    return {row, indices, values};
}

}  // namespace opsgnn

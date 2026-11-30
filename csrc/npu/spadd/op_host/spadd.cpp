/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "spadd.h"

#include <cmath>
#include <cstdint>
#include <string>

#include <acl/acl.h>
#include <c10/core/DeviceGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include "../op_kernel/common/spadd_common.h"

namespace opsgnn {
namespace {

using at::Tensor;

// The kernels carry int32 shapes, so every dimension and non-zero count is
// checked against this limit before it is narrowed. The limit is one below
// INT32_MAX because the CSR row-pointer arrays are sized ``rows + 1`` and the
// union of both operands can hold ``nnzA + nnzB`` coordinates: accepting
// INT32_MAX would overflow those expressions in the signed int32 domain.
constexpr int64_t kShapeLimit = 2147483646;

int DtypeOf(const Tensor& value)
{
    if (value.scalar_type() == at::kFloat) {
        return 0;
    }
    if (value.scalar_type() == at::kHalf) {
        return 1;
    }
    TORCH_CHECK(false, "spadd supports float32 and float16 values");
    return 0;
}

void CheckSide(const Tensor& index, const Tensor& value, const char* side)
{
    const std::string index_name = std::string("index_") + side;
    const std::string value_name = std::string("value_") + side;
    TORCH_CHECK(index.device().type() == c10::DeviceType::PrivateUse1,
                "spadd ", index_name, " must be an NPU tensor");
    TORCH_CHECK(index.scalar_type() == at::kLong, "spadd ", index_name, " dtype must be int64");
    TORCH_CHECK(index.dim() == 2 && index.size(0) == 2, "spadd ", index_name,
                " must have shape [2, nnz]");
    TORCH_CHECK(value.device() == index.device(), "spadd ", value_name,
                " must live on the same NPU as its index");
    TORCH_CHECK(value.dim() == 1, "spadd ", value_name, " must be 1-D");
    TORCH_CHECK(value.numel() == index.size(1), "spadd ", value_name,
                " length must equal the number of edges");
    TORCH_CHECK(value.scalar_type() == at::kFloat || value.scalar_type() == at::kHalf,
                "spadd ", value_name, " dtype must be float32 or float16");
}

void CheckArguments(const Tensor& index_a, const Tensor& value_a, const Tensor& index_b,
                    const Tensor& value_b, int64_t rows, int64_t cols)
{
    CheckSide(index_a, value_a, "a");
    CheckSide(index_b, value_b, "b");
    TORCH_CHECK(value_a.device() == value_b.device(), "spadd a and b must live on the same NPU");
    TORCH_CHECK(value_a.scalar_type() == value_b.scalar_type(),
                "spadd a and b must share one value dtype");
    TORCH_CHECK(rows >= 0 && cols >= 0, "spadd rows and cols must be nonnegative");
    TORCH_CHECK(rows <= kShapeLimit && cols <= kShapeLimit, "spadd rows and cols must fit int32");
    TORCH_CHECK(index_a.size(1) <= kShapeLimit && index_b.size(1) <= kShapeLimit,
                "spadd edge counts must fit int32");
    TORCH_CHECK(index_a.size(1) + index_b.size(1) <= kShapeLimit,
                "spadd union size must fit int32");
}

std::tuple<Tensor, Tensor> EmptyResult(const Tensor& value)
{
    return {at::empty({2, 0}, value.options().dtype(at::kLong)), at::empty({0}, value.options())};
}

// Buffers the pipeline reads before writing are cleared on the operator's own
// stream. A host fill would be a separate task and could be scheduled around the
// directly launched kernels, so the clear is an ACL stream task.
void ClearDevice(void* pointer, size_t bytes, void* stream)
{
    if (bytes == 0) {
        return;
    }
    const aclError status =
        aclrtMemsetAsync(pointer, bytes, 0, bytes, static_cast<aclrtStream>(stream));
    TORCH_CHECK(status == ACL_SUCCESS, "spadd: device clear failed, error code ",
                static_cast<int>(status));
}

// Every directly launched kernel is followed by a last-error read inside the
// launch wrapper, so a failed launch is reported at its own stage instead of
// surfacing later as an opaque stream failure.
void CheckLaunch(aclError status, const char* stage)
{
    TORCH_CHECK(status == ACL_SUCCESS, "spadd: ", stage, " kernel launch failed, error code ",
                static_cast<int>(status));
}

// A single-element device read, queued behind the kernels on the same stream so
// the value is complete when the stream drains.
template <typename T>
T ReadScalar(const Tensor& tensor, void* stream)
{
    T host = 0;
    aclrtStream aclStream = static_cast<aclrtStream>(stream);
    aclError status = aclrtMemcpyAsync(&host, sizeof(T), tensor.data_ptr(), sizeof(T),
                                       ACL_MEMCPY_DEVICE_TO_HOST, aclStream);
    TORCH_CHECK(status == ACL_SUCCESS, "spadd: device readback failed, error code ",
                static_cast<int>(status));
    status = aclrtSynchronizeStream(aclStream);
    TORCH_CHECK(status == ACL_SUCCESS, "spadd: stream synchronisation failed, error code ",
                static_cast<int>(status));
    return host;
}

// Row pointers and narrowed columns of both operands plus the sticky status
// block. Word 0 is raised by any kernel that meets an out-of-range coordinate,
// an unsorted row id or a duplicated column.
struct CsrStructure {
    Tensor rowPtrA;
    Tensor colA;
    Tensor rowPtrB;
    Tensor colB;
    Tensor status;
};

CsrStructure BuildCsr(const Tensor& index_a, const Tensor& index_b, const SpaddShape& shape,
                      const at::TensorOptions& i32, void* stream)
{
    const Tensor row_a = at::empty({shape.nnzA}, i32);
    const Tensor col_a = at::empty({shape.nnzA}, i32);
    const Tensor row_b = at::empty({shape.nnzB}, i32);
    const Tensor col_b = at::empty({shape.nnzB}, i32);
    const Tensor row_ptr_a = at::empty({static_cast<int64_t>(shape.rows) + 1}, i32);
    const Tensor row_ptr_b = at::empty({static_cast<int64_t>(shape.rows) + 1}, i32);
    const Tensor status = at::empty({SPADD_ERROR_WORDS}, i32);

    ClearDevice(status.data_ptr(), static_cast<size_t>(SPADD_ERROR_WORDS) * sizeof(int32_t), stream);

    CheckLaunch(SpaddConvertIndices(index_a.data_ptr(), row_a.data_ptr(), col_a.data_ptr(),
                                    index_b.data_ptr(), row_b.data_ptr(), col_b.data_ptr(), shape,
                                    status.data_ptr(), stream),
                "index conversion");
    CheckLaunch(SpaddBuildRowPtr(row_a.data_ptr(), col_a.data_ptr(), row_ptr_a.data_ptr(), 0, shape,
                                 status.data_ptr(), stream),
                "row pointer of operand a");
    CheckLaunch(SpaddBuildRowPtr(row_b.data_ptr(), col_b.data_ptr(), row_ptr_b.data_ptr(), 1, shape,
                                 status.data_ptr(), stream),
                "row pointer of operand b");
    return {row_ptr_a, col_a, row_ptr_b, col_b, status};
}

void CheckCoalesced(const Tensor& status, void* stream)
{
    if (ReadScalar<int32_t>(status, stream) != 0) {
        TORCH_CHECK(false, "spadd requires coalesced inputs: every row id must be in range and "
                           "sorted ascending, and the column ids must be strictly ascending inside "
                           "each row (merge duplicates first, see coalesced=False)");
    }
}

// Unique coordinates of every output row, then the prefix sum that turns them
// into per-row offsets. The closing offset is the output length.
std::tuple<Tensor, int32_t> CountOutput(const CsrStructure& csr, const SpaddShape& shape,
                                        void* stream)
{
    const auto i32 = csr.rowPtrA.options();
    const Tensor counts = at::empty({shape.rows}, i32);
    const Tensor offsets = at::empty({static_cast<int64_t>(shape.rows) + 1}, i32);
    const int32_t chunks = static_cast<int32_t>(
        (static_cast<int64_t>(shape.rows) + SPADD_SCAN_CHUNK - 1) / SPADD_SCAN_CHUNK);
    const Tensor sums = at::empty({chunks * SPADD_CHUNK_SUM_STRIDE_INT32}, i32);
    const Tensor prefix = at::empty({chunks}, i32);

    CheckLaunch(SpaddCountRows(csr.rowPtrA.data_ptr(), csr.colA.data_ptr(), csr.rowPtrB.data_ptr(),
                               csr.colB.data_ptr(), counts.data_ptr(), shape, stream),
                "output count");
    CheckLaunch(SpaddScanInt32(counts.data_ptr(), offsets.data_ptr(), sums.data_ptr(),
                               prefix.data_ptr(), shape.rows, stream),
                "prefix sum");
    return {offsets, ReadScalar<int32_t>(offsets.select(0, shape.rows), stream)};
}

}  // namespace

std::tuple<Tensor, Tensor> SpaddForward(Tensor index_a, Tensor value_a, Tensor index_b,
                                        Tensor value_b, int64_t rows, int64_t cols, double alpha)
{
    CheckArguments(index_a, value_a, index_b, value_b, rows, cols);
    TORCH_CHECK(std::isfinite(alpha), "spadd alpha must be finite");
    // The kernel receives a float32 alpha, so a finite double that overflows the
    // narrowing would otherwise turn the whole product into inf.
    TORCH_CHECK(std::isfinite(static_cast<float>(alpha)),
                "spadd alpha must be representable as float32");

    const int64_t nnz_a = index_a.size(1);
    const int64_t nnz_b = index_b.size(1);
    c10::DeviceGuard guard(value_a.device());
    if (nnz_a == 0 && nnz_b == 0) {
        return EmptyResult(value_a);
    }
    TORCH_CHECK(rows > 0, "spadd cannot hold edges in a matrix with zero rows");
    TORCH_CHECK(cols > 0, "spadd cannot hold edges in a matrix with zero columns");

    const int dtype = DtypeOf(value_a);

    // Copying to contiguous happens before the stream is resolved: the stream
    // lookup drains torch_npu's host queue, so it must not be overtaken by our
    // direct launches.
    const Tensor ia = index_a.contiguous();
    const Tensor va = value_a.contiguous();
    const Tensor ib = index_b.contiguous();
    const Tensor vb = value_b.contiguous();

    const SpaddShape shape{static_cast<int32_t>(rows), static_cast<int32_t>(cols),
                           static_cast<int32_t>(nnz_a), static_cast<int32_t>(nnz_b), dtype,
                           static_cast<float>(alpha)};
    void* stream = c10_npu::getCurrentNPUStream(value_a.device().index()).stream();

    const CsrStructure csr = BuildCsr(ia, ib, shape, ia.options().dtype(at::kInt), stream);
    CheckCoalesced(csr.status, stream);

    const auto [row_ptr_out, total] = CountOutput(csr, shape, stream);
    if (total == 0) {
        return EmptyResult(va);
    }

    const Tensor index_c = at::empty({2, total}, ia.options());
    const Tensor value_c = at::empty({total}, va.options());
    CheckLaunch(SpaddMergeRows(csr.rowPtrA.data_ptr(), csr.colA.data_ptr(), va.data_ptr(),
                               csr.rowPtrB.data_ptr(), csr.colB.data_ptr(), vb.data_ptr(),
                               row_ptr_out.data_ptr(), index_c.data_ptr(), value_c.data_ptr(),
                               total, shape, stream),
                "merge");
    return {index_c, value_c};
}

}  // namespace opsgnn

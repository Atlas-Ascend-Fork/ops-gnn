/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "csr_slice_rows/op_kernel/arch22/csr_slice_rows_kernel.h"
#include "csr_slice_rows/op_kernel/arch22/csr_slice_rows.h"

#include <type_traits>

OPSGNN_DEFINE_CSR_SLICE_ROWS_RANGE_KERNEL(int32_t, csr_slice_rows_range_int32)
OPSGNN_DEFINE_CSR_SLICE_ROWS_RANGE_KERNEL(int64_t, csr_slice_rows_range_int64)
OPSGNN_DEFINE_CSR_SLICE_ROWS_PREFIX_KERNEL(int32_t, csr_slice_rows_prefix_int32)
OPSGNN_DEFINE_CSR_SLICE_ROWS_PREFIX_KERNEL(int64_t, csr_slice_rows_prefix_int64)
OPSGNN_DEFINE_CSR_SLICE_ROWS_COPY_KERNEL(int32_t, csr_slice_rows_copy_int32)
OPSGNN_DEFINE_CSR_SLICE_ROWS_COPY_KERNEL(int64_t, csr_slice_rows_copy_int64)

namespace opsgnn {
namespace {

template <typename PtrT>
inline uint8_t* Bytes(PtrT* pointer)
{
    return reinterpret_cast<uint8_t*>(pointer);
}

template <typename PtrT>
inline uint8_t* ConstBytes(const PtrT* pointer)
{
    return reinterpret_cast<uint8_t*>(const_cast<PtrT*>(pointer));
}

}  // namespace

template <typename IdxT>
void LaunchCsrSliceRowsRange(uint32_t blocks, aclrtStream stream, const IdxT* indptr,
                             IdxT* outIndptr, uint32_t start, uint32_t numRows)
{
    if constexpr (std::is_same<IdxT, int32_t>::value) {
        csr_slice_rows_range_int32<<<blocks, nullptr, stream>>>(ConstBytes(indptr),
                                                                Bytes(outIndptr), start,
                                                                numRows);
    } else {
        csr_slice_rows_range_int64<<<blocks, nullptr, stream>>>(ConstBytes(indptr),
                                                                Bytes(outIndptr), start,
                                                                numRows);
    }
}

template <typename IdxT>
void LaunchCsrSliceRowsPrefix(uint32_t blocks, aclrtStream stream, const IdxT* indptr,
                              const IdxT* rows, IdxT* outIndptr, int64_t* totalOut,
                              uint32_t count, uint32_t numRows)
{
    if constexpr (std::is_same<IdxT, int32_t>::value) {
        csr_slice_rows_prefix_int32<<<blocks, nullptr, stream>>>(
            ConstBytes(indptr), ConstBytes(rows), Bytes(outIndptr), Bytes(totalOut), count,
            numRows);
    } else {
        csr_slice_rows_prefix_int64<<<blocks, nullptr, stream>>>(
            ConstBytes(indptr), ConstBytes(rows), Bytes(outIndptr), Bytes(totalOut), count,
            numRows);
    }
}

template <typename IdxT>
void LaunchCsrSliceRowsCopy(uint32_t blocks, aclrtStream stream, const IdxT* indptr,
                            const IdxT* indices, const IdxT* data, const IdxT* rows,
                            const IdxT* outIndptr, IdxT* outIndices, IdxT* outData,
                            uint32_t count, uint32_t numRows, uint32_t hasData)
{
    if constexpr (std::is_same<IdxT, int32_t>::value) {
        csr_slice_rows_copy_int32<<<blocks, nullptr, stream>>>(
            ConstBytes(indptr), ConstBytes(indices), ConstBytes(data), ConstBytes(rows),
            ConstBytes(outIndptr), Bytes(outIndices), Bytes(outData), count, numRows, hasData);
    } else {
        csr_slice_rows_copy_int64<<<blocks, nullptr, stream>>>(
            ConstBytes(indptr), ConstBytes(indices), ConstBytes(data), ConstBytes(rows),
            ConstBytes(outIndptr), Bytes(outIndices), Bytes(outData), count, numRows, hasData);
    }
}

template void LaunchCsrSliceRowsRange<int32_t>(uint32_t, aclrtStream, const int32_t*, int32_t*,
                                               uint32_t, uint32_t);
template void LaunchCsrSliceRowsRange<int64_t>(uint32_t, aclrtStream, const int64_t*, int64_t*,
                                               uint32_t, uint32_t);
template void LaunchCsrSliceRowsPrefix<int32_t>(uint32_t, aclrtStream, const int32_t*,
                                                const int32_t*, int32_t*, int64_t*, uint32_t,
                                                uint32_t);
template void LaunchCsrSliceRowsPrefix<int64_t>(uint32_t, aclrtStream, const int64_t*,
                                                const int64_t*, int64_t*, int64_t*, uint32_t,
                                                uint32_t);
template void LaunchCsrSliceRowsCopy<int32_t>(uint32_t, aclrtStream, const int32_t*,
                                              const int32_t*, const int32_t*, const int32_t*,
                                              const int32_t*, int32_t*, int32_t*, uint32_t,
                                              uint32_t, uint32_t);
template void LaunchCsrSliceRowsCopy<int64_t>(uint32_t, aclrtStream, const int64_t*,
                                              const int64_t*, const int64_t*, const int64_t*,
                                              const int64_t*, int64_t*, int64_t*, uint32_t,
                                              uint32_t, uint32_t);

}  // namespace opsgnn

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "csr_get_data/op_kernel/arch22/csr_get_data_kernel.h"
#include "csr_get_data/op_kernel/common/csr_get_data_launch.h"

#include <type_traits>

#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 220
#error "arch22/csr_get_data.cpp must be compiled for dav-2201 (A2/A3)"
#endif

OPSGNN_DEFINE_CSR_GET_DATA_KERNEL(int32_t, uint8_t, csr_get_data_int32_u8)
OPSGNN_DEFINE_CSR_GET_DATA_KERNEL(int32_t, uint16_t, csr_get_data_int32_u16)
OPSGNN_DEFINE_CSR_GET_DATA_KERNEL(int32_t, uint32_t, csr_get_data_int32_u32)
OPSGNN_DEFINE_CSR_GET_DATA_KERNEL(int32_t, uint64_t, csr_get_data_int32_u64)
OPSGNN_DEFINE_CSR_GET_DATA_KERNEL(int64_t, uint8_t, csr_get_data_int64_u8)
OPSGNN_DEFINE_CSR_GET_DATA_KERNEL(int64_t, uint16_t, csr_get_data_int64_u16)
OPSGNN_DEFINE_CSR_GET_DATA_KERNEL(int64_t, uint32_t, csr_get_data_int64_u32)
OPSGNN_DEFINE_CSR_GET_DATA_KERNEL(int64_t, uint64_t, csr_get_data_int64_u64)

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

template <typename IdxT, typename ValT>
void LaunchOne(uint32_t blocks, aclrtStream stream, const IdxT* indptr, const IdxT* indices,
               const IdxT* rows, const IdxT* cols, const void* data, void* out,
               uint32_t numRows, uint32_t nnz, uint32_t numQueries, uint32_t rowLen,
               uint32_t colLen, uint32_t rowStride, uint32_t colStride, uint64_t fillBits,
               uint32_t hasData)
{
    GM_ADDR indptrArg = ConstBytes(indptr);
    GM_ADDR indicesArg = ConstBytes(indices);
    GM_ADDR rowsArg = ConstBytes(rows);
    GM_ADDR colsArg = ConstBytes(cols);
    GM_ADDR dataArg = ConstBytes(static_cast<const ValT*>(data));
    GM_ADDR outArg = Bytes(static_cast<ValT*>(out));
    if constexpr (std::is_same<IdxT, int32_t>::value) {
        if constexpr (sizeof(ValT) == 1) {
            csr_get_data_int32_u8<<<blocks, nullptr, stream>>>(
                indptrArg, indicesArg, rowsArg, colsArg, dataArg, outArg, numRows, nnz,
                numQueries, rowLen, colLen, rowStride, colStride, fillBits, hasData);
        } else if constexpr (sizeof(ValT) == 2) {
            csr_get_data_int32_u16<<<blocks, nullptr, stream>>>(
                indptrArg, indicesArg, rowsArg, colsArg, dataArg, outArg, numRows, nnz,
                numQueries, rowLen, colLen, rowStride, colStride, fillBits, hasData);
        } else if constexpr (sizeof(ValT) == 4) {
            csr_get_data_int32_u32<<<blocks, nullptr, stream>>>(
                indptrArg, indicesArg, rowsArg, colsArg, dataArg, outArg, numRows, nnz,
                numQueries, rowLen, colLen, rowStride, colStride, fillBits, hasData);
        } else {
            csr_get_data_int32_u64<<<blocks, nullptr, stream>>>(
                indptrArg, indicesArg, rowsArg, colsArg, dataArg, outArg, numRows, nnz,
                numQueries, rowLen, colLen, rowStride, colStride, fillBits, hasData);
        }
    } else {
        if constexpr (sizeof(ValT) == 1) {
            csr_get_data_int64_u8<<<blocks, nullptr, stream>>>(
                indptrArg, indicesArg, rowsArg, colsArg, dataArg, outArg, numRows, nnz,
                numQueries, rowLen, colLen, rowStride, colStride, fillBits, hasData);
        } else if constexpr (sizeof(ValT) == 2) {
            csr_get_data_int64_u16<<<blocks, nullptr, stream>>>(
                indptrArg, indicesArg, rowsArg, colsArg, dataArg, outArg, numRows, nnz,
                numQueries, rowLen, colLen, rowStride, colStride, fillBits, hasData);
        } else if constexpr (sizeof(ValT) == 4) {
            csr_get_data_int64_u32<<<blocks, nullptr, stream>>>(
                indptrArg, indicesArg, rowsArg, colsArg, dataArg, outArg, numRows, nnz,
                numQueries, rowLen, colLen, rowStride, colStride, fillBits, hasData);
        } else {
            csr_get_data_int64_u64<<<blocks, nullptr, stream>>>(
                indptrArg, indicesArg, rowsArg, colsArg, dataArg, outArg, numRows, nnz,
                numQueries, rowLen, colLen, rowStride, colStride, fillBits, hasData);
        }
    }
}

}  // namespace

template <typename IdxT, typename ValT>
void LaunchCsrGetData(uint32_t blocks, aclrtStream stream, const IdxT* indptr,
                      const IdxT* indices, const IdxT* rows, const IdxT* cols,
                      const void* data, void* out, uint32_t numRows, uint32_t nnz,
                      uint32_t numQueries, uint32_t rowLen, uint32_t colLen,
                      uint32_t rowStride, uint32_t colStride, uint64_t fillBits,
                      uint32_t hasData)
{
    LaunchOne<IdxT, ValT>(blocks, stream, indptr, indices, rows, cols, data, out, numRows,
                          nnz, numQueries, rowLen, colLen, rowStride, colStride, fillBits,
                          hasData);
}

OPSGNN_CSR_GET_DATA_INSTANTIATE_ALL();

}  // namespace opsgnn

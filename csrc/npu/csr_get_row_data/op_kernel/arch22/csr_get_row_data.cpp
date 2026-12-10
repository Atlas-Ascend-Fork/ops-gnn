/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "csr_get_row_data/op_kernel/arch22/csr_get_row_data_kernel.h"
#include "csr_get_row_data/op_kernel/common/csr_get_row_data_launch.h"

#include <type_traits>

#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 220
#error "arch22/csr_get_row_data.cpp must be compiled for dav-2201 (A2/A3)"
#endif

OPSGNN_DEFINE_CSR_GET_ROW_DATA_COUNT_KERNEL(int32_t, csr_get_row_data_count_int32)
OPSGNN_DEFINE_CSR_GET_ROW_DATA_COUNT_KERNEL(int64_t, csr_get_row_data_count_int64)
OPSGNN_DEFINE_CSR_GET_ROW_DATA_BASES_KERNEL(csr_get_row_data_bases)
OPSGNN_DEFINE_CSR_GET_ROW_DATA_COPY_KERNEL(int32_t, uint8_t, csr_get_row_data_copy_int32_u8)
OPSGNN_DEFINE_CSR_GET_ROW_DATA_COPY_KERNEL(int32_t, uint16_t, csr_get_row_data_copy_int32_u16)
OPSGNN_DEFINE_CSR_GET_ROW_DATA_COPY_KERNEL(int32_t, uint32_t, csr_get_row_data_copy_int32_u32)
OPSGNN_DEFINE_CSR_GET_ROW_DATA_COPY_KERNEL(int32_t, uint64_t, csr_get_row_data_copy_int32_u64)
OPSGNN_DEFINE_CSR_GET_ROW_DATA_COPY_KERNEL(int64_t, uint8_t, csr_get_row_data_copy_int64_u8)
OPSGNN_DEFINE_CSR_GET_ROW_DATA_COPY_KERNEL(int64_t, uint16_t, csr_get_row_data_copy_int64_u16)
OPSGNN_DEFINE_CSR_GET_ROW_DATA_COPY_KERNEL(int64_t, uint32_t, csr_get_row_data_copy_int64_u32)
OPSGNN_DEFINE_CSR_GET_ROW_DATA_COPY_KERNEL(int64_t, uint64_t, csr_get_row_data_copy_int64_u64)

namespace opsgnn {
namespace {

// Kernel entries take the raw global-memory address type, so every pointer of
// this translation unit leaves through these two casts.
template <typename PtrT>
inline GM_ADDR Bytes(PtrT* pointer)
{
    return reinterpret_cast<uint8_t*>(pointer);
}

template <typename PtrT>
inline GM_ADDR ConstBytes(const PtrT* pointer)
{
    return reinterpret_cast<uint8_t*>(const_cast<PtrT*>(pointer));
}

// One kernel entry per index type, so neither pass tests the dtype at run time.
template <typename IdxT>
void LaunchCount(uint32_t blocks, aclrtStream stream, const IdxT* indptr, const IdxT* rows,
                 int64_t* lengths, int64_t* laneSums, uint32_t count, uint32_t numRows)
{
    GM_ADDR indptrArg = ConstBytes(indptr);
    GM_ADDR rowsArg = ConstBytes(rows);
    GM_ADDR lengthsArg = Bytes(lengths);
    GM_ADDR sumsArg = Bytes(laneSums);
    if constexpr (std::is_same<IdxT, int32_t>::value) {
        csr_get_row_data_count_int32<<<blocks, nullptr, stream>>>(
            indptrArg, rowsArg, lengthsArg, sumsArg, count, numRows);
    } else {
        csr_get_row_data_count_int64<<<blocks, nullptr, stream>>>(
            indptrArg, rowsArg, lengthsArg, sumsArg, count, numRows);
    }
}

template <typename IdxT, typename ValT>
void LaunchCopy(uint32_t blocks, aclrtStream stream, const IdxT* indptr, const IdxT* rows,
                const int64_t* lengths, const int64_t* laneBases, const void* data, void* out,
                uint32_t count, uint32_t numRows, uint32_t hasData, uint32_t outElems)
{
    GM_ADDR indptrArg = ConstBytes(indptr);
    GM_ADDR rowsArg = ConstBytes(rows);
    GM_ADDR lengthsArg = ConstBytes(lengths);
    GM_ADDR basesArg = ConstBytes(laneBases);
    GM_ADDR dataArg = ConstBytes(static_cast<const ValT*>(data));
    GM_ADDR outArg = Bytes(static_cast<ValT*>(out));
    if constexpr (std::is_same<IdxT, int32_t>::value) {
        if constexpr (sizeof(ValT) == 1) {
            csr_get_row_data_copy_int32_u8<<<blocks, nullptr, stream>>>(
                indptrArg, dataArg, rowsArg, lengthsArg, basesArg, outArg, count, numRows,
                hasData, outElems);
        } else if constexpr (sizeof(ValT) == 2) {
            csr_get_row_data_copy_int32_u16<<<blocks, nullptr, stream>>>(
                indptrArg, dataArg, rowsArg, lengthsArg, basesArg, outArg, count, numRows,
                hasData, outElems);
        } else if constexpr (sizeof(ValT) == 4) {
            csr_get_row_data_copy_int32_u32<<<blocks, nullptr, stream>>>(
                indptrArg, dataArg, rowsArg, lengthsArg, basesArg, outArg, count, numRows,
                hasData, outElems);
        } else {
            csr_get_row_data_copy_int32_u64<<<blocks, nullptr, stream>>>(
                indptrArg, dataArg, rowsArg, lengthsArg, basesArg, outArg, count, numRows,
                hasData, outElems);
        }
    } else {
        if constexpr (sizeof(ValT) == 1) {
            csr_get_row_data_copy_int64_u8<<<blocks, nullptr, stream>>>(
                indptrArg, dataArg, rowsArg, lengthsArg, basesArg, outArg, count, numRows,
                hasData, outElems);
        } else if constexpr (sizeof(ValT) == 2) {
            csr_get_row_data_copy_int64_u16<<<blocks, nullptr, stream>>>(
                indptrArg, dataArg, rowsArg, lengthsArg, basesArg, outArg, count, numRows,
                hasData, outElems);
        } else if constexpr (sizeof(ValT) == 4) {
            csr_get_row_data_copy_int64_u32<<<blocks, nullptr, stream>>>(
                indptrArg, dataArg, rowsArg, lengthsArg, basesArg, outArg, count, numRows,
                hasData, outElems);
        } else {
            csr_get_row_data_copy_int64_u64<<<blocks, nullptr, stream>>>(
                indptrArg, dataArg, rowsArg, lengthsArg, basesArg, outArg, count, numRows,
                hasData, outElems);
        }
    }
}

}  // namespace

template <typename IdxT>
void LaunchCsrGetRowDataCount(uint32_t blocks, aclrtStream stream, const IdxT* indptr,
                              const IdxT* rows, int64_t* lengths, int64_t* laneSums,
                              uint32_t count, uint32_t numRows)
{
    LaunchCount<IdxT>(blocks, stream, indptr, rows, lengths, laneSums, count, numRows);
}

void LaunchCsrGetRowDataBases(uint32_t blocks, aclrtStream stream, const int64_t* laneSums,
                              int64_t* laneBases, int64_t* total, uint32_t lanes)
{
    GM_ADDR sumsArg = ConstBytes(laneSums);
    GM_ADDR basesArg = Bytes(laneBases);
    GM_ADDR totalArg = Bytes(total);
    csr_get_row_data_bases<<<blocks, nullptr, stream>>>(sumsArg, basesArg, totalArg, lanes);
}

template <typename IdxT, typename ValT>
void LaunchCsrGetRowDataCopy(uint32_t blocks, aclrtStream stream, const IdxT* indptr,
                             const IdxT* rows, const int64_t* lengths,
                             const int64_t* laneBases, const void* data, void* out,
                             uint32_t count, uint32_t numRows, uint32_t hasData,
                             uint32_t outElems)
{
    LaunchCopy<IdxT, ValT>(blocks, stream, indptr, rows, lengths, laneBases, data, out, count,
                           numRows, hasData, outElems);
}

OPSGNN_CSR_GET_ROW_DATA_INSTANTIATE_ALL();

}  // namespace opsgnn

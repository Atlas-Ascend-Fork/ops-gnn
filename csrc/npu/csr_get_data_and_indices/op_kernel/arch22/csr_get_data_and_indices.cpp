/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "csr_get_data_and_indices/op_kernel/arch22/csr_get_data_and_indices_kernel.h"
#include "csr_get_data_and_indices/op_kernel/common/csr_get_data_and_indices_launch.h"

#include <type_traits>

#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 220
#error "arch22/csr_get_data_and_indices.cpp must be compiled for dav-2201 (A2/A3)"
#endif

OPSGNN_DEFINE_CSR_GET_DATA_AND_INDICES_COUNT_KERNEL(int32_t, csr_get_data_and_indices_count_int32)
OPSGNN_DEFINE_CSR_GET_DATA_AND_INDICES_COUNT_KERNEL(int64_t, csr_get_data_and_indices_count_int64)
OPSGNN_DEFINE_CSR_GET_DATA_AND_INDICES_BASES_KERNEL(csr_get_data_and_indices_bases)
OPSGNN_DEFINE_CSR_GET_DATA_AND_INDICES_COPY_KERNEL(int32_t, uint8_t,
                                                   csr_get_data_and_indices_copy_int32_u8)
OPSGNN_DEFINE_CSR_GET_DATA_AND_INDICES_COPY_KERNEL(int32_t, uint16_t,
                                                   csr_get_data_and_indices_copy_int32_u16)
OPSGNN_DEFINE_CSR_GET_DATA_AND_INDICES_COPY_KERNEL(int32_t, uint32_t,
                                                   csr_get_data_and_indices_copy_int32_u32)
OPSGNN_DEFINE_CSR_GET_DATA_AND_INDICES_COPY_KERNEL(int32_t, uint64_t,
                                                   csr_get_data_and_indices_copy_int32_u64)
OPSGNN_DEFINE_CSR_GET_DATA_AND_INDICES_COPY_KERNEL(int64_t, uint8_t,
                                                   csr_get_data_and_indices_copy_int64_u8)
OPSGNN_DEFINE_CSR_GET_DATA_AND_INDICES_COPY_KERNEL(int64_t, uint16_t,
                                                   csr_get_data_and_indices_copy_int64_u16)
OPSGNN_DEFINE_CSR_GET_DATA_AND_INDICES_COPY_KERNEL(int64_t, uint32_t,
                                                   csr_get_data_and_indices_copy_int64_u32)
OPSGNN_DEFINE_CSR_GET_DATA_AND_INDICES_COPY_KERNEL(int64_t, uint64_t,
                                                   csr_get_data_and_indices_copy_int64_u64)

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

// One kernel entry per index type, so no pass tests the dtype at run time.
template <typename IdxT>
void LaunchCount(uint32_t blocks, aclrtStream stream, const IdxT* indptr, const IdxT* indices,
                 const IdxT* rows, const IdxT* cols, int64_t* lengths, int64_t* laneSums,
                 uint32_t count, uint32_t numRows, uint32_t rowStride, uint32_t colStride)
{
    GM_ADDR indptrArg = ConstBytes(indptr);
    GM_ADDR indicesArg = ConstBytes(indices);
    GM_ADDR rowsArg = ConstBytes(rows);
    GM_ADDR colsArg = ConstBytes(cols);
    GM_ADDR lengthsArg = Bytes(lengths);
    GM_ADDR sumsArg = Bytes(laneSums);
    if constexpr (std::is_same<IdxT, int32_t>::value) {
        csr_get_data_and_indices_count_int32<<<blocks, nullptr, stream>>>(
            indptrArg, indicesArg, rowsArg, colsArg, lengthsArg, sumsArg, count, numRows,
            rowStride, colStride);
    } else {
        csr_get_data_and_indices_count_int64<<<blocks, nullptr, stream>>>(
            indptrArg, indicesArg, rowsArg, colsArg, lengthsArg, sumsArg, count, numRows,
            rowStride, colStride);
    }
}

template <typename IdxT, typename ValT>
void LaunchCopy(uint32_t blocks, aclrtStream stream, const IdxT* indptr, const IdxT* indices,
                const IdxT* rows, const IdxT* cols, const int64_t* lengths,
                const int64_t* laneBases, const void* data, void* outEdge, void* outData,
                uint32_t count, uint32_t numRows, uint32_t rowStride, uint32_t colStride,
                uint32_t hasData, uint32_t outElems)
{
    GM_ADDR indptrArg = ConstBytes(indptr);
    GM_ADDR indicesArg = ConstBytes(indices);
    GM_ADDR rowsArg = ConstBytes(rows);
    GM_ADDR colsArg = ConstBytes(cols);
    GM_ADDR lengthsArg = ConstBytes(lengths);
    GM_ADDR basesArg = ConstBytes(laneBases);
    GM_ADDR dataArg = ConstBytes(static_cast<const ValT*>(data));
    GM_ADDR edgeArg = Bytes(static_cast<IdxT*>(outEdge));
    GM_ADDR valueArg = Bytes(static_cast<ValT*>(outData));
    if constexpr (std::is_same<IdxT, int32_t>::value) {
        if constexpr (sizeof(ValT) == 1) {
            csr_get_data_and_indices_copy_int32_u8<<<blocks, nullptr, stream>>>(
                indptrArg, indicesArg, rowsArg, colsArg, lengthsArg, basesArg, dataArg, edgeArg,
                valueArg, count, numRows, rowStride, colStride, hasData, outElems);
        } else if constexpr (sizeof(ValT) == 2) {
            csr_get_data_and_indices_copy_int32_u16<<<blocks, nullptr, stream>>>(
                indptrArg, indicesArg, rowsArg, colsArg, lengthsArg, basesArg, dataArg, edgeArg,
                valueArg, count, numRows, rowStride, colStride, hasData, outElems);
        } else if constexpr (sizeof(ValT) == 4) {
            csr_get_data_and_indices_copy_int32_u32<<<blocks, nullptr, stream>>>(
                indptrArg, indicesArg, rowsArg, colsArg, lengthsArg, basesArg, dataArg, edgeArg,
                valueArg, count, numRows, rowStride, colStride, hasData, outElems);
        } else {
            csr_get_data_and_indices_copy_int32_u64<<<blocks, nullptr, stream>>>(
                indptrArg, indicesArg, rowsArg, colsArg, lengthsArg, basesArg, dataArg, edgeArg,
                valueArg, count, numRows, rowStride, colStride, hasData, outElems);
        }
    } else {
        if constexpr (sizeof(ValT) == 1) {
            csr_get_data_and_indices_copy_int64_u8<<<blocks, nullptr, stream>>>(
                indptrArg, indicesArg, rowsArg, colsArg, lengthsArg, basesArg, dataArg, edgeArg,
                valueArg, count, numRows, rowStride, colStride, hasData, outElems);
        } else if constexpr (sizeof(ValT) == 2) {
            csr_get_data_and_indices_copy_int64_u16<<<blocks, nullptr, stream>>>(
                indptrArg, indicesArg, rowsArg, colsArg, lengthsArg, basesArg, dataArg, edgeArg,
                valueArg, count, numRows, rowStride, colStride, hasData, outElems);
        } else if constexpr (sizeof(ValT) == 4) {
            csr_get_data_and_indices_copy_int64_u32<<<blocks, nullptr, stream>>>(
                indptrArg, indicesArg, rowsArg, colsArg, lengthsArg, basesArg, dataArg, edgeArg,
                valueArg, count, numRows, rowStride, colStride, hasData, outElems);
        } else {
            csr_get_data_and_indices_copy_int64_u64<<<blocks, nullptr, stream>>>(
                indptrArg, indicesArg, rowsArg, colsArg, lengthsArg, basesArg, dataArg, edgeArg,
                valueArg, count, numRows, rowStride, colStride, hasData, outElems);
        }
    }
}

}  // namespace

template <typename IdxT>
void LaunchCsrGetDataAndIndicesCount(uint32_t blocks, aclrtStream stream, const IdxT* indptr,
                                     const IdxT* indices, const IdxT* rows, const IdxT* cols,
                                     int64_t* lengths, int64_t* laneSums, uint32_t count,
                                     uint32_t numRows, uint32_t rowStride, uint32_t colStride)
{
    LaunchCount<IdxT>(blocks, stream, indptr, indices, rows, cols, lengths, laneSums, count,
                      numRows, rowStride, colStride);
}

void LaunchCsrGetDataAndIndicesBases(uint32_t blocks, aclrtStream stream,
                                     const int64_t* laneSums, int64_t* laneBases,
                                     int64_t* total, uint32_t lanes)
{
    GM_ADDR sumsArg = ConstBytes(laneSums);
    GM_ADDR basesArg = Bytes(laneBases);
    GM_ADDR totalArg = Bytes(total);
    csr_get_data_and_indices_bases<<<blocks, nullptr, stream>>>(sumsArg, basesArg, totalArg, lanes);
}

template <typename IdxT, typename ValT>
void LaunchCsrGetDataAndIndicesCopy(uint32_t blocks, aclrtStream stream, const IdxT* indptr,
                                    const IdxT* indices, const IdxT* rows, const IdxT* cols,
                                    const int64_t* lengths, const int64_t* laneBases,
                                    const void* data, void* outEdge, void* outData,
                                    uint32_t count, uint32_t numRows, uint32_t rowStride,
                                    uint32_t colStride, uint32_t hasData, uint32_t outElems)
{
    LaunchCopy<IdxT, ValT>(blocks, stream, indptr, indices, rows, cols, lengths, laneBases, data,
                           outEdge, outData, count, numRows, rowStride, colStride, hasData,
                           outElems);
}

OPSGNN_CSR_GET_DATA_AND_INDICES_INSTANTIATE_ALL();

}  // namespace opsgnn

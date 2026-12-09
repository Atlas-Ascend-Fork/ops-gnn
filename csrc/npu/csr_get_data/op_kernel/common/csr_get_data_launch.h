/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_GNN_CSR_GET_DATA_LAUNCH_H
#define OPS_GNN_CSR_GET_DATA_LAUNCH_H

#include <acl/acl.h>
#include <cstdint>

namespace opsgnn {

// Resolve one (row, col) query per output element on the current NPU stream.
//
// `indptr` holds numRows + 1 boundaries and `indices` the stored columns.
// `rows` / `cols` hold the queries; rowStride or colStride is 0 when the
// matching side is broadcast from its single element. For every query the
// kernel scans [indptr[row], indptr[row + 1]) and keeps the first entry whose
// column equals cols[j]. A row outside [0, numRows) is treated as a miss.
//
// `data` is the per-entry value array and is null when hasData is 0; in that
// case each hit returns its global edge id. `fillBits` carries the bit pattern
// of the miss value in the output element type. `out` receives numQueries
// elements of that type. IdxT is the 32/64-bit CSR index type; ValT is the raw
// element type of `data` / `out` (1, 2, 4 or 8 bytes).
template <typename IdxT, typename ValT>
void LaunchCsrGetData(uint32_t blocks, aclrtStream stream, const IdxT* indptr,
                      const IdxT* indices, const IdxT* rows, const IdxT* cols,
                      const void* data, void* out, uint32_t numRows, uint32_t nnz,
                      uint32_t numQueries, uint32_t rowLen, uint32_t colLen,
                      uint32_t rowStride, uint32_t colStride, uint64_t fillBits,
                      uint32_t hasData);

// One explicit instantiation of the launch entry. arch22 and arch35 define the
// template body in their own translation unit and share the type list through
// the aggregate macro below, so the 8 specialisations are written once.
#define OPSGNN_CSR_GET_DATA_INSTANTIATE(indexType, valueType)                                    \
    template void LaunchCsrGetData<indexType, valueType>(                                        \
        uint32_t, aclrtStream, const indexType*, const indexType*, const indexType*,             \
        const indexType*, const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t,            \
        uint32_t, uint32_t, uint32_t, uint64_t, uint32_t)

#define OPSGNN_CSR_GET_DATA_INSTANTIATE_ALL()                                                    \
    OPSGNN_CSR_GET_DATA_INSTANTIATE(int32_t, uint8_t);                                           \
    OPSGNN_CSR_GET_DATA_INSTANTIATE(int32_t, uint16_t);                                          \
    OPSGNN_CSR_GET_DATA_INSTANTIATE(int32_t, uint32_t);                                          \
    OPSGNN_CSR_GET_DATA_INSTANTIATE(int32_t, uint64_t);                                          \
    OPSGNN_CSR_GET_DATA_INSTANTIATE(int64_t, uint8_t);                                           \
    OPSGNN_CSR_GET_DATA_INSTANTIATE(int64_t, uint16_t);                                          \
    OPSGNN_CSR_GET_DATA_INSTANTIATE(int64_t, uint32_t);                                          \
    OPSGNN_CSR_GET_DATA_INSTANTIATE(int64_t, uint64_t)

}  // namespace opsgnn

#endif  // OPS_GNN_CSR_GET_DATA_LAUNCH_H

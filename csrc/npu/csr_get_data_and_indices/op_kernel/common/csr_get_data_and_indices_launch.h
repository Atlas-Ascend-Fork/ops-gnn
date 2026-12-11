/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_GNN_CSR_GET_DATA_AND_INDICES_LAUNCH_H
#define OPS_GNN_CSR_GET_DATA_AND_INDICES_LAUNCH_H

#include <acl/acl.h>
#include <cstdint>

namespace opsgnn {

// SIMT lanes per AIV on the arch35 build. One vector-function call runs a full
// AIV thread group of 256 threads and every thread owns a lane, so the host uses
// the full group width; it needs the exact lane count of a launch because every
// pass publishes one 64-bit sum per lane. arch22 publishes one slot per AIV
// instead and does not use this constant.
constexpr uint32_t CSR_GET_DATA_AND_INDICES_SIMT_THREADS = 256;

// Stage 1: number of matching entries of every query plus this lane's sum.
//
// `lengths` receives two halves: the match count of query i in [0, count) and
// the match count of the earlier queries of the same lane in [count, 2 * count),
// which is the local output offset of the query. `laneSums` receives one total
// per lane. A query whose row is outside [0, numRows) matches nothing. `rows`
// and `cols` are indexed with `rowStride` / `colStride`, which are 0 when that
// side is broadcast.
template <typename IdxT>
void LaunchCsrGetDataAndIndicesCount(uint32_t blocks, aclrtStream stream, const IdxT* indptr,
                                     const IdxT* indices, const IdxT* rows, const IdxT* cols,
                                     int64_t* lengths, int64_t* laneSums, uint32_t count,
                                     uint32_t numRows, uint32_t rowStride, uint32_t colStride);

// Stage 2: exclusive scan of the per-lane sums into the lane bases and the exact
// total. Runs on one lane so the scan stays ordered.
void LaunchCsrGetDataAndIndicesBases(uint32_t blocks, aclrtStream stream,
                                     const int64_t* laneSums, int64_t* laneBases,
                                     int64_t* total, uint32_t lanes);

// Stage 3: materialize the matches. IdxT is the 32/64-bit CSR index type, ValT
// the raw element type of `data` / the value output (1, 2, 4 or 8 bytes); `data`
// is null when hasData is 0 and the value output then repeats the edge id.
// `outElems` is the element count the host read back from stage 2.
template <typename IdxT, typename ValT>
void LaunchCsrGetDataAndIndicesCopy(uint32_t blocks, aclrtStream stream, const IdxT* indptr,
                                    const IdxT* indices, const IdxT* rows, const IdxT* cols,
                                    const int64_t* lengths, const int64_t* laneBases,
                                    const void* data, void* outEdge, void* outData,
                                    uint32_t count, uint32_t numRows, uint32_t rowStride,
                                    uint32_t colStride, uint32_t hasData, uint32_t outElems);

// One explicit instantiation of the launch entries. arch22 and arch35 define the
// template bodies in their own translation unit and share the type list through
// the aggregate macro below, so the 14 specialisations are written once.
#define OPSGNN_CSR_GET_DATA_AND_INDICES_INSTANTIATE_COUNT(indexType)                              \
    template void LaunchCsrGetDataAndIndicesCount<indexType>(                                     \
        uint32_t, aclrtStream, const indexType*, const indexType*, const indexType*,               \
        const indexType*, int64_t*, int64_t*, uint32_t, uint32_t, uint32_t, uint32_t)

#define OPSGNN_CSR_GET_DATA_AND_INDICES_INSTANTIATE_COPY(indexType, valueType)                    \
    template void LaunchCsrGetDataAndIndicesCopy<indexType, valueType>(                           \
        uint32_t, aclrtStream, const indexType*, const indexType*, const indexType*,               \
        const indexType*, const int64_t*, const int64_t*, const void*, void*, void*, uint32_t,     \
        uint32_t, uint32_t, uint32_t, uint32_t, uint32_t)

#define OPSGNN_CSR_GET_DATA_AND_INDICES_INSTANTIATE_ALL()                                         \
    OPSGNN_CSR_GET_DATA_AND_INDICES_INSTANTIATE_COUNT(int32_t);                                   \
    OPSGNN_CSR_GET_DATA_AND_INDICES_INSTANTIATE_COUNT(int64_t);                                   \
    OPSGNN_CSR_GET_DATA_AND_INDICES_INSTANTIATE_COPY(int32_t, uint8_t);                           \
    OPSGNN_CSR_GET_DATA_AND_INDICES_INSTANTIATE_COPY(int32_t, uint16_t);                          \
    OPSGNN_CSR_GET_DATA_AND_INDICES_INSTANTIATE_COPY(int32_t, uint32_t);                          \
    OPSGNN_CSR_GET_DATA_AND_INDICES_INSTANTIATE_COPY(int32_t, uint64_t);                          \
    OPSGNN_CSR_GET_DATA_AND_INDICES_INSTANTIATE_COPY(int64_t, uint8_t);                           \
    OPSGNN_CSR_GET_DATA_AND_INDICES_INSTANTIATE_COPY(int64_t, uint16_t);                          \
    OPSGNN_CSR_GET_DATA_AND_INDICES_INSTANTIATE_COPY(int64_t, uint32_t);                          \
    OPSGNN_CSR_GET_DATA_AND_INDICES_INSTANTIATE_COPY(int64_t, uint64_t)

}  // namespace opsgnn

#endif  // OPS_GNN_CSR_GET_DATA_AND_INDICES_LAUNCH_H

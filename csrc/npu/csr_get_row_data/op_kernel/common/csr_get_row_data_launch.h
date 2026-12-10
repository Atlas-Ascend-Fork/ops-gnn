/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_GNN_CSR_GET_ROW_DATA_LAUNCH_H
#define OPS_GNN_CSR_GET_ROW_DATA_LAUNCH_H

#include <acl/acl.h>
#include <cstdint>

namespace opsgnn {

// SIMT lanes per AIV on the arch35 build. The row lengths are handed from the
// per-lane pass to the host-sized copy pass through one 64-bit slot per lane, so
// the host needs the exact lane count of a launch. arch22 publishes one slot per
// AIV instead and does not use this constant.
//
// A lane is one SIMT thread, and the copy pass stripes the output over the lanes,
// so the value trades copy parallelism against the width of the lane scan in
// stage 2: the scan is one thread walking `lanes` slots, while the copy is a
// memory-bound sweep that stops scaling long before the wider grids.
constexpr uint32_t CSR_GET_ROW_DATA_SIMT_THREADS = 64;

// Stage 1: entry count of every requested row and the sum of each lane.
//
// `rows` holds `count` row ids; a length is 0 for an id outside [0, numRows).
// `lengths` receives `count` entries and `laneSums` one entry per lane, where a
// lane is an AIV on arch22 and a SIMT thread on arch35. The lanes tile
// [0, count) in order, so the sums can be scanned into output bases.
template <typename IdxT>
void LaunchCsrGetRowDataCount(uint32_t blocks, aclrtStream stream, const IdxT* indptr,
                              const IdxT* rows, int64_t* lengths, int64_t* laneSums,
                              uint32_t count, uint32_t numRows);

// Stage 2: exclusive scan of the per-lane sums into the lane output bases and the
// exact number of output elements. Runs on one lane so the scan stays ordered.
void LaunchCsrGetRowDataBases(uint32_t blocks, aclrtStream stream, const int64_t* laneSums,
                              int64_t* laneBases, int64_t* total, uint32_t lanes);

// Stage 3: copy every row's stored entries into its slice of the concatenated
// output. `lengths` comes from stage 1 and `laneBases` from stage 2. arch22 walks
// its own rows in order from its base; arch35 stripes the pass by output element,
// so `lengths` also carries the per-query local offsets that stage 1 wrote after
// the `count` lengths. `data` is the per-entry value array and is null when
// hasData is 0; in that case each output element is the global edge id. IdxT is
// the 32/64-bit CSR index type, ValT the raw element type of `data` / `out` (1, 2,
// 4 or 8 bytes). `outElems` is the element count of `out`, which the host read
// back from stage 2.
template <typename IdxT, typename ValT>
void LaunchCsrGetRowDataCopy(uint32_t blocks, aclrtStream stream, const IdxT* indptr,
                             const IdxT* rows, const int64_t* lengths,
                             const int64_t* laneBases, const void* data, void* out,
                             uint32_t count, uint32_t numRows, uint32_t hasData,
                             uint32_t outElems);

// One explicit instantiation of the launch entries. arch22 and arch35 define the
// template bodies in their own translation unit and share the type list through
// the aggregate macro below, so the 10 specialisations are written once.
#define OPSGNN_CSR_GET_ROW_DATA_INSTANTIATE_COUNT(indexType)                                     \
    template void LaunchCsrGetRowDataCount<indexType>(                                           \
        uint32_t, aclrtStream, const indexType*, const indexType*, int64_t*, int64_t*, uint32_t,  \
        uint32_t)

#define OPSGNN_CSR_GET_ROW_DATA_INSTANTIATE_COPY(indexType, valueType)                            \
    template void LaunchCsrGetRowDataCopy<indexType, valueType>(                                  \
        uint32_t, aclrtStream, const indexType*, const indexType*, const int64_t*,                \
        const int64_t*, const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t)

#define OPSGNN_CSR_GET_ROW_DATA_INSTANTIATE_ALL()                                                 \
    OPSGNN_CSR_GET_ROW_DATA_INSTANTIATE_COUNT(int32_t);                                           \
    OPSGNN_CSR_GET_ROW_DATA_INSTANTIATE_COUNT(int64_t);                                           \
    OPSGNN_CSR_GET_ROW_DATA_INSTANTIATE_COPY(int32_t, uint8_t);                                   \
    OPSGNN_CSR_GET_ROW_DATA_INSTANTIATE_COPY(int32_t, uint16_t);                                  \
    OPSGNN_CSR_GET_ROW_DATA_INSTANTIATE_COPY(int32_t, uint32_t);                                  \
    OPSGNN_CSR_GET_ROW_DATA_INSTANTIATE_COPY(int32_t, uint64_t);                                  \
    OPSGNN_CSR_GET_ROW_DATA_INSTANTIATE_COPY(int64_t, uint8_t);                                   \
    OPSGNN_CSR_GET_ROW_DATA_INSTANTIATE_COPY(int64_t, uint16_t);                                  \
    OPSGNN_CSR_GET_ROW_DATA_INSTANTIATE_COPY(int64_t, uint32_t);                                  \
    OPSGNN_CSR_GET_ROW_DATA_INSTANTIATE_COPY(int64_t, uint64_t)

}  // namespace opsgnn

#endif  // OPS_GNN_CSR_GET_ROW_DATA_LAUNCH_H

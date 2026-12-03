/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Shared contract of the heterogeneous CSR SpMM kernels.
//
// The operator aggregates every relation of a heterogeneous graph in one device
// launch. The relations are concatenated edge-type-major:
//
//   ``indptr``       sum_r(dst_cnt_r + 1) row pointers, relation ``r`` own block
//                    starts at ``rel_ptr[r]`` and holds local offsets in
//                    ``[0, edges_r]``;
//   ``indices``      sum_r edges_r source node ids local to the source node type
//                    ``rel_src_type[r]``;
//   ``rel_ptr``      ``R + 1`` boundaries of the per-relation blocks above;
//   ``dst_ptr``      ``R + 1`` output row boundaries, relation ``r`` writes
//                    ``out[dst_ptr[r]:dst_ptr[r + 1]]``;
//   ``node_ptr``     ``T + 1`` row offsets of the node types inside ``x``;
//   ``rel_src_type`` ``R`` source node type ids.
//
// A relation therefore reads source row ``node_ptr[rel_src_type[r]] +
// indices[e]`` and edge ``rel_ptr[r] + e`` without any per-relation launch.
#pragma once
#include <acl/acl.h>
#include <cstdint>

namespace opsgnn {

constexpr int32_t HETERO_MSG_COPY_LHS = 0;
constexpr int32_t HETERO_MSG_COPY_RHS = 1;
constexpr int32_t HETERO_MSG_ADD = 2;
constexpr int32_t HETERO_MSG_SUB = 3;
constexpr int32_t HETERO_MSG_MUL = 4;
constexpr int32_t HETERO_MSG_DIV = 5;

constexpr int32_t HETERO_REDUCE_SUM = 0;
constexpr int32_t HETERO_REDUCE_MEAN = 1;
constexpr int32_t HETERO_REDUCE_MIN = 2;
constexpr int32_t HETERO_REDUCE_MAX = 3;

// Value written for an output row without edges. Zero is the default for every
// reduction; the infinite identities are only accepted for min/max.
constexpr int32_t HETERO_EMPTY_ZERO = 0;
constexpr int32_t HETERO_EMPTY_NEG_INF = 1;
constexpr int32_t HETERO_EMPTY_POS_INF = 2;

constexpr int32_t HETERO_DTYPE_FP16 = 0;
constexpr int32_t HETERO_DTYPE_FP32 = 1;

constexpr int32_t HETERO_INDEX_INT32 = 0;
constexpr int32_t HETERO_INDEX_INT64 = 1;

// Scalar descriptor of one launch. The arch35 SIMT kernel receives it by value
// as part of the VF argument block, so it must stay within 10 words (nine
// pointers already use 18 of the 28 available words).
struct SpmmCsrHeteroTiling {
    int64_t rows;        // dst_ptr[R], the concatenated output row count
    int64_t features;
    float emptyValue;    // value of a row without edges under min/max
    int32_t message;
    int32_t reduce;
    int32_t relations;   // R
};

static_assert(sizeof(SpmmCsrHeteroTiling) <= 8 * sizeof(int32_t),
              "SpmmCsrHeteroTiling plus nine VF pointers must fit the 28 x 32-bit limit");

// One launch of the segmented aggregation. Both architectures receive the same
// descriptor, so the per-architecture compilation units only translate it into
// their own kernel call.
struct SpmmCsrHeteroProblem {
    const void* indptr;
    const void* indices;
    const void* relPtr;
    const void* dstPtr;
    const void* nodePtr;
    const void* relSrcType;
    const void* lhs;      // node features for copy_lhs and binary messages, else
                          // the edge features of copy_rhs
    const void* rhs;      // edge features of a binary message, null otherwise
    void* out;
    SpmmCsrHeteroTiling tiling;
    int32_t indexType;
    int32_t dtype;
    int32_t ubBytes;
    uint32_t lhsRows;       // rows of the node feature operand
    uint32_t rhsRows;       // rows of the edge feature operand, 0 without one
    uint32_t indicesRows;   // total edges
    uint32_t nodeTypes;
    uint32_t hasNan;
};

// Nothing to compute when there are no output rows or no features.
inline bool SpmmCsrHeteroIsEmpty(const SpmmCsrHeteroProblem& problem, uint32_t blocks)
{
    return blocks == 0 || problem.tiling.rows <= 0 || problem.tiling.features <= 0;
}

// Per-architecture launch; the shared entry point below skips the call when the
// output has no rows or no features.
aclError SpmmCsrHeteroLaunchKernel(uint32_t blocks, void* stream,
                                   const SpmmCsrHeteroProblem& problem);

// Schedule the segmented aggregation on ``stream``. ``lhs`` holds the node
// features for copy_lhs and binary messages and the edge features for copy_rhs;
// ``rhs`` holds the edge features of a binary message and may be null. Every
// index array uses ``indexType`` and every feature array uses ``dtype``. The
// item counts size the global buffers and ``hasNan`` requests the arch22 scalar
// repair pass for a min/max reduction.
inline aclError SpmmCsrHeteroLaunch(uint32_t blocks, void* stream,
                                    const SpmmCsrHeteroProblem& problem)
{
    if (SpmmCsrHeteroIsEmpty(problem, blocks)) {
        return ACL_SUCCESS;
    }
    return SpmmCsrHeteroLaunchKernel(blocks, stream, problem);
}

}  // namespace opsgnn

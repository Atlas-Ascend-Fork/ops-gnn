/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once
#include <acl/acl.h>
#include <cstdint>

// Shared contract of the spadd kernels.
//
// ``spadd`` adds two coalesced COO matrices of the same shape, exactly like the
// PyG/torch_sparse sparse addition: the result is the union of the two sparsity
// patterns, every coordinate that appears in both operands accumulates as
// ``valueA + alpha * valueB``, and a coordinate whose weights cancel to zero is
// kept as a structural zero. The output is coalesced COO in row-major order.
//
// The Host narrows both operand indices to int32, validates that they are
// coalesced, builds their CSR row pointers, counts the unique coordinates of
// every output row, prefix sums those counts and finally merges the two rows of
// each output row into the result.

// Prefix sums run in three passes so that no kernel has to serialise over every
// row: a per-chunk scan, a scan of the chunk totals, then the chunk offsets.
constexpr int32_t SPADD_SCAN_CHUNK = 8192;

// The sticky status flags occupy one 32-byte block. Word 0 records an
// out-of-range coordinate, an unsorted row id or a duplicated column.
constexpr int64_t SPADD_ERROR_WORDS = 8;
constexpr int64_t SPADD_ERROR_FLAG_WORD = 0;

// A chunk total occupies one 32-byte block: eight int32 elements. Neighbouring
// chunks therefore never share a block that two AIVs rewrite concurrently.
constexpr int64_t SPADD_CHUNK_SUM_STRIDE_INT32 = 8;

// The public COO indices are int64; the Host narrows them after checking that
// every dimension fits int32, so the device kernels only see int32.
struct SpaddShape {
    int32_t rows;
    int32_t cols;
    int32_t nnzA;
    int32_t nnzB;
    int32_t dtype;
    float alpha;
};

namespace opsgnn {

// int64 COO ``[2, nnz]`` -> int32 ``row`` and ``col`` blocks, with the range and
// the row-major order validated on the device. Returns the launch status: every
// launch is followed by a last-error read, so a failed launch is reported at its
// own stage instead of surfacing later during a stream synchronisation.
aclError SpaddConvertIndices(const void* indexA, void* rowA32, void* colA32, const void* indexB,
                             void* rowB32, void* colB32, SpaddShape shape, void* status,
                             void* stream);

// CSR row pointers of one coalesced side. The pass also rejects a row whose
// columns are not strictly ascending (duplicate coordinates).
aclError SpaddBuildRowPtr(const void* rows, const void* colInd, void* rowPtr, int32_t side,
                          SpaddShape shape, void* status, void* stream);

// Unique coordinates of every output row, as an int32 count.
aclError SpaddCountRows(const void* rowPtrA, const void* colIndA, const void* rowPtrB,
                        const void* colIndB, void* counts, SpaddShape shape, void* stream);

// Exclusive prefix sum over ``count`` entries, closing boundary included in the
// offsets array (``count + 1`` elements). Stops at the first failed launch of the
// three passes.
aclError SpaddScanInt32(const void* counts, void* offsets, void* chunkSums, void* chunkPrefix,
                        int32_t count, void* stream);

// Merge both operands row by row into the coalesced COO result. ``rowPtrOut`` is
// the exclusive prefix sum of ``counts``; ``total`` is its closing value.
aclError SpaddMergeRows(const void* rowPtrA, const void* colIndA, const void* valA,
                        const void* rowPtrB, const void* colIndB, const void* valB,
                        const void* rowPtrOut, void* indexC, void* valueC, int32_t total,
                        SpaddShape shape, void* stream);

}  // namespace opsgnn

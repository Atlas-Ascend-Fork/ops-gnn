/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Shape descriptor shared by the arch35 coalesce host pipeline and its SIMT
// kernel. The header is plain C++ so both sides include it.
#pragma once
#include <cstdint>

#include "coalesce/op_kernel/common/coalesce_reduce.h"

namespace opsgnn {

// SIMT threads per AIV block. One thread owns one output element.
constexpr int32_t COALESCE_THREADS = 512;

// The Host sorts the PyG integer keys and gathers edge_attr into that order, so
// segment `g` owns the contiguous rows [indptr[g], indptr[g + 1]) of the
// (edges, channels) source and maps to output row `g`.
//
// The descriptor plus the three VF pointers (indptr/src/out) must stay within
// the 28 x 32-bit SIMT parameter limit, so it may use at most 22 words.
struct CoalesceShape {
    int64_t unique;    // number of deduplicated segments (output rows)
    int64_t channels;  // flattened feature width of edge_attr
};

static_assert(sizeof(CoalesceShape) <= 22 * sizeof(int32_t),
              "CoalesceShape plus three VF pointers must fit the 28 x 32-bit limit");

} // namespace opsgnn

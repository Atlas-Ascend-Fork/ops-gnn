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
#include <cstdint>

#include "spadd_common.h"

// Scalar helpers shared by the arch22 and the arch35 spadd kernels.
//
// Both architectures narrow the same two int64 COO operands and walk the same
// sorted column ranges, so those pieces live here instead of being copied into
// each implementation. The 950 SIMT compiler requires its own callee annotation
// for a function reached from a ``__simt_vf__`` kernel while A2/A3 needs only
// ``__aicore__``, so each kernel header selects the annotation by defining
// ``SPADD_SIMT_DEVICE`` before including this file. A host translation unit
// never includes it.

#ifdef SPADD_SIMT_DEVICE
#define SPADD_DEVICE_INLINE __simt_callee__ __aicore__ inline
#else
#define SPADD_DEVICE_INLINE __aicore__ inline
#endif

namespace opsgnn {

// Number of distinct column ids in the union of two sorted int32 ranges.
// ``i``/``j`` are the cursors of the caller's rows and ``sentinel`` must be
// larger than every valid column id, so an exhausted side never wins the
// comparison.
SPADD_DEVICE_INLINE int32_t SpaddUnionCount(__gm__ const int32_t* colA, int32_t i, int32_t iEnd,
                                            __gm__ const int32_t* colB, int32_t j, int32_t jEnd,
                                            int32_t sentinel)
{
    int32_t count = 0;
    while (i < iEnd || j < jEnd) {
        const int32_t aCol = i < iEnd ? colA[i] : sentinel;
        const int32_t bCol = j < jEnd ? colB[j] : sentinel;
        if (aCol < bCol) {
            ++i;
        } else if (bCol < aCol) {
            ++j;
        } else {
            ++i;
            ++j;
        }
        ++count;
    }
    return count;
}

// The buffers and the narrowed inputs of one launch. Both architectures pass the
// kernels the same index parameters, so the casts, the four int32 arrays and the
// empty-input guard are prepared once here.
struct SpaddLaunch {
    const int64_t* baseA;
    const int64_t* baseB;
    int32_t* rowA;
    int32_t* colA;
    int32_t* rowB;
    int32_t* colB;
    bool valid;
};

inline SpaddLaunch SpaddPrepareLaunch(const void* indexA, void* rowA32, void* colA32,
                                      const void* indexB, void* rowB32, void* colB32,
                                      const SpaddShape& shape)
{
    SpaddLaunch launch;
    launch.valid = shape.nnzA != 0 || shape.nnzB != 0;
    launch.baseA = static_cast<const int64_t*>(indexA);
    launch.baseB = static_cast<const int64_t*>(indexB);
    launch.rowA = static_cast<int32_t*>(rowA32);
    launch.colA = static_cast<int32_t*>(colA32);
    launch.rowB = static_cast<int32_t*>(rowB32);
    launch.colB = static_cast<int32_t*>(colB32);
    return launch;
}

}  // namespace opsgnn

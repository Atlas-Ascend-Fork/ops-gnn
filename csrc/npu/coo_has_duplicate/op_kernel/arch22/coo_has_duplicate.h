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

namespace opsgnn {

// Decentralized multi-pass counting-sort duplicate detection (workflow7).
// The host drives Pass A (count/scatter by col) then Pass B (count/scatter by
// row), and a Detect pass produces per-block private flags that the host ORs.
// All kernels run on the same stream (temporally ordered, no cross-block
// barrier - no SyncAll / no block-0 merge).  tiling int64 array:
//   [0]=N [1]=Z [2]=B [3]=subRange(buckets per block sub-range) [4]=dtype(0=i32,1=i64)
// Count writes per-key edge counts (int32, length Z) AND per-block region
// totals (int64, length B); the host exchanges only the tiny block-offset scan
// (totals -> baseOffsets, length B+1) and hands counts + baseOffsets to
// Scatter, which computes its own within-region exclusive starts on-device.
// flags: int32 GM buffer of length B (per-block detect flag).
void CooDupCount(const void* key, void* counts, void* totals, const int64_t* tiling,
                 uint32_t blocks, aclrtStream stream, int64_t dtype);
void CooDupOffset(void* totals, void* baseOffsets, const int64_t* tiling,
                  uint32_t blocks, aclrtStream stream);
void CooDupScatter(const void* key, const void* valB,
                   void* counts, void* baseOffsets, void* outA, void* outB,
                   const int64_t* tiling,
                   uint32_t blocks, aclrtStream stream, int64_t dtype);
void CooDupDetect(const void* rowF, const void* colF, void* flags, const int64_t* tiling,
                  uint32_t blocks, aclrtStream stream, int64_t dtype);

}  // namespace opsgnn
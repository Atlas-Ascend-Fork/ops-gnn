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

#ifndef CSR_ROW_WISE_SAMPLING_BIASED_TILING_H
#define CSR_ROW_WISE_SAMPLING_BIASED_TILING_H

#include <cstdint>

// Tiling layout for the multi-core biased CSR row-wise sampling kernels
// (main sampler + per-row pick-count helper). The device block is the
// header below; per-block row-range and per-row output-start tables travel
// as separate GM parameters (spmm pattern). Field order must match the
// kernels' Init.
constexpr uint32_t kTilingHeaderWordsBiased = 9;

struct CsrRowWiseSamplingBiasedTiling {
  uint32_t num_rows;        // number of seed rows to sample
  uint32_t num_samples;     // fanout (0 when select_all)
  uint32_t replace;         // 1 = with replacement
  uint32_t has_data;        // 1 = CSR data array present
  uint32_t seed;            // base RNG seed for this launch
  uint32_t select_all;      // 1 = num_samples == -1 (pick every edge)
  uint32_t num_total_rows;  // total rows of the CSR matrix (bounds check)
  uint32_t ub_available;    // per-core UB budget in bytes (runtime query)
  uint32_t num_tags;        // T: number of tag buckets (<= kMaxTagCount)
};

// Hardware parameters are queried at runtime and passed through the tiling
// block — never hard-coded. The values below are only fallbacks.
constexpr uint32_t kDefaultVectorCoreCountBiased = 40;  // fallback, 910B
constexpr uint32_t kDefaultUbBytesBiased = 192 * 1024;  // fallback, 910B
constexpr uint32_t kUbReservedBytesBiased = 2 * 1024;   // reserved tail

// Upper bound on the number of tag buckets supported by the kernel. rem[T]
// (uint32) + bias[T] (float) state occupies at most 8KB of UB at T=1024.
constexpr uint32_t kMaxTagCount = 1024;

// RNG constants (xorshift32 with Knuth golden-ratio row hashing), shared
// with the uniform/weighted sampling kernels.
constexpr uint32_t kGoldenRatioHash = 2654435761u;    // 2^32 / phi
constexpr uint32_t kGoldenRatioOffset = 0x9e3779b9u;  // frac(2^32 / phi)
constexpr uint32_t kRngFallbackSeed = 0x12345678u;    // nonzero-state guard

#endif  // CSR_ROW_WISE_SAMPLING_BIASED_TILING_H

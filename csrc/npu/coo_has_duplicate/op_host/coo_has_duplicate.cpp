/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

#include <c10/core/DeviceType.h>
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"

#include "coo_has_duplicate.h"

#ifdef OPSGNN_DAV_2201
#include "coo_has_duplicate/op_kernel/arch22/coo_has_duplicate.h"
#endif

namespace opsgnn {

namespace {

constexpr int64_t kMaxNodeCount = int64_t{1} << 22;  // 4M distinct node ids
// dav-2201 single-wave AIV budget: SyncAll designs deadlock past 40 blocks,
// so every block-count choice stays within this cap.
constexpr int64_t kMaxAivBlocksPerSyncAllWave = 40;
// Default: up to 40 blocks (one AIV wave); larger graphs scale with E.
constexpr int64_t kTargetEdgesPerBlock = 4096;
constexpr int64_t kMaxDefaultBlocks = 40;
// Test-only hook (1..40); invalid values fall back to the default.
constexpr char kBlocksEnv[] = "OPSGNN_COO_HAS_DUP_BLOCKS";

void CheckNpuTensor(const torch::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.defined(), name, " must be defined");
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1, name, " must be an NPU tensor");
}

// Memory-safe native fallback: pack (row, col) into one int64 key, torch.sort on
// device, mark adjacent equal keys. Used when ids exceed the kernel budget.
bool HasDuplicatePacked(const torch::Tensor& row, const torch::Tensor& col,
                        int64_t rowMax, int64_t colMax)
{
    TORCH_CHECK(colMax >= 0 && colMax < std::numeric_limits<int64_t>::max(),
                "coo_has_duplicate: col node id out of int64 range");
    const int64_t base = colMax + 1;
    const int64_t maxKeyBase = (std::numeric_limits<int64_t>::max() - colMax) / base;
    TORCH_CHECK(rowMax <= maxKeyBase,
                "coo_has_duplicate: packed key overflows int64; node-id range too large");
    torch::Tensor key = row.to(at::kLong) * base + col.to(at::kLong);
    torch::Tensor sorted, _;
    std::tie(sorted, _) = torch::sort(key, false, 0);
    return sorted.slice(0, 1).eq(sorted.slice(0, 0, sorted.numel() - 1)).any().item<bool>();
}

// Env hook when valid, else ceil(E / 4096) capped at the AIV budget.
int64_t ChooseBlockCount(int64_t n)
{
    if (const char* env = std::getenv(kBlocksEnv)) {
        char* end = nullptr;
        const long v = std::strtol(env, &end, 10);
        if (end != env && *end == '\0' && v >= 1 && v <= kMaxAivBlocksPerSyncAllWave) {
            return v;
        }
    }
    int64_t blocks = (n + kTargetEdgesPerBlock - 1) / kTargetEdgesPerBlock;
    if (blocks < 1) {
        blocks = 1;
    }
    if (blocks > kMaxDefaultBlocks) {
        blocks = kMaxDefaultBlocks;
    }
    if (blocks > kMaxAivBlocksPerSyncAllWave) {
        blocks = kMaxAivBlocksPerSyncAllWave;
    }
    return blocks;
}

#ifdef OPSGNN_DAV_2201
// Per-block bucket sub-range; keeps histogram/cursor within UB.
constexpr int64_t kBucketSub = 32000;

// Two-pass stable counting sort (LSD) + adjacent detect, five kernels on one
// stream: count -> offset scan -> scatter for col, then for row; then detect.
// Each block owns a disjoint key window; no SyncAll / block-0 merge.
// Launch one RunOpApi kernel by dtype name; closures capture values only.
void LaunchDupKernel(const char* i32Name, const char* i64Name, int64_t dtypeFlag,
                     std::function<int()> fn)
{
    const char* nm = dtypeFlag ? i64Name : i32Name;
    at_npu::native::OpCommand::RunOpApi(nm, std::move(fn));
}

// Count + block-0 offset scan shared by both passes.
void LaunchCountAndOffset(const void* key, void* counts, void* totals,
                          void* baseOffsets, const int64_t* tilingPtr, uint32_t b32,
                          aclrtStream stream, int64_t dtypeFlag)
{
    auto countFn = [key, counts, totals, tilingPtr, b32, stream, dtypeFlag]() -> int {
        CooDupCount(key, counts, totals, tilingPtr, b32, stream, dtypeFlag);
        return static_cast<int>(aclrtGetLastError(ACL_RT_THREAD_LEVEL));
    };
    LaunchDupKernel("coo_dup_count_int32", "coo_dup_count_int64", dtypeFlag, std::move(countFn));
    auto offsetFn = [totals, baseOffsets, tilingPtr, b32, stream]() -> int {
        CooDupOffset(totals, baseOffsets, tilingPtr, b32, stream);
        return static_cast<int>(aclrtGetLastError(ACL_RT_THREAD_LEVEL));
    };
    LaunchDupKernel("coo_dup_offset", "coo_dup_offset", dtypeFlag, std::move(offsetFn));
}

// Stable scatter of one pass at the per-key starts in baseOffsets.
void LaunchScatter(const void* key, const void* value, void* counts, void* baseOffsets,
                   void* outA, void* outB, const int64_t* tilingPtr, uint32_t b32,
                   aclrtStream stream, int64_t dtypeFlag)
{
    auto fn = [key, value, counts, baseOffsets, outA, outB, tilingPtr, b32, stream,
               dtypeFlag]() -> int {
        CooDupScatter(key, value, counts, baseOffsets, outA, outB, tilingPtr, b32, stream,
                      dtypeFlag);
        return static_cast<int>(aclrtGetLastError(ACL_RT_THREAD_LEVEL));
    };
    LaunchDupKernel("coo_dup_scatter_int32", "coo_dup_scatter_int64", dtypeFlag,
                    std::move(fn));
}

void LaunchDetect(const void* rowF, const void* colF, void* flags, const int64_t* tilingPtr,
                  uint32_t b32, aclrtStream stream, int64_t dtypeFlag)
{
    auto fn = [rowF, colF, flags, tilingPtr, b32, stream, dtypeFlag]() -> int {
        CooDupDetect(rowF, colF, flags, tilingPtr, b32, stream, dtypeFlag);
        return static_cast<int>(aclrtGetLastError(ACL_RT_THREAD_LEVEL));
    };
    LaunchDupKernel("coo_dup_detect_int32", "coo_dup_detect_int64", dtypeFlag, std::move(fn));
}

// Device buffers shared by both passes; owned here until launch completes.
struct LsdBuffers {
    torch::Tensor crow;         // contiguous row alias
    torch::Tensor ccol;         // contiguous col alias
    torch::Tensor counts;       // per-key edge counts (int32)
    torch::Tensor totals;       // per-block region total (int64)
    torch::Tensor baseOffsets;  // block start offsets (int64)
    torch::Tensor colS;         // pass-A out (col)
    torch::Tensor rowS;         // pass-A out (row)
    torch::Tensor rowF;         // pass-B out (row)
    torch::Tensor colF;         // pass-B out (col)
    torch::Tensor flags;        // per-block detect flag
    torch::Tensor tiling;
    const int64_t* tilingPtr = nullptr;
    uint32_t b32 = 0;
    aclrtStream stream = nullptr;
};

LsdBuffers PrepareLsdBuffers(const torch::Tensor& row, const torch::Tensor& col, int64_t n,
                             int64_t z, int64_t blocks, int64_t dtypeFlag)
{
    LsdBuffers b;
    const auto longOpts = torch::TensorOptions().dtype(at::kLong).device(row.device());
    const auto intOpts = torch::TensorOptions().dtype(at::kInt).device(row.device());
    const auto valOpts = torch::TensorOptions().dtype(row.scalar_type()).device(row.device());
    b.counts = torch::empty({z}, intOpts);
    // Idle tail blocks (cnt == 0) never write a total; keep them zero so the
    // block-offset scan reads well-defined values.
    b.totals = torch::zeros({blocks}, longOpts);
    b.baseOffsets = torch::empty({blocks + 1}, longOpts);
    b.colS = torch::empty({n}, valOpts);
    b.rowS = torch::empty({n}, valOpts);
    b.rowF = torch::empty({n}, valOpts);
    b.colF = torch::empty({n}, valOpts);
    b.flags = torch::empty({blocks}, intOpts);
    const std::vector<int64_t> hostTiling = {n, z, blocks, kBucketSub, dtypeFlag};
    b.tiling = torch::tensor(hostTiling, longOpts);

    const auto current = c10_npu::getCurrentNPUStream(row.device().index());
    b.stream = current.stream(false);
    const std::vector<const torch::Tensor*> bufs = {
        &b.counts, &b.totals, &b.baseOffsets, &b.colS, &b.rowS, &b.rowF, &b.colF, &b.flags,
        &b.tiling};
    for (const auto* t : bufs) {
        c10_npu::NPUCachingAllocator::recordStream(t->storage().data_ptr(), current);
    }
    b.crow = row.contiguous();
    b.ccol = col.contiguous();
    c10_npu::NPUCachingAllocator::recordStream(b.crow.storage().data_ptr(), current);
    c10_npu::NPUCachingAllocator::recordStream(b.ccol.storage().data_ptr(), current);
    b.tilingPtr = b.tiling.data_ptr<int64_t>();
    b.b32 = static_cast<uint32_t>(blocks);
    return b;
}

// Host-side OR of the per-block detect flags (the only device->host sync).
bool AnyFlagRaised(const torch::Tensor& flags, int64_t blocks)
{
    const auto flagsHost = flags.to("cpu");
    const int32_t* fp = flagsHost.data_ptr<int32_t>();
    for (int64_t i = 0; i < blocks; ++i) {
        if (fp[i] != 0) {
            return true;
        }
    }
    return false;
}

// Run both passes and the detect kernel; only the flags return to the host.
bool HasDuplicateLsd(const torch::Tensor& row, const torch::Tensor& col,
                     int64_t rowMax, int64_t colMax)
{
    const int64_t n = row.numel();
    const int64_t z = std::max(rowMax, colMax) + 1;
    const bool isInt32 = row.scalar_type() == at::kInt;
    const int64_t dtypeFlag = isInt32 ? 0 : 1;
    const int64_t blocks = ChooseBlockCount(n);
    LsdBuffers b = PrepareLsdBuffers(row, col, n, z, blocks, dtypeFlag);

    // Pass A: count by col -> tiny block-offset scan -> scatter by col.
    LaunchCountAndOffset(b.ccol.data_ptr(), b.counts.data_ptr(), b.totals.data_ptr(),
                         b.baseOffsets.data_ptr(), b.tilingPtr, b.b32, b.stream, dtypeFlag);
    LaunchScatter(b.ccol.data_ptr(), b.crow.data_ptr(), b.counts.data_ptr(),
                  b.baseOffsets.data_ptr(), b.colS.data_ptr(), b.rowS.data_ptr(), b.tilingPtr,
                  b.b32, b.stream, dtypeFlag);
    // Pass B: count by row (over pass-A's row) -> scan -> scatter by row.
    LaunchCountAndOffset(b.rowS.data_ptr(), b.counts.data_ptr(), b.totals.data_ptr(),
                         b.baseOffsets.data_ptr(), b.tilingPtr, b.b32, b.stream, dtypeFlag);
    LaunchScatter(b.rowS.data_ptr(), b.colS.data_ptr(), b.counts.data_ptr(),
                  b.baseOffsets.data_ptr(), b.rowF.data_ptr(), b.colF.data_ptr(), b.tilingPtr,
                  b.b32, b.stream, dtypeFlag);
    // Detect: per-block adjacent scan -> private flags -> host OR.
    LaunchDetect(b.rowF.data_ptr(), b.colF.data_ptr(), b.flags.data_ptr(), b.tilingPtr,
                 b.b32, b.stream, dtypeFlag);
    return AnyFlagRaised(b.flags, blocks);
}
#endif

}  // namespace

bool coo_has_duplicate(torch::Tensor row, torch::Tensor col)
{
    CheckNpuTensor(row, "row");
    CheckNpuTensor(col, "col");
    TORCH_CHECK(row.device() == col.device(), "row and col must be on the same NPU");
    TORCH_CHECK(row.scalar_type() == col.scalar_type(), "row and col must have the same dtype");
    TORCH_CHECK(row.dim() == 1 && col.dim() == 1, "row and col must be 1-D");
    TORCH_CHECK(row.numel() == col.numel(), "row and col must have equal length");
    TORCH_CHECK(row.scalar_type() == at::kInt || row.scalar_type() == at::kLong,
                "coo_has_duplicate supports int32 or int64 only");

// Use the tensors' device for the raw aclrt launches (see ind2ptr/nearest).
    c10_npu::OptionalNPUGuard device_guard(row.device());

    const int64_t edgeCount = row.numel();
    if (edgeCount == 0) {
        return false;
    }

    const auto crow = row.contiguous();
    const auto ccol = col.contiguous();
    const auto bounds = torch::stack({crow.amin(), crow.amax(), ccol.amin(), ccol.amax()})
                            .to(at::kLong)
                            .cpu()
                            .contiguous();
    const int64_t* boundPtr = bounds.data_ptr<int64_t>();
    const int64_t rowMin = boundPtr[0];
    const int64_t rowMax = boundPtr[1];
    const int64_t colMin = boundPtr[2];
    const int64_t colMax = boundPtr[3];
    TORCH_CHECK(rowMin >= 0 && colMin >= 0,
                "coo_has_duplicate: node id must be non-negative (out of int64 range)");
    if (edgeCount == 1) {
        return false;
    }

#ifdef OPSGNN_DAV_2201
    if (std::max(rowMax, colMax) < kMaxNodeCount) {
        return HasDuplicateLsd(crow, ccol, rowMax, colMax);
    }
#endif
    return HasDuplicatePacked(crow, ccol, rowMax, colMax);
}

}  // namespace opsgnn

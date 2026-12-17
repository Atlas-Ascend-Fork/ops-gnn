/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * Ascend C (AIV) kernel for torch_sparse::non_diag_mask on Ascend A2/A3 (arch22).
 *
 * Semantics (task-book / official-test reference):
 *   num_diag = max(0, k >= 0 ? min(M, N - k) : min(M + k, N))
 *   mask     = cat([ row + k != col , zeros(num_diag, bool) ])
 *
 * The host entry validates COO bounds before submitting, so the kernel only
 * evaluates `col[i] - row[i] != k` for real edges and writes False for the
 * appended diagonal slots. Each AIV owns a contiguous range of the output and
 * flushes bool bytes through UB with MTE3, avoiding cross-core scalar GM writes.
 */

#include "non_diag_mask/op_kernel/arch22/non_diag_mask_kernel.h"

#include "kernel_operator.h"

#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 220
#error "arch22/non_diag_mask_kernel.cpp must be compiled for dav-2201 (A2/A3)"
#endif

namespace {

using namespace AscendC;

constexpr uint32_t kFlushElems = 1024;

class NonDiagMaskKernel {
 public:
  __aicore__ inline void Init(GM_ADDR row, GM_ADDR col, GM_ADDR mask,
                              uint64_t total, uint64_t edgeCount,
                              int64_t diagOffset, TPipe* pipe)
  {
    rowPtr_ = reinterpret_cast<const __gm__ int64_t*>(row);
    colPtr_ = reinterpret_cast<const __gm__ int64_t*>(col);
    maskGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(mask), total);
    total_ = total;
    edgeCount_ = edgeCount;
    diagOffset_ = diagOffset;
    pipe->InitBuffer(outBuf_, kFlushElems * sizeof(uint8_t));
  }

  __aicore__ inline void Process()
  {
    const uint32_t blockNum = AscendC::GetBlockNum();
    if (blockNum == 0) {
      return;
    }
    const uint64_t blockIdx = AscendC::GetBlockIdx();
    const uint64_t chunk = (total_ + blockNum - 1) / blockNum;
    const uint64_t begin = blockIdx * chunk;
    uint64_t end = begin + chunk;
    if (end > total_) {
      end = total_;
    }
    if (begin >= end) {
      return;
    }
    LocalTensor<uint8_t> staging = outBuf_.Get<uint8_t>();
    uint32_t staged = 0;
    uint64_t flushed = begin;
    for (uint64_t i = begin; i < end; ++i) {
      uint8_t value = 0;
      if (i < edgeCount_) {
        const int64_t r = rowPtr_[i];
        const int64_t c = colPtr_[i];
        value = (c - r) != diagOffset_ ? 1 : 0;
      }
      staging.SetValue(staged, value);
      ++staged;
      if (staged == kFlushElems) {
        Flush(staging, flushed, staged);
        flushed += staged;
        staged = 0;
      }
    }
    if (staged > 0) {
      Flush(staging, flushed, staged);
    }
  }

 private:
  __aicore__ inline void Flush(const LocalTensor<uint8_t>& staging,
                               uint64_t outIndex, uint32_t count)
  {
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopyExtParams params{1, count, 0, 0, 0};
    DataCopyPad(maskGm_[outIndex], staging, params);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
  }

  const __gm__ int64_t* rowPtr_ = nullptr;
  const __gm__ int64_t* colPtr_ = nullptr;
  GlobalTensor<uint8_t> maskGm_;
  TBuf<TPosition::VECCALC> outBuf_;
  uint64_t total_ = 0;
  uint64_t edgeCount_ = 0;
  int64_t diagOffset_ = 0;
};

}  // namespace

extern "C" __global__ __aicore__ void non_diag_mask_kernel(
    GM_ADDR row, GM_ADDR col, GM_ADDR mask, uint64_t total, uint64_t edgeCount,
    int64_t diagOffset)
{
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  TPipe pipe;
  NonDiagMaskKernel op;
  op.Init(row, col, mask, total, edgeCount, diagOffset, &pipe);
  op.Process();
}

namespace opsgnn {

void LaunchNonDiagMaskKernel(const NonDiagMaskLaunchParams& params)
{
  const uint64_t total = params.edgeCount + params.numDiag;
  if (total == 0) {
    return;
  }
  uint32_t blocks = params.availableCores;
  if (blocks == 0) {
    blocks = 1;
  }
  const uint64_t needed = (total + kFlushElems - 1) / kFlushElems;
  if (needed < blocks) {
    blocks = static_cast<uint32_t>(needed);
  }
  non_diag_mask_kernel<<<blocks, nullptr, params.stream>>>(
      reinterpret_cast<uint8_t*>(const_cast<int64_t*>(params.row)),
      reinterpret_cast<uint8_t*>(const_cast<int64_t*>(params.col)),
      params.mask, total, params.edgeCount, params.diagOffset);
}

}  // namespace opsgnn

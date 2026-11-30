/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "coo_has_duplicate.h"

#include "kernel_operator.h"

using namespace AscendC;

namespace {

// Set+wait one hard event (same helper as segment_coo/segment_csr).
// Scalar access uses MTE2_S / S_MTE2; scalar-written stores use S_MTE3 / MTE3_S.
template <HardEvent Event>
__aicore__ inline void Sync()
{
    SetFlag<Event>(EVENT_ID0);
    WaitFlag<Event>(EVENT_ID0);
}

__aicore__ inline uint64_t Align8(uint64_t v)
{
    return (v + 7) & ~uint64_t(7);
}

}  // namespace

// ============================================================================
// Decentralized LSD duplicate detection.
//   Pass A (key = col): count -> on-device offset scan -> stable scatter.
//   Pass B (key = row): same, producing lexicographic (row, col) order so
//       duplicates become adjacent.
//   Detect: per-block adjacent scan with private flags, ORed on the host.
// Kernels on one stream are temporally ordered; each block owns a disjoint key
// window and streams the edges through UB, so no cross-block barrier is used.
// Tiling: [N, Z, B, subRange, dtype].
// ============================================================================

namespace {
// Max buckets per block in UB (128 KB int32 histogram/cursor).
constexpr uint32_t kBucketSub = 32768;
// Usable UB bytes for the decentralized buffers.
constexpr uint32_t kUBUsable = 180224;
// Key-stream chunk per double-buffered slot.
constexpr uint32_t kStreamElems = 2048;
constexpr int64_t kDtypeI32 = 0;

// Per-block key window parsed from the tiling; cnt == 0 marks an idle block.
struct LsdBlockWindow {
  uint64_t n = 0;
  uint64_t z = 0;
  uint64_t bcount = 0;
  uint64_t b = 0;
  uint64_t lo = 0;
  uint64_t hi = 0;
  uint64_t cnt = 0;
};

__aicore__ inline LsdBlockWindow ParseLsdWindow(GM_ADDR tiling_ptr)
{
  LsdBlockWindow w;
  const __gm__ int64_t* t = reinterpret_cast<const __gm__ int64_t*>(tiling_ptr);
  w.n = static_cast<uint64_t>(t[0]);
  w.z = static_cast<uint64_t>(t[1]);
  w.bcount = static_cast<uint64_t>(t[2]);
  const uint64_t range = (w.z + w.bcount - 1) / w.bcount;
  w.b = static_cast<uint64_t>(GetBlockIdx());
  w.lo = w.b * range;
  if (w.lo >= w.z) {
    // Window starts past the key domain: cnt must stay 0, not underflow.
    w.hi = w.z;
    w.cnt = 0;
    return w;
  }
  w.hi = (w.lo + range < w.z) ? (w.lo + range) : w.z;
  w.cnt = w.hi - w.lo;
  return w;
}
}  // namespace

// Count edges in this block's key window; the histogram is DMA-stored to counts.
template <typename KeyT>
class KernelDCount {
 public:
  __aicore__ inline void Init(GM_ADDR key, GM_ADDR counts, GM_ADDR totals,
                              GM_ADDR tiling_ptr, TPipe* pipe) {
    w_ = ParseLsdWindow(tiling_ptr);
    if (w_.cnt == 0) { init_ = false; return; }
    key_gm_.SetGlobalBuffer((__gm__ KeyT*)key, w_.n);
    counts_gm_.SetGlobalBuffer((__gm__ int32_t*)counts, w_.z);
    totals_gm_.SetGlobalBuffer((__gm__ int64_t*)totals, w_.bcount);
    const uint64_t sub = (w_.cnt < kBucketSub) ? w_.cnt : kBucketSub;
    const uint32_t histBytes = static_cast<uint32_t>(Align8(sub) * sizeof(int32_t));
    const uint32_t streamBytes = static_cast<uint32_t>(kStreamElems * sizeof(KeyT));
    pipe->InitBuffer(stream_q_, 2, streamBytes);
    pipe->InitBuffer(hist_buf_, histBytes);
    pipe->InitBuffer(total_buf_, 16);
    init_ = true;
  }

  __aicore__ inline void Process() {
    if (!init_) return;
    const uint64_t subPasses = (w_.cnt + kBucketSub - 1) / kBucketSub;
    for (uint64_t s = 0; s < subPasses; ++s) {
      const uint64_t relLo = s * kBucketSub;
      const uint64_t relHi = (relLo + kBucketSub < w_.cnt) ? (relLo + kBucketSub) : w_.cnt;
      const uint32_t subCnt = static_cast<uint32_t>(relHi - relLo);
      const uint32_t subCnt8 = static_cast<uint32_t>(Align8(subCnt));
      const int64_t gLo = static_cast<int64_t>(w_.lo + relLo);
      const int64_t gHi = static_cast<int64_t>(w_.lo + relHi);
      // Keep the hot loop in 32-bit for the int32 path.
      const KeyT gLoK = static_cast<KeyT>(gLo);
      const KeyT gHiK = static_cast<KeyT>(gHi);
      LocalTensor<int32_t> hist = hist_buf_.Get<int32_t>();
      // Previous store must finish before hist is reused.
      Sync<HardEvent::MTE3_S>();
      for (uint32_t i = 0; i < subCnt8; ++i) hist.SetValue(i, 0);
      DataCopyPadExtParams<KeyT> pad{false, 0, 0, 0};
      for (int64_t base = 0; base < static_cast<int64_t>(w_.n); base += kStreamElems) {
        const uint32_t cnt = static_cast<uint32_t>(
            (w_.n - static_cast<uint64_t>(base) < kStreamElems)
                ? (w_.n - static_cast<uint64_t>(base)) : kStreamElems);
        LocalTensor<KeyT> buf = stream_q_.AllocTensor<KeyT>();
        DataCopyExtParams cp{1, static_cast<uint32_t>(cnt * sizeof(KeyT)), 0, 0, 0};
        DataCopyPad(buf, key_gm_[base], cp, pad);
        stream_q_.EnQue(buf);
        buf = stream_q_.DeQue<KeyT>();
        // DeQue orders MTE2 -> V only; the scan reads with the scalar unit.
        Sync<HardEvent::MTE2_S>();
        for (uint32_t i = 0; i < cnt; ++i) {
          const KeyT k = buf.GetValue(i);
          if (k >= gLoK && k < gHiK) {
            const uint32_t slot = static_cast<uint32_t>(k - gLoK);
            hist.SetValue(slot, hist.GetValue(slot) + 1);
          }
        }
        // S_MTE2: reads done before the queue buffer is reloaded.
        Sync<HardEvent::S_MTE2>();
        stream_q_.FreeTensor(buf);
      }
      // hist is scalar-written, so S_MTE3, then wait MTE3_S before reuse.
      Sync<HardEvent::S_MTE3>();
      DataCopyExtParams hcp{1, static_cast<uint32_t>(subCnt * sizeof(int32_t)), 0, 0, 0};
      DataCopyPad(counts_gm_[w_.lo + relLo], hist, hcp);
      Sync<HardEvent::MTE3_S>();
      for (uint32_t i = 0; i < subCnt; ++i) total_ += static_cast<int64_t>(hist.GetValue(i));
    }
    // Block total for the offset scan.
    LocalTensor<int64_t> tb = total_buf_.Get<int64_t>();
    tb.SetValue(0, total_);
    Sync<HardEvent::S_MTE3>();
    DataCopyExtParams tcp{1, static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0};
    DataCopyPad(totals_gm_[w_.b], tb, tcp);
    Sync<HardEvent::MTE3_S>();
  }

 private:
  GlobalTensor<KeyT> key_gm_;
  GlobalTensor<int32_t> counts_gm_;
  GlobalTensor<int64_t> totals_gm_;
  TQue<TPosition::VECIN, 2> stream_q_;
  TBuf<TPosition::VECCALC> hist_buf_, total_buf_;
  LsdBlockWindow w_;
  int64_t total_ = 0;
  bool init_ = false;
};

// Block-0 exclusive scan: per-block totals -> baseOffsets (B+1 entries).
class KernelDOffset {
 public:
  __aicore__ inline void Init(GM_ADDR totals, GM_ADDR baseOffsets,
                              GM_ADDR tiling_ptr, TPipe* pipe) {
    const __gm__ int64_t* t = reinterpret_cast<const __gm__ int64_t*>(tiling_ptr);
    bcount_ = static_cast<uint64_t>(t[2]);
    b_ = static_cast<uint64_t>(GetBlockIdx());
    if (b_ != 0) { init_ = false; return; }  // run on block 0 only
    totals_gm_.SetGlobalBuffer((__gm__ int64_t*)totals, bcount_);
    base_gm_.SetGlobalBuffer((__gm__ int64_t*)baseOffsets, bcount_ + 1);
    pipe->InitBuffer(base_buf_, Align8((bcount_ + 1) * sizeof(int64_t)));
    pipe->InitBuffer(total_buf_, Align8(bcount_ * sizeof(int64_t) + 8));
    init_ = true;
  }

  __aicore__ inline void Process() {
    if (!init_) return;
    LocalTensor<int64_t> baseL = base_buf_.Get<int64_t>();
    LocalTensor<int64_t> totL = total_buf_.Get<int64_t>();
    const uint32_t bcount32 = static_cast<uint32_t>(bcount_);
    baseL.SetValue(0, 0);  // baseOffsets[0] = 0
    if (bcount_ > 0) {
      DataCopyExtParams cp{1, static_cast<uint32_t>(bcount32 * sizeof(int64_t)), 0, 0, 0};
      DataCopyPadExtParams<int64_t> pad{false, 0, 0, 0};
      DataCopyPad(totL, totals_gm_[0], cp, pad);
      Sync<HardEvent::MTE2_S>();
    }
    int64_t run = 0;
    for (uint32_t i = 0; i < bcount32; ++i) {
      run += totL.GetValue(i);
      baseL.SetValue(i + 1, run);
    }
    DataCopyExtParams cpw{1, static_cast<uint32_t>((bcount_ + 1) * sizeof(int64_t)),
                          0, 0, 0};
    // baseL is scalar-written: S_MTE3 before the store.
    Sync<HardEvent::S_MTE3>();
    DataCopyPad(base_gm_[0], baseL, cpw);
    Sync<HardEvent::MTE3_S>();
  }

 private:
  GlobalTensor<int64_t> totals_gm_, base_gm_;
  TBuf<TPosition::VECCALC> base_buf_, total_buf_;
  uint64_t bcount_ = 0, b_ = 0;
  bool init_ = false;
};
// Stable scatter by key into per-block output slots. Per-key runs are staged
// in UB and DMA-stored; scalar GM stores are not cross-core visible.
template <typename T>
class KernelDScatter {
 public:
  __aicore__ inline void Init(GM_ADDR key, GM_ADDR valB,
                              GM_ADDR counts, GM_ADDR baseOffsets,
                              GM_ADDR outA, GM_ADDR outB,
                              GM_ADDR tiling_ptr, TPipe* pipe) {
    w_ = ParseLsdWindow(tiling_ptr);
    if (w_.cnt == 0) { init_ = false; return; }
    key_gm_.SetGlobalBuffer((__gm__ T*)key, w_.n);
    valB_gm_.SetGlobalBuffer((__gm__ T*)valB, w_.n);
    counts_gm_.SetGlobalBuffer((__gm__ int32_t*)counts, w_.z);
    base_gm_.SetGlobalBuffer((__gm__ int64_t*)baseOffsets, w_.bcount + 1);
    outA_gm_.SetGlobalBuffer((__gm__ T*)outA, w_.n);
    outB_gm_.SetGlobalBuffer((__gm__ T*)outB, w_.n);
    const uint64_t sub = (w_.cnt < kBucketSub) ? w_.cnt : kBucketSub;
    const uint32_t cursorBytes = static_cast<uint32_t>(Align8(sub) * sizeof(int32_t));
    if (cursorBytes + sizeof(int32_t) >= kUBUsable) { init_ = false; return; }
    uint32_t rest = kUBUsable - cursorBytes;
    // Staging buffers and the double-buffered key/value queues share the UB.
    const uint32_t stageBytes = (rest / 4u) & ~7u;
    rest -= stageBytes * 2u;
    uint32_t chunkBytes = (rest / 4u) & ~7u & ~static_cast<uint32_t>(sizeof(T) - 1u);
    chunkElems_ = chunkBytes / static_cast<uint32_t>(sizeof(T));
    if (chunkElems_ == 0) chunkElems_ = 1;
    stageElems_ = stageBytes / static_cast<uint32_t>(sizeof(T));
    if (stageElems_ == 0) stageElems_ = 1;
    pipe->InitBuffer(cursor_buf_, cursorBytes);
    pipe->InitBuffer(stage_a_buf_, stageBytes);
    pipe->InitBuffer(stage_b_buf_, stageBytes);
    pipe->InitBuffer(start_buf_, 16);
    pipe->InitBuffer(key_q_, 2, chunkBytes);
    pipe->InitBuffer(valB_q_, 2, chunkBytes);
    init_ = true;
  }

  __aicore__ inline void Process() {
    if (!init_) return;
    LocalTensor<int32_t> cursor = cursor_buf_.Get<int32_t>();
    LocalTensor<T> stageA = stage_a_buf_.Get<T>();
    LocalTensor<T> stageB = stage_b_buf_.Get<T>();
    const uint64_t subPasses = (w_.cnt + kBucketSub - 1) / kBucketSub;
    // Fetch the block base via DMA; scalar GM loads may hit stale DCache.
    LocalTensor<int64_t> startL = start_buf_.Get<int64_t>();
    DataCopyExtParams sp{1, static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0};
    DataCopyPadExtParams<int64_t> spad{false, 0, 0, 0};
    DataCopyPad(startL, base_gm_[w_.b], sp, spad);
    Sync<HardEvent::MTE2_S>();
    int64_t run = startL.GetValue(0);
    Sync<HardEvent::S_MTE2>();
    for (uint64_t s = 0; s < subPasses; ++s) {
      const uint64_t relLo = s * kBucketSub;
      const uint64_t relHi = (relLo + kBucketSub < w_.cnt) ? (relLo + kBucketSub) : w_.cnt;
      const uint64_t subCnt = relHi - relLo;
      run = ProcessSubRange(cursor, stageA, stageB, run, relLo, subCnt);
    }
  }

 private:
  // Reload this sub-range's counts, turn them into exclusive starts, scatter.
  __aicore__ inline int64_t ProcessSubRange(LocalTensor<int32_t> cursor,
                                            LocalTensor<T> stageA,
                                            LocalTensor<T> stageB,
                                            int64_t run, uint64_t relLo,
                                            uint64_t subCnt) {
    const int64_t gLo = static_cast<int64_t>(w_.lo + relLo);
    const int64_t gHi = static_cast<int64_t>(w_.lo + relLo + subCnt);
    const T gLoK = static_cast<T>(gLo), gHiK = static_cast<T>(gHi);
    DataCopyExtParams pcp{1, static_cast<uint32_t>(subCnt * sizeof(int32_t)), 0, 0, 0};
    DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    DataCopyPad(cursor, counts_gm_[w_.lo + relLo], pcp, pad32);
    Sync<HardEvent::MTE2_S>();
    for (uint32_t x = 0; x < subCnt; ++x) {
      const int64_t c = static_cast<int64_t>(cursor.GetValue(x));
      cursor.SetValue(x, static_cast<int32_t>(run));
      run += c;
    }
    staged_ = 0;
    DataCopyPadExtParams<T> pad{false, 0, 0, 0};
    for (int64_t base = 0; base < static_cast<int64_t>(w_.n); base += chunkElems_) {
      const uint32_t cnt = static_cast<uint32_t>(
          (w_.n - static_cast<uint64_t>(base) < chunkElems_)
              ? (w_.n - static_cast<uint64_t>(base)) : chunkElems_);
      LocalTensor<T> kb = key_q_.AllocTensor<T>();
      LocalTensor<T> bb = valB_q_.AllocTensor<T>();
      DataCopyExtParams cp{1, static_cast<uint32_t>(cnt * sizeof(T)), 0, 0, 0};
      DataCopyPad(kb, key_gm_[base], cp, pad);
      DataCopyPad(bb, valB_gm_[base], cp, pad);
      key_q_.EnQue(kb); valB_q_.EnQue(bb);
      kb = key_q_.DeQue<T>(); bb = valB_q_.DeQue<T>();
      // DeQue orders MTE2 -> V only; staging reads with the scalar unit.
      Sync<HardEvent::MTE2_S>();
      for (uint32_t i = 0; i < cnt; ++i) {
        const T k = kb.GetValue(i);
        if (k >= gLoK && k < gHiK) {
          StageKey(k, bb.GetValue(i), gLoK, cursor, stageA, stageB);
        }
      }
      Sync<HardEvent::S_MTE2>();
      key_q_.FreeTensor(kb); valB_q_.FreeTensor(bb);
    }
    FlushRun(stageA, stageB);
    // S_MTE2: cursor reads done before the next sub-range reloads it.
    Sync<HardEvent::S_MTE2>();
    return run;
  }

  // Stage a pair; flush on a key gap or a full buffer.
  __aicore__ inline void StageKey(const T k, const T v, const T gLoK,
                                  LocalTensor<int32_t> cursor,
                                  LocalTensor<T> stageA, LocalTensor<T> stageB) {
    const uint32_t x = static_cast<uint32_t>(k - gLoK);
    const int32_t pos = cursor.GetValue(x);
    cursor.SetValue(x, pos + 1);
    if (staged_ == 0) {
      runBase_ = pos;
    } else if (pos != runBase_ + static_cast<int32_t>(staged_)) {
      FlushRun(stageA, stageB);
      runBase_ = pos;
    }
    stageA.SetValue(static_cast<uint32_t>(staged_), k);
    stageB.SetValue(static_cast<uint32_t>(staged_), v);
    ++staged_;
    if (staged_ == stageElems_) FlushRun(stageA, stageB);
  }

  // DMA the staged run: S_MTE3 before the store, MTE3_S before reuse.
  __aicore__ inline void FlushRun(LocalTensor<T> stageA, LocalTensor<T> stageB) {
    if (staged_ == 0) return;
    DataCopyExtParams cp{1, static_cast<uint32_t>(staged_ * sizeof(T)), 0, 0, 0};
    Sync<HardEvent::S_MTE3>();
    DataCopyPad(outA_gm_[static_cast<uint64_t>(runBase_)], stageA, cp);
    DataCopyPad(outB_gm_[static_cast<uint64_t>(runBase_)], stageB, cp);
    Sync<HardEvent::MTE3_S>();
    staged_ = 0;
  }

  GlobalTensor<T> key_gm_, valB_gm_, outA_gm_, outB_gm_;
  GlobalTensor<int32_t> counts_gm_;
  GlobalTensor<int64_t> base_gm_;
  TQue<TPosition::VECIN, 2> key_q_, valB_q_;
  TBuf<TPosition::VECCALC> cursor_buf_, stage_a_buf_, stage_b_buf_, start_buf_;
  LsdBlockWindow w_;
  uint32_t chunkElems_ = 1, stageElems_ = 1, staged_ = 0;
  int32_t runBase_ = 0;
  bool init_ = false;
};

// Detect: each block scans its pair slice; private flags are ORed on the host.
template <typename T>
class KernelDDetect {
 public:
  __aicore__ inline void Init(GM_ADDR rowF, GM_ADDR colF, GM_ADDR flags,
                              GM_ADDR tiling_ptr, TPipe* pipe) {
    const __gm__ int64_t* t = reinterpret_cast<const __gm__ int64_t*>(tiling_ptr);
    n_ = static_cast<uint64_t>(t[0]);
    bcount_ = static_cast<uint64_t>(t[2]);
    b_ = static_cast<uint64_t>(GetBlockIdx());
    rowF_gm_.SetGlobalBuffer((__gm__ T*)rowF, n_);
    colF_gm_.SetGlobalBuffer((__gm__ T*)colF, n_);
    flags_gm_.SetGlobalBuffer((__gm__ int32_t*)flags, bcount_);
    const uint32_t winBytes =
        static_cast<uint32_t>(Align8(kDDWin) * sizeof(T));
    pipe->InitBuffer(row_buf_, winBytes);
    pipe->InitBuffer(col_buf_, winBytes);
    pipe->InitBuffer(flag_buf_, 8);
  }
  __aicore__ inline void Process() {
    int32_t found = 0;
    if (b_ < bcount_) {
      const uint64_t pairs = (n_ > 1) ? (n_ - 1) : 0;
      const uint64_t chunk = (pairs + bcount_ - 1) / bcount_;
      const uint64_t start = b_ * chunk;
      const uint64_t end = (start + chunk < pairs) ? (start + chunk) : pairs;
      if (start < end) {
        // Load a window and compare adjacent pairs, carrying the boundary.
        found = ScanWindow(start, end);
      }
    }
    // Store the flag via DMA; scalar GM stores are not cross-core visible.
    LocalTensor<int32_t> fl = flag_buf_.Get<int32_t>();
    fl.SetValue(0, found);
    Sync<HardEvent::S_MTE3>();
    DataCopyExtParams cp{1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
    DataCopyPad(flags_gm_[b_], fl, cp);
    Sync<HardEvent::MTE3_S>();
  }

 private:
  // Sliding adjacent scan: MTE2_S after load, S_MTE2 before reuse.
  __aicore__ inline int32_t ScanWindow(uint64_t start, uint64_t end) {
    LocalTensor<T> rbuf = row_buf_.Get<T>();
    LocalTensor<T> cbuf = col_buf_.Get<T>();
    DataCopyPadExtParams<T> pad{false, 0, 0, 0};
    int64_t carR = 0, carC = 0;
    bool haveCarry = false;
    uint64_t lo = start;
    int32_t found = 0;
    while (lo <= end && found == 0) {
      const uint64_t hi =
          (lo + kDDWin <= end + 1) ? (lo + kDDWin) : (end + 1);
      const uint32_t cnt = static_cast<uint32_t>(hi - lo);
      DataCopyExtParams cp{1, static_cast<uint32_t>(cnt * sizeof(T)), 0, 0, 0};
      DataCopyPad(rbuf, rowF_gm_[lo], cp, pad);
      DataCopyPad(cbuf, colF_gm_[lo], cp, pad);
      Sync<HardEvent::MTE2_S>();
      // Bridge the previous window's last element.
      if (haveCarry && carR == static_cast<int64_t>(rbuf.GetValue(0)) &&
          carC == static_cast<int64_t>(cbuf.GetValue(0))) {
        found = 1;
      }
      for (uint32_t i = 1; i < cnt && found == 0; ++i) {
        if (static_cast<int64_t>(rbuf.GetValue(i - 1)) == static_cast<int64_t>(rbuf.GetValue(i)) &&
            static_cast<int64_t>(cbuf.GetValue(i - 1)) == static_cast<int64_t>(cbuf.GetValue(i))) {
          found = 1;
        }
      }
      if (found == 0) {
        carR = static_cast<int64_t>(rbuf.GetValue(cnt - 1));
        carC = static_cast<int64_t>(cbuf.GetValue(cnt - 1));
        haveCarry = true;
      }
      Sync<HardEvent::S_MTE2>();
      lo = hi;
    }
    return found;
  }

  static constexpr uint32_t kDDWin = 4096;
  GlobalTensor<T> rowF_gm_, colF_gm_;
  GlobalTensor<int32_t> flags_gm_;
  TBuf<TPosition::VECCALC> row_buf_, col_buf_, flag_buf_;
  uint64_t n_ = 0, bcount_ = 0, b_ = 0;
};

#define DEFINE_DECOUNT(SUFFIX, T)                                      \
extern "C" __global__ __aicore__ void coo_dup_count_##SUFFIX(          \
    GM_ADDR key, GM_ADDR counts, GM_ADDR totals, GM_ADDR tiling) {     \
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                       \
  TPipe pipe;                                                           \
  KernelDCount<T> op;                                                   \
  op.Init(key, counts, totals, tiling, &pipe);                          \
  op.Process();                                                         \
}

#define DEFINE_DSCATTER(SUFFIX, T)                                    \
extern "C" __global__ __aicore__ void coo_dup_scatter_##SUFFIX(       \
    GM_ADDR key, GM_ADDR valB, GM_ADDR counts,                        \
    GM_ADDR baseOffsets, GM_ADDR outA, GM_ADDR outB, GM_ADDR tiling) {\
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                       \
  TPipe pipe;                                                           \
  KernelDScatter<T> op;                                                 \
  op.Init(key, valB, counts, baseOffsets, outA, outB, tiling, &pipe); \
  op.Process();                                                         \
}

#define DEFINE_DOFFSET                                            \
extern "C" __global__ __aicore__ void coo_dup_offset(             \
    GM_ADDR totals, GM_ADDR baseOffsets, GM_ADDR tiling) {        \
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                 \
  TPipe pipe;                                                     \
  KernelDOffset op;                                               \
  op.Init(totals, baseOffsets, tiling, &pipe);                    \
  op.Process();                                                   \
}

#define DEFINE_DDETECT(SUFFIX, T)                                     \
extern "C" __global__ __aicore__ void coo_dup_detect_##SUFFIX(        \
    GM_ADDR rowF, GM_ADDR colF, GM_ADDR flags, GM_ADDR tiling) {      \
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                       \
  TPipe pipe;                                                           \
  KernelDDetect<T> op;                                                  \
  op.Init(rowF, colF, flags, tiling, &pipe);                            \
  op.Process();                                                         \
}

DEFINE_DECOUNT(int32, int32_t)
DEFINE_DECOUNT(int64, int64_t)
DEFINE_DSCATTER(int32, int32_t)
DEFINE_DSCATTER(int64, int64_t)
DEFINE_DDETECT(int32, int32_t)
DEFINE_DDETECT(int64, int64_t)
DEFINE_DOFFSET

namespace opsgnn {

void CooDupCount(const void* key, void* counts, void* totals, const int64_t* tiling,
                 uint32_t blocks, aclrtStream stream, int64_t dtype)
{
    if (dtype == kDtypeI32) {
        coo_dup_count_int32<<<blocks, nullptr, stream>>>((GM_ADDR)key, (GM_ADDR)counts, (GM_ADDR)totals, (GM_ADDR)tiling);
    } else {
        coo_dup_count_int64<<<blocks, nullptr, stream>>>((GM_ADDR)key, (GM_ADDR)counts, (GM_ADDR)totals, (GM_ADDR)tiling);
    }
}

void CooDupScatter(const void* key, const void* valB,
                   void* counts, void* baseOffsets, void* outA, void* outB,
                   const int64_t* tiling,
                   uint32_t blocks, aclrtStream stream, int64_t dtype)
{
    if (dtype == kDtypeI32) {
        coo_dup_scatter_int32<<<blocks, nullptr, stream>>>(
            (GM_ADDR)key, (GM_ADDR)valB, (GM_ADDR)counts, (GM_ADDR)baseOffsets,
            (GM_ADDR)outA, (GM_ADDR)outB, (GM_ADDR)tiling);
    } else {
        coo_dup_scatter_int64<<<blocks, nullptr, stream>>>(
            (GM_ADDR)key, (GM_ADDR)valB, (GM_ADDR)counts, (GM_ADDR)baseOffsets,
            (GM_ADDR)outA, (GM_ADDR)outB, (GM_ADDR)tiling);
    }
}

void CooDupOffset(void* totals, void* baseOffsets, const int64_t* tiling,
                  uint32_t blocks, aclrtStream stream)
{
    coo_dup_offset<<<blocks, nullptr, stream>>>(
        (GM_ADDR)totals, (GM_ADDR)baseOffsets, (GM_ADDR)tiling);
}

void CooDupDetect(const void* rowF, const void* colF, void* flags, const int64_t* tiling,
                  uint32_t blocks, aclrtStream stream, int64_t dtype)
{
    if (dtype == kDtypeI32) {
        coo_dup_detect_int32<<<blocks, nullptr, stream>>>((GM_ADDR)rowF, (GM_ADDR)colF, (GM_ADDR)flags, (GM_ADDR)tiling);
    } else {
        coo_dup_detect_int64<<<blocks, nullptr, stream>>>((GM_ADDR)rowF, (GM_ADDR)colF, (GM_ADDR)flags, (GM_ADDR)tiling);
    }
}

}  // namespace opsgnn

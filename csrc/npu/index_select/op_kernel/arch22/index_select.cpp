/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Index select kernels, arch22.
//
// DGL keeps this operator single-block, passes `n` through a device buffer and
// moves every element with scalar GM accesses. Here the tiling arrives as a
// kernel argument, chunks are handed out round-robin to all AIV cores, and the
// index/result traffic uses DataCopyPad in both directions.

#include "index_select.h"
#include "kernel_operator.h"

#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 220
#error "arch22/index_select.cpp must be compiled for dav-2201 (A2/A3)"
#endif

namespace {

using namespace AscendC;

// A chunk is 4096 elements, so every chunk offset is 32-byte aligned for both
// the index and the data element (4096 * 8 bytes = 32 KiB).
constexpr uint32_t kChunk = 4096;

template <HardEvent Event>
__aicore__ inline void Sync()
{
    SetFlag<Event>(EVENT_ID0);
    WaitFlag<Event>(EVENT_ID0);
}

template <typename T, typename IdxT>
class IndexSelectKernel {
 public:
    __aicore__ inline void Init(GM_ADDR src, GM_ADDR idx, GM_ADDR dst,
                                const opsgnn::IndexSelectTiling &t, TPipe *pipe)
    {
        t_ = t;
        srcGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(src), t.srcRows);
        idxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT *>(idx), t.n);
        dstGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(dst), t.n);
        pipe->InitBuffer(idxBuf_, kChunk * sizeof(IdxT));
        pipe->InitBuffer(outBuf_, kChunk * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        const uint32_t blocks = GetBlockNum() == 0 ? 1U : GetBlockNum();
        const uint32_t block = GetBlockIdx();
        const uint64_t chunkCount = (t_.n + kChunk - 1) / kChunk;
        for (uint64_t chunk = block; chunk < chunkCount; chunk += blocks) {
            const uint64_t off = chunk * kChunk;
            const uint64_t remain = t_.n - off;
            ProcessChunk(off, static_cast<uint32_t>(remain < kChunk ? remain : kChunk));
        }
    }

 private:
    __aicore__ inline void ProcessChunk(uint64_t off, uint32_t len)
    {
        LocalTensor<IdxT> idxLocal = idxBuf_.Get<IdxT>();
        LocalTensor<T> outLocal = outBuf_.Get<T>();
        const DataCopyExtParams idxParams{1, len * static_cast<uint32_t>(sizeof(IdxT)), 0, 0, 0};
        const DataCopyPadExtParams<IdxT> idxPad{false, 0, 0, 0};
        DataCopyPad(idxLocal, idxGm_[off], idxParams, idxPad);
        Sync<HardEvent::MTE2_S>();
        for (uint32_t i = 0; i < len; ++i) {
            // The host validates every index against [0, srcRows), so `row`
            // is guaranteed in bounds here; the kernel keeps a raw GM read to
            // avoid duplicating the check on device.
            const uint64_t row =
                static_cast<uint64_t>(static_cast<int64_t>(idxLocal.GetValue(i)));
            outLocal.SetValue(i, srcGm_.GetValue(row));
        }
        Sync<HardEvent::S_MTE3>();
        const DataCopyExtParams outParams{1, len * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
        DataCopyPad(dstGm_[off], outLocal, outParams);
        // Both buffers are reused by the next chunk, so wait for the copy.
        Sync<HardEvent::MTE3_S>();
    }

    opsgnn::IndexSelectTiling t_{};
    TBuf<TPosition::VECCALC> idxBuf_;
    TBuf<TPosition::VECCALC> outBuf_;
    GlobalTensor<T> srcGm_;
    GlobalTensor<IdxT> idxGm_;
    GlobalTensor<T> dstGm_;
};

// The eight entry points mirror DGL's `<dtype>_<idxtype>` kernel symbols. They
// live at global scope so the AscendC launch stubs can bind to their C symbols.
#define DEFINE_INDEX_SELECT_ENTRY(suffix, T, IDXT)                                        \
    extern "C" __global__ __aicore__ void index_select_##suffix(                          \
        GM_ADDR src, GM_ADDR idx, GM_ADDR dst, opsgnn::IndexSelectTiling t) {             \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                                   \
        AscendC::TPipe pipe;                                                              \
        IndexSelectKernel<T, IDXT> kernel;                                                \
        kernel.Init(src, idx, dst, t, &pipe);                                             \
        kernel.Process();                                                                 \
    }

DEFINE_INDEX_SELECT_ENTRY(i32_i32, int32_t, int32_t)
DEFINE_INDEX_SELECT_ENTRY(i32_i64, int32_t, int64_t)
DEFINE_INDEX_SELECT_ENTRY(i64_i32, int64_t, int32_t)
DEFINE_INDEX_SELECT_ENTRY(i64_i64, int64_t, int64_t)
DEFINE_INDEX_SELECT_ENTRY(f32_i32, float, int32_t)
DEFINE_INDEX_SELECT_ENTRY(f32_i64, float, int64_t)
DEFINE_INDEX_SELECT_ENTRY(f64_i32, double, int32_t)
DEFINE_INDEX_SELECT_ENTRY(f64_i64, double, int64_t)

}  // namespace

namespace opsgnn {

aclError IndexSelect(void *src, void *idx, void *dst, const IndexSelectTiling &t,
                     uint32_t dataDtype, uint32_t indexDtype, aclrtStream stream)
{
    if (t.n == 0 || t.usedBlockNum == 0) {
        return ACL_SUCCESS;
    }
    uint8_t *srcPtr = reinterpret_cast<uint8_t *>(src);
    uint8_t *idxPtr = reinterpret_cast<uint8_t *>(idx);
    uint8_t *dstPtr = reinterpret_cast<uint8_t *>(dst);
#define LAUNCH_INDEX_SELECT(DATA, IDX)                                                    \
    index_select_##DATA##_##IDX<<<t.usedBlockNum, nullptr, stream>>>(srcPtr, idxPtr, dstPtr, t)

    if (indexDtype == kIndexSelectIndexInt64) {
        switch (dataDtype) {
            case kIndexSelectDataInt32: LAUNCH_INDEX_SELECT(i32, i64); break;
            case kIndexSelectDataInt64: LAUNCH_INDEX_SELECT(i64, i64); break;
            case kIndexSelectDataFloat32: LAUNCH_INDEX_SELECT(f32, i64); break;
            case kIndexSelectDataFloat64: LAUNCH_INDEX_SELECT(f64, i64); break;
            default: return ACL_ERROR_INVALID_PARAM;
        }
    } else if (indexDtype == kIndexSelectIndexInt32) {
        switch (dataDtype) {
            case kIndexSelectDataInt32: LAUNCH_INDEX_SELECT(i32, i32); break;
            case kIndexSelectDataInt64: LAUNCH_INDEX_SELECT(i64, i32); break;
            case kIndexSelectDataFloat32: LAUNCH_INDEX_SELECT(f32, i32); break;
            case kIndexSelectDataFloat64: LAUNCH_INDEX_SELECT(f64, i32); break;
            default: return ACL_ERROR_INVALID_PARAM;
        }
    } else {
        return ACL_ERROR_INVALID_PARAM;
    }
#undef LAUNCH_INDEX_SELECT
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

}  // namespace opsgnn

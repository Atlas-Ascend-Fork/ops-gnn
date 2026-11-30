/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Binary elementwise (array vs scalar) kernels, arch22.
//
// DGL keeps this operator single-block and reads its tiling block through a
// typed __gm__ pointer. Here the tiling arrives as a kernel argument and each
// AIV owns a contiguous element range, so large tensors use the whole grid.
// The compare runs on UB-resident values; both GM directions use DataCopyPad,
// so no scalar GM access is involved.

#include "binary_elewise.h"
#include "kernel_operator.h"

#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 220
#error "arch22/binary_elewise.cpp must be compiled for dav-2201 (A2/A3)"
#endif

namespace {

using namespace AscendC;

constexpr uint32_t kChunk = 4096;  // elements per UB chunk (32 KB at int64)

template <HardEvent Event>
__aicore__ inline void Sync()
{
    SetFlag<Event>(EVENT_ID0);
    WaitFlag<Event>(EVENT_ID0);
}

template <typename T, uint32_t Op>
__aicore__ inline T CompareValue(T value, int64_t rawScalar)
{
    const T scalar = static_cast<T>(rawScalar);
    if constexpr (Op == opsgnn::kBinaryLt) {
        return value < scalar ? static_cast<T>(1) : static_cast<T>(0);
    } else if constexpr (Op == opsgnn::kBinaryGt) {
        return value > scalar ? static_cast<T>(1) : static_cast<T>(0);
    } else if constexpr (Op == opsgnn::kBinaryLe) {
        return value <= scalar ? static_cast<T>(1) : static_cast<T>(0);
    } else if constexpr (Op == opsgnn::kBinaryGe) {
        return value >= scalar ? static_cast<T>(1) : static_cast<T>(0);
    } else if constexpr (Op == opsgnn::kBinaryEq) {
        return value == scalar ? static_cast<T>(1) : static_cast<T>(0);
    } else {
        return value != scalar ? static_cast<T>(1) : static_cast<T>(0);
    }
}

template <typename T, uint32_t Op>
class BinaryElewiseKernel {
 public:
    __aicore__ inline void Init(GM_ADDR lhs, GM_ADDR dst, const opsgnn::BinaryElewiseTiling &t,
                                TPipe *pipe)
    {
        t_ = t;
        lhsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(lhs), t.n);
        dstGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(dst), t.n);
        pipe->InitBuffer(inBuf_, kChunk * sizeof(T));
        pipe->InitBuffer(outBuf_, kChunk * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        const uint32_t blocks = GetBlockNum() == 0 ? 1U : GetBlockNum();
        const uint32_t block = GetBlockIdx();
        const uint64_t begin = static_cast<uint64_t>(block) * t_.n / blocks;
        const uint64_t end = static_cast<uint64_t>(block + 1) * t_.n / blocks;
        for (uint64_t off = begin; off < end; off += kChunk) {
            const uint64_t remain = end - off;
            ProcessChunk(off, static_cast<uint32_t>(remain < kChunk ? remain : kChunk));
        }
    }

 private:
    __aicore__ inline void ProcessChunk(uint64_t off, uint32_t len)
    {
        LocalTensor<T> in = inBuf_.Get<T>();
        LocalTensor<T> out = outBuf_.Get<T>();
        const DataCopyExtParams params{1, len * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
        const DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(in, lhsGm_[off], params, pad);
        Sync<HardEvent::MTE2_S>();
        for (uint32_t i = 0; i < len; ++i) {
            out.SetValue(i, CompareValue<T, Op>(in.GetValue(i), t_.scalar));
        }
        Sync<HardEvent::S_MTE3>();
        DataCopyPad(dstGm_[off], out, params);
        // Reusing both buffers next iteration requires the outbound copy to finish.
        Sync<HardEvent::MTE3_S>();
    }

    opsgnn::BinaryElewiseTiling t_{};
    TBuf<TPosition::VECCALC> inBuf_;
    TBuf<TPosition::VECCALC> outBuf_;
    GlobalTensor<T> lhsGm_;
    GlobalTensor<T> dstGm_;
};

}  // namespace

// The 12 entry points mirror DGL's `<op>_<dtype>` L variants. They live at
// global scope so the AscendC launch stubs can bind to their C symbols.
#define DEFINE_BINARY_L_ENTRY(suffix, T, OP)                                             \
    extern "C" __global__ __aicore__ void binary_l_##suffix(                             \
        GM_ADDR lhs, GM_ADDR dst, opsgnn::BinaryElewiseTiling t) {                       \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                                  \
        AscendC::TPipe pipe;                                                             \
        BinaryElewiseKernel<T, OP> kernel;                                               \
        kernel.Init(lhs, dst, t, &pipe);                                                 \
        kernel.Process();                                                                \
    }

DEFINE_BINARY_L_ENTRY(lt_i32, int32_t, opsgnn::kBinaryLt)
DEFINE_BINARY_L_ENTRY(gt_i32, int32_t, opsgnn::kBinaryGt)
DEFINE_BINARY_L_ENTRY(le_i32, int32_t, opsgnn::kBinaryLe)
DEFINE_BINARY_L_ENTRY(ge_i32, int32_t, opsgnn::kBinaryGe)
DEFINE_BINARY_L_ENTRY(eq_i32, int32_t, opsgnn::kBinaryEq)
DEFINE_BINARY_L_ENTRY(ne_i32, int32_t, opsgnn::kBinaryNe)
DEFINE_BINARY_L_ENTRY(lt_i64, int64_t, opsgnn::kBinaryLt)
DEFINE_BINARY_L_ENTRY(gt_i64, int64_t, opsgnn::kBinaryGt)
DEFINE_BINARY_L_ENTRY(le_i64, int64_t, opsgnn::kBinaryLe)
DEFINE_BINARY_L_ENTRY(ge_i64, int64_t, opsgnn::kBinaryGe)
DEFINE_BINARY_L_ENTRY(eq_i64, int64_t, opsgnn::kBinaryEq)
DEFINE_BINARY_L_ENTRY(ne_i64, int64_t, opsgnn::kBinaryNe)

namespace {

void DispatchInt32(void *lhs, void *dst, const opsgnn::BinaryElewiseTiling &t, uint32_t op,
                   aclrtStream stream)
{
    uint8_t *lhsPtr = reinterpret_cast<uint8_t *>(lhs);
    uint8_t *dstPtr = reinterpret_cast<uint8_t *>(dst);
#define LAUNCH_I32(name) binary_l_##name##_i32<<<t.usedBlockNum, nullptr, stream>>>(lhsPtr, dstPtr, t)
    switch (op) {
        case opsgnn::kBinaryLt: LAUNCH_I32(lt); break;
        case opsgnn::kBinaryGt: LAUNCH_I32(gt); break;
        case opsgnn::kBinaryLe: LAUNCH_I32(le); break;
        case opsgnn::kBinaryGe: LAUNCH_I32(ge); break;
        case opsgnn::kBinaryEq: LAUNCH_I32(eq); break;
        case opsgnn::kBinaryNe: LAUNCH_I32(ne); break;
        default: break;
    }
#undef LAUNCH_I32
}

void DispatchInt64(void *lhs, void *dst, const opsgnn::BinaryElewiseTiling &t, uint32_t op,
                   aclrtStream stream)
{
    uint8_t *lhsPtr = reinterpret_cast<uint8_t *>(lhs);
    uint8_t *dstPtr = reinterpret_cast<uint8_t *>(dst);
#define LAUNCH_I64(name) binary_l_##name##_i64<<<t.usedBlockNum, nullptr, stream>>>(lhsPtr, dstPtr, t)
    switch (op) {
        case opsgnn::kBinaryLt: LAUNCH_I64(lt); break;
        case opsgnn::kBinaryGt: LAUNCH_I64(gt); break;
        case opsgnn::kBinaryLe: LAUNCH_I64(le); break;
        case opsgnn::kBinaryGe: LAUNCH_I64(ge); break;
        case opsgnn::kBinaryEq: LAUNCH_I64(eq); break;
        case opsgnn::kBinaryNe: LAUNCH_I64(ne); break;
        default: break;
    }
#undef LAUNCH_I64
}

}  // namespace

namespace opsgnn {

aclError BinaryElewiseL(void *lhs, void *dst, const BinaryElewiseTiling &t, uint32_t dtype,
                        uint32_t op, aclrtStream stream)
{
    if (t.n == 0 || t.usedBlockNum == 0) {
        return ACL_SUCCESS;
    }
    if (dtype == kBinaryInt32) {
        DispatchInt32(lhs, dst, t, op, stream);
    } else if (dtype == kBinaryInt64) {
        DispatchInt64(lhs, dst, t, op, stream);
    } else {
        return ACL_ERROR_INVALID_PARAM;
    }
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

}  // namespace opsgnn

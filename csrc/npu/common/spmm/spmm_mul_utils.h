/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_GNN_SPARSE_COMMON_SPMM_MUL_UTILS_H
#define OPS_GNN_SPARSE_COMMON_SPMM_MUL_UTILS_H

#include <cstdint>
#include <type_traits>

#include "common/spmm/spmm_utils.h"

#ifdef OPSGNN_ENABLE_SPMM_KERNEL
#include "kernel_operator.h"
#endif

#ifdef OPSGNN_ENABLE_SPMM_HOST
#include <algorithm>
#include <limits>
#include <optional>
#include <vector>
#include <c10/core/DeviceGuard.h>
#include <torch/extension.h>
#include "acl/acl.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "common/spmm/host_proof_cache.h"
#endif

namespace ops_gnn {
namespace sparse {

// ---------------------------------------------------------------------------
// Shared UB budget model for the fused mul+sum kernel
//
// Per row tile (H = 32B-aligned bytes of one feature row):
//   FP32: out(2H) + accumulator(H) + lhs(H) + rhs(H)         = 5H fixed
//   FP16: out(2H) + accumulator(2H) + lhs(2H) + rhs(2H) + prod(H) = 9H fixed
// The edge tile needs two double-buffered input queues = 4H per edge.
// ---------------------------------------------------------------------------
#ifdef OPSGNN_ENABLE_SPMM_KERNEL
#define OPSGNN_SPMM_MUL_INLINE __aicore__ inline
#else
#define OPSGNN_SPMM_MUL_INLINE inline
#endif

OPSGNN_SPMM_MUL_INLINE uint32_t SpmmMulRowUnits(uint32_t elementBytes)
{
    return elementBytes == 4 ? 10u : 14u;
}

OPSGNN_SPMM_MUL_INLINE uint64_t SpmmMulAlignRowBytes(uint64_t bytes)
{
    return (bytes + SPMM_ALIGN_BYTES - 1) / SPMM_ALIGN_BYTES * SPMM_ALIGN_BYTES;
}

#ifdef OPSGNN_ENABLE_SPMM_HOST

using SpmmMulLauncher = void (*)(uint32_t, aclrtStream, void*, void*, void*,
                                 void*, void*, void*, uint32_t, uint32_t,
                                 uint32_t, uint32_t, uint32_t, uint32_t);
using BspmmMulLauncher = void (*)(uint32_t, aclrtStream, void*, void*, void*,
                                  void*, void*, void*, uint32_t, uint32_t,
                                  uint32_t, uint32_t, uint32_t, uint32_t,
                                  uint32_t);

inline void CheckSpmmMulInputs(const torch::Tensor& indptr,
                               const torch::Tensor& indices,
                               const torch::Tensor& x,
                               const torch::Tensor& edge, const char* api)
{
    for (const auto& tensor : {indptr, indices, x, edge}) {
        TORCH_CHECK(tensor.defined() &&
                    tensor.device().type() == c10::DeviceType::PrivateUse1,
                    api, ": inputs must be NPU tensors");
        TORCH_CHECK(tensor.device() == x.device(),
                    api, ": inputs must be on the same NPU");
    }
    const auto dtype = x.scalar_type();
    TORCH_CHECK((dtype == at::kHalf || dtype == at::kFloat) &&
                edge.scalar_type() == dtype,
                api, ": x and edge must be float16 or float32 tensors of the same dtype");
    TORCH_CHECK((x.dim() == 2 || x.dim() == 3) && edge.dim() == x.dim(),
                api, ": x and edge must have the same two- or three-dimensional rank");
    TORCH_CHECK(!x.requires_grad() && !edge.requires_grad(),
                api, ": autograd is not supported");
    TORCH_CHECK(indptr.dim() == 1 && indices.dim() == 1 && indptr.numel() >= 1,
                api, ": CSR tensors must be one-dimensional; indptr must be nonempty");
    TORCH_CHECK((indptr.scalar_type() == at::kInt || indptr.scalar_type() == at::kLong) &&
                indices.scalar_type() == indptr.scalar_type(),
                api, ": CSR tensors must have the same int32/int64 dtype");
    TORCH_CHECK(x.size(-1) > 0,
                api, ": x must have a nonempty feature dimension");
    TORCH_CHECK(x.sizes().slice(1) == edge.sizes().slice(1),
                api, ": x and edge must share the same trailing feature shape");
    TORCH_CHECK(edge.size(0) == indices.numel(),
                api, ": edge.size(0) must equal indices.numel()");
}

inline void CheckSpmmMulOut(const std::optional<torch::Tensor>& out,
                            const torch::Tensor& x, const torch::Tensor& edge,
                            const torch::Tensor& indptr,
                            const torch::Tensor& indices,
                            const SpmmHostShape& shape, const char* api)
{
    if (!out) return;
    TORCH_CHECK(out->defined(), api, ": out must be defined");
    std::vector<int64_t> expected{shape.rows};
    if (x.dim() == 3) expected.push_back(shape.batches);
    expected.push_back(shape.features);
    TORCH_CHECK(out->dim() == static_cast<int64_t>(x.dim()) &&
                out->sizes() == at::IntArrayRef(expected),
                api, ": out must match the output shape");
    TORCH_CHECK(out->device() == x.device() &&
                out->scalar_type() == x.scalar_type(),
                api, ": out must match output dtype and device");
    TORCH_CHECK(out->is_contiguous() && !out->requires_grad(),
                api, ": out must be contiguous and must not require gradients");
    TORCH_CHECK(!out->is_alias_of(x) && !out->is_alias_of(edge) &&
                !out->is_alias_of(indptr) && !out->is_alias_of(indices),
                api, ": out must not alias any input storage");
}

inline uint64_t GetSpmmMulPlatform(const SpmmHostShape& shape,
                                   int64_t elementBytes, uint32_t& blocks,
                                   const char* api)
{
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform != nullptr, api, ": platform information unavailable");
    uint64_t ubBytes = 0;
    platform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    TORCH_CHECK(ubBytes > SPMM_UB_RESERVED &&
                ubBytes <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()),
                api, ": invalid platform UB capacity");
    uint64_t maxRowBytes = (ubBytes - SPMM_UB_RESERVED) /
                           SpmmMulRowUnits(static_cast<uint32_t>(elementBytes));
    maxRowBytes = maxRowBytes / SPMM_ALIGN_BYTES * SPMM_ALIGN_BYTES;
    const uint64_t maxFeatures = maxRowBytes / static_cast<uint64_t>(elementBytes);
    TORCH_CHECK(static_cast<uint64_t>(shape.features) <= maxFeatures,
                api, ": feature_dim exceeds UB limit ", maxFeatures);
    TORCH_CHECK(SpmmMulAlignRowBytes(static_cast<uint64_t>(shape.features) *
                                     elementBytes) > 0,
                api, ": feature_dim must be positive");
    uint32_t cores = platform->GetCoreNumAiv();
    TORCH_CHECK(cores > 0, api, ": no AIV cores available");
    blocks = static_cast<uint32_t>(std::min<int64_t>(cores, shape.rows));
    return ubBytes;
}

inline void CheckSpmmMulEdgeLimits(const SpmmHostShape& shape, const char* api)
{
    // InitGlobalBuffers sizes the edge buffer as nnz * batches * features
    // elements, which must stay representable as a uint32 element offset.
    const uint64_t limit = std::numeric_limits<uint32_t>::max();
    const uint64_t rowElements = static_cast<uint64_t>(shape.batches) *
                                 static_cast<uint64_t>(shape.features);
    TORCH_CHECK(static_cast<uint64_t>(shape.edges) * rowElements <= limit / 2,
                api, ": edge buffer elements exceed uint32 limits");
}

inline torch::Tensor LaunchSpmmMul(const torch::Tensor& indptr,
                                   const torch::Tensor& indices,
                                   const torch::Tensor& x,
                                   const torch::Tensor& edge,
                                   const std::optional<torch::Tensor>& out,
                                   const SpmmHostShape& shape, uint32_t blocks,
                                   uint64_t ubBytes, SpmmMulLauncher launch,
                                   BspmmMulLauncher batchLaunch)
{
    std::vector<int64_t> outputShape = x.dim() == 3 ?
        std::vector<int64_t>{shape.rows, shape.batches, shape.features} :
        std::vector<int64_t>{shape.rows, shape.features};
    auto result = out ? *out : torch::empty(outputShape, x.options());
    if (shape.rows == 0 || shape.batches == 0 || shape.features == 0) {
        return result;
    }
    auto split = torch::arange(static_cast<int64_t>(blocks) + 1,
                               indptr.options().dtype(at::kLong));
    split = at::floor_divide(split * shape.rows, blocks).to(at::kInt);
    auto ptr = indptr.to(at::kInt).contiguous();
    auto idx = indices.to(at::kInt).contiguous();
    auto features = x.contiguous();
    auto edges = edge.contiguous();
    const uint32_t dtype = x.scalar_type() == at::kHalf ? 1u : 0u;
    auto stream = c10_npu::getCurrentNPUStream(x.get_device()).stream();
    if (x.dim() == 3) {
        batchLaunch(blocks, stream, features.data_ptr(), edges.data_ptr(),
                    result.data_ptr(), ptr.data_ptr(), idx.data_ptr(),
                    split.data_ptr(), shape.rows, shape.sources, shape.features,
                    shape.edges, shape.batches, ubBytes, dtype);
    } else {
        launch(blocks, stream, features.data_ptr(), edges.data_ptr(),
               result.data_ptr(), ptr.data_ptr(), idx.data_ptr(),
               split.data_ptr(), shape.rows, shape.sources, shape.features,
               shape.edges, ubBytes, dtype);
    }
    return result;
}

inline torch::Tensor RunSpmmMul(const torch::Tensor& indptr,
                                const torch::Tensor& indices,
                                const torch::Tensor& x,
                                const torch::Tensor& edge,
                                const std::optional<torch::Tensor>& out,
                                const char* api, SpmmMulLauncher launch,
                                BspmmMulLauncher batchLaunch)
{
    CheckSpmmMulInputs(indptr, indices, x, edge, api);
    c10::DeviceGuard guard(x.device());
    SpmmHostShape shape = GetSpmmShape(indptr, indices, x);
    CheckSpmmLimits(shape, indptr.numel(), api);
    CheckSpmmMulEdgeLimits(shape, api);
    CheckSpmmMulOut(out, x, edge, indptr, indices, shape, api);
    SpmmProofScope proofs(out.has_value());
    CheckSpmmCsr(indptr, indices, shape, api);
    uint32_t blocks = 0;
    uint64_t ubBytes = GetSpmmMulPlatform(shape, x.element_size(), blocks, api);
    return LaunchSpmmMul(indptr, indices, x, edge, out, shape, blocks, ubBytes,
                         launch, batchLaunch);
}

#endif  // OPSGNN_ENABLE_SPMM_HOST

#ifdef OPSGNN_ENABLE_SPMM_KERNEL

// Fused CSR SpMM for op=mul, reduce=sum:
//   out[dst, :] = sum_{e in N(dst)} x[src_e, :] * w[e, :]
//
// FP16 follows the DGL two-stage numerics: the per-edge product is computed in
// FP32, rounded back to FP16, then accumulated in FP32 and rounded once on
// store. FP32 multiplies and accumulates directly.
template <typename DType>
class SpmmMulSumKernel {
public:
    __aicore__ inline void Init(GM_ADDR featureData, GM_ADDR edgeData,
        GM_ADDR outputData, GM_ADDR indptrData, GM_ADDR indicesData,
        GM_ADDR rowSplitData, uint32_t numDstRows, uint32_t numSrcRows,
        uint32_t featureDim, uint32_t nonZeroCount, uint32_t ubBytes,
        AscendC::TPipe* pipe)
    {
        Init(featureData, edgeData, outputData, indptrData, indicesData,
             rowSplitData, numDstRows, numSrcRows, featureDim, nonZeroCount, 1,
             ubBytes, pipe);
    }

    __aicore__ inline void Init(GM_ADDR featureData, GM_ADDR edgeData,
        GM_ADDR outputData, GM_ADDR indptrData, GM_ADDR indicesData,
        GM_ADDR rowSplitData, uint32_t numDstRows, uint32_t numSrcRows,
        uint32_t featureDim, uint32_t nonZeroCount, uint32_t batches,
        uint32_t ubBytes, AscendC::TPipe* pipe)
    {
        M = numDstRows;
        K = numSrcRows;
        N = featureDim;
        nnz = nonZeroCount;
        batchCount = batches;
        startRow = 0;
        localRowCount = 0;
        if (IsInvalidTiling(ubBytes) || !InitWorkRange(rowSplitData)) return;
        InitGlobalBuffers(featureData, edgeData, outputData, indptrData,
                          indicesData);
        InitLocalBuffers(ubBytes, pipe);
    }

    __aicore__ inline void Process()
    {
        uint32_t rowEnd = startRow + localRowCount;
        for (uint32_t row = startRow; row < rowEnd; ++row) {
            ProcessRow(row);
        }
    }

private:
    __aicore__ inline bool IsInvalidTiling(uint32_t ubBytes) const
    {
        if (ubBytes <= SPMM_UB_RESERVED || N == 0 || batchCount == 0 ||
            batchCount > 0xffffffffU / N) {
            return true;
        }
        const uint64_t rowBytes = SpmmMulAlignRowBytes(
            static_cast<uint64_t>(N) * sizeof(DType));
        if (rowBytes == 0 || rowBytes * SpmmMulRowUnits(sizeof(DType)) >
                                 ubBytes - SPMM_UB_RESERVED) {
            return true;
        }
        const uint32_t rowElements = batchCount * N;
        return K > 0xffffffffU / rowElements ||
               M > 0xffffffffU / rowElements || M == 0xffffffffU ||
               nnz > 0xffffffffU / rowElements;
    }

    __aicore__ inline bool InitWorkRange(GM_ADDR rowSplitData)
    {
        uint32_t block = AscendC::GetBlockIdx();
        uint32_t blocks = AscendC::GetBlockNum();
        rowSplitGm.SetGlobalBuffer((__gm__ uint32_t*)rowSplitData, blocks + 1);
        startRow = rowSplitGm.GetValue(block);
        uint32_t endRow = rowSplitGm.GetValue(block + 1);
        if (endRow < startRow || endRow > M) return false;
        localRowCount = endRow - startRow;
        return true;
    }

    __aicore__ inline void InitGlobalBuffers(GM_ADDR featureData,
        GM_ADDR edgeData, GM_ADDR outputData, GM_ADDR indptrData,
        GM_ADDR indicesData)
    {
        const uint32_t inputSize = K * batchCount * N;
        const uint32_t edgeSize = nnz * batchCount * N;
        const uint32_t outputSize = M * batchCount * N;
        featureGm.SetGlobalBuffer((__gm__ DType*)featureData, inputSize);
        edgeGm.SetGlobalBuffer((__gm__ DType*)edgeData, edgeSize);
        outputGm.SetGlobalBuffer((__gm__ DType*)outputData, outputSize);
        indptrGm.SetGlobalBuffer((__gm__ uint32_t*)indptrData, M + 1);
        indicesGm.SetGlobalBuffer((__gm__ uint32_t*)indicesData, nnz);
    }

    __aicore__ inline void InitLocalBuffers(uint32_t ubBytes,
                                            AscendC::TPipe* pipe)
    {
        rowBytes = N * sizeof(DType);
        rowAlignedBytes = static_cast<uint32_t>(SpmmMulAlignRowBytes(rowBytes));
        rowAlignedElems = rowAlignedBytes / sizeof(DType);
        rightPadding = rowAlignedElems - N;

        const uint32_t rowF32Bytes =
            static_cast<uint32_t>(SpmmMulAlignRowBytes(static_cast<uint64_t>(N) * sizeof(float)));
        uint32_t fixed = SPMM_BUFFER_NUM * rowAlignedBytes + 3 * rowF32Bytes;
        if constexpr (sizeof(DType) == 2) {
            fixed += rowAlignedBytes;  // FP16 product staging buffer
        }
        const uint32_t perEdge = 2 * SPMM_BUFFER_NUM * rowAlignedBytes;
        const uint32_t available = ubBytes - SPMM_UB_RESERVED;
        const uint32_t remaining = available > fixed ? available - fixed : 0;
        edgeBatchSize = remaining / perEdge;
        if (edgeBatchSize == 0) {
            localRowCount = 0;
            return;
        }
        pipe->InitBuffer(outQueue, SPMM_BUFFER_NUM, rowAlignedBytes);
        pipe->InitBuffer(featureQueue, SPMM_BUFFER_NUM,
                         edgeBatchSize * rowAlignedBytes);
        pipe->InitBuffer(edgeQueue, SPMM_BUFFER_NUM,
                         edgeBatchSize * rowAlignedBytes);
        pipe->InitBuffer(accumF32Buf, rowF32Bytes);
        pipe->InitBuffer(lhsF32Buf, rowF32Bytes);
        pipe->InitBuffer(rhsF32Buf, rowF32Bytes);
        if constexpr (sizeof(DType) == 2) {
            pipe->InitBuffer(productBuf, rowAlignedBytes);
        }
    }

    __aicore__ inline void ProcessRow(uint32_t row)
    {
        const uint32_t begin = indptrGm.GetValue(row);
        const uint32_t end = indptrGm.GetValue(row + 1);
        for (uint32_t batch = 0; batch < batchCount; ++batch) {
            if constexpr (std::is_same<DType, float>::value) {
                AscendC::LocalTensor<float> accum = outQueue.AllocTensor<float>();
                AscendC::Duplicate<float>(accum, 0.0f, rowAlignedElems);
                for (uint32_t edge = begin; edge < end; edge += edgeBatchSize) {
                    const uint32_t count = edgeBatchSize < end - edge ?
                                           edgeBatchSize : end - edge;
                    CopyIn(edge, count, batch);
                    Compute(accum, count);
                }
                outQueue.EnQue(accum);
                CopyOut(row, batch);
            } else {
                AscendC::LocalTensor<float> accum = accumF32Buf.Get<float>();
                AscendC::Duplicate<float>(accum, 0.0f, rowAlignedElems);
                for (uint32_t edge = begin; edge < end; edge += edgeBatchSize) {
                    const uint32_t count = edgeBatchSize < end - edge ?
                                           edgeBatchSize : end - edge;
                    CopyIn(edge, count, batch);
                    Compute(accum, count);
                }
                AscendC::LocalTensor<DType> result = outQueue.AllocTensor<DType>();
                AscendC::Cast<DType, float>(result, accum,
                                            AscendC::RoundMode::CAST_ROUND, N);
                outQueue.EnQue(result);
                CopyOut(row, batch);
            }
        }
    }

    __aicore__ inline void CopyIn(uint32_t edgeStart, uint32_t count,
                                  uint32_t batch)
    {
        AscendC::LocalTensor<DType> features = featureQueue.AllocTensor<DType>();
        AscendC::LocalTensor<DType> edges = edgeQueue.AllocTensor<DType>();
        AscendC::DataCopyExtParams copy = {1, rowBytes, 0, 0, 0};
        AscendC::DataCopyPadExtParams<DType> pad = {
            true, 0, static_cast<uint8_t>(rightPadding), DType(0.0f)};
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t source = indicesGm.GetValue(edgeStart + i);
            const uint32_t featureOffset = (source * batchCount + batch) * N;
            AscendC::DataCopyPad<DType>(features[i * rowAlignedElems],
                                        featureGm[featureOffset], copy, pad);
            const uint32_t edgeOffset = ((edgeStart + i) * batchCount + batch) * N;
            AscendC::DataCopyPad<DType>(edges[i * rowAlignedElems],
                                        edgeGm[edgeOffset], copy, pad);
        }
        featureQueue.EnQue(features);
        edgeQueue.EnQue(edges);
    }

    __aicore__ inline void Compute(AscendC::LocalTensor<float>& accum,
                                   uint32_t count)
    {
        AscendC::LocalTensor<DType> features = featureQueue.DeQue<DType>();
        AscendC::LocalTensor<DType> edges = edgeQueue.DeQue<DType>();
        AscendC::LocalTensor<float> lhsF32 = lhsF32Buf.Get<float>();
        AscendC::LocalTensor<float> rhsF32 = rhsF32Buf.Get<float>();
        for (uint32_t i = 0; i < count; ++i) {
            if constexpr (sizeof(DType) == 2) {
                AscendC::Cast<float, DType>(lhsF32, features[i * rowAlignedElems],
                                            AscendC::RoundMode::CAST_NONE, N);
                AscendC::Cast<float, DType>(rhsF32, edges[i * rowAlignedElems],
                                            AscendC::RoundMode::CAST_NONE, N);
                AscendC::Mul<float>(lhsF32, lhsF32, rhsF32, N);
                AscendC::LocalTensor<DType> product = productBuf.Get<DType>();
                AscendC::Cast<DType, float>(product, lhsF32,
                                            AscendC::RoundMode::CAST_ROUND, N);
                AscendC::Cast<float, DType>(rhsF32, product,
                                            AscendC::RoundMode::CAST_NONE, N);
                AscendC::Add<float>(accum, accum, rhsF32, N);
            } else {
                AscendC::Mul<float>(lhsF32, features[i * rowAlignedElems],
                                    edges[i * rowAlignedElems], N);
                AscendC::Add<float>(accum, accum, lhsF32, N);
            }
        }
        featureQueue.FreeTensor(features);
        edgeQueue.FreeTensor(edges);
    }

    __aicore__ inline void CopyOut(uint32_t row, uint32_t batch)
    {
        AscendC::LocalTensor<DType> accum = outQueue.DeQue<DType>();
        AscendC::DataCopyExtParams copy = {1, rowBytes, 0, 0, 0};
        const uint32_t offset = (row * batchCount + batch) * N;
        AscendC::DataCopyPad<DType>(outputGm[offset], accum, copy);
        outQueue.FreeTensor(accum);
    }

    uint32_t M = 0, K = 0, N = 0, nnz = 0, batchCount = 1;
    uint32_t startRow = 0, localRowCount = 0, edgeBatchSize = 0;
    uint32_t rowBytes = 0, rowAlignedBytes = 0, rowAlignedElems = 0;
    uint32_t rightPadding = 0;
    AscendC::TQue<AscendC::TPosition::VECOUT, SPMM_BUFFER_NUM> outQueue;
    AscendC::TQue<AscendC::TPosition::VECIN, SPMM_BUFFER_NUM> featureQueue;
    AscendC::TQue<AscendC::TPosition::VECIN, SPMM_BUFFER_NUM> edgeQueue;
    AscendC::TBuf<AscendC::TPosition::VECCALC> accumF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> lhsF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> rhsF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> productBuf;
    AscendC::GlobalTensor<DType> featureGm, edgeGm, outputGm;
    AscendC::GlobalTensor<uint32_t> indptrGm, indicesGm, rowSplitGm;
};

template <typename DType>
using BspmmMulSumKernel = SpmmMulSumKernel<DType>;

#endif  // OPSGNN_ENABLE_SPMM_KERNEL

}  // namespace sparse
}  // namespace ops_gnn

#ifdef OPSGNN_ENABLE_SPMM_KERNEL

#define OPSGNN_DEFINE_SPMM_MUL_KERNEL(functionName)                         \
extern "C" __global__ __aicore__ void functionName(                       \
    GM_ADDR featureData, GM_ADDR edgeData, GM_ADDR outputData,            \
    GM_ADDR indptrData, GM_ADDR indicesData, GM_ADDR rowSplitData,        \
    uint32_t numDstRows, uint32_t numSrcRows, uint32_t featureDim,        \
    uint32_t nonZeroCount, uint32_t ubBytes, uint32_t dtype)              \
{                                                                          \
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                        \
    AscendC::TPipe pipe;                                                   \
    if (dtype == 0) {                                                      \
        ops_gnn::sparse::SpmmMulSumKernel<float> processor;                \
        processor.Init(featureData, edgeData, outputData, indptrData,      \
                       indicesData, rowSplitData, numDstRows, numSrcRows,  \
                       featureDim, nonZeroCount, ubBytes, &pipe);          \
        processor.Process();                                               \
    } else {                                                               \
        ops_gnn::sparse::SpmmMulSumKernel<half> processor;                 \
        processor.Init(featureData, edgeData, outputData, indptrData,      \
                       indicesData, rowSplitData, numDstRows, numSrcRows,  \
                       featureDim, nonZeroCount, ubBytes, &pipe);          \
        processor.Process();                                               \
    }                                                                      \
}

#define OPSGNN_DEFINE_BSPMM_MUL_KERNEL(functionName)                       \
extern "C" __global__ __aicore__ void functionName(                       \
    GM_ADDR featureData, GM_ADDR edgeData, GM_ADDR outputData,            \
    GM_ADDR indptrData, GM_ADDR indicesData, GM_ADDR rowSplitData,        \
    uint32_t numDstRows, uint32_t numSrcRows, uint32_t featureDim,        \
    uint32_t nonZeroCount, uint32_t batchCount, uint32_t ubBytes,         \
    uint32_t dtype)                                                       \
{                                                                          \
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                        \
    AscendC::TPipe pipe;                                                   \
    if (dtype == 0) {                                                      \
        ops_gnn::sparse::BspmmMulSumKernel<float> processor;               \
        processor.Init(featureData, edgeData, outputData, indptrData,      \
                       indicesData, rowSplitData, numDstRows, numSrcRows,  \
                       featureDim, nonZeroCount, batchCount, ubBytes,      \
                       &pipe);                                             \
        processor.Process();                                               \
    } else {                                                               \
        ops_gnn::sparse::BspmmMulSumKernel<half> processor;                \
        processor.Init(featureData, edgeData, outputData, indptrData,      \
                       indicesData, rowSplitData, numDstRows, numSrcRows,  \
                       featureDim, nonZeroCount, batchCount, ubBytes,      \
                       &pipe);                                             \
        processor.Process();                                               \
    }                                                                      \
}

#endif  // OPSGNN_ENABLE_SPMM_KERNEL

#endif  // OPS_GNN_SPARSE_COMMON_SPMM_MUL_UTILS_H

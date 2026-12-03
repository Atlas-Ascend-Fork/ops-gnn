/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Host pipeline of heterogeneous CSR SpMM.
//
// The caller concatenates the per-relation CSR blocks (edge-type-major) and
// passes the relation/output/node boundaries separately. This file validates
// the metadata, schedules one device launch, and returns the concatenated
// output. The small metadata tensors are copied to the host once and validated
// there; the edge ids are range-reduced per relation, so validation allocates no
// tensor whose length grows with the edge count.
#include "spmm_csr_hetero.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <acl/acl.h>
#include <c10/core/DeviceGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include "tiling/platform/platform_ascendc.h"

#include "spmm_csr_hetero/op_kernel/common/spmm_csr_hetero_common.h"

#ifdef OPSGNN_DAV_2201
#include "common/spmm/host_proof_cache.h"
#endif

namespace opsgnn {
namespace {

using at::Tensor;

int32_t MessageCode(const std::string& op, const char* api)
{
    if (op == "copy_lhs") return HETERO_MSG_COPY_LHS;
    if (op == "copy_rhs") return HETERO_MSG_COPY_RHS;
    if (op == "add") return HETERO_MSG_ADD;
    if (op == "sub") return HETERO_MSG_SUB;
    if (op == "mul") return HETERO_MSG_MUL;
    if (op == "div") return HETERO_MSG_DIV;
    TORCH_CHECK(false, api, ": op must be copy_lhs, copy_rhs, add, sub, mul or div");
    return HETERO_MSG_COPY_LHS;
}

int32_t ReduceCode(const std::string& reduce, const char* api)
{
    if (reduce == "sum") return HETERO_REDUCE_SUM;
    if (reduce == "mean") return HETERO_REDUCE_MEAN;
    if (reduce == "min") return HETERO_REDUCE_MIN;
    if (reduce == "max") return HETERO_REDUCE_MAX;
    TORCH_CHECK(false, api, ": reduce must be sum, mean, min or max");
    return HETERO_REDUCE_SUM;
}

bool IsBinary(int32_t message)
{
    return message != HETERO_MSG_COPY_LHS && message != HETERO_MSG_COPY_RHS;
}

void CheckFeature(const Tensor& value, const char* api)
{
    TORCH_CHECK(value.defined() && value.device().type() == c10::DeviceType::PrivateUse1,
                api, ": features must be NPU tensors");
    TORCH_CHECK(value.dim() == 1 || value.dim() == 2,
                api, ": features must be one- or two-dimensional");
    TORCH_CHECK(value.scalar_type() == at::kHalf || value.scalar_type() == at::kFloat,
                api, ": features must use float16 or float32");
    TORCH_CHECK(!value.requires_grad(), api, ": autograd is not supported");
}

// Every index tensor must live on the feature device and share the dtype of
// ``indptr``; the index dtype is therefore independent of the feature dtype.
void CheckIndex(const Tensor& value, const Tensor& indptr, const char* name, const char* api)
{
    TORCH_CHECK(value.defined() && value.device().type() == c10::DeviceType::PrivateUse1,
                api, ": ", name, " must be an NPU tensor");
    TORCH_CHECK(value.device() == indptr.device(), api,
                ": all index tensors must be on the same NPU");
    TORCH_CHECK(value.dim() == 1, api, ": ", name, " must be one-dimensional");
    TORCH_CHECK(value.scalar_type() == at::kInt || value.scalar_type() == at::kLong,
                api, ": ", name, " must be int32 or int64");
    TORCH_CHECK(value.scalar_type() == indptr.scalar_type(), api,
                ": all index tensors must share one dtype");
}

std::vector<int64_t> HostValues(const Tensor& host)
{
    std::vector<int64_t> result(static_cast<size_t>(host.numel()));
    if (host.scalar_type() == at::kInt) {
        const int32_t* data = host.data_ptr<int32_t>();
        for (size_t i = 0; i < result.size(); ++i) result[i] = data[i];
    } else {
        const int64_t* data = host.data_ptr<int64_t>();
        for (size_t i = 0; i < result.size(); ++i) result[i] = data[i];
    }
    return result;
}

// The metadata a kernel launch needs on the host. ``hasRange`` tells whether the
// edge id range travelled with it, which only happens when the source ids are
// read at all.
struct CsrMetadata {
    std::vector<int64_t> indptr;
    std::vector<int64_t> relPtr;
    std::vector<int64_t> dstPtr;
    std::vector<int64_t> nodePtr;
    std::vector<int64_t> srcType;
    bool hasRange = false;
    int64_t edgeMin = 0;
    int64_t edgeMax = 0;
};

// Copy every small metadata tensor, and the edge id range when it is needed, with
// one device round trip. Validating each tensor separately would pay one
// synchronisation per tensor, which costs more than the validation itself. The
// range reduction shares the same trip, so it adds no synchronisation either.
CsrMetadata ReadMetadata(const Tensor& indptr, const Tensor& indices,
                         const Tensor& relPtr, const Tensor& dstPtr,
                         const Tensor& nodePtr, const Tensor& relSrcType,
                         bool checkIndices)
{
    const auto dtype = indptr.scalar_type();
    const bool withRange = checkIndices && indices.numel() > 0;
    std::vector<Tensor> parts{indptr, relPtr, dstPtr, nodePtr, relSrcType};
    if (withRange) {
        parts.push_back(indices.min().to(dtype).reshape({1}));
        parts.push_back(indices.max().to(dtype).reshape({1}));
    }
    const std::vector<int64_t> packed =
        HostValues(torch::cat(parts).to(torch::kCPU).contiguous());

    CsrMetadata meta;
    std::vector<int64_t>* targets[5] = {&meta.indptr, &meta.relPtr, &meta.dstPtr,
                                        &meta.nodePtr, &meta.srcType};
    size_t offset = 0;
    for (size_t part = 0; part < 5; ++part) {
        const size_t count = static_cast<size_t>(parts[part].numel());
        targets[part]->assign(packed.begin() + static_cast<ptrdiff_t>(offset),
                              packed.begin() + static_cast<ptrdiff_t>(offset + count));
        offset += count;
    }
    if (withRange) {
        meta.hasRange = true;
        meta.edgeMin = packed[offset];
        meta.edgeMax = packed[offset + 1];
    }
    return meta;
}

// Validate the per-relation row pointer blocks on the host. ``indptr`` holds
// dst_cnt_r + 1 pointers per relation, so its size is the output rows plus the
// relation count and one host copy is cheap.
//
// Relation r owns the pointer block [dst_ptr[r] + r, dst_ptr[r + 1] + r] inside
// ``indptr`` (its dst_cnt_r + 1 local offsets, so the block starts at zero and
// ends at the relation's edge count) and the edge window
// [rel_ptr[r], rel_ptr[r + 1]) inside ``indices``.
void CheckCsrPointers(const CsrMetadata& meta, int64_t edges, const char* api)
{
    const std::vector<int64_t>& indptrHost = meta.indptr;
    const std::vector<int64_t>& relPtr = meta.relPtr;
    const std::vector<int64_t>& dstPtr = meta.dstPtr;
    const int64_t relations = static_cast<int64_t>(relPtr.size()) - 1;
    for (int64_t r = 0; r < relations; ++r) {
        const int64_t begin = dstPtr[r] + r;
        const int64_t end = dstPtr[r + 1] + r;
        const int64_t count = relPtr[r + 1] - relPtr[r];
        TORCH_CHECK(indptrHost[static_cast<size_t>(begin)] == 0, api,
                    ": every relation's indptr block must start at zero");
        TORCH_CHECK(indptrHost[static_cast<size_t>(end)] == count, api,
                    ": every relation's indptr block must end at its edge count");
        // Inside one relation the pointers must be non-decreasing and stay
        // within the relation's own edge window.
        int64_t previous = 0;
        for (int64_t offset = 0; offset < end - begin; ++offset) {
            const int64_t value = indptrHost[static_cast<size_t>(begin + offset)];
            TORCH_CHECK(value >= previous && value <= count, api,
                        ": indptr must be non-decreasing inside every relation and "
                        "stay within the relation's edge range");
            previous = value;
        }
        TORCH_CHECK(count <= edges, api,
                    ": indptr values must stay within the relation's edge range");
    }
}

// Validate the local source ids. A single relation covers the whole ``indices``
// tensor, so one range reduction is exact; with several relations the window of
// each relation is reduced on its own. Both paths avoid building one bound per
// edge, which is the dominant cost of a fully general formulation.
const char kSourceRangeMessage[] =
    ": indices must be local source ids inside [0, src_nodes) of their "
    "relation's source node type";

void CheckCsrSources(const Tensor& indices, const CsrMetadata& meta, const char* api)
{
    if (!meta.hasRange || meta.srcType.empty()) return;
    TORCH_CHECK(meta.nodePtr.size() >= 2, api,
                ": a graph with edges needs at least one source node type");
    const std::vector<int64_t>& relPtr = meta.relPtr;
    const std::vector<int64_t>& nodePtr = meta.nodePtr;
    const std::vector<int64_t>& relSrcType = meta.srcType;
    const int64_t relations = static_cast<int64_t>(relSrcType.size());
    std::vector<int64_t> bounds(static_cast<size_t>(relations));
    bool uniform = true;
    for (int64_t r = 0; r < relations; ++r) {
        bounds[static_cast<size_t>(r)] =
            nodePtr[relSrcType[r] + 1] - nodePtr[relSrcType[r]];
        uniform = uniform && bounds[static_cast<size_t>(r)] == bounds.front();
    }
    if (uniform) {
        // One bound covers every relation, so the id range that came with the
        // metadata decides the whole tensor.
        TORCH_CHECK(meta.edgeMin >= 0 && meta.edgeMax < bounds.front(), api,
                    kSourceRangeMessage);
        return;
    }
    // The relations have source types of different sizes, so each edge window
    // needs its own bound. The reductions of all windows are copied with one
    // round trip; no tensor grows with the edge count.
    std::vector<Tensor> parts;
    for (int64_t r = 0; r < relations; ++r) {
        const int64_t begin = relPtr[r];
        const int64_t count = relPtr[r + 1] - begin;
        if (count == 0) continue;
        const Tensor window = indices.slice(0, begin, begin + count);
        parts.push_back(window.min().reshape({1}));
        parts.push_back(window.max().reshape({1}));
    }
    if (parts.empty()) return;
    const std::vector<int64_t> ranges =
        HostValues(torch::cat(parts).to(torch::kCPU).contiguous());
    size_t part = 0;
    for (int64_t r = 0; r < relations; ++r) {
        const int64_t begin = relPtr[r];
        if (relPtr[r + 1] == begin) continue;
        TORCH_CHECK(ranges[part] >= 0 &&
                        ranges[part + 1] < bounds[static_cast<size_t>(r)],
                    api, kSourceRangeMessage);
        part += 2;
    }
}

void CheckOut(const std::optional<Tensor>& out, const Tensor& reference,
              const std::vector<int64_t>& outShape, const Tensor& indptr,
              const Tensor& indices, const Tensor& relPtr, const Tensor& dstPtr,
              const Tensor& nodePtr, const Tensor& relSrcType,
              const std::optional<Tensor>& lhs, const std::optional<Tensor>& rhs,
              const char* api)
{
    if (!out) return;
    TORCH_CHECK(out->defined() && out->is_contiguous() && !out->requires_grad(), api,
                ": out must be contiguous and must not require gradients");
    TORCH_CHECK(out->device() == reference.device() &&
                    out->scalar_type() == reference.scalar_type() &&
                    out->sizes().vec() == outShape,
                api, ": out must match the output shape, dtype and device");
    TORCH_CHECK(!out->is_alias_of(indptr) && !out->is_alias_of(indices) &&
                    !out->is_alias_of(relPtr) && !out->is_alias_of(dstPtr) &&
                    !out->is_alias_of(nodePtr) && !out->is_alias_of(relSrcType) &&
                    (!lhs || !out->is_alias_of(*lhs)) && (!rhs || !out->is_alias_of(*rhs)),
                api, ": out must not alias any input storage");
}

// ``x`` and ``rhs`` have to follow the message operator: copy_lhs reads node
// features, copy_rhs reads edge features and a binary message reads both.
void CheckOperands(int32_t message, const std::string& op,
                   const std::optional<Tensor>& x, const std::optional<Tensor>& rhs,
                   const char* api)
{
    if (message == HETERO_MSG_COPY_LHS) {
        TORCH_CHECK(x.has_value() && !rhs.has_value(), api,
                    ": copy_lhs requires x and does not accept rhs");
        return;
    }
    if (message == HETERO_MSG_COPY_RHS) {
        TORCH_CHECK(!x.has_value() && rhs.has_value(), api,
                    ": copy_rhs requires edge features through rhs");
        return;
    }
    TORCH_CHECK(x.has_value() && rhs.has_value(), api, ": ", op,
                " requires both x and rhs");
}

// Feature extent and rank of the operand pair; a one-dimensional operand
// contributes a single feature column.
struct FeatureLayout {
    int64_t features;
    int64_t featureRank;
};

FeatureLayout CheckFeaturePair(const std::optional<Tensor>& x,
                               const std::optional<Tensor>& rhs,
                               const Tensor& reference, const char* api)
{
    CheckFeature(reference, api);
    if (x) CheckFeature(*x, api);
    if (rhs) CheckFeature(*rhs, api);
    TORCH_CHECK(!x || !rhs || x->scalar_type() == rhs->scalar_type(), api,
                ": x and rhs must use the same dtype");
    TORCH_CHECK((!x || x->device() == reference.device()) &&
                    (!rhs || rhs->device() == reference.device()),
                api, ": all inputs must be on the same NPU");
    const int64_t lhsFeatures = x ? (x->dim() == 2 ? x->size(1) : 1)
                                  : (rhs->dim() == 2 ? rhs->size(1) : 1);
    const int64_t rhsFeatures = rhs ? (rhs->dim() == 2 ? rhs->size(1) : 1) : lhsFeatures;
    TORCH_CHECK(lhsFeatures == rhsFeatures, api,
                ": x and rhs must share the feature extent");
    const int64_t rank = std::max(x ? x->dim() : 1, rhs ? rhs->dim() : 1) - 1;
    return FeatureLayout{lhsFeatures, rank};
}

void CheckEmptyValue(int32_t reduceCode, double empty, const char* api)
{
    TORCH_CHECK(empty == 0.0 ||
                    ((reduceCode == HETERO_REDUCE_MAX || reduceCode == HETERO_REDUCE_MIN) &&
                     std::isinf(empty)),
                api, ": empty_value must be 0, inf or -inf and is only supported for "
                     "reduce max or min");
}

// Shape contract of the six index tensors: one-dimensional, same device and
// dtype, and one boundary per relation plus the closing one.
void CheckIndexTensors(const Tensor& indptr, const Tensor& indices, const Tensor& relPtr,
                       const Tensor& dstPtr, const Tensor& nodePtr, const Tensor& relSrcType,
                       const Tensor& reference, const char* api)
{
    TORCH_CHECK(indptr.defined() && indptr.device().type() == c10::DeviceType::PrivateUse1,
                api, ": indptr must be an NPU tensor");
    TORCH_CHECK(indptr.device() == reference.device(), api,
                ": all index tensors must live on the feature NPU");
    TORCH_CHECK(indptr.dim() == 1, api, ": indptr must be one-dimensional");
    TORCH_CHECK(indptr.scalar_type() == at::kInt || indptr.scalar_type() == at::kLong,
                api, ": indptr must be int32 or int64");
    CheckIndex(indices, indptr, "indices", api);
    CheckIndex(relPtr, indptr, "rel_ptr", api);
    CheckIndex(dstPtr, indptr, "dst_ptr", api);
    CheckIndex(nodePtr, indptr, "node_ptr", api);
    CheckIndex(relSrcType, indptr, "rel_src_type", api);
    const int64_t relations = relSrcType.numel();
    TORCH_CHECK(relPtr.numel() == relations + 1, api,
                ": rel_ptr must hold R + 1 boundaries");
    TORCH_CHECK(dstPtr.numel() == relations + 1, api,
                ": dst_ptr must hold R + 1 boundaries");
    TORCH_CHECK(nodePtr.numel() >= 1, api, ": node_ptr must hold T + 1 boundaries");
}

// Endpoints of the concatenated layout: both boundaries start at zero, the edges
// are fully covered and the pointer array holds dst_cnt_r + 1 slots per relation.
void CheckLayoutEnds(const CsrMetadata& meta, int64_t rows, int64_t edges,
                     int64_t relations, const Tensor& indptr, const char* api)
{
    TORCH_CHECK(relations > 0 || rows == 0, api,
                ": a graph with output rows needs at least one relation");
    TORCH_CHECK(meta.relPtr.front() == 0 && meta.dstPtr.front() == 0, api,
                ": rel_ptr and dst_ptr must start at zero");
    TORCH_CHECK(meta.relPtr.back() == edges, api,
                ": rel_ptr[-1] must equal indices.numel()");
    TORCH_CHECK(indptr.numel() == rows + relations, api,
                ": indptr must hold dst_cnt_r + 1 pointers per relation");
}

void CheckRelationBoundaries(const CsrMetadata& meta, int64_t nodes, const char* api)
{
    const std::vector<int64_t>& relPtr = meta.relPtr;
    const std::vector<int64_t>& dstPtr = meta.dstPtr;
    const std::vector<int64_t>& srcType = meta.srcType;
    for (size_t r = 0; r < srcType.size(); ++r) {
        TORCH_CHECK(relPtr[r] <= relPtr[r + 1], api,
                    ": rel_ptr must be non-decreasing");
        TORCH_CHECK(dstPtr[r] <= dstPtr[r + 1], api,
                    ": dst_ptr must be non-decreasing");
        TORCH_CHECK(0 <= srcType[r] && srcType[r] < nodes, api,
                    ": rel_src_type values must index node types");
    }
}

void CheckNodeBoundaries(const CsrMetadata& meta, int64_t nodes,
                         const std::optional<Tensor>& x, const char* api)
{
    const std::vector<int64_t>& nodePtr = meta.nodePtr;
    for (int64_t t = 0; t < nodes; ++t) {
        TORCH_CHECK(nodePtr[t] >= 0 && nodePtr[t] <= nodePtr[t + 1], api,
                    ": node_ptr must be nonnegative and non-decreasing");
    }
    if (x) {
        TORCH_CHECK(nodePtr.back() == x->size(0), api,
                    ": node_ptr[-1] must equal x.size(0)");
    }
}

// A binary message pairs one node feature row with one edge feature row, so the
// edge side has to cover every edge exactly once.
void CheckMessageRows(int32_t message, bool binary, const std::optional<Tensor>& rhs,
                      int64_t edges, const char* api)
{
    if (binary) {
        TORCH_CHECK(rhs->size(0) == edges, api,
                    ": rhs.size(0) must equal indices.numel()");
    }
    if (message == HETERO_MSG_COPY_RHS) {
        TORCH_CHECK(rhs->size(0) == edges, api,
                    ": copy_rhs requires one feature row per edge");
    }
}

void CheckDimensionLimits(int64_t rows, int64_t nodes, int64_t edges, int64_t relations,
                          int64_t features, const std::optional<Tensor>& x, const char* api)
{
    const int64_t featureRows = x ? x->size(0) : edges;
    const int64_t limit = std::numeric_limits<uint32_t>::max();
    TORCH_CHECK(featureRows <= limit && edges <= limit && rows <= limit &&
                    nodes <= limit && relations <= limit,
                api, ": dimensions exceed uint32 limits");
    TORCH_CHECK(features <= std::numeric_limits<int64_t>::max() / std::max<int64_t>(1, rows),
                api, ": output size exceeds int64 limits");
#ifdef OPSGNN_DAV_2201
    // The arch22 buffers and DataCopy offsets are uint32 element offsets.
    const uint64_t elementLimit = std::numeric_limits<uint32_t>::max();
    TORCH_CHECK(static_cast<uint64_t>(rows) * static_cast<uint64_t>(features) <= elementLimit &&
                    static_cast<uint64_t>(featureRows) * static_cast<uint64_t>(features) <=
                        elementLimit &&
                    static_cast<uint64_t>(edges) * static_cast<uint64_t>(features) <= elementLimit,
                api, ": element offsets exceed uint32 limits");
#endif
}

uint32_t CoreCount(const char* api)
{
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform != nullptr, api, ": platform information unavailable");
    const uint32_t cores = platform->GetCoreNumAiv();
    TORCH_CHECK(cores > 0, api, ": no AIV cores available");
    return cores;
}

// Bytes of on-chip buffer the arch22 kernel may use. The SIMT build sizes its
// buffers per thread and ignores the value.
uint32_t UbBudget(const Tensor& reference, int64_t features, bool binary,
                  int32_t reduceCode, const char* api)
{
#ifdef OPSGNN_DAV_2201
    uint64_t ubCapacity = 0;
    platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreMemSize(
        platform_ascendc::CoreMemType::UB, ubCapacity);
    const uint64_t elementBytes = reference.element_size();
    const uint64_t rowBytes = static_cast<uint64_t>(features) * elementBytes;
    const uint64_t rowAligned = (rowBytes + 31) / 32 * 32;
    uint64_t fixed = 2 * rowAligned + (binary ? 2 * rowAligned : 0);
    if (elementBytes == 2) {
        fixed += 3 * (rowAligned / elementBytes * sizeof(float));
    }
    if (reduceCode == HETERO_REDUCE_MEAN) {
        fixed += rowAligned / elementBytes * sizeof(float);
    }
    TORCH_CHECK(ubCapacity > 2048 && fixed + 2 * rowAligned <= ubCapacity - 2048,
                api, ": feature_dim exceeds UB capacity");
    return static_cast<uint32_t>(std::min<uint64_t>(ubCapacity,
                                                    std::numeric_limits<uint32_t>::max()));
#else
    (void)reference;
    (void)features;
    (void)binary;
    (void)reduceCode;
    (void)api;
    return 0;
#endif
}

// The arch22 min/max kernel repairs NaN message-by-message, which only pays off
// when a feature operand actually holds one.
uint32_t NanRepairFlags(const Tensor& lhs, const Tensor& edge, bool binary, int32_t reduceCode)
{
#ifdef OPSGNN_DAV_2201
    if (reduceCode == HETERO_REDUCE_MAX || reduceCode == HETERO_REDUCE_MIN) {
        const bool hasNan = ops_gnn::sparse::CachedHasNan(lhs) ||
                            (binary && ops_gnn::sparse::CachedHasNan(edge));
        return hasNan ? 1U : 0U;
    }
#else
    (void)lhs;
    (void)edge;
    (void)binary;
    (void)reduceCode;
#endif
    return 0;
}

SpmmCsrHeteroTiling MakeTiling(int64_t rows, int64_t features, double empty,
                               int32_t message, int32_t reduceCode, int64_t relations)
{
    SpmmCsrHeteroTiling tiling{};
    tiling.rows = rows;
    tiling.features = features;
    tiling.emptyValue = static_cast<float>(empty);
    tiling.message = message;
    tiling.reduce = reduceCode;
    tiling.relations = relations;
    return tiling;
}

// Everything the validation derives for one call.
struct HeteroCall {
    int32_t message;
    int32_t reduceCode;
    bool binary;
    FeatureLayout layout;
    double empty;
    int64_t rows;
    int64_t nodes;
    int64_t edges;
    int64_t featureRows;
    int64_t relations;
};

HeteroCall ValidateCall(const Tensor& indptr, const Tensor& indices,
                        const std::optional<Tensor>& x, const std::optional<Tensor>& rhs,
                        const Tensor& relPtr, const Tensor& dstPtr,
                        const Tensor& nodePtr, const Tensor& relSrcType,
                        int32_t message, int32_t reduceCode, double empty,
                        const Tensor& reference, const char* api)
{
    const bool binary = IsBinary(message);
    const FeatureLayout layout = CheckFeaturePair(x, rhs, reference, api);
    CheckEmptyValue(reduceCode, empty, api);
    CheckIndexTensors(indptr, indices, relPtr, dstPtr, nodePtr, relSrcType, reference, api);

    const int64_t relations = relSrcType.numel();
    const CsrMetadata meta = ReadMetadata(indptr, indices, relPtr, dstPtr, nodePtr,
                                          relSrcType, message != HETERO_MSG_COPY_RHS);
    const int64_t rows = meta.dstPtr.back();
    const int64_t nodes = nodePtr.numel() - 1;
    const int64_t edges = indices.numel();
    CheckLayoutEnds(meta, rows, edges, relations, indptr, api);
    CheckRelationBoundaries(meta, nodes, api);
    CheckNodeBoundaries(meta, nodes, x, api);
    CheckCsrPointers(meta, edges, api);
    CheckCsrSources(indices, meta, api);
    CheckMessageRows(message, binary, rhs, edges, api);
    CheckDimensionLimits(rows, nodes, edges, relations, layout.features, x, api);
    return HeteroCall{message, reduceCode, binary, layout, empty, rows, nodes, edges,
                      x ? x->size(0) : edges, relations};
}

// Contiguous views of the six index tensors and of the feature operands. The
// kernel requires contiguous buffers and these views must outlive the launch.
struct HeteroBuffers {
    Tensor indptr;
    Tensor indices;
    Tensor relPtr;
    Tensor dstPtr;
    Tensor nodePtr;
    Tensor relSrcType;
    Tensor lhs;
    Tensor edge;
};

HeteroBuffers MakeBuffers(const Tensor& indptr, const Tensor& indices, const Tensor& relPtr,
                          const Tensor& dstPtr, const Tensor& nodePtr,
                          const Tensor& relSrcType, const std::optional<Tensor>& x,
                          const std::optional<Tensor>& rhs, int32_t message)
{
    const bool copyRhs = message == HETERO_MSG_COPY_RHS;
    const Tensor lhs = copyRhs ? rhs->contiguous() : x->contiguous();
    const Tensor edge = IsBinary(message) ? rhs->contiguous() : Tensor();
    return HeteroBuffers{indptr.contiguous(), indices.contiguous(), relPtr.contiguous(),
                         dstPtr.contiguous(), nodePtr.contiguous(), relSrcType.contiguous(),
                         lhs, edge};
}

// Assemble the launch descriptor and schedule the segmented kernel.
aclError LaunchHetero(const HeteroBuffers& buffers, const Tensor& result,
                      const HeteroCall& call, void* stream)
{
    const uint32_t cores = CoreCount("spmm_csr_hetero");
    const uint32_t blocks = static_cast<uint32_t>(
        std::min<int64_t>(cores, std::max<int64_t>(call.rows, 1)));
    const uint32_t ubBytes = UbBudget(buffers.lhs, call.layout.features, call.binary,
                                      call.reduceCode, "spmm_csr_hetero");
    const uint32_t hasNan = NanRepairFlags(buffers.lhs, buffers.edge, call.binary,
                                           call.reduceCode);
    const int32_t indexType = buffers.indptr.scalar_type() == at::kInt ? HETERO_INDEX_INT32
                                                                      : HETERO_INDEX_INT64;
    const int32_t dtype = buffers.lhs.scalar_type() == at::kFloat ? HETERO_DTYPE_FP32
                                                                  : HETERO_DTYPE_FP16;
    const SpmmCsrHeteroTiling tiling =
        MakeTiling(call.rows, call.layout.features, call.empty, call.message,
                   call.reduceCode, call.relations);
    const SpmmCsrHeteroProblem problem{
        buffers.indptr.data_ptr(), buffers.indices.data_ptr(), buffers.relPtr.data_ptr(),
        buffers.dstPtr.data_ptr(), buffers.nodePtr.data_ptr(), buffers.relSrcType.data_ptr(),
        buffers.lhs.data_ptr(),
        buffers.edge.defined() ? buffers.edge.data_ptr() : nullptr, result.data_ptr(),
        tiling, indexType, dtype, static_cast<int32_t>(ubBytes),
        static_cast<uint32_t>(call.featureRows),
        static_cast<uint32_t>(call.binary ? call.edges : 0),
        static_cast<uint32_t>(call.edges), static_cast<uint32_t>(call.nodes), hasNan};
    return SpmmCsrHeteroLaunch(blocks, stream, problem);
}

}  // namespace

torch::Tensor SpmmCsrHetero(const torch::Tensor& indptr, const torch::Tensor& indices,
                            const std::optional<torch::Tensor>& x,
                            const torch::Tensor& relPtr, const torch::Tensor& dstPtr,
                            const torch::Tensor& nodePtr, const torch::Tensor& relSrcType,
                            const std::string& op, const std::string& reduce,
                            const std::optional<torch::Tensor>& out,
                            const std::optional<torch::Tensor>& rhs,
                            const std::optional<double>& emptyValue)
{
    const char* api = "spmm_csr_hetero";
    const int32_t message = MessageCode(op, api);
    const int32_t reduceCode = ReduceCode(reduce, api);
    CheckOperands(message, op, x, rhs, api);
    const Tensor& reference = x ? *x : *rhs;
    // Bind the device before the first device call: the metadata round trip below
    // is issued before the launch.
    const c10::DeviceGuard guard(reference.device());
    const double empty = emptyValue.value_or(0.0);
    const HeteroCall call = ValidateCall(indptr, indices, x, rhs, relPtr, dstPtr, nodePtr,
                                         relSrcType, message, reduceCode, empty,
                                         reference, api);

    const std::vector<int64_t> outShape =
        call.layout.featureRank == 0 ? std::vector<int64_t>{call.rows}
                                     : std::vector<int64_t>{call.rows, call.layout.features};
    CheckOut(out, reference, outShape, indptr, indices, relPtr, dstPtr, nodePtr,
             relSrcType, x, rhs, api);

    auto result = out ? *out : at::empty(outShape, reference.options());
    if (call.rows == 0 || call.layout.features == 0) return result;

    const HeteroBuffers buffers = MakeBuffers(indptr, indices, relPtr, dstPtr, nodePtr,
                                              relSrcType, x, rhs, message);
    auto stream = c10_npu::getCurrentNPUStream(reference.get_device()).stream();
    const aclError status = LaunchHetero(buffers, result, call, stream);
    TORCH_CHECK(status == ACL_SUCCESS, api, ": kernel launch failed, error code ",
                static_cast<int>(status));
    return result;
}

}  // namespace opsgnn

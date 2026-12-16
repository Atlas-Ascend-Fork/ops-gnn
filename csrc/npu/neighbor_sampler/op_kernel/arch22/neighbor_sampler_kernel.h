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

#include "kernel_operator.h"
#include "neighbor_sampler/op_kernel/arch22/neighbor_sampler_tiling.h"

namespace opsgnn {
namespace neighbor_sampler {

using namespace AscendC;

// SplitMix32-style avalanche over the per-center seed so adjacent rng_seed
// values (for example 0..31) do not share correlated high bits.
__aicore__ inline uint32_t MixSeed(uint32_t value)
{
    value ^= value >> 16;
    value *= 0x7feb352du;
    value ^= value >> 15;
    value *= 0x846ca68bu;
    value ^= value >> 16;
    return value;
}

__aicore__ inline uint32_t Xorshift32(uint32_t& state)
{
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

// Uniform integer in [0, n), n <= UINT32_MAX, using the high 32 bits of the
// 64-bit product to avoid modulo bias.
__aicore__ inline uint32_t RandBelow(uint32_t& state, uint32_t n)
{
    if (n == 0) {
        return 0;
    }
    const uint32_t value = Xorshift32(state);
    return static_cast<uint32_t>((static_cast<uint64_t>(value) * n) >> 32);
}

// AscendC forbids direct uint32->float casts in __aicore__ code; route through
// a signed int32 exactly like the CSR weighted sampler.
__aicore__ inline float RandUnit(uint32_t& state)
{
    const uint32_t value = Xorshift32(state);
    const int32_t signedValue = static_cast<int32_t>(value);
    const float shifted = static_cast<float>(signedValue);
    return (shifted + 2147483648.0f) / 4294967296.0f;
}

/**
 * Multi-hop homogeneous neighbor sampler (PyG `neighbor_sample` semantics).
 *
 * The graph is a CSR-like pair (rowptr, col): row `r` owns edges in
 * [rowptr[r], rowptr[r + 1]). `col[e]` is the node reached from `r` by edge
 * `e`. For every hop, the frontier is sampled in insertion order; sampled
 * neighbors are mapped to dense local ids in first-seen order. A single AIV
 * runs the ordered mapping and output compaction, which makes the result
 * independent of timing and deterministic for a fixed rngSeed.
 */
template <typename IdT>
class KernelNeighborSampler {
public:
    __aicore__ inline KernelNeighborSampler() {}

    __aicore__ inline void Init(
        GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR numNeighbors,
        GM_ADDR nodeTime, GM_ADDR edgeTime, GM_ADDR seedTime, GM_ADDR edgeWeight,
        GM_ADDR mapper, GM_ADDR outRow, GM_ADDR outCol, GM_ADDR outNode,
        GM_ADDR outEdge, GM_ADDR outNumNodes, GM_ADDR outNumEdges,
        const NeighborSamplerTiling& tiling)
    {
        tiling_ = tiling;
        rowptrGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(rowptr),
                                  static_cast<uint64_t>(tiling.numNodes) + 1);
        colGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(col),
                               static_cast<uint64_t>(tiling.numEdges));
        seedGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(seed),
                                static_cast<uint64_t>(tiling.seedCount));
        hopsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(numNeighbors),
                                static_cast<uint64_t>(tiling.numHops));
        mapperGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(mapper),
                                  static_cast<uint64_t>(tiling.mapSize));
        outRowGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(outRow),
                                  static_cast<uint64_t>(tiling.maxEdges));
        outColGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(outCol),
                                  static_cast<uint64_t>(tiling.maxEdges));
        const int64_t nodeStride = tiling.disjoint != 0 ? 2 : 1;
        outNodeGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(outNode),
                                   static_cast<uint64_t>(tiling.maxNodes * nodeStride));
        outEdgeGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(outEdge),
                                   static_cast<uint64_t>(tiling.maxEdges));
        outNumNodesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(outNumNodes),
                                       static_cast<uint64_t>(tiling.numHops) + 1);
        outNumEdgesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(outNumEdges),
                                       static_cast<uint64_t>(tiling.numHops));
        if (tiling.temporalMode != 0) {
            if (tiling.hasSeedTime != 0) {
                seedTimeGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(seedTime),
                                            static_cast<uint64_t>(tiling.seedCount));
            }
            if (tiling.temporalMode == 1) {
                nodeTimeGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(nodeTime),
                                            static_cast<uint64_t>(tiling.numNodes));
            } else {
                edgeTimeGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(edgeTime),
                                            static_cast<uint64_t>(tiling.numEdges));
            }
        }
        if (tiling.hasWeight != 0) {
            weightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(edgeWeight),
                                      static_cast<uint64_t>(tiling.numEdges));
        }
    }

    __aicore__ inline void Process()
    {
        int64_t totalNodes = 0;
        int64_t totalEdges = 0;
        const int64_t seedCount = InitSeeds(totalNodes);
        outNumNodesGm_.SetValue(0, seedCount);
        int64_t frontierBegin = 0;
        int64_t frontierEnd = seedCount;
        for (int64_t hop = 0; hop < tiling_.numHops; ++hop) {
            const int64_t hopStartNodes = totalNodes;
            int64_t hopEdges = 0;
            RunHop(hop, hopsGm_.GetValue(hop), frontierBegin, frontierEnd,
                   totalNodes, totalEdges, hopEdges);
            outNumNodesGm_.SetValue(hop + 1, totalNodes - hopStartNodes);
            outNumEdgesGm_.SetValue(hop, hopEdges);
            frontierBegin = frontierEnd;
            frontierEnd = totalNodes;
        }
    }

private:
    __aicore__ inline int64_t InitSeeds(int64_t& totalNodes)
    {
        const int64_t seedCount = tiling_.seedCount;
        totalNodes = 0;
        for (int64_t i = 0; i < seedCount; ++i) {
            const IdT node = seedGm_.GetValue(i);
            if (tiling_.disjoint == 0) {
                if (mapperGm_.GetValue(node) < 0) {
                    mapperGm_.SetValue(node, static_cast<int32_t>(totalNodes));
                }
                outNodeGm_.SetValue(totalNodes, node);
            } else {
                const int64_t key = i * tiling_.numNodes + static_cast<int64_t>(node);
                mapperGm_.SetValue(key, static_cast<int32_t>(totalNodes));
                outNodeGm_.SetValue(totalNodes * 2, static_cast<IdT>(i));
                outNodeGm_.SetValue(totalNodes * 2 + 1, node);
            }
            ++totalNodes;
        }
        return seedCount;
    }

    __aicore__ inline void LoadFrontierNode(int64_t local, int64_t& batch, IdT& node) const
    {
        if (tiling_.disjoint == 0) {
            node = outNodeGm_.GetValue(local);
            return;
        }
        batch = static_cast<int64_t>(outNodeGm_.GetValue(local * 2));
        node = outNodeGm_.GetValue(local * 2 + 1);
    }

    __aicore__ inline void RunHop(
        int64_t hop, int64_t count, int64_t frontierBegin, int64_t frontierEnd,
        int64_t& totalNodes, int64_t& totalEdges, int64_t& hopEdges)
    {
        const uint32_t hopSalt = static_cast<uint32_t>(hop + 1) * 0x9e3779b9u;
        for (int64_t i = frontierBegin; i < frontierEnd; ++i) {
            int64_t batch = 0;
            IdT node = 0;
            LoadFrontierNode(i, batch, node);
            uint32_t state = MixSeed(tiling_.rngSeed ^ hopSalt ^
                (static_cast<uint32_t>(i + 1) * 0x85ebca6bu));
            if (state == 0) {
                state = 0x12345678u;
            }
            SampleNode(i, batch, node, count, state, totalNodes, totalEdges, hopEdges);
        }
    }

    __aicore__ inline int64_t ResolveSeedTime(int64_t batch) const
    {
        if (tiling_.hasSeedTime != 0) {
            return seedTimeGm_.GetValue(batch);
        }
        const IdT seedNode = seedGm_.GetValue(batch);
        return nodeTimeGm_.GetValue(static_cast<uint64_t>(seedNode));
    }

    __aicore__ inline int64_t NeighborTime(int64_t edgeId) const
    {
        if (tiling_.temporalMode == 1) {
            const IdT dst = colGm_.GetValue(static_cast<uint64_t>(edgeId));
            return nodeTimeGm_.GetValue(static_cast<uint64_t>(dst));
        }
        return edgeTimeGm_.GetValue(static_cast<uint64_t>(edgeId));
    }

    __aicore__ inline int64_t TemporalEnd(int64_t begin, int64_t end, int64_t seedTime) const
    {
        int64_t low = begin;
        int64_t high = end;
        while (low < high) {
            const int64_t mid = low + ((high - low) >> 1);
            if (NeighborTime(mid) <= seedTime) {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        return low;
    }

    __aicore__ inline bool ResolveRowRange(
        int64_t batch, IdT node, int64_t count, int64_t& rowBegin, int64_t& rowEnd) const
    {
        rowBegin = static_cast<int64_t>(rowptrGm_.GetValue(static_cast<uint64_t>(node)));
        rowEnd = static_cast<int64_t>(rowptrGm_.GetValue(static_cast<uint64_t>(node) + 1));
        if (rowEnd <= rowBegin) {
            return false;
        }
        if (tiling_.temporalMode != 0) {
            const int64_t seedTime = ResolveSeedTime(batch);
            rowEnd = TemporalEnd(rowBegin, rowEnd, seedTime);
            if (tiling_.temporalLast != 0 && count >= 0 && rowEnd - rowBegin > count) {
                rowBegin = rowEnd - count;
            }
        }
        return rowEnd > rowBegin && count != 0;
    }

    __aicore__ inline void SampleNode(
        int64_t localSrc, int64_t batch, IdT node, int64_t count,
        uint32_t& state, int64_t& totalNodes, int64_t& totalEdges, int64_t& hopEdges)
    {
        int64_t rowBegin = 0;
        int64_t rowEnd = 0;
        if (!ResolveRowRange(batch, node, count, rowBegin, rowEnd)) {
            return;
        }
        const int64_t population = rowEnd - rowBegin;
        const bool selectAll = count < 0 ||
            (tiling_.replace == 0 && count >= population);
        if (selectAll) {
            AddAllEdges(rowBegin, rowEnd, localSrc, batch, totalNodes, totalEdges, hopEdges);
            return;
        }
        if (tiling_.hasWeight == 0) {
            if (tiling_.replace != 0) {
                SampleUniformReplace(rowBegin, rowEnd, count, localSrc, batch, state,
                                     totalNodes, totalEdges, hopEdges);
            } else {
                SampleUniformNoReplace(rowBegin, rowEnd, count, localSrc, batch, state,
                                       totalNodes, totalEdges, hopEdges);
            }
            return;
        }
        const float rowMax = RowMaxWeight(rowBegin, rowEnd);
        if (tiling_.replace != 0) {
            SampleWeightedReplace(rowBegin, rowEnd, count, rowMax, localSrc, batch, state,
                                  totalNodes, totalEdges, hopEdges);
        } else {
            SampleWeightedNoReplace(rowBegin, rowEnd, count, rowMax, localSrc, batch, state,
                                    totalNodes, totalEdges, hopEdges);
        }
    }

    __aicore__ inline void AddAllEdges(
        int64_t rowBegin, int64_t rowEnd, int64_t localSrc, int64_t batch,
        int64_t& totalNodes, int64_t& totalEdges, int64_t& hopEdges)
    {
        for (int64_t edge = rowBegin; edge < rowEnd; ++edge) {
            AddEdge(edge, localSrc, batch, totalNodes, totalEdges, hopEdges);
        }
    }

    __aicore__ inline void SampleUniformReplace(
        int64_t rowBegin, int64_t rowEnd, int64_t count, int64_t localSrc, int64_t batch,
        uint32_t& state, int64_t& totalNodes, int64_t& totalEdges, int64_t& hopEdges)
    {
        const uint32_t population = static_cast<uint32_t>(rowEnd - rowBegin);
        for (int64_t j = 0; j < count; ++j) {
            const int64_t edge = rowBegin + static_cast<int64_t>(RandBelow(state, population));
            AddEdge(edge, localSrc, batch, totalNodes, totalEdges, hopEdges);
        }
    }

    __aicore__ inline void SampleUniformNoReplace(
        int64_t rowBegin, int64_t rowEnd, int64_t count, int64_t localSrc, int64_t batch,
        uint32_t& state, int64_t& totalNodes, int64_t& totalEdges, int64_t& hopEdges)
    {
        const int64_t population = rowEnd - rowBegin;
        const int64_t base = totalEdges;
        const uint32_t picks = static_cast<uint32_t>(count);
        for (uint32_t j = 0; j < picks; ++j) {
            outEdgeGm_.SetValue(base + j, static_cast<IdT>(rowBegin + j));
        }
        for (int64_t i = static_cast<int64_t>(picks); i < population; ++i) {
            const uint32_t r = RandBelow(state, static_cast<uint32_t>(i + 1));
            if (r < picks) {
                outEdgeGm_.SetValue(base + r, static_cast<IdT>(rowBegin + i));
            }
        }
        CommitStagedEdges(base, count, localSrc, batch, totalNodes, totalEdges, hopEdges);
    }

    __aicore__ inline void SampleWeightedReplace(
        int64_t rowBegin, int64_t rowEnd, int64_t count, float rowMax, int64_t localSrc,
        int64_t batch, uint32_t& state, int64_t& totalNodes, int64_t& totalEdges,
        int64_t& hopEdges)
    {
        const float invRowMax = SafeInv(rowMax);
        if (!(invRowMax > 0.0f)) {
            return;
        }
        float totalWeight = 0.0f;
        for (int64_t edge = rowBegin; edge < rowEnd; ++edge) {
            const float weight = weightGm_.GetValue(static_cast<uint64_t>(edge));
            if (weight > 0.0f) {
                totalWeight += weight * invRowMax;
            }
        }
        if (!(totalWeight > 0.0f)) {
            return;
        }
        for (int64_t j = 0; j < count; ++j) {
            const int64_t edge = PickWeighted(
                rowBegin, rowEnd, 0, 0, invRowMax, totalWeight, state);
            if (edge >= 0) {
                AddEdge(edge, localSrc, batch, totalNodes, totalEdges, hopEdges);
            }
        }
    }

    __aicore__ inline void SampleWeightedNoReplace(
        int64_t rowBegin, int64_t rowEnd, int64_t count, float rowMax, int64_t localSrc,
        int64_t batch, uint32_t& state, int64_t& totalNodes, int64_t& totalEdges,
        int64_t& hopEdges)
    {
        const float invRowMax = SafeInv(rowMax);
        const int64_t base = totalEdges;
        int64_t selected = 0;
        for (int64_t j = 0; j < count; ++j) {
            const float totalWeight = RemainingWeight(
                rowBegin, rowEnd, base, selected, invRowMax);
            int64_t edge = -1;
            if (totalWeight > 0.0f) {
                edge = PickWeighted(
                    rowBegin, rowEnd, base, selected, invRowMax, totalWeight, state);
            } else {
                edge = FirstUnselected(rowBegin, rowEnd, base, selected);
            }
            if (edge < 0) {
                break;
            }
            outEdgeGm_.SetValue(base + selected, static_cast<IdT>(edge));
            ++selected;
        }
        CommitStagedEdges(base, selected, localSrc, batch, totalNodes, totalEdges, hopEdges);
    }

    __aicore__ inline void CommitStagedEdges(
        int64_t base, int64_t count, int64_t localSrc, int64_t batch,
        int64_t& totalNodes, int64_t& totalEdges, int64_t& hopEdges)
    {
        for (int64_t j = 0; j < count; ++j) {
            const int64_t edge = static_cast<int64_t>(outEdgeGm_.GetValue(base + j));
            AddEdge(edge, localSrc, batch, totalNodes, totalEdges, hopEdges);
        }
    }

    __aicore__ inline float RowMaxWeight(int64_t begin, int64_t end) const
    {
        float rowMax = 0.0f;
        for (int64_t edge = begin; edge < end; ++edge) {
            const float weight = weightGm_.GetValue(static_cast<uint64_t>(edge));
            if (weight > rowMax) {
                rowMax = weight;
            }
        }
        return rowMax;
    }

    __aicore__ inline float SafeInv(float value) const
    {
        if (value == 0.0f) {
            return 0.0f;
        }
        if (value < 0.0f) {
            return 0.0f;
        }
        return 1.0f / value;
    }

    __aicore__ inline float RemainingWeight(
        int64_t begin, int64_t end, int64_t base, int64_t selected, float invRowMax) const
    {
        if (!(invRowMax > 0.0f)) {
            return 0.0f;
        }
        float total = 0.0f;
        for (int64_t edge = begin; edge < end; ++edge) {
            if (selected > 0 && IsStaged(base, selected, edge)) {
                continue;
            }
            const float weight = weightGm_.GetValue(static_cast<uint64_t>(edge));
            if (weight > 0.0f) {
                total += weight * invRowMax;
            }
        }
        return total;
    }

    __aicore__ inline int64_t FirstUnselected(
        int64_t begin, int64_t end, int64_t base, int64_t selected) const
    {
        for (int64_t edge = begin; edge < end; ++edge) {
            if (!IsStaged(base, selected, edge)) {
                return edge;
            }
        }
        return -1;
    }

    __aicore__ inline bool IsStaged(int64_t base, int64_t count, int64_t edge) const
    {
        for (int64_t j = 0; j < count; ++j) {
            if (static_cast<int64_t>(outEdgeGm_.GetValue(base + j)) == edge) {
                return true;
            }
        }
        return false;
    }

    __aicore__ inline int64_t PickWeighted(
        int64_t begin, int64_t end, int64_t base, int64_t selected,
        float invRowMax, float totalWeight, uint32_t& state) const
    {
        const float target = RandUnit(state) * totalWeight;
        float accumulated = 0.0f;
        int64_t lastPositive = -1;
        for (int64_t edge = begin; edge < end; ++edge) {
            if (selected > 0 && IsStaged(base, selected, edge)) {
                continue;
            }
            const float weight = weightGm_.GetValue(static_cast<uint64_t>(edge));
            if (!(weight > 0.0f)) {
                continue;
            }
            lastPositive = edge;
            accumulated += weight * invRowMax;
            if (accumulated > target) {
                return edge;
            }
        }
        return lastPositive;
    }

    __aicore__ inline void AddEdge(
        int64_t edgeId, int64_t localSrc, int64_t batch,
        int64_t& totalNodes, int64_t& totalEdges, int64_t& hopEdges)
    {
        const IdT dstNode = colGm_.GetValue(static_cast<uint64_t>(edgeId));
        const int64_t mapKey = tiling_.disjoint != 0
            ? batch * tiling_.numNodes + static_cast<int64_t>(dstNode)
            : static_cast<int64_t>(dstNode);
        int32_t localDst = mapperGm_.GetValue(mapKey);
        if (localDst < 0) {
            localDst = static_cast<int32_t>(totalNodes);
            mapperGm_.SetValue(mapKey, localDst);
            if (tiling_.disjoint != 0) {
                outNodeGm_.SetValue(totalNodes * 2, static_cast<IdT>(batch));
                outNodeGm_.SetValue(totalNodes * 2 + 1, dstNode);
            } else {
                outNodeGm_.SetValue(totalNodes, dstNode);
            }
            ++totalNodes;
        }
        if (tiling_.csc != 0) {
            outRowGm_.SetValue(totalEdges, static_cast<IdT>(localDst));
            outColGm_.SetValue(totalEdges, static_cast<IdT>(localSrc));
        } else {
            outRowGm_.SetValue(totalEdges, static_cast<IdT>(localSrc));
            outColGm_.SetValue(totalEdges, static_cast<IdT>(localDst));
        }
        if (tiling_.returnEdgeId != 0) {
            outEdgeGm_.SetValue(totalEdges, static_cast<IdT>(edgeId));
        }
        ++totalEdges;
        ++hopEdges;
    }

    NeighborSamplerTiling tiling_{};
    GlobalTensor<IdT> rowptrGm_, colGm_, seedGm_, outRowGm_, outColGm_, outNodeGm_, outEdgeGm_;
    GlobalTensor<int64_t> hopsGm_, nodeTimeGm_, edgeTimeGm_, seedTimeGm_;
    GlobalTensor<int64_t> outNumNodesGm_, outNumEdgesGm_;
    GlobalTensor<int32_t> mapperGm_;
    GlobalTensor<float> weightGm_;
};

}  // namespace neighbor_sampler
}  // namespace opsgnn

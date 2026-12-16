/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "neighbor_sampler/op_host/neighbor_sampler.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include <acl/acl.h>
#include <c10/core/DeviceType.h>
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

#include "neighbor_sampler/op_kernel/arch22/neighbor_sampler.h"

namespace opsgnn {
namespace {

const char* const kApi = "neighbor_sampler";
constexpr int64_t kMaxId = std::numeric_limits<int32_t>::max();

struct GraphInfo {
    int64_t num_nodes = 0;
    int64_t num_edges = 0;
    bool has_duplicate_seeds = false;
};

struct OptionalTiming {
    bool present = false;
    torch::Tensor tensor;
};

struct TemporalInputs {
    OptionalTiming node_time;
    OptionalTiming edge_time;
    OptionalTiming seed_time;
    bool present = false;
    uint32_t mode = 0;
};

struct WeightInfo {
    bool has_weight = false;
    torch::Tensor tensor;
};

struct LaunchPlan {
    int64_t num_hops = 0;
    int64_t max_nodes = 0;
    int64_t max_edges = 0;
    int64_t map_size = 0;
};

struct DeviceBuffers {
    torch::Tensor hops;
    torch::Tensor mapper;
    torch::Tensor out_row;
    torch::Tensor out_col;
    torch::Tensor out_node;
    torch::Tensor out_edge;
    torch::Tensor out_num_nodes;
    torch::Tensor out_num_edges;
};

struct CountReadback {
    std::vector<int64_t> node_counts;
    std::vector<int64_t> edge_counts;
    int64_t total_nodes = 0;
    int64_t total_edges = 0;
};

void CheckIndexTensor(const torch::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.defined(), kApi, ": ", name, " must be defined");
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1, kApi, ": ", name,
                " must be an NPU tensor");
    TORCH_CHECK(tensor.dim() == 1, kApi, ": ", name, " must be 1-D");
    TORCH_CHECK(tensor.scalar_type() == at::kInt || tensor.scalar_type() == at::kLong, kApi,
                ": ", name, " dtype must be int32 or int64");
}

torch::Tensor AsContiguous(const torch::Tensor& tensor)
{
    return tensor.is_contiguous() ? tensor : tensor.contiguous();
}

int64_t CheckedAdd(int64_t a, int64_t b)
{
    TORCH_CHECK(a >= 0 && b >= 0 && a <= std::numeric_limits<int64_t>::max() - b, kApi,
                ": output size overflow");
    return a + b;
}

int64_t CheckedMul(int64_t a, int64_t b)
{
    TORCH_CHECK(a >= 0 && b >= 0, kApi, ": negative size");
    TORCH_CHECK(a == 0 || b <= std::numeric_limits<int64_t>::max() / a, kApi,
                ": output size overflow");
    return a * b;
}

OptionalTiming NormalizeTime(const c10::optional<torch::Tensor>& input, const char* name)
{
    OptionalTiming result;
    if (!input.has_value()) {
        return result;
    }
    const torch::Tensor& value = input.value();
    TORCH_CHECK(value.defined(), kApi, ": ", name, " must be defined");
    TORCH_CHECK(value.device().type() == c10::DeviceType::PrivateUse1, kApi, ": ", name,
                " must be an NPU tensor");
    TORCH_CHECK(value.dim() == 1, kApi, ": ", name, " must be 1-D");
    TORCH_CHECK(value.scalar_type() == at::kLong || value.scalar_type() == at::kInt, kApi,
                ": ", name, " dtype must be int32 or int64");
    result.present = true;
    result.tensor = value.scalar_type() == at::kLong
        ? AsContiguous(value) : AsContiguous(value.to(at::kLong));
    return result;
}

void ValidateBasicOptions(const NeighborSamplerOptions& options)
{
    TORCH_CHECK(options.rng_seed >= 0 && options.rng_seed <= std::numeric_limits<uint32_t>::max(),
                kApi, ": rng_seed must be in [0, 2**32)");
    TORCH_CHECK(options.directed, kApi,
                ": directed=False (undirected induced subgraphs) is not supported");
    TORCH_CHECK(options.temporal_strategy == "uniform" || options.temporal_strategy == "last",
                kApi, ": temporal_strategy must be 'uniform' or 'last'");
    for (size_t i = 0; i < options.num_neighbors.size(); ++i) {
        TORCH_CHECK(options.num_neighbors[i] >= -1, kApi,
                    ": num_neighbors entries must be -1 or non-negative, got ",
                    options.num_neighbors[i], " at index ", i);
        TORCH_CHECK(options.num_neighbors[i] <= kMaxId, kApi,
                    ": num_neighbors entry exceeds int32 range");
    }
}

void ValidateGraph(const torch::Tensor& rowptr, const torch::Tensor& col, GraphInfo& graph)
{
    CheckIndexTensor(rowptr, "rowptr");
    CheckIndexTensor(col, "col");
    TORCH_CHECK(rowptr.scalar_type() == col.scalar_type(), kApi,
                ": rowptr and col must share one dtype");
    TORCH_CHECK(rowptr.device() == col.device(), kApi,
                ": rowptr and col must be on the same NPU");
    TORCH_CHECK(rowptr.numel() >= 1, kApi, ": rowptr must contain at least one element");
    graph.num_nodes = rowptr.numel() - 1;
    graph.num_edges = col.numel();
    TORCH_CHECK(graph.num_edges <= kMaxId, kApi, ": graph edge count exceeds int32 range");
    TORCH_CHECK(graph.num_nodes <= kMaxId, kApi, ": graph node count exceeds int32 range");

    const int64_t first = rowptr.index({0}).item<int64_t>();
    const int64_t last = rowptr.index({graph.num_nodes}).item<int64_t>();
    TORCH_CHECK(first == 0, kApi, ": rowptr must start at 0, got ", first);
    TORCH_CHECK(last == graph.num_edges, kApi,
                ": rowptr must end at col.numel(), got last ", last,
                " and edges ", graph.num_edges);
    if (graph.num_nodes > 0) {
        auto left = rowptr.narrow(0, 0, graph.num_nodes);
        auto right = rowptr.narrow(0, 1, graph.num_nodes);
        TORCH_CHECK(((right >= left).all().item<bool>()), kApi,
                    ": rowptr must be non-decreasing");
    }
    if (graph.num_edges > 0) {
        TORCH_CHECK(graph.num_nodes > 0, kApi, ": col must be empty when the graph has no rows");
        auto bounds = torch::stack({col.min(), col.max()}).to(at::kLong).cpu();
        const auto* values = bounds.data_ptr<int64_t>();
        TORCH_CHECK(values[0] >= 0, kApi, ": col entries must be non-negative");
        TORCH_CHECK(values[1] < graph.num_nodes, kApi,
                    ": col entries must be smaller than the number of rows");
    }
}

bool ValidateSeed(const torch::Tensor& seed, const torch::Tensor& rowptr, int64_t num_nodes)
{
    CheckIndexTensor(seed, "seed");
    TORCH_CHECK(seed.scalar_type() == rowptr.scalar_type(), kApi,
                ": seed dtype must match rowptr");
    TORCH_CHECK(seed.device() == rowptr.device(), kApi,
                ": seed must be on the same NPU as rowptr");
    TORCH_CHECK(seed.numel() <= kMaxId, kApi, ": seed count exceeds int32 range");
    if (seed.numel() == 0) {
        return false;
    }
    std::vector<int64_t> seed_host;
    seed_host.reserve(static_cast<size_t>(seed.numel()));
    auto seed_cpu = seed.to(at::kLong).cpu().contiguous();
    const auto* values = seed_cpu.data_ptr<int64_t>();
    for (int64_t i = 0; i < seed.numel(); ++i) {
        const int64_t value = values[i];
        TORCH_CHECK(value >= 0 && value < num_nodes, kApi,
                    ": seed entries must satisfy 0 <= seed[i] < num_nodes, got ", value,
                    " at index ", i);
        seed_host.push_back(value);
    }
    std::vector<int64_t> sorted(seed_host);
    std::sort(sorted.begin(), sorted.end());
    return std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end();
}

void CheckTemporalTensor(const OptionalTiming& timing, const torch::Device& device,
                         int64_t expected, const char* message)
{
    if (!timing.present) {
        return;
    }
    TORCH_CHECK(timing.tensor.device() == device, kApi, ": ", message,
                " must be on the same NPU as rowptr");
    TORCH_CHECK(timing.tensor.numel() == expected, kApi, ": ", message);
}

TemporalInputs LoadTemporalInputs(const NeighborSamplerOptions& options,
                                  const torch::Tensor& rowptr, const torch::Tensor& seed,
                                  const GraphInfo& graph)
{
    TemporalInputs input;
    input.node_time = NormalizeTime(options.node_time, "node_time");
    input.edge_time = NormalizeTime(options.edge_time, "edge_time");
    input.seed_time = NormalizeTime(options.seed_time, "seed_time");
    TORCH_CHECK(!(input.node_time.present && input.edge_time.present), kApi,
                ": only one of node_time or edge_time may be specified");
    input.present = input.node_time.present || input.edge_time.present;
    input.mode = input.node_time.present ? 1u : (input.edge_time.present ? 2u : 0u);
    CheckTemporalTensor(input.node_time, rowptr.device(), graph.num_nodes,
                        "node_time must have one value per graph node");
    CheckTemporalTensor(input.edge_time, rowptr.device(), graph.num_edges,
                        "edge_time must have one value per graph edge");
    CheckTemporalTensor(input.seed_time, rowptr.device(), seed.numel(),
                        "seed_time must have one value per seed");
    if (!input.present) {
        return input;
    }
    TORCH_CHECK(options.disjoint, kApi, ": temporal sampling requires disjoint=True");
    TORCH_CHECK(!input.edge_time.present || input.seed_time.present, kApi,
                ": seed_time is required when edge_time is specified");
    TORCH_CHECK(!options.edge_weight.has_value(), kApi,
                ": temporal sampling does not support edge_weight");
    return input;
}

void ValidateWeightTensor(const torch::Tensor& weight, const torch::Tensor& rowptr,
                          int64_t num_edges)
{
    TORCH_CHECK(weight.defined(), kApi, ": edge_weight must be defined");
    TORCH_CHECK(weight.device().type() == c10::DeviceType::PrivateUse1, kApi,
                ": edge_weight must be an NPU tensor");
    TORCH_CHECK(weight.device() == rowptr.device(), kApi,
                ": edge_weight must be on the same NPU as rowptr");
    TORCH_CHECK(weight.dim() == 1, kApi, ": edge_weight must be 1-D");
    TORCH_CHECK(weight.numel() == num_edges, kApi,
                ": edge_weight must have one value per graph edge");
    TORCH_CHECK(weight.scalar_type() == at::kFloat || weight.scalar_type() == at::kDouble ||
                weight.scalar_type() == at::kHalf, kApi,
                ": edge_weight dtype must be floating point");
}

void NormalizeDoubleRow(const double* values, float* normalized, int64_t begin, int64_t end)
{
    double max_weight = 0.0;
    for (int64_t edge = begin; edge < end; ++edge) {
        if (values[edge] > max_weight) {
            max_weight = values[edge];
        }
    }
    if (max_weight <= 0.0) {
        return;
    }
    for (int64_t edge = begin; edge < end; ++edge) {
        normalized[static_cast<size_t>(edge)] = static_cast<float>(values[edge] / max_weight);
    }
}

torch::Tensor NormalizeDoubleWeights(const torch::Tensor& weight, const torch::Tensor& rowptr,
                                     int64_t num_nodes, int64_t num_edges)
{
    auto ptr_cpu = rowptr.to(at::kLong).cpu().contiguous();
    auto weight_cpu = weight.to(at::kDouble).cpu().contiguous();
    const auto* ptr = ptr_cpu.data_ptr<int64_t>();
    const auto* values = weight_cpu.data_ptr<double>();
    for (int64_t i = 0; i < num_edges; ++i) {
        TORCH_CHECK(std::isfinite(values[i]) && values[i] >= 0.0, kApi,
                    ": edge_weight entries must be finite and non-negative");
    }
    std::vector<float> normalized(static_cast<size_t>(num_edges), 0.0f);
    for (int64_t row = 0; row < num_nodes; ++row) {
        NormalizeDoubleRow(values, normalized.data(), ptr[row], ptr[row + 1]);
    }
    auto cpu_weight = torch::from_blob(
        normalized.data(), {num_edges}, torch::TensorOptions().dtype(at::kFloat)).clone();
    return cpu_weight.to(rowptr.device());
}

WeightInfo PrepareWeight(const NeighborSamplerOptions& options, const torch::Tensor& rowptr,
                         const GraphInfo& graph, bool temporal)
{
    WeightInfo info;
    if (!options.edge_weight.has_value()) {
        return info;
    }
    TORCH_CHECK(!temporal, kApi, ": weighted sampling does not support temporal inputs");
    const torch::Tensor& weight = options.edge_weight.value();
    ValidateWeightTensor(weight, rowptr, graph.num_edges);
    info.has_weight = true;
    if (graph.num_edges == 0) {
        info.tensor = torch::empty({0}, rowptr.options().dtype(at::kFloat));
    } else if (weight.scalar_type() == at::kDouble) {
        info.tensor = NormalizeDoubleWeights(weight, rowptr, graph.num_nodes, graph.num_edges);
    } else {
        info.tensor = AsContiguous(weight.to(at::kFloat));
        TORCH_CHECK((info.tensor >= 0).all().item<bool>(), kApi,
                    ": edge_weight entries must be non-negative");
        TORCH_CHECK(torch::isfinite(info.tensor).all().item<bool>(), kApi,
                    ": edge_weight entries must be finite");
    }
    return info;
}

int64_t MaxDegree(const torch::Tensor& rowptr, int64_t num_nodes)
{
    if (num_nodes <= 0) {
        return 0;
    }
    auto degrees = rowptr.narrow(0, 1, num_nodes).to(at::kLong) -
                   rowptr.narrow(0, 0, num_nodes).to(at::kLong);
    return degrees.max().item<int64_t>();
}

int64_t PositiveEdgeBound(const std::vector<int64_t>& neighbors, int64_t max_nodes)
{
    int64_t total = 0;
    for (int64_t count : neighbors) {
        if (count >= 0) {
            total = CheckedAdd(total, CheckedMul(count, max_nodes));
        }
    }
    return total;
}

int64_t NegativeHopBound(const NeighborSamplerOptions& options, const torch::Tensor& rowptr,
                         const GraphInfo& graph, int64_t seed_count, bool disjoint)
{
    int64_t per_hop = disjoint ? CheckedMul(seed_count, graph.num_edges) : graph.num_edges;
    if (!disjoint && graph.has_duplicate_seeds) {
        const int64_t max_degree = MaxDegree(rowptr, graph.num_nodes);
        per_hop = CheckedAdd(per_hop, CheckedMul(seed_count, max_degree));
    }
    int64_t total = 0;
    for (int64_t count : options.num_neighbors) {
        if (count < 0) {
            total = CheckedAdd(total, per_hop);
        }
    }
    return total;
}

int64_t ComputeMaxNodes(int64_t seed_count, const GraphInfo& graph, bool disjoint)
{
    const int64_t max_nodes = disjoint
        ? CheckedMul(seed_count, CheckedAdd(graph.num_nodes, 1))
        : CheckedAdd(seed_count, graph.num_nodes);
    TORCH_CHECK(max_nodes <= kMaxId, kApi, ": sampled node output exceeds int32 range");
    return max_nodes;
}

LaunchPlan ComputeLaunchPlan(const NeighborSamplerOptions& options, const torch::Tensor& rowptr,
                             const GraphInfo& graph, int64_t seed_count)
{
    LaunchPlan plan;
    plan.num_hops = static_cast<int64_t>(options.num_neighbors.size());
    TORCH_CHECK(plan.num_hops <= kMaxId, kApi, ": hop count exceeds int32 range");
    plan.max_nodes = ComputeMaxNodes(seed_count, graph, options.disjoint);
    plan.max_edges = PositiveEdgeBound(options.num_neighbors, plan.max_nodes);
    plan.max_edges = CheckedAdd(plan.max_edges,
        NegativeHopBound(options, rowptr, graph, seed_count, options.disjoint));
    TORCH_CHECK(plan.max_edges <= kMaxId, kApi, ": sampled edge output exceeds int32 range");
    plan.map_size = options.disjoint ? CheckedMul(seed_count, graph.num_nodes) : graph.num_nodes;
    return plan;
}

NeighborSamplerResult BuildEmptyResult(const NeighborSamplerOptions& options,
                                       const torch::Tensor& rowptr, int64_t num_hops)
{
    auto tensor_options = rowptr.options();
    auto empty = torch::empty({0}, tensor_options);
    torch::Tensor node = options.disjoint
        ? torch::empty({0, 2}, tensor_options) : torch::empty({0}, tensor_options);
    c10::optional<torch::Tensor> edge = options.return_edge_id
        ? c10::optional<torch::Tensor>(torch::empty({0}, tensor_options)) : c10::nullopt;
    std::vector<int64_t> node_counts(static_cast<size_t>(num_hops) + 1, 0);
    std::vector<int64_t> edge_counts(static_cast<size_t>(num_hops), 0);
    return std::make_tuple(empty, torch::empty({0}, tensor_options), node, edge,
                           node_counts, edge_counts);
}

torch::Tensor MakeHopsDevice(const NeighborSamplerOptions& options, const torch::Device& device)
{
    if (options.num_neighbors.empty()) {
        return torch::empty({0}, torch::TensorOptions().dtype(at::kLong).device(device));
    }
    auto cpu = torch::from_blob(
        const_cast<int64_t*>(options.num_neighbors.data()),
        {static_cast<int64_t>(options.num_neighbors.size())},
        torch::TensorOptions().dtype(at::kLong));
    return cpu.to(device);
}

DeviceBuffers AllocateDeviceBuffers(const NeighborSamplerOptions& options,
                                    const torch::Tensor& rowptr, const LaunchPlan& plan)
{
    auto options_t = rowptr.options();
    DeviceBuffers buffers;
    buffers.hops = MakeHopsDevice(options, rowptr.device());
    buffers.mapper = torch::full({plan.map_size}, -1, options_t.dtype(at::kInt));
    buffers.out_row = torch::empty({plan.max_edges}, options_t);
    buffers.out_col = torch::empty({plan.max_edges}, options_t);
    const int64_t node_stride = options.disjoint ? 2 : 1;
    buffers.out_node = torch::empty({plan.max_nodes * node_stride}, options_t);
    buffers.out_edge = torch::empty({std::max<int64_t>(plan.max_edges, 0)}, options_t);
    buffers.out_num_nodes = torch::empty({plan.num_hops + 1}, options_t.dtype(at::kLong));
    buffers.out_num_edges = torch::empty({plan.num_hops}, options_t.dtype(at::kLong));
    return buffers;
}

neighbor_sampler::NeighborSamplerTiling BuildTiling(
    const NeighborSamplerOptions& options, const GraphInfo& graph, const LaunchPlan& plan,
    const TemporalInputs& temporal, int64_t seed_count, bool has_weight)
{
    neighbor_sampler::NeighborSamplerTiling tiling{};
    tiling.numNodes = graph.num_nodes;
    tiling.numEdges = graph.num_edges;
    tiling.seedCount = seed_count;
    tiling.numHops = plan.num_hops;
    tiling.mapSize = plan.map_size;
    tiling.maxNodes = plan.max_nodes;
    tiling.maxEdges = plan.max_edges;
    tiling.replace = options.replace ? 1u : 0u;
    tiling.disjoint = options.disjoint ? 1u : 0u;
    tiling.csc = options.csc ? 1u : 0u;
    tiling.returnEdgeId = options.return_edge_id ? 1u : 0u;
    tiling.hasWeight = has_weight ? 1u : 0u;
    tiling.temporalMode = temporal.mode;
    tiling.temporalLast = options.temporal_strategy == "last" ? 1u : 0u;
    tiling.hasSeedTime = temporal.seed_time.present ? 1u : 0u;
    tiling.rngSeed = static_cast<uint32_t>(options.rng_seed);
    return tiling;
}

neighbor_sampler::NeighborSamplerLaunchArgs BuildLaunchArgs(
    const torch::Tensor& rowptr, const torch::Tensor& col, const torch::Tensor& seed,
    const TemporalInputs& temporal, const WeightInfo& weight, const DeviceBuffers& buffers,
    const neighbor_sampler::NeighborSamplerTiling& tiling)
{
    neighbor_sampler::NeighborSamplerLaunchArgs args{};
    args.rowptr = rowptr.data_ptr();
    args.col = col.data_ptr();
    args.seed = seed.data_ptr();
    args.numNeighbors = buffers.hops.data_ptr();
    args.nodeTime = temporal.node_time.present ? temporal.node_time.tensor.data_ptr() : nullptr;
    args.edgeTime = temporal.edge_time.present ? temporal.edge_time.tensor.data_ptr() : nullptr;
    args.seedTime = temporal.seed_time.present ? temporal.seed_time.tensor.data_ptr() : nullptr;
    args.edgeWeight = weight.has_weight ? weight.tensor.data_ptr() : nullptr;
    args.mapper = buffers.mapper.data_ptr();
    args.outRow = buffers.out_row.data_ptr();
    args.outCol = buffers.out_col.data_ptr();
    args.outNode = buffers.out_node.data_ptr();
    args.outEdge = buffers.out_edge.data_ptr();
    args.outNumNodes = buffers.out_num_nodes.data_ptr();
    args.outNumEdges = buffers.out_num_edges.data_ptr();
    args.tiling = &tiling;
    args.is64 = rowptr.scalar_type() == at::kLong;
    return args;
}

std::vector<int64_t> ReadCountVector(const torch::Tensor& device, int64_t length,
                                     const char* name)
{
    std::vector<int64_t> host(static_cast<size_t>(length), 0);
    const size_t bytes = host.size() * sizeof(int64_t);
    if (bytes > 0) {
        TORCH_CHECK(aclrtMemcpy(host.data(), bytes, device.data_ptr(), bytes,
                                ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
                    kApi, ": ", name, " read-back failed");
    }
    return host;
}

int64_t SumCounts(const std::vector<int64_t>& values, const char* name)
{
    int64_t total = 0;
    for (int64_t value : values) {
        TORCH_CHECK(value >= 0, kApi, ": negative sampled ", name, " count");
        total += value;
    }
    return total;
}

CountReadback ReadCounts(const DeviceBuffers& buffers, int64_t num_hops)
{
    CountReadback counts;
    counts.node_counts = ReadCountVector(buffers.out_num_nodes, num_hops + 1, "node count");
    counts.edge_counts = ReadCountVector(buffers.out_num_edges, num_hops, "edge count");
    counts.total_nodes = SumCounts(counts.node_counts, "node");
    counts.total_edges = SumCounts(counts.edge_counts, "edge");
    return counts;
}

void ValidateCountBounds(const CountReadback& counts, const LaunchPlan& plan)
{
    TORCH_CHECK(counts.total_nodes <= plan.max_nodes && counts.total_edges <= plan.max_edges,
                kApi, ": sampler exceeded its output bound");
}

NeighborSamplerResult BuildSamplerResult(const DeviceBuffers& buffers,
                                         const CountReadback& counts,
                                         const NeighborSamplerOptions& options)
{
    torch::Tensor row_out = buffers.out_row.narrow(0, 0, counts.total_edges).clone();
    torch::Tensor col_out = buffers.out_col.narrow(0, 0, counts.total_edges).clone();
    torch::Tensor node_out = options.disjoint
        ? buffers.out_node.narrow(0, 0, counts.total_nodes * 2).view({counts.total_nodes, 2}).clone()
        : buffers.out_node.narrow(0, 0, counts.total_nodes).clone();
    c10::optional<torch::Tensor> edge_out = c10::nullopt;
    if (options.return_edge_id) {
        edge_out = buffers.out_edge.narrow(0, 0, counts.total_edges).clone();
    }
    return std::make_tuple(row_out, col_out, node_out, edge_out,
                           counts.node_counts, counts.edge_counts);
}

}  // namespace

NeighborSamplerResult NeighborSampler(const torch::Tensor& rowptr, const torch::Tensor& col,
                                      const torch::Tensor& seed,
                                      const NeighborSamplerOptions& options)
{
    ValidateBasicOptions(options);
    GraphInfo graph;
    ValidateGraph(rowptr, col, graph);
    graph.has_duplicate_seeds = ValidateSeed(seed, rowptr, graph.num_nodes);
    const TemporalInputs temporal = LoadTemporalInputs(options, rowptr, seed, graph);
    const WeightInfo weight = PrepareWeight(options, rowptr, graph, temporal.present);
    const int64_t num_hops = static_cast<int64_t>(options.num_neighbors.size());
    if (seed.numel() == 0) {
        return BuildEmptyResult(options, rowptr, num_hops);
    }
    const LaunchPlan plan = ComputeLaunchPlan(options, rowptr, graph, seed.numel());
    const torch::Tensor rowptr_c = AsContiguous(rowptr);
    const torch::Tensor col_c = AsContiguous(col);
    const torch::Tensor seed_c = AsContiguous(seed);
    const DeviceBuffers buffers = AllocateDeviceBuffers(options, rowptr_c, plan);
    const neighbor_sampler::NeighborSamplerTiling tiling = BuildTiling(
        options, graph, plan, temporal, seed.numel(), weight.has_weight);
    const neighbor_sampler::NeighborSamplerLaunchArgs args = BuildLaunchArgs(
        rowptr_c, col_c, seed_c, temporal, weight, buffers, tiling);
    c10_npu::OptionalNPUGuard device_guard(rowptr.device());
    aclrtStream stream = c10_npu::getCurrentNPUStream(rowptr.get_device()).stream();
    neighbor_sampler::LaunchNeighborSampler(stream, args);
    TORCH_CHECK(aclrtSynchronizeStream(stream) == ACL_SUCCESS, kApi,
                ": kernel synchronisation failed");
    const CountReadback counts = ReadCounts(buffers, num_hops);
    ValidateCountBounds(counts, plan);
    return BuildSamplerResult(buffers, counts, options);
}

}  // namespace opsgnn

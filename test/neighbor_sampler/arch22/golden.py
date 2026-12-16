# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU reference and invariant checks for the neighbor_sampler operator."""

from collections import defaultdict
from dataclasses import dataclass
from typing import NamedTuple

MASK32 = 0xFFFFFFFF


def _require(condition, message=None):
    if not condition:
        raise AssertionError(message if message is not None else "validation failed")


class SamplerResult(NamedTuple):
    row: list
    col: list
    node: list
    edge_id: list
    num_sampled_nodes: list
    num_sampled_edges: list


@dataclass
class _RefOptions:
    node_time: object = None
    edge_time: object = None
    seed_time: object = None
    csc: bool = False
    replace: bool = False
    disjoint: bool = False
    temporal_strategy: str = "uniform"
    return_edge_id: bool = True
    rng_seed: int = 0


@dataclass
class _RefState:
    rowptr: list
    col: list
    seed: list
    sampled_nodes: list
    mapper: dict
    edges_out: list
    options: _RefOptions
    temporal_mode: int


@dataclass
class _ValidationContext:
    rowptr: list
    col: list
    seed: list
    weights: object
    csc: bool
    replace: bool
    disjoint: bool
    return_edge_id: bool
    out_node_list: list
    out_edges: list


def make_csr(edges, num_nodes):
    """Build a CSR graph from directed ``(src, dst)`` edges in input order."""
    rows = [[] for _ in range(num_nodes)]
    for src, dst in edges:
        rows[src].append(dst)
    indptr = [0]
    indices = []
    for row in rows:
        indices.extend(row)
        indptr.append(len(indices))
    return indptr, indices


def cycle_graph(num_nodes):
    # Undirected cycle with each neighborhood sorted by node id, matching the
    # cycle_graph fixture used by pyg-lib's neighbor_sample tests.
    rows = [[(node + 1) % num_nodes, (node - 1) % num_nodes]
            for node in range(num_nodes)]
    edges = []
    for node, neighbors in enumerate(rows):
        for dst in sorted(neighbors):
            edges.append((node, dst))
    return make_csr(edges, num_nodes)


def _mix_seed(value):
    value ^= value >> 16
    value = (value * 0x7FEB352D) & MASK32
    value ^= value >> 15
    value = (value * 0x846CA68B) & MASK32
    value ^= value >> 16
    return value & MASK32


def _xorshift32(state):
    state ^= (state << 13) & MASK32
    state ^= state >> 17
    state ^= (state << 5) & MASK32
    return state & MASK32, state & MASK32


def _rand_below(state, n):
    state, value = _xorshift32(state)
    return state, (value * n) >> 32


def _neighbor_time(edge, col, node_time, edge_time, temporal_mode):
    if temporal_mode == 1:
        return node_time[col[edge]]
    return edge_time[edge]


def _temporal_end(begin, end, limit, col, node_time, edge_time, temporal_mode):
    low, high = begin, end
    while low < high:
        mid = low + (high - low) // 2
        if _neighbor_time(mid, col, node_time, edge_time, temporal_mode) <= limit:
            low = mid + 1
        else:
            high = mid
    return low


def _temporal_mode(node_time, edge_time):
    if node_time is not None:
        return 1
    if edge_time is not None:
        return 2
    return 0


def _init_nodes(seed, disjoint):
    sampled_nodes = []
    mapper = {}
    if disjoint:
        for batch, node_id in enumerate(seed):
            mapper[(batch, node_id)] = len(sampled_nodes)
            sampled_nodes.append((batch, node_id))
    else:
        for node_id in seed:
            if node_id not in mapper:
                mapper[node_id] = len(sampled_nodes)
            sampled_nodes.append((0, node_id))
    return sampled_nodes, mapper


def _empty_result(num_neighbors):
    hops = len(num_neighbors)
    return SamplerResult(
        row=[], col=[], node=[], edge_id=[],
        num_sampled_nodes=[0] * (hops + 1),
        num_sampled_edges=[0] * hops,
    )


def _select_row_edges(row_begin, row_end, count, replace, state):
    population = row_end - row_begin
    if count < 0 or (not replace and count >= population):
        return list(range(row_begin, row_end)), state
    if replace:
        picked = []
        for _ in range(count):
            state, offset = _rand_below(state, population)
            picked.append(row_begin + offset)
        return picked, state
    picks = list(range(row_begin, row_begin + count))
    for index in range(count, population):
        state, rnd = _rand_below(state, index + 1)
        if rnd < count:
            picks[rnd] = row_begin + index
    return picks, state


def _row_range(state, batch, node, count):
    row_begin = state.rowptr[node]
    row_end = state.rowptr[node + 1]
    if row_end <= row_begin:
        return row_begin, row_end
    if state.temporal_mode:
        options = state.options
        limit = (options.seed_time[batch] if options.seed_time is not None
                 else options.node_time[state.seed[batch]])
        row_end = _temporal_end(
            row_begin, row_end, limit, state.col,
            options.node_time, options.edge_time, state.temporal_mode)
        if options.temporal_strategy == "last" and count >= 0 and row_end - row_begin > count:
            row_begin = row_end - count
    return row_begin, row_end


def _append_edge(state, local_src, batch, edge):
    dst = state.col[edge]
    key = (batch, dst) if state.options.disjoint else dst
    if key not in state.mapper:
        local_dst = len(state.sampled_nodes)
        state.mapper[key] = local_dst
        state.sampled_nodes.append((batch if state.options.disjoint else 0, dst))
    else:
        local_dst = state.mapper[key]
    if state.options.csc:
        state.edges_out.append((local_dst, local_src, edge))
    else:
        state.edges_out.append((local_src, local_dst, edge))


def _sample_ref_node(state, hop, local_src, count):
    batch, node = state.sampled_nodes[local_src]
    row_begin, row_end = _row_range(state, batch, node, count)
    population = row_end - row_begin
    if population <= 0 or count == 0:
        return 0
    hop_salt = ((hop + 1) * 0x9E3779B9) & MASK32
    state_value = _mix_seed(
        state.options.rng_seed ^ hop_salt ^ (((local_src + 1) * 0x85EBCA6B) & MASK32))
    if state_value == 0:
        state_value = 0x12345678
    picked, _ = _select_row_edges(
        row_begin, row_end, count, state.options.replace, state_value)
    for edge in picked:
        _append_edge(state, local_src, batch, edge)
    return len(picked)


def _sample_ref_hop(state, hop, count, frontier_begin, frontier_end):
    hop_edges = 0
    for local_src in range(frontier_begin, frontier_end):
        hop_edges += _sample_ref_node(state, hop, local_src, count)
    return hop_edges


def neighbor_sample_reference(
    rowptr,
    col,
    seed,
    num_neighbors,
    *,
    node_time=None,
    edge_time=None,
    seed_time=None,
    csc=False,
    replace=False,
    disjoint=False,
    temporal_strategy="uniform",
    return_edge_id=True,
    rng_seed=0,
):
    """Python replica of the native uniform (non-weighted) sampler."""
    options = _RefOptions(
        node_time=node_time, edge_time=edge_time, seed_time=seed_time,
        csc=csc, replace=replace, disjoint=disjoint,
        temporal_strategy=temporal_strategy, return_edge_id=return_edge_id,
        rng_seed=rng_seed)
    seed_list = list(seed)
    if not seed_list:
        return _empty_result(num_neighbors)
    sampled_nodes, mapper = _init_nodes(seed_list, disjoint)
    state = _RefState(
        rowptr=rowptr, col=col, seed=seed_list, sampled_nodes=sampled_nodes,
        mapper=mapper, edges_out=[], options=options,
        temporal_mode=_temporal_mode(node_time, edge_time))
    total_nodes = len(sampled_nodes)
    node_counts = [len(seed_list)]
    edge_counts = []
    frontier_begin, frontier_end = 0, len(seed_list)
    for hop, count in enumerate(num_neighbors):
        hop_start = total_nodes
        hop_edges = _sample_ref_hop(state, hop, count, frontier_begin, frontier_end)
        total_nodes = len(state.sampled_nodes)
        node_counts.append(total_nodes - hop_start)
        edge_counts.append(hop_edges)
        frontier_begin, frontier_end = frontier_end, total_nodes
    node_list = ([(batch, node) for batch, node in state.sampled_nodes]
                 if disjoint else [node for _, node in state.sampled_nodes])
    edges = state.edges_out
    return SamplerResult(
        row=[edge[0] for edge in edges],
        col=[edge[1] for edge in edges],
        node=node_list,
        edge_id=[edge[2] for edge in edges] if return_edge_id else [],
        num_sampled_nodes=node_counts,
        num_sampled_edges=edge_counts,
    )


def _check_result_layout(result, seed, num_neighbors, return_edge_id):
    out_row, out_col, out_node, out_edge, node_counts, edge_counts = result
    _require(len(node_counts) == len(num_neighbors) + 1)
    _require(len(edge_counts) == len(num_neighbors))
    _require(node_counts[0] == len(seed))
    _require(sum(node_counts) == out_node.shape[0])
    _require(sum(edge_counts) == out_row.numel() == out_col.numel())
    if return_edge_id:
        _require(out_edge is not None and out_edge.numel() == out_row.numel())
    else:
        _require(out_edge is None)


def _validate_node_mapping(out_node, out_node_list, seed, disjoint):
    if disjoint:
        _require(out_node.ndim == 2 and out_node.shape[1] == 2)
        for batch, node in enumerate(seed):
            _require(out_node_list[batch] == [batch, int(node)])
        return
    _require([int(node) for node in seed] == out_node_list[:len(seed)])
    discovered = out_node_list[len(seed):]
    _require(len(set(discovered)) == len(discovered))
    _require(len(set(out_node_list)) == len(set(seed) | set(discovered)))


def _center_neighbor_nodes(ctx, center_local, neighbor_local):
    if ctx.disjoint:
        center_batch, center_node = ctx.out_node_list[center_local]
        neighbor_batch, neighbor_node = ctx.out_node_list[neighbor_local]
        _require(center_batch == neighbor_batch)
        return center_node, neighbor_node
    return ctx.out_node_list[center_local], ctx.out_node_list[neighbor_local]


def _validate_edge_record(ctx, hop, center_local, center_node, neighbor_node, edge_id):
    _require(ctx.rowptr[center_node] <= edge_id < ctx.rowptr[center_node + 1])
    _require(ctx.col[edge_id] == neighbor_node, (edge_id, ctx.col[edge_id], neighbor_node))
    if ctx.weights is not None and ctx.replace:
        _require(ctx.weights[edge_id] > 0.0, (hop, center_local, edge_id))


def _collect_hop_edges(ctx, hop, edge_start, edge_count, frontier_begin, frontier_end):
    out_row = ctx.out_edges[0]
    out_col = ctx.out_edges[1]
    out_edge = ctx.out_edges[2]
    center_edges = defaultdict(list)
    center_counts = defaultdict(int)
    for pos in range(edge_start, edge_start + edge_count):
        src, dst, edge_id = out_row[pos], out_col[pos], out_edge[pos]
        center_local, neighbor_local = (dst, src) if ctx.csc else (src, dst)
        _require(frontier_begin <= center_local < frontier_end,
                 (hop, center_local, frontier_begin, frontier_end))
        center_node, neighbor_node = _center_neighbor_nodes(ctx, center_local, neighbor_local)
        if ctx.return_edge_id:
            _validate_edge_record(ctx, hop, center_local, center_node, neighbor_node, edge_id)
            center_edges[center_local].append(edge_id)
        center_counts[center_local] += 1
    return center_edges, center_counts


def _expected_picked_count(ctx, center_node, fanout):
    degree = ctx.rowptr[center_node + 1] - ctx.rowptr[center_node]
    if fanout == -1:
        return degree
    if not ctx.replace:
        return min(fanout, degree)
    expected = fanout if degree > 0 else 0
    if ctx.weights is not None and degree > 0:
        row_weights = ctx.weights[ctx.rowptr[center_node]:ctx.rowptr[center_node + 1]]
        if not any(weight > 0.0 for weight in row_weights):
            return 0
    return expected


def _validate_weight_picks(ctx, hop, center_local, center_node, expected, picked):
    if ctx.weights is None or not ctx.return_edge_id:
        return
    row_begin, row_end = ctx.rowptr[center_node], ctx.rowptr[center_node + 1]
    positive = {edge for edge in range(row_begin, row_end) if ctx.weights[edge] > 0.0}
    picked_set = set(picked)
    if ctx.replace or expected <= len(positive):
        _require(picked_set.issubset(positive), (hop, center_local, picked, positive))
    else:
        _require(positive.issubset(picked_set), (hop, center_local, picked, positive))


def _validate_hop_centers(ctx, hop, fanout, frontier_begin, frontier_end,
                          center_edges, center_counts, temporal):
    for center_local in range(frontier_begin, frontier_end):
        center_node = (ctx.out_node_list[center_local][1] if ctx.disjoint
                       else ctx.out_node_list[center_local])
        picked = center_edges[center_local]
        expected = _expected_picked_count(ctx, center_node, fanout)
        if ctx.return_edge_id and not ctx.replace:
            _require(len(set(picked)) == len(picked), (hop, center_local, picked))
        if not temporal:
            _require(center_counts[center_local] == expected,
                     (hop, center_local, center_counts[center_local], expected, picked))
        if not temporal and fanout != -1:
            _validate_weight_picks(ctx, hop, center_local, center_node, expected, picked)


def validate_sample(
    rowptr,
    col,
    seed,
    num_neighbors,
    result,
    *,
    node_time=None,
    edge_time=None,
    seed_time=None,
    edge_weight=None,
    csc=False,
    replace=False,
    disjoint=False,
    temporal_strategy="uniform",
    return_edge_id=True,
):
    """Assert semantic invariants independent of the sampler's RNG."""
    _check_result_layout(result, seed, num_neighbors, return_edge_id)
    out_row, out_col, out_node, out_edge, node_counts, edge_counts = result
    out_node_list = out_node.cpu().tolist()
    out_edges = (
        out_row.cpu().tolist(),
        out_col.cpu().tolist(),
        out_edge.cpu().tolist() if return_edge_id else [None] * len(out_row.cpu().tolist()),
    )
    _validate_node_mapping(out_node, out_node_list, seed, disjoint)
    weights = edge_weight.cpu().tolist() if edge_weight is not None else None
    ctx = _ValidationContext(
        rowptr=rowptr, col=col, seed=seed, weights=weights, csc=csc,
        replace=replace, disjoint=disjoint, return_edge_id=return_edge_id,
        out_node_list=out_node_list, out_edges=out_edges)
    temporal = _temporal_mode(node_time, edge_time) != 0
    edge_offset = 0
    for hop, fanout in enumerate(num_neighbors):
        hop_edge_count = edge_counts[hop]
        frontier_begin = sum(node_counts[:hop])
        frontier_end = frontier_begin + node_counts[hop]
        center_edges, center_counts = _collect_hop_edges(
            ctx, hop, edge_offset, hop_edge_count, frontier_begin, frontier_end)
        _validate_hop_centers(
            ctx, hop, fanout, frontier_begin, frontier_end,
            center_edges, center_counts, temporal)
        edge_offset += hop_edge_count


def temporal_mode_of(node_time, edge_time):
    return _temporal_mode(node_time, edge_time)

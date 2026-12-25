# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent CPU specification of the sample_adj contract."""

import numpy as np
import torch

_MASK32 = 0xFFFFFFFF


def _as_list(tensor):
    return torch.as_tensor(tensor, dtype=torch.long).cpu().tolist()


def mix32(x):
    x = (x + 0x9E3779B9) & _MASK32
    x = ((x ^ (x >> 16)) * 0x85EBCA6B) & _MASK32
    x = ((x ^ (x >> 13)) * 0xC2B2AE35) & _MASK32
    return (x ^ (x >> 16)) & _MASK32


def _mix32_np(x):
    x = (x + np.uint32(0x9E3779B9)).astype(np.uint32, copy=False)
    x = ((x ^ (x >> np.uint32(16))) * np.uint32(0x85EBCA6B)).astype(np.uint32, copy=False)
    x = ((x ^ (x >> np.uint32(13))) * np.uint32(0xC2B2AE35)).astype(np.uint32, copy=False)
    return (x ^ (x >> np.uint32(16))).astype(np.uint32, copy=False)


def _row_edges(row_index, start, degree, num_neighbors, replace, seed):
    if num_neighbors < 0:
        return [start + j for j in range(degree)]
    if degree <= 0:
        return []
    if replace:
        if num_neighbors >= 256:
            j = np.arange(num_neighbors, dtype=np.uint32)
            base = np.uint32((seed ^ ((row_index * 0x9E3779B1) & _MASK32)) & _MASK32)
            state = _mix32_np(base ^ (j * np.uint32(0x85EBCA77)))
            local = (state.astype(np.uint64) * np.uint64(degree)) >> np.uint64(32)
            return local.astype(np.int64) + start
        edges = []
        for j in range(num_neighbors):
            state = mix32(seed ^ ((row_index * 0x9E3779B1) & _MASK32) ^
                          ((j * 0x85EBCA77) & _MASK32))
            local = (state * degree) >> 32
            edges.append(start + local)
        return edges
    need = min(degree, num_neighbors)
    remaining = degree
    edges = []
    for pos in range(degree):
        if need == 0:
            break
        if remaining <= need:
            pick = True
        else:
            state = mix32(seed ^ (((row_index + 1) * 0x9E3779B1) & _MASK32) ^
                          (((pos + 1) * 0x85EBCA77) & _MASK32))
            draw = (state * remaining) >> 32
            pick = draw < need
        if pick:
            edges.append(start + pos)
            need -= 1
        remaining -= 1
    return edges


def _collect_row_edges(rp, ci, ii, seed_pos, num_neighbors, replace, seed):
    row_edges = []
    sampled_targets = set()
    ci_np = None
    for row_index, src in enumerate(ii):
        start = rp[src]
        degree = rp[src + 1] - start
        edges = _row_edges(row_index, start, degree, num_neighbors, replace, seed)
        row_edges.append(edges)
        if isinstance(edges, np.ndarray):
            if ci_np is None:
                ci_np = np.asarray(ci, dtype=np.int64)
            targets = np.unique(ci_np[edges]).tolist()
        else:
            targets = (ci[edge] for edge in edges)
        sampled_targets.update(t for t in targets if t not in seed_pos)
    return row_edges, sampled_targets, ci_np


def _pack_reference_numpy(row_edges, ci, ci_np, n, local_map, n_id_list, dtype):
    if ci_np is None:
        ci_np = np.asarray(ci, dtype=np.int64)
    local_map_np = np.full(max(n, max(local_map, default=0) + 1), -1, dtype=np.int64)
    for k_node, v_local in local_map.items():
        local_map_np[k_node] = v_local
    out_rowptr = [0]
    col_chunks = []
    eid_chunks = []
    total = 0
    for edges in row_edges:
        e_arr = edges if isinstance(edges, np.ndarray) else np.asarray(edges, dtype=np.int64)
        if e_arr.size:
            c_arr = local_map_np[ci_np[e_arr]]
            order = np.lexsort((e_arr, c_arr))
            col_chunks.append(c_arr[order])
            eid_chunks.append(e_arr[order])
            total += int(e_arr.size)
        out_rowptr.append(total)
    out_col = torch.from_numpy(np.concatenate(col_chunks)).to(dtype) if col_chunks else torch.empty(0, dtype=dtype)
    out_eid = torch.from_numpy(np.concatenate(eid_chunks)).to(dtype) if eid_chunks else torch.empty(0, dtype=dtype)
    return (
        torch.tensor(out_rowptr, dtype=dtype),
        out_col,
        torch.tensor(n_id_list, dtype=dtype),
        out_eid,
    )


def reference(rowptr, col, idx, num_neighbors, replace=False, seed=0, dtype=torch.int64):
    """Exact CPU output of the deterministic NPU sample_adj kernel."""
    rp = _as_list(rowptr)
    ci = _as_list(col)
    ii = _as_list(idx)
    n = max(len(rp) - 1, 0)
    seed_pos = {node: pos for pos, node in enumerate(ii)}
    row_edges, sampled_targets, ci_np = _collect_row_edges(
        rp, ci, ii, seed_pos, num_neighbors, replace, seed
    )

    new_nodes = sorted(sampled_targets)
    n_id_list = list(ii) + new_nodes
    local_map = dict(seed_pos)
    clear_count = len(ii)
    for rank, node in enumerate(new_nodes):
        local_map[node] = clear_count + rank

    if any(isinstance(edges, np.ndarray) for edges in row_edges):
        return _pack_reference_numpy(row_edges, ci, ci_np, n, local_map, n_id_list, dtype)

    out_rowptr = [0]
    out_col_list = []
    out_eid_list = []
    for edges in row_edges:
        pairs = sorted((local_map[ci[edge]], edge) for edge in edges)
        out_col_list.extend(pair[0] for pair in pairs)
        out_eid_list.extend(pair[1] for pair in pairs)
        out_rowptr.append(len(out_col_list))

    return (
        torch.tensor(out_rowptr, dtype=dtype),
        torch.tensor(out_col_list, dtype=dtype),
        torch.tensor(n_id_list, dtype=dtype),
        torch.tensor(out_eid_list, dtype=dtype),
    )


def _check_header(ii, orp, oc, ni, ei):
    if len(orp) != len(ii) + 1:
        raise AssertionError("out_rowptr must have idx.numel() + 1 entries")
    if orp[0] != 0 or orp[-1] != len(oc):
        raise AssertionError("out_rowptr must start at 0 and end at col.numel()")
    if len(oc) != len(ei):
        raise AssertionError("out_col and e_id lengths differ")
    if ni[:len(ii)] != ii:
        raise AssertionError("n_id must start with idx")
    if len(set(ni)) != len(ni) and len(set(ii)) == len(ii):
        raise AssertionError("n_id must be unique for unique idx")
    if len(ni) < len(ii) or min(ni, default=0) < 0:
        raise AssertionError("n_id node out of range")


def _expected_row_count(degree, num_neighbors, replace):
    if num_neighbors < 0:
        return degree
    if replace:
        return num_neighbors if degree > 0 else 0
    return min(degree, num_neighbors)


def _check_row_edges(row, src, rp, row_eid, replace):
    if any(edge < rp[src] or edge >= rp[src + 1] for edge in row_eid):
        raise AssertionError(f"row {row}: edge id out of row range")
    if not replace and len(set(row_eid)) != len(row_eid):
        raise AssertionError(f"row {row}: duplicate edge without replacement")


def _check_row_columns(row, ci, ni, oc, row_eid, start, end):
    if any(oc[p] < 0 or oc[p] >= len(ni) for p in range(start, end)):
        raise AssertionError(f"row {row}: local column out of range")
    if any(ni[oc[p]] != ci[row_eid[p - start]] for p in range(start, end)):
        raise AssertionError(f"row {row}: local column does not map to target")
    if any(oc[p] > oc[p + 1] for p in range(start, end - 1)):
        raise AssertionError(f"row {row}: columns are not sorted")


def check_contract(rowptr, col, idx, out_rowptr, out_col, n_id, e_id, num_neighbors,
                   replace=False):
    """Validate structural invariants independent of RNG."""
    rp = _as_list(rowptr)
    ci = _as_list(col)
    ii = _as_list(idx)
    orp = _as_list(out_rowptr)
    oc = _as_list(out_col)
    ni = _as_list(n_id)
    ei = _as_list(e_id)
    _check_header(ii, orp, oc, ni, ei)
    for row, src in enumerate(ii):
        start, end = orp[row], orp[row + 1]
        degree = rp[src + 1] - rp[src]
        expected = _expected_row_count(degree, num_neighbors, replace)
        if end - start != expected:
            raise AssertionError(f"row {row}: count {end - start} != {expected}")
        row_eid = ei[start:end]
        _check_row_edges(row, src, rp, row_eid, replace)
        _check_row_columns(row, ci, ni, oc, row_eid, start, end)


def make_csr(num_nodes, num_edges, dtype=torch.int64, seed=0):
    generator = torch.Generator().manual_seed(seed)
    if num_nodes == 0:
        return torch.zeros(1, dtype=dtype), torch.empty(0, dtype=dtype)
    degrees = torch.full((num_nodes,), num_edges // num_nodes, dtype=torch.long)
    degrees[:num_edges % num_nodes] += 1
    rowptr = torch.zeros(num_nodes + 1, dtype=torch.long)
    rowptr[1:] = torch.cumsum(degrees, 0)
    col = torch.randint(num_nodes, (num_edges,), generator=generator, dtype=torch.long)
    return rowptr.to(dtype), col.to(dtype)


def make_idx(num_nodes, count, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randperm(num_nodes, generator=generator, dtype=torch.long)[:count]

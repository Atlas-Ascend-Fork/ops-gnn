# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent CPU specification of the sample contract (arch22 and arch35)."""

import torch

_MASK32 = 0xFFFFFFFF


def _as_list(tensor):
    return torch.as_tensor(tensor, dtype=torch.long).cpu().tolist()


def mix32(x):
    x = (x + 0x9E3779B9) & _MASK32
    x = ((x ^ (x >> 16)) * 0x85EBCA6B) & _MASK32
    x = ((x ^ (x >> 13)) * 0xC2B2AE35) & _MASK32
    return (x ^ (x >> 16)) & _MASK32


def _row_values(row_index, start, finish, col, num_neighbors, seed):
    if finish <= start:
        return [0] * num_neighbors
    degree = finish - start
    values = []
    for j in range(num_neighbors):
        state = mix32(seed ^ ((row_index * 0x9E3779B1) & _MASK32) ^
                      ((j * 0x85EBCA77) & _MASK32))
        local = (state * degree) >> 32
        values.append(col[start + local])
    return values


def reference(rowptr, col, num_neighbors, subset=None, seed=0, dtype=torch.int64):
    """Exact CPU output of the deterministic NPU sample kernel."""
    rp = _as_list(rowptr)
    ci = _as_list(col)
    num_nodes = max(len(rp) - 1, 0)
    rows = list(range(num_nodes)) if subset is None else _as_list(subset)
    out = torch.empty((len(rows), num_neighbors), dtype=dtype)
    for row_index, src in enumerate(rows):
        if src < 0 or src >= num_nodes:
            out[row_index].zero_()
            continue
        start = max(rp[src], 0)
        finish = min(rp[src + 1], len(ci))
        values = _row_values(row_index, start, finish, ci, num_neighbors, seed)
        out[row_index] = torch.tensor(values, dtype=dtype)
    return out


def _row_neighbors(rp, ci, src):
    if 0 <= src < len(rp) - 1:
        start = max(rp[src], 0)
        finish = min(rp[src + 1], len(ci))
        return set(ci[start:finish])
    return set()


def _check_row_values(row_index, neighbors, row_values):
    for value in row_values:
        if not neighbors and value != 0:
            raise AssertionError(f"isolated row {row_index} expected 0, got {value}")
        if neighbors and value not in neighbors:
            raise AssertionError(f"row {row_index}: {value} is not a neighbor")


def check_sample(rowptr, col, subset, output, num_neighbors):
    """Validate output shape, row ranges, and neighbor membership."""
    rp = _as_list(rowptr)
    ci = _as_list(col)
    rows = list(range(max(len(rp) - 1, 0))) if subset is None else _as_list(subset)
    if tuple(output.shape) != (len(rows), num_neighbors):
        raise AssertionError(f"output shape {tuple(output.shape)} != {(len(rows), num_neighbors)}")
    values = output.cpu().tolist()
    for row_index, src in enumerate(rows):
        neighbors = _row_neighbors(rp, ci, src)
        _check_row_values(row_index, neighbors, values[row_index])
    return {"rows": len(rows), "samples": num_neighbors}


def make_csr(num_nodes, num_edges, dtype=torch.int64, isolated=False, seed=0):
    """Build a balanced CSR graph, optionally leaving one row isolated."""
    generator = torch.Generator().manual_seed(seed)
    if num_nodes == 0:
        return torch.zeros(1, dtype=dtype), torch.empty(0, dtype=dtype)
    degrees = torch.full((num_nodes,), num_edges // num_nodes, dtype=torch.long)
    degrees[:num_edges % num_nodes] += 1
    if isolated and num_edges > 0:
        moved = int(degrees[0])
        degrees[0] = 0
        degrees[1] += moved
    rowptr = torch.zeros(num_nodes + 1, dtype=torch.long)
    rowptr[1:] = torch.cumsum(degrees, 0)
    col = torch.randint(num_nodes, (num_edges,), generator=generator, dtype=torch.long)
    return rowptr.to(dtype), col.to(dtype)


def make_subset(num_nodes, count, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randperm(num_nodes, generator=generator, dtype=torch.long)[:count]

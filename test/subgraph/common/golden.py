# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent CPU specification of the subgraph contract (arch22 and arch35)."""

import torch


def _as_list(tensor):
    return torch.as_tensor(tensor, dtype=torch.long).cpu().tolist()


def reference(rowptr, col, nodes, dtype=torch.int64):
    """Exact induced CSR subgraph ``(out_rowptr, out_col, out_eid)`` on CPU."""
    rp = _as_list(rowptr)
    ci = _as_list(col)
    nd = _as_list(nodes)
    mapping = {node: position for position, node in enumerate(nd)}

    out_rowptr = [0]
    out_col = []
    out_eid = []
    for node in nd:
        for edge in range(rp[node], rp[node + 1]):
            mapped = mapping.get(ci[edge])
            if mapped is not None:
                out_col.append(mapped)
                out_eid.append(edge)
        out_rowptr.append(len(out_col))

    return (torch.tensor(out_rowptr, dtype=dtype),
            torch.tensor(out_col, dtype=dtype),
            torch.tensor(out_eid, dtype=dtype))


def _check_row_edge_ids(row, rp, ci, nd, out_rowptr, out_eid, mapping):
    previous = -1
    row_start = rp[nd[row]]
    row_end = rp[nd[row] + 1]
    for position in range(out_rowptr[row], out_rowptr[row + 1]):
        eid = out_eid[position]
        if eid <= previous:
            raise AssertionError(
                f"row {row}: edge IDs not strictly increasing ({previous} -> {eid})")
        previous = eid
        if not (row_start <= eid < row_end):
            raise AssertionError(
                f"row {row}: edge ID {eid} outside node {nd[row]}'s CSR row")
        if mapping.get(ci[eid]) is None:
            raise AssertionError(f"row {row}: kept edge {eid} leaves the node subset")


def _check(out_rp, q):
    if len(out_rp) != q + 1:
        raise AssertionError(f"out_rowptr length {len(out_rp)} != {q + 1}")
    if out_rp[0] != 0:
        raise AssertionError(f"out_rowptr[0] = {out_rp[0]} != 0")
    if any(out_rp[i] > out_rp[i + 1] for i in range(q)):
        raise AssertionError("out_rowptr is not nondecreasing")


def _check_destinations(out_col_list, total, q):
    if len(out_col_list) != total:
        raise AssertionError(f"out_col length {len(out_col_list)} != out_rowptr[-1] {total}")
    if any(dst < 0 or dst >= q for dst in out_col_list):
        raise AssertionError("out_col value outside [0, len(nodes))")


def _check_row_destinations(row, ci, mapping, out_rp, out_eid_list, out_col_list):
    for position in range(out_rp[row], out_rp[row + 1]):
        kept_dst = ci[out_eid_list[position]]
        if mapping.get(kept_dst) != out_col_list[position]:
            raise AssertionError(
                f"row {row}: destination mismatch at output position {position}")


def _check_edge_ids(rp, ci, nd, out_rp, out_col_list, out_eid_list, mapping):
    q = len(nd)
    total = out_rp[-1]
    if len(out_eid_list) != total:
        raise AssertionError(f"out_eid length {len(out_eid_list)} != out_rowptr[-1] {total}")
    for row in range(q):
        _check_row_edge_ids(row, rp, ci, nd, out_rp, out_eid_list, mapping)
        _check_row_destinations(row, ci, mapping, out_rp, out_eid_list, out_col_list)


def check_contract(rowptr, col, nodes, out_rowptr, out_col, out_eid=None):
    """Validate the public contract; raise AssertionError on the first fault."""
    rp = _as_list(rowptr)
    ci = _as_list(col)
    nd = _as_list(nodes)
    q = len(nd)
    out_rp = _as_list(out_rowptr)
    _check(out_rp, q)
    total = out_rp[-1]
    out_col_list = _as_list(out_col)
    _check_destinations(out_col_list, total, q)
    mapping = {node: position for position, node in enumerate(nd)}
    if out_eid is not None:
        out_eid_list = _as_list(out_eid)
        _check_edge_ids(rp, ci, nd, out_rp, out_col_list, out_eid_list, mapping)
    return {"nodes": q, "edges": total}


def make_csr(n, e, dtype=torch.int64, skew=False, seed=0):
    """CSR graph whose degrees are as even as possible (or one heavy row)."""
    generator = torch.Generator().manual_seed(seed)
    if n == 0:
        return torch.zeros(1, dtype=dtype), torch.empty(0, dtype=dtype)
    if skew and n > 1 and e > 0:
        heavy = e // 2
        rest = e - heavy
        degrees = torch.full((n,), rest // (n - 1), dtype=torch.long)
        degrees[0] = heavy
        degrees[1:1 + (rest % (n - 1))] += 1
    else:
        degrees = torch.full((n,), e // n, dtype=torch.long)
        degrees[:e % n] += 1
    rowptr = torch.zeros(n + 1, dtype=torch.long)
    rowptr[1:] = torch.cumsum(degrees, 0)
    col = torch.randint(n, (e,), generator=generator, dtype=torch.long)
    return rowptr.to(dtype), col.to(dtype)


def make_nodes(n, q, seed=0, include_first=False):
    """Unique node subset of size ``q`` in random order (not sorted)."""
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=generator, dtype=torch.long)[:q]
    if include_first and q > 0 and not (perm == 0).any():
        perm[0] = 0
    return perm

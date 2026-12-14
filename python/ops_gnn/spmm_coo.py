# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Generalized COO SpMM implemented with ops-gnn tensor interfaces.

The operator mirrors ``dgl.ops.gspmm`` on a COO edge list: it applies a binary
message operator to the source and edge features of every edge and reduces the
messages on the destination nodes. Native execution covers float16/float32,
two- and three-dimensional features and both plain and batched layouts. Layouts
that need broadcasting fall back to torch on the same device for float32 and
are rejected for float16, matching the DGL Ascend dispatch.
"""
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from . import _pybind

_MESSAGE_OPS = ("copy_lhs", "copy_rhs", "add", "sub", "mul", "div")
_REDUCE_OPS = ("sum", "max", "min")
_NATIVE_DTYPES = (torch.float16, torch.float32)
_OPTION_DEFAULTS = {
    "rhs": None,
    "num_rows": None,
    "num_cols": None,
    "data": None,
    "op": "copy_lhs",
    "reduce": "sum",
    "out": None,
    "return_arg": False,
}


@dataclass(frozen=True)
class _SpmmCooRequest:
    row: torch.Tensor
    col: torch.Tensor
    x: Optional[torch.Tensor]
    rhs: Optional[torch.Tensor]
    num_rows: Optional[int]
    num_cols: Optional[int]
    data: Optional[torch.Tensor]
    op: str
    reduce: str
    out: Optional[torch.Tensor]
    return_arg: bool


def _parse_call_options(api: str, args: tuple, kwargs: dict) -> dict:
    names = tuple(_OPTION_DEFAULTS)
    if len(args) > len(names):
        raise TypeError(f"{api} accepts at most eleven positional arguments")
    options = dict(_OPTION_DEFAULTS)
    for name, value in zip(names, args):
        if name in kwargs:
            raise TypeError(f"{api} got multiple values for argument '{name}'")
        options[name] = value
    unexpected = set(kwargs) - set(names)
    if unexpected:
        name = sorted(unexpected)[0]
        raise TypeError(f"{api} got an unexpected keyword argument '{name}'")
    options.update(kwargs)
    return options


def _validate_options(op: str, reduce: str) -> None:
    if not isinstance(op, str) or op not in _MESSAGE_OPS:
        raise RuntimeError("spmm_coo: op must be add, sub, mul, div, copy_lhs or copy_rhs")
    if not isinstance(reduce, str) or reduce not in _REDUCE_OPS:
        raise RuntimeError("spmm_coo: reduce must be sum, max or min")


def _normalize_operands(x: Optional[torch.Tensor],
                        rhs: Optional[torch.Tensor],
                        op: str) -> Tuple[Optional[torch.Tensor],
                                           Optional[torch.Tensor]]:
    if op == "copy_lhs":
        if x is None or rhs is not None:
            raise ValueError("copy_lhs requires x and does not accept rhs")
        return x, None
    if op == "copy_rhs":
        if rhs is not None:
            if x is not None:
                raise ValueError(
                    "copy_rhs accepts edge features through either x or rhs, not both")
            return None, rhs
        if x is None:
            raise ValueError("copy_rhs requires edge features")
        return None, x
    if x is None or rhs is None:
        raise ValueError(f"{op} requires both x and rhs")
    return x, rhs


def _check_ids(row: torch.Tensor, col: torch.Tensor,
               data: Optional[torch.Tensor]) -> None:
    for name, value in (("row", row), ("col", col)):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a Tensor")
        if value.dim() != 1:
            raise ValueError(f"{name} must be 1-D")
        if value.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"{name} dtype must be int32 or int64")
    if row.numel() != col.numel():
        raise ValueError("row and col must have the same length")
    if row.dtype != col.dtype:
        raise ValueError("row and col must share one index dtype")
    if data is not None:
        if not isinstance(data, torch.Tensor):
            raise TypeError("data must be a Tensor")
        if data.dim() != 1 or data.numel() != row.numel():
            raise ValueError("data must be 1-D with one entry per COO edge")
        if data.dtype != row.dtype:
            raise ValueError("data must share the row index dtype")


def _is_native(lhs: Optional[torch.Tensor],
               edge: Optional[torch.Tensor]) -> bool:
    features = [value for value in (lhs, edge) if value is not None]
    if not features:
        return False
    if any(value.device.type != "npu" for value in features):
        return False
    if any(value.dtype not in _NATIVE_DTYPES for value in features):
        return False
    if any(value.dim() not in (2, 3) for value in features):
        return False
    if lhs is not None and edge is not None:
        if lhs.dim() != edge.dim():
            return False
        if tuple(lhs.shape[1:]) != tuple(edge.shape[1:]):
            return False
    return True


def _operand(value: Optional[torch.Tensor],
             name: str) -> Optional[torch.Tensor]:
    if value is None:
        return None
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a Tensor")
    return value


def _resolve_num_cols(num_cols: Optional[int],
                      out: Optional[torch.Tensor]) -> int:
    if out is not None:
        if num_cols is not None and num_cols != out.shape[0]:
            raise ValueError("num_cols and out.size(0) disagree")
        return int(out.shape[0])
    if num_cols is None:
        raise ValueError("num_cols is required when out is omitted")
    if isinstance(num_cols, bool) or not isinstance(num_cols, int) or num_cols < 0:
        raise ValueError("num_cols must be a nonnegative integer")
    return int(num_cols)


def _lift_rank(value: Optional[torch.Tensor]) -> Tuple[Optional[torch.Tensor], bool]:
    if value is not None and value.dim() == 1:
        return value.unsqueeze(-1), True
    return value, False


def _write_out(result: torch.Tensor, out: Optional[torch.Tensor]) -> torch.Tensor:
    if out is None:
        return result
    if out.shape != result.shape or out.dtype != result.dtype or out.device != result.device:
        raise RuntimeError("out must match the result shape, dtype and device")
    if not out.is_contiguous() or out.requires_grad:
        raise RuntimeError("out must be contiguous and must not require gradients")
    out.copy_(result)
    return out


def _scatter_reduce(msg: torch.Tensor, dest: torch.Tensor, reduce: str,
                    num_cols: int):
    """Reduce ``msg`` onto ``dest`` rows and report the competing messages.

    ``max``/``min`` follow the strict comparison of the native kernel and the
    reference: a message replaces the accumulator only when it is strictly
    greater/smaller, so NaNs and the reduction identity never win. ``winners``
    marks the messages allowed to compete and is reused by the argument pass so
    cells holding only NaN/identity messages keep the zero argument.
    """
    shape = (num_cols,) + tuple(msg.shape[1:])
    index = dest.view(-1, *([1] * (msg.dim() - 1))).expand_as(msg)
    if reduce == "sum":
        result = torch.zeros(shape, dtype=msg.dtype, device=msg.device)
        result.scatter_add_(0, index, msg)
        return result, None
    identity = float("-inf") if reduce == "max" else float("inf")
    winners = msg > identity if reduce == "max" else msg < identity
    result = torch.full(shape, identity, dtype=msg.dtype, device=msg.device)
    result.scatter_reduce_(0, index, msg.masked_fill(~winners, identity),
                           reduce="amax" if reduce == "max" else "amin",
                           include_self=True)
    return result, winners


def _fallback_args(msg: torch.Tensor, row: torch.Tensor, col: torch.Tensor,
                   edge_ids: torch.Tensor, lhs: Optional[torch.Tensor],
                   red: Optional[torch.Tensor], reduce: str,
                   num_cols: int, row_extrema: torch.Tensor,
                   winners: torch.Tensor):
    """Return ``(arg_x, arg_y)`` for a max/min reduction without per-node loops.

    Each destination row's extremum was already reduced into ``row_extrema``;
    broadcasting it back onto the landing edges marks every competing message
    that attains it with ``winners & (msg == row_extrema[col])``. An ``amin``
    scatter over the original edge positions then keeps the earliest achieving
    edge per (row, feature) cell, so ties go to the first edge (matching
    ``torch.max``/``torch.min`` and the reference strict comparison). Cells with
    no competing message, including all-NaN cells, keep the literal ``0``
    argument, matching the zero-initialized buffers.
    """
    if lhs is None and red is None:
        return None, None
    feat_shape = msg.shape[1:]
    shape = (num_cols,) + tuple(feat_shape)
    device = msg.device
    if msg.shape[0] == 0:
        arg_x = (torch.zeros(shape, dtype=row.dtype, device=device)
                 if lhs is not None else None)
        arg_y = (torch.zeros(shape, dtype=row.dtype, device=device)
                 if red is not None else None)
        return arg_x, arg_y
    inner = [1] * len(feat_shape)
    col_long = col.to(torch.int64)
    hit = winners & torch.eq(msg, row_extrema.index_select(0, col_long))
    positions = torch.arange(msg.shape[0], dtype=torch.int64, device=device)
    pos_view = positions.view(-1, *inner).expand_as(msg)
    sentinel = int(msg.shape[0])
    scores = torch.where(hit, pos_view, torch.full_like(pos_view, sentinel))
    index = col_long.view(-1, *inner).expand_as(msg)
    arg_pos = torch.full(shape, sentinel, dtype=torch.int64, device=device)
    arg_pos.scatter_reduce_(0, index, scores, reduce="amin", include_self=True)
    empty = arg_pos == sentinel
    arg_pos = arg_pos.masked_fill(empty, 0)
    flat = arg_pos.reshape(-1)
    arg_x = None
    if lhs is not None:
        arg_x = row.index_select(0, flat).view(shape).masked_fill(empty, 0).to(row.dtype)
    arg_y = None
    if red is not None:
        arg_y = edge_ids.index_select(0, flat).view(shape).masked_fill(empty, 0).to(row.dtype)
    return arg_x, arg_y


def _fallback(row: torch.Tensor, col: torch.Tensor,
              lhs: Optional[torch.Tensor], edge: Optional[torch.Tensor],
              data: Optional[torch.Tensor], num_cols: int,
              op: str, reduce: str, out: Optional[torch.Tensor],
              return_arg: bool):
    feat = lhs if lhs is not None else edge
    device = feat.device
    edge_ids = data if data is not None else torch.arange(
        row.numel(), dtype=row.dtype, device=device)
    row_long = row.to(torch.int64)
    edge_long = edge_ids.to(torch.int64)
    if op == "copy_lhs":
        msg = lhs.index_select(0, row_long)
    elif op == "copy_rhs":
        msg = edge.index_select(0, edge_long)
    else:
        left = lhs.index_select(0, row_long)
        right = edge.index_select(0, edge_long)
        left, right = torch.broadcast_tensors(left, right)
        if op == "add":
            msg = left + right
        elif op == "sub":
            msg = left - right
        elif op == "mul":
            msg = left * right
        else:
            msg = left / right
    result, winners = _scatter_reduce(msg, col, reduce, num_cols)
    result = _write_out(result, out)
    if not return_arg or reduce == "sum":
        return result, None if not return_arg else (None, None)
    args = _fallback_args(msg, row, col, edge_ids, lhs, edge, reduce, num_cols,
                          result, winners)
    return result, args


def _run_native(request: _SpmmCooRequest, lhs: Optional[torch.Tensor],
                edge: Optional[torch.Tensor], total_cols: int,
                squeezed: bool, out: Optional[torch.Tensor],
                out_lifted: bool):
    result, arg_x, arg_y = _pybind.spmm_coo(
        request.row, request.col, lhs, edge, request.num_rows, total_cols,
        request.data, request.op, request.reduce, out,
        bool(request.return_arg and request.reduce != "sum"))
    if squeezed:
        result = result.squeeze(-1)
        arg_x = None if arg_x is None else arg_x.squeeze(-1)
        arg_y = None if arg_y is None else arg_y.squeeze(-1)
    if out_lifted:
        result = request.out
    if not request.return_arg:
        return result
    if request.reduce == "sum":
        return result, (None, None)
    return result, (arg_x, arg_y)


def _run_fallback(request: _SpmmCooRequest, lhs: Optional[torch.Tensor],
                  edge: Optional[torch.Tensor], total_cols: int,
                  squeezed: bool, out: Optional[torch.Tensor],
                  out_lifted: bool):
    feat = lhs if lhs is not None else edge
    if feat.dtype == torch.float16:
        raise RuntimeError(
            "spmm_coo: float16 requires matching 2-D/3-D operands without broadcasting")
    result, args = _fallback(request.row, request.col, lhs, edge, request.data,
                             total_cols, request.op, request.reduce, out,
                             request.return_arg)
    if squeezed:
        result = result.squeeze(-1)
        if isinstance(args, tuple):
            args = tuple(None if value is None else value.squeeze(-1)
                         for value in args)
    if out_lifted:
        result = request.out
    if not request.return_arg:
        return result
    return result, args


def _spmm_coo(request: _SpmmCooRequest):
    _validate_options(request.op, request.reduce)
    _check_ids(request.row, request.col, request.data)
    lhs, edge = _normalize_operands(_operand(request.x, "x"),
                                    _operand(request.rhs, "rhs"), request.op)
    lhs, lhs_lifted = _lift_rank(lhs)
    edge, edge_lifted = _lift_rank(edge)
    total_cols = _resolve_num_cols(request.num_cols, request.out)
    squeezed = lhs_lifted or edge_lifted
    out, out_lifted = _lift_rank(request.out) if squeezed else (request.out, False)
    if _is_native(lhs, edge):
        return _run_native(request, lhs, edge, total_cols, squeezed, out,
                           out_lifted)
    return _run_fallback(request, lhs, edge, total_cols, squeezed, out,
                         out_lifted)


def spmm_coo(row: torch.Tensor, col: torch.Tensor,
             x: Optional[torch.Tensor] = None, *args, **kwargs):
    """Generalized COO SpMM on NPU.

    For every edge ``e`` the message ``op(x[row[e]], rhs[data[e]])`` is reduced
    onto destination node ``col[e]``. ``row``/``col`` hold the source and
    destination ids, ``x`` the source features, ``rhs`` the edge features and
    ``data`` the edge-to-row mapping when the edge features are not in COO
    order (default: the edge position). ``num_rows`` is the number of source
    nodes (inferred from ``x``), ``num_cols`` the number of destination nodes
    (inferred from ``out`` when given). A one-dimensional feature vector accepts
    a one-dimensional ``out``; the supplied buffer is written in place and
    returned unchanged.

    Supported message operations are ``copy_lhs``, ``copy_rhs``, ``add``,
    ``sub``, ``mul`` and ``div``; reductions are ``sum``, ``max`` and ``min``.
    Empty destination rows hold ``0`` for ``sum`` and the reduction identity
    (``-inf`` for ``max``, ``inf`` for ``min``). With ``return_arg=True`` a
    ``max``/``min`` reduction also returns the winning source id and edge id as
    ``(out, (arg_x, arg_y))``, mirroring ``dgl.ops.gspmm``; unused arguments are
    ``None`` and ``sum`` returns ``(out, (None, None))``.

    Layouts that need broadcasting (or operators whose operands have different
    ranks) run a torch fallback on its own device for float32 and raise for
    float16, matching the DGL Ascend dispatch.
    """
    options = _parse_call_options("spmm_coo", args, kwargs)
    return _spmm_coo(_SpmmCooRequest(row, col, x, **options))

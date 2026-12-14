# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent PyTorch reference for COO SpMM, usable on CPU without ops_gnn.

The reference follows the DGL Ascend semantics exactly: messages are computed in
float32 (float16 inputs are widened), reductions use strict comparisons so the
first maximal/minimal message wins, empty destination rows hold the reduction
identity (``-inf`` for max, ``inf`` for min) and float16 results are rounded
once after the reduction.
"""
import torch


def _message(lhs, rhs, src, eid, op):
    if op == "copy_lhs":
        return lhs[src].clone()
    if op == "copy_rhs":
        return rhs[eid].clone()
    left = lhs[src]
    right = rhs[eid]
    left, right = torch.broadcast_tensors(left, right)
    if op == "add":
        return left + right
    if op == "sub":
        return left - right
    if op == "mul":
        return left * right
    return left / right


def _resolve_num_cols(col, num_cols, nnz):
    if num_cols is not None:
        return num_cols
    return int(col.max().item()) + 1 if nnz else 0


def _empty_output(shape, work, reduce):
    if reduce == "sum":
        return torch.zeros(shape, dtype=work)
    value = float("-inf") if reduce == "max" else float("inf")
    return torch.full(shape, value, dtype=work)


def _arg_buffers(shape, row, wants_arg, use_lhs, use_rhs):
    arg_x = torch.zeros(shape, dtype=row.dtype) if wants_arg and use_lhs else None
    arg_y = torch.zeros(shape, dtype=row.dtype) if wants_arg and use_rhs else None
    return arg_x, arg_y


def _accumulate(out, msg, dst, reduce, src, eid, arg_x, arg_y):
    if reduce == "sum":
        out[dst] = out[dst] + msg
        return
    mask = out[dst] < msg if reduce == "max" else out[dst] > msg
    out[dst] = torch.where(mask, msg, out[dst])
    if arg_x is not None:
        arg_x[dst] = torch.where(mask, torch.full_like(arg_x[dst], src), arg_x[dst])
    if arg_y is not None:
        arg_y[dst] = torch.where(mask, torch.full_like(arg_y[dst], eid), arg_y[dst])


def _reference_result(out, dtype, reduce, return_arg, arg_x, arg_y):
    result = out.to(dtype)
    if not return_arg:
        return result
    if reduce == "sum":
        return result, (None, None)
    return result, (arg_x, arg_y)


def spmm_coo_reference(row, col, x=None, rhs=None, data=None, num_cols=None,
                       op="copy_lhs", reduce="sum", return_arg=False):
    """Return ``out`` or ``(out, (arg_x, arg_y))`` for a COO SpMM."""
    row = torch.as_tensor(row)
    col = torch.as_tensor(col)
    nnz = row.numel()
    num_cols = _resolve_num_cols(col, num_cols, nnz)
    feat = x if x is not None else rhs
    shape = (num_cols,) + tuple(feat.shape[1:])
    work = torch.float32 if feat.dtype == torch.float16 else feat.dtype
    out = _empty_output(shape, work, reduce)

    use_lhs = x is not None
    use_rhs = rhs is not None
    lhs_f = x.to(work) if use_lhs else None
    rhs_f = rhs.to(work) if use_rhs else None
    wants_arg = return_arg and reduce != "sum"
    arg_x, arg_y = _arg_buffers(shape, row, wants_arg, use_lhs, use_rhs)

    for edge in range(nnz):
        src = int(row[edge].item())
        dst = int(col[edge].item())
        eid = int(data[edge].item()) if data is not None else edge
        msg = _message(lhs_f, rhs_f, src, eid, op)
        _accumulate(out, msg, dst, reduce, src, eid, arg_x, arg_y)

    return _reference_result(out, feat.dtype, reduce, return_arg, arg_x, arg_y)

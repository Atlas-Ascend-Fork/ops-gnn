# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU golden reference of ``ops_gnn.spmm_csr_hetero``.

The reference follows the DGL local-id convention: relation ``r`` reads source
row ``node_ptr[rel_src_type[r]] + indices[e]`` and edge ``e`` inside its block
maps to the global edge ``rel_ptr[r] + e``. Messages and the accumulator are
float32 and the result is rounded once, matching the device kernels.
"""
import torch


def _operand(value, features, accumulate):
    if value is None:
        return None
    if value.dim() == 1:
        return value.reshape(value.size(0), 1).to(accumulate)
    return value.reshape(value.size(0), features).to(accumulate)


def _feature_layout(x, rhs):
    """Output dtype, feature extent and rank of the operand pair."""
    dtype = (x if x is not None else rhs).dtype
    features = 1
    rank = 1
    for value in (x, rhs):
        if value is not None:
            rank = max(rank, value.dim())
            if value.dim() == 2:
                features = value.size(1)
    return dtype, features, rank


def _row_messages(source, edge, columns, op, edge_start, begin, end, source_base):
    """Messages of the edges ``[begin, end)`` of one row."""
    if op == "copy_rhs":
        return edge[edge_start + begin:edge_start + end]
    index = columns[edge_start + begin:edge_start + end] + source_base
    if op == "copy_lhs":
        return source[index]
    left = source[index]
    right = edge[edge_start + begin:edge_start + end]
    if op == "add":
        return left + right
    if op == "sub":
        return left - right
    if op == "mul":
        return left * right
    return left / right


def _reduce_messages(messages, reduce):
    """Reduction of one row; ``mean`` divides by the row's edge count."""
    if reduce in ("sum", "mean"):
        total = messages.sum(dim=0)
        return total / float(messages.size(0)) if reduce == "mean" else total
    if reduce == "max":
        return messages.max(dim=0).values
    return messages.min(dim=0).values


def _row_magnitude(messages, reduce):
    """Largest ``sum |message|`` of one row, used to bound its fp32 error."""
    magnitude = messages.abs().sum(dim=0).max()
    if reduce == "mean":
        return magnitude / float(messages.size(0))
    return magnitude


def _write_empty_row(result, output_row, reduce, empty):
    """A row without edges keeps the identity of the reduction."""
    if reduce in ("min", "max"):
        result[output_row].fill_(empty)


def hetero_reference(indptr, indices, *, rel_ptr, dst_ptr, node_ptr,
                     rel_src_type, x=None, rhs=None, op="copy_lhs",
                     reduce="sum", empty_value=None,
                     accumulate=torch.float32, with_scale=False):
    """Reference of one heterogeneous SpMM call.

    ``accumulate`` selects the working precision: the functional tests keep the
    float32 accumulator of the kernel, while the benchmark asks for float64 so
    the fp32 error of the kernel can be measured. ``with_scale`` also returns,
    per output row, the largest ``sum |message|`` of that row, which bounds the
    fp32 accumulation error of that row.
    """
    rel = [int(value) for value in rel_ptr.tolist()]
    dst = [int(value) for value in dst_ptr.tolist()]
    node = [int(value) for value in node_ptr.tolist()]
    source_types = [int(value) for value in rel_src_type.tolist()]
    pointers = indptr.to(torch.int64)
    columns = indices.to(torch.int64)

    dtype, features, rank = _feature_layout(x, rhs)
    source = _operand(x, features, accumulate)
    edge = _operand(rhs, features, accumulate)
    rows = dst[-1]
    empty = 0.0 if empty_value is None else float(empty_value)

    result = torch.zeros((rows, features), dtype=accumulate)
    scale = torch.zeros(rows, dtype=accumulate)
    for relation, source_type in enumerate(source_types):
        edge_start = rel[relation]
        pointer_start = dst[relation] + relation
        source_base = node[source_type]
        for row in range(dst[relation + 1] - dst[relation]):
            begin = int(pointers[pointer_start + row])
            end = int(pointers[pointer_start + row + 1])
            output_row = dst[relation] + row
            if begin == end:
                _write_empty_row(result, output_row, reduce, empty)
                continue
            messages = _row_messages(source, edge, columns, op, edge_start, begin,
                                     end, source_base)
            result[output_row] = _reduce_messages(messages, reduce)
            if with_scale:
                scale[output_row] = _row_magnitude(messages, reduce)
    rounded = result if accumulate == torch.float64 else result.to(dtype)
    if rank == 1:
        rounded = rounded.reshape(rows)
    if with_scale:
        return rounded, scale
    return rounded


def tolerances(dtype, reduce, op=None):
    """Tolerance pair ``(rtol, atol)`` for one message/reduce/dtype combination."""
    if dtype == torch.float16:
        # The kernel widens the messages to float32, reduces in float32 and
        # rounds once at write-back, so the copy and add/sub/mul results can
        # differ from the CPU reference by one float16 ulp.
        if reduce in ("sum", "mean"):
            return 1e-2, 5e-2
        return 1e-2, 1e-2
    if op == "div":
        # The vector divide unit approximates the reciprocal, so a single
        # quotient is off by a couple of ulp of the operands. A row accumulates
        # those ulp, which keeps the absolute error small while a row whose sum
        # lands near zero shows a large relative error.
        return 1e-5, 4e-6
    if reduce in ("min", "max"):
        # add/sub/mul and the copy ops are exact in float32; min/max only
        # selects one of the exact messages.
        return 0, 0
    return 1e-5, 1e-6


def check_close(got, expected, rtol, atol, scale=None, scale_atol=0.0):
    """Raise ``AssertionError`` unless ``got`` matches ``expected``.

    ``scale`` optionally holds one magnitude per output row (the largest
    ``sum |message|`` of that row). ``scale_atol * scale`` widens the allowance
    of a row: two implementations that accumulate in different orders differ by
    at most a few float32 ulp of the accumulated magnitude, which is invisible
    relative to the result when a row is well conditioned and dominant when the
    row cancels to nearly zero.
    """
    got = got.detach().cpu().to(torch.float32)
    expected = expected.detach().cpu().to(torch.float32)
    if tuple(got.shape) != tuple(expected.shape):
        raise AssertionError(
            f"shape {tuple(got.shape)} != {tuple(expected.shape)}")
    if got.numel() == 0:
        return
    mismatch = torch.isnan(got) != torch.isnan(expected)
    if bool(mismatch.any()):
        raise AssertionError(
            f"{int(mismatch.sum())} of {got.numel()} elements disagree on NaN")
    difference = (got - expected).abs()
    matched_infinity = (torch.isinf(got) & torch.isinf(expected) &
                        (torch.sign(got) == torch.sign(expected)))
    if bool(((torch.isinf(got) | torch.isinf(expected)) & ~matched_infinity).any()):
        raise AssertionError("infinity position or sign mismatch")
    difference = difference.masked_fill(matched_infinity, 0.0)
    allowance = atol + rtol * expected.abs()
    if scale is not None:
        shape = expected.shape[:1] + (1,) * (expected.dim() - 1)
        allowance = allowance + scale_atol * scale.to(torch.float32).reshape(shape)
    violation = difference > allowance
    violation = violation & ~torch.isnan(difference)
    if bool(violation.any()):
        first = tuple(torch.nonzero(violation)[0].tolist())
        raise AssertionError(
            f"{int(violation.sum())} of {got.numel()} elements exceed "
            f"rtol={rtol}, atol={atol}; first at {first}: "
            f"{float(got[first])} != {float(expected[first])}, greatest "
            f"absolute difference {float(difference.max())}")

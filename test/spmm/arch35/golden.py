# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU reference of the generalized CSR SpMM on the arch35 build.

The reference is the same algebra as the shared ``ops_gnn.spmm`` combination
path: gather the lhs message, combine it with the edge feature, then reduce the
CSR rows. ``sum``/``mean`` keep the message dtype for the accumulation, which is
what the arch35 SIMT kernel does for float16 as well.
"""
import torch


def _align(lhs, rhs):
    """Pad the missing feature axes right after the item axis."""
    feature_rank = max(lhs.dim(), rhs.dim()) - 1

    def pad(value):
        padding = feature_rank - (value.dim() - 1)
        return value.reshape((value.shape[0],) + (1,) * padding + tuple(value.shape[1:]))

    return pad(lhs), pad(rhs)


def spmm_reference(indptr, indices, x=None, rhs=None, op="copy_lhs", reduce="sum",
                   empty_value=None):
    indices = indices.to(torch.int64)
    if op == "copy_lhs":
        messages = x.index_select(0, indices)
    elif op == "copy_rhs":
        # The public API accepts edge features through either ``x`` or ``rhs``.
        messages = rhs if rhs is not None else x
    else:
        gathered, edge = _align(x.index_select(0, indices), rhs)
        if op == "add":
            messages = gathered + edge
        elif op == "sub":
            messages = gathered - edge
        elif op == "mul":
            messages = gathered * edge
        else:
            messages = gathered / edge

    rows = indptr.numel() - 1
    counts = (indptr[1:] - indptr[:-1]).to(torch.int64)
    shape = (rows,) + tuple(messages.shape[1:])
    if reduce in ("sum", "mean"):
        row_ids = torch.repeat_interleave(
            torch.arange(rows, dtype=torch.int64), counts)
        result = messages.new_zeros(shape).index_add(0, row_ids, messages)
        if reduce == "mean":
            divisor = counts.clamp(min=1).to(torch.float32)
            divisor = divisor.reshape((rows,) + (1,) * (messages.dim() - 1))
            result = (result.to(torch.float32) / divisor).to(messages.dtype)
        return result

    offsets = indptr.detach().cpu().tolist()
    empty = 0.0 if empty_value is None else empty_value
    reduced = []
    for row in range(rows):
        start, end = int(offsets[row]), int(offsets[row + 1])
        if start == end:
            reduced.append(messages.new_full(messages.shape[1:], empty))
        elif reduce == "max":
            reduced.append(messages[start:end].max(dim=0).values)
        else:
            reduced.append(messages[start:end].min(dim=0).values)
    if not reduced:
        return messages.new_empty(shape)
    return torch.stack(reduced, dim=0)

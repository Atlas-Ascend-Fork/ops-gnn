# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent PyTorch reference of the grouped-softmax operators.

The reference runs on CPU in float64, so it is not affected by the source
dtype rounding. It deliberately does not import ``ops_gnn`` or
``torch_scatter``, so functional tests can validate the operators on their own.

``scatter_softmax`` and ``scatter_log_softmax`` differ in the per-group
reduction only, so the caller passes it in (``torch.softmax`` or
``torch.log_softmax``) and each operator's ``golden.py`` binds the matching one.
``scatter_logsumexp`` and ``scatter_std`` additionally reduce the output, so they
keep one row per ``(batch, group)`` pair and have their own references here.
"""

import warnings

import torch

TOLERANCES = {
    torch.float32: {"rtol": 1e-5, "atol": 1e-5},
    torch.float16: {"rtol": 2e-2, "atol": 2e-2},
    torch.bfloat16: {"rtol": 4e-2, "atol": 4e-2},
}


def normalized_groups(src, index, dim, dim_size):
    """Normalize the arguments every reference of this family shares.

    Returns the flat int64 index, the float64 source, the non-negative ``dim``
    and the number of groups, so the references differ only in the reduction.
    """
    if not isinstance(index, torch.Tensor):
        index = torch.tensor(index, dtype=torch.int64)
    idx = index.to(torch.int64).reshape(-1)
    values = src.to(torch.float64)
    if dim < 0:
        dim += values.dim()
    if dim_size is None:
        groups = int(idx.max()) + 1 if idx.numel() else 0
    else:
        groups = int(dim_size)
    return idx, values, dim, groups


def _group_positions(idx: torch.Tensor, groups: int):
    if idx.numel() == 0 or groups == 0:
        return []
    valid = (idx >= 0) & (idx < groups)
    if not bool(valid.all()):
        pos_valid = torch.nonzero(valid, as_tuple=False).reshape(-1)
        if pos_valid.numel() == 0:
            return []
        idx_valid = idx.index_select(0, pos_valid)
        order = torch.argsort(idx_valid, stable=True)
        sorted_idx = idx_valid.index_select(0, order)
        order = pos_valid.index_select(0, order)
    else:
        order = torch.argsort(idx, stable=True)
        sorted_idx = idx.index_select(0, order)
    counts = torch.bincount(sorted_idx, minlength=groups)[:groups]
    splits = torch.split(order, counts.tolist())
    return [(g, pos) for g, pos in enumerate(splits) if pos.numel() > 0]


def grouped_reference(src: torch.Tensor, index, dim: int = 0, dim_size=None,
                      reduce=None):
    """Apply ``reduce`` to every group of ``src`` in float64 on CPU."""
    reduce = torch.softmax if reduce is None else reduce
    idx, values, dim, groups = normalized_groups(src, index, dim, dim_size)
    if idx.numel() == 0 or groups == 0:
        return torch.zeros_like(values)

    if bool(((idx >= 0) & (idx < groups)).all()):
        order = torch.argsort(idx, stable=True)
        sorted_idx = idx.index_select(0, order)
        counts = torch.bincount(sorted_idx, minlength=groups)[:groups]
        nonzero_counts = counts[counts > 0]
        if nonzero_counts.numel() > 1 and bool((nonzero_counts == nonzero_counts[0]).all()):
            k = int(nonzero_counts[0].item())
            g = int(nonzero_counts.numel())
            sorted_vals = values.index_select(dim, order)
            new_shape = list(values.shape)
            new_shape[dim:dim + 1] = [g, k]
            reduced = reduce(sorted_vals.reshape(new_shape), dim=dim + 1).reshape(values.shape)
            inv = torch.empty_like(order)
            inv[order] = torch.arange(order.numel(), dtype=order.dtype)
            return reduced.index_select(dim, inv)

    result = torch.zeros_like(values)
    for _, positions in _group_positions(idx, groups):
        subset = values.index_select(dim, positions)
        result.index_copy_(dim, positions, reduce(subset, dim=dim))
    return result


def grouped_logsumexp_reference(src: torch.Tensor, index, dim: int = 0,
                                dim_size=None) -> torch.Tensor:
    """Reduce every group of ``src`` with ``torch.logsumexp`` in float64.

    The output is reduced, not ``src``-shaped: it has one row per
    ``(batch, group)`` pair, so ``src.size(dim)`` is replaced by the number of
    groups. A group without members reduces to ``-inf``, which is also what
    ``torch.logsumexp`` reports for an empty reduction.
    """
    idx, values, dim, groups = normalized_groups(src, index, dim, dim_size)

    shape = list(values.shape)
    shape[dim] = groups
    result = torch.full(shape, float("-inf"), dtype=torch.float64)
    if idx.numel() == 0:
        # An empty reduction still has an empty gradient with respect to src.
        return result + values.sum()
    for group, positions in _group_positions(idx, groups):
        subset = values.index_select(dim, positions)
        result.select(dim, group).copy_(torch.logsumexp(subset, dim=dim))
    return result


def logsumexp_gradient(src: torch.Tensor, index, dim: int = 0, dim_size=None):
    """Return the float64 forward of ``grouped_logsumexp_reference`` with a graph.

    The forward reference builds the output, so the empty-group ``-inf`` rule
    and the group assembly live in one place; ``requires_grad`` only adds the
    autograd graph the gradient tests need. The backward of an empty group is
    zero, which is what ``torch.logsumexp`` reports for an empty reduction.
    """
    ref_src = src.to(torch.float64).requires_grad_(True)
    return ref_src, grouped_logsumexp_reference(ref_src, index, dim, dim_size)


def grouped_std_reference(src: torch.Tensor, index, dim: int = 0, dim_size=None,
                          unbiased: bool = True) -> torch.Tensor:
    """Reduce every group of ``src`` with ``torch.std`` in float64.

    Like the log-sum-exp reference the output is reduced: one row per
    ``(batch, group)`` pair. The per-group reduction is ``torch.std`` itself, so
    the empty-group and single-member conventions (NaN for both under
    ``unbiased``, 0 for the biased single member) come from the same place the
    operator claims to follow.
    """
    idx, values, dim, groups = normalized_groups(src, index, dim, dim_size)

    shape = list(values.shape)
    shape[dim] = groups
    result = torch.full(shape, float("nan"), dtype=torch.float64)
    if idx.numel() == 0:
        # An empty reduction still has an empty gradient with respect to src.
        return result + values.sum()
    correction = 1 if unbiased else 0
    if not values.requires_grad and groups > 64 and bool(((idx >= 0) & (idx < groups)).all()):
        counts = torch.bincount(idx, minlength=groups)[:groups]
        view_shape = [1] * values.dim()
        view_shape[dim] = groups
        counts_f = counts.to(torch.float64).reshape(view_shape)
        sums = torch.zeros(shape, dtype=torch.float64)
        sums.index_add_(dim, idx, values)
        means = torch.where(counts_f > 0, sums / counts_f.clamp_min(1.0), torch.zeros_like(sums))
        centered = values - means.index_select(dim, idx)
        sq_sums = torch.zeros(shape, dtype=torch.float64)
        sq_sums.index_add_(dim, idx, centered * centered)
        denom = counts_f - float(correction)
        valid = denom > 0
        out = torch.where(valid, torch.sqrt(sq_sums / denom.clamp_min(1.0)),
                          torch.full_like(sq_sums, float("nan")))
        if not unbiased:
            out = torch.where((counts_f == 1) & torch.isfinite(sums), torch.zeros_like(out), out)
        return out
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="std\\(\\): degrees of freedom")
        for group, positions in _group_positions(idx, groups):
            subset = values.index_select(dim, positions)
            result.select(dim, group).copy_(
                torch.std(subset, dim=dim, correction=correction))
    return result


def std_gradient(src: torch.Tensor, index, dim: int = 0, dim_size=None,
                 unbiased: bool = True):
    """Return the float64 forward of ``grouped_std_reference`` with a graph.

    The forward reference assembles the groups and applies ``torch.std``, so the
    gradient of the operator is compared against the gradient of exactly the
    reduction it implements; ``requires_grad`` only adds the autograd graph.
    """
    ref_src = src.to(torch.float64).requires_grad_(True)
    return ref_src, grouped_std_reference(ref_src, index, dim, dim_size, unbiased)


def make_reference(reduce):
    """Return the float64 grouped reference that applies ``reduce``.

    ``reduce`` is ``torch.softmax`` or ``torch.log_softmax``; each operator's
    ``golden.py`` binds its own, so the three-line body of that file carries no
    logic of its own.
    """

    def reference(src: torch.Tensor, index, dim: int = 0, dim_size=None):
        return grouped_reference(src, index, dim, dim_size, reduce)

    return reference


def assert_close(actual: torch.Tensor, expected: torch.Tensor, dtype) -> None:
    """Compare NPU output with the float64 reference under dtype tolerance."""
    tolerance = TOLERANCES[dtype]
    torch.testing.assert_close(
        actual.cpu().float(), expected.float(), equal_nan=True, **tolerance)

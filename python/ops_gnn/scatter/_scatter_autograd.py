# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Autograd bridge for the Scatter forward primitives.

The public forward stays a single Ascend C execution.  Reverse mode is
available for the additive reductions (``sum``, ``add`` and ``mean``), whose
gradient is a pure re-indexing of the upstream gradient:

``grad_src[i] = grad_out[index[i]]``

and, for ``mean``, additionally divided by the number of index entries that
target the same output slot.  The forward uses the same count, so an index that
is broadcast along ``dim`` keeps a divisor of one.  ``mul``, ``min`` and ``max``
keep the forward values but raise ``NotImplementedError`` from their backward.
"""

from typing import NamedTuple

import torch

try:  # scatter_check_out is only registered by the A2 build.
    from .._pybind import scatter_check_out
except ImportError:  # pragma: no cover - arch35 build
    scatter_check_out = None


_REDUCES = ("sum", "add", "mul", "mean", "min", "max")
_ADDITIVE = ("sum", "add", "mean")


class _ScatterMeta(NamedTuple):
    """Non-tensor forward information carried through the autograd node."""

    reduce: str
    returns_arg: bool
    dim: int


def _broadcast_to(value, shape, dim):
    """Reproduce the torch_scatter broadcast without allocating storage."""
    result = value
    if result.dim() == 1:
        for _ in range(dim):
            result = result.unsqueeze(0)
    while result.dim() < len(shape):
        result = result.unsqueeze(-1)
    return result.expand(shape)


def _mean_divisor(grad, index, dim):
    """Rebuild the divisor the forward applies for ``mean``.

    The forward counts the *index* entries that land on each target slot
    (``ones(index.shape)`` scattered along the index dimension) and broadcasts
    that count over ``dim``.  When ``index`` is broadcast along ``dim`` every
    source slice shares a single entry, so the divisor stays one; counting the
    source elements instead would divide the gradient by the broadcast factor
    a second time.
    """
    from . import scatter_sum as _scatter_sum

    count_dim = dim if index.dim() > dim else index.dim() - 1
    ones = torch.ones(index.shape, dtype=torch.int32, device=grad.device)
    count = _scatter_sum(ones, index, dim=count_dim, dim_size=grad.size(dim))
    return _broadcast_to(count.clamp_min_(1), grad.shape, dim)


class _ScatterForward(torch.autograd.Function):
    """Forward execution plus the additive reverse-mode gradient."""

    @staticmethod
    def forward(ctx, src, index, out, operation, meta):
        value, arg = operation()
        if out is not None:
            ctx.mark_dirty(out)
        ctx.reduce = meta.reduce
        if meta.reduce in _ADDITIVE:
            # Only sum/add/mean define a backward here; re-reading ``index`` is
            # enough, the reduction never depends on the source values.
            ctx.dim = meta.dim
            ctx.src_shape = tuple(src.shape)
            ctx.save_for_backward(index)
        if meta.returns_arg:
            ctx.mark_non_differentiable(arg)
            return value, arg
        return value

    @staticmethod
    def backward(ctx, *grad_outputs):
        reduce = ctx.reduce
        if reduce not in _ADDITIVE:
            raise NotImplementedError(
                "Scatter {0} supports forward execution only; backward is "
                "implemented for sum, add and mean".format(reduce))
        grad = grad_outputs[0]
        (index,) = ctx.saved_tensors
        expanded = _broadcast_to(index, ctx.src_shape, ctx.dim)
        if reduce == "mean":
            # Scale the upstream gradient per target slot first, then gather it
            # for each source element.  Dividing after the gather is the same
            # arithmetic but would need the divisor at the gathered positions.
            from . import _scatter_npu

            # Match arch35 MeanValue: narrowing the count before division
            # can round the group size or overflow it to infinity in FP16.
            # A2/A3 intentionally count in the source dtype.
            divisor = _mean_divisor(grad, index, ctx.dim)
            wide_count = _scatter_npu is not None and _scatter_npu.npu_arch == "dav-3510"
            if wide_count and grad.dtype in (torch.float16, torch.bfloat16):
                grad = (grad.float() / divisor.float()).to(grad.dtype)
            else:
                grad = grad / divisor.to(grad.dtype)
        gathered = torch.gather(grad, ctx.dim, expanded)
        return gathered, None, None, None, None


def _runs_without_graph(src, out):
    """Return whether the call can skip the autograd bridge entirely."""
    if out is not None:
        # arch35 has no native in-place checker, so keep the direct write.
        return scatter_check_out is None
    return not (src.requires_grad and torch.is_grad_enabled())


def _check_inplace(out, tensors):
    """Keep PyTorch's write-then-error boundary for a supplied ``out``."""
    if not (torch.is_grad_enabled() and out.requires_grad):
        return
    # All-inference inputs bypass PyTorch's Autograd dispatch.  Preserve its
    # write-then-error boundary; other inputs need a read-only check.
    if any(not torch.is_inference(tensor) for tensor in tensors):
        scatter_check_out(out)


def run_forward(src, index, out, reduce, operation, dim):
    """Run one reduction and attach the reverse-mode graph when needed.

    ``operation`` takes no arguments and returns ``(value, arg_or_none)``.  It
    must use the supplied tensors and return the original ``out`` when present.
    It runs with autograd recording disabled, as the native forward does.

    ``dim`` is the normalized reduction axis.  Only ``sum``/``add``/``mean``
    provide a backward; the remaining reductions preserve the forward-only
    error timing.

    A supplied ``out`` is an in-place destination.  The A2 build routes it
    through the ``mark_dirty`` checker so its write-then-error boundary stays
    observable; arch35 keeps the historical direct write, letting PyTorch's own
    leaf/view checks fire at the same point.
    """
    if reduce not in _REDUCES:
        raise ValueError("forward mutation checks require an individual reduction")
    if dim < 0:
        dim = dim % src.dim()
    returns_arg = reduce in ("min", "max")
    if _runs_without_graph(src, out):
        value, arg = operation()
        return value, arg if returns_arg else None
    if out is not None and reduce in _ADDITIVE:
        _check_inplace(out, (src, index, out))
    result = _ScatterForward.apply(
        src, index, out, operation, _ScatterMeta(reduce, returns_arg, dim))
    if out is not None and reduce in _ADDITIVE:
        # The public sum primitive keeps the supplied object even in no_grad.
        # Custom mul/min/max instead retain Function.apply's returned wrapper.
        return out, None
    return result if returns_arg else (result, None)

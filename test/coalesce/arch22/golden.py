# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU golden and mixed precision metrics for coalesce.

The reference is an independent CPU implementation of PyG
``torch_geometric.utils.coalesce``; no device result is used to build an
expectation. The module is architecture independent so the arch35 suite can
reuse it.
"""

import torch

INT64_MAX = 2**63 - 1


def maybe_num_nodes(edge_index, num_nodes=None):
    if num_nodes is not None:
        return int(num_nodes)
    if edge_index.numel() == 0:
        return 0
    return int(edge_index.max()) + 1


def _validate_coalesce_reference(edge_index, reduce):
    if edge_index.device.type != "cpu":
        raise ValueError("reference requires a CPU edge_index")
    if edge_index.dtype != torch.int64 or edge_index.dim() != 2 or edge_index.size(0) != 2:
        raise ValueError("reference requires int64 [2, E] edge_index")
    if reduce == "add":
        reduce = "sum"
    if reduce not in ("sum", "mean", "min", "max"):
        raise ValueError("unsupported reduction: " + str(reduce))
    return reduce


def _reduce_groups(group, flat, unique, reduce):
    channels = flat.size(1)
    if reduce in ("sum", "mean"):
        out = torch.zeros((unique, channels), dtype=torch.float64)
        out.index_add_(0, group, flat)
        if reduce == "mean":
            counts = torch.zeros(unique, dtype=torch.float64)
            counts.index_add_(0, group, torch.ones(flat.size(0), dtype=torch.float64))
            out = out / counts.unsqueeze(1)
        return out
    limit = float("inf") if reduce == "min" else float("-inf")
    out = torch.full((unique, channels), limit, dtype=torch.float64)
    index = group.unsqueeze(1).expand(flat.size(0), channels)
    out.scatter_reduce_(0, index, flat, reduce="amin" if reduce == "min" else "amax")
    return out


def cpu_coalesce(edge_index, edge_attr=None, num_nodes=None, reduce="sum",
                 is_sorted=False, sort_by_row=True):
    """Reference coalesce; inputs are CPU tensors, output mirrors the operator."""
    reduce = _validate_coalesce_reference(edge_index, reduce)
    edges = edge_index.size(1)
    nodes = maybe_num_nodes(edge_index, num_nodes)
    if nodes * nodes > INT64_MAX:
        raise ValueError("num_nodes too large")

    row, col = (edge_index[0], edge_index[1]) if sort_by_row else (edge_index[1], edge_index[0])
    key = row * nodes + col

    if not is_sorted:
        perm = torch.argsort(key, stable=True)
        edge_index = edge_index[:, perm]
        key = key[perm]
        if edge_attr is not None:
            edge_attr = edge_attr[perm]

    mask = torch.ones(edges, dtype=torch.bool)
    if edges > 1:
        mask[1:] = key[1:] > key[:-1]
    unique_index = edge_index[:, mask]

    if edge_attr is None:
        return unique_index, None
    if bool(mask.all()):
        return unique_index, edge_attr.clone()

    group = torch.cumsum(mask.to(torch.int64), 0) - 1
    unique = int(group[-1]) + 1
    tail = edge_attr.shape[1:]
    flat = edge_attr.to(torch.float64).reshape(edges, -1)
    out = _reduce_groups(group, flat, unique, reduce)
    out = out.reshape((unique,) + tail).to(edge_attr.dtype)
    return unique_index, out


def _ulp_at_output_precision(expected, dtype):
    info = torch.finfo(dtype)
    magnitude = expected.to(dtype).double().abs()
    _, exponent = torch.frexp(magnitude)
    minimum = info.tiny * info.eps
    spacing = torch.ldexp(torch.full_like(magnitude, info.eps), exponent - 1)
    spacing = torch.where(magnitude == 0, minimum, spacing).clamp_min(minimum)
    return spacing


def precision_metrics(actual, expected):
    """Official mixed tolerance for floats; exact integer values."""
    actual = actual.detach().cpu()
    expected = expected.detach().cpu()
    if actual.shape != expected.shape:
        raise AssertionError("actual and expected tensors must have matching shapes")
    if not actual.is_floating_point():
        if actual.dtype != expected.dtype:
            raise AssertionError("integer actual and expected dtypes must match")
        return {"exact": torch.equal(actual, expected)}, {"allowed_mismatches": 0}
    if not expected.is_floating_point():
        raise AssertionError("floating actual requires a floating reference")
    tolerance, floor = {
        torch.float16: (2**-10, 0.1),
        torch.bfloat16: (2**-7, 0.1),
        torch.float32: (2**-13, 0.01),
    }[actual.dtype]
    a, b = actual.double(), expected.double()
    finite = torch.isfinite(a) & torch.isfinite(b)
    narrowed = expected.to(actual.dtype).double()
    special = (torch.isnan(a) & torch.isnan(b)) | (torch.isinf(a) & (a == narrowed))
    error = torch.where(finite, (a - b).abs(), 0.0)
    matches = (finite & (error <= tolerance * (1 + b.abs()))) | special
    ulp = _ulp_at_output_precision(torch.where(finite, b, 0.0), actual.dtype)
    flat = int(error.flatten().argmax()) if error.numel() else 0
    limit = max(floor, 32 * float(ulp.flatten()[flat])) if error.numel() else floor
    maximum = float(error.max()) if error.numel() else 0.0
    return {
        "matched_ratio": float(matches.double().mean()) if matches.numel() else 1.0,
        "max_abs_error": maximum,
        "hard_limit": limit,
        "hard_limit_pass": maximum <= limit and bool((finite | special).all()),
    }, {"rtol": tolerance, "atol": tolerance, "required_matched_ratio": 0.99}


def assert_close(actual, expected):
    metrics, limits = precision_metrics(actual, expected)
    passed = metrics.get(
        "exact", metrics.get("matched_ratio", 0) >= 0.99 and metrics.get("hard_limit_pass", False)
    )
    if not passed:
        raise AssertionError((metrics, limits))

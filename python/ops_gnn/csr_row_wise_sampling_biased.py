# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Biased (tag-bucketed) row-wise sampling on a CSR graph (DGL CSRRowWiseSamplingBiased)."""
__all__ = ["csr_row_wise_sampling_biased"]

from typing import Optional, Tuple

import torch

from . import _pybind

_ID_DTYPES = (torch.int32, torch.int64)


def _check_id(name: str, value: torch.Tensor, ndim: int = 1) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"csr_row_wise_sampling_biased: {name} must be a Tensor")
    if value.device.type != "npu":
        raise ValueError(f"csr_row_wise_sampling_biased: {name} must be an NPU tensor")
    if value.dim() != ndim:
        raise ValueError(f"csr_row_wise_sampling_biased: {name} must be {ndim}-D")
    if value.dtype not in _ID_DTYPES:
        raise ValueError(f"csr_row_wise_sampling_biased: {name} dtype must be int32 or int64")


def _resolve_seed(seed: Optional[int]) -> int:
    if seed is None:
        return int(torch.randint(0, 2**31 - 1, (1,), dtype=torch.int64).item())
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("csr_row_wise_sampling_biased: seed must be an int or None")
    if not 0 <= seed < 2**32:
        raise ValueError("csr_row_wise_sampling_biased: seed must be in [0, 2**32)")
    return seed


def _normalize_bias(bias: torch.Tensor, tag_offset: torch.Tensor) -> torch.Tensor:
    """Clamp bias to non-negative float32 on the graph device.

    Matches DGL ``BiasToHostClamped``: negative and NaN weights become a
    zero-weight bucket (the CPU reference only counts ``bias > 0``).
    """
    if not isinstance(bias, torch.Tensor):
        raise TypeError("csr_row_wise_sampling_biased: bias must be a Tensor")
    if bias.device != tag_offset.device:
        raise ValueError("csr_row_wise_sampling_biased: bias must be on the same NPU as tag_offset")
    if bias.dim() != 1:
        raise ValueError("csr_row_wise_sampling_biased: bias must be 1-D")
    if bias.dtype == torch.float32:
        values = bias
    elif bias.dtype == torch.float64:
        values = bias.to(torch.float32)
    else:
        raise ValueError("csr_row_wise_sampling_biased: bias dtype must be float32 or float64")
    return torch.where(values > 0, values, torch.zeros_like(values)).contiguous()


def csr_row_wise_sampling_biased(
    indptr: torch.Tensor,
    indices: torch.Tensor,
    rows: torch.Tensor,
    num_samples: int,
    tag_offset: torch.Tensor,
    bias: torch.Tensor,
    replace: bool = False,
    data: Optional[torch.Tensor] = None,
    seed: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample CSR neighbors with tag-bucketed biased probabilities.

    DGL ``CSRRowWiseSamplingBiased`` parity. ``tag_offset`` has shape
    ``[num_nodes, num_tags + 1]`` and delimits ``num_tags`` buckets inside each
    row's edge window; each draw picks a bucket with probability proportional to
    ``remaining_edges * bias[bucket]`` and then an edge uniformly inside it.
    Edges of buckets with ``bias <= 0`` (negative/NaN clamped to zero) are never
    picked.

    ``num_samples == -1`` selects every positive-bias edge, ``0`` returns an
    empty result, and any other value is the fanout. Without replacement the
    actual count is ``min(fanout, #positive)``; with replacement a non-empty row
    returns ``fanout`` edges. Out-of-range seed rows are treated as empty rows.

    Returns ``(row, col, data)``: sampled COO triples. ``data`` holds the CSR
    data value when supplied, otherwise the global edge id. All tensors use
    ``indptr``'s dtype and device.
    """
    _check_id("indptr", indptr)
    _check_id("indices", indices)
    _check_id("rows", rows)
    _check_id("tag_offset", tag_offset, ndim=2)
    if indptr.dtype != indices.dtype or indptr.dtype != rows.dtype or indptr.dtype != tag_offset.dtype:
        raise ValueError("csr_row_wise_sampling_biased: indptr/indices/rows/tag_offset dtypes must match")
    if len({indptr.device, indices.device, rows.device, tag_offset.device,
            bias.device}) != 1:
        raise ValueError("csr_row_wise_sampling_biased: inputs must share one NPU device")
    if indptr.numel() == 0:
        raise ValueError("csr_row_wise_sampling_biased: indptr must not be empty")
    if isinstance(num_samples, bool) or not isinstance(num_samples, int):
        raise TypeError("csr_row_wise_sampling_biased: num_samples must be an int")
    if num_samples < -1:
        raise ValueError("csr_row_wise_sampling_biased: num_samples must be >= -1")
    if not isinstance(replace, bool):
        raise TypeError("csr_row_wise_sampling_biased: replace must be a bool")
    if data is not None:
        _check_id("data", data)
        if data.dtype != indptr.dtype or data.device != indptr.device:
            raise ValueError("csr_row_wise_sampling_biased: data must match indptr dtype and device")
        if data.numel() != indices.numel():
            raise ValueError("csr_row_wise_sampling_biased: data length must match indices")

    weights = _normalize_bias(bias, tag_offset)
    return _pybind.csr_row_wise_sampling_biased(
        indptr.contiguous(), indices.contiguous(), rows.contiguous(),
        num_samples, tag_offset.contiguous(), weights, replace,
        None if data is None else data.contiguous(), _resolve_seed(seed))

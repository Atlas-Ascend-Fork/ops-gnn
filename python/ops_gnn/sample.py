# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""PyG/torch_sparse-compatible uniform neighbor sampling on Ascend NPU."""

__all__ = ["sample"]

from typing import Optional, Union

import torch
from torch import Tensor

from . import _pybind

_ID_DTYPES = (torch.int32, torch.int64)
_UINT32_LIMIT = 1 << 32
_INT32_MAX = (1 << 31) - 1


def _is_sparse_tensor(value) -> bool:
    return hasattr(value, "csr") and hasattr(value, "storage")


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _sparse_subset(num_neighbors, subset):
    if isinstance(num_neighbors, Tensor):
        return num_neighbors
    if num_neighbors is None:
        return subset if isinstance(subset, Tensor) else None
    return num_neighbors


def _sparse_seed(subset, seed):
    # Positional sample(src, K, subset, seed) binds seed to the `subset`
    # formal parameter, so an int there is the seed.
    if subset is not None and not isinstance(subset, Tensor):
        if seed is not None:
            raise TypeError("sample: seed specified more than once")
        return subset
    return seed


def _normalize_sparse_arguments(rowptr, col, num_neighbors, subset, seed):
    if _is_int(col):
        neighbors = col
        actual_subset = _sparse_subset(num_neighbors, subset)
        actual_seed = _sparse_seed(subset, seed)
    else:
        neighbors = num_neighbors
        actual_subset = subset
        actual_seed = seed
    csr_rowptr, csr_col, _ = rowptr.csr()
    return csr_rowptr, csr_col, neighbors, actual_subset, actual_seed


def _normalize_arguments(rowptr, col, num_neighbors, subset, seed):
    if _is_sparse_tensor(rowptr):
        return _normalize_sparse_arguments(rowptr, col, num_neighbors, subset, seed)
    if col is None:
        raise TypeError("sample: col is required for a raw CSR graph")
    if isinstance(num_neighbors, Tensor) and _is_int(subset):
        num_neighbors, subset = subset, num_neighbors
    return rowptr, col, num_neighbors, subset, seed


def _check_vector(tensor, name: str) -> None:
    if not isinstance(tensor, Tensor):
        raise TypeError(f"sample: {name} must be a torch.Tensor")
    if tensor.dtype not in _ID_DTYPES:
        raise TypeError(f"sample: {name} must have dtype int32 or int64")
    if tensor.device.type != "npu":
        raise ValueError(f"sample: {name} must be an NPU tensor")
    if tensor.dim() != 1:
        raise ValueError(f"sample: {name} must be one-dimensional")


def _validate_inputs(rowptr, col, subset, num_neighbors) -> int:
    _check_vector(rowptr, "rowptr")
    _check_vector(col, "col")
    if rowptr.dtype != col.dtype:
        raise TypeError("sample: rowptr and col must have the same dtype")
    if rowptr.device != col.device:
        raise ValueError("sample: rowptr and col must share one NPU device")
    if rowptr.numel() == 0:
        raise ValueError("sample: rowptr must contain at least one element")
    if not _is_int(num_neighbors):
        raise TypeError("sample: num_neighbors must be an int")
    if num_neighbors < 0 or num_neighbors > _INT32_MAX:
        raise ValueError("sample: num_neighbors must be in [0, 2**31 - 1]")
    if subset is not None:
        _check_vector(subset, "subset")
        if subset.dtype != rowptr.dtype:
            raise TypeError("sample: subset dtype must match rowptr")
        if subset.device != rowptr.device:
            raise ValueError("sample: subset must be on the same NPU as rowptr")
    return num_neighbors


def _resolve_seed(seed: Optional[int]) -> int:
    if seed is None:
        seed = int(torch.randint(0, 2**31 - 1, (1,), dtype=torch.int64).item())
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("sample: seed must be an int or None")
    if not 0 <= seed < _UINT32_LIMIT:
        raise ValueError("sample: seed must be in [0, 2**32)")
    return seed


def sample(
    rowptr,
    col=None,
    num_neighbors: Optional[int] = None,
    subset: Optional[Tensor] = None,
    seed: Optional[int] = None,
) -> Tensor:
    """Uniformly sample neighbors with replacement from CSR rows on NPU.

    Aligns with PyG's ``torch_sparse.sample``: for every selected row, draw
    ``num_neighbors`` neighbors uniformly with replacement and return their
    neighbor node ids as a ``[num_rows, num_neighbors]`` tensor.

    ``rowptr``/``col`` describe a CSR graph (or a ``torch_sparse.SparseTensor``
    may be passed as the first argument, in which case the second argument is
    ``num_neighbors`` and the third is ``subset``). ``subset`` optionally lists
    the source rows; by default rows ``0 .. num_nodes - 1`` are sampled.
    Rows with zero degree produce zeros. The optional ``seed`` fixes the
    device-side counter hash; without it a seed is drawn from the CPU RNG.

    Args:
        rowptr: 1-D NPU int32/int64 CSR row pointer of length N + 1.
        col: 1-D NPU int32/int64 neighbor ids sharing rowptr's dtype/device.
        num_neighbors: Number of samples per row, in [0, 2**31 - 1].
        subset: Optional 1-D NPU row ids (same dtype/device as rowptr).
        seed: Optional reproducible seed in [0, 2**32).

    Returns:
        ``[num_rows, num_neighbors]`` NPU tensor of neighbor node ids, dtype
        and device matching ``col``.
    """
    rowptr, col, actual_neighbors, subset, seed = _normalize_arguments(
        rowptr, col, num_neighbors, subset, seed)
    num_neighbors = _validate_inputs(rowptr, col, subset, actual_neighbors)
    actual_seed = _resolve_seed(seed)
    subset_contig = None if subset is None else subset.contiguous()
    return _pybind.sample(
        rowptr.contiguous(), col.contiguous(), num_neighbors,
        subset_contig, actual_seed)

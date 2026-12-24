# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""PyG-compatible homogeneous multi-hop neighbor sampling on Ascend NPU."""
__all__ = ["neighbor_sampler", "neighbor_sample"]

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch

from . import _pybind

_UINT32_LIMIT = 2**32
_OPTION_NAMES = (
    "node_time",
    "edge_time",
    "seed_time",
    "edge_weight",
    "csc",
    "replace",
    "directed",
    "disjoint",
    "temporal_strategy",
    "return_edge_id",
    "rng_seed",
    "random_seed",
)
_BIND_NAMES = _OPTION_NAMES[:-2]
_BOOL_OPTIONS = ("csc", "replace", "directed", "disjoint", "return_edge_id")


@dataclass
class _NeighborSamplerOptions:
    node_time: Optional[torch.Tensor] = None
    edge_time: Optional[torch.Tensor] = None
    seed_time: Optional[torch.Tensor] = None
    edge_weight: Optional[torch.Tensor] = None
    csc: bool = False
    replace: bool = False
    directed: bool = True
    disjoint: bool = False
    temporal_strategy: str = "uniform"
    return_edge_id: bool = True
    rng_seed: Optional[int] = None
    random_seed: Optional[int] = None


def _parse_options(args: tuple, kwargs: dict) -> _NeighborSamplerOptions:
    if len(args) > len(_OPTION_NAMES):
        raise TypeError("neighbor_sampler: too many positional option arguments")
    values = dict(zip(_OPTION_NAMES, args))
    for name, value in kwargs.items():
        if name not in _OPTION_NAMES:
            raise TypeError(f"neighbor_sampler: unexpected keyword argument '{name}'")
        if name in values:
            raise TypeError(f"neighbor_sampler: got multiple values for argument '{name}'")
        values[name] = value
    return _NeighborSamplerOptions(**values)


def _validate_options(options: _NeighborSamplerOptions) -> None:
    for name in _BOOL_OPTIONS:
        if not isinstance(getattr(options, name), bool):
            raise TypeError(f"neighbor_sampler: {name} must be a bool")
    if not isinstance(options.temporal_strategy, str):
        raise TypeError("neighbor_sampler: temporal_strategy must be a string")


def _bind_values(options: _NeighborSamplerOptions, rng_seed: int) -> list:
    values = [getattr(options, name) for name in _BIND_NAMES]
    values.append(rng_seed)
    return values


def _normalize_num_neighbors(num_neighbors) -> List[int]:
    if isinstance(num_neighbors, bool):
        raise TypeError("neighbor_sampler: num_neighbors must be a sequence of integers or an int")
    if isinstance(num_neighbors, int):
        values = [num_neighbors]
    elif isinstance(num_neighbors, (list, tuple)):
        values = list(num_neighbors)
    else:
        raise TypeError("neighbor_sampler: num_neighbors must be a sequence of integers or an int")
    result = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(
                f"neighbor_sampler: num_neighbors[{index}] must be an int, got {type(value).__name__}")
        if value < -1:
            raise ValueError(
                f"neighbor_sampler: num_neighbors[{index}] must be -1 or non-negative, got {value}")
        result.append(value)
    return result


def _resolve_rng_seed(rng_seed: Optional[int], random_seed: Optional[int]) -> int:
    if rng_seed is not None and random_seed is not None:
        raise TypeError("neighbor_sampler: pass only one of rng_seed or random_seed")
    seed = rng_seed if rng_seed is not None else random_seed
    if seed is None:
        return int(torch.randint(0, 2**31 - 1, (1,), dtype=torch.int64).item())
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("neighbor_sampler: rng_seed must be an int or None")
    if not 0 <= seed < _UINT32_LIMIT:
        raise ValueError("neighbor_sampler: rng_seed must be in [0, 2**32)")
    return seed


def neighbor_sampler(
    rowptr: torch.Tensor,
    col: torch.Tensor,
    seed: torch.Tensor,
    num_neighbors: Sequence[int],
    *args,
    **kwargs,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor],
           List[int], List[int]]:
    """Recursively sample multi-hop neighbors on a homogeneous CSR graph.

    This is the native Ascend NPU counterpart of PyG's
    ``torch.ops.pyg.neighbor_sample`` (the primitive behind
    ``torch_geometric.sampler.NeighborSampler``). ``rowptr``/``col`` describe a
    CSR graph: row ``u`` owns edges ``[rowptr[u], rowptr[u + 1])`` and
    ``col[e]`` is the neighbor reached from ``u`` by edge ``e``. When ``csc``
    is true, the input is interpreted as CSC ``(colptr, row)`` and the returned
    edge endpoints are swapped so ``row`` still holds neighbor/source local ids
    and ``col`` holds center/destination local ids.

    Each hop samples up to ``num_neighbors[hop]`` outgoing edges per frontier
    node (``-1`` keeps the whole neighborhood). Neighbors are sampled
    uniformly without replacement unless ``replace=True``; weighted sampling
    uses ``edge_weight`` proportional probabilities for positive weights. New
    nodes are assigned dense local ids in first-seen order after the seed
    nodes, which are mapped as ``0 .. seed.numel() - 1``. With ``disjoint=True``
    every seed gets an independent copy of its neighborhood and every output
    node is a ``(batch_id, original_node_id)`` pair; temporal sampling
    (``node_time`` or ``edge_time`` with optional ``seed_time``) requires
    ``disjoint=True`` and a neighborhood sorted by time.

    The kernel runs on the current NPU stream and synchronizes once to size the
    output tensors. ``rng_seed`` makes the sampling reproducible per call;
    the default draws a fresh seed from the PyTorch CPU RNG.

    Args:
        rowptr: 1-D NPU int32/int64 CSR row pointer of length ``num_nodes + 1``,
            starting at zero and ending at ``col.numel()``.
        col: 1-D NPU int32/int64 neighbor ids of length ``E``, same dtype/device.
        seed: 1-D NPU seed node ids of the same dtype/device as ``rowptr``.
        num_neighbors: Fanout per hop (a sequence of ints or a single int). Each
            entry is ``-1`` (all neighbors) or non-negative.
        node_time: Optional 1-D int32/int64 per-node timestamps of length
            ``num_nodes``. Temporal sampling requires ``disjoint=True``.
        edge_time: Optional 1-D int32/int64 per-edge timestamps of length ``E``.
            Mutually exclusive with ``node_time`` and requires ``seed_time``.
        seed_time: Optional 1-D int32/int64 per-seed timestamps of length
            ``seed.numel()``; defaults to ``node_time[seed]``.
        edge_weight: Optional 1-D non-negative floating edge weights
            (float16/float32/float64) of length ``E``; mutually exclusive with
            temporal sampling. FP64 weights are validated and normalized per row
            in double precision before conversion to FP32 so tiny positive rows
            do not underflow. Without replacement, ``count < population``
            returns exactly ``count`` unique edges (pyg-lib parity): after
            positive weights are exhausted, remaining zero-weight edges fill
            the rest; with replacement, zero-weight edges are never sampled.
        csc: Interpret ``(rowptr, col)`` as CSC and swap output endpoints.
        replace: Sample neighbors with replacement.
        directed: Only ``True`` is supported, matching PyG's directed
            directional subgraph; ``False`` raises.
        disjoint: Create one independent sampled subgraph per seed.
        temporal_strategy: ``"uniform"`` or ``"last"`` when temporal inputs are
            given.
        return_edge_id: Include original ``col`` edge ids in the result.
        rng_seed: Optional reproducible sampler seed in ``[0, 2**32)``.
        random_seed: Alias for ``rng_seed``.

    Returns:
        ``(row, col, node, edge_id, num_sampled_nodes, num_sampled_edges)``.
        ``row``/``col`` are local endpoints of all sampled edges; ``node`` maps
        every local id to its original global node (or ``[batch, node]`` pairs
        for ``disjoint=True``); ``edge_id`` holds the original edge ids (or
        ``None`` when omitted); the last two values are Python integer lists of
        per-hop sampled node/edge counts, with the first node count equal to
        ``seed.numel()``.

    Example:
        >>> import torch
        >>> import ops_gnn
        >>> rowptr = torch.tensor([0, 2, 3, 3], dtype=torch.long, device='npu')
        >>> col = torch.tensor([1, 2, 0], dtype=torch.long, device='npu')
        >>> seed = torch.tensor([0], dtype=torch.long, device='npu')
        >>> row, col_out, node, edge_id, nodes_per_hop, edges_per_hop = \\
        ...     ops_gnn.neighbor_sampler(rowptr, col, seed, [-1], rng_seed=1)
        >>> node.cpu().tolist()
        [0, 1, 2]
    """
    options = _parse_options(args, kwargs)
    _validate_options(options)
    fanouts = _normalize_num_neighbors(num_neighbors)
    rng_seed = _resolve_rng_seed(options.rng_seed, options.random_seed)
    bind_values = _bind_values(options, rng_seed)
    result = _pybind.neighbor_sampler(rowptr, col, seed, fanouts, *bind_values)
    return tuple(result)


# Upstream pyg-lib names the primitive ``neighbor_sample``. Keep both spellings
# so existing PyG-oriented call sites can switch with a one-line import change.
neighbor_sample = neighbor_sampler

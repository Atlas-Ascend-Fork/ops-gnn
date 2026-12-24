# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Heterogeneous CSR SpMM with one launch for every relation.

The operator mirrors DGL's ``SpMMCsrHetero``: each relation owns a CSR block
whose ``indices`` are local to the relation's source node type, and the node
type offset ``node_ptr[rel_src_type[r]]`` is applied by the kernel. The public
output is the concatenation of the relations, ``out[dst_ptr[r]:dst_ptr[r + 1]]``
holding relation ``r``.
"""
import operator
from typing import List, NamedTuple, Optional, Sequence

import torch

from . import _pybind


_MESSAGE_OPS = {"copy_lhs", "copy_rhs", "add", "sub", "mul", "div"}
_REDUCE_OPS = {"sum", "max", "min", "mean"}
_INDEX_DTYPES = (torch.int32, torch.int64)


def _normalize_operands(x: Optional[torch.Tensor], rhs: Optional[torch.Tensor],
                        op: str) -> tuple:
    if op == "copy_lhs":
        if x is None or rhs is not None:
            raise RuntimeError("copy_lhs requires x and does not accept rhs")
        return x, None
    if op == "copy_rhs":
        if rhs is not None:
            if x is not None:
                raise RuntimeError(
                    "copy_rhs accepts edge features through either x or rhs, not both")
            return None, rhs
        if x is None:
            raise RuntimeError("copy_rhs requires edge features")
        return None, x
    if x is None or rhs is None:
        raise RuntimeError(f"{op} requires both x and rhs")
    return x, rhs


def _normalize_empty_value(empty_value, reduce: str) -> Optional[float]:
    if empty_value is None:
        return None
    if isinstance(empty_value, bool) or not isinstance(empty_value, (int, float)):
        raise TypeError("empty_value must be a float")
    value = float(empty_value)
    if value == 0.0:
        return 0.0
    if reduce not in ("max", "min"):
        raise RuntimeError(
            "empty_value is only supported for reduce='max' or 'min'")
    if value not in (float("inf"), float("-inf")):
        raise RuntimeError("empty_value must be 0, inf or -inf")
    return value


def _check_index(name: str, value, device: torch.device,
                 index_dtype: torch.dtype) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a Tensor")
    if value.dim() != 1:
        raise RuntimeError(f"{name} must be one-dimensional")
    if value.device != device:
        raise RuntimeError(f"{name} must live on the same NPU as the features")
    if value.dtype not in _INDEX_DTYPES:
        raise RuntimeError(f"{name} must use int32 or int64")
    if value.dtype != index_dtype:
        raise RuntimeError("all index tensors must share one dtype")


def _check_features(api: str, value: Optional[torch.Tensor]) -> None:
    if value is None:
        return
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{api}: x and rhs must be Tensors")
    if value.dim() not in (1, 2):
        raise RuntimeError(
            f"{api}: features must be one- or two-dimensional")
    if value.dtype not in (torch.float16, torch.float32):
        raise RuntimeError(f"{api}: features must use float16 or float32")
    if value.device.type != "npu":
        raise RuntimeError(f"{api}: features must be NPU tensors")
    if value.requires_grad:
        raise RuntimeError(f"{api}: autograd is not supported")


def spmm_csr_hetero(indptr: torch.Tensor, indices: torch.Tensor,
                    x: Optional[torch.Tensor] = None, *, rel_ptr: torch.Tensor,
                    dst_ptr: torch.Tensor, node_ptr: torch.Tensor,
                    rel_src_type: torch.Tensor, op: str = "copy_lhs",
                    reduce: str = "sum", out: Optional[torch.Tensor] = None,
                    rhs: Optional[torch.Tensor] = None,
                    empty_value: Optional[float] = None) -> torch.Tensor:
    """Aggregate every relation of a heterogeneous graph in one launch.

    ``indptr`` stores the per-relation CSR pointers concatenated edge-type-major
    (``dst_cnt_r + 1`` entries per relation) and ``indices`` the matching source
    ids local to the relation's source node type. ``rel_ptr`` gives the start of
    every relation block inside ``indptr``/``indices``, ``dst_ptr`` the start of
    every relation inside the output, ``node_ptr`` the row offsets of the source
    node types inside ``x``, and ``rel_src_type`` the source node type of every
    relation. ``op``, ``reduce``, ``out`` and ``empty_value`` follow
    :func:`ops_gnn.spmm`.
    """
    if not isinstance(indptr, torch.Tensor) or not isinstance(indices, torch.Tensor):
        raise TypeError("indptr and indices must be Tensors")
    if not isinstance(op, str) or op not in _MESSAGE_OPS:
        raise RuntimeError(
            "spmm_csr_hetero: op must be copy_lhs, copy_rhs, add, sub, mul or div")
    if not isinstance(reduce, str) or reduce not in _REDUCE_OPS:
        raise RuntimeError(
            "spmm_csr_hetero: reduce must be sum, max, min or mean")
    if out is not None and not isinstance(out, torch.Tensor):
        raise TypeError("out must be a Tensor")
    lhs, edge = _normalize_operands(x, rhs, op)
    _check_features("spmm_csr_hetero", lhs)
    _check_features("spmm_csr_hetero", edge)
    reference = lhs if lhs is not None else edge
    if reference is None:
        raise RuntimeError("spmm_csr_hetero: at least one feature tensor is required")
    if lhs is not None and edge is not None:
        if lhs.dtype != edge.dtype:
            raise RuntimeError("x and rhs must use the same dtype")
        if lhs.device != edge.device:
            raise RuntimeError("x and rhs must live on the same NPU")

    _check_index("indptr", indptr, reference.device, indptr.dtype)
    _check_index("indices", indices, reference.device, indptr.dtype)
    _check_index("rel_ptr", rel_ptr, reference.device, indptr.dtype)
    _check_index("dst_ptr", dst_ptr, reference.device, indptr.dtype)
    _check_index("node_ptr", node_ptr, reference.device, indptr.dtype)
    _check_index("rel_src_type", rel_src_type, reference.device, indptr.dtype)

    normalized_empty = _normalize_empty_value(empty_value, reduce)
    result = _pybind.spmm_csr_hetero(
        indptr, indices, lhs, rel_ptr, dst_ptr, node_ptr, rel_src_type, op,
        reduce, out, edge,
        None if normalized_empty is None else float(normalized_empty))
    return out if out is not None else result


class _RelationLayout(NamedTuple):
    """Shared device and per-relation sizes of a per-relation call."""

    device: torch.device
    index_dtype: torch.dtype
    row_counts: List[int]
    edge_counts: List[int]
    src_types: List[int]


def _as_index(name: str, value) -> int:
    if isinstance(value, bool):
        raise TypeError(f"spmm_csr_hetero_list: {name} entries must be int")
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(
            f"spmm_csr_hetero_list: {name} entries must be int") from None


def _relation_layout(indptr_list, indices_list, src_types, dst_types,
                     op) -> _RelationLayout:
    """Validate the per-relation lists and derive their concatenation layout."""
    relations = len(indptr_list)
    if relations == 0:
        raise RuntimeError("spmm_csr_hetero_list requires at least one relation")
    if len(indices_list) != relations:
        raise RuntimeError("indices_list must have one entry per relation")
    src_types = [_as_index("src_types", value) for value in src_types]
    dst_types = [_as_index("dst_types", value) for value in dst_types]
    if len(src_types) != relations or len(dst_types) != relations:
        raise RuntimeError("src_types and dst_types must have one entry per relation")
    if op not in ("copy_lhs", "copy_rhs"):
        raise RuntimeError(
            "spmm_csr_hetero_list supports copy_lhs and copy_rhs; pass rhs "
            "through spmm_csr_hetero for binary messages")
    for tensor in list(indptr_list) + list(indices_list):
        if not isinstance(tensor, torch.Tensor) or tensor.dim() != 1:
            raise TypeError("indptr_list and indices_list must hold 1-D Tensors")
    device = indptr_list[0].device
    index_dtype = indptr_list[0].dtype
    row_counts = []
    for indptr in indptr_list:
        if indptr.device != device or indptr.dtype != index_dtype:
            raise RuntimeError("indptr_list tensors must share one device and dtype")
        if indptr.numel() == 0:
            raise RuntimeError("every indptr must be nonempty")
        row_counts.append(indptr.numel() - 1)
    edge_counts = []
    for indices in indices_list:
        if indices.device != device or indices.dtype != index_dtype:
            raise RuntimeError("indices_list tensors must share one device and dtype")
        edge_counts.append(indices.numel())
    return _RelationLayout(device, index_dtype, row_counts, edge_counts, src_types)


def _boundaries(values) -> List[int]:
    """Cumulative boundaries of ``values`` starting at zero."""
    total = 0
    result = [0]
    for value in values:
        total += int(value)
        result.append(total)
    return result


def _relation_operands(layout: _RelationLayout, x_list, op):
    """Build ``node_ptr``, ``rel_src_type`` and the concatenated operand."""
    node_options = {"dtype": layout.index_dtype, "device": layout.device}
    if op == "copy_rhs":
        if x_list is None:
            raise RuntimeError("copy_rhs requires the edge features in x_list")
        if len(x_list) != len(layout.row_counts):
            raise RuntimeError("copy_rhs needs one edge feature tensor per relation")
        for value, count in zip(x_list, layout.edge_counts):
            if value.size(0) != count:
                raise RuntimeError("copy_rhs requires one feature row per edge in each relation")
        # copy_rhs reads only edge features, but the kernel still resolves the
        # source base of every relation through node_ptr[rel_src_type[r]]. One
        # empty source type keeps every lookup in range; the user-supplied type
        # ids are not used on this path, so node_ptr stays independent of them.
        node_ptr = torch.zeros(2, **node_options)
        rel_src_type = torch.zeros(len(layout.row_counts), **node_options)
        return node_ptr, rel_src_type, torch.cat(list(x_list))
    if x_list is None:
        raise RuntimeError("copy_lhs requires the node features in x_list")
    if not x_list:
        raise RuntimeError("copy_lhs requires at least one node feature tensor")
    for value in x_list:
        if not isinstance(value, torch.Tensor) or value.device != layout.device:
            raise RuntimeError("x_list tensors must be Tensors on the same NPU")
    node_ptr = torch.tensor(_boundaries([value.size(0) for value in x_list]),
                            **node_options)
    rel_src_type = torch.tensor(layout.src_types, **node_options)
    return node_ptr, rel_src_type, torch.cat(list(x_list))


def spmm_csr_hetero_list(
        indptr_list: Sequence[torch.Tensor], indices_list: Sequence[torch.Tensor],
        x_list: Optional[Sequence[torch.Tensor]], src_types: Sequence[int],
        dst_types: Sequence[int], op: str = "copy_lhs",
        reduce: str = "sum") -> List[torch.Tensor]:
    """Run :func:`spmm_csr_hetero` on a per-relation list and split the output.

    ``src_types`` and ``dst_types`` keep the DGL list style: ``src_types[r]`` is
    the source node type of relation ``r`` and ``dst_types[r]`` its destination
    node type. The output follows the relation order, so ``dst_types`` only has
    to be the same length. ``x_list`` holds the source node features per node
    type for ``copy_lhs`` and the edge features per relation for ``copy_rhs``.
    """
    layout = _relation_layout(indptr_list, indices_list, src_types, dst_types, op)
    # rel_ptr indexes the concatenated edge array, dst_ptr the output rows;
    # indptr blocks are derived from dst_ptr on the host.
    rel_ptr = torch.tensor(_boundaries(layout.edge_counts), dtype=layout.index_dtype,
                           device=layout.device)
    dst_ptr = torch.tensor(_boundaries(layout.row_counts), dtype=layout.index_dtype,
                           device=layout.device)
    node_ptr, rel_src_type, operand = _relation_operands(layout, x_list, op)
    result = spmm_csr_hetero(
        torch.cat(list(indptr_list)), torch.cat(list(indices_list)),
        operand if op == "copy_lhs" else None, rel_ptr=rel_ptr, dst_ptr=dst_ptr,
        node_ptr=node_ptr, rel_src_type=rel_src_type, op=op, reduce=reduce,
        rhs=operand if op == "copy_rhs" else None)
    return list(torch.split(result, layout.row_counts, dim=0))

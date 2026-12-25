# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""torch_sparse utility operators on Ascend NPU.

``import ops_gnn`` is the single activation step. The shared ``ops_gnn._pybind``
extension registers native kernels for ``non_diag_mask`` on both Ascend A2/A3
(arch22) and Ascend 950 (arch35). On Ascend 950 it also registers
``torch.ops.torch_sparse.random_walk``; the random walk kernels remain 950-only.

The import also installs NPU-only SparseTensor diagonal adapters and index
conversions. The adapters maintain sorted COO and consistent CSR storage while
preserving the task-book mask returned by the public ``non_diag_mask`` op.
CPU and CUDA frontends continue to use their original implementations.
"""

__version__ = "0.1.0"

__all__ = [
    "non_diag_mask",
    "torch_sparse_random_walk",
    "torch_sparse_random_walk_with_rand",
    "is_available",
]

from functools import wraps
from numbers import Number

import torch

# Optional upstream schemas activate the registered PrivateUse1 kernels.
# Without torch_sparse, the direct ops_gnn interfaces remain usable.
try:
    import torch_sparse
except ImportError:
    torch_sparse = None

from ops_gnn import _pybind as _C  # registers the TORCH_LIBRARY blocks
from .gather_csr import gather_csr as _gather_csr_npu
from .ind2ptr import _ind2ptr_npu
from .index_select import index_select as _index_select_npu
from .ptr2ind import _ptr2ind_npu
from .scatter import scatter as _scatter_npu
from .segment_csr import segment_csr as _segment_csr_npu

_SUPPORTED_ARCHS = ("dav-2201", "dav-3510")
if _C.npu_arch not in _SUPPORTED_ARCHS:
    raise ImportError(
        "torch_sparse utility operators require an Ascend A2/A3 (dav-2201) "
        "or Ascend 950 (dav-3510) build")

_ARCH35 = _C.npu_arch == "dav-3510"

# importlib.reload() reuses this module dictionary. Keep the Library handle and
# installed wrapper identities here so registration and wrapping stay
# idempotent without attaching private attributes to the upstream module.
if "_frontend_state" not in globals():
    _frontend_state = {}


# The native binding already exposes this signature, including the public M/N
# keyword names; both architectures use their own kernel.
non_diag_mask = _C.non_diag_mask


if _ARCH35:
    def torch_sparse_random_walk(rowptr, col, start, walk_length):
        """NPU uniform random walk with the kernel-internal Philox RNG."""
        return _C.torch_sparse_random_walk(rowptr, col, start, walk_length)

    def torch_sparse_random_walk_with_rand(rowptr, col, start, walk_length, rand):
        """NPU random walk consuming a caller supplied [S, L] float32 rand tensor.

        A shared rand tensor verifies task-book walk semantics independently of the
        backend RNG. Isolated nodes write -1; float32 rounding is clamped so a
        selected neighbor cannot cross into the next CSR row. Public CPU/NPU RNG
        streams are not aligned by this helper.
        """
        return _C.torch_sparse_random_walk_with_rand(
            rowptr, col, start, walk_length, rand)
else:
    def torch_sparse_random_walk(rowptr, col, start, walk_length):
        """950-only kernel; rejected on A2/A3."""
        raise RuntimeError(
            "torch_sparse_random_walk requires an Ascend 950 (arch35) build")

    def torch_sparse_random_walk_with_rand(rowptr, col, start, walk_length, rand):
        """950-only kernel; rejected on A2/A3."""
        raise RuntimeError(
            "torch_sparse_random_walk_with_rand requires an Ascend 950 "
            "(arch35) build")


def is_available() -> bool:
    return hasattr(torch, "npu") and torch.npu.is_available()


def _validate_diag_values(value, values):
    """Weighted replacement values follow Tensor assignment and same-device rules."""
    if value is None or values is None:
        return
    if isinstance(values, torch.Tensor):
        if values.device != value.device:
            raise RuntimeError("values and stored value must be on the same device")
        # Indexed assignment treats a one-element Tensor as a scalar. Retain
        # that conversion while rejecting silent casts of other Tensor inputs.
        if values.numel() != 1 and values.dtype != value.dtype:
            raise RuntimeError("values and stored value must have the same dtype")
    elif not isinstance(values, Number):
        raise TypeError("values must be a Tensor, numeric scalar, or None")


def _diagonal_entries(entries, values=None, k=0):
    """Replace/sort real COO tensors; independent of the optional SparseStorage class.

    entries is (row, col, value, (rows, columns)). Unweighted inputs ignore values.
    """
    row, col, value, (rows, cols) = entries
    _validate_diag_values(value, values)
    num_diag = max(0, min(rows, cols - k) if k >= 0 else min(rows + k, cols))
    # The public mask deliberately appends the new diagonal slots. Reordering
    # belongs here in the SparseTensor frontend, not in the task-book operator.
    mask = non_diag_mask(row, col, rows, cols, k)
    keep = mask[:row.numel()]
    if num_diag == 0:
        # -INT64_MIN is outside int64 even when arange would be empty.
        diagonal = row.new_empty(0)
        diagonal_col = col.new_empty(0)
    else:
        start = max(0, -k)
        diagonal = torch.arange(start, start + num_diag, dtype=row.dtype,
                                device=row.device)
        diagonal_col = diagonal + k
    new_row = torch.cat((row[keep], diagonal))
    new_col = torch.cat((col[keep], diagonal_col))
    new_value = None
    if value is not None:
        diagonal_value = value.new_empty((num_diag,) + value.shape[1:])
        # Match upstream set_diag's assignment and broadcasting rules. In an
        # unweighted SparseTensor, supplied values are ignored just as upstream.
        diagonal_value[...] = 1 if values is None else values
        new_value = torch.cat((value[keep], diagonal_value))

    if rows * cols <= 1 << 63:
        order = torch.argsort(new_row * cols + new_col, stable=True)
    else:
        order = torch.argsort(new_col, stable=True)
        order = order[torch.argsort(new_row[order], stable=True)]
    new_row, new_col = new_row[order], new_col[order]
    if new_value is not None:
        new_value = new_value[order]
    return new_row, new_col, new_value


def _set_diag_npu(src, values=None, k: int = 0):
    """Wrap the tensor implementation and rebuild optional upstream storage caches."""
    entries = (*src.coo(), src.sparse_sizes())
    new_row, new_col, new_value = _diagonal_entries(entries, values, k)
    from torch_sparse.storage import SparseStorage

    rows, cols = src.sparse_sizes()
    rowptr = _ind2ptr_npu(new_row, rows)
    rowcount = rowptr[1:] - rowptr[:-1]
    colcount = new_col.new_zeros(cols)
    colcount.scatter_add_(0, new_col, torch.ones_like(new_col))
    storage = SparseStorage(
        row=new_row, rowptr=rowptr, col=new_col, value=new_value,
        sparse_sizes=(rows, cols), rowcount=rowcount, colptr=None,
        colcount=colcount, csr2csc=None, csc2csr=None,
        is_sorted=True, trust_data=True,
    )
    return src.from_storage(storage)


class _GatherCsr(torch.autograd.Function):
    """Row expansion by CSR pointers with a segment-sum backward kernel."""

    @staticmethod
    def forward(ctx, src, indptr):
        ctx.save_for_backward(indptr)
        return _gather_csr_npu(src, indptr)

    @staticmethod
    def backward(ctx, grad_out):
        (indptr,) = ctx.saved_tensors
        return _segment_csr_npu(grad_out, indptr, None, "sum"), None


_HAS_NATIVE_INDEX_SELECT = hasattr(_C, "index_select")
_INDEX_SELECT_DTYPES = (torch.int32, torch.int64, torch.float32, torch.float64)


def _select_columns(src, index):
    if _HAS_NATIVE_INDEX_SELECT:
        return _index_select_npu(src, index)
    return torch.index_select(src, 0, index)


def _gather_columns(scale, col):
    """Gather ``scale[col]`` with an optional trailing feature dimension."""
    original_dtype = scale.dtype
    work = (scale if original_dtype in _INDEX_SELECT_DTYPES
            else scale.to(torch.float32))
    if work.dim() == 1:
        gathered = _select_columns(work.contiguous(), col.contiguous())
    else:
        cols = work.size(0)
        tail = tuple(work.shape[1:])
        features = 1
        for size in tail:
            features *= size
        flat_src = work.reshape(cols, features).reshape(-1).contiguous()
        offsets = torch.arange(features, dtype=col.dtype, device=col.device)
        flat_index = (col.reshape(-1, 1) * features + offsets).reshape(-1)
        gathered = _select_columns(flat_src, flat_index.contiguous())
        gathered = gathered.reshape((col.numel(),) + tail)
    if gathered.dtype != original_dtype:
        gathered = gathered.to(original_dtype)
    return gathered


def _sparse_mul_tensor_npu(src, other, inplace):
    """``torch_sparse.mul`` with a dense row/column scaling vector on NPU."""
    rowptr, col, value = src.csr()
    rows, cols = src.sparse_sizes()
    if other.dim() >= 2 and other.size(0) == rows and other.size(1) == 1:
        scale = _GatherCsr.apply(other.squeeze(1), rowptr)
    elif other.dim() >= 2 and other.size(0) == 1 and other.size(1) == cols:
        # Native index_select only accepts float32/float64/int32/int64. Gather
        # half/bfloat16 scales in float32 and cast back to preserve upstream
        # semantics.
        scale = _gather_columns(other.squeeze(0), col)
    else:
        raise ValueError(
            f"Size mismatch: Expected size ({rows}, 1, ...) or "
            f"(1, {cols}, ...), but got size {other.size()}.")
    if value is not None:
        scale = scale.to(value.dtype)
        if scale.dim() < value.dim():
            scale = scale.view(scale.shape + (1,) * (value.dim() - scale.dim()))
        new_value = value.mul_(scale) if inplace else scale.mul(value)
    else:
        new_value = scale
    if inplace:
        return src.set_value_(new_value, layout="coo")
    return src.set_value(new_value, layout="coo")


def _install_sparse_mul_frontend() -> None:
    import importlib

    mul_mod = importlib.import_module("torch_sparse.mul")

    installed_mul = _frontend_state.get("mul")
    if installed_mul is not None and mul_mod.mul is installed_mul:
        torch_sparse.mul = installed_mul
    else:
        original_mul = mul_mod.mul

        @wraps(original_mul)
        def sparse_mul(src, other):
            if src.device().type == "npu" and isinstance(other, torch.Tensor):
                return _sparse_mul_tensor_npu(src, other, False)
            return original_mul(src, other)

        mul_mod.mul = torch_sparse.mul = sparse_mul
        _frontend_state["mul"] = sparse_mul

    installed_mul_ = _frontend_state.get("mul_")
    if installed_mul_ is not None and mul_mod.mul_ is installed_mul_:
        torch_sparse.mul_ = installed_mul_
    else:
        original_mul_ = mul_mod.mul_

        @wraps(original_mul_)
        def sparse_mul_(src, other):
            if src.device().type == "npu" and isinstance(other, torch.Tensor):
                return _sparse_mul_tensor_npu(src, other, True)
            return original_mul_(src, other)

        mul_mod.mul_ = torch_sparse.mul_ = sparse_mul_
        _frontend_state["mul_"] = sparse_mul_


class _SegmentSum(torch.autograd.Function):
    """CSR segment sum with the ``gather_csr`` kernel backward on NPU."""

    @staticmethod
    def forward(ctx, value, rowptr):
        ctx.save_for_backward(rowptr)
        return _segment_csr_npu(value, rowptr, None, "sum")

    @staticmethod
    def backward(ctx, grad_out):
        (rowptr,) = ctx.saved_tensors
        return _gather_csr_npu(grad_out, rowptr), None


def _sparse_sum_all(src, value):
    if value is not None:
        return value.sum()
    return torch.tensor(src.nnz(), dtype=src.dtype(), device=src.device())


def _sparse_sum_dim0(src, value):
    col = src.storage.col()
    if value is None:
        value = torch.ones(col.numel(), dtype=src.dtype(), device=col.device)
    return _scatter_npu(value, col, dim=0, dim_size=src.size(1), reduce="sum")


def _sparse_sum_dim1(src, value):
    rowptr = src.storage.rowptr()
    if value is None:
        return (rowptr[1:] - rowptr[:-1]).to(src.dtype())
    return _SegmentSum.apply(value, rowptr)


def _sparse_sum_npu(src, dim):
    """Evaluate ``torch_sparse.sum`` for NPU ``SparseTensor`` inputs."""
    value = src.storage.value()
    if dim is None:
        return _sparse_sum_all(src, value)
    if dim < 0:
        dim = src.dim() + dim
    if dim == 0:
        return _sparse_sum_dim0(src, value)
    if dim == 1:
        return _sparse_sum_dim1(src, value)
    if dim > 1 and value is not None:
        return value.sum(dim=dim - 1)
    raise ValueError(f"Invalid reduction dimension {dim}")


def _install_sparse_sum_frontend() -> None:
    import torch_sparse.reduce as reduce_mod

    installed_sum = _frontend_state.get("sum")
    if installed_sum is not None and reduce_mod.sum is installed_sum:
        torch_sparse.sum = installed_sum
        return
    original_sum = reduce_mod.sum
    original_reduction = reduce_mod.reduction

    @wraps(original_sum)
    def sparse_sum(src, dim=None):
        if src.device().type == "npu":
            return _sparse_sum_npu(src, dim)
        return original_sum(src, dim)

    @wraps(original_reduction)
    def sparse_reduction(src, dim=None, reduce="sum"):
        if src.device().type == "npu" and reduce == "sum":
            return _sparse_sum_npu(src, dim)
        return original_reduction(src, dim, reduce)

    reduce_mod.reduction = sparse_reduction
    reduce_mod.sum = torch_sparse.sum = sparse_sum
    _frontend_state["sum"] = sparse_sum


def _install_torch_sparse_frontends() -> None:
    if torch_sparse is None:
        return

    # Keep the Library alive in this compatibility module across reloads.
    # Existing explicit NPU implementations are not replaced.
    if "conversion_library" not in _frontend_state:
        library = torch.library.Library("torch_sparse", "IMPL", "PrivateUse1")
        implementations = [("ind2ptr", _ind2ptr_npu),
                           ("ptr2ind", _ptr2ind_npu)]
        if not _ARCH35:
            implementations.append(("non_diag_mask", non_diag_mask))
        for name, implementation in implementations:
            if not _C.has_private_use1_kernel("torch_sparse::" + name):
                library.impl(name, implementation)
        _frontend_state["conversion_library"] = library

    if not _ARCH35:
        from .torch_sparse_spmm_arch22 import install_spmm_frontend
        install_spmm_frontend()
    _install_sparse_mul_frontend()
    _install_sparse_sum_frontend()

    import torch_sparse.diag as diag

    installed_set_diag = _frontend_state.get("set_diag")
    installed_fill_diag = _frontend_state.get("fill_diag")
    if (installed_set_diag is not None
            and diag.set_diag is installed_set_diag
            and diag.fill_diag is installed_fill_diag):
        # Reload with the same torch_sparse modules: re-expose the already
        # installed wrappers and do not stack another layer.
        torch_sparse.set_diag = diag.set_diag
        torch_sparse.fill_diag = diag.fill_diag
        torch_sparse.SparseTensor.set_diag = diag.set_diag
        torch_sparse.SparseTensor.fill_diag = diag.fill_diag
        return

    original_set_diag = diag.set_diag
    original_fill_diag = diag.fill_diag

    @wraps(original_set_diag)
    def set_diag(src, values=None, k=0):
        if src.device().type == "npu":
            return _set_diag_npu(src, values, k)
        return original_set_diag(src, values, k)

    @wraps(original_fill_diag)
    def fill_diag(src, fill_value, k=0):
        if src.device().type != "npu":
            return original_fill_diag(src, fill_value, k)
        value = src.storage.value()
        rows, cols = src.sparse_sizes()
        num_diag = max(0, min(rows, cols - k) if k >= 0 else min(rows + k, cols))
        values = None if value is None else value.new_full(
            (num_diag,) + value.shape[1:], fill_value)
        return _set_diag_npu(src, values, k)

    diag.set_diag = torch_sparse.set_diag = set_diag
    diag.fill_diag = torch_sparse.fill_diag = fill_diag
    torch_sparse.SparseTensor.set_diag = set_diag
    torch_sparse.SparseTensor.fill_diag = fill_diag
    _frontend_state["set_diag"] = set_diag
    _frontend_state["fill_diag"] = fill_diag


_install_torch_sparse_frontends()

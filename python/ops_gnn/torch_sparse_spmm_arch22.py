# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""A2/A3 torch_sparse SpMM frontend backed by ops-gnn native kernels.

The adapters are installed by ``import ops_gnn`` on Ascend A2/A3 (arch22).
``torch_sparse.spmm`` / ``torch_sparse.matmul`` and
``SparseTensor.spmm/matmul/__matmul__`` route NPU dense inputs through
``ops_gnn`` native CSR kernels, with first-order gradients composed from
``ops_gnn.csr_transpose`` and ``ops_gnn.sddmm_csr``. CPU and CUDA inputs keep
the upstream implementations unchanged.
"""

__all__ = ["install_spmm_frontend"]

from functools import wraps
import importlib
import importlib.util
from numbers import Integral
import sys

import torch

from ops_gnn import _pybind as _C
from .csr_transpose import csr_transpose as _csr_transpose_npu
from .index_sort import index_sort as _index_sort_npu
from .sddmm_csr import sddmm_csr as _sddmm_csr_npu

_ARCH = "dav-2201"
_SUPPORTED_DTYPES = (torch.float16, torch.float32)
_REDUCE_ALIASES = {"sum": "sum", "add": "sum", "mean": "mean"}
_ORIGINALS = {}
_LIBRARIES = []


def _original_attr(owner, name):
    """Return the pre-adaptation attribute, surviving reloads."""
    key = (id(owner), name)
    if key not in _ORIGINALS:
        _ORIGINALS[key] = getattr(owner, name)
    return _ORIGINALS[key]


def _is_npu_dense(value):
    return isinstance(value, torch.Tensor) and value.device.type == "npu"


def _is_npu_sparse(value, torch_sparse):
    return (isinstance(value, torch_sparse.SparseTensor)
            and value.device().type == "npu")


def _check_coo_dimension(value):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError("COO m and n must be nonnegative integers")
    if value < 0:
        raise ValueError("COO m and n must be nonnegative integers")
    return int(value)


def _check_mat(mat):
    if not isinstance(mat, torch.Tensor):
        raise TypeError("mat must be a Tensor")
    if mat.device.type != "npu":
        raise ValueError("mat must be an NPU tensor")
    if mat.dim() != 2:
        raise ValueError(
            "A2/A3 torch_sparse SpMM requires a two-dimensional dense tensor")
    if mat.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            "A2/A3 torch_sparse SpMM requires float16 or float32 dense tensors")
    if mat.size(-1) <= 0:
        raise ValueError("mat must have a positive feature dimension")


def _check_indices(indptr, col, device):
    for name, value in (("rowptr", indptr), ("col", col)):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a Tensor")
        if value.device != device:
            raise ValueError("indices and mat must be on the same NPU")
        if value.dim() != 1:
            raise ValueError(f"{name} must be one-dimensional")
        if value.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"{name} must use int32 or int64")
    if indptr.dtype != col.dtype:
        raise ValueError("rowptr and col must use the same index dtype")
    if indptr.numel() == 0:
        raise ValueError("rowptr must be nonempty")


def _normalize_value(value, mat, edges):
    if value is None:
        return None
    if not isinstance(value, torch.Tensor):
        raise TypeError("value must be a Tensor or None")
    if value.device != mat.device:
        raise ValueError("value and mat must be on the same NPU")
    if not value.is_floating_point():
        raise ValueError("value must be a floating-point tensor")
    if value.dim() not in (1, 2):
        raise ValueError("value must be one- or two-dimensional")
    if value.size(0) != edges:
        raise ValueError("value must contain one weight per edge")
    if value.dim() == 2 and value.size(1) not in (1, mat.size(-1)):
        raise ValueError("value must contain 1 or K weights per edge")
    return value if value.dtype == mat.dtype else value.to(mat.dtype)


def _edge_weights(value, features):
    """Materialize per-feature edge weights for the fused mul-sum kernel."""
    width = 1
    for size in value.shape[1:]:
        width *= size
    weight = value.reshape(value.size(0), width)
    if width == 1 and features != 1:
        weight = weight.expand(value.size(0), features)
    return weight.contiguous()


def _copy_lhs_sum(mat, indptr, col):
    """Unweighted destination-row sum through the native copy_lhs kernels."""
    source = mat.detach().contiguous()
    if source.dtype == torch.float16:
        return _C.spmm_sum_csr(indptr, col, source, None)
    return _C.unified_spmm_csr(indptr, col, source, "copy_lhs", "sum",
                               None, None)


def _mul_sum(mat, value, indptr, col):
    """Weighted destination-row sum through the native mul-sum kernel."""
    source = mat.detach().contiguous()
    edge = _edge_weights(value.detach(), source.size(1))
    return _C.spmm_mul_sum_csr(indptr, col, source, edge, None)


def _forward_sum(mat, value, indptr, col):
    if value is None:
        return _copy_lhs_sum(mat, indptr, col)
    return _mul_sum(mat, value, indptr, col)


def _divide_rows(result, indptr):
    degree = (indptr[1:] - indptr[:-1]).clamp_min(1)
    if result.dtype == torch.float16:
        scale = degree.to(torch.float32).unsqueeze(-1)
        return (result.to(torch.float32) / scale).to(torch.float16)
    return result / degree.to(result.dtype).unsqueeze(-1)


class _CsrSpmm(torch.autograd.Function):
    """CSR SpMM sum/mean with native forward and first-order backward."""

    @staticmethod
    def forward(ctx, mat, value, indptr, col, reduce):
        result = _forward_sum(mat, value, indptr, col)
        if reduce == "mean":
            result = _divide_rows(result, indptr)
        ctx.save_for_backward(
            mat,
            value if value is not None else torch.empty(0, dtype=mat.dtype,
                                                       device=mat.device),
            indptr,
            col,
        )
        ctx.has_value = value is not None
        ctx.reduce = reduce
        return result

    @staticmethod
    def backward(ctx, grad_out):
        mat, saved_value, indptr, col = ctx.saved_tensors
        value = saved_value if ctx.has_value else None
        grad = grad_out.detach().contiguous()
        if ctx.reduce == "mean":
            grad = _divide_rows(grad, indptr)
        grad_mat = grad_value = None
        if ctx.has_value and ctx.needs_input_grad[1]:
            grad_value = _value_backward(grad, mat, indptr, col, saved_value)
        if ctx.needs_input_grad[0]:
            grad_mat = _mat_backward(grad, value, indptr, col, mat)
        return grad_mat, grad_value, None, None, None


def _value_backward(grad, mat, indptr, col, value):
    source = mat.detach().contiguous()
    width = 1 if value.dim() == 1 else value.size(1)
    if width == 1:
        result = _sddmm_csr_npu(
            indptr, col, grad, source, op="dot", lhs_target=0, rhs_target=2)
        if value.dim() == 2:
            return result.reshape(result.size(0), 1)
        return result
    return _sddmm_csr_npu(
        indptr, col, grad, source, op="mul", lhs_target=0, rhs_target=2)


def _int64_contiguous(tensor):
    if tensor.dtype != torch.int64:
        tensor = tensor.to(torch.int64)
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    return tensor


def _mat_backward(grad, value, indptr, col, mat):
    indptr64 = _int64_contiguous(indptr)
    col64 = _int64_contiguous(col)
    colptr, row_t = _csr_transpose_npu(indptr64, col64, mat.size(0))
    if value is None:
        return _copy_lhs_sum(grad, colptr, row_t)
    _sorted_col, perm = _index_sort_npu(col64, mat.size(0))
    weight_t = value.detach()[perm]
    if weight_t.dim() == 1:
        weight_t = weight_t.reshape(weight_t.size(0), 1)
    return _mul_sum(grad, weight_t, colptr, row_t)


def _normalize_reduce(reduce):
    if not isinstance(reduce, str) or reduce not in _REDUCE_ALIASES:
        raise NotImplementedError(
            "A2/A3 torch_sparse SpMM supports reduce 'sum', 'add' or 'mean'")
    return _REDUCE_ALIASES[reduce]


def _spmm_csr_npu(rowptr, col, value, mat, reduce="sum"):
    """CSR SpMM on NPU with native kernels and first-order gradients."""
    normalized = _normalize_reduce(reduce)
    _check_mat(mat)
    _check_indices(rowptr, col, mat.device)
    edges = col.numel()
    weight = _normalize_value(value, mat, edges)
    return _CsrSpmm.apply(mat, weight, rowptr, col, normalized)


def _sparse_spmm_npu(src, other, reduce="sum"):
    import torch_sparse

    if not isinstance(src, torch_sparse.SparseTensor):
        raise TypeError("src must be a torch_sparse.SparseTensor")
    normalized = _normalize_reduce(reduce)
    _check_mat(other)
    if other.size(-2) != src.sparse_size(1):
        raise ValueError("sparse columns must match dense N")
    rowptr, col, value = src.csr()
    return _spmm_csr_npu(rowptr, col, value, other, normalized)


def _coo_spmm_npu(index, value, m, n, matrix):
    m = _check_coo_dimension(m)
    n = _check_coo_dimension(n)
    _check_mat(matrix)
    if not isinstance(index, torch.Tensor):
        raise TypeError("COO index must be a Tensor")
    if index.dtype != torch.int64 or index.dim() != 2 or index.size(0) != 2:
        raise ValueError("COO index must be int64 [2, E]")
    if index.device != matrix.device:
        raise ValueError("COO index and mat must be on the same NPU")
    if matrix.size(-2) != n:
        raise ValueError("COO n must match the dense row count")
    edges = index.size(1)
    weight = _normalize_value(value, matrix, edges)
    row = index[0].contiguous()
    col = index[1].contiguous()
    if edges:
        if bool(((row < 0) | (row >= m)).any().item()):
            raise ValueError("COO row out of range")
        if bool(((col < 0) | (col >= n)).any().item()):
            raise ValueError("COO column out of range")
    if edges > 1 and bool((row[1:] < row[:-1]).any().item()):
        row, order = _index_sort_npu(row, m)
        col = col[order]
        if weight is not None:
            weight = weight[order]
    rowptr = _C.ind2ptr(row.contiguous(), m)
    return _spmm_csr_npu(rowptr, col, weight, matrix, "sum")


def _op_spmm_sum(row, rowptr, col, value, colptr, csr2csc, mat):
    return _spmm_csr_npu(rowptr, col, value, mat, "sum")


def _op_spmm_mean(row, rowptr, col, value, rowcount, colptr, csr2csc, mat):
    return _spmm_csr_npu(rowptr, col, value, mat, "mean")


def _register_library_ops():
    if _LIBRARIES:
        return
    for key in ("PrivateUse1", "AutogradPrivateUse1"):
        library = torch.library.Library("torch_sparse", "IMPL", key)
        library.impl("spmm_sum", _op_spmm_sum)
        library.impl("spmm_mean", _op_spmm_mean)
        _LIBRARIES.append(library)


def _patch_frontends(torch_sparse):
    mm_module = importlib.import_module("torch_sparse.matmul")
    coo_module = importlib.import_module("torch_sparse.spmm")

    original_coo = _original_attr(coo_module, "spmm")
    original_tensor_spmm = _original_attr(mm_module, "spmm")
    original_matmul = _original_attr(mm_module, "matmul")
    original_sum = _original_attr(mm_module, "spmm_sum")
    original_mean = _original_attr(mm_module, "spmm_mean")
    original_min = _original_attr(mm_module, "spmm_min")
    original_max = _original_attr(mm_module, "spmm_max")

    def _is_npu_pair(src, other):
        return _is_npu_sparse(src, torch_sparse) and _is_npu_dense(other)

    @wraps(original_coo)
    def coo_spmm(index, value, m, n, matrix):
        if _is_npu_dense(matrix):
            return _coo_spmm_npu(index, value, m, n, matrix)
        return original_coo(index, value, m, n, matrix)

    @wraps(original_tensor_spmm)
    def tensor_spmm(src, other, reduce="sum"):
        if _is_npu_pair(src, other):
            return _sparse_spmm_npu(src, other, reduce)
        return original_tensor_spmm(src, other, reduce)

    @wraps(original_matmul)
    def matmul(src, other, reduce="sum"):
        if _is_npu_pair(src, other):
            return _sparse_spmm_npu(src, other, reduce)
        return original_matmul(src, other, reduce)

    @wraps(original_sum)
    def spmm_sum(src, other):
        if _is_npu_pair(src, other):
            return _sparse_spmm_npu(src, other, "sum")
        return original_sum(src, other)

    @wraps(original_mean)
    def spmm_mean(src, other):
        if _is_npu_pair(src, other):
            return _sparse_spmm_npu(src, other, "mean")
        return original_mean(src, other)

    @wraps(original_min)
    def spmm_min(src, other):
        if _is_npu_pair(src, other):
            return _sparse_spmm_npu(src, other, "min")
        return original_min(src, other)

    @wraps(original_max)
    def spmm_max(src, other):
        if _is_npu_pair(src, other):
            return _sparse_spmm_npu(src, other, "max")
        return original_max(src, other)

    def sparse_tensor_spmm(self, other, reduce="sum"):
        return tensor_spmm(self, other, reduce)

    def sparse_tensor_matmul(self, other, reduce="sum"):
        return matmul(self, other, reduce)

    def sparse_tensor_tensor_matmul(self, other):
        return matmul(self, other, "sum")

    torch_sparse.spmm = coo_spmm
    coo_module.spmm = coo_spmm
    torch_sparse.matmul = matmul
    mm_module.matmul = matmul
    mm_module.spmm = tensor_spmm
    mm_module.spmm_sum = spmm_sum
    mm_module.spmm_mean = spmm_mean
    mm_module.spmm_min = spmm_min
    mm_module.spmm_max = spmm_max
    torch_sparse.SparseTensor.spmm = sparse_tensor_spmm
    torch_sparse.SparseTensor.matmul = sparse_tensor_matmul
    torch_sparse.SparseTensor.__matmul__ = sparse_tensor_tensor_matmul


def _patch_pyg(torch_sparse):
    if importlib.util.find_spec("torch_geometric") is None:
        return
    try:
        pyg_utils = importlib.import_module("torch_geometric.utils")
        pyg_spmm_module = importlib.import_module(
            "torch_geometric.utils._spmm")
    except ImportError:
        return
    original_pyg_spmm = _original_attr(pyg_spmm_module, "spmm")

    @wraps(original_pyg_spmm)
    def pyg_spmm(src, other, reduce="sum"):
        if _is_npu_sparse(src, torch_sparse) and _is_npu_dense(other):
            return _sparse_spmm_npu(src, other, reduce)
        return original_pyg_spmm(src, other, reduce)

    pyg_utils.spmm = pyg_spmm
    pyg_spmm_module.spmm = pyg_spmm
    for name, module in list(sys.modules.items()):
        if name.startswith("torch_geometric") and getattr(
                module, "spmm", None) is original_pyg_spmm:
            setattr(module, "spmm", pyg_spmm)


def install_spmm_frontend():
    """Install the A2/A3 torch_sparse SpMM frontend when torch_sparse exists."""
    if _C.npu_arch != _ARCH:
        return
    try:
        import torch_sparse
    except ImportError:
        return
    _register_library_ops()
    _patch_frontends(torch_sparse)
    _patch_pyg(torch_sparse)

"""
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
"""

import importlib.util
from importlib.metadata import PackageNotFoundError, version as _distribution_version
import os
import platform
import sys
import warnings

import torch

from ._device import select_target
from .typing import Tensor, OptTensor

try:
    __version__ = _distribution_version('ops-gnn')
except PackageNotFoundError:
    __version__ = '0.1.0'

try:
    import torch_npu
except ImportError:
    torch_npu = None

_libc_name, _libc_version = platform.libc_ver()
if _libc_name == 'glibc' and _libc_version:
    try:
        _libc_major, _libc_minor = (int(part) for part in _libc_version.split('.')[:2])
    except ValueError:
        _libc_major = _libc_minor = 0
    if (_libc_major, _libc_minor) >= (2, 41):
        warnings.warn(
            f"glibc {_libc_version} 版本暂不支持（见 README 运行环境说明），"
            "原生扩展可能加载失败或行为异常。",
            RuntimeWarning, stacklevel=2)

try:
    _target = select_target()
    _library = os.path.join(os.path.dirname(__file__), _target, '_pybind.so')
    _spec = importlib.util.spec_from_file_location(__name__ + '._pybind', _library)
    _pybind = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = _pybind
    _spec.loader.exec_module(_pybind)
except (ImportError, OSError, RuntimeError, ValueError) as exc:
    raise ImportError(
        "无法导入 ops_gnn._pybind 原生扩展，NPU 算子不可用。请确认："
        "(1) ops_gnn 与当前 Python、PyTorch 和 torch_npu 版本匹配；"
        "(2) 已加载 CANN 环境（例如执行 set_env.sh，且动态库搜索路径正确）；"
        "(3) wheel 中包含当前设备对应的 kernel 包。"
        "如只编译了单个设备，请设置 CANN_TARGET 选择该设备重新编译。"
        f"原始错误：{exc}"
    ) from exc

if _pybind.npu_arch == 'dav-2201':
    from .coo_row_wise_topk import coo_row_wise_topk
    from .coo_row_wise_sampling_uniform import coo_row_wise_sampling_uniform
    from .csr_row_wise_sampling_biased import csr_row_wise_sampling_biased
    from .csr_row_wise_topk import csr_row_wise_topk
    from .csr_row_wise_per_etype_sampling_uniform import csr_row_wise_per_etype_sampling_uniform
    from .csr_row_wise_sampling_uniform import csr_row_wise_sampling_uniform
    from .csr_row_wise_sampling import csr_row_wise_sampling
    from .coo_row_wise_sampling import coo_row_wise_sampling
    from .coo_row_wise_per_etype_sampling import coo_row_wise_per_etype_sampling
    from .csr_row_wise_sampling_uniform_fused import csr_row_wise_sampling_uniform_fused
    from .neighbor_sampler import neighbor_sampler, neighbor_sample
    from .sample import sample
    from .fps import fps
    from .gather_csr import gather_csr
    from .csr_get_row_nnz import csr_get_row_nnz
    from .csr_slice_rows import csr_slice_rows
    from .csr_get_data import csr_get_data
    from .csr_get_data_and_indices import csr_get_data_and_indices
    from .csr_get_row_data import csr_get_row_data
    from .segment_mm import segment_mm
    from .gather_mm import gather_mm, gather_mm_scatter
    from .csr_transpose import csr_transpose
    from .index_sort import index_sort
    from .gather_coo import gather_coo
    from .graclus_cluster import graclus_cluster
    from .ind2ptr import ind2ptr
    from .index_select import index_select, index_select_scalar
    from .ptr2ind import ptr2ind
    from .torch_sparse_utils import non_diag_mask
    from .sort_edge_index import sort_edge_index
    from .scatter import (
        native_available, scatter, scatter_sum, scatter_add, scatter_mul,
        scatter_mean, scatter_min, scatter_max,
    )
    from .segment_csr import (
        segment_csr, segment_sum_csr, segment_add_csr,
        segment_mean_csr, segment_min_csr, segment_max_csr,
    )
    from .segment_reduce import segment_reduce
    from .bspmm import bspmm
    from .binary_elewise import binary_elewise_l
    from .segment_mm_backward_b import segment_mm_backward_b
    from .segment_coo import (
        segment_coo, segment_sum_coo, segment_add_coo,
        segment_mean_coo, segment_min_coo, segment_max_coo,
    )
    from .segment_logsumexp import segment_logsumexp
    from .scatter_softmax import scatter_softmax
    from .scatter_log_softmax import scatter_log_softmax
    from .scatter_logsumexp import scatter_logsumexp
    from .disjoint_union_coo import disjoint_union_coo
    from .coalesce import coalesce
    from .coo_get_data import coo_get_data
    from .coo_get_data_and_indices import coo_get_data_and_indices
    from .coo_to_csr import coo_to_csr
    from .subgraph import subgraph
    from .sample_adj import sample_adj
    from .scatter_std import scatter_std
    from .edge_softmax import edge_softmax, edge_softmax_backward
    from .sddmm_csr import sddmm_csr
    from .csrmm import csrmm
    from .sddmm_coo import sddmm_coo
    from .spmm import spmm
    from .spmm_coo import spmm_coo
    from .spmm_csr_hetero import spmm_csr_hetero, spmm_csr_hetero_list
    from .coo_has_duplicate import coo_has_duplicate
    from .coo_is_nonzero import coo_is_nonzero
    from .spadd import spadd
    from .spspmm import spspmm
    from .nearest import nearest
    from .update_grad_minmax import update_grad_minmax
    from .backward_segment_cmp import backward_segment_cmp
    __all__ = [
        'coo_row_wise_topk',
        'coo_row_wise_sampling_uniform',
        'csr_row_wise_sampling_biased',
        'csr_row_wise_topk',
        'csr_row_wise_per_etype_sampling_uniform',
        'csr_row_wise_sampling_uniform',
        'csr_row_wise_sampling',
        'coo_row_wise_sampling',
        'coo_row_wise_per_etype_sampling',
        'csr_row_wise_sampling_uniform_fused',
        'neighbor_sampler',
        'neighbor_sample',
        'sample',
        'fps',
        'gather_csr',
        'csr_get_row_nnz',
        'csr_slice_rows',
        'csr_get_data',
        'csr_get_data_and_indices',
        'csr_get_row_data',
        'segment_mm',
        'gather_mm',
        'gather_mm_scatter',
        'csr_transpose',
        'index_sort',
        'gather_coo',
        'graclus_cluster',
        'ind2ptr',
        'index_select',
        'index_select_scalar',
        'ptr2ind',
        'sort_edge_index',
        'native_available', 'scatter', 'scatter_sum', 'scatter_add',
        'scatter_mul', 'scatter_mean', 'scatter_min', 'scatter_max',
        'spmm',
        'spmm_coo',
        'spmm_csr_hetero',
        'spmm_csr_hetero_list',
        'spadd',
        'spspmm',
        'bspmm',
        'binary_elewise_l',
        'segment_mm_backward_b',
        'sddmm_csr',
        'coo_has_duplicate',
        'coo_is_nonzero',
        'csrmm',
        'sddmm_coo',
        'disjoint_union_coo',
        'coalesce',
        'coo_get_data',
        'coo_get_data_and_indices',
        'coo_to_csr',
        'subgraph',
        'sample_adj',
        'nearest',
        'update_grad_minmax',
        'backward_segment_cmp',
        'segment_csr', 'segment_sum_csr', 'segment_add_csr',
        'segment_mean_csr', 'segment_min_csr', 'segment_max_csr',
        'segment_reduce',
        'segment_logsumexp',
        'scatter_softmax',
        'scatter_log_softmax',
        'scatter_logsumexp',
        'scatter_std',
        'edge_softmax',
        'edge_softmax_backward',
        'non_diag_mask',
        'segment_coo', 'segment_sum_coo', 'segment_add_coo',
        'segment_mean_coo', 'segment_min_coo', 'segment_max_coo',
        'Tensor',
        'OptTensor',
    ]
else:
    from .segment_csr import (
        segment_csr, segment_sum_csr, segment_add_csr,
        segment_mean_csr, segment_min_csr, segment_max_csr,
    )
    from .segment_reduce import segment_reduce
    from .segment_coo import (
        segment_coo, segment_sum_coo, segment_add_coo,
        segment_mean_coo, segment_min_coo, segment_max_coo,
    )
    from .segment_logsumexp import segment_logsumexp
    from .scatter_softmax import scatter_softmax
    from .scatter_log_softmax import scatter_log_softmax
    from .scatter_logsumexp import scatter_logsumexp
    from .scatter_std import scatter_std
    from .edge_softmax import edge_softmax, edge_softmax_backward
    from .gather_csr import gather_csr
    from .csr_get_data import csr_get_data
    from .csr_get_data_and_indices import csr_get_data_and_indices
    from .csr_get_row_data import csr_get_row_data
    from .csr_get_row_nnz import csr_get_row_nnz
    from .csr_transpose import csr_transpose
    from .csr_to_coo import csr_to_coo
    from .fps import fps
    from .bspmm import bspmm
    from .spmm import spmm
    from .spmm_csr_hetero import spmm_csr_hetero, spmm_csr_hetero_list
    from .graclus_cluster import graclus_cluster
    from .gather_coo import gather_coo
    from .grid_cluster import grid_cluster
    from .ind2ptr import ind2ptr
    from .index_select import index_select, index_select_scalar
    from .index_sort import index_sort
    from .matrix_exp import matrix_exp
    from .ptr2ind import ptr2ind
    from .sort_edge_index import sort_edge_index
    from .spadd import spadd
    from .spspmm import spspmm
    from .coalesce import coalesce
    from .disjoint_union_coo import disjoint_union_coo
    from .coo_to_csr import coo_to_csr
    from .random_walk import random_walk
    from .sample import sample
    from .subgraph import subgraph
    from .sample_adj import sample_adj
    from .scatter import (
        native_available,
        scatter,
        scatter_add,
        scatter_max,
        scatter_mean,
        scatter_min,
        scatter_mul,
        scatter_sum,
    )
    from .segment_max_csr import segment_max_csr as segment_max_csr_legacy
    from .radius import radius, radius_graph
    from .knn import knn, knn_graph
    from .nearest import nearest
    from .torch_sparse_utils import (
        non_diag_mask, torch_sparse_random_walk, torch_sparse_random_walk_with_rand,
    )

    __all__ = [
        'non_diag_mask',
        'torch_sparse_random_walk',
        'torch_sparse_random_walk_with_rand',
        'spmm',
        'spmm_csr_hetero',
        'spmm_csr_hetero_list',
        'bspmm',
        'gather_csr',
        'csr_get_data',
        'csr_get_data_and_indices',
        'csr_get_row_data',
        'csr_get_row_nnz',
        'csr_transpose',
        'csr_to_coo',
        'fps',
        'graclus_cluster',
        'gather_coo',
        'grid_cluster',
        'random_walk',
        'sample',
        'subgraph',
        'sample_adj',
        'scatter',
        'scatter_sum',
        'scatter_add',
        'scatter_mul',
        'scatter_mean',
        'scatter_min',
        'scatter_max',
        'native_available',
        'segment_max_csr',
        'segment_max_csr_legacy',
        'segment_csr',
        'segment_sum_csr',
        'segment_add_csr',
        'segment_mean_csr',
        'segment_min_csr',
        'segment_reduce',
        'segment_logsumexp',
        'scatter_softmax',
        'scatter_log_softmax',
        'scatter_logsumexp',
        'scatter_std',
        'edge_softmax',
        'edge_softmax_backward',
        'segment_coo',
        'segment_sum_coo',
        'segment_add_coo',
        'segment_mean_coo',
        'segment_min_coo',
        'segment_max_coo',
        'ind2ptr',
        'index_select',
        'index_select_scalar',
        'index_sort',
        'matrix_exp',
        'ptr2ind',
        'sort_edge_index',
        'spadd',
        'spspmm',
        'coalesce',
        'disjoint_union_coo',
        'coo_to_csr',
        'radius',
        'radius_graph',
        'knn',
        'knn_graph',
        'nearest',
        'Tensor',
        'OptTensor',
    ]

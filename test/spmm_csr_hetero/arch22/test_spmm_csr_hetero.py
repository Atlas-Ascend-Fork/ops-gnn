# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Functional tests of ``ops_gnn.spmm_csr_hetero``.

The suite covers the DGL local-id convention, the full message/reduce matrix,
empty relations and rows, int32/int64 and non-contiguous inputs, the per
relation list wrapper and the metadata error paths. The arch35 suite reuses
these cases against the Ascend 950 kernel.
"""
import os
import runpy
from pathlib import Path

import pytest
import torch

_GOLDEN = runpy.run_path(Path(__file__).with_name("golden.py"))
reference = _GOLDEN["hetero_reference"]
_tolerances = _GOLDEN["tolerances"]
check_close = _GOLDEN["check_close"]

OPS = ["copy_lhs", "copy_rhs", "add", "sub", "mul", "div"]
REDUCES = ["sum", "mean", "min", "max"]
DTYPES = [torch.float16, torch.float32]


@pytest.fixture(scope="module")
def api():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    torch.npu.set_device(int(os.environ.get("NPU_DEVICE_ID", "0")))
    import ops_gnn

    if not hasattr(ops_gnn, "spmm_csr_hetero"):
        pytest.skip("spmm_csr_hetero is not exported by this build")
    return ops_gnn


def _check(got, expected, dtype, reduce, op=None):
    rtol, atol = _tolerances(dtype, reduce, op)
    if tuple(got.shape) != tuple(expected.shape):
        raise AssertionError(
            f"shape {tuple(got.shape)} != {tuple(expected.shape)}")
    check_close(got.cpu(), expected, rtol, atol)


def _boundaries(values):
    result = [0]
    total = 0
    for value in values:
        total += int(value)
        result.append(total)
    return result


def _relation_edges(rows, generator, empty):
    if empty or rows == 0:
        return 0
    return int(torch.randint(0, 4 * max(1, rows) + 1, (1,), generator=generator))


def _relation_block(rows, edges, node_count, generator, index_dtype, duplicate):
    """One relation's CSR pointer block and its local source ids."""
    if edges:
        destinations = torch.randint(0, rows, (edges,), generator=generator).sort().values
        columns = torch.randint(0, node_count, (edges,), generator=generator)
    else:
        destinations = torch.empty(0, dtype=torch.int64)
        columns = torch.empty(0, dtype=torch.int64)
    counts = torch.bincount(destinations, minlength=rows)
    pointer = torch.cat([torch.zeros(1, dtype=torch.int64), counts.cumsum(0)])
    if duplicate and edges >= 2:
        columns[1] = columns[0]
    return pointer.to(index_dtype), columns.to(index_dtype)


def _relation_blocks(relations, node_counts, generator, index_dtype, empty_relation,
                     duplicate, relation_rows):
    source_types = [relation % len(node_counts) for relation in range(relations)]
    indptr_blocks = []
    indices_blocks = []
    dst_counts = []
    for relation in range(relations):
        rows = int(torch.randint(1, 6, (1,), generator=generator))
        if relation_rows is not None:
            rows = relation_rows[relation]
        edges = _relation_edges(rows, generator, empty_relation and relation == 1)
        pointer, columns = _relation_block(rows, edges,
                                           node_counts[source_types[relation]],
                                           generator, index_dtype, duplicate)
        indptr_blocks.append(pointer)
        indices_blocks.append(columns)
        dst_counts.append(rows)
    return indptr_blocks, indices_blocks, dst_counts, source_types


def _make_case(relations=4, node_counts=(5, 4, 3), dtype=torch.float32,
               index_dtype=torch.int64, seed=0, empty_relation=False,
               duplicate=False, features=3, relation_rows=None):
    generator = torch.Generator().manual_seed(seed)
    indptr_blocks, indices_blocks, dst_counts, source_types = _relation_blocks(
        relations, node_counts, generator, index_dtype, empty_relation, duplicate,
        relation_rows)
    total_edges = sum(int(block.numel()) for block in indices_blocks)
    total_nodes = int(sum(node_counts))
    x = torch.randn(total_nodes, features, generator=generator).to(dtype)
    edge = torch.randn(total_edges, features, generator=generator).to(dtype)
    return {
        "indptr": torch.cat(indptr_blocks),
        "indices": torch.cat(indices_blocks),
        # rel_ptr indexes the concatenated edge array; the indptr block of
        # relation r starts at dst_ptr[r] + r.
        "rel_ptr": torch.tensor(_boundaries([block.numel() for block in indices_blocks]),
                                dtype=index_dtype),
        "dst_ptr": torch.tensor(_boundaries(dst_counts), dtype=index_dtype),
        "node_ptr": torch.tensor(_boundaries(node_counts), dtype=index_dtype),
        "rel_src_type": torch.tensor(source_types, dtype=index_dtype),
        "x": x,
        "rhs": edge,
    }


def _operands(case, op):
    if op == "copy_rhs":
        return None, case["rhs"]
    if op == "copy_lhs":
        return case["x"], None
    return case["x"], case["rhs"]


def _run(api, case, op, reduce, out=None, dtype=None, x=None, rhs=None):
    x = case["x"] if x is None else x
    rhs = case["rhs"] if rhs is None else rhs
    lhs, edge = _operands({"x": x, "rhs": rhs}, op)
    return api.spmm_csr_hetero(
        case["indptr"].npu(), case["indices"].npu(),
        None if lhs is None else lhs.npu(),
        rel_ptr=case["rel_ptr"].npu(), dst_ptr=case["dst_ptr"].npu(),
        node_ptr=case["node_ptr"].npu(),
        rel_src_type=case["rel_src_type"].npu(), op=op, reduce=reduce,
        out=out, rhs=None if edge is None else edge.npu())


def _expected(case, op, reduce, empty_value=None):
    lhs, edge = _operands(case, op)
    return reference(
        case["indptr"], case["indices"], rel_ptr=case["rel_ptr"],
        dst_ptr=case["dst_ptr"], node_ptr=case["node_ptr"],
        rel_src_type=case["rel_src_type"], x=lhs, rhs=edge, op=op,
        reduce=reduce, empty_value=empty_value)


def test_issue_example(api):
    indptr = torch.tensor([0, 1, 2, 0, 2])
    indices = torch.tensor([0, 1, 0, 0])
    x = torch.tensor([[1.0], [2.0], [3.0]])
    result = api.spmm_csr_hetero(
        indptr.npu(), indices.npu(), x.npu(),
        rel_ptr=torch.tensor([0, 2, 4]).npu(),
        dst_ptr=torch.tensor([0, 2, 3]).npu(),
        node_ptr=torch.tensor([0, 2, 3]).npu(),
        rel_src_type=torch.tensor([0, 1]).npu(),
        op="copy_lhs", reduce="sum")
    expected = torch.tensor([[1.0], [2.0], [6.0]])
    if tuple(result.shape) != (3, 1):
        raise AssertionError(f"shape {tuple(result.shape)} != (3, 1)")
    check_close(result.cpu(), expected, 0, 0)


@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("reduce", REDUCES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_message_and_reduce_matrix(api, op, reduce, dtype):
    case = _make_case(relations=4, dtype=dtype, seed=11, duplicate=True)
    result = _run(api, case, op, reduce)
    _check(result, _expected(case, op, reduce), dtype, reduce, op)


@pytest.mark.parametrize("relations", [1, 2, 8, 32])
def test_relation_counts(api, relations):
    case = _make_case(relations=relations, node_counts=(7, 5, 3), seed=relations)
    result = _run(api, case, "copy_lhs", "sum")
    _check(result, _expected(case, "copy_lhs", "sum"), torch.float32, "sum")


def test_empty_relation_and_empty_rows(api):
    case = _make_case(relations=3, seed=5, empty_relation=True,
                      relation_rows=[0, 4, 3])
    for reduce in REDUCES:
        result = _run(api, case, "copy_lhs", reduce)
        _check(result, _expected(case, "copy_lhs", reduce), torch.float32, reduce)


@pytest.mark.parametrize("empty_value", [float("-inf"), float("inf")])
def test_empty_value_for_min_max(api, empty_value):
    case = _make_case(relations=3, seed=7, relation_rows=[4, 0, 3])
    for reduce in ("min", "max"):
        lhs = case["x"]
        result = api.spmm_csr_hetero(
            case["indptr"].npu(), case["indices"].npu(), lhs.npu(),
            rel_ptr=case["rel_ptr"].npu(), dst_ptr=case["dst_ptr"].npu(),
            node_ptr=case["node_ptr"].npu(),
            rel_src_type=case["rel_src_type"].npu(), op="copy_lhs",
            reduce=reduce, empty_value=empty_value)
        _check(result, _expected(case, "copy_lhs", reduce, empty_value),
               torch.float32, reduce)


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_index_dtypes_and_non_contiguous(api, index_dtype):
    case = _make_case(relations=3, index_dtype=index_dtype, seed=13)
    padded_indptr = torch.zeros(case["indptr"].numel() * 2, dtype=index_dtype)
    padded_indptr[::2] = case["indptr"]
    case["indptr"] = padded_indptr[::2]
    padded_indices = torch.zeros(case["indices"].numel() * 2, dtype=index_dtype)
    padded_indices[::2] = case["indices"]
    case["indices"] = padded_indices[::2]
    padded_x = torch.zeros(case["x"].size(0) * 2, case["x"].size(1),
                           dtype=case["x"].dtype)
    padded_x[::2] = case["x"]
    case["x"] = padded_x[::2]
    result = _run(api, case, "copy_lhs", "sum")
    _check(result, _expected(case, "copy_lhs", "sum"), torch.float32, "sum")


@pytest.mark.parametrize("features", [1, 7, 64])
def test_feature_widths(api, features):
    case = _make_case(relations=5, features=features, seed=17)
    result = _run(api, case, "copy_lhs", "mean")
    _check(result, _expected(case, "copy_lhs", "mean"), torch.float32, "mean")


def test_zero_wide_features(api):
    case = _make_case(relations=3, features=4, seed=18)
    zero = torch.zeros(case["x"].size(0), 0)
    zero_edge = torch.zeros(case["rhs"].size(0), 0)
    result = _run(api, case, "copy_lhs", "sum", x=zero)
    expected = reference(
        case["indptr"], case["indices"], rel_ptr=case["rel_ptr"],
        dst_ptr=case["dst_ptr"], node_ptr=case["node_ptr"],
        rel_src_type=case["rel_src_type"], x=zero, op="copy_lhs", reduce="sum")
    if tuple(result.shape) != (case["dst_ptr"][-1].item(), 0):
        raise AssertionError(f"unexpected empty-feature shape {tuple(result.shape)}")
    if result.numel() != 0 or expected.numel() != 0:
        raise AssertionError("empty feature axis must stay empty")
    result = _run(api, case, "mul", "sum", x=zero, rhs=zero_edge)
    if tuple(result.shape) != (case["dst_ptr"][-1].item(), 0):
        raise AssertionError(f"unexpected empty-feature shape {tuple(result.shape)}")


def test_one_dimensional_features(api):
    case = _make_case(relations=3, features=1, seed=19, dtype=torch.float16)
    flat = case["x"].reshape(-1)
    result = _run(api, case, "copy_lhs", "sum", x=flat)
    expected = reference(
        case["indptr"], case["indices"], rel_ptr=case["rel_ptr"],
        dst_ptr=case["dst_ptr"], node_ptr=case["node_ptr"],
        rel_src_type=case["rel_src_type"], x=flat, op="copy_lhs", reduce="sum")
    if result.dim() != 1:
        raise AssertionError(f"rank-1 feature output must be 1-D, got {result.dim()}")
    _check(result, expected, torch.float16, "sum")


def test_out_argument_and_alias(api):
    case = _make_case(relations=4, seed=23)
    expected = _expected(case, "copy_lhs", "sum")
    out = torch.empty_like(expected).npu()
    result = _run(api, case, "copy_lhs", "sum", out=out)
    if result is not out:
        raise AssertionError("out must be returned as-is")
    check_close(result.cpu(), expected, 1e-5, 1e-6)
    with pytest.raises(RuntimeError):
        _run(api, case, "copy_lhs", "sum", out=case["x"].npu())


def test_shared_source_type(api):
    case = _make_case(relations=4, seed=29)
    case["rel_src_type"] = torch.tensor([0, 0, 1, 0])
    result = _run(api, case, "copy_lhs", "sum")
    _check(result, _expected(case, "copy_lhs", "sum"), torch.float32, "sum")


def test_relation_list_wrapper(api):
    case = _make_case(relations=3, node_counts=(5, 4, 3), seed=31)
    rel = case["rel_ptr"].tolist()
    dst = case["dst_ptr"].tolist()
    node = case["node_ptr"].tolist()
    indptr = case["indptr"].npu()
    indices = case["indices"].npu()
    x = case["x"].npu()
    indptr_list = [indptr[dst[r] + r:dst[r + 1] + r + 1] for r in range(3)]
    indices_list = [indices[rel[r]:rel[r + 1]] for r in range(3)]
    x_list = [x[node[t]:node[t + 1]] for t in range(3)]
    results = api.spmm_csr_hetero_list(
        indptr_list, indices_list, x_list, src_types=[0, 1, 2],
        dst_types=[0, 1, 2], op="copy_lhs", reduce="sum")
    expected = _expected(case, "copy_lhs", "sum")
    if len(results) != 3:
        raise AssertionError(f"expected 3 outputs, got {len(results)}")
    for relation, result in enumerate(results):
        _check(result, expected[dst[relation]:dst[relation + 1]],
               torch.float32, "sum")


def test_relation_list_wrapper_copy_rhs(api):
    case = _make_case(relations=3, seed=37)
    rel = case["rel_ptr"].tolist()
    dst = case["dst_ptr"].tolist()
    indptr = case["indptr"].npu()
    indices = case["indices"].npu()
    rhs = case["rhs"].npu()
    indptr_list = [indptr[dst[r] + r:dst[r + 1] + r + 1] for r in range(3)]
    indices_list = [indices[rel[r]:rel[r + 1]] for r in range(3)]
    rhs_list = [rhs[rel[r]:rel[r + 1]] for r in range(3)]
    results = api.spmm_csr_hetero_list(
        indptr_list, indices_list, rhs_list, src_types=[0, 1, 2],
        dst_types=[0, 1, 2], op="copy_rhs", reduce="sum")
    expected = _expected(case, "copy_rhs", "sum")
    for relation, result in enumerate(results):
        _check(result, expected[dst[relation]:dst[relation + 1]],
               torch.float32, "sum")


@pytest.mark.parametrize("dtype", DTYPES)
def test_single_relation_matches_spmm(api, dtype):
    case = _make_case(relations=1, node_counts=(9,), seed=41, dtype=dtype)
    result = _run(api, case, "copy_lhs", "sum")
    expected = api.spmm(case["indptr"].npu(), case["indices"].npu(),
                        case["x"].npu(), reduce="sum")
    if tuple(result.shape) != tuple(expected.shape):
        raise AssertionError(
            f"shape {tuple(result.shape)} != {tuple(expected.shape)}")
    rtol, atol = _tolerances(dtype, "sum")
    check_close(result.cpu(), expected.cpu(), rtol, atol)


def test_invalid_metadata(api):
    case = _make_case(relations=2, node_counts=(4, 3), seed=43)
    base = dict(case)

    def call(overrides, index_overrides=None, out=None, x=None):
        arguments = dict(base)
        arguments.update(overrides)
        indices = arguments["indices"]
        if index_overrides:
            indices = indices.clone()
            for position, value in index_overrides.items():
                indices[position] = value
        return api.spmm_csr_hetero(
            arguments["indptr"].npu(), indices.npu(),
            (arguments["x"] if x is None else x).npu() if arguments["x"] is not None else None,
            rel_ptr=arguments["rel_ptr"].npu(), dst_ptr=arguments["dst_ptr"].npu(),
            node_ptr=arguments["node_ptr"].npu(),
            rel_src_type=arguments["rel_src_type"].npu(), op="copy_lhs",
            reduce="sum", out=out)

    with pytest.raises(RuntimeError):
        call({}, index_overrides={0: 99})
    with pytest.raises(RuntimeError):
        call({"rel_src_type": torch.tensor([0, 7])})
    with pytest.raises(RuntimeError):
        call({"dst_ptr": torch.tensor([0, 3, 2])})
    with pytest.raises(RuntimeError):
        call({"rel_ptr": torch.tensor([0, 4, 3])})
    with pytest.raises(RuntimeError):
        call({"indptr": base["indptr"][:-1]})
    with pytest.raises(RuntimeError):
        call({"rel_ptr": base["rel_ptr"] + 1})
    with pytest.raises(RuntimeError):
        call({"node_ptr": torch.tensor([0, 5, 6])})
    # A graph with relations but T=0 has no valid source type, even when the
    # node count is zero; both message directions must reject it before the
    # kernel can index node_ptr / rel_src_type.
    with pytest.raises(RuntimeError):
        call({"node_ptr": torch.tensor([0])})
    with pytest.raises(RuntimeError):
        api.spmm_csr_hetero(
            base["indptr"].npu(), base["indices"].npu(), None,
            rel_ptr=base["rel_ptr"].npu(), dst_ptr=base["dst_ptr"].npu(),
            node_ptr=torch.tensor([0]).npu(),
            rel_src_type=base["rel_src_type"].npu(), op="copy_rhs",
            reduce="sum",
            rhs=torch.ones(base["indices"].numel(), 1,
                           dtype=base["x"].dtype).npu())
    broken_indptr = base["indptr"].clone()
    broken_indptr[0] = 1
    with pytest.raises(RuntimeError):
        call({"indptr": broken_indptr})
    expected = _expected(base, "copy_lhs", "sum")
    with pytest.raises(RuntimeError):
        call({}, out=torch.empty(expected.size(0), 99).npu())
    with pytest.raises(RuntimeError):
        call({}, x=base["x"].clone().requires_grad_(True))


def test_invalid_sources_with_equal_node_types(api):
    # Equal node types take the single-range path, so the id range has to be
    # rejected there as well.
    case = _make_case(relations=2, node_counts=(4, 4), seed=47, duplicate=True)
    if case["indices"].numel() == 0:
        raise AssertionError("the case must contain at least one edge")
    for value in (4, -1):
        indices = case["indices"].clone()
        indices[0] = value
        with pytest.raises(RuntimeError):
            api.spmm_csr_hetero(
                case["indptr"].npu(), indices.npu(), case["x"].npu(),
                rel_ptr=case["rel_ptr"].npu(), dst_ptr=case["dst_ptr"].npu(),
                node_ptr=case["node_ptr"].npu(),
                rel_src_type=case["rel_src_type"].npu(), op="copy_lhs",
                reduce="sum")


@pytest.mark.parametrize("actual,expected", [
    (1.0, float("inf")), (float("-inf"), float("inf")), (float("inf"), 1.0),
])
def test_reference_rejects_infinity_mismatch(actual, expected):
    with pytest.raises(AssertionError):
        check_close(torch.tensor([actual]), torch.tensor([expected]), 1e-5, 1e-6)


def test_copy_rhs_checks_each_relation_before_concatenation():
    from ops_gnn import spmm_csr_hetero_list

    ptr = [torch.tensor([0, 1]), torch.tensor([0, 2])]
    ids = [torch.tensor([0]), torch.tensor([0, 1])]
    features = [torch.tensor([1., 2.]), torch.tensor([3.])]
    with pytest.raises(RuntimeError, match="one feature row per edge"):
        spmm_csr_hetero_list(ptr, ids, features, [0, 0], [0, 0], op="copy_rhs")


def test_reference_issue_example():
    indptr = torch.tensor([0, 1, 2, 0, 2])
    indices = torch.tensor([0, 1, 0, 0])
    x = torch.tensor([[1.0], [2.0], [3.0]])
    expected = reference(
        indptr, indices, rel_ptr=torch.tensor([0, 2, 4]),
        dst_ptr=torch.tensor([0, 2, 3]), node_ptr=torch.tensor([0, 2, 3]),
        rel_src_type=torch.tensor([0, 1]), x=x, op="copy_lhs", reduce="sum")
    check_close(expected, torch.tensor([[1.0], [2.0], [6.0]]), 0, 0)


def test_relation_list_rejects_non_integer_types(api):
    case = _make_case(relations=2, node_counts=(4, 3), seed=53)
    rel = case["rel_ptr"].tolist()
    dst = case["dst_ptr"].tolist()
    indptr = case["indptr"].npu()
    indices = case["indices"].npu()
    indptr_list = [indptr[dst[r] + r:dst[r + 1] + r + 1] for r in range(2)]
    indices_list = [indices[rel[r]:rel[r + 1]] for r in range(2)]
    x_list = [case["x"][:4].npu(), case["x"][4:].npu()]
    for bad_types in ([True, 1], [False, 1], [0.0, 1], ["0", 1], [None, 1]):
        with pytest.raises(TypeError):
            api.spmm_csr_hetero_list(
                indptr_list, indices_list, x_list, src_types=bad_types,
                dst_types=[0, 1])
        with pytest.raises(TypeError):
            api.spmm_csr_hetero_list(
                indptr_list, indices_list, x_list, src_types=[0, 1],
                dst_types=bad_types)

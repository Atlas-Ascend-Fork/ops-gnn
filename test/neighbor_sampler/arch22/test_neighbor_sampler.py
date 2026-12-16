# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Functional tests for neighbor_sampler on Ascend A2/A3 (arch22)."""

import importlib.util
import os

import pytest
import torch


def _load_golden():
    directory = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location(
        "_golden_neighbor_sampler_arch22", os.path.join(directory, "golden.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_golden = _load_golden()
cycle_graph = _golden.cycle_graph
make_csr = _golden.make_csr
neighbor_sample_reference = _golden.neighbor_sample_reference
validate_sample = _golden.validate_sample


@pytest.fixture
def op():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    torch.npu.set_device(int(os.environ.get("NPU_DEVICE_ID", "0")))
    from ops_gnn import neighbor_sampler
    return neighbor_sampler


def as_device(values, dtype, like=None):
    tensor = torch.tensor(values, dtype=dtype)
    return tensor.npu()


def assert_same(result, expected):
    for actual, ref in zip(result, expected):
        if isinstance(actual, torch.Tensor):
            assert torch.equal(actual.cpu(), torch.tensor(ref, dtype=actual.dtype))
        else:
            assert actual == ref


def run_reference_case(
    op,
    rowptr,
    col,
    seed,
    num_neighbors,
    *,
    dtype=torch.int64,
    csc=False,
    replace=False,
    disjoint=False,
    node_time=None,
    edge_time=None,
    seed_time=None,
    temporal_strategy="uniform",
    return_edge_id=True,
    rng_seed=17,
):
    kwargs = dict(
        csc=csc,
        replace=replace,
        disjoint=disjoint,
        temporal_strategy=temporal_strategy,
        return_edge_id=return_edge_id,
        rng_seed=rng_seed,
    )
    if node_time is not None:
        kwargs["node_time"] = torch.tensor(node_time, dtype=torch.int64).npu()
    if edge_time is not None:
        kwargs["edge_time"] = torch.tensor(edge_time, dtype=torch.int64).npu()
    if seed_time is not None:
        kwargs["seed_time"] = torch.tensor(seed_time, dtype=torch.int64).npu()
    result = op(
        as_device(rowptr, dtype), as_device(col, dtype), as_device(seed, dtype),
        list(num_neighbors), **kwargs)
    expected = neighbor_sample_reference(
        rowptr, col, seed, list(num_neighbors),
        csc=csc, replace=replace, disjoint=disjoint,
        temporal_strategy=temporal_strategy, return_edge_id=return_edge_id,
        rng_seed=rng_seed,
        node_time=node_time, edge_time=edge_time, seed_time=seed_time)
    validate_sample(
        rowptr, col, seed, list(num_neighbors), result,
        node_time=node_time, edge_time=edge_time, seed_time=seed_time,
        csc=csc, replace=replace, disjoint=disjoint,
        temporal_strategy=temporal_strategy, return_edge_id=return_edge_id)
    for index, (actual, ref) in enumerate(zip(result, expected)):
        if isinstance(actual, torch.Tensor):
            ref_tensor = torch.as_tensor(ref, dtype=actual.dtype).reshape(actual.shape)
            assert torch.equal(actual.cpu(), ref_tensor)
        elif actual is None:
            assert not return_edge_id and index == 3
        else:
            assert actual == ref
    return result


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_cycle_all_neighbors_matches_pyg_reference(op, dtype):
    rowptr, col = cycle_graph(6)
    result = run_reference_case(
        op, rowptr, col, [2, 3], [-1, -1], dtype=dtype, rng_seed=3)
    # Expected arrays follow pyg-lib's neighbor_sample CPU test.
    assert result[0].cpu().tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    assert result[1].cpu().tolist() == [2, 1, 0, 3, 4, 0, 1, 5]
    assert result[2].cpu().tolist() == [2, 3, 1, 4, 0, 5]
    assert result[3].cpu().tolist() == [4, 5, 6, 7, 2, 3, 8, 9]
    assert result[4] == [2, 2, 2]
    assert result[5] == [4, 4]


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("csc", [False, True])
@pytest.mark.parametrize("replace", [False, True])
def test_two_hop_sampling_variants(op, dtype, csc, replace):
    rowptr, col = cycle_graph(9)
    run_reference_case(
        op, rowptr, col, [0, 4], [2, 1], dtype=dtype, csc=csc,
        replace=replace, rng_seed=123)


def test_fanout_and_zero_degree(op):
    rowptr, col = make_csr([(0, 1), (0, 2), (0, 3), (2, 0)], 5)
    result = run_reference_case(
        op, rowptr, col, [0, 1, 2, 4], [2, 1], return_edge_id=True, rng_seed=9)
    assert result[4] == [4, 0, 0]
    assert result[5] == [3, 0]


def test_zero_hop_and_empty_seed(op):
    rowptr, col = cycle_graph(4)
    result = run_reference_case(op, rowptr, col, [0, 2], [], rng_seed=1)
    assert result[0].numel() == 0 and result[1].numel() == 0
    assert result[2].cpu().tolist() == [0, 2]
    assert result[3].numel() == 0
    assert result[4] == [2]
    assert result[5] == []

    empty_seed = op(
        as_device(rowptr, torch.int64), as_device(col, torch.int64),
        as_device([], torch.int64), [-1, 2], rng_seed=1)
    assert empty_seed[0].numel() == 0
    assert empty_seed[1].numel() == 0
    assert empty_seed[2].shape == (0,)
    assert empty_seed[3].numel() == 0
    assert empty_seed[4] == [0, 0, 0]
    assert empty_seed[5] == [0, 0]


def test_empty_graph_and_return_edge_id_false(op):
    empty = op(
        as_device([0, 0, 0], torch.int64), as_device([], torch.int64),
        as_device([0, 1], torch.int64), [-1], rng_seed=2)
    assert empty[0].numel() == 0
    assert empty[2].cpu().tolist() == [0, 1]
    assert empty[4] == [2, 0]
    assert empty[5] == [0]

    rowptr, col = cycle_graph(5)
    result = run_reference_case(
        op, rowptr, col, [1], [2, 2], return_edge_id=False, rng_seed=5)
    assert result[3] is None


def test_disjoint_all_neighbors_matches_pyg_reference(op):
    rowptr, col = cycle_graph(6)
    result = run_reference_case(
        op, rowptr, col, [2, 3], [2, 2], disjoint=True, rng_seed=4)
    # Expected arrays follow pyg-lib's disjoint neighbor_sample CPU test.
    assert result[0].cpu().tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    assert result[1].cpu().tolist() == [2, 3, 4, 5, 6, 0, 0, 7, 8, 1, 1, 9]
    assert result[2].cpu().tolist() == [
        [0, 2], [1, 3], [0, 1], [0, 3], [1, 2],
        [1, 4], [0, 0], [0, 4], [1, 1], [1, 5]]
    assert result[3].cpu().tolist() == [4, 5, 6, 7, 2, 3, 6, 7, 4, 5, 8, 9]


def test_disjoint_random_and_zero_hop(op):
    rowptr, col = make_csr([(0, 1), (0, 2), (1, 2), (2, 0)], 3)
    run_reference_case(
        op, rowptr, col, [0, 0, 1], [1, 1], disjoint=True, rng_seed=8)
    run_reference_case(
        op, rowptr, col, [0, 1], [1], disjoint=True, replace=True, rng_seed=8)


def test_node_temporal_matches_pyg_reference(op):
    rowptr, col = cycle_graph(6)
    # Neighbor lists sorted by time == node id, like pyg-lib's temporal test.
    rows = []
    for row in range(6):
        neighbors = sorted(col[rowptr[row]:rowptr[row + 1]])
        rows.extend(neighbors)
    sorted_col = rows
    node_time = list(range(6))
    result = run_reference_case(
        op, rowptr, sorted_col, [2, 3], [2, 2], disjoint=True,
        node_time=node_time, rng_seed=6)
    assert result[0].cpu().tolist() == [0, 1, 2, 2, 3, 3]
    assert result[1].cpu().tolist() == [2, 3, 4, 0, 5, 1]
    assert result[2].cpu().tolist() == [
        [0, 2], [1, 3], [0, 1], [1, 2], [0, 0], [1, 1]]
    assert result[3].cpu().tolist() == [4, 6, 2, 3, 4, 5]

    run_reference_case(
        op, rowptr, sorted_col, [2, 3], [1, 2], disjoint=True,
        node_time=node_time, temporal_strategy="last", rng_seed=6)


def test_edge_temporal_matches_pyg_reference(op):
    rowptr, col = cycle_graph(6)
    edge_time = list(range(len(col)))
    result = run_reference_case(
        op, rowptr, col, [2, 3], [2, 2], disjoint=True,
        edge_time=edge_time, seed_time=[5, 6], rng_seed=7)
    assert result[0].cpu().tolist() == [0, 0, 1, 2, 2, 4, 4]
    assert result[1].cpu().tolist() == [2, 3, 4, 5, 0, 6, 1]
    assert result[3].cpu().tolist() == [4, 5, 6, 2, 3, 4, 5]

    empty = run_reference_case(
        op, rowptr, col, [2, 3], [1, 1], disjoint=True, replace=True,
        edge_time=edge_time, seed_time=[-1, -1], rng_seed=7)
    assert empty[0].numel() == 0 and empty[1].numel() == 0
    assert empty[2].cpu().tolist() == [[0, 2], [1, 3]]


def test_reproducible_seed_and_seed_changes_draws(op):
    rowptr, col = make_csr([(0, dst) for dst in range(1, 12)], 12)
    args = (as_device(rowptr, torch.int64), as_device(col, torch.int64),
            as_device([0], torch.int64), [2])
    first = op(*args, rng_seed=11)
    second = op(*args, rng_seed=11)
    other = op(*args, rng_seed=12)
    for left, right in zip(first, second):
        if isinstance(left, torch.Tensor):
            assert torch.equal(left.cpu(), right.cpu())
        else:
            assert left == right
    assert not torch.equal(first[3].cpu(), other[3].cpu())


def test_weighted_sampling(op):
    # Node 0 has three edges; only the middle one has positive weight.
    rowptr, col = make_csr([(0, 0), (0, 1), (0, 2), (1, 2)], 3)
    weight = torch.tensor([0.0, 2.0, 0.0, 1.0], dtype=torch.float32).npu()
    for replace in (False, True):
        result = op(
            as_device(rowptr, torch.int64), as_device(col, torch.int64),
            as_device([0, 1], torch.int64), [2],
            replace=replace, edge_weight=weight, rng_seed=21)
        validate_sample(
            rowptr, col, [0, 1], [2], result,
            edge_weight=weight, replace=replace)
        expected_edge = [1, 1, 3, 3] if replace else [1, 0, 3]
        assert result[3].cpu().tolist() == expected_edge

    # Full neighborhood ignores weights and preserves all three edges.
    result = op(
        as_device(rowptr, torch.int64), as_device(col, torch.int64),
        as_device([0], torch.int64), [-1], edge_weight=weight, rng_seed=1)
    assert result[3].cpu().tolist() == [0, 1, 2]


def test_duplicate_seeds_and_non_contiguous_inputs(op):
    rowptr, col = cycle_graph(5)
    ptr = as_device(rowptr, torch.int64)
    c = as_device(col, torch.int64)
    seed = as_device([1, 1, 2], torch.int64)
    result = op(ptr, c, seed, [1], rng_seed=13)
    validate_sample(rowptr, col, [1, 1, 2], [1], result)

    backing_ptr = torch.empty(len(rowptr) * 2, dtype=torch.int64, device="npu")
    backing_ptr[::2] = as_device(rowptr, torch.int64)
    strided_ptr = backing_ptr[::2]
    backing_col = torch.empty(len(col) * 2, dtype=torch.int64, device="npu")
    backing_col[::2] = as_device(col, torch.int64)
    strided_col = backing_col[::2]
    assert not strided_ptr.is_contiguous() and not strided_col.is_contiguous()
    strided_result = op(strided_ptr, strided_col, seed, [1], rng_seed=13)
    assert torch.equal(strided_result[2].cpu(), result[2].cpu())
    assert torch.equal(strided_result[3].cpu(), result[3].cpu())


def test_large_random_graph_matches_reference(op):
    generator = torch.Generator().manual_seed(2026)
    num_nodes = 300
    edges = []
    for _ in range(1800):
        src = int(torch.randint(0, num_nodes, (1,), generator=generator))
        dst = int(torch.randint(0, num_nodes, (1,), generator=generator))
        edges.append((src, dst))
    rowptr, col = make_csr(edges, num_nodes)
    seeds = list(range(0, 120, 3))
    for dtype in (torch.int32, torch.int64):
        run_reference_case(
            op, rowptr, col, seeds, [4, 3], dtype=dtype, rng_seed=99)
        run_reference_case(
            op, rowptr, col, seeds[:10], [5, 2], dtype=dtype,
            replace=True, disjoint=True, rng_seed=44)


def test_weighted_multiple_positive_weights(op):
    rowptr, col = make_csr(
        [(0, 1), (0, 2), (0, 3), (0, 4), (1, 0), (1, 2)], 5)
    weight = torch.tensor(
        [1.0, 2.0, 3.0, 4.0, 0.5, 1.5], dtype=torch.float32).npu()
    for replace in (False, True):
        result = op(
            as_device(rowptr, torch.int64), as_device(col, torch.int64),
            as_device([0, 1], torch.int64), [3],
            replace=replace, edge_weight=weight, rng_seed=31)
        validate_sample(
            rowptr, col, [0, 1], [3], result,
            edge_weight=weight, replace=replace)
        assert result[4] == [2, 3]
        assert result[5] == [6 if replace else 5]
    # A full neighborhood still returns all edges regardless of weights.
    full = op(
        as_device(rowptr, torch.int64), as_device(col, torch.int64),
        as_device([0], torch.int64), [-1], edge_weight=weight, rng_seed=1)
    assert full[3].cpu().tolist() == [0, 1, 2, 3]


def test_weighted_without_replacement_fills_zero_weights(op):
    # pyg-lib _biased_sample count parity: count < population returns exactly
    # count unique edges; zero-weight entries fill after positive weights end.
    rowptr, col = make_csr([(0, 1), (0, 2), (0, 3)], 4)
    ptr = as_device(rowptr, torch.int64)
    c = as_device(col, torch.int64)
    seed = as_device([0], torch.int64)
    cases = [
        ([1.0, 0.0, 0.0], 2, {0}),
        ([0.0, 1.0, 0.0], 2, {1}),
        ([0.0, 0.0, 0.0], 2, set()),
    ]
    for values, fanout, positive in cases:
        weight = torch.tensor(values, dtype=torch.float32).npu()
        result = op(ptr, c, seed, [fanout], edge_weight=weight, rng_seed=7)
        validate_sample(
            rowptr, col, [0], [fanout], result,
            edge_weight=weight, replace=False)
        picked = result[3].cpu().tolist()
        assert len(picked) == fanout and len(set(picked)) == fanout
        assert positive.issubset(set(picked))


def test_weighted_fp64_tiny_positive_per_row(op):
    # FP64 weights must be validated/scaled before narrowing to FP32 so a tiny
    # positive row does not underflow to zero. Row 0 has 1e300 next to a tiny
    # row 1e-300 to verify per-row normalization.
    rowptr, col = make_csr(
        [(0, 1), (0, 2), (1, 2), (1, 0)], 3)
    weight = torch.tensor(
        [1e300, 0.0, 1e-300, 0.0], dtype=torch.float64).npu()
    ptr = as_device(rowptr, torch.int64)
    c = as_device(col, torch.int64)
    seed = as_device([0, 1], torch.int64)
    for replace in (False, True):
        result = op(
            ptr, c, seed, [1], edge_weight=weight, replace=replace, rng_seed=1)
        validate_sample(
            rowptr, col, [0, 1], [1], result,
            edge_weight=weight, replace=replace)
        assert result[3].cpu().tolist() == [0, 2]


def test_weighted_large_finite_weights_stay_finite(op):
    # Summing two 3e38 FP32 weights overflows to inf without row scaling.
    # Both equal-weight edges must remain reachable across seeds.
    rowptr, col = make_csr([(0, 1), (0, 2)], 3)
    weight = torch.tensor([3e38, 3e38], dtype=torch.float32).npu()
    ptr = as_device(rowptr, torch.int64)
    c = as_device(col, torch.int64)
    seen = set()
    for replace in (False, True):
        seen = set()
        for seed_value in range(32):
            result = op(
                ptr, c, as_device([0], torch.int64), [1],
                edge_weight=weight, replace=replace, rng_seed=seed_value)
            validate_sample(
                rowptr, col, [0], [1], result,
                edge_weight=weight, replace=replace)
            assert result[3].numel() == 1
            seen.update(result[3].cpu().tolist())
        assert seen == {0, 1}, (replace, seen)


def test_invalid_arguments_rejected(op):
    rowptr, col = cycle_graph(4)
    ptr = as_device(rowptr, torch.int64)
    c = as_device(col, torch.int64)
    seed = as_device([0], torch.int64)
    with pytest.raises((ValueError, TypeError, RuntimeError)):
        op(ptr, c, as_device([4], torch.int64), [1])
    with pytest.raises((ValueError, TypeError, RuntimeError)):
        op(ptr, as_device(col[:-1], torch.int64), seed, [1])
    with pytest.raises((ValueError, TypeError, RuntimeError)):
        op(ptr, c, seed, [-2])
    with pytest.raises((ValueError, TypeError, RuntimeError)):
        op(ptr, c, seed, [1], directed=False)
    with pytest.raises((ValueError, TypeError, RuntimeError)):
        op(ptr, c, seed, [True])
    with pytest.raises((ValueError, TypeError, RuntimeError)):
        op(ptr, c, seed, [1], temporal_strategy="bad")
    with pytest.raises((ValueError, TypeError, RuntimeError)):
        op(ptr, c, seed, [1], node_time=as_device(list(range(4)), torch.int64))
    with pytest.raises((ValueError, TypeError, RuntimeError)):
        op(ptr, c, seed, [1], edge_time=as_device(list(range(len(col))), torch.int64),
           disjoint=True)
    with pytest.raises((ValueError, TypeError, RuntimeError)):
        op(ptr, c, seed, [1], edge_weight=torch.ones(len(col)).npu(),
           node_time=as_device(list(range(4)), torch.int64), disjoint=True)
    with pytest.raises((ValueError, TypeError, RuntimeError)):
        op(ptr, c, seed, [1],
           edge_weight=torch.tensor([-1.0] * len(col)).npu())
    with pytest.raises((ValueError, TypeError, RuntimeError)):
        op(as_device([0, 2, 1, 2], torch.int64), c, seed, [1])
    with pytest.raises((ValueError, TypeError, RuntimeError)):
        op(ptr, as_device([0, 4, 1, 2], torch.int64), seed, [1])
    with pytest.raises((ValueError, TypeError, RuntimeError)):
        op(ptr, c, seed, [1], rng_seed=-1)
    with pytest.raises((ValueError, TypeError, RuntimeError)):
        op(ptr, c, seed, [1], random_seed=1, rng_seed=2)


def test_alias_and_default_seed(op):
    from ops_gnn import neighbor_sample
    rowptr, col = cycle_graph(5)
    result = neighbor_sample(
        as_device(rowptr, torch.int64), as_device(col, torch.int64),
        as_device([0], torch.int64), 1)
    assert result[2].numel() >= 1
    assert result[4][0] == 1

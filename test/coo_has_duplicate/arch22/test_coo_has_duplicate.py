# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""A2/A3 COOHasDuplicate functional tests.

Single test module for the ``dav-2201`` (A2/A3) build, following the
``test/<op>/<arch>/golden.py`` + ``test_<op>.py`` layout used by the other
operators.  All four case groups below assert through the public
``ops_gnn.coo_has_duplicate(row, col)`` entry against the same standalone
PyTorch CPU oracle ``golden.cpu_reference``:

* L0 acceptance: duplicate / no-duplicate / self-loop edge classes over
  int32/int64, large graphs, and an exhaustive sweep over <= 3 nodes;
* DGL ``is_multigraph`` semantic port: the official step-wise insertion case
  and the dgl-ascend PR #51 reference scenarios;
* multi-block black-box structure: ``n == B`` / ``n < B`` idle slices and
  cross-block duplicate pairs driven through the internal block-count hook,
  plus the host-side validation rejections;
* white-box branches derived from the kernel source: the LSD/packed route
  boundary, the count sub-window boundaries, the block-count hook limits and
  the packed-key overflow guard.

``NPU_DEVICE_ID`` selects the device.
"""

import os
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import ops_gnn

_GOLDEN = runpy.run_path(str(Path(__file__).with_name("golden.py")))
cpu_reference = _GOLDEN["cpu_reference"]
EDGE_CASES = _GOLDEN["EDGE_CASES"]
big_multigraph_row_col = _GOLDEN["big_multigraph_row_col"]

DTYPES = (torch.int32, torch.int64)

# Multi-block block-count scanning hooks; BLOCKS_ENV is the internal host
# override (positive integer in [1, 40]) exercised through the public entry.
B_HOOKS = (1, 8, 16, 32)
BLOCKS_ENV = "OPSGNN_COO_HAS_DUP_BLOCKS"

# KMAX mirrors the 4M distinct-id budget of the LSD path in the host; KRADIX is
# a test-side column-domain probe for the kernel count sub-window boundaries.
KMAX = 1 << 22
KRADIX = 40000


def _to_npu(row: torch.Tensor, col: torch.Tensor, dtype) -> tuple:
    return row.to(dtype).to("npu"), col.to(dtype).to("npu")


def _assert_against_golden(row: torch.Tensor, col: torch.Tensor, dtype) -> None:
    """Assert the public operator equals the authoritative CPU oracle."""
    nrow, ncol = _to_npu(row, col, dtype)
    expected = cpu_reference(nrow, ncol)
    assert ops_gnn.coo_has_duplicate(nrow, ncol) == expected


def _with_blocks(blocks, row, col, dtype):
    """Drive the internal host block-count hook then assert against the golden.

    The env override is restored in a ``finally`` so a block-count scan never
    leaks into the surrounding default-path cases.
    """
    os.environ[BLOCKS_ENV] = str(blocks)
    try:
        _assert_against_golden(row, col, dtype)
    finally:
        os.environ.pop(BLOCKS_ENV, None)


def _run_env_blocks(blocks, n=64, timeout=30):
    """Run one call under the block-count hook in a guarded subprocess.

    A hard wall-clock ``timeout`` reports a kernel that never returns as a
    clean failure (returncode 124) instead of hanging the whole session.
    """
    script = (
        "import os, torch, ops_gnn\n"
        "os.environ['{env}']='{blocks}'\n"
        "r=torch.arange({n},dtype=torch.long); c=torch.arange({n},dtype=torch.long)\n"
        "r[1]=r[2]=13; c[1]=c[2]=13\n"
        "got=ops_gnn.coo_has_duplicate(r.npu(),c.npu())\n"
        "print('RESULT:'+str(got))\n"
    ).format(env=BLOCKS_ENV, blocks=blocks, n=n)
    try:
        proc = subprocess.run([sys.executable, "-c", script], capture_output=True,
                              text=True, timeout=timeout)
        return proc.returncode, proc.stdout
    except subprocess.TimeoutExpired:
        return 124, ""


def _unique_base(n: int, col_shift: int) -> tuple:
    row = torch.arange(n, dtype=torch.long)
    col = torch.arange(n, dtype=torch.long) + col_shift
    return row, col


def _inject_duplicate_at(row, col, i, j, target):
    """Force the same pair ``target`` at two positions -> one duplicate."""
    row[i] = row[j] = target[0]
    col[i] = col[j] = target[1]
    return row, col


def chunk_of(n: int, b: int) -> int:
    """Floor length of a contiguous slice when ``n`` items span ``b`` blocks."""
    return (n + b - 1) // b


def unique_pairs(n: int):
    """``n`` strictly distinct (row, col) pairs -> no duplicate edge."""
    row = torch.arange(n, dtype=torch.long)
    col = torch.arange(n, dtype=torch.long) + n
    return row, col


def boundary_duplicate(n: int, split: int):
    """``n`` edges, unique except a pair straddling ``split-1`` / ``split``."""
    row = torch.arange(n, dtype=torch.long)
    col = torch.arange(n, dtype=torch.long) + n
    row[split - 1] = row[split] = 5
    col[split - 1] = col[split] = 900
    return row, col


def small_duplicate(n: int):
    """``n`` edges with ``(5, 900)`` on positions 0..1 and unique elsewhere."""
    row = torch.arange(n, dtype=torch.long)
    col = torch.arange(n, dtype=torch.long) + n
    row[0] = row[1] = 5
    col[0] = col[1] = 900
    return row, col


def large_scattered_dup(n_edges: int, n_nodes: int, seed: int = 0,
                        k_dup: int = 8):
    """Big graph with scattered duplicated pairs; stays a multigraph."""
    torch.manual_seed(seed)
    src = torch.randint(0, n_nodes, (n_edges,), dtype=torch.long)
    dst = torch.randint(0, n_nodes, (n_edges,), dtype=torch.long)
    dup = torch.tensor([[1, 2]], dtype=torch.long).repeat(k_dup, 1)
    row = torch.cat([src, dup[:, 0]])
    col = torch.cat([dst, dup[:, 1]])
    perm = torch.randperm(row.numel())
    return row[perm], col[perm]


def large_unique(n: int, seed: int = 3):
    """Big graph whose pairs are all distinct -> guarantee ``False``."""
    torch.manual_seed(seed)
    row = torch.arange(n, dtype=torch.long)
    col = torch.arange(n, dtype=torch.long) + n
    perm = torch.randperm(n)
    return row[perm], col[perm]


def _combinations(pairs, k):
    # small itertools replacement to avoid pulling in an extra import dependency
    result = []
    _rec(pairs, k, 0, [], result)
    return result


def _rec(pairs, k, start, cur, out):
    if len(cur) == k:
        out.append(tuple(cur))
        return
    for i in range(start, len(pairs)):
        cur.append(pairs[i])
        _rec(pairs, k, i + 1, cur, out)
        cur.pop()


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("label", [c[0] for c in EDGE_CASES])
def test_has_duplicate_edge_classes(label, dtype):
    """24/24: 12 edge instances x int32/int64, matched against the golden."""
    row, col = next(c for c in EDGE_CASES if c[0] == label)[1:]
    nrow, ncol = _to_npu(row, col, dtype)
    expected = cpu_reference(nrow, ncol)
    assert ops_gnn.coo_has_duplicate(nrow, ncol) == expected


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n_nodes", [200, 1000])
def test_big_multigraph(dtype, n_nodes):
    """Large graph (500 + 5 repeated), still has duplicates after a shuffle."""
    row, col = big_multigraph_row_col(n_nodes, base_edges=500, extra_dups=5)
    nrow, ncol = _to_npu(row, col, dtype)
    assert ops_gnn.coo_has_duplicate(nrow, ncol) is True


@pytest.mark.parametrize("dtype", DTYPES)
def test_mixed_big_no_dup(dtype):
    """A 500-edge graph whose ids are unique pairs must answer False."""
    torch.manual_seed(7)
    n = 500
    src = torch.arange(n, dtype=torch.long)
    dst = torch.arange(n, dtype=torch.long) + 500
    nrow, ncol = _to_npu(src, dst, dtype)
    assert ops_gnn.coo_has_duplicate(nrow, ncol) is False


def test_small_edge_cases_exhaustive():
    """Exhaustive small graphs over 3 nodes: every 1..E edge multiset."""
    for n in (1, 2, 3):
        ids = list(range(n))
        pairs = [(i, j) for i in ids for j in ids]
        for e in (1, 2, 3, 4):
            if e > len(pairs):
                continue
            for combo in _combinations(pairs, e):
                row = torch.tensor([p[0] for p in combo], dtype=torch.long)
                col = torch.tensor([p[1] for p in combo], dtype=torch.long)
                nrow, ncol = _to_npu(row, col, torch.int64)
                expected = cpu_reference(nrow, ncol)
                got = ops_gnn.coo_has_duplicate(nrow, ncol)
                assert got == expected, f"mismatch on {combo}"


@pytest.mark.parametrize("dtype", DTYPES)
def test_ismultigraph_cumulative(dtype):
    """Official test_ismultigraph: step-wise, each case uses the cumulative set.

    Mirrors test_heterograph-misc.py::test_ismultigraph (empty graph with
    10 nodes -> add (0,0) -> add (1,2) -> add (0,0),(2,3)).  Every step asserts
    the current cumulative edge set, never an overwrite: (0,0) reappears at
    step 3 making the graph a multigraph.
    """
    row = torch.tensor([], dtype=torch.long)
    col = torch.tensor([], dtype=torch.long)
    # empty graph (add_nodes(10) only, no edges): False
    _assert_against_golden(row.clone(), col.clone(), dtype)
    # add edge (0,0): not a multigraph (single, self loop is not a duplicate)
    row = torch.cat([row, torch.tensor([0])])
    col = torch.cat([col, torch.tensor([0])])
    _assert_against_golden(row.clone(), col.clone(), dtype)
    # add edge (1,2): pairs (0,0),(1,2) all distinct: False
    row = torch.cat([row, torch.tensor([1])])
    col = torch.cat([col, torch.tensor([2])])
    _assert_against_golden(row.clone(), col.clone(), dtype)
    # add edges (0,0),(2,3): (0,0) appears twice -> True
    row = torch.cat([row, torch.tensor([0, 2])])
    col = torch.cat([col, torch.tensor([0, 3])])
    _assert_against_golden(row.clone(), col.clone(), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_is_multigraph_coo_has_duplicate(dtype):
    """PR #51 test_is_multigraph: {0,1,2}->{1,2,0} and (0,1)x2, plus self loops."""
    # {0,1,2} -> {1,2,0}: every source/destination pair is distinct -> False
    _assert_against_golden(torch.tensor([0, 1, 2]), torch.tensor([1, 2, 0]), dtype)
    # (0,1) appears twice (plus a distinct (1,0)) -> True
    _assert_against_golden(torch.tensor([0, 0, 1]), torch.tensor([1, 1, 0]), dtype)
    # a single self loop (1,1) is not a duplicate -> False
    _assert_against_golden(torch.tensor([1]), torch.tensor([1]), dtype)
    # an exact duplicate of a self loop (0,0)x2 IS a duplicate pair -> True
    _assert_against_golden(torch.tensor([0, 0]), torch.tensor([0, 0]), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_is_multigraph_coo_large(dtype):
    """PR #51 test_coo_large: 200 nodes, 500 random edges + first 5 copies."""
    n = 200
    np.random.seed(1)
    u = np.random.randint(0, n, 500)
    v = np.random.randint(0, n, 500)
    # append copies of the first 5 edges -> guaranteed duplicates -> True
    row = np.concatenate([u, u[:5]])
    col = np.concatenate([v, v[:5]])
    _assert_against_golden(torch.tensor(row), torch.tensor(col), dtype)
    # a permutation of the same multiset keeps the duplicates -> True
    idx = np.random.permutation(len(row))
    _assert_against_golden(torch.tensor(row[idx]), torch.tensor(col[idx]), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_is_multigraph_coo_boundary(dtype):
    """PR #51 test_coo_boundary: empty / single edge / self loops / duplicate loop."""
    # empty graph -> False
    empty = torch.tensor([], dtype=torch.long)
    _assert_against_golden(empty.clone(), empty.clone(), dtype)
    # single edge -> False
    _assert_against_golden(torch.tensor([0]), torch.tensor([1]), dtype)
    # self loops only {0,1}->{0,1}: distinct pairs, not duplicates -> False
    _assert_against_golden(torch.tensor([0, 1]), torch.tensor([0, 1]), dtype)
    # exact duplicate of a self loop (0,0)x2 IS a duplicate pair -> True
    _assert_against_golden(torch.tensor([0, 0]), torch.tensor([0, 0]), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_is_multigraph_coo_no_dup_large(dtype):
    """PR #51 test_coo_no_dup_large: 300 nodes, 2000 distinct pairs, then one dup."""
    n, m = 300, 2000
    rng = np.random.RandomState(8)
    seen = set()
    u, v = [], []
    # generate m distinct pairs (reject collisions) -> no duplicate -> False
    while len(u) < m:
        a = int(rng.randint(0, n))
        b = int(rng.randint(0, n))
        if (a, b) not in seen:
            seen.add((a, b))
            u.append(a)
            v.append(b)
    _assert_against_golden(torch.tensor(u), torch.tensor(v), dtype)
    # appending a copy of the first pair flips it -> True
    _assert_against_golden(torch.tensor(u + [u[0]]), torch.tensor(v + [v[0]]), dtype)


# ---------------------------------------------------------------------------
# L1 function / boundary / scale cases (BH-101..114)
# ---------------------------------------------------------------------------

# BH-101 duplicate (n=2) and BH-102 no duplicate (n=2)
@pytest.mark.parametrize("dtype", DTYPES)
def test_multiblock_n2(dtype):
    _assert_against_golden(torch.tensor([0, 0]), torch.tensor([1, 1]), dtype)
    _assert_against_golden(torch.tensor([0, 0]), torch.tensor([1, 2]), dtype)


# BH-107: Z=1, a single node carrying multiple self-loops and a singleton.
@pytest.mark.parametrize("dtype", DTYPES)
def test_multiblock_z1(dtype):
    _assert_against_golden(torch.tensor([0, 0, 0]), torch.tensor([0, 0, 0]), dtype)
    _assert_against_golden(torch.tensor([0]), torch.tensor([0]), dtype)


# BH-108: small Z (2..8) high collision -- dense bucket mixing dups and uniques.
@pytest.mark.parametrize("z", [2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("dtype", DTYPES)
def test_multiblock_small_z_collision(dtype, z):
    torch.manual_seed(100 + z)
    n = 40
    _assert_against_golden(torch.randint(0, z, (n,), dtype=torch.long),
                           torch.randint(0, z, (n,), dtype=torch.long), dtype)


# BH-106: Z not a multiple of 8 (align8 padding must not corrupt the result).
@pytest.mark.parametrize("maxid", [4, 1000000])
@pytest.mark.parametrize("dtype", DTYPES)
def test_multiblock_z_nonalign8(dtype, maxid):
    _assert_against_golden(torch.tensor([0, 1, 2, maxid], dtype=torch.long),
                           torch.tensor([maxid, 0, 1, 2], dtype=torch.long), dtype)
    _assert_against_golden(torch.tensor([0, 0], dtype=torch.long),
                           torch.tensor([maxid, maxid], dtype=torch.long), dtype)


# BH-109: ~1M scattered duplicate pairs -> multigraph.
@pytest.mark.parametrize("dtype", DTYPES)
def test_multiblock_large_scattered_dup(dtype):
    _assert_against_golden(*large_scattered_dup(1_000_000, 300_000, seed=11), dtype)


# BH-110: ~1M strictly unique pairs -> not a multigraph.
@pytest.mark.parametrize("dtype", DTYPES)
def test_multiblock_large_unique(dtype):
    _assert_against_golden(*large_unique(1_000_000), dtype)


# BH-105 (default path): n=1003 (not divisible by common B -> ragged tail) with
# a duplicate pair present; the default block count still returns the truth.
@pytest.mark.parametrize("dtype", DTYPES)
def test_multiblock_boundary_dup_default(dtype):
    _assert_against_golden(*boundary_duplicate(1003, split=123), dtype)
    _assert_against_golden(*unique_pairs(1003), dtype)


# BH-112: max node id = 4M-1, the last id that still takes the LSD path.
@pytest.mark.parametrize("dtype", DTYPES)
def test_upper_bound_lsd(dtype):
    _assert_against_golden(torch.tensor([0, 4194303]), torch.tensor([1, 0]), dtype)
    _assert_against_golden(torch.tensor([0, 4194303]),
                           torch.tensor([4194303, 4194303]), dtype)


# BH-113: max node id = 4M, the first id that takes the packed fallback.
@pytest.mark.parametrize("dtype", DTYPES)
def test_fallback_boundary(dtype):
    _assert_against_golden(torch.tensor([0, 4194304]), torch.tensor([1, 0]), dtype)
    _assert_against_golden(torch.tensor([0, 4194304]), torch.tensor([5, 5]), dtype)


# BH-114: ids far beyond 4M (2^40) must fall back to the packed path.
@pytest.mark.parametrize("dtype", DTYPES)
def test_fallback_remote_ids(dtype):
    far = 2 ** 40
    _assert_against_golden(torch.tensor([0, 1]), torch.tensor([far, far + 1]), dtype)
    _assert_against_golden(torch.tensor([3, 3]), torch.tensor([far, far]), dtype)


# BH-103: n == B, every block owns exactly one edge (chunk == 1).  B=1 is the
# single-block layout, B>1 spans distinct chunks.
@pytest.mark.parametrize("blocks", B_HOOKS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_multiblock_n_equals_b(blocks, dtype):
    _with_blocks(blocks, *unique_pairs(blocks), dtype)
    if blocks > 1:
        _with_blocks(blocks, *boundary_duplicate(blocks, split=1), dtype)


# BH-104: n < B, idle tail blocks produce zero-sized local histograms and their
# DMA-merge must be a no-op.  For B=1 the case collapses to empty/singleton.
@pytest.mark.parametrize("blocks", B_HOOKS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_multiblock_n_less_than_b(blocks, dtype):
    if blocks == 1:
        empty = torch.tensor([], dtype=torch.long)
        _with_blocks(blocks, empty, empty.clone(), dtype)
        _with_blocks(blocks, torch.tensor([7]), torch.tensor([9]), dtype)
    else:
        n = max(2, blocks // 4)
        _with_blocks(blocks, *unique_pairs(n), dtype)
        _with_blocks(blocks, *small_duplicate(n), dtype)


# BH-105 (explicit block scan): n=1003 with the duplicate pair placed exactly on
# the chunk boundary so the two copies land in different blocks (ragged tail +
# cross-block merge race).
@pytest.mark.parametrize("blocks", [8, 16, 32])
@pytest.mark.parametrize("dtype", DTYPES)
def test_multiblock_boundary_dup_hook(blocks, dtype):
    split = chunk_of(1003, blocks)
    _with_blocks(blocks, *boundary_duplicate(1003, split), dtype)
    _with_blocks(blocks, *unique_pairs(1003), dtype)


# BH-111: big-graph correctness on the default path plus an explicit block scan
# of scattered duplicates across multiple blocks on the same mid-size host.
@pytest.mark.parametrize("dtype", DTYPES)
def test_multiblock_large_scan(dtype):
    _assert_against_golden(*large_unique(300_000), dtype)
    _assert_against_golden(*large_scattered_dup(300_000, 100_000, seed=5), dtype)
    for blocks in (8, 16, 32):
        _with_blocks(blocks, *large_scattered_dup(200_000, 100_000, seed=7), dtype)


# BH-115: block windows that start at or past the key domain. With z=102 and
# B=40 the range is 3, so block 34 starts exactly at z and 35..39 past it;
# cnt must clamp to 0 instead of underflowing in uint64.
@pytest.mark.parametrize("dtype", DTYPES)
def test_multiblock_idle_window_past_domain(dtype):
    idx = torch.arange(1000, dtype=torch.long)
    row, col = idx % 102, idx // 102
    _with_blocks(40, row, col, dtype)
    row = row.clone()
    col = col.clone()
    row[0] = row[-1] = 7
    col[0] = col[-1] = 9
    _with_blocks(40, row, col, dtype)
    # z=1 pushes the last block window 39 ids past the domain.
    _with_blocks(40, torch.tensor([0, 0]), torch.tensor([0, 0]), dtype)


# Default-path variant: 1M edges pick B=40 while z=100, leaving idle tail
# blocks whose window start is past the domain.
@pytest.mark.parametrize("dtype", DTYPES)
def test_multiblock_default_blocks_past_domain(dtype):
    torch.manual_seed(11)
    row = torch.randint(0, 100, (1_000_000,), dtype=torch.long)
    col = torch.randint(0, 100, (1_000_000,), dtype=torch.long)
    _assert_against_golden(row, col, dtype)


# ---------------------------------------------------------------------------
# L2 host validation / rejection cases (BH-201..209)
# ---------------------------------------------------------------------------

# BH-201: an uninitialised/empty row tensor is rejected at the host.
# A Python-constructible `torch.Tensor()` is a defined 0-dim CPU tensor, so the
# device check fires ("must be an NPU tensor"); the analogous `defined` check
# guards C++ side callers.  Either way the invalid row is rejected with a clear
# RuntimeError, which is the contract under test.
def test_multiblock_row_undefined():
    with pytest.raises(RuntimeError, match="row must be an NPU tensor"):
        ops_gnn.coo_has_duplicate(torch.Tensor(),
                                  torch.zeros(2, dtype=torch.long).npu())


# BH-202 / BH-203: CPU tensors are rejected on both row and col.
def test_multiblock_row_cpu():
    with pytest.raises(RuntimeError, match="row must be an NPU tensor"):
        ops_gnn.coo_has_duplicate(torch.zeros(2, dtype=torch.long),
                                  torch.zeros(2, dtype=torch.long).npu())


def test_multiblock_col_cpu():
    with pytest.raises(RuntimeError, match="col must be an NPU tensor"):
        ops_gnn.coo_has_duplicate(torch.zeros(2, dtype=torch.long).npu(),
                                  torch.zeros(2, dtype=torch.long))


# BH-204: row and col on different NPU devices.
def test_multiblock_diff_device():
    if torch.npu.device_count() < 2:
        pytest.skip("requires two visible NPU devices")
    row = torch.zeros(2, dtype=torch.long).npu(0)
    col = torch.zeros(2, dtype=torch.long).npu(1)
    with pytest.raises(RuntimeError, match="same NPU"):
        ops_gnn.coo_has_duplicate(row, col)


# BH-205: row and col with different dtypes.
def test_multiblock_diff_dtype():
    with pytest.raises(RuntimeError, match="same dtype"):
        ops_gnn.coo_has_duplicate(torch.zeros(2, dtype=torch.int32).npu(),
                                  torch.zeros(2, dtype=torch.long).npu())


# BH-206: non 1-D inputs.
def test_multiblock_rank2():
    with pytest.raises(RuntimeError, match="1-D"):
        ops_gnn.coo_has_duplicate(torch.zeros(2, 2, dtype=torch.long).npu(),
                                  torch.zeros(2, 2, dtype=torch.long).npu())


# BH-207: unequal lengths.
def test_multiblock_length_mismatch():
    with pytest.raises(RuntimeError, match="equal length"):
        ops_gnn.coo_has_duplicate(torch.zeros(2, dtype=torch.long).npu(),
                                  torch.zeros(3, dtype=torch.long).npu())


# BH-208: unsupported dtype (float32).
def test_multiblock_float32():
    with pytest.raises(RuntimeError, match="int32 or int64 only"):
        ops_gnn.coo_has_duplicate(torch.zeros(2, dtype=torch.float32).npu(),
                                  torch.zeros(2, dtype=torch.float32).npu())


# ---------------------------------------------------------------------------
# H9 / K12: LSD-vs-fallback route threshold AND both detect outcomes at the
# LSD upper bound.  Black-box BH-112 only exercised the duplicate-present side
# at max id = 4M-1; here we also assert the no-duplicate (False) outcome.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", DTYPES)
def test_wb_route_lsd_upper_no_dup(dtype):
    # No duplicate at the LSD id upper bound -> must return False.
    _assert_against_golden(torch.tensor([0, 1], dtype=torch.long),
                           torch.tensor([KMAX - 1, KMAX - 2], dtype=torch.long), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_wb_route_lsd_upper_dup(dtype):
    # Same id = 4M-1 with a duplicate -> True via the LSD adjacent-detect.
    _assert_against_golden(torch.tensor([7, 7], dtype=torch.long),
                           torch.tensor([KMAX - 1, KMAX - 1], dtype=torch.long), dtype)


# ---------------------------------------------------------------------------
# K4: multi sub-range count boundary.  cnt == kBucketSub -> exactly 1 count
# sub-pass on the owning block; cnt == kBucketSub + 1 -> exactly 2.  We probe
# with a column domain around KRADIX (a ~40K window > kBucketSub) and check
# both detect outcomes; the choice is a test-side Z, not a kernel constant.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", DTYPES)
def test_wb_radix_one_pass_boundary(dtype):
    # max id = KRADIX - 1 -> Z == KRADIX == 40000, entirely within one block's
    # sub-window range below the >1-sub-pass case (see comment above).
    _assert_against_golden(torch.tensor([0, 1, 2], dtype=torch.long),
                           torch.tensor([0, KRADIX - 1, 5], dtype=torch.long), dtype)
    _assert_against_golden(torch.tensor([9, 9], dtype=torch.long),
                           torch.tensor([KRADIX - 1, KRADIX - 1], dtype=torch.long), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_wb_radix_two_pass_boundary(dtype):
    # max id = KRADIX -> Z == KRADIX + 1, forces a second count sub-pass.
    _assert_against_golden(torch.tensor([0, 3, 5], dtype=torch.long),
                           torch.tensor([KRADIX, 1, 2], dtype=torch.long), dtype)
    _assert_against_golden(torch.tensor([4, 4], dtype=torch.long),
                           torch.tensor([KRADIX, KRADIX], dtype=torch.long), dtype)


# ---------------------------------------------------------------------------
# K3/K4/K5/K7/K8/K9/K10/K11: multi sub-range, multi-block, cross-block duplicate
# with a column domain spanning several sub-windows.  Every block carries slice
# data, walks repeated count sub-passes, does DMA per-window count stores.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", DTYPES)
def test_wb_multipass_multiblock_boundary_dup(dtype):
    n = 64
    b = 8
    # cols: window0 (0..15) and window2 (83016..83063) span several
    # bucket windows (83064 > kBucketSub), each with 2 count sub-passes.
    row, col = _unique_base(n, 0)
    col = col.clone()
    col[16:] = col[16:] + 83000
    split = chunk_of(n, b)  # 8: block0 = [0..7], block1 = [8..15]
    # duplicate (5, 60000) in window1, straddling the block0/block1 boundary.
    _inject_duplicate_at(row, col, split - 1, split, (5, 60000))
    _with_blocks(b, row, col, dtype)
    # same Z, no duplicate -> False through the same multi-window path.
    _assert_against_golden(*_unique_base(64, 83000), dtype)


# ---------------------------------------------------------------------------
# K9: a column domain (z = 1001) that is neither aligned to 8 nor a multiple
# of 512.  The DMA stores use the exact byte length (DataCopyPad, no 32B
# rounding) so a block never overruns into its neighbour's compact per-key
# slot; the assertion verifies detection of the duplicate that the body below
# injects into the highest real bucket.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", DTYPES)
def test_wb_merge_tail_partial_chunk(dtype):
    n = 100
    b = 8
    row0, col0 = _unique_base(n, 0)
    col0 = torch.arange(n, dtype=torch.long) * 10  # 0,10,...,990 (< 1001)
    # duplicate in the highest real bucket (col = 1000, row = 5), straddling
    # the block0/block1 boundary; z = 1001 (not 8-aligned, not % 512 == 0).
    split = chunk_of(n, b)
    row, col = row0.clone(), col0.clone()
    _inject_duplicate_at(row, col, split - 1, split, (5, 1000))
    _with_blocks(b, row, col, dtype)      # duplicate -> True
    _assert_against_golden(row0, col0, dtype)  # no duplicate -> False


# ---------------------------------------------------------------------------
# H15: default block-count selection ceil/clamp boundary around 4096 edges
# per block.  n <= 4096 selects 1 block; n == 4097 selects 2.  A duplicate
# near the block-1 start must be detected on the default path either way.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [4095, 4096, 4097])
def test_wb_default_blocks_boundary(n):
    row, col = _unique_base(n, 0)
    mid = n // 2
    _inject_duplicate_at(row, col, mid - 1, mid, (5, 5))
    _assert_against_golden(row, col, torch.int64)


# ---------------------------------------------------------------------------
# H13/H14: internal B env hook.  A valid integer in
# [1, kMaxAivBlocksPerSyncAllWave=40] overrides the default block count;
# invalid values/strings (non-integer, <=0, or > the single-wave SyncAll AIV
# budget) fall through to the n-driven default.  The adapter advertises an
# upper bound of 40 because on dav-2201 the hardware cross-block barrier
# SyncAll<true>() can only co-schedule up to 40 AIV blocks in one launch wave:
# requesting more (e.g. 64) deadlocks and hangs the kernel (former operator
# defect OPD-1).  A dedicated subprocess with a hard timeout pins that the
# kernel *exits* at the allowed upper edge B == 40.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", DTYPES)
def test_wb_env_valid_small(dtype):
    # B=1 is a valid positive override -> still correct (single-block layout).
    _with_blocks(1, torch.tensor([0, 0], dtype=torch.long),
                 torch.tensor([1, 1], dtype=torch.long), dtype)
    _with_blocks(1, torch.tensor([0, 1], dtype=torch.long),
                 torch.tensor([1, 2], dtype=torch.long), dtype)


def test_wb_env_valid_upper_pin():
    # B == 40 is the valid upper edge on dav-2201 (single-wave SyncAll AIV
    # budget).  Blocking values beyond 40 (e.g. the former 64) are rejected at
    # the host and never reach the kernel, so the call must complete: returncode
    # 0 AND the duplicate is actually detected (RESULT:True).
    rc, out = _run_env_blocks(40)
    assert rc == 0, (
        "env-hook B=40 call did not complete within the subprocess guard "
        "(returncode %d; must exit on the valid upper edge, see "
        "4-修复记录.md, OPD-1)" % rc
    )
    assert "RESULT:True" in out, (
        "env-hook B=40 call returned rc=0 but did not detect the injected "
        "duplicate (see 4-修复记录.md, OPD-1); stdout=%r" % out
    )


@pytest.mark.parametrize("bad", ["0", "41", "65", "-3", "abc", "1.5", ""])
@pytest.mark.parametrize("dtype", DTYPES)
def test_wb_env_invalid_falls_back(bad, dtype):
    os.environ[BLOCKS_ENV] = bad
    try:
        _assert_against_golden(torch.tensor([0, 0], dtype=torch.long),
                               torch.tensor([3, 3], dtype=torch.long), dtype)
        _assert_against_golden(torch.tensor([0, 1], dtype=torch.long),
                               torch.tensor([3, 4], dtype=torch.long), dtype)
    finally:
        os.environ.pop(BLOCKS_ENV, None)


# ---------------------------------------------------------------------------
# K3/K4/K7: idle tail blocks (n < B) with a multi-window Z.  12 of 16 blocks
# hold empty slices yet must still DMA-store all-zero counts for every count
# sub-window; the per-key regions stay uncorrupted and the duplicate is
# detected.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", DTYPES)
def test_wb_idle_tail_multipass(dtype):
    b = 16
    # z = 50001, a multi-window column domain; only the first 4 blocks own a slice.
    row = torch.tensor([1, 2, 2, 3], dtype=torch.long)
    col = torch.tensor([50000, 0, 0, 1], dtype=torch.long)
    _with_blocks(b, row, col, dtype)  # duplicate (2, 0) -> True
    _with_blocks(b, torch.tensor([1, 2, 3, 4], dtype=torch.long),
                 torch.tensor([50000, 0, 50001, 1], dtype=torch.long), dtype)  # False


# ---------------------------------------------------------------------------
# H11: packed-fallback key-overflow guard.  When ids exceed the 4M budget the
# host packs (row, col) into one int64 key; a row value too large for
# INT64_MAX / (colMax + 1) must be rejected, not silently wrapped.
# ---------------------------------------------------------------------------

def test_wb_packed_key_overflow():
    huge = 1 << 62  # > INT64_MAX / 2 == maxKeyBase for colMax == 1
    with pytest.raises(RuntimeError, match="packed key overflows"):
        ops_gnn.coo_has_duplicate(torch.tensor([huge, 0], dtype=torch.long).npu(),
                                  torch.tensor([1, 1], dtype=torch.long).npu())


def test_wb_packed_key_overflow_off_by_one():
    int64_max = (1 << 63) - 1
    # colMax = 2 => base = 3; (int64_max // 3) * 3 + 2 == 2**63 (overflows int64)
    overflow_row = int64_max // 3
    with pytest.raises(RuntimeError, match="packed key overflows"):
        ops_gnn.coo_has_duplicate(torch.tensor([overflow_row, 0], dtype=torch.long).npu(),
                                  torch.tensor([2, 0], dtype=torch.long).npu())
    safe_row = (int64_max - 2) // 3
    assert ops_gnn.coo_has_duplicate(torch.tensor([safe_row, 0], dtype=torch.long).npu(),
                                     torch.tensor([2, 0], dtype=torch.long).npu()) is False


def test_wb_packed_col_int64_max():
    int64_max = (1 << 63) - 1
    with pytest.raises(RuntimeError, match="out of int64 range"):
        ops_gnn.coo_has_duplicate(torch.tensor([0, 0], dtype=torch.long).npu(),
                                  torch.tensor([int64_max, 0], dtype=torch.long).npu())


def test_rejects_mixed_negative_ids():
    # Mixed negative & non-negative ids previously bypassed rowMax/colMax >= 0 check
    with pytest.raises(RuntimeError, match="non-negative"):
        ops_gnn.coo_has_duplicate(torch.tensor([-1, -1, 0], dtype=torch.long).npu(),
                                  torch.tensor([-1, -1, 0], dtype=torch.long).npu())
    with pytest.raises(RuntimeError, match="non-negative"):
        ops_gnn.coo_has_duplicate(torch.tensor([4194304, 4194303], dtype=torch.long).npu(),
                                  torch.tensor([-1, 5], dtype=torch.long).npu())


@pytest.mark.parametrize("row_id, col_id", [(-1, 0), (0, -1)])
def test_rejects_single_edge_with_negative_id(row_id, col_id):
    row = torch.tensor([row_id], dtype=torch.long).npu()
    col = torch.tensor([col_id], dtype=torch.long).npu()
    with pytest.raises(RuntimeError, match="non-negative"):
        ops_gnn.coo_has_duplicate(row, col)

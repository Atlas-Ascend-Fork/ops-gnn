# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""GatherMM / GatherMMScatter tests for arch22 (dav-2201).

L1 (golden semantics) and L3 (edge matrix): Null indices, unaligned K/N,
duplicate indices, empty shapes, special values, non-contiguous input, out
reuse, and input validation.
"""

import os
import runpy
from pathlib import Path

import pytest
import torch

# Fixed global RNG so the index tensors (built with torch.randint) are stable
# across runs; the single-row multi-K regression below depends on exact indices.
torch.manual_seed(20261125)

_GOLDEN = runpy.run_path(Path(__file__).with_name("golden.py"))
gather_mm_reference = _GOLDEN["gather_mm_reference"]
scatter_k1_reference = _GOLDEN["gather_mm_scatter_k1_reference"]
scatter_k2_reference = _GOLDEN["gather_mm_scatter_k2_reference"]

RTOL = 2 ** -10   # 9.77e-4
ATOL = 2 ** -16   # 1.53e-5


def _device() -> torch.device:
    return torch.device(f"npu:{int(os.environ.get('NPU_DEVICE_ID', '0'))}")


@pytest.fixture(autouse=True)
def _drain_device():
    """Keep tests isolated: a previous case's async kernels must finish before the
    next case reuses device memory (otherwise rare cross-test races show up)."""
    yield
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.synchronize()


@pytest.fixture(scope="module")
def ops():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    torch.npu.set_device(_device())
    from ops_gnn import gather_mm, gather_mm_scatter
    return gather_mm, gather_mm_scatter


def _randn(shape, seed, dtype=torch.float32):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator, dtype=dtype)


def _assert_close(got, expected):
    assert got.shape == expected.shape
    assert got.dtype == expected.dtype
    torch.testing.assert_close(got.detach().cpu(), expected, rtol=RTOL,
                               atol=ATOL, equal_nan=True)


# ---------------------------------------------------------------------------
# GatherMM
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("m,k,n,b_slices", [
    (4, 8, 6, 3),
    (16, 8, 8, 8),
    (1, 1, 1, 1),
    (8, 5, 7, 3),      # unaligned k/n (not 16/8 aligned)
    (1024, 8, 8, 256),  # many groups -> multi-core cube path
])
def test_gather_mm_basic(ops, idtype, m, k, n, b_slices):
    gather_mm, _ = ops
    dev = _device()
    a = _randn((m, k), 1).to(dev)
    b = _randn((b_slices, k, n), 2).to(dev)
    idx_a = torch.randint(0, m, (m,), dtype=idtype).to(dev)
    idx_b = torch.randint(0, b_slices, (m,), dtype=idtype).to(dev)

    expected = gather_mm_reference(a, b, idx_a, idx_b)
    got = gather_mm(a, b, idx_a, idx_b)
    _assert_close(got, expected)


@pytest.mark.parametrize("null_a,null_b", [
    (True, False),
    (False, True),
    (True, True),
])
def test_gather_mm_null_indices(ops, null_a, null_b):
    gather_mm, _ = ops
    dev = _device()
    m, k, n = 6, 8, 5
    b_slices = m  # a null idx_b degenerates to arange(m), so B needs at least m rows
    a = _randn((m, k), 3).to(dev)
    b = _randn((b_slices, k, n), 4).to(dev)
    idx_a = None if null_a else torch.randint(0, m, (m,), dtype=torch.int64).to(dev)
    idx_b = None if null_b else torch.randint(0, b_slices, (m,), dtype=torch.int64).to(dev)

    _assert_close(gather_mm(a, b, idx_a, idx_b),
                  gather_mm_reference(a, b, idx_a, idx_b))


def test_gather_mm_duplicate_indices(ops):
    gather_mm, _ = ops
    dev = _device()
    m, k, n, b_slices = 8, 8, 8, 3
    a = _randn((m, k), 5).to(dev)
    b = _randn((b_slices, k, n), 6).to(dev)
    idx_a = torch.tensor([2, 0, 1, 2, 0, 1, 2, 0], dtype=torch.int64, device=dev)
    idx_b = torch.tensor([0, 0, 1, 1, 2, 2, 0, 1], dtype=torch.int64, device=dev)
    _assert_close(gather_mm(a, b, idx_a, idx_b),
                  gather_mm_reference(a, b, idx_a, idx_b))


@pytest.mark.parametrize("m,k,n,b_slices", [
    (0, 8, 6, 3),   # m == 0 -> [0, n]
    (4, 0, 6, 4),   # k == 0 -> zeros [m, n]
    (4, 8, 0, 4),   # n == 0 -> [m, 0]
])
def test_gather_mm_empty(ops, m, k, n, b_slices):
    gather_mm, _ = ops
    dev = _device()
    # Build on CPU and copy: this host lacks the 910b aclnn op package, so
    # on-device RNG/fill kernels are unavailable (copies are fine).
    a = torch.zeros((m, k)).to(dev)
    b = torch.zeros((b_slices, k, n)).to(dev)
    _assert_close(gather_mm(a, b), gather_mm_reference(a, b))


def test_gather_mm_special_values(ops):
    gather_mm, _ = ops
    dev = _device()
    m, k, n, b_slices = 4, 8, 6, 3
    a = _randn((m, k), 7)
    b = _randn((b_slices, k, n), 8)
    a[0, 0] = float("nan")
    a[1, 1] = float("inf")
    a[2, 2] = -float("inf")
    b[0, 0, 0] = float("nan")
    b[1, 1, 1] = float("inf")
    a = a.to(dev)
    b = b.to(dev)
    idx_a = torch.tensor([0, 1, 2, 0], dtype=torch.int64, device=dev)
    idx_b = torch.tensor([0, 1, 2, 1], dtype=torch.int64, device=dev)
    _assert_close(gather_mm(a, b, idx_a, idx_b),
                  gather_mm_reference(a, b, idx_a, idx_b))


def _strided_copy_supported() -> bool:
    """Whether this host can materialise a non-contiguous NPU tensor."""
    try:
        probe = torch.empty((2, 2), device=_device()).t()
        probe.contiguous()
        return True
    except Exception:
        return False


def test_gather_mm_non_contiguous(ops):
    gather_mm, _ = ops
    dev = _device()
    if not _strided_copy_supported():
        pytest.skip("host lacks the aclnn op package needed for strided NPU copies")
    m, k, n, b_slices = 5, 8, 6, 4
    a = _randn((k, m), 9).to(dev).t()
    b = _randn((b_slices, n, k), 10).to(dev).permute(0, 2, 1)
    assert not a.is_contiguous()
    assert not b.is_contiguous()
    idx_a = torch.tensor([0, 4, 1, 3, 2], dtype=torch.int64, device=dev)
    idx_b = torch.tensor([3, 0, 2, 1, 3], dtype=torch.int64, device=dev)
    _assert_close(gather_mm(a, b, idx_a, idx_b),
                  gather_mm_reference(a, b, idx_a, idx_b))


def test_gather_mm_out_reuse(ops):
    gather_mm, _ = ops
    dev = _device()
    m, k, n, b_slices = 4, 8, 6, 3
    a = _randn((m, k), 11).to(dev)
    b = _randn((b_slices, k, n), 12).to(dev)
    idx_b = torch.tensor([1, 2, 0, 1], dtype=torch.int64, device=dev)
    out = torch.full((m, n), 7.0).to(dev)

    got = gather_mm(a, b, None, idx_b, out)
    assert got.data_ptr() == out.data_ptr()
    _assert_close(got, gather_mm_reference(a, b, None, idx_b))


# ---------------------------------------------------------------------------
# GatherMMScatter, B 3-D (Kernel 1, atomic accumulate)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
def test_scatter_k1_basic(ops, idtype):
    _, gather_mm_scatter = ops
    dev = _device()
    m, k, n, b_slices = 8, 8, 8, 4
    a = _randn((m, k), 13).to(dev)
    b = _randn((b_slices, k, n), 14).to(dev)
    idx_a = torch.randint(0, m, (m,), dtype=idtype).to(dev)
    idx_b = torch.randint(0, b_slices, (m,), dtype=idtype).to(dev)
    idx_c = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=idtype, device=dev)

    _assert_close(gather_mm_scatter(a, b, idx_a, idx_b, idx_c),
                  scatter_k1_reference(a, b, idx_a, idx_b, idx_c))


def test_scatter_k1_collisions(ops):
    _, gather_mm_scatter = ops
    dev = _device()
    m, k, n, b_slices = 8, 8, 8, 4
    a = _randn((m, k), 15).to(dev)
    b = _randn((b_slices, k, n), 16).to(dev)
    idx_a = torch.tensor([2, 0, 1, 2, 3, 1, 0, 3], dtype=torch.int64, device=dev)
    idx_b = torch.tensor([1, 2, 0, 1, 3, 0, 2, 2], dtype=torch.int64, device=dev)
    idx_c = torch.tensor([0, 0, 1, 1, 0, 1, 2, 2], dtype=torch.int64, device=dev)

    _assert_close(gather_mm_scatter(a, b, idx_a, idx_b, idx_c),
                  scatter_k1_reference(a, b, idx_a, idx_b, idx_c))


def test_scatter_k1_null_idx_c(ops):
    """idx_c=None degrades to row-wise writes (GatherMM semantics)."""
    _, gather_mm_scatter = ops
    dev = _device()
    m, k, n = 5, 8, 8
    a = _randn((m, k), 17).to(dev)
    b = _randn((m, k, n), 18).to(dev)
    idx_b = torch.tensor([4, 3, 2, 1, 0], dtype=torch.int64, device=dev)

    _assert_close(gather_mm_scatter(a, b, None, idx_b, None),
                  scatter_k1_reference(a, b, None, idx_b, None))


def test_scatter_k1_out_is_zeroed(ops):
    _, gather_mm_scatter = ops
    dev = _device()
    m, k, n, b_slices = 4, 8, 8, 3
    a = _randn((m, k), 19).to(dev)
    b = _randn((b_slices, k, n), 20).to(dev)
    idx_b = torch.tensor([1, 2, 0, 1], dtype=torch.int64, device=dev)
    idx_c = torch.tensor([0, 1, 0, 1], dtype=torch.int64, device=dev)
    out = torch.full((2, n), 7.0).to(dev)

    got = gather_mm_scatter(a, b, None, idx_b, idx_c, out=out)
    assert got.data_ptr() == out.data_ptr()
    _assert_close(got, scatter_k1_reference(a, b, None, idx_b, idx_c, num_c=2))


def test_scatter_k1_extra_rows(ops):
    """num_c larger than max(idx_c) + 1 leaves trailing rows at zero."""
    _, gather_mm_scatter = ops
    dev = _device()
    m, k, n, b_slices = 4, 8, 8, 3
    a = _randn((m, k), 21).to(dev)
    b = _randn((b_slices, k, n), 22).to(dev)
    idx_b = torch.tensor([1, 2, 0, 1], dtype=torch.int64, device=dev)
    idx_c = torch.tensor([0, 1, 0, 1], dtype=torch.int64, device=dev)

    got = gather_mm_scatter(a, b, None, idx_b, idx_c, num_c=5)
    _assert_close(got, scatter_k1_reference(a, b, None, idx_b, idx_c, num_c=5))


def test_scatter_k1_single_k(ops):
    """K == 1 with >16 grouped rows must not lose the later K fractals."""
    _, gather_mm_scatter = ops
    dev = _device()
    m, k, n = 40, 1, 8
    a = _randn((m, k), 23).to(dev)
    b = _randn((1, k, n), 24).to(dev)
    idx_a = torch.randint(0, m, (m,), dtype=torch.int64).to(dev)
    idx_b = torch.zeros(m, dtype=torch.int64, device=dev)
    idx_c = torch.zeros(m, dtype=torch.int64, device=dev)

    _assert_close(gather_mm_scatter(a, b, idx_a, idx_b, idx_c),
                  scatter_k1_reference(a, b, idx_a, idx_b, idx_c))


# ---------------------------------------------------------------------------
# GatherMMScatter, B 2-D (Kernel 2, outer-product accumulate)
# ---------------------------------------------------------------------------

def test_scatter_k2_basic(ops):
    _, gather_mm_scatter = ops
    dev = _device()
    m, k, n, b_slices = 8, 8, 8, 4
    a = _randn((m, k), 23).to(dev)
    b = _randn((b_slices, n), 24).to(dev)
    idx_a = torch.tensor([2, 0, 1, 2, 3, 1, 0, 3], dtype=torch.int64, device=dev)
    idx_b = torch.tensor([1, 2, 0, 1, 3, 0, 2, 2], dtype=torch.int64, device=dev)
    idx_c = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.int64, device=dev)

    _assert_close(gather_mm_scatter(a, b, idx_a, idx_b, idx_c),
                  scatter_k2_reference(a, b, idx_a, idx_b, idx_c))


def test_scatter_k2_collisions(ops):
    _, gather_mm_scatter = ops
    dev = _device()
    m, k, n, b_slices = 8, 8, 8, 4
    a = _randn((m, k), 25).to(dev)
    b = _randn((b_slices, n), 26).to(dev)
    idx_b = torch.tensor([1, 2, 0, 1, 3, 0, 2, 2], dtype=torch.int64, device=dev)
    idx_c = torch.tensor([0, 0, 1, 1, 0, 1, 2, 2], dtype=torch.int64, device=dev)

    _assert_close(gather_mm_scatter(a, b, None, idx_b, idx_c),
                  scatter_k2_reference(a, b, None, idx_b, idx_c))


def test_scatter_k2_unaligned(ops):
    _, gather_mm_scatter = ops
    dev = _device()
    m, k, n, b_slices = 5, 5, 7, 3
    a = _randn((m, k), 27).to(dev)
    b = _randn((b_slices, n), 28).to(dev)
    idx_a = torch.tensor([2, 0, 1, 2, 1], dtype=torch.int64, device=dev)
    idx_b = torch.tensor([1, 2, 0, 1, 0], dtype=torch.int64, device=dev)
    idx_c = torch.tensor([0, 1, 2, 0, 1], dtype=torch.int64, device=dev)

    _assert_close(gather_mm_scatter(a, b, idx_a, idx_b, idx_c),
                  scatter_k2_reference(a, b, idx_a, idx_b, idx_c))


def test_scatter_k2_out(ops):
    _, gather_mm_scatter = ops
    dev = _device()
    m, k, n, b_slices = 4, 8, 6, 3
    a = _randn((m, k), 29).to(dev)
    b = _randn((b_slices, n), 30).to(dev)
    idx_b = torch.tensor([1, 2, 0, 1], dtype=torch.int64, device=dev)
    idx_c = torch.tensor([0, 1, 0, 1], dtype=torch.int64, device=dev)
    out = torch.full((2, k, n), 5.0).to(dev)

    got = gather_mm_scatter(a, b, None, idx_b, idx_c, out=out)
    assert got.data_ptr() == out.data_ptr()
    _assert_close(got, scatter_k2_reference(a, b, None, idx_b, idx_c, num_c=2))


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def test_rejects_fp16(ops):
    gather_mm, _ = ops
    dev = _device()
    a = _randn((4, 8), 31).half().to(dev)
    b = _randn((3, 8, 6), 32).half().to(dev)
    with pytest.raises(RuntimeError, match="float32"):
        gather_mm(a, b)


def test_rejects_cpu_input(ops):
    gather_mm, _ = ops
    with pytest.raises(RuntimeError, match="NPU"):
        gather_mm(_randn((4, 8), 33), _randn((3, 8, 6), 34))


def test_rejects_bad_idx_length(ops):
    gather_mm, _ = ops
    dev = _device()
    a = _randn((4, 8), 35).to(dev)
    b = _randn((3, 8, 6), 36).to(dev)
    idx_b = torch.zeros(3, dtype=torch.int64).to(dev)
    with pytest.raises(RuntimeError, match="len\\(idx_b\\)"):
        gather_mm(a, b, None, idx_b)


def test_rejects_idx_out_of_range(ops):
    gather_mm, _ = ops
    dev = _device()
    a = _randn((4, 8), 37).to(dev)
    b = _randn((3, 8, 6), 38).to(dev)
    idx_b = torch.tensor([0, 1, 3, 0], dtype=torch.int64, device=dev)
    with pytest.raises(RuntimeError, match="out of range"):
        gather_mm(a, b, None, idx_b)


def test_rejects_null_idx_b_with_short_b(ops):
    # A null idx_b is arange(m), so B needs at least m slices; otherwise the
    # kernel would read past the end of B.
    gather_mm, _ = ops
    dev = _device()
    m, k, n = 4, 8, 6
    a = _randn((m, k), 51).to(dev)
    b = _randn((m - 1, k, n), 52).to(dev)
    with pytest.raises(RuntimeError, match="idx_b is omitted"):
        gather_mm(a, b, None, None)


def test_rejects_bad_out_shape(ops):
    gather_mm, _ = ops
    dev = _device()
    a = _randn((4, 8), 39).to(dev)
    b = _randn((4, 8, 6), 40).to(dev)
    out = torch.empty((5, 6), device=dev)
    with pytest.raises(RuntimeError, match="out must have shape"):
        gather_mm(a, b, None, None, out)


def test_rejects_out_requires_grad(ops):
    gather_mm, _ = ops
    dev = _device()
    a = _randn((4, 8), 41).to(dev)
    b = _randn((4, 8, 6), 42).to(dev)
    out = torch.zeros((4, 6), requires_grad=True).to(dev)
    with pytest.raises(RuntimeError, match="require gradients"):
        gather_mm(a, b, None, None, out)


@pytest.mark.parametrize("m,k,n", [
    (20, 8, 13000),        # N fills the per-block row queues
    (1_000_000, 8, 8),     # M fills the row-permutation buffer
])
def test_rejects_writeback_ub_overflow(ops, m, k, n):
    # The write-back AIV must not silently return: the host validates the
    # combined UB footprint of the row queues and the permutation buffer.
    gather_mm, _ = ops
    dev = _device()
    a = torch.zeros((m, k), device=dev)
    b = torch.zeros((1, k, n), device=dev)
    idx = torch.zeros(m, dtype=torch.int64, device=dev)
    with pytest.raises(RuntimeError, match="bytes of UB"):
        gather_mm(a, b, idx, idx)


def test_rejects_scatter_bad_b_rank(ops):
    _, gather_mm_scatter = ops
    dev = _device()
    a = _randn((4, 8), 43).to(dev)
    b = _randn((3, 8, 6, 2), 44).to(dev)
    with pytest.raises(RuntimeError, match="must be 2-D"):
        gather_mm_scatter(a, b)


def test_rejects_null_idx_b_with_short_scatter_b(ops):
    # A null idx_b means arange(m), so b needs at least m slices; otherwise the
    # kernel reads past the end of b (same rule as the forward gather_mm).
    _, gather_mm_scatter = ops
    dev = _device()
    m, k, n = 4, 8, 6
    a = _randn((m, k), 60).to(dev)
    for b in (_randn((m - 1, k, n), 61), _randn((m - 1, n), 62)):
        with pytest.raises(RuntimeError, match="idx_b is omitted"):
            gather_mm_scatter(a, b.to(dev))


def test_rejects_null_idx_c_with_small_num_c(ops):
    # A null idx_c means arange(m), so every target row must exist; otherwise the
    # atomic stage writes past the end of the output.
    _, gather_mm_scatter = ops
    dev = _device()
    m, k, n = 4, 8, 6
    a = _randn((m, k), 63).to(dev)
    b = _randn((m, k, n), 64).to(dev)
    with pytest.raises(RuntimeError, match="idx_c is omitted"):
        gather_mm_scatter(a, b, num_c=2)
    out = torch.zeros((2, n), device=dev)
    with pytest.raises(RuntimeError, match="idx_c is omitted"):
        gather_mm_scatter(a, b, out=out)


def test_rejects_scatter_atomic_ub_overflow(ops):
    # The atomic stage returns silently when its UB tile does not fit, so the
    # host must reject the shape instead of returning zeros.
    _, gather_mm_scatter = ops
    dev = _device()
    m, k, n = 4, 8, 13000
    a = torch.zeros((m, k), device=dev)
    b = torch.zeros((m, k, n), device=dev)
    idx = torch.arange(m, dtype=torch.int64, device=dev)
    with pytest.raises(RuntimeError, match="bytes of UB"):
        gather_mm_scatter(a, b, idx, idx, idx, m)


def test_rejects_scatter_unaligned_n(ops):
    # The 3-D path accumulates with atomic writes, whose row start
    # (target * n floats) is only 32-byte aligned when n % 8 == 0.
    _, gather_mm_scatter = ops
    dev = _device()
    m, k, n = 4, 8, 7
    a = _randn((m, k), 25).to(dev)
    b = _randn((m, k, n), 26).to(dev)
    idx = torch.arange(m, dtype=torch.int64, device=dev)
    with pytest.raises(RuntimeError, match="n % 8 == 0"):
        gather_mm_scatter(a, b, idx, idx, idx, m)


def test_rejects_scatter_unaligned_out(ops):
    # A contiguous view with a non-zero storage offset is still contiguous but
    # its base address is not 32-byte aligned, so the atomic stage must reject it.
    _, gather_mm_scatter = ops
    dev = _device()
    m, k, n = 4, 8, 8
    a = _randn((m, k), 27).to(dev)
    b = _randn((m, k, n), 28).to(dev)
    idx = torch.arange(m, dtype=torch.int64, device=dev)
    storage = torch.empty(m * n + 1, device=dev)
    out = storage[1:].view(m, n)
    assert out.is_contiguous() and out.storage_offset() == 1
    with pytest.raises(RuntimeError, match="32-byte aligned"):
        gather_mm_scatter(a, b, idx, idx, idx, m, out=out)


@pytest.mark.parametrize("b_slices,seed", [(37, 1002), (64, 7)])
def test_gather_mm_single_row_groups_multi_k(ops, b_slices, seed):
    gather_mm, _ = ops
    dev = _device()
    m, k, n = 257, 64, 33
    a = _randn((m, k), 1)
    b = _randn((b_slices, k, n), 2)
    gen = torch.Generator().manual_seed(seed)
    idx_a = torch.randint(0, m, (m,), generator=gen)
    idx_b = torch.randint(0, b_slices, (m,), generator=gen)
    _assert_close(gather_mm(a.to(dev), b.to(dev), idx_a.to(dev), idx_b.to(dev)),
                  gather_mm_reference(a, b, idx_a, idx_b))

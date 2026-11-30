# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""GatherMM tests for arch22 (dav-2201).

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
def op():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    torch.npu.set_device(_device())
    from ops_gnn import gather_mm
    return gather_mm


def _randn(shape, seed, dtype=torch.float32):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator, dtype=dtype)


def _assert_close(got, expected):
    assert got.shape == expected.shape
    assert got.dtype == expected.dtype
    torch.testing.assert_close(got.detach().cpu(), expected, rtol=RTOL,
                               atol=ATOL, equal_nan=True)


@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("m,k,n,b_slices", [
    (4, 8, 6, 3),
    (16, 8, 8, 8),
    (1, 1, 1, 1),
    (8, 5, 7, 3),      # unaligned k/n (not 16/8 aligned)
    (1024, 8, 8, 256),  # many groups -> multi-core cube path
])
def test_gather_mm_basic(op, idtype, m, k, n, b_slices):
    dev = _device()
    a = _randn((m, k), 1).to(dev)
    b = _randn((b_slices, k, n), 2).to(dev)
    idx_a = torch.randint(0, m, (m,), dtype=idtype).to(dev)
    idx_b = torch.randint(0, b_slices, (m,), dtype=idtype).to(dev)

    expected = gather_mm_reference(a, b, idx_a, idx_b)
    got = op(a, b, idx_a, idx_b)
    _assert_close(got, expected)


@pytest.mark.parametrize("null_a,null_b", [
    (True, False),
    (False, True),
    (True, True),
])
def test_gather_mm_null_indices(op, null_a, null_b):
    dev = _device()
    m, k, n = 6, 8, 5
    b_slices = m  # a null idx_b degenerates to arange(m), so B needs at least m rows
    a = _randn((m, k), 3).to(dev)
    b = _randn((b_slices, k, n), 4).to(dev)
    idx_a = None if null_a else torch.randint(0, m, (m,), dtype=torch.int64).to(dev)
    idx_b = None if null_b else torch.randint(0, b_slices, (m,), dtype=torch.int64).to(dev)

    _assert_close(op(a, b, idx_a, idx_b),
                  gather_mm_reference(a, b, idx_a, idx_b))


def test_gather_mm_duplicate_indices(op):
    dev = _device()
    m, k, n, b_slices = 8, 8, 8, 3
    a = _randn((m, k), 5).to(dev)
    b = _randn((b_slices, k, n), 6).to(dev)
    idx_a = torch.tensor([2, 0, 1, 2, 0, 1, 2, 0], dtype=torch.int64, device=dev)
    idx_b = torch.tensor([0, 0, 1, 1, 2, 2, 0, 1], dtype=torch.int64, device=dev)
    _assert_close(op(a, b, idx_a, idx_b),
                  gather_mm_reference(a, b, idx_a, idx_b))


@pytest.mark.parametrize("m,k,n,b_slices", [
    (0, 8, 6, 3),   # m == 0 -> [0, n]
    (4, 0, 6, 4),   # k == 0 -> zeros [m, n]
    (4, 8, 0, 4),   # n == 0 -> [m, 0]
])
def test_gather_mm_empty(op, m, k, n, b_slices):
    dev = _device()
    # Build on CPU and copy: on-device fill kernels are not needed here.
    a = torch.zeros((m, k)).to(dev)
    b = torch.zeros((b_slices, k, n)).to(dev)
    _assert_close(op(a, b), gather_mm_reference(a, b))


def test_gather_mm_special_values(op):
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
    _assert_close(op(a, b, idx_a, idx_b),
                  gather_mm_reference(a, b, idx_a, idx_b))


def _strided_copy_supported() -> bool:
    """Whether this host can materialise a non-contiguous NPU tensor."""
    try:
        probe = torch.empty((2, 2), device=_device()).t()
        probe.contiguous()
        return True
    except Exception:
        return False


def test_gather_mm_non_contiguous(op):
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
    _assert_close(op(a, b, idx_a, idx_b),
                  gather_mm_reference(a, b, idx_a, idx_b))


def test_gather_mm_out_reuse(op):
    dev = _device()
    m, k, n, b_slices = 4, 8, 6, 3
    a = _randn((m, k), 11).to(dev)
    b = _randn((b_slices, k, n), 12).to(dev)
    idx_b = torch.tensor([1, 2, 0, 1], dtype=torch.int64, device=dev)
    out = torch.full((m, n), 7.0).to(dev)

    got = op(a, b, None, idx_b, out)
    assert got.data_ptr() == out.data_ptr()
    _assert_close(got, gather_mm_reference(a, b, None, idx_b))


def test_rejects_fp16(op):
    dev = _device()
    a = _randn((4, 8), 31).half().to(dev)
    b = _randn((3, 8, 6), 32).half().to(dev)
    with pytest.raises(RuntimeError, match="float32"):
        op(a, b)


def test_rejects_cpu_input(op):
    with pytest.raises(RuntimeError, match="NPU"):
        op(_randn((4, 8), 33), _randn((3, 8, 6), 34))


def test_rejects_bad_idx_length(op):
    dev = _device()
    a = _randn((4, 8), 35).to(dev)
    b = _randn((3, 8, 6), 36).to(dev)
    idx_b = torch.zeros(3, dtype=torch.int64).to(dev)
    with pytest.raises(RuntimeError, match="len\\(idx_b\\)"):
        op(a, b, None, idx_b)


def test_rejects_null_idx_b_with_short_b(op):
    # A null idx_b is arange(m), so B needs at least m slices; otherwise the
    # kernel would read past the end of B.
    dev = _device()
    m, k, n = 4, 8, 6
    a = _randn((m, k), 51).to(dev)
    b = _randn((m - 1, k, n), 52).to(dev)
    with pytest.raises(RuntimeError, match="idx_b is omitted"):
        op(a, b, None, None)


def test_rejects_idx_out_of_range(op):
    dev = _device()
    a = _randn((4, 8), 37).to(dev)
    b = _randn((3, 8, 6), 38).to(dev)
    idx_b = torch.tensor([0, 1, 3, 0], dtype=torch.int64, device=dev)
    with pytest.raises(RuntimeError, match="out of range"):
        op(a, b, None, idx_b)


def test_rejects_bad_out_shape(op):
    dev = _device()
    a = _randn((4, 8), 39).to(dev)
    b = _randn((4, 8, 6), 40).to(dev)
    out = torch.empty((5, 6), device=dev)
    with pytest.raises(RuntimeError, match="out must have shape"):
        op(a, b, None, None, out)


def test_rejects_out_requires_grad(op):
    dev = _device()
    a = _randn((4, 8), 41).to(dev)
    b = _randn((4, 8, 6), 42).to(dev)
    out = torch.zeros((4, 6), requires_grad=True).to(dev)
    with pytest.raises(RuntimeError, match="require gradients"):
        op(a, b, None, None, out)


@pytest.mark.parametrize("m,k,n", [
    (20, 8, 13000),        # N fills the per-block row queues
    (1_000_000, 8, 8),     # M fills the row-permutation buffer
])
def test_rejects_writeback_ub_overflow(op, m, k, n):
    # The write-back AIV must not silently return: the host validates the
    # combined UB footprint of the row queues and the permutation buffer.
    dev = _device()
    a = torch.zeros((m, k), device=dev)
    b = torch.zeros((1, k, n), device=dev)
    idx = torch.zeros(m, dtype=torch.int64, device=dev)
    with pytest.raises(RuntimeError, match="bytes of UB"):
        op(a, b, idx, idx)


@pytest.mark.parametrize("b_slices,seed", [(37, 1002), (64, 7)])
def test_gather_mm_single_row_groups_multi_k(op, b_slices, seed):
    dev = _device()
    m, k, n = 257, 64, 33
    a = _randn((m, k), 1)
    b = _randn((b_slices, k, n), 2)
    gen = torch.Generator().manual_seed(seed)
    idx_a = torch.randint(0, m, (m,), generator=gen)
    idx_b = torch.randint(0, b_slices, (m,), generator=gen)
    _assert_close(op(a.to(dev), b.to(dev), idx_a.to(dev), idx_b.to(dev)),
                  gather_mm_reference(a, b, idx_a, idx_b))

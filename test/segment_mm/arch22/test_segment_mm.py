# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""segment_mm tests for arch22 (dav-2201).

Covers the golden semantics and the edge matrix: zero-length blocks, unaligned
K/N, single-row blocks with several K fractals, both operand layouts, host and
device block lengths, non-contiguous input, ``out`` reuse and input validation.
"""

import os
import runpy
from pathlib import Path

import pytest
import torch

_GOLDEN = runpy.run_path(Path(__file__).with_name("golden.py"))
segment_mm_reference = _GOLDEN["segment_mm_reference"]

RTOL = 2 ** -13
ATOL = 2 ** -13


def _device() -> torch.device:
    return torch.device(f"npu:{int(os.environ.get('NPU_DEVICE_ID', '0'))}")


@pytest.fixture(autouse=True)
def _drain_device():
    yield
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.synchronize()


@pytest.fixture(scope="module")
def op():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    torch.npu.set_device(_device())
    from ops_gnn import segment_mm
    return segment_mm


def _randn(shape, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator, dtype=torch.float32)


def _assert_close(got, expected):
    assert got.shape == expected.shape
    assert got.dtype == expected.dtype
    torch.testing.assert_close(got.detach().cpu(), expected, rtol=RTOL, atol=ATOL,
                               equal_nan=True)


def _make_b(lengths, k, n, b_trans, seed):
    b = _randn((len(lengths), n, k) if b_trans else (len(lengths), k, n), seed)
    return b


@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("rows,k,n,lengths", [
    (6, 8, 6, [3, 0, 2, 1]),
    (16, 8, 8, [16]),
    (1, 1, 1, [1]),
    (18, 5, 7, [4, 0, 7, 7]),
    (37, 64, 33, [1, 1, 5, 0, 30]),
    (129, 17, 19, [0, 17, 64, 1, 47]),
])
@pytest.mark.parametrize("b_trans", [False, True])
def test_segment_mm_basic(op, idtype, rows, k, n, lengths, b_trans):
    dev = _device()
    a = _randn((rows, k), 1).to(dev)
    b = _make_b(lengths, k, n, b_trans, 2).to(dev)
    seglen = torch.tensor(lengths, dtype=idtype)

    _assert_close(op(a, b, seglen, b_trans), segment_mm_reference(a, b, seglen, b_trans))


@pytest.mark.parametrize("b_trans", [False, True])
def test_segment_mm_all_blocks_empty(op, b_trans):
    dev = _device()
    rows, k, n = 0, 8, 6
    lengths = [0, 0, 0]
    a = torch.empty((rows, k)).to(dev)
    b = _make_b(lengths, k, n, b_trans, 3).to(dev)
    seglen = torch.tensor(lengths, dtype=torch.int64)
    _assert_close(op(a, b, seglen, b_trans), segment_mm_reference(a, b, seglen, b_trans))


@pytest.mark.parametrize("b_trans", [False, True])
def test_segment_mm_single_row_blocks_multi_k(op, b_trans):
    """One-row blocks exercise the M == 1 Cube path with several K fractals."""
    dev = _device()
    rows, k, n = 8, 64, 17
    lengths = [1] * rows
    a = _randn((rows, k), 4).to(dev)
    b = _make_b(lengths, k, n, b_trans, 5).to(dev)
    seglen = torch.tensor(lengths, dtype=torch.int32)
    _assert_close(op(a, b, seglen, b_trans), segment_mm_reference(a, b, seglen, b_trans))


def test_segment_mm_seglen_on_device(op):
    dev = _device()
    rows, k, n = 40, 24, 12
    lengths = [7, 0, 16, 1, 16]
    a = _randn((rows, k), 6).to(dev)
    b = _make_b(lengths, k, n, False, 7).to(dev)
    seglen = torch.tensor(lengths, dtype=torch.int64).to(dev)

    _assert_close(op(a, b, seglen), segment_mm_reference(a, b, seglen))


def test_segment_mm_out_reuse(op):
    dev = _device()
    rows, k, n = 12, 8, 6
    lengths = [4, 0, 8]
    a = _randn((rows, k), 8).to(dev)
    b = _make_b(lengths, k, n, False, 9).to(dev)
    seglen = torch.tensor(lengths, dtype=torch.int64)
    out = torch.full((rows, n), 7.0).to(dev)

    got = op(a, b, seglen, False, out)
    assert got.data_ptr() == out.data_ptr()
    _assert_close(got, segment_mm_reference(a, b, seglen))


def _strided_copy_supported() -> bool:
    try:
        probe = torch.empty((2, 2), device=_device()).t()
        probe.contiguous()
        return True
    except Exception:
        return False


@pytest.mark.parametrize("b_trans", [False, True])
def test_segment_mm_non_contiguous(op, b_trans):
    dev = _device()
    if not _strided_copy_supported():
        pytest.skip("host lacks the aclnn op package needed for strided NPU copies")
    rows, k, n = 21, 16, 9
    lengths = [5, 0, 16, 0]
    a = _randn((k, rows), 10).to(dev).t()
    # Build the transposed view so the operand is non-contiguous in both layouts.
    b = _randn((len(lengths), k, n) if b_trans else (len(lengths), n, k), 11).to(dev)
    b = b.permute(0, 2, 1)
    assert not a.is_contiguous()
    assert not b.is_contiguous()
    seglen = torch.tensor(lengths, dtype=torch.int64)
    _assert_close(op(a, b, seglen, b_trans), segment_mm_reference(a, b, seglen, b_trans))


def test_segment_mm_special_values(op):
    dev = _device()
    rows, k, n = 6, 8, 6
    lengths = [3, 0, 3]
    a = _randn((rows, k), 12)
    b = _randn((len(lengths), k, n), 13)
    a[0, 0] = float("nan")
    a[3, 1] = float("inf")
    b[0, 0, 0] = float("nan")
    b[2, 1, 1] = -float("inf")
    seglen = torch.tensor(lengths, dtype=torch.int64)
    _assert_close(op(a.to(dev), b.to(dev), seglen, False),
                  segment_mm_reference(a, b, seglen))


@pytest.mark.parametrize("rows,k,n,lengths", [
    (0, 8, 6, []),        # no block at all
    (0, 8, 6, [0, 0]),
    (4, 0, 6, [2, 2]),    # K == 0 -> all-zero result
    (4, 8, 0, [2, 2]),    # N == 0 -> empty result
])
def test_segment_mm_empty(op, rows, k, n, lengths):
    dev = _device()
    a = torch.zeros((rows, k)).to(dev)
    b = torch.zeros((len(lengths), k, n)).to(dev)
    seglen = torch.tensor(lengths, dtype=torch.int64)
    _assert_close(op(a, b, seglen), segment_mm_reference(a, b, seglen))


def test_segment_mm_large(op):
    """Many M blocks, N tiling and K tiling at once."""
    dev = _device()
    k, n, blocks = 200, 200, 64
    generator = torch.Generator().manual_seed(14)
    lengths = torch.randint(0, 129, (blocks,), generator=generator).tolist()
    lengths[0] = 1  # single-row block with a multi-fractal K direction
    rows = sum(lengths)
    a = _randn((rows, k), 15).to(dev)
    b = _randn((len(lengths), k, n), 16).to(dev)
    seglen = torch.tensor(lengths, dtype=torch.int32)
    _assert_close(op(a, b, seglen), segment_mm_reference(a, b, seglen))


def test_rejects_fp16(op):
    dev = _device()
    a = _randn((4, 8), 20).half().to(dev)
    b = _randn((2, 8, 6), 21).half().to(dev)
    with pytest.raises(RuntimeError, match="float32"):
        op(a, b, torch.tensor([2, 2], dtype=torch.int64))


def test_rejects_cpu_input(op):
    with pytest.raises(RuntimeError, match="NPU"):
        op(_randn((4, 8), 22), _randn((2, 8, 6), 23),
           torch.tensor([2, 2], dtype=torch.int64))


def test_rejects_bad_seglen_dtype(op):
    dev = _device()
    a = _randn((4, 8), 24).to(dev)
    b = _randn((2, 8, 6), 25).to(dev)
    with pytest.raises(RuntimeError, match="int32 or int64"):
        op(a, b, torch.tensor([2.0, 2.0], dtype=torch.float32))


def test_rejects_bad_seglen_length(op):
    dev = _device()
    a = _randn((4, 8), 26).to(dev)
    b = _randn((3, 8, 6), 27).to(dev)
    with pytest.raises(RuntimeError, match="len\\(seglen_a\\)"):
        op(a, b, torch.tensor([2, 2], dtype=torch.int64))


def test_rejects_seglen_sum(op):
    dev = _device()
    a = _randn((4, 8), 28).to(dev)
    b = _randn((2, 8, 6), 29).to(dev)
    with pytest.raises(RuntimeError, match="sum\\(seglen_a\\)"):
        op(a, b, torch.tensor([2, 1], dtype=torch.int64))


def test_rejects_negative_seglen(op):
    dev = _device()
    a = _randn((4, 8), 30).to(dev)
    b = _randn((2, 8, 6), 31).to(dev)
    with pytest.raises(RuntimeError, match="non-negative"):
        op(a, b, torch.tensor([2, -2], dtype=torch.int64))


def test_rejects_bad_b_trans_shape(op):
    dev = _device()
    a = _randn((4, 8), 32).to(dev)
    b = _randn((2, 6, 8), 33).to(dev)
    with pytest.raises(RuntimeError, match="a.size\\(1\\)"):
        op(a, b, torch.tensor([2, 2], dtype=torch.int64), False)


def test_rejects_bad_out_shape(op):
    dev = _device()
    a = _randn((4, 8), 34).to(dev)
    b = _randn((2, 8, 6), 35).to(dev)
    out = torch.empty((5, 6), device=dev)
    with pytest.raises(RuntimeError, match="out must have shape"):
        op(a, b, torch.tensor([2, 2], dtype=torch.int64), False, out)


def test_rejects_out_requires_grad(op):
    dev = _device()
    a = _randn((4, 8), 36).to(dev)
    b = _randn((2, 8, 6), 37).to(dev)
    out = torch.zeros((4, 6), requires_grad=True).to(dev)
    with pytest.raises(RuntimeError, match="require gradients"):
        op(a, b, torch.tensor([2, 2], dtype=torch.int64), False, out)


def test_rejects_out_alias(op):
    """``out`` that shares storage with an input must be rejected."""
    dev = _device()
    rows, k = 4, 8
    a = _randn((rows, k), 38).to(dev)
    b = _randn((2, k, k), 39).to(dev)  # n == k, so a itself is a valid out shape
    with pytest.raises(RuntimeError, match="must not alias"):
        op(a, b, torch.tensor([2, 2], dtype=torch.int64), False, a)


def test_rejects_requires_grad_input(op):
    dev = _device()
    a = _randn((4, 8), 40).to(dev).requires_grad_(True)
    b = _randn((2, 8, 6), 41).to(dev)
    with pytest.raises(RuntimeError, match="autograd"):
        op(a, b, torch.tensor([2, 2], dtype=torch.int64))


def test_rejects_seglen_sum_with_empty_k(op):
    """A degenerate shape must not bypass the segment-length validation."""
    dev = _device()
    a = torch.zeros((4, 0)).to(dev)
    b = torch.zeros((2, 0, 6)).to(dev)
    with pytest.raises(RuntimeError, match="sum\\(seglen_a\\)"):
        op(a, b, torch.tensor([2, 1], dtype=torch.int64))


def test_rejects_negative_seglen_with_empty_n(op):
    dev = _device()
    a = torch.zeros((4, 8)).to(dev)
    b = torch.zeros((2, 8, 0)).to(dev)
    with pytest.raises(RuntimeError, match="non-negative"):
        op(a, b, torch.tensor([2, -2], dtype=torch.int64))

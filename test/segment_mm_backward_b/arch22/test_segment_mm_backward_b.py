# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""segment_mm_backward_b tests for arch22 (dav-2201).

Covers the golden semantics and the edge matrix: zero-length segments, unaligned
n/m, a single-row output direction with several segment rows, host and device
segment lengths, non-contiguous input, ``out`` reuse and input validation.
"""

import os
import runpy
from pathlib import Path

import pytest
import torch

_GOLDEN = runpy.run_path(Path(__file__).with_name("golden.py"))
segment_mm_backward_b_reference = _GOLDEN["segment_mm_backward_b_reference"]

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
    from ops_gnn import segment_mm_backward_b
    return segment_mm_backward_b


def _randn(shape, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator, dtype=torch.float32)


def _assert_close(got, expected):
    assert got.shape == expected.shape
    assert got.dtype == expected.dtype
    torch.testing.assert_close(got.detach().cpu(), expected, rtol=RTOL, atol=ATOL,
                               equal_nan=True)


@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("rows,n,m,lengths", [
    (18, 8, 6, [10, 5, 0, 3]),
    (16, 8, 8, [16]),
    (1, 1, 1, [1]),
    (18, 5, 7, [4, 0, 7, 7]),
    (37, 64, 33, [1, 1, 5, 0, 30]),
    (129, 17, 19, [0, 17, 64, 1, 47]),
])
def test_segment_mm_backward_b_basic(op, idtype, rows, n, m, lengths):
    dev = _device()
    a = _randn((rows, n), 1).to(dev)
    d_c = _randn((rows, m), 2).to(dev)
    seglen = torch.tensor(lengths, dtype=idtype)

    _assert_close(op(a, d_c, seglen),
                  segment_mm_backward_b_reference(a, d_c, seglen))


def test_segment_mm_backward_b_all_segments_empty(op):
    dev = _device()
    n, m = 8, 6
    lengths = [0, 0, 0]
    a = torch.empty((0, n)).to(dev)
    d_c = torch.empty((0, m)).to(dev)
    seglen = torch.tensor(lengths, dtype=torch.int64)
    _assert_close(op(a, d_c, seglen),
                  segment_mm_backward_b_reference(a, d_c, seglen))


@pytest.mark.parametrize("lengths", [[16, 1], [1, 16, 0, 9]])
def test_segment_mm_backward_b_single_output_row(op, lengths):
    """A one-row output direction with several segment rows (multi-fractal K)."""
    dev = _device()
    n, m = 1, 8
    rows = sum(lengths)
    a = _randn((rows, n), 3).to(dev)
    d_c = _randn((rows, m), 4).to(dev)
    seglen = torch.tensor(lengths, dtype=torch.int32)
    _assert_close(op(a, d_c, seglen),
                  segment_mm_backward_b_reference(a, d_c, seglen))


def test_segment_mm_backward_b_seglen_on_device(op):
    dev = _device()
    n, m = 12, 24
    lengths = [7, 0, 16, 1, 16]
    rows = sum(lengths)
    a = _randn((rows, n), 5).to(dev)
    d_c = _randn((rows, m), 6).to(dev)
    seglen = torch.tensor(lengths, dtype=torch.int64).to(dev)

    _assert_close(op(a, d_c, seglen),
                  segment_mm_backward_b_reference(a, d_c, seglen))


def test_segment_mm_backward_b_out_reuse(op):
    dev = _device()
    n, m = 8, 6
    lengths = [4, 0, 8]
    rows = sum(lengths)
    a = _randn((rows, n), 7).to(dev)
    d_c = _randn((rows, m), 8).to(dev)
    seglen = torch.tensor(lengths, dtype=torch.int64)
    out = torch.full((len(lengths), n, m), 7.0).to(dev)

    got = op(a, d_c, seglen, out)
    assert got.data_ptr() == out.data_ptr()
    _assert_close(got, segment_mm_backward_b_reference(a, d_c, seglen))


def _strided_copy_supported() -> bool:
    try:
        probe = torch.empty((2, 2), device=_device()).t()
        probe.contiguous()
        return True
    except Exception:
        return False


def test_segment_mm_backward_b_non_contiguous(op):
    dev = _device()
    if not _strided_copy_supported():
        pytest.skip("host lacks the aclnn op package needed for strided NPU copies")
    n, m = 16, 9
    lengths = [5, 0, 16, 0]
    rows = sum(lengths)
    a = _randn((n, rows), 10).to(dev).t()
    d_c = _randn((m, rows), 11).to(dev).t()
    assert not a.is_contiguous()
    assert not d_c.is_contiguous()
    seglen = torch.tensor(lengths, dtype=torch.int64)
    _assert_close(op(a, d_c, seglen),
                  segment_mm_backward_b_reference(a, d_c, seglen))


def test_segment_mm_backward_b_special_values(op):
    dev = _device()
    n, m = 8, 6
    lengths = [3, 0, 3]
    rows = sum(lengths)
    a = _randn((rows, n), 12)
    d_c = _randn((rows, m), 13)
    a[0, 0] = float("nan")
    a[3, 1] = float("inf")
    d_c[0, 0] = float("nan")
    d_c[4, 1] = -float("inf")
    seglen = torch.tensor(lengths, dtype=torch.int64)
    _assert_close(op(a.to(dev), d_c.to(dev), seglen),
                  segment_mm_backward_b_reference(a, d_c, seglen))


@pytest.mark.parametrize("rows,n,m,lengths", [
    (0, 8, 6, []),        # no segment at all
    (0, 8, 6, [0, 0]),
    (4, 0, 6, [2, 2]),    # n == 0 -> empty result
    (4, 8, 0, [2, 2]),    # m == 0 -> empty result
])
def test_segment_mm_backward_b_empty(op, rows, n, m, lengths):
    dev = _device()
    a = torch.zeros((rows, n)).to(dev)
    d_c = torch.zeros((rows, m)).to(dev)
    seglen = torch.tensor(lengths, dtype=torch.int64)
    _assert_close(op(a, d_c, seglen),
                  segment_mm_backward_b_reference(a, d_c, seglen))


def test_segment_mm_backward_b_large(op):
    """Many output row blocks, column tiling and segment-row tiling at once."""
    dev = _device()
    n, m, blocks = 200, 200, 48
    generator = torch.Generator().manual_seed(14)
    lengths = torch.randint(0, 129, (blocks,), generator=generator).tolist()
    lengths[0] = 1  # single-row output direction with a multi-fractal K
    rows = sum(lengths)
    a = _randn((rows, n), 15).to(dev)
    d_c = _randn((rows, m), 16).to(dev)
    seglen = torch.tensor(lengths, dtype=torch.int32)
    _assert_close(op(a, d_c, seglen),
                  segment_mm_backward_b_reference(a, d_c, seglen))


def test_rejects_fp16(op):
    dev = _device()
    a = _randn((4, 8), 20).half().to(dev)
    d_c = _randn((4, 6), 21).half().to(dev)
    with pytest.raises(RuntimeError, match="float32"):
        op(a, d_c, torch.tensor([2, 2], dtype=torch.int64))


def test_rejects_cpu_input(op):
    with pytest.raises(RuntimeError, match="NPU"):
        op(_randn((4, 8), 22), _randn((4, 6), 23),
           torch.tensor([2, 2], dtype=torch.int64))


def test_rejects_bad_seglen_dtype(op):
    dev = _device()
    a = _randn((4, 8), 24).to(dev)
    d_c = _randn((4, 6), 25).to(dev)
    with pytest.raises(RuntimeError, match="int32 or int64"):
        op(a, d_c, torch.tensor([2.0, 2.0], dtype=torch.float32))


def test_rejects_row_mismatch(op):
    dev = _device()
    a = _randn((4, 8), 26).to(dev)
    d_c = _randn((5, 6), 27).to(dev)
    with pytest.raises(RuntimeError, match="a.size\\(0\\) must equal d_c.size\\(0\\)"):
        op(a, d_c, torch.tensor([2, 2], dtype=torch.int64))


def test_rejects_seglen_sum(op):
    dev = _device()
    a = _randn((4, 8), 28).to(dev)
    d_c = _randn((4, 6), 29).to(dev)
    with pytest.raises(RuntimeError, match="sum\\(seglen_a\\)"):
        op(a, d_c, torch.tensor([2, 1], dtype=torch.int64))


def test_rejects_negative_seglen(op):
    dev = _device()
    a = _randn((4, 8), 30).to(dev)
    d_c = _randn((4, 6), 31).to(dev)
    with pytest.raises(RuntimeError, match="non-negative"):
        op(a, d_c, torch.tensor([2, -2], dtype=torch.int64))


def test_rejects_bad_out_shape(op):
    dev = _device()
    a = _randn((4, 8), 32).to(dev)
    d_c = _randn((4, 6), 33).to(dev)
    out = torch.empty((3, 8, 6), device=dev)
    with pytest.raises(RuntimeError, match="out must have shape"):
        op(a, d_c, torch.tensor([2, 2], dtype=torch.int64), out)


def test_rejects_out_requires_grad(op):
    dev = _device()
    a = _randn((4, 8), 34).to(dev)
    d_c = _randn((4, 6), 35).to(dev)
    out = torch.zeros((2, 8, 6), requires_grad=True).to(dev)
    with pytest.raises(RuntimeError, match="require gradients"):
        op(a, d_c, torch.tensor([2, 2], dtype=torch.int64), out)


def test_rejects_out_alias(op):
    """``out`` that shares storage with an input must be rejected."""
    dev = _device()
    rows, m = 16, 8
    a = _randn((rows, 1), 36).to(dev)  # n == 1, so a can be viewed as [R, n, m]
    d_c = _randn((rows, m), 37).to(dev)
    out = a.view(2, 1, m)
    with pytest.raises(RuntimeError, match="must not alias"):
        op(a, d_c, torch.tensor([8, 8], dtype=torch.int64), out)


@pytest.mark.parametrize("grad_input", ["a", "d_c"])
def test_rejects_requires_grad_input(op, grad_input):
    dev = _device()
    a = _randn((4, 8), 38).to(dev)
    d_c = _randn((4, 6), 39).to(dev)
    if grad_input == "a":
        a = a.requires_grad_(True)
    else:
        d_c = d_c.requires_grad_(True)
    with pytest.raises(RuntimeError, match="autograd"):
        op(a, d_c, torch.tensor([2, 2], dtype=torch.int64))


def test_rejects_seglen_sum_with_empty_n(op):
    """A degenerate shape must not bypass the segment-length validation."""
    dev = _device()
    a = torch.zeros((4, 0)).to(dev)
    d_c = torch.zeros((4, 6)).to(dev)
    with pytest.raises(RuntimeError, match="sum\\(seglen_a\\)"):
        op(a, d_c, torch.tensor([2, 1], dtype=torch.int64))


def test_rejects_negative_seglen_with_empty_m(op):
    dev = _device()
    a = torch.zeros((4, 8)).to(dev)
    d_c = torch.zeros((4, 0)).to(dev)
    with pytest.raises(RuntimeError, match="non-negative"):
        op(a, d_c, torch.tensor([2, -2], dtype=torch.int64))

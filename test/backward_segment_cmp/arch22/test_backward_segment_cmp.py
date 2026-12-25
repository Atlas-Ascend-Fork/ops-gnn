# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import math
import os
import runpy
from pathlib import Path

import pytest
import torch

reference = runpy.run_path(Path(__file__).with_name("golden.py"))[
    "backward_segment_cmp_reference"]


@pytest.fixture
def op():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    torch.npu.set_device(int(os.environ.get("NPU_DEVICE_ID", "0")))
    from ops_gnn import backward_segment_cmp
    return backward_segment_cmp


def make_arg(shape, m, idtype, generator, pattern="valid"):
    n = shape[0]
    dim = math.prod(shape[1:]) if len(shape) > 1 else 1
    arg = torch.full((n, dim), -1, dtype=idtype)
    if any((pattern == "all_negative", n == 0, dim == 0, m == 0)):
        return arg.reshape(shape)
    count = min(n, m)
    if pattern == "some_negative":
        count = max(1, count * 7 // 8)
    start_col = 1 if pattern == "column_negative" else 0
    active = dim - start_col
    if active > 0:
        if m == 1 and n == 1:
            arg[0, start_col:] = 0
        else:
            values = torch.rand((m, active), generator=generator).argsort(dim=0)[:count].to(idtype)
            rows = torch.rand((n, active), generator=generator).argsort(dim=0)[:count]
            cols = torch.arange(start_col, dim, dtype=torch.long).unsqueeze(0).expand(count, active)
            arg[rows, cols] = values
    return arg.reshape(shape)


def make_case(shape, m, idtype, seed=0, pattern="valid", special=False, device="npu"):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    feat = torch.randn(shape, generator=generator)
    if special and feat.numel() > 0:
        values = torch.tensor([
            math.nan, math.inf, -math.inf, 0.0, -0.0,
            torch.finfo(torch.float32).max, -torch.finfo(torch.float32).max,
            torch.finfo(torch.float32).tiny, -torch.finfo(torch.float32).tiny,
        ], dtype=torch.float32)
        flat = feat.reshape(-1)
        flat[:min(flat.numel(), values.numel())] = values[:flat.numel()]
    arg = make_arg(shape, m, idtype, generator, pattern)
    return feat.to(device), arg.to(device)


def assert_bit_exact(result, expected):
    got = result.detach().cpu().contiguous()
    expected = expected.detach().cpu().contiguous()
    assert got.shape == expected.shape
    assert got.dtype == expected.dtype == torch.float32
    assert torch.equal(got.view(torch.int32), expected.view(torch.int32))


def check(op, feat, arg, m):
    expected = reference(feat.cpu(), arg.cpu(), m)
    result = op(feat, arg, m)
    assert result.device == feat.device
    assert_bit_exact(result, expected)
    return result


def test_reference_cpu():
    feat = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    arg = torch.tensor([[0, -1], [1, 0], [-1, 1]])
    expected = torch.tensor([[1.0, 4.0], [3.0, 6.0], [0.0, 0.0]])
    assert_bit_exact(reference(feat, arg, 3), expected)


@pytest.mark.parametrize("shape", [
    (1, 1), (3, 4), (16, 8), (40, 8), (41, 8),
    (64, 33), (129, 7), (1024, 64),
])
@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
def test_shapes(op, shape, idtype):
    feat, arg = make_case(shape, 64, idtype, seed=shape[0] + shape[1])
    check(op, feat, arg, 64)


@pytest.mark.parametrize("shape", [(7,), (11, 3, 5), (4, 2, 3, 4)])
@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
def test_rank(op, shape, idtype):
    feat, arg = make_case(shape, 16, idtype, seed=len(shape))
    check(op, feat, arg, 16)


@pytest.mark.parametrize("pattern", ["some_negative", "all_negative", "column_negative"])
def test_negative_indices(op, pattern):
    feat, arg = make_case((64, 8), 16, torch.int64, seed=21, pattern=pattern)
    result = check(op, feat, arg, 16)
    if pattern == "all_negative":
        assert torch.count_nonzero(result) == 0


@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
def test_special_values_bit_exact(op, idtype):
    feat, arg = make_case((16, 8), 16, idtype, seed=22, special=True)
    check(op, feat, arg, 16)


def test_empty_feat(op):
    feat, arg = make_case((0, 8), 16, torch.int32)
    result = check(op, feat, arg, 16)
    assert result.shape == (16, 8)
    assert torch.count_nonzero(result) == 0


def test_empty_out_with_all_negative_arg(op):
    feat, arg = make_case((16, 8), 0, torch.int64, pattern="all_negative")
    result = check(op, feat, arg, 0)
    assert result.shape == (0, 8)


def test_empty_feature_dimension(op):
    feat, arg = make_case((3, 0, 2), 4, torch.int64)
    result = check(op, feat, arg, 4)
    assert result.shape == (4, 0, 2)


def test_non_contiguous_inputs(op):
    feat, arg = make_case((32, 8), 16, torch.int64, seed=23)
    feat_base = torch.zeros(32, 16, device=feat.device)
    feat_base[:, ::2] = feat
    arg_base = torch.full((32, 16), -1, dtype=arg.dtype, device=arg.device)
    arg_base[:, ::2] = arg
    feat_nc = feat_base[:, ::2]
    arg_nc = arg_base[:, ::2]
    assert not feat_nc.is_contiguous() and not arg_nc.is_contiguous()
    check(op, feat_nc, arg_nc, 16)


def test_tail_batch(op):
    feat, arg = make_case((700, 1024), 64, torch.int32, seed=24)
    check(op, feat, arg, 64)


def test_large_feature_dim(op):
    feat, arg = make_case((5, 2048), 7, torch.int64, seed=25)
    check(op, feat, arg, 7)


def test_feature_dim_beyond_ub_raises(op):
    feat, arg = make_case((1, 20000), 1, torch.int64, seed=26)
    with pytest.raises(RuntimeError, match="unified buffer"):
        op(feat, arg, 1)


def test_deterministic_repeats(op):
    feat, arg = make_case((512, 32), 512, torch.int64, seed=27)
    first = op(feat, arg, 512)
    for _ in range(3):
        again = op(feat, arg, 512)
        assert_bit_exact(again, first)


@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("shape,m", [((41, 33), 41), ((256, 128), 256)])
def test_dgl_native_differential(op, shape, m, idtype):
    pytest.importorskip("dgl._sparse_ops")
    from dgl._sparse_ops import _bwd_segment_cmp
    feat, arg = make_case(shape, m, idtype, seed=shape[0] + shape[1], special=True)
    expected = reference(feat.cpu(), arg.cpu(), m)
    native = _bwd_segment_cmp(feat, arg, m)
    result = op(feat, arg, m)
    torch.npu.synchronize()
    assert_bit_exact(native, expected)
    assert_bit_exact(result, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
def test_unsupported_feat_dtype(op, dtype):
    feat, arg = make_case((8, 4), 4, torch.int64)
    # torch_npu silently casts float64 NPU tensors to float32; use a CPU double
    # to exercise the operator's explicit dtype rejection instead.
    if dtype == torch.float64:
        feat = feat.cpu()
    with pytest.raises(RuntimeError, match="float32"):
        op(feat.to(dtype), arg, 4)


@pytest.mark.parametrize("bad", ["arg_dtype", "arg_shape", "arg_device", "scalar_feat"])
def test_validation(op, bad):
    feat, arg = make_case((8, 4), 4, torch.int64)
    if bad == "arg_dtype":
        arg = arg.float()
    elif bad == "arg_shape":
        arg = arg[:, :2].contiguous()
    elif bad == "arg_device":
        arg = arg.cpu()
    elif bad == "scalar_feat":
        feat = torch.tensor(1.0, device=feat.device)
        arg = torch.tensor(0, dtype=torch.int32, device=arg.device)
    with pytest.raises(RuntimeError):
        op(feat, arg, 4)


def test_m_validation(op):
    feat, arg = make_case((8, 4), 4, torch.int32)
    with pytest.raises(ValueError, match="nonnegative"):
        op(feat, arg, -1)
    with pytest.raises(TypeError, match="integer"):
        op(feat, arg, True)
    with pytest.raises(TypeError, match="integer"):
        op(feat, arg, 4.0)

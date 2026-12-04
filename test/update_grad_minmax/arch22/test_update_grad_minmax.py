# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import os
import runpy
from pathlib import Path

import pytest
import torch

reference = runpy.run_path(Path(__file__).with_name("golden.py"))[
    "update_grad_minmax_reference"]


@pytest.fixture
def op():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    torch.npu.set_device(int(os.environ.get("NPU_DEVICE_ID", "0")))
    from ops_gnn import update_grad_minmax
    return update_grad_minmax


def make_case(shape, m, idtype, seed=0, type_id=1, etype_choices=(0, 1, 2),
              integer_values=True, device="npu"):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    if integer_values:
        feat = torch.randint(-8, 8, shape, generator=generator).float()
    else:
        feat = torch.randn(shape, generator=generator)
    idx = torch.randint(0, m, (shape[0],) + tuple(shape[1:]), generator=generator).to(idtype)
    idx_etype = torch.tensor(etype_choices, dtype=idtype)[
        torch.randint(0, len(etype_choices), tuple(idx.shape), generator=generator)]
    out = torch.randint(-4, 4, (m,) + tuple(shape[1:]), generator=generator).float()
    return tuple(t.to(device) for t in (feat, idx, idx_etype, out))


def check(op, feat, idx, idx_etype, type_id, out, exact=True):
    expected = reference(feat.cpu(), idx.cpu(), idx_etype.cpu(), type_id, out.cpu())
    original = out.clone()
    result = op(feat, idx, idx_etype, type_id, out)
    assert result.data_ptr() == out.data_ptr()
    if exact:
        assert torch.equal(result.cpu(), expected)
    else:
        torch.testing.assert_close(result.cpu(), expected)
    return original


def test_reference_cpu():
    feat = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    idx = torch.tensor([[0, 1], [1, 1], [0, 0]])
    idx_etype = torch.tensor([[0, 1], [1, 0], [1, 1]])
    out = torch.zeros(2, 2)
    expected = torch.tensor([[5.0, 6.0], [3.0, 2.0]])
    result = reference(feat, idx, idx_etype, 1, out)
    assert torch.equal(result, expected)


@pytest.mark.parametrize("shape", [(1, 1), (3, 4), (16, 8), (33, 7), (129, 33), (1024, 64)])
@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
def test_shapes(op, shape, idtype):
    feat, idx, idx_etype, out = make_case(shape, 16, idtype, seed=hash(shape) % 1000)
    check(op, feat, idx, idx_etype, 1, out)


@pytest.mark.parametrize("shape", [(7,), (11, 3, 5), (4, 2, 3, 4)])
@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
def test_rank(op, shape, idtype):
    feat, idx, idx_etype, out = make_case(shape, 9, idtype, seed=len(shape))
    check(op, feat, idx, idx_etype, 2, out)


def test_random_floats(op):
    feat, idx, idx_etype, out = make_case((256, 32), 64, torch.int64, seed=7,
                                          integer_values=False)
    check(op, feat, idx, idx_etype, 1, out, exact=False)


def test_duplicate_targets(op):
    shape = (64, 8)
    feat = torch.randint(-8, 8, shape).float().npu()
    idx = torch.full(shape, 3, dtype=torch.int64).npu()
    idx_etype = torch.ones(shape, dtype=torch.int64).npu()
    out = torch.zeros(5, 8).npu()
    check(op, feat, idx, idx_etype, 1, out)


def test_no_match_keeps_out(op):
    feat, idx, idx_etype, out = make_case((32, 16), 8, torch.int64, seed=3)
    idx_etype = torch.full_like(idx_etype, 5)
    original = out.clone()
    result = op(feat, idx, idx_etype, 1, out)
    assert torch.equal(result, original)


def test_accumulates_into_prefilled_out(op):
    feat, idx, idx_etype, out = make_case((32, 16), 8, torch.int64, seed=4)
    out.fill_(3.5)
    check(op, feat, idx, idx_etype, 0, out)


def test_empty_feat(op):
    feat = torch.zeros(0, 4).npu()
    idx = torch.zeros(0, 4, dtype=torch.int64).npu()
    idx_etype = torch.zeros(0, 4, dtype=torch.int64).npu()
    out = torch.randn(6, 4).npu()
    original = out.clone()
    result = op(feat, idx, idx_etype, 1, out)
    assert torch.equal(result, original)


def test_non_contiguous_inputs(op):
    shape = (32, 8)
    feat_base = torch.randint(-8, 8, (shape[0], shape[1] * 2)).float().npu()
    feat = feat_base[:, ::2]
    idx_base = torch.randint(0, 8, (shape[0], shape[1] * 2)).npu()
    idx = idx_base[:, ::2]
    etype_base = torch.randint(0, 3, (shape[0], shape[1] * 2)).npu()
    idx_etype = etype_base[:, ::2]
    out = torch.randint(-4, 4, (8, shape[1])).float().npu()
    assert not feat.is_contiguous() and not idx.is_contiguous()
    check(op, feat, idx, idx_etype, 1, out)


def test_non_contiguous_out(op):
    shape = (32, 8)
    feat, idx, idx_etype, _ = make_case(shape, 8, torch.int64, seed=11)
    out_base = torch.randint(-4, 4, (8, shape[1] * 2)).float().npu()
    out = out_base[:, ::2]
    expected = reference(feat.cpu(), idx.cpu(), idx_etype.cpu(), 1, out.cpu())
    result = op(feat, idx, idx_etype, 1, out)
    assert result.data_ptr() == out.data_ptr()
    assert torch.equal(out.cpu(), expected)


def test_allocates_out_from_dim_size(op):
    feat, idx, idx_etype, out = make_case((32, 8), 8, torch.int64, seed=12)
    zeros = torch.zeros_like(out)
    expected = reference(feat.cpu(), idx.cpu(), idx_etype.cpu(), 1, zeros.cpu())
    result = op(feat, idx, idx_etype, 1, None, 8)
    assert torch.equal(result.cpu(), expected)


def test_deterministic_repeats(op):
    feat, idx, idx_etype, _ = make_case((512, 32), 64, torch.int64, seed=13)
    first = op(feat, idx, idx_etype, 1, None, 64)
    for _ in range(3):
        again = op(feat, idx, idx_etype, 1, None, 64)
        assert torch.equal(first, again)


def test_large_feature_dim(op):
    feat, idx, idx_etype, out = make_case((5, 2048), 7, torch.int64, seed=14)
    check(op, feat, idx, idx_etype, 1, out)


def test_feature_dim_beyond_ub_raises(op):
    feat = torch.randn(1, 20000).npu()
    idx = torch.zeros(1, 20000, dtype=torch.int64).npu()
    idx_etype = torch.ones(1, 20000, dtype=torch.int64).npu()
    out = torch.zeros(2, 20000).npu()
    with pytest.raises(RuntimeError, match="unified buffer"):
        op(feat, idx, idx_etype, 1, out)


@pytest.mark.parametrize("bad", [
    "feat_dtype", "idx_dtype", "etype_dtype", "idx_shape", "out_shape",
    "out_alias", "empty_out", "negative_type",
])
def test_validation(op, bad):
    feat, idx, idx_etype, out = make_case((8, 4), 4, torch.int64, seed=15)
    args = dict(feat=feat, idx=idx, idx_etype=idx_etype, out=out, type_id=1)
    if bad == "feat_dtype":
        args["feat"] = feat.half()
    elif bad == "idx_dtype":
        args["idx"] = idx.float()
    elif bad == "etype_dtype":
        args["idx_etype"] = idx_etype.int()
    elif bad == "idx_shape":
        args["idx"] = idx[:, :2].contiguous()
    elif bad == "out_shape":
        args["out"] = torch.zeros(4, 2).npu()
    elif bad == "out_alias":
        args["out"] = feat
    elif bad == "empty_out":
        args["out"] = torch.zeros(0, 4).npu()
    elif bad == "negative_type":
        args["type_id"] = -1
    with pytest.raises(RuntimeError):
        op(args["feat"], args["idx"], args["idx_etype"], args["type_id"], args["out"])


def test_dim_size_required_when_out_missing(op):
    feat, idx, idx_etype, _ = make_case((8, 4), 4, torch.int64, seed=16)
    with pytest.raises(ValueError):
        op(feat, idx, idx_etype, 1)

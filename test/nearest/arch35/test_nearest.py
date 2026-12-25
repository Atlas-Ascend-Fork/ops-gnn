# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Task TC-01..08 and regressions; compare indices, never distance allclose."""
import os
from pathlib import Path
import runpy
import json
import subprocess
import sys

import pytest
import torch
import ops_gnn

pytest.importorskip(
    "scipy.cluster.vq",
    reason="未安装 SciPy，跳过 nearest 测试；如需运行，请执行 pip install scipy",
)

_GOLDEN = runpy.run_path(str(Path(__file__).with_name("golden.py")))
nearest_golden = _GOLDEN["nearest_golden"]
nearest_scipy = _GOLDEN["nearest_scipy"]
original_attachment_cpu = _GOLDEN["original_attachment_cpu"]

DTYPES = (torch.float16, torch.float32)
SHAPES = [(128, 64, 3), (1024, 512, 64), (4096, 2048, 128),
          (8192, 4096, 256), (512, 256, 768), (256, 128, 3),
          (2048, 1024, 32), (512, 256, 128), (1, 1, 3), (8, 4, 3),
          (4, 2, 1), (2, 1, 64), (10000, 5000, 3),
          (20000, 10000, 128), (32000, 16000, 3),
          (17, 2053, 3), (1031, 67, 16), (33, 65, 768)]


@pytest.fixture(scope="module", autouse=True)
def device():
    torch.npu.set_device(int(os.getenv("NPU_DEVICE_ID", "0")))


@pytest.fixture(autouse=True)
def report_parameters(request):
    if hasattr(request.node, "callspec"):
        request.node.user_properties.append((
            "parameters", json.dumps(request.node.callspec.params, default=str)))


def check(x, y, bx=None, by=None, expected=None):
    if expected is None:
        expected = nearest_golden(x, y, bx, by)
    result = ops_gnn.nearest(x.npu(), y.npu(),
                             None if bx is None else bx.npu(),
                             None if by is None else by.npu())
    assert result.device.type == "npu"
    assert result.dtype == torch.int64
    assert result.shape == (x.size(0),)
    actual = result.cpu()
    assert torch.equal(actual, expected), (
        f"mismatched rows: {(actual != expected).nonzero().flatten()[:20].tolist()}"
    )
    return actual


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
def test_task_shapes(shape, dtype):
    n, m, f = shape
    g = torch.Generator().manual_seed(42)
    check(torch.randn(n, f, generator=g).to(dtype),
          torch.randn(m, f, generator=g).to(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", [0, 17, 2026])
def test_independent_seeds(dtype, seed):
    g = torch.Generator().manual_seed(seed)
    check(torch.randn(511, 32, generator=g).to(dtype),
          torch.randn(2057, 32, generator=g).to(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_1d_noncontiguous(dtype):
    g = torch.Generator().manual_seed(17)
    check(torch.randn(258, generator=g).to(dtype)[::2],
          torch.randn(130, generator=g).to(dtype)[::2])


@pytest.mark.parametrize("dtype", DTYPES)
def test_noncontiguous(dtype):
    g = torch.Generator().manual_seed(17)
    # Transfer contiguous storage first, then create noncontiguous NPU views.
    x = torch.randn(19, 101, generator=g).to(dtype).npu().t()
    y = torch.randn(19, 67, generator=g).to(dtype).npu().t()
    assert not x.is_contiguous() and not y.is_contiguous()
    check(x, y)


@pytest.mark.parametrize("dtype", DTYPES)
def test_batch_global_index_gaps_imbalance(dtype):
    g = torch.Generator().manual_seed(17)
    bx = torch.tensor([2] * 67 + [9] + [1000000000] * 33)
    by = torch.tensor([2] * 3 + [9] * 53 + [1000000000] * 11)
    check(torch.randn(101, 3, generator=g).to(dtype),
          torch.randn(67, 3, generator=g).to(dtype), bx, by)


def test_single_node_per_batch():
    check(torch.randn(4, 3), torch.randn(4, 3), torch.arange(4), torch.arange(4))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("offset", [0, 13])
def test_ties_across_1024_and_tiles(dtype, offset):
    x = torch.zeros(1, 3, dtype=dtype)
    y = torch.full((8201, 3), 10, dtype=dtype)
    y[1] = torch.tensor([1, 0, 0], dtype=dtype)
    y[1024] = y[4096] = y[8192] = -y[1]
    if offset:
        x = torch.cat([torch.ones(1, 3, dtype=dtype), x])
        y = torch.cat([torch.ones(offset, 3, dtype=dtype), y])
        out = check(x, y, torch.tensor([0, 4]),
                    torch.tensor([0] * offset + [4] * 8201))
        assert out.tolist() == [0, offset + 1]
    else:
        assert check(x, y).item() == 1


def test_fp16_rounding_counterexample():
    x = torch.zeros(1, 3, dtype=torch.float16)
    y = torch.tensor([[1, 1 / 64, 1 / 64], [1, 0, 0]], dtype=torch.float16)
    assert check(x, y).item() == 1
    # The small squared terms must survive FP32 accumulation.
    assert nearest_scipy(x, y).item() == 1


@pytest.mark.parametrize("bx,by", [([0, 0, 1, 1], [0, 0, 0, 0]),
    ([0, 0, 0, 0], [0, 0, 1, 1]), ([0, 0, 0, 0], [1, 1, 1, 1]),
    ([0, 0, 2, 2], [0, 1, 1, 2]), ([1, 0, 1, 0], [0, 0, 0, 0]),
    ([0, 0, 0, 0], [0, 1, 0, 1]), ([3, 2, 1, 0], [0, 0, 0, 0])])
def test_batch_errors(bx, by):
    with pytest.raises(ValueError):
        ops_gnn.nearest(torch.randn(4, 3).npu(), torch.randn(4, 3).npu(),
                         torch.tensor(bx).npu(), torch.tensor(by).npu())


def test_missing_batch_means_zero():
    check(torch.randn(4, 3), torch.randn(8, 3), None, torch.zeros(8, dtype=torch.long))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("features", [3, 16, 64])
@pytest.mark.parametrize("batch_id", [0, 13])
def test_single_batch_matches_unbatched(dtype, features, batch_id):
    generator = torch.Generator().manual_seed(41)
    x = torch.randn(129, features, generator=generator).to(dtype)
    y = torch.randn(257, features, generator=generator).to(dtype)
    # 在不同位置放置相同最近点，检查规范化后仍选最小全局索引。
    y[7] = x[0]
    y[239] = x[0]
    expected = nearest_golden(x, y)
    actual = check(x, y, torch.full((129,), batch_id, dtype=torch.long),
                   torch.full((257,), batch_id, dtype=torch.long), expected)
    assert torch.equal(actual, check(x, y, expected=expected))
    assert actual[0].item() == 7


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("features", [16, 64])
def test_single_batch_close_candidates(dtype, features):
    x = torch.zeros(129, features, dtype=dtype)
    y = torch.full((257, features), 4, dtype=dtype)
    # 索引 7 和 239 的平方距离分别为 1 + 2⁻¹² 和 1，误判为平局会选错索引。
    y[7] = y[239] = 0
    y[7, 0] = y[239, 0] = 1
    y[7, -1] = 1 / 64
    expected = nearest_golden(x, y)
    assert expected.eq(239).all()
    check(x, y, torch.full((len(x),), 13), torch.full((len(y),), 13), expected)
    check(x, y, expected=expected)


def test_nondefault_stream_and_input_mutation():
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        x = torch.tensor([[0., 0., 0.], [9., 0., 0.]], device="npu")
        y = torch.tensor([[1., 0., 0.], [10., 0., 0.]], device="npu")
        first = ops_gnn.nearest(x, y)
        x.add_(20)
        second = ops_gnn.nearest(x, y)
    stream.synchronize()
    assert first.cpu().tolist() == [0, 1]
    assert second.cpu().tolist() == [1, 1]


def test_dispatcher_entry():
    x = torch.tensor([[0.], [9.]], device="npu")
    y = torch.tensor([[1.], [10.]], device="npu")
    ptr = torch.tensor([0, 2], device="npu")
    assert torch.ops.torch_cluster.nearest(x, y, ptr, ptr).cpu().tolist() == [0, 1]


@pytest.mark.parametrize("px,py", [
    ([1, 2], [0, 2]),    # first entry must be zero
    ([0, 1], [0, 2]),    # ptr_x must end at n
    ([0, 2], [0, 1]),    # ptr_y must end at m
    ([0, 2, 1], [0, 1, 3]),  # non-decreasing
    ([0, 1, 2, 2], [0, 1, 1, 2]),  # empty y segment with nonempty x segment
])
def test_dispatcher_rejects_malformed_pointers(px, py):
    x = torch.tensor([[0.], [9.]], device="npu")
    y = torch.tensor([[1.], [10.]], device="npu")
    ptr_x = torch.tensor(px, dtype=torch.long, device="npu")
    ptr_y = torch.tensor(py, dtype=torch.long, device="npu")
    with pytest.raises(RuntimeError):
        torch.ops.torch_cluster.nearest(x, y, ptr_x, ptr_y)


def test_dispatcher_accepts_empty_matched_segments():
    # An x segment and its y segment may both be empty.
    x = torch.tensor([[0.], [9.]], device="npu")
    y = torch.tensor([[1.], [10.]], device="npu")
    ptr_x = torch.tensor([0, 0, 2], dtype=torch.long, device="npu")
    ptr_y = torch.tensor([0, 0, 2], dtype=torch.long, device="npu")
    out = torch.ops.torch_cluster.nearest(x, y, ptr_x, ptr_y).cpu()
    assert out.tolist() == [0, 1]


def test_existing_dispatcher_schema():
    code = '''
import torch
owner = torch.library.Library("torch_cluster", "FRAGMENT")
owner.define("nearest(Tensor x, Tensor y, Tensor? ptr_x=None, Tensor? ptr_y=None) -> Tensor")
import ops_gnn
x = torch.tensor([[0.], [9.]], device="npu")
y = torch.tensor([[1.], [10.]], device="npu")
assert ops_gnn.nearest(x, y).cpu().tolist() == [0, 1]
'''
    subprocess.run([sys.executable, "-c", code], check=True)


def test_empty_x_and_empty_y():
    assert ops_gnn.nearest(torch.empty(0, 3, device="npu"),
                           torch.empty(0, 3, device="npu")).shape == (0,)
    with pytest.raises(ValueError):
        ops_gnn.nearest(torch.ones(1, 3, device="npu"), torch.empty(0, 3, device="npu"))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("side", [0, 1])
def test_nonfinite_rejected(dtype, value, side):
    args = [torch.ones(7, 3, dtype=dtype, device="npu"),
            torch.ones(9, 3, dtype=dtype, device="npu")]
    args[side][1, 2] = value
    with pytest.raises(ValueError, match="finite"):
        ops_gnn.nearest(*args)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(1, 65, 5), (2, 67, 16), (7, 33, 19), (17, 65, 447),
                                  (31, 65, 448), (33, 67, 449), (63, 65, 511),
                                  (127, 65, 512), (257, 65, 768), (1, 65, 768),
                                  (33, 33, 64), (20, 60, 64), (20, 61, 64),
                                  (33, 67, 450), (33, 67, 895), (33, 67, 896),
                                  (33, 67, 897), (33, 67, 1023)])
def test_close_points_and_feature_panel_boundaries(dtype, shape):
    n, m, f = shape
    g = torch.Generator().manual_seed(88)
    check((torch.randn(n, f, generator=g) * 0.001 + 1).to(dtype),
          (torch.randn(m, f, generator=g) * 0.001 + 1).to(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n,m", [(2 ** 20, 1), (1, 2 ** 20 - 1)])
def test_large_axis_with_small_work(dtype, n, m):
    check(torch.linspace(-5, 5, n).to(dtype), torch.linspace(-5, 5, m).to(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_close_batched_high_features(dtype):
    g = torch.Generator().manual_seed(88)
    check((torch.randn(127, 768, generator=g) * .001 + 1).to(dtype),
          (torch.randn(65, 768, generator=g) * .001 + 1).to(dtype),
          torch.tensor([0] * 63 + [4] * 64), torch.tensor([0] * 32 + [4] * 33))


@pytest.mark.parametrize("features", [1, 3, 16, 32, 64, 128, 256, 768])
@pytest.mark.parametrize("seed", [0, 17, 2026])
def test_fp16_matches_promoted_inputs_and_scipy(features, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(3, features, generator=g).half()
    y = torch.randn(2057, features, generator=g).half()
    expected = nearest_scipy(x, y)
    check(x, y, expected=expected)
    check(x.float(), y.float(), expected=expected)


@pytest.mark.parametrize("n,features", [(1, 3), (4097, 3), (129, 16), (129, 64)])
@pytest.mark.parametrize("winner,loser", [(1, 1024), (2, 8192), (1024, 2048)])
def test_fp16_tie_order_across_simt_simd_and_tiles(n, features, winner, loser):
    x = torch.zeros(n, features, dtype=torch.float16)
    y = torch.full((8201, features), 4, dtype=torch.float16)
    y[winner] = 1
    y[loser] = -1
    expected = torch.full((n,), winner, dtype=torch.int64)
    # Cross-check the literal smallest-index expectation using CPU scipy.
    assert nearest_scipy(x[:1], y).item() == winner
    check(x, y, expected=expected)


@pytest.mark.parametrize("offset", [1, 13, 1025])
def test_fp16_batch_global_smallest_index(offset):
    x = torch.zeros(2, 3, dtype=torch.float16)
    y = torch.full((offset + 2057, 3), 4, dtype=torch.float16)
    y[0] = 0
    y[offset + 1] = 1
    y[offset + 1024] = -1
    bx = torch.tensor([2, 900000000])
    by = torch.tensor([2] * offset + [900000000] * 2057)
    check(x, y, bx, by, torch.tensor([0, offset + 1]))


@pytest.mark.parametrize("n,features", [(1, 3), (4097, 3), (129, 16)])
@pytest.mark.parametrize("scale", [2.0 ** -12, 2.0 ** -24, 400.0])
def test_fp16_underflow_and_distance_overflow(n, features, scale):
    x = torch.zeros(n, features, dtype=torch.float16)
    y = torch.full((67, features), scale, dtype=torch.float16)
    y[1] = -scale
    expected = nearest_scipy(x[:1], y).repeat(n)
    check(x, y, expected=expected)


def test_fp16_1d_and_single_point_batch_indices():
    x = torch.tensor([0, 10, -10, 5], dtype=torch.float16)
    y = torch.tensor([1, 8, -8, 7], dtype=torch.float16)
    check(x, y, expected=nearest_scipy(x, y))
    batch = torch.arange(4)
    check(x, y, batch, batch, torch.arange(4))


def test_fp16_nondefault_stream_and_input_mutation():
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        x = torch.tensor([[0.], [9.]], dtype=torch.float16, device="npu")
        y = torch.tensor([[1.], [10.]], dtype=torch.float16, device="npu")
        first = ops_gnn.nearest(x, y)
        x.add_(20)
        second = ops_gnn.nearest(x, y)
    stream.synchronize()
    assert first.cpu().tolist() == [0, 1]
    assert second.cpu().tolist() == [1, 1]


@pytest.mark.parametrize("n,features", [(1, 3), (4097, 3), (129, 16)])
def test_fp16_rounding_contract_and_scipy_difference(n, features):
    x = torch.zeros(n, features, dtype=torch.float16)
    y = torch.zeros(2, features, dtype=torch.float16)
    y[:, 0] = 1
    y[0, 1:3] = 1 / 64
    assert original_attachment_cpu(x[:1], y).item() == 0
    assert nearest_scipy(x, y).eq(1).all()
    check(x, y, expected=torch.ones(n, dtype=torch.int64))


@pytest.mark.parametrize("dtype", DTYPES)
def test_one_sided_batch_none(dtype):
    g = torch.Generator().manual_seed(42)
    x = torch.randn(17, 3, generator=g).to(dtype)
    y = torch.randn(9, 3, generator=g).to(dtype)
    check(x, y, None, torch.zeros(9, dtype=torch.long))
    check(x, y, torch.zeros(17, dtype=torch.long), None)


def test_multi_batch():
    torch.manual_seed(42)
    x = torch.randn(256, 3, device='cpu')
    y = torch.randn(128, 3, device='cpu')
    bx = torch.arange(4).repeat_interleave(64)
    by = torch.arange(4).repeat_interleave(32)
    check(x, y, bx, by)


@pytest.mark.parametrize("dtype", DTYPES)
def test_empty_x(dtype):
    check(torch.empty(0, 3, dtype=dtype), torch.ones(3, 3, dtype=dtype))
    check(torch.empty(0, 3, dtype=dtype), torch.empty(0, 3, dtype=dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_1d_input(dtype):
    torch.manual_seed(42)
    check(torch.randn(128).to(dtype), torch.randn(64).to(dtype))


def test_batch_y_descending():
    with pytest.raises(ValueError):
        ops_gnn.nearest(
            torch.randn(4, 3).npu(),
            torch.randn(8, 3).npu(),
            torch.zeros(4, dtype=torch.long).npu(),
            torch.tensor([3, 3, 2, 2, 1, 1, 0, 0]).npu(),
        )


def test_batch_extra_length_mismatch():
    with pytest.raises(ValueError):
        ops_gnn.nearest(
            torch.randn(8, 3).npu(),
            torch.randn(4, 3).npu(),
            batch_x=torch.tensor([0, 0, 0, 0, 1, 1, 1, 1]).npu(),
            batch_y=torch.tensor([0, 0, 0, 0]).npu(),
        )
    with pytest.raises(ValueError):
        ops_gnn.nearest(
            torch.randn(4, 3).npu(),
            torch.randn(8, 3).npu(),
            batch_x=torch.tensor([0, 0, 0, 0]).npu(),
            batch_y=torch.tensor([0, 0, 0, 0, 1, 1, 1, 1]).npu(),
        )


@pytest.fixture(scope="module")
def stress_generator():
    # Keep the original audit's shared seed and ordered random stream.
    return torch.Generator().manual_seed(20260908)


def generate_points(count, features, mode, generator):
    if mode == "uniform":
        return torch.rand(count, features, generator=generator) * 10 - 5
    scale, mean = (0.1, 5) if mode == "normal" else (0.001, 1)
    return torch.randn(count, features, generator=generator) * scale + mean


@pytest.mark.parametrize(
    "features,dtype,mode",
    [
        (features, dtype, "close")
        for features in (1, 3, 7, 16, 32, 64, 128, 768)
        for dtype in DTYPES
    ]
    + [
        (features, DTYPES[idx % len(DTYPES)], ("uniform", "normal")[idx % 2])
        for idx, features in enumerate((2, 4, 5, 15, 19, 31, 63, 127, 255, 256))
    ],
)
def test_precision_stress(features, dtype, mode, stress_generator):
    x = generate_points(127, features, mode, stress_generator).to(dtype)
    y = generate_points(65, features, mode, stress_generator).to(dtype)
    check(x, y)


@pytest.mark.parametrize(
    "count,noncontiguous,one_dimensional",
    [
        (32767, False, False),
        (32768, False, False),
        (32768, True, False),
        (32768, False, True),
        (32769, True, True),
        (131072, False, False),
    ],
)
def test_scalar_half_large_candidates(count, noncontiguous, one_dimensional):
    torch.npu.set_device(int(os.getenv('NPU_DEVICE_ID', '0')))
    yc = torch.linspace(-10, 10, count * (2 if noncontiguous else 1)).half()
    y = yc.npu()
    if noncontiguous:
        yc, y = yc[::2], y[::2]
    xc = torch.tensor([0.125], dtype=torch.float16)
    x = xc.npu()
    expected = ((yc.float() - xc.float()[0]) ** 2).argmin().reshape(1)
    result = ops_gnn.nearest(x if one_dimensional else x[:, None],
                             y if one_dimensional else y[:, None])
    assert result.dtype == torch.int64 and result.device == x.device
    assert torch.equal(result.cpu(), expected)
    assert torch.equal(x.cpu(), xc) and torch.equal(y.cpu(), yc)


@pytest.mark.parametrize('count', [32768, 131072])
def test_scalar_half_large_candidate_ties(count):
    torch.npu.set_device(int(os.getenv('NPU_DEVICE_ID', '0')))
    x = torch.zeros(1, dtype=torch.float16, device='npu')
    y = torch.full((count,), 5., dtype=torch.float16, device='npu')
    y[13], y[-1] = -1., 1.
    assert ops_gnn.nearest(x, y).cpu().tolist() == [13]
    y.zero_()
    assert ops_gnn.nearest(x, y).cpu().tolist() == [0]


@pytest.mark.parametrize("count", [4095, 4096, 4097])
def test_large_batch_metadata_dispatch(count):
    x = torch.zeros((count, 1), dtype=torch.float32)
    batch = torch.tensor([2] * (count // 2) + [7] * (count - count // 2))
    expected = torch.cat((torch.zeros(count // 2, dtype=torch.long),
                          torch.ones(count - count // 2, dtype=torch.long)))
    check(x, torch.zeros((2, 1)), batch, torch.tensor([2, 7]), expected)


def test_large_batch_metadata_strided_half():
    x = torch.zeros((4096, 1), dtype=torch.float16, device="npu")
    backing = torch.zeros(8192, dtype=torch.long, device="npu")
    batch = backing[::2]
    batch[2048:] = 7
    actual = ops_gnn.nearest(x, torch.zeros((2, 1), dtype=torch.float16, device="npu"),
                             batch, torch.tensor([0, 7], device="npu"))
    expected = torch.arange(4096) // 2048
    assert torch.equal(actual.cpu(), expected)


@pytest.mark.parametrize("invalid,error", [("unsorted", "not sorted"),
                                          ("negative", "non-negative")])
def test_large_batch_metadata_validation(invalid, error):
    x = torch.zeros((4096, 1), device="npu")
    batch = torch.zeros(4096, dtype=torch.long, device="npu")
    if invalid == "unsorted":
        batch[123] = 1
    else:
        batch.fill_(-1)
    with pytest.raises(ValueError, match=error):
        ops_gnn.nearest(x, torch.zeros((1, 1), device="npu"), batch,
                        torch.zeros(1, dtype=torch.long, device="npu"))


def test_scalar_half_large_candidates_nondefault_stream():
    torch.npu.set_device(int(os.getenv('NPU_DEVICE_ID', '0')))
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        x = torch.zeros(1, 1, dtype=torch.float16, device='npu')
        y = torch.ones(32768, 1, dtype=torch.float16, device='npu')
        y[1234].zero_()
        consumed = ops_gnn.nearest(x, y) + 1
    stream.synchronize()
    assert consumed.cpu().tolist() == [1235]

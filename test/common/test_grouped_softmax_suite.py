# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Functional suites shared by the grouped-softmax operators.

``scatter_softmax`` and ``scatter_log_softmax`` share the device kernel core and
accept the same arguments, so every functional case is written once here. An
operator test module binds the suite by subclassing ``GroupedSoftmaxSuite`` and
setting ``api_name`` and ``log``; the log-domain cases that have no softmax
counterpart stay in the log-softmax module, which also hosts the
``scatter_logsumexp`` suite (it shares ``GroupedFamilySuite`` only, because its
output is reduced).

``GroupedFamilySuite`` holds the cases that every member of the family runs
unchanged - argument handling, gradients, boundary values - and the operator
suites only provide the float64 reference plus three small hooks for the parts
that really differ. ``StdSuite`` (the standard deviation) lives here as well:
its output is reduced like the log-sum-exp one, so it cannot reuse the
``src``-shaped softmax cases, but it takes the same arguments and keeps the same
family cases.

The module keeps the ``test_`` name prefix even though it only defines base
classes: that prefix is what CodeCheck uses to treat a file as test code, and
pytest collects nothing from the bases because neither is named ``Test*``.
"""

import importlib.util
import math
import os

import pytest
import torch

from common.grouped_softmax_cases import (CASES, DTYPES, INFINITY_VALUES,
                                          INVALID_CASES, LONG_GROUP_ROWS,
                                          WIDE_FEATURE_ROWS, invalid_inputs,
                                          reference_gradient, source, to_npu)
from common.grouped_softmax_golden import (assert_close, grouped_reference,
                                           grouped_std_reference, std_gradient)


def check(condition, message) -> None:
    """Fail a case without using the ``assert`` statement (code-check rule)."""
    if not condition:
        raise AssertionError(message)


def load_sibling_golden(test_file):
    """Import the ``golden.py`` next to a test module under a unique name.

    Every operator directory keeps its own ``golden.py``; loading it by path
    keeps the four copies from colliding in ``sys.modules`` when a whole-tree
    run imports the arch22 modules of both operators.
    """
    directory = os.path.dirname(os.path.abspath(test_file))
    label = "_golden_" + "_".join(directory.split(os.sep)[-2:])
    spec = importlib.util.spec_from_file_location(
        label, os.path.join(directory, "golden.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class GroupedFamilySuite:
    """Cases every grouped-softmax operator runs unchanged.

    The three operators take the same arguments and reject the same inputs, so
    the argument, gradient and boundary cases live here. An operator suite
    supplies ``reference`` and the hooks for the parts that differ: the gradient
    reference, the positional arguments of the raw backward and the assertion
    of the long-group case.
    """

    #: Name of the operator under test on the ``ops_gnn`` module.
    api_name = ""

    @staticmethod
    def reference(src, index, dim=0, dim_size=None):
        """float64 reference; operator modules bind their ``golden.py``."""
        raise NotImplementedError

    @staticmethod
    def gradient_reference(src, index, dim, dim_size):
        """float64 backward reference of the operator under test."""
        raise NotImplementedError

    @staticmethod
    def call_backward(backward, src, out, index):
        """Invoke the raw backward with ``grad_out`` left on CPU."""
        raise NotImplementedError

    @staticmethod
    def check_large_group(out, rows):
        """Operator-specific assertion of the long-group case."""
        raise NotImplementedError

    def call(self, api, src, index, dim=0, dim_size=None):
        op = getattr(api, self.api_name)
        return op(src, index, dim=dim, dim_size=dim_size)

    def expected(self, src, index, dim=0, dim_size=None):
        return self.reference(src, index, dim, dim_size)

    @pytest.mark.npu
    def test_int32_index(self, npu_api):
        src = source((6, 4), torch.float32)
        index = torch.tensor([0, 0, 1, 2, 2, 2], dtype=torch.int32)

        result = self.call(npu_api, src.npu(), index.npu(), dim_size=3)

        assert_close(result, self.expected(src, index, 0, 3), torch.float32)

    @pytest.mark.npu
    def test_dim_size_inferred(self, npu_api):
        src = source((5, 2), torch.float32)
        index = torch.tensor([0, 0, 1, 3, 3], dtype=torch.int64)

        result = self.call(npu_api, src.npu(), index.npu())
        expected = self.expected(src, index, 0, 4)

        check(result.shape == expected.shape,
              f"shape {tuple(result.shape)} != {tuple(expected.shape)}")
        assert_close(result, expected, torch.float32)

    @pytest.mark.npu
    def test_non_contiguous_source(self, npu_api):
        base = source((6, 6), torch.float32)
        src = base[:, ::2]
        check(not src.is_contiguous(), "the sample must be non-contiguous")
        index = torch.tensor([0, 0, 1, 2, 2, 2], dtype=torch.int64)

        result = self.call(npu_api, src.npu(), index.npu(), dim_size=3)
        expected = self.expected(src, index, 0, 3)

        check(result.shape == expected.shape, f"shape {tuple(result.shape)}")
        assert_close(result, expected, torch.float32)

    @pytest.mark.npu
    def test_large_magnitude(self, npu_api):
        src = torch.tensor(
            [[1000.0, -1000.0], [1000.0, -1000.0], [-1000.0, 1000.0],
             [1000.0, 1000.0]], dtype=torch.float32)
        index = torch.tensor([0, 0, 1, 1], dtype=torch.int64)

        result = self.call(npu_api, src.npu(), index.npu(), dim_size=2)

        check(bool(torch.isfinite(result).all()),
              f"got {result.flatten().tolist()}")
        assert_close(result, self.expected(src, index, 0, 2), torch.float32)

    @pytest.mark.npu
    def test_empty_input(self, npu_api):
        src = torch.empty((0, 3), dtype=torch.float32)
        index = torch.empty((0,), dtype=torch.int64)

        result = self.call(npu_api, src.npu(), index.npu())

        check(result.shape == (0, 3), f"shape {tuple(result.shape)}")
        check(bool(torch.equal(result.cpu(), torch.empty((0, 3)))),
              "empty input must return an empty tensor")

    @pytest.mark.npu
    def test_gradient(self, npu_api):
        """Backward on a 1-D source must match the float64 reference."""
        src = source((6,), torch.float32)
        index = torch.tensor([0, 0, 1, 2, 2, 2], dtype=torch.int64)
        grad_out = source(tuple(self.expected(src, index, 0, 3).shape),
                          torch.float32)

        npu_src = src.npu().detach().requires_grad_(True)
        result = self.call(npu_api, npu_src, index.npu(), dim_size=3)
        (result * grad_out.npu()).sum().backward()

        ref_src, ref_out = self.gradient_reference(src, index, 0, 3)
        (ref_out * grad_out.double()).sum().backward()

        check(npu_src.grad is not None, "backward did not fill src.grad")
        torch.testing.assert_close(
            npu_src.grad.cpu().double(), ref_src.grad, equal_nan=True,
            rtol=1e-4, atol=1e-5)

    @pytest.mark.npu
    @pytest.mark.parametrize(
        "dim,shape", [(0, (6, 3)), (1, (2, 6)), (1, (2, 6, 4))])
    def test_gradient_matches_reference(self, npu_api, dim, shape):
        index = torch.tensor([0, 0, 1, 2, 2, 2], dtype=torch.int64)
        src = source(shape, torch.float32)
        expected = self.expected(src, index, dim, 3)
        grad_out = source(tuple(expected.shape), torch.float32)

        npu_src = src.npu().detach().requires_grad_(True)
        result = self.call(npu_api, npu_src, index.npu(), dim=dim, dim_size=3)
        (result * grad_out.npu()).sum().backward()

        ref_src, ref_out = self.gradient_reference(src, index, dim, 3)
        (ref_out * grad_out.double()).sum().backward()

        check(npu_src.grad is not None, "backward did not fill src.grad")
        torch.testing.assert_close(
            npu_src.grad.cpu().double(), ref_src.grad, equal_nan=True,
            rtol=1e-4, atol=1e-5)

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_gradient_matches_reference_low_precision(self, npu_api, dtype):
        """The analytic backward must match the reference in low precision."""
        index = torch.tensor([0, 0, 1, 2, 2, 2], dtype=torch.int64)
        src = source((6, 3), dtype)
        grad_out = source(tuple(self.expected(src, index, 0, 3).shape), dtype)

        npu_src = src.npu().detach().requires_grad_(True)
        result = self.call(npu_api, npu_src, index.npu(), dim_size=3)
        (result * grad_out.npu()).sum().backward()

        ref_src, ref_out = self.gradient_reference(src, index, 0, 3)
        (ref_out * grad_out.double()).sum().backward()

        check(npu_src.grad is not None, "backward did not fill src.grad")
        torch.testing.assert_close(
            npu_src.grad.cpu().double(), ref_src.grad, equal_nan=True,
            rtol=4e-2 if dtype is torch.bfloat16 else 2e-2, atol=2e-2)

    @pytest.mark.npu
    def test_backward_rejects_grad_out_on_another_device(self, npu_api):
        """The backward must reject a grad_out that is not on the out device."""
        src = source((6,), torch.float32)
        index = torch.tensor([0, 0, 1, 2, 2, 2], dtype=torch.int32).npu()
        out = self.call(npu_api, src.npu(), index, dim_size=3)

        # The extension binds the backward under a private attribute; the
        # negative case has to call it directly instead of going through
        # autograd, which would never pass a grad_out on another device.
        pybind = getattr(npu_api, "_pybind")
        backward = getattr(pybind, self.api_name + "_backward")
        with pytest.raises(RuntimeError, match="same device"):
            self.call_backward(backward, src, out, index)

    @pytest.mark.npu
    def test_source_is_not_modified(self, npu_api):
        src = source((6, 2), torch.float32)
        original = src.clone()
        index = torch.tensor([0, 0, 1, 2, 2, 2], dtype=torch.int64)

        self.call(npu_api, src.npu(), index.npu(), dim_size=3)

        check(bool(torch.equal(src, original)), "the forward modified src")

    @pytest.mark.npu
    @pytest.mark.parametrize("case,error", INVALID_CASES)
    def test_invalid_inputs(self, npu_api, case, error):
        src, index, dim, dim_size = invalid_inputs()[case]
        if case != "cpu":
            src = to_npu(src)
            index = to_npu(index)

        with pytest.raises(error):
            self.call(npu_api, src, index, dim=dim, dim_size=dim_size)

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("rows", LONG_GROUP_ROWS)
    def test_large_group_does_not_collapse(self, npu_api, dtype, rows):
        """A long low-precision group must keep its reduction.

        The group sum is accumulated in float32, so it never overflows the fp16
        integer range; what "keeping the reduction" means is the one difference
        between the operators, so the assertion is a hook.
        """
        src = torch.zeros(rows, 1, dtype=dtype)
        index = torch.zeros(rows, dtype=torch.int64)

        out = self.call(npu_api, src.npu(), index.npu(), dim_size=1)

        self.check_large_group(out, rows)
        assert_close(out, self.expected(src, index, 0, 1), dtype)


class GroupedSoftmaxSuite(GroupedFamilySuite):
    """Cases shared by ``scatter_softmax`` and ``scatter_log_softmax``."""

    #: Whether the operator works in the log domain.
    log = False

    @staticmethod
    def call_backward(backward, src, out, index):
        """The softmax backward takes ``out`` first and a ``src``-shaped grad."""
        backward(out, torch.ones(src.numel()), index, 0, 3)

    def reference(self, src, index, dim=0, dim_size=None):
        """float64 reference; operators override it with their ``golden.py``."""
        return grouped_reference(src, index, dim, dim_size,
                                 torch.log_softmax if self.log else torch.softmax)

    def gradient_reference(self, src, index, dim, dim_size):
        return reference_gradient(src, index, dim, dim_size, log=self.log)

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("rows", [3, 65])
    def test_uniform_group_gradient(self, npu_api, dtype, rows):
        """Uniform logits and a uniform upstream gradient cancel in both Jacobians."""
        src = torch.zeros((rows, 3), device="npu", dtype=dtype, requires_grad=True)
        index = torch.zeros(rows, device="npu", dtype=torch.int32)
        out = self.call(npu_api, src, index, dim_size=1)
        check(out.dtype == dtype, f"unexpected output dtype: {out.dtype}")
        out.backward(torch.full_like(out, 1024.0))
        torch.testing.assert_close(src.grad.cpu(), torch.zeros_like(src, device="cpu"),
                                   rtol=0, atol=1e-3)

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_mixed_group_gradient(self, npu_api, dtype):
        """Verify the two Jacobians for nonuniform logits and interleaved groups."""
        src = torch.tensor([[1., 2., -1., 0., 3.], [-2., 0., 1., 3., 1.]], dtype=dtype)
        index = torch.tensor([0, 1, 0, 1, 0], dtype=torch.int64)
        upstream = torch.tensor([[1., -3., 4., 2., 5.], [2., 1., -3., 5., 1.]], dtype=dtype)
        x = src.npu().requires_grad_()
        out = self.call(npu_api, x, index.npu(), dim=-1, dim_size=3)
        out.backward(upstream.npu())

        ref = src.double().requires_grad_()
        expected = self.reference(ref, index, dim=1, dim_size=3)
        expected.backward(upstream.double())
        torch.testing.assert_close(x.grad.cpu(), ref.grad.to(dtype), rtol=0.01, atol=1e-4)

    def check_large_group(self, out, rows):
        """The group sum stays 1, and the log domain approaches ``-log(rows)``."""
        values = torch.exp(out.float()) if self.log else out.float()
        total = values.sum().item()
        check(abs(total - 1.0) < 0.05, f"group of {rows} collapsed: sum={total}")
        if self.log:
            level = out.float().mean().item()
            check(abs(level + math.log(rows)) < 0.05,
                  f"group of {rows}: level={level}")

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("index,shape,dim,dim_size", CASES)
    def test_matches_reference(self, npu_api, dtype, index, shape, dim,
                               dim_size):
        src = source(shape, dtype)

        result = self.call(npu_api, src.npu(),
                           torch.tensor(index, dtype=torch.int64).npu(),
                           dim=dim, dim_size=dim_size)

        check(result.shape == src.shape,
              f"shape {tuple(result.shape)} != {tuple(src.shape)}")
        check(result.dtype == dtype, f"dtype {result.dtype} != {dtype}")
        check(result.device.type == "npu", f"device {result.device}")
        assert_close(result, self.expected(src, index, dim, dim_size), dtype)

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_group_normalization(self, npu_api, dtype):
        """Every group must hold a normalized distribution."""
        src = source((6, 3), dtype)
        index = torch.tensor([0, 0, 1, 2, 2, 2], dtype=torch.int64).npu()

        result = self.call(npu_api, src.npu(), index, dim_size=3)
        if self.log:
            result = torch.exp(result)

        sums = torch.zeros((3, 3), dtype=dtype, device="npu")
        sums = sums.scatter_reduce(
            0, index.view(6, 1).expand(6, 3), result, reduce="sum",
            include_self=False)
        torch.testing.assert_close(
            sums.cpu().float(), torch.ones(3, 3), rtol=1e-2, atol=1e-2)

    @pytest.mark.npu
    def test_negative_infinity(self, npu_api):
        src = torch.tensor(
            [[float("-inf"), 0.0], [0.0, 0.0], [float("-inf"), float("-inf")]],
            dtype=torch.float32)
        index = torch.tensor([0, 0, 0], dtype=torch.int64)

        result = self.call(npu_api, src.npu(), index.npu(), dim_size=1)

        assert_close(result, self.expected(src, index, 0, 1), torch.float32)

    @pytest.mark.npu
    def test_negative_infinity_group_with_finite_element(self, npu_api):
        """A group of ``-inf`` and one finite element keeps the finite value."""
        src = torch.tensor(
            [[float("-inf")], [0.0], [float("-inf")]], dtype=torch.float32)
        index = torch.zeros(3, dtype=torch.int64)

        out = self.call(npu_api, src.npu(), index.npu(), dim_size=1)

        assert_close(out, self.expected(src, index, 0, 1), torch.float32)
        # The single finite element is the whole group: probability 1, log 0.
        expected_value = 0.0 if self.log else 1.0
        check(out[1, 0].item() == pytest.approx(expected_value, abs=1e-6),
              f"got {out[1, 0].item()}")

    @pytest.mark.npu
    @pytest.mark.parametrize("values", INFINITY_VALUES)
    def test_positive_infinity_group_is_all_nan(self, npu_api, values):
        """A group containing ``+inf`` must be all NaN."""
        src = torch.tensor(values, dtype=torch.float32).unsqueeze(1)
        index = torch.zeros(len(values), dtype=torch.int64)

        out = self.call(npu_api, src.npu(), index.npu(), dim_size=1)

        check(bool(torch.isnan(out).all()), f"got {out.flatten().tolist()}")
        assert_close(out, self.expected(src, index, 0, 1), torch.float32)


class StdSuite(GroupedFamilySuite):
    """Cases of ``scatter_std``; an operator module binds the API name.

    The standard deviation reduces its output like ``scatter_logsumexp``, so it
    cannot take the ``src``-shaped softmax cases, but it takes the same
    arguments and rejects the same inputs, which is what ``GroupedFamilySuite``
    covers. The cases below add the two normalizations, the groups without
    spread and the accuracy a centered two-pass deviation is there to buy.
    """

    @staticmethod
    def reference(src, index, dim=0, dim_size=None):
        """float64 reference; operator modules bind their ``golden.py``."""
        return grouped_std_reference(src, index, dim, dim_size)

    @staticmethod
    def gradient_reference(src, index, dim, dim_size):
        return std_gradient(src, index, dim, dim_size)

    @staticmethod
    def call_backward(backward, src, out, index):
        """The backward also reads the saved means and the member counts."""
        backward(src.npu(), out, torch.ones(out.numel()),
                 torch.ones(out.numel()), torch.ones(out.numel()), index, 0, 3,
                 True)

    @staticmethod
    def check_large_group(out, rows):
        """A group of ``rows`` equal values has no spread: the deviation is 0."""
        value = float(out[0, 0].float())
        check(value == 0.0, f"group of {rows}: std={value}")

    def call_with(self, api, src, index, dim=0, dim_size=None, unbiased=True):
        """Call the operator with an explicit normalization."""
        op = getattr(api, self.api_name)
        return op(src, index, dim=dim, dim_size=dim_size, unbiased=unbiased)

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("index,shape,dim,dim_size", CASES)
    def test_matches_reference(self, npu_api, dtype, index, shape, dim,
                               dim_size):
        src = source(shape, dtype)
        expected = self.expected(src, index, dim, dim_size)

        result = self.call(npu_api, src.npu(),
                           torch.tensor(index, dtype=torch.int64).npu(),
                           dim=dim, dim_size=dim_size)

        check(result.shape == expected.shape,
              f"shape {tuple(result.shape)} != {tuple(expected.shape)}")
        check(result.dtype == dtype, f"dtype {result.dtype} != {dtype}")
        check(result.device.type == "npu", f"device {result.device}")
        assert_close(result, expected, dtype)

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("index,shape,dim,dim_size", CASES)
    def test_biased_matches_reference(self, npu_api, dtype, index, shape, dim,
                                      dim_size):
        """The biased normalization divides by ``n`` instead of ``n - 1``."""
        src = source(shape, dtype)
        expected = grouped_std_reference(src, index, dim, dim_size,
                                         unbiased=False)

        result = self.call_with(
            npu_api, src.npu(), torch.tensor(index, dtype=torch.int64).npu(),
            dim=dim, dim_size=dim_size, unbiased=False)

        check(result.shape == expected.shape,
              f"shape {tuple(result.shape)} != {tuple(expected.shape)}")
        assert_close(result, expected, dtype)

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_wide_feature_row(self, npu_api, dtype):
        """A feature row wider than one tile must be reduced in full."""
        index = [0, 0, 1, 2, 2, 2]
        src = source((6, WIDE_FEATURE_ROWS), dtype)

        result = self.call(npu_api, src.npu(),
                           torch.tensor(index, dtype=torch.int64).npu(),
                           dim_size=3)

        assert_close(result, self.expected(src, index, 0, 3), dtype)

    @pytest.mark.npu
    @pytest.mark.parametrize("unbiased", (True, False))
    def test_many_groups_count_path(self, npu_api, unbiased):
        """A count workspace beyond the UB budget counts members per row.

        The dense count workspace of 20000 groups is larger than the 64 KB the
        sum pass keeps in UB, so the pass falls back to one 32-byte atomic per
        row. A lane built wrong there silently loses the counts of whole groups,
        which shows up as NaN standard deviations.
        """
        rows, dim_size = 100000, 20000
        generator = torch.Generator().manual_seed(rows + dim_size)
        src = torch.randn(rows, 2, generator=generator)
        index = torch.randint(0, dim_size, (rows,), generator=generator,
                              dtype=torch.int64)

        result = self.call_with(npu_api, src.npu(), index.npu(),
                                dim_size=dim_size, unbiased=unbiased)
        expected = grouped_std_reference(src, index, 0, dim_size,
                                         unbiased=unbiased)

        assert_close(result, expected, torch.float32)

    @pytest.mark.npu
    def test_empty_group_is_nan(self, npu_api):
        """A group without members has no standard deviation."""
        src = source((4, 2), torch.float32)
        index = torch.tensor([0, 0, 2, 2], dtype=torch.int64)

        out = self.call(npu_api, src.npu(), index.npu(), dim_size=4)
        biased = self.call_with(npu_api, src.npu(), index.npu(), dim_size=4,
                                unbiased=False)

        for group in (1, 3):
            check(bool(torch.isnan(out[group]).all()),
                  f"group {group}: got {out[group].tolist()}")
            check(bool(torch.isnan(biased[group]).all()),
                  f"biased group {group}: got {biased[group].tolist()}")
        assert_close(out, self.expected(src, index, 0, 4), torch.float32)

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("features", (16, 17))
    def test_empty_group_mean_is_nan(self, npu_api, dtype, features):
        """An empty group has no mean: its workspace row is NaN.

        ``scatter_std_forward`` returns the per-(batch, group) mean workspace,
        so a row the finalize pass never assigned is observable. 16 features
        fit one aligned row, so the batch travels as a single burst; 17 pad the
        row. Neither layout may report another row's mean or stale data.
        """
        src = torch.arange(2 * features, dtype=torch.float32).reshape(
            2, features)
        index = torch.tensor([0, 0], dtype=torch.int32)
        pybind = getattr(npu_api, "_pybind")

        out, means, counts = pybind.scatter_std_forward(
            src.to(dtype).npu(), index.npu(), 0, 2, True)

        width = means.numel() // 2
        mean_rows = means.reshape(2, width).float().cpu()
        check(bool(torch.isnan(mean_rows[1]).all()),
              f"{features} features: empty mean {mean_rows[1].tolist()}")
        expected = src.to(dtype).float().mean(dim=0)
        check(torch.allclose(mean_rows[0][:features], expected, atol=1e-4),
              f"{features} features: mean {mean_rows[0].tolist()} "
              f"!= {expected.tolist()}")
        out_cpu = out.float().cpu()
        check(bool(torch.isnan(out_cpu[1]).all()),
              f"{features} features: std {out_cpu[1].tolist()}")
        counts_cpu = counts.int().cpu()
        check(int(counts_cpu[0]) == 2 and int(counts_cpu[1]) == 0,
              f"{features} features: counts {counts_cpu.tolist()}")

    @pytest.mark.npu
    def test_single_member_group(self, npu_api):
        """One member: NaN unbiased, zero biased."""
        src = torch.tensor([[3.5, -1.0], [7.0, 2.0]], dtype=torch.float32)
        index = torch.tensor([0, 1], dtype=torch.int64)

        unbiased = self.call(npu_api, src.npu(), index.npu(), dim_size=2)
        biased = self.call_with(npu_api, src.npu(), index.npu(), dim_size=2,
                                unbiased=False)

        check(bool(torch.isnan(unbiased).all()),
              f"got {unbiased.flatten().tolist()}")
        check(bool((biased == 0).all()), f"got {biased.flatten().tolist()}")
        assert_close(unbiased, self.expected(src, index, 0, 2), torch.float32)
        assert_close(biased, grouped_std_reference(src, index, 0, 2, False),
                     torch.float32)

    @pytest.mark.npu
    def test_large_offset_group_keeps_precision(self, npu_api):
        """Values around 1000 with a 0.02 spread must not cancel out.

        Expanding the deviation into ``sum(x^2) - n * mean^2`` would subtract
        two float32 values close to a million to recover a variance of ``1e-4``
        and lose every significant digit; the centered two-pass deviation keeps
        the result, which is what this case pins down.
        """
        src = torch.tensor([[1000.01], [999.99]], dtype=torch.float32)
        index = torch.zeros(2, dtype=torch.int64)

        out = self.call(npu_api, src.npu(), index.npu(), dim_size=1)

        expected = grouped_std_reference(src, index, 0, 1)
        torch.testing.assert_close(
            out.cpu().double(), expected, rtol=1e-3, atol=0.0)

    @pytest.mark.npu
    @pytest.mark.parametrize("values", INFINITY_VALUES)
    def test_infinite_member_is_nan(self, npu_api, values):
        """An infinite member makes the mean infinite and the deviation NaN."""
        src = torch.tensor(values, dtype=torch.float32).unsqueeze(1)
        index = torch.zeros(len(values), dtype=torch.int64)

        out = self.call(npu_api, src.npu(), index.npu(), dim_size=1)

        check(bool(torch.isnan(out).all()), f"got {out.flatten().tolist()}")
        assert_close(out, self.expected(src, index, 0, 1), torch.float32)

    @pytest.mark.npu
    def test_nan_group_is_nan(self, npu_api):
        src = torch.tensor([[float("nan")], [0.0], [1.0]], dtype=torch.float32)
        index = torch.zeros(3, dtype=torch.int64)

        out = self.call(npu_api, src.npu(), index.npu(), dim_size=1)

        check(bool(torch.isnan(out).all()), f"got {out.flatten().tolist()}")

    @pytest.mark.npu
    def test_gradient_of_constant_group_is_zero(self, npu_api):
        """A group without spread has no gradient, exactly like ``torch.std``.

        ``torch.std`` zeroes the variance gradient before it propagates, so a
        zero deviation reports 0 instead of the ``0 / 0`` the quotient alone
        would give; the backward must do the same.
        """
        src = torch.ones((4, 2), dtype=torch.float32)
        index = torch.zeros(4, dtype=torch.int64)

        npu_src = src.npu().detach().requires_grad_(True)
        out = self.call(npu_api, npu_src, index.npu(), dim_size=1)
        check(bool((out == 0).all()), f"got {out.flatten().tolist()}")
        out.sum().backward()

        check(npu_src.grad is not None, "backward did not fill src.grad")
        check(bool((npu_src.grad == 0).all()),
              f"got {npu_src.grad.flatten().tolist()}")

        ref_src, ref_out = std_gradient(src, index, 0, 1)
        ref_out.sum().backward()
        torch.testing.assert_close(
            npu_src.grad.cpu().double(), ref_src.grad, equal_nan=True,
            rtol=1e-4, atol=1e-5)

    @pytest.mark.npu
    def test_biased_gradient_matches_reference(self, npu_api):
        """The biased Jacobian divides by ``n * std`` instead of ``(n-1) * std``."""
        src = source((6, 3), torch.float32)
        index = torch.tensor([0, 0, 1, 2, 2, 2], dtype=torch.int64)
        grad_out = source((3, 3), torch.float32)

        npu_src = src.npu().detach().requires_grad_(True)
        result = self.call_with(npu_api, npu_src, index.npu(), dim_size=3,
                                unbiased=False)
        (result * grad_out.npu()).sum().backward()

        ref_src, ref_out = std_gradient(src, index, 0, 3, unbiased=False)
        (ref_out * grad_out.double()).sum().backward()

        check(npu_src.grad is not None, "backward did not fill src.grad")
        torch.testing.assert_close(
            npu_src.grad.cpu().double(), ref_src.grad, equal_nan=True,
            rtol=1e-4, atol=1e-5)

    @pytest.mark.npu
    def test_unbiased_must_be_bool(self, npu_api):
        src = source((4, 2), torch.float32)
        index = torch.tensor([0, 0, 1, 2], dtype=torch.int64)

        with pytest.raises(TypeError, match="unbiased"):
            self.call_with(npu_api, src.npu(), index.npu(), dim_size=3,
                           unbiased=1)

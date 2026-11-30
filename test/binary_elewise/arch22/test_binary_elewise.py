# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Functional tests of the native arch22 ``binary_elewise_l`` kernel (A2/A3)."""

import os
import runpy
from pathlib import Path

import pytest
import torch

import ops_gnn
from ops_gnn import _pybind

binary_elewise_l_golden = runpy.run_path(
    Path(__file__).with_name("golden.py"))["binary_elewise_l_golden"]

_OPS = ("lt", "gt", "le", "ge", "eq", "ne")
_DTYPES = (torch.int32, torch.int64)


@pytest.fixture(autouse=True)
def npu_device():
    torch.npu.set_device(int(os.environ.get('NPU_DEVICE_ID', '0')))


def _check(lhs, scalar, op):
    expected = binary_elewise_l_golden(lhs, scalar, op)
    got = ops_gnn.binary_elewise_l(lhs.npu(), scalar, op)
    if got.device.type != 'npu' or got.dtype != lhs.dtype:
        raise AssertionError(f'binary_elewise_l returned {got.device}/{got.dtype}')
    torch.testing.assert_close(got.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize('op', _OPS)
@pytest.mark.parametrize('dtype', _DTYPES)
def test_all_ops(dtype, op):
    lhs = torch.tensor([-9, -3, -1, 0, 1, 4, 17, 17, 17, 400], dtype=dtype)
    _check(lhs, 17, op)
    _check(lhs, 0, op)


@pytest.mark.parametrize('n', [0, 1, 2, 4095, 4096, 4097, 8191, 8192, 8193, 100003])
@pytest.mark.parametrize('dtype', _DTYPES)
def test_chunk_and_block_boundaries(n, dtype):
    lhs = (torch.arange(n, dtype=dtype) % 97) - 48
    _check(lhs, 17, 'lt')
    _check(lhs, 17, 'ge')


@pytest.mark.parametrize('scalar', [-2**31 - 1, -2**31, -1, 0, 2**31 - 1, 2**31, 2**32 + 5])
def test_int32_scalar_truncation(scalar):
    lhs = torch.tensor([-2**31, -5, 0, 5, 2**31 - 1], dtype=torch.int32)
    _check(lhs, scalar, 'lt')
    _check(lhs, scalar, 'ge')


@pytest.mark.parametrize('scalar', [-2**63, -2**31 - 1, -1, 0, 2**31, 2**32 + 5, 2**63 - 1])
def test_int64_scalar_boundaries(scalar):
    lhs = torch.tensor([-2**63, -5, 0, 5, 2**63 - 1], dtype=torch.int64)
    _check(lhs, scalar, 'le')
    _check(lhs, scalar, 'eq')


def test_noncontiguous_input():
    base = torch.tensor([7, -2, 0, 7, 3], dtype=torch.int32)
    stacked = torch.stack((base, base), dim=-1)
    cpu_view = stacked[:, 0]
    npu_view = stacked.npu()[:, 0]
    if cpu_view.is_contiguous() or npu_view.is_contiguous():
        raise AssertionError('expected non-contiguous views')
    expected = binary_elewise_l_golden(cpu_view, 0, 'lt')
    got = ops_gnn.binary_elewise_l(npu_view, 0, 'lt')
    torch.testing.assert_close(got.cpu(), expected, rtol=0, atol=0)


def test_empty_pybind_shortcut():
    lhs = torch.empty(0, dtype=torch.int64, device='npu')
    got = _pybind.binary_elewise_l(lhs, 5, 'ne')
    if got.numel() != 0 or got.device.type != 'npu' or got.dtype != torch.int64:
        raise AssertionError(f'unexpected empty result {got}')
    torch.testing.assert_close(got.cpu(), torch.empty(0, dtype=torch.int64), rtol=0, atol=0)


@pytest.mark.parametrize('case', ['dtype', 'rank', 'cpu', 'op'])
def test_rejects_invalid_arguments(case):
    lhs = torch.ones(3, dtype=torch.int32, device='npu')
    op = 'lt'
    if case == 'dtype':
        lhs = torch.ones(3, dtype=torch.float32, device='npu')
    elif case == 'rank':
        lhs = torch.ones(2, 3, dtype=torch.int32, device='npu')
    elif case == 'cpu':
        lhs = torch.ones(3, dtype=torch.int32)
    else:
        op = 'max'
    with pytest.raises(RuntimeError, match='binary_elewise_l'):
        ops_gnn.binary_elewise_l(lhs, 0, op)


def test_rejects_non_integer_scalar():
    lhs = torch.ones(3, dtype=torch.int32, device='npu')
    with pytest.raises(TypeError):
        ops_gnn.binary_elewise_l(lhs, 1.5, 'lt')

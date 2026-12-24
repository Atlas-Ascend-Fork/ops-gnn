# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Functional tests of ``index_select`` on the arch35 build (950, dav-3510).

The operator contract is target independent, so this module re-binds the arch22
cases against the 950 kernel instead of duplicating them.
"""

import runpy
from pathlib import Path

import pytest
import torch

import ops_gnn

_SHARED = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "arch22" / "test_index_select.py"))
_GOLDEN = runpy.run_path(str(Path(__file__).with_name("golden.py")))
index_select_golden = _GOLDEN["index_select_golden"]

# Module-level test functions keep their arch22 globals (golden and helpers);
# publishing the fixture together with the tests lets pytest collect them here.
_PUBLISHED = ("npu_device",)
globals().update({name: value for name, value in _SHARED.items()
                  if name.startswith("test_") or name in _PUBLISHED})

_BIT_PATTERNS = {
    torch.float32: (torch.int32, (
        0x00000000,  # +0.0
        0x80000000,  # -0.0
        0x7FC00000,  # quiet NaN
        0x7FC00123,  # NaN with payload
        0xFFC0ABCD,  # negative NaN with payload
        0x3F800000,  # 1.0
        0xBF800000,  # -1.0
    )),
    torch.float64: (torch.int64, (
        0x0000000000000000,  # +0.0
        0x8000000000000000,  # -0.0
        0x7FF8000000000000,  # quiet NaN
        0x7FF8000000001234,  # NaN with payload
        0xFFF800000000ABCD,  # negative NaN with payload
        0x3FF0000000000000,  # 1.0
        0xBFF0000000000000,  # -1.0
    )),
}


def _signed_bits(patterns, integer_dtype):
    modulus = 1 << (32 if integer_dtype == torch.int32 else 64)
    sign = modulus >> 1
    return [value - modulus if value >= sign else value for value in patterns]


def _bit_pattern_source(data_dtype):
    integer_dtype, patterns = _BIT_PATTERNS[data_dtype]
    return torch.tensor(
        _signed_bits(patterns, integer_dtype), dtype=integer_dtype
    ).view(data_dtype)


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("data_dtype", [torch.float32, torch.float64])
def test_bit_exact_signed_zero_and_nan_payloads(data_dtype, index_dtype):
    """Raw 32/64-bit copies must preserve signed zero and NaN payload bits."""
    src_cpu = _bit_pattern_source(data_dtype)
    index_cpu = torch.tensor([5, 1, 3, 3, 0, 4, 0, 1, 2], dtype=index_dtype)
    expected = index_select_golden(src_cpu, index_cpu)
    got = ops_gnn.index_select(src_cpu.npu(), index_cpu.npu())
    if got.device.type != "npu" or got.dtype != data_dtype:
        raise AssertionError(
            f"index_select returned {got.device}/{got.dtype}")
    integer_dtype = _BIT_PATTERNS[data_dtype][0]
    if not torch.equal(got.cpu().view(integer_dtype),
                       expected.view(integer_dtype)):
        raise AssertionError(
            "arch35 index_select did not preserve float bit patterns")

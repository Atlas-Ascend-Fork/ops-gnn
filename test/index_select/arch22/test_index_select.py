# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Functional tests of the native arch22 ``index_select`` kernel (A2/A3)."""

import os
import runpy
from pathlib import Path

import pytest
import torch

import ops_gnn

_GOLDEN = runpy.run_path(Path(__file__).with_name("golden.py"))
index_select_golden = _GOLDEN["index_select_golden"]
index_select_scalar_golden = _GOLDEN["index_select_scalar_golden"]

_DATA_DTYPES = (torch.int32, torch.int64, torch.float32, torch.float64)
_FLOAT_DTYPES = (torch.float32, torch.float64)
_INDEX_DTYPES = (torch.int32, torch.int64)


@pytest.fixture(autouse=True)
def npu_device():
    torch.npu.set_device(int(os.environ.get('NPU_DEVICE_ID', '0')))


def _source(n, dtype):
    """Build deterministic, dtype-representable source values."""
    if dtype in (torch.int32, torch.int64):
        return (torch.arange(n, dtype=torch.int64) - n // 2).to(dtype)
    return ((torch.arange(n, dtype=torch.float64) * 0.5) - 3.0).to(dtype)


def _check(src, index):
    expected = index_select_golden(src, index)
    got = ops_gnn.index_select(src.npu(), index.npu())
    if got.device.type != 'npu' or got.dtype != src.dtype:
        raise AssertionError(f'index_select returned {got.device}/{got.dtype}')
    if got.dim() != 1 or got.shape != expected.shape:
        raise AssertionError(f'index_select returned shape {tuple(got.shape)}')
    torch.testing.assert_close(got.cpu(), expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize('index_dtype', _INDEX_DTYPES)
@pytest.mark.parametrize('data_dtype', _DATA_DTYPES)
def test_dtype_matrix(data_dtype, index_dtype):
    src = _source(257, data_dtype)
    index = torch.tensor([0, 256, 1, 255, 17, 17, 128], dtype=index_dtype)
    _check(src, index)


@pytest.mark.parametrize('index_dtype', _INDEX_DTYPES)
@pytest.mark.parametrize('data_dtype', _DATA_DTYPES)
def test_empty_index(data_dtype, index_dtype):
    src = _source(16, data_dtype)
    got = ops_gnn.index_select(src.npu(),
                               torch.empty(0, dtype=index_dtype, device='npu'))
    if got.device.type != 'npu' or got.numel() != 0 or got.dtype != src.dtype:
        raise AssertionError(f'empty index_select returned {got.device}/{got.dtype}/{got.numel()}')


@pytest.mark.parametrize('n', [1, 2, 31, 32, 33, 4095, 4096, 4097, 8192, 8193, 100003])
def test_chunk_and_block_boundaries(n):
    generator = torch.Generator().manual_seed(42)
    src = _source(n, torch.float32)
    # Keep the output length equal to n: n > 4096 crosses the kernel chunk
    # boundary (kChunk) and n > 8192 crosses the per-block element budget, so
    # the multi-chunk and multi-block paths actually run.
    index = torch.randint(n, (n,), generator=generator)
    _check(src, index)


def test_repeated_and_reversed_index():
    src = _source(9, torch.int64)
    index = torch.tensor([8, 7, 6, 5, 4, 3, 2, 1, 0, 0, 0, 8, 8])
    _check(src, index)


def test_flat_two_dim_source():
    src = _source(11, torch.float32).reshape(11, 1)
    index = torch.tensor([10, 0, 3])
    expected = index_select_golden(src, index)
    got = ops_gnn.index_select(src.npu(), index.npu())
    if got.dim() != 1:
        raise AssertionError(f'index_select returned shape {tuple(got.shape)}')
    torch.testing.assert_close(got.cpu(), expected, rtol=0, atol=0)


def test_non_contiguous_inputs():
    # Slice on the NPU: moving a CPU view to the device re-lays it out as
    # contiguous, so the non-contiguous path would never be exercised.
    backing = torch.arange(64, dtype=torch.int64, device='npu') * 3
    src = backing[::2]  # 32 elements, strided
    index = torch.tensor([31, 0, 15, 15, 7], device='npu')[::2]
    if src.is_contiguous() or index.is_contiguous():
        raise AssertionError('test setup must produce non-contiguous tensors')
    expected = index_select_golden(src.cpu(), index.cpu())
    got = ops_gnn.index_select(src, index)
    if got.device.type != 'npu' or got.dtype != src.dtype:
        raise AssertionError(f'index_select returned {got.device}/{got.dtype}')
    torch.testing.assert_close(got.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize('data_dtype', _FLOAT_DTYPES)
def test_special_values(data_dtype):
    src = torch.tensor([float('nan'), float('inf'), -float('inf'), 0.0, -1.5],
                       dtype=data_dtype)
    index = torch.tensor([0, 1, 2, 3, 4, 0, 2])
    _check(src, index)


def test_large_int32_index():
    generator = torch.Generator().manual_seed(7)
    src = _source(200000, torch.float32)
    index = torch.randint(200000, (150000,), generator=generator, dtype=torch.int32)
    _check(src, index)


def test_deterministic():
    src = _source(1 << 16, torch.float64)
    index = (torch.arange(1 << 15, dtype=torch.int64) * 2) % (1 << 16)
    first = ops_gnn.index_select(src.npu(), index.npu())
    second = ops_gnn.index_select(src.npu(), index.npu())
    torch.testing.assert_close(first.cpu(), second.cpu(), rtol=0, atol=0)


def test_non_default_stream():
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        src = torch.arange(64, dtype=torch.float32, device='npu') * 2
        out = ops_gnn.index_select(src, torch.tensor([5, 1], device='npu'))
    torch.npu.current_stream().wait_stream(stream)
    torch.testing.assert_close(out.cpu(), torch.tensor([10.0, 2.0]), rtol=0, atol=0)


@pytest.mark.parametrize('case', [
    'src_cpu', 'src_not_flat', 'src_bad_dtype', 'index_rank', 'index_bad_dtype',
    'empty_src',
])
def test_rejects_bad_arguments(case):
    src = torch.ones(8, dtype=torch.float32)
    index = torch.tensor([0, 1], dtype=torch.int64)
    src_on_npu = True
    if case == 'src_cpu':
        src_on_npu = False
    elif case == 'src_not_flat':
        src = torch.ones(8, 2, dtype=torch.float32)
    elif case == 'src_bad_dtype':
        src = torch.ones(8, dtype=torch.bfloat16)
    elif case == 'index_rank':
        index = torch.tensor([[0, 1]], dtype=torch.int64)
    elif case == 'index_bad_dtype':
        index = torch.tensor([0.0, 1.0], dtype=torch.float32)
    else:
        src = torch.empty(0, dtype=torch.float32)
    with pytest.raises(RuntimeError, match='index_select'):
        ops_gnn.index_select(src.npu() if src_on_npu else src, index.npu())


@pytest.mark.parametrize('index_dtype', _INDEX_DTYPES)
@pytest.mark.parametrize('bad_index', [-1, 8, 10_000_000])
def test_rejects_out_of_range_index(index_dtype, bad_index):
    src = torch.ones(8, dtype=torch.float32)
    index = torch.tensor([0, bad_index], dtype=index_dtype)
    with pytest.raises(RuntimeError, match='index_select'):
        ops_gnn.index_select(src.npu(), index.npu())


@pytest.mark.parametrize('data_dtype', _DATA_DTYPES)
def test_scalar_overload(data_dtype):
    src = _source(13, data_dtype)
    for position in (0, 12, 5):
        expected = index_select_scalar_golden(src, position)
        got = ops_gnn.index_select_scalar(src.npu(), position)
        if got != expected:
            raise AssertionError(f'scalar select at {position}: {got} != {expected}')


@pytest.mark.parametrize('case', ['negative', 'too_large', 'rank2', 'bad_dtype'])
def test_scalar_rejects_bad_arguments(case):
    src = torch.ones(4, dtype=torch.float32)
    position = 2
    if case == 'negative':
        position = -1
    elif case == 'too_large':
        position = 4
    elif case == 'rank2':
        src = torch.ones(4, 1, dtype=torch.float32)
    else:
        src = torch.ones(4, dtype=torch.int8)
    with pytest.raises(RuntimeError, match='index_select'):
        ops_gnn.index_select_scalar(src.npu(), position)

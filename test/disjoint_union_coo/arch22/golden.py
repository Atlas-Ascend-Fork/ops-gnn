# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU golden of ``disjoint_union_coo`` for the arch22 build (A2/A3).

Independent of the device: everything below uses plain PyTorch on CPU, so the
expected values never come from a device result.
"""

import torch


def disjoint_union_reference(sources, dests, num_rows, num_cols, datas=None):
    """Concatenate COO matrices with cumulative row/column/nnz offsets.

    ``datas[i] is None`` contributes the global edge index of the matrix, which
    mirrors the implicit ``Range(0, nnz)`` DGL uses for COO matrices without an
    explicit data array. The returned data tensor is ``None`` when no matrix
    carries data.
    """
    sources = list(sources)
    dests = list(dests)
    num_rows = list(num_rows)
    num_cols = list(num_cols)
    datas = [None] * len(sources) if datas is None else list(datas)
    if len(dests) != len(sources):
        raise AssertionError("dests and sources differ in length")
    if len(num_rows) != len(sources):
        raise AssertionError("num_rows and sources differ in length")
    if len(num_cols) != len(sources):
        raise AssertionError("num_cols and sources differ in length")
    if len(datas) != len(sources):
        raise AssertionError("datas and sources differ in length")

    has_data = any(data is not None for data in datas)
    out_sources, out_dests, out_datas = [], [], []
    offset_rows = 0
    offset_cols = 0
    offset_edges = 0
    for index, source in enumerate(sources):
        out_sources.append(source + offset_rows)
        out_dests.append(dests[index] + offset_cols)
        if has_data:
            if datas[index] is not None:
                out_datas.append(datas[index] + offset_edges)
            else:
                out_datas.append(
                    torch.arange(offset_edges, offset_edges + source.numel(), dtype=source.dtype))
        offset_rows += num_rows[index]
        offset_cols += num_cols[index]
        offset_edges += source.numel()

    if not sources:
        return None, None, None, 0, 0
    data = torch.cat(out_datas) if has_data else None
    return torch.cat(out_sources), torch.cat(out_dests), data, offset_rows, offset_cols


def assert_close(actual, expected):
    """Exact integer equality; a mismatched dtype or shape is a failure."""
    if actual.dtype != expected.dtype:
        raise AssertionError(f"dtype {actual.dtype} != {expected.dtype}")
    if actual.shape != expected.shape:
        raise AssertionError(f"shape {tuple(actual.shape)} != {tuple(expected.shape)}")
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent CPU reference for COOGetDataAndIndices.

For every query in order, scans the COO list in storage order and keeps every
matching edge. A size-1 query side broadcasts; when data is present and
non-empty it replaces the global edge index.
"""

import torch


def _as_list(value):
    return value.tolist() if torch.is_tensor(value) else list(value)


def _broadcast_plan(row_queries, col_queries):
    row_stride = 0 if len(row_queries) == 1 and len(col_queries) != 1 else 1
    col_stride = 0 if len(col_queries) == 1 and len(row_queries) != 1 else 1
    return row_stride, col_stride, max(len(row_queries), len(col_queries))


def cpu_reference(row, col, rows, cols, data=None):
    """Return the expected (out_rows, out_cols, out_data) as CPU tensors."""
    row_values = _as_list(row)
    col_values = _as_list(col)
    row_queries = _as_list(rows)
    col_queries = _as_list(cols)
    data_values = _as_list(data) if data is not None else None
    if not data_values:
        data_values = None

    row_stride, col_stride, length = _broadcast_plan(row_queries, col_queries)
    lookup = {}
    for edge, (edge_row, edge_col) in enumerate(zip(row_values, col_values)):
        lookup.setdefault((edge_row, edge_col), []).append(edge)
    out_rows = []
    out_cols = []
    out_data = []
    for position in range(length):
        query_row = row_queries[position * row_stride]
        query_col = col_queries[position * col_stride]
        matches = lookup.get((query_row, query_col))
        if matches:
            for edge in matches:
                out_rows.append(query_row)
                out_cols.append(query_col)
                out_data.append(data_values[edge] if data_values is not None else edge)

    dtype = row.dtype if torch.is_tensor(row) else torch.int64
    return (
        torch.tensor(out_rows, dtype=dtype),
        torch.tensor(out_cols, dtype=dtype),
        torch.tensor(out_data, dtype=dtype),
    )

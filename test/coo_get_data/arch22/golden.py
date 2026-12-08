# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent CPU reference for COOGetData.

Scans in storage order (first match wins), keeps -1 on miss, broadcasts a
size-1 query side, and returns the edge index when data is absent or empty.
"""

import torch


def _as_list(value):
    return value.tolist() if torch.is_tensor(value) else list(value)


def _broadcast_plan(row_queries, col_queries):
    row_stride = 0 if len(row_queries) == 1 and len(col_queries) != 1 else 1
    col_stride = 0 if len(col_queries) == 1 and len(row_queries) != 1 else 1
    return row_stride, col_stride, max(len(row_queries), len(col_queries))


def _lookup(row_values, col_values, data_values, query):
    query_row, query_col = query
    for edge, (edge_row, edge_col) in enumerate(zip(row_values, col_values)):
        if edge_row == query_row and edge_col == query_col:
            return data_values[edge] if data_values is not None else edge
    return -1


def cpu_reference(row, col, rows, cols, data=None):
    """Return the expected COOGetData result as a CPU tensor."""
    row_values = _as_list(row)
    col_values = _as_list(col)
    row_queries = _as_list(rows)
    col_queries = _as_list(cols)
    data_values = _as_list(data) if data is not None else None
    if not data_values:
        data_values = None
    row_stride, col_stride, length = _broadcast_plan(row_queries, col_queries)
    result = []
    for position in range(length):
        query = (row_queries[position * row_stride], col_queries[position * col_stride])
        result.append(_lookup(row_values, col_values, data_values, query))
    dtype = row.dtype if torch.is_tensor(row) else torch.int64
    return torch.tensor(result, dtype=dtype)

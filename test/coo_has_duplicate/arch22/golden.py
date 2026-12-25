# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Golden reference for COOHasDuplicate (CPU, torch only)."""

from typing import Tuple

import numpy as np
import torch


def cpu_reference(row: torch.Tensor, col: torch.Tensor) -> bool:
    """Return whether the COO graph contains a repeated (row, col) edge pair.

    Mirrors DGL aten::COOHasDuplicate: insert every (row, col) into a set and
    return True as soon as a pair is seen twice. Works for both int32/int64.
    """
    n = row.numel()
    if n <= 1:
        return False
    r = row.detach().cpu().to(torch.int64).numpy()
    c = col.detach().cpu().to(torch.int64).numpy()
    order = np.lexsort((c, r))
    rs = r[order]
    cs = c[order]
    return bool(np.any((rs[:-1] == rs[1:]) & (cs[:-1] == cs[1:])))


# Atomic cases used to build the 24/24 table (3 edge classes x 2 dtypes x 4
# instances each, exactly as the issue requests).
EDGE_CASES: Tuple[Tuple[str, torch.Tensor, torch.Tensor], ...] = (
    # no duplicates
    ("plain-no-dup", torch.tensor([0, 0, 1, 2, 2]), torch.tensor([1, 2, 0, 0, 1])),
    ("shuffled-no-dup", torch.tensor([2, 0, 1, 2, 0]), torch.tensor([1, 2, 0, 0, 3])),
    ("singleton", torch.tensor([0]), torch.tensor([0])),
    ("empty", torch.tensor([], dtype=torch.long), torch.tensor([], dtype=torch.long)),
    # duplicates
    ("plain-dup", torch.tensor([0, 0, 1, 1]), torch.tensor([1, 1, 0, 0])),
    ("shuffled-dup", torch.tensor([1, 0, 1, 0]), torch.tensor([0, 1, 0, 1])),
    ("three-dup", torch.tensor([4, 4, 4, 4]), torch.tensor([7, 7, 7, 7])),
    ("reverse-order-dup", torch.tensor([1, 0, 1, 0]), torch.tensor([1, 0, 1, 0])),
    # self loops (a duplicate self loop is a duplicate edge pair)
    ("self-loop-dup", torch.tensor([1, 1]), torch.tensor([1, 1])),
    ("self-loop-single", torch.tensor([2]), torch.tensor([2])),
    ("self-loop-no-dup", torch.tensor([1, 2]), torch.tensor([1, 2])),
    ("self-loop-interleave", torch.tensor([1, 0, 1]), torch.tensor([1, 1, 1])),
)


def big_multigraph_row_col(n_nodes: int = 200, base_edges: int = 500,
                           extra_dups: int = 5) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return a large COO (200 nodes, 500 base edges + 5 repeated edges).

    The repeated edges are appended and the whole list is finally shuffled so
    the duplicates are scattered; the result therefore stays a multigraph even
    after reordering.
    """
    torch.manual_seed(0)
    src = torch.randint(0, n_nodes, (base_edges,), dtype=torch.long)
    dst = torch.randint(0, n_nodes, (base_edges,), dtype=torch.long)
    # 5 explicit repeated edges (duplicates of one another)
    dup = torch.zeros((extra_dups, 2), dtype=torch.long) + torch.tensor(
        [37, 11], dtype=torch.long)
    dup = torch.cat([dup, torch.tensor(
        [[5, 5], [5, 6], [5, 7]], dtype=torch.long)])  # self-loop triples
    row = torch.cat([src, dup[:, 0]])
    col = torch.cat([dst, dup[:, 1]])
    perm = torch.randperm(row.numel())
    return row[perm], col[perm]
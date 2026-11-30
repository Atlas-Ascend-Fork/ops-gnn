# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Public COOHasDuplicate API."""

from . import _pybind
from .typing import Tensor


def coo_has_duplicate(row: Tensor, col: Tensor) -> bool:
    """Return whether the COO graph contains a repeated ``(row, col)`` edge pair.

    This backs ``g.is_multigraph`` on NPU: a COO-only graph is a multigraph
    exactly when at least two edges share the same source and destination
    node ids. The computation runs entirely on the NPU through a native
    AscendC LSD counting-sort (two passes) followed by an adjacent equality
    check.

    Args:
        row: NPU int32 or int64 1-D tensor of source node ids, length E.
        col: NPU int32 or int64 1-D tensor of destination node ids, length E,
            same dtype/device/length as ``row``.

    Returns:
        ``True`` when the graph has a repeated (row, col) edge pair,
        ``False`` otherwise.
    """
    return _pybind.coo_has_duplicate(row, col)
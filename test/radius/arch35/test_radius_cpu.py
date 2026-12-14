# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Regression tests for the Arch35 radius CPU reference."""

from pathlib import Path
import runpy

import torch


def test_one_dimensional_queries_keep_their_neighbor_indices():
    radius_cpu = runpy.run_path(Path(__file__).with_name("golden.py"))["radius_cpu"]
    points = torch.tensor([0.0, 1.0, 10.0, 11.0])
    queries = torch.tensor([0.0, 10.0])

    edges = radius_cpu(points, queries, r=1.5)

    expected = torch.tensor([[0, 0, 1, 1], [0, 1, 2, 3]])
    assert torch.equal(edges, expected)

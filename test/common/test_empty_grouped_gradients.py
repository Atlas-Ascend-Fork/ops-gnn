# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import pytest
import torch

from common.grouped_softmax_cases import reference_gradient
from common.grouped_softmax_golden import logsumexp_gradient, std_gradient


@pytest.mark.parametrize("shape,dim,groups", [((0, 3), 0, 4), ((2, 0), -1, 0)])
@pytest.mark.parametrize("operation", ["softmax", "log_softmax", "logsumexp", "std"])
def test_empty_reference_backward(shape, dim, groups, operation):
    source = torch.empty(shape, dtype=torch.float32)
    index = torch.empty(0, dtype=torch.int64)
    if operation in ("softmax", "log_softmax"):
        reference, output = reference_gradient(source, index, dim, groups, log=operation == "log_softmax")
        expected = source.double()
    else:
        fn = logsumexp_gradient if operation == "logsumexp" else std_gradient
        reference, output = fn(source, index, dim, groups)
        output_shape = list(shape)
        output_shape[dim] = groups
        fill = float("-inf") if operation == "logsumexp" else float("nan")
        expected = torch.full(output_shape, fill, dtype=torch.float64)
    torch.testing.assert_close(output, expected, equal_nan=True)
    gradient, = torch.autograd.grad(output, reference, grad_outputs=torch.ones_like(output))
    torch.testing.assert_close(gradient, torch.empty_like(reference))


def test_nonempty_reference_gradient():
    source = torch.tensor([[0.0], [0.0], [2.0]])
    index = torch.tensor([0, 0, 2])
    reference, output = logsumexp_gradient(source, index, 0, 3)
    gradient, = torch.autograd.grad(output, reference, grad_outputs=torch.ones_like(output))
    torch.testing.assert_close(gradient, torch.tensor([[0.5], [0.5], [1.0]], dtype=torch.float64))

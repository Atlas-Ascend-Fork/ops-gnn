# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Torch golden for ``index_select`` with DGL ``aten::IndexSelect`` semantics."""

import torch


def index_select_golden(src, index):
    """Return ``src.reshape(-1)[index]`` as a 1-D tensor."""
    return src.reshape(-1).index_select(0, index.to(torch.long))


def index_select_scalar_golden(src, index):
    """Return the ``index``-th element of the flattened source as a Python scalar."""
    return src.reshape(-1)[index].item()

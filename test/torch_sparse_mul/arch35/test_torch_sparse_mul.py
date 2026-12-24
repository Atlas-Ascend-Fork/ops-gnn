# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Ascend 950 functional contracts for the torch_sparse.mul NPU frontend."""

import os
from pathlib import Path
import runpy

import pytest
import torch
import torch_npu


@pytest.fixture(scope="module", name="device")
def _device():
    index = int(os.environ.get("NPU_DEVICE_ID", "0"))
    torch_npu.npu.set_device(index)
    return torch.device("npu", index)


_SHARED_MUL = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "arch22" / "test_torch_sparse_mul.py"))
globals().update({name: value for name, value in _SHARED_MUL.items()
                  if name.startswith("test_")})

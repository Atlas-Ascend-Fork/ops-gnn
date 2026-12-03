# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU golden reference of ``ops_gnn.spmm_csr_hetero`` on the arch35 build.

The reference is target independent: both kernels implement the same contract and
round once at write-back, so the arch35 suite reuses the arch22 reference.
"""
import runpy
from pathlib import Path

_GOLDEN = runpy.run_path(str(Path(__file__).parents[1] / "arch22" / "golden.py"))

hetero_reference = _GOLDEN["hetero_reference"]
tolerances = _GOLDEN["tolerances"]
check_close = _GOLDEN["check_close"]

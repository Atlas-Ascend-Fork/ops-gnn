# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""A2/A3 (arch22) acceptance tests for ``sample``."""

import importlib.util
from pathlib import Path

import pytest
import torch

_spec = importlib.util.spec_from_file_location(
    "_sample_common_cases_arch22",
    Path(__file__).resolve().parents[1] / "common" / "sample_cases.py")
_common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_common)


class TestSampleContract(_common.SampleContractSuite):
    pass


class TestSampleContexts(_common.SampleContextsSuite):
    pass


class TestSampleValidation(_common.SampleValidationSuite):
    pass


@pytest.mark.usefixtures("npu_api")
class TestSampleLarge:
    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
    @pytest.mark.parametrize("num_neighbors", [7, 8])
    def test_multi_core_rows(self, npu_api, dtype, num_neighbors):
        rowptr, col = _common.golden.make_csr(8192, 65536, dtype, seed=99)
        subset = _common.golden.make_subset(8192, 4096, seed=99).to(dtype)
        actual = _common.run_public(npu_api, rowptr, col, num_neighbors, subset, seed=99)
        _common.assert_exact("multi core", rowptr, col, num_neighbors, actual, subset, 99)

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU reference of the unified SpMM matrix on the arch35 build.

The 950 build exposes one generalized native kernel, so the unified reference is
the arch35 ``spmm`` reference with the arch22 positional convention
``(indptr, indices, x, reduce, op, rhs)``.
"""
import runpy
from pathlib import Path

spmm_reference = runpy.run_path(
    str(Path(__file__).parents[2] / "spmm" / "arch35" / "golden.py")
)["spmm_reference"]


def unified_spmm_reference(indptr, indices, x, *args, **kwargs):
    names = ("reduce", "op", "rhs")
    if len(args) > len(names):
        raise TypeError(
            "unified_spmm_reference accepts at most six positional arguments")
    options = {"reduce": "sum", "op": "copy_lhs", "rhs": None}
    for name, value in zip(names, args):
        if name in kwargs:
            raise TypeError(f"multiple values for argument '{name}'")
        options[name] = value
    unexpected = set(kwargs) - set(names)
    if unexpected:
        name = sorted(unexpected)[0]
        raise TypeError(f"unexpected keyword argument '{name}'")
    options.update(kwargs)
    if options["op"] == "copy_rhs":
        # The public API accepts edge features through either ``x`` or ``rhs``.
        edge = options["rhs"] if options["rhs"] is not None else x
        return spmm_reference(indptr, indices, rhs=edge, op="copy_rhs",
                              reduce=options["reduce"])
    return spmm_reference(indptr, indices, x=x, rhs=options["rhs"],
                          op=options["op"], reduce=options["reduce"])

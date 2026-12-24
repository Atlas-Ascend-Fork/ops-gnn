# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CSRMM NPU benchmark: latency and determinism across problem sizes."""
import argparse
import logging
import os
import time

import torch

LOG = logging.getLogger("csrmm_benchmark")


def make_csr(num_rows, num_cols, degree, dtype, idtype, seed):
    generator = torch.Generator().manual_seed(seed)
    indptr = [0]
    indices = []
    weights = []
    for _ in range(num_rows):
        cols = torch.randint(num_cols, (degree,), generator=generator)
        cols = torch.sort(cols).values
        indices.extend(cols.tolist())
        weights.extend(
            torch.randint(-8, 9, (degree,), generator=generator).tolist())
        indptr.append(len(indices))
    return (torch.tensor(indptr, dtype=idtype),
            torch.tensor(indices, dtype=idtype),
            torch.tensor(weights, dtype=dtype))


def bench(csrmm, m, k, n, degree_a, degree_b, dtype, idtype, warmup, iters):
    a_ptr, a_idx, a_w = make_csr(m, k, degree_a, dtype, idtype, seed=m + k)
    b_ptr, b_idx, b_w = make_csr(k, n, degree_b, dtype, idtype, seed=k + n)
    args = tuple(t.npu() for t in (a_ptr, a_idx, a_w, b_ptr, b_idx, b_w))
    for _ in range(warmup):
        csrmm(*args, num_cols=n)
    torch.npu.synchronize()

    start = time.perf_counter()
    for _ in range(iters):
        out = csrmm(*args, num_cols=n)
    torch.npu.synchronize()
    elapsed = (time.perf_counter() - start) / iters

    ref = csrmm(*args, num_cols=n)
    deterministic = all(
        torch.equal(x.cpu(), y.cpu()) for x, y in zip(out, ref))
    nnz = int(out[0][-1].item())
    LOG.info(
        "m=%d k=%d n=%d deg_a=%d deg_b=%d dtype=%s id=%s  %.3f ms  "
        "out_nnz=%d  deterministic=%s",
        m, k, n, degree_a, degree_b, str(dtype).replace("torch.", ""),
        str(idtype).replace("torch.", ""), elapsed * 1e3, nnz, deterministic)
    return elapsed, deterministic


def main():
    parser = argparse.ArgumentParser(description="CSRMM NPU benchmark")
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--device", type=int,
                        default=int(os.environ.get("NPU_DEVICE_ID", "0")))
    args = parser.parse_args()
    if args.iters <= 0 or args.warmup < 0:
        parser.error("--iters must be positive and --warmup must be nonnegative")

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.npu.set_device(args.device)
    from ops_gnn import csrmm

    configs = [
        (256, 256, 256, 8, 8, torch.float32, torch.int32),
        (1024, 1024, 1024, 8, 8, torch.float32, torch.int32),
        (4096, 4096, 4096, 6, 6, torch.float32, torch.int32),
        (1024, 1024, 1024, 8, 8, torch.float16, torch.int64),
    ]
    for m, k, n, da, db, dtype, idtype in configs:
        bench(csrmm, m, k, n, da, db, dtype, idtype, args.warmup, args.iters)


if __name__ == "__main__":
    main()

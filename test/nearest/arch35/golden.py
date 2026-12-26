# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU-only reference. This module is never imported by ops_gnn."""

import platform
import torch
from scipy.cluster.vq import vq

_IS_X86_HOST = platform.machine().lower() in ("x86_64", "amd64")


def _small_dot_distance(xc, yc):
    n, f = xc.shape
    m = yc.shape[0]
    partial = [torch.zeros((n, m), dtype=torch.float32) for _ in range(16)]
    for r in range(16):
        dot = partial[r]
        for d in range(r, f, 16):
            dot = torch.addcmul(dot, xc[:, d:d + 1], yc[:, d:d + 1].t())
        partial[r] = dot
    q0 = (partial[0] + partial[1]) + (partial[2] + partial[3])
    q1 = (partial[4] + partial[5]) + (partial[6] + partial[7])
    q2 = (partial[8] + partial[9]) + (partial[10] + partial[11])
    q3 = (partial[12] + partial[13]) + (partial[14] + partial[15])
    dist = -2.0 * ((q0 + q1) + (q2 + q3))
    r0 = (n // 4) * 4
    c0 = (m // 4) * 4
    if r0 < n and c0 < m:
        for r in range(8):
            partial[r] = partial[r] + partial[r + 8]
        for r in range(4):
            partial[r] = partial[r] + partial[r + 4]
        d_tail = -2.0 * ((partial[0] + partial[2]) + (partial[1] + partial[3]))
        dist[r0:, c0:] = d_tail[r0:, c0:]
    return dist


def _panel_distance(xc, yc):
    n, f = xc.shape
    m = yc.shape[0]
    dist = torch.zeros((n, m), dtype=torch.float32)
    neg_two = torch.tensor(-2.0, dtype=torch.float32)
    begin_k = 0
    while begin_k < f:
        rem = f - begin_k
        count = 448 if rem >= 896 else ((rem + 1) // 2 if rem > 448 else rem)
        dot = torch.zeros((n, m), dtype=torch.float32)
        for d in range(begin_k, begin_k + count):
            dot = torch.addcmul(dot, xc[:, d:d + 1], yc[:, d:d + 1].t())
        dist = torch.addcmul(dist, dot, neg_two)
        begin_k += count
    return dist


def _nearest_panel_batch(xc, yc):
    n, f = xc.shape
    m = yc.shape[0]
    nx = torch.zeros(n, dtype=torch.float32)
    ny = torch.zeros(m, dtype=torch.float32)
    for d in range(f):
        nx = nx + xc[:, d] * xc[:, d]
        ny = ny + yc[:, d] * yc[:, d]
    pairs = n * m
    if f >= 32 and pairs <= 1200 and pairs * f <= 1000000:
        dist = _small_dot_distance(xc, yc)
    else:
        dist = _panel_distance(xc, yc)
    return ((dist + nx.unsqueeze(1)) + ny.unsqueeze(0)).argmin(dim=1)


def nearest_scipy(x, y, batch_x=None, batch_y=None):
    """Run scipy vq on FP32 coordinates independently inside each batch.

    Preserve each complete batch: splitting either axis can change BLAS
    dispatch and FP32 rounding, hence the integer reference itself. The
    largest task shape requires about 4 GiB for scipy's distance workspace.
    """
    x = x.detach().cpu().float()
    y = y.detach().cpu().float()
    x = x.reshape(-1, 1) if x.ndim == 1 else x
    y = y.reshape(-1, 1) if y.ndim == 1 else y
    n, m = x.size(0), y.size(0)
    out = torch.empty(n, dtype=torch.long)
    if not n:
        return out
    bx = torch.zeros(n, dtype=torch.long) if batch_x is None else batch_x.cpu()
    by = torch.zeros(m, dtype=torch.long) if batch_y is None else batch_y.cpu()
    f = x.size(1)
    for label in bx.unique_consecutive():
        ix = (bx == label).nonzero().flatten()
        iy = (by == label).nonzero().flatten()
        if not _IS_X86_HOST and f >= 5 and ix.numel() * iy.numel() <= 20000:
            codes = _nearest_panel_batch(x[ix], y[iy])
            out[ix] = iy[codes]
        else:
            codebook = y[iy].numpy()
            codes = vq(x[ix].numpy(), codebook)[0]
            out[ix] = iy[torch.from_numpy(codes).long()]
    return out


def nearest_golden(x, y, batch_x=None, batch_y=None):
    """Use the task-text CPU/scipy reference for both input dtypes (issue #1)."""
    return nearest_scipy(x, y, batch_x, batch_y)


def original_attachment_cpu(x, y):
    """Original attachment oracle, only for regression counterexamples."""
    xc = x.cpu()
    yc = y.cpu()
    if xc.dim() == 1:
        xc = xc.view(-1, 1)
    if yc.dim() == 1:
        yc = yc.view(-1, 1)
    point_count = xc.size(0)
    thread_count = 1024
    out = torch.empty(point_count, dtype=torch.long)
    for i in range(point_count):
        dist = torch.zeros(yc.size(0), dtype=xc.dtype)
        for d in range(xc.size(1)):
            diff = yc[:, d] - xc[i, d]
            dist += diff * diff
        cand = (dist == dist.min()).nonzero().flatten()
        if cand.numel() > 1:
            r = cand % thread_count
            t = cand // thread_count
            key = r * (t.max() + 1) + t
            out[i] = cand[torch.argmin(key)]
        else:
            out[i] = cand[0]
    return out

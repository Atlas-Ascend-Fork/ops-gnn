<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# neighbor_sampler 算子设计

## 目标与语义

`ops_gnn.neighbor_sampler` 对齐 PyTorch Geometric 的
`torch.ops.pyg.neighbor_sample`（`torch_geometric.sampler.NeighborSampler` 的底层原语），
提供同构图多跳邻居采样。输入 `(rowptr, col)` 为 CSR 邻接表，`seed` 为种子节点，
`num_neighbors` 给出每一跳的 fanout；输出采样后的本地子图边 `(row, col)`、本地到全局
节点映射 `node`、可选原图边号 `edge_id`，以及每一跳采样的节点/边计数。

- 无放回采样使用水库采样，有放回使用等概率重复采样；`-1` 表示保留整行邻居。
- 可选 `edge_weight` 按正权重比例采样（有放回用 CDF 逆变换，无放回按剩余权重的 CDF 逐次抽取）。内核按行最大值缩放权重，避免有限大权重求和溢出；FP64 权重在 Host 按行最大值以 double 精度归一化后转 FP32，避免极小正权重下溢。无放回且 `count < population` 时严格输出 `count` 条不重复边，正权重耗尽后由零权重边补足；有放回时零权重边不参与。
- 可选 `node_time` / `edge_time` 按时间约束过滤邻居（要求 `disjoint=True` 且邻接表按时间排序），
  支持 `uniform` 与 `last` 策略。
- `disjoint=True` 为每个种子生成独立子图，节点输出为 `(batch_id, node_id)` 对。
- `csc=True` 仅交换输出边端点方向；`return_edge_id=False` 省略原图边号。

## 架构与实现

仅实现 Ascend A2/A3（`arch22` / `dav-2201`）：

- `csrc/npu/neighbor_sampler/op_host/neighbor_sampler.cpp`：执行参数/图/种子/可选张量校验，
  计算安全的输出上界并分配缓冲区，在当前 NPU stream 上启动单 AIV 内核，随后读取每跳计数并
  裁剪出精确输出。
- `csrc/npu/neighbor_sampler/op_kernel/arch22/neighbor_sampler_kernel.h`：逐跳遍历 frontier，
  为每个中心节点采样边，按首次出现顺序把邻居映射为稠密本地编号；`mapper` 记录全局节点/边到
  本地编号的映射。单块顺序执行保证节点插入顺序和随机结果稳定，不受并行时序影响。
- 随机数使用 xorshift32，按 `rng_seed`、跳数与 frontier 位置派生每个中心节点的独立状态，
  相同输入与 `rng_seed` 可复现。
- 输出先按上界分配，内核写出实际计数后 Host 同步读取并按计数裁剪，输出张量 dtype/device
  与输入索引一致。

## 验证

测试位于 `test/neighbor_sampler/arch22/`：

- `golden.py`：Python 参考实现（与内核相同的采样与遍历语义）及不依赖 RNG 的语义不变量检查。
- `test_neighbor_sampler.py`：覆盖 int32/int64、多跳、有/无放回、`csc`、`disjoint`、权重、
  节点/边时间采样、重复种子、空图/空种子/零跳、非连续输入与非法参数。
- `benchmark_neighbor_sampler.py`：随机图的端到端延迟基准。

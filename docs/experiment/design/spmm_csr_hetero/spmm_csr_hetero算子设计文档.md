# spmm_csr_hetero 算子设计文档

## 1. 背景

异构图消息传递（RGCN、HAN、HGT、多关系风控图等）在 DGL 中由
`SpMMCsrHetero` 承担：一次调用按关系（etype）分别执行 CSR 稀疏×稠密聚合。
ops-gnn 原有的 `spmm`/`bspmm` 只覆盖单关系 CSR，调用方只能按关系循环调用，
关系数为 R 时产生 R 次 host 往返、R 次 kernel launch 与 R 份参数校验。

`spmm_csr_hetero` 把全部关系拼接到同一组扁平张量中，一次 launch 完成聚合，
并提供与 DGL 列表风格一致的薄封装 `spmm_csr_hetero_list`。

## 2. 接口与索引约定

```python
ops_gnn.spmm_csr_hetero(
    indptr, indices, x=None, *, rel_ptr, dst_ptr, node_ptr, rel_src_type,
    op="copy_lhs", reduce="sum", out=None, rhs=None, empty_value=None)
```

- `indptr`：按关系拼接的 CSR 指针，第 r 条关系占 `dst_cnt_r + 1` 项，整段为
  局部偏移：`indptr[rel_ptr[r]] == 0`，块尾等于该关系的边数，块内单调不减；
- `indices`：与 `indptr` 对应的源节点 id，取值是**关系源节点类型内部**的局部 id；
- `rel_ptr`：`R + 1` 个边界，关系 r 在 `indices` 中的边窗口起点
  （`rel_ptr[-1] == indices.numel()`）；
- `dst_ptr`：`R + 1` 个边界，关系 r 的输出行为 `out[dst_ptr[r]:dst_ptr[r+1]]`；
  关系 r 的 CSR 指针块位于 `indptr[dst_ptr[r] + r : dst_ptr[r+1] + r]`；
- `node_ptr`：`T + 1` 个节点类型行偏移，`node_ptr[-1] == x.size(0)`；
- `rel_src_type`：长度 R，关系的源节点类型 id。

内核读取源行的规则：

```text
indptr_block      = dst_ptr[r] + r
global_source_row = node_ptr[rel_src_type[r]] + indices[e]
global_edge       = rel_ptr[r] + local_edge
```

因此调用方不需要手工平移索引，也不会因为关系数增加而增加 host 侧索引搬移。
`op`/`reduce`/`out`/`empty_value` 与 `spmm` 完全一致；`copy_rhs` 通过 `rhs`
传边特征，二元消息同时使用 `x` 与 `rhs`。

## 3. Host 流程

1. 校验特征与六个索引数组的 device、dtype、维度，索引数组共用同一 dtype。
2. 把 `indptr` 与 `rel_ptr`/`dst_ptr`/`node_ptr`/`rel_src_type` 合成一次设备往返
   取回 host（读取边 id 时连同 id 的全局最小值、最大值一起带回），随后在 host 上校验
   单调性、边界计数和 `indptr.numel() == rows + R`。
3. CSR 结构在 host 上判定：每个关系块起始为 0、末尾等于该关系的边数且单调不减，局部
   id 落在对应源节点类型的范围内。源节点类型大小一致时一次全局区间即可判定，否则按
   关系窗口分别归约并合成一次设备往返；失败时直接给出对应的具体原因。
4. 由 `dst_ptr[-1]`、特征宽度和 `op`/`reduce` 组装 `SpmmCsrHeteroTiling`，与各指针、
   `indexType`/`dtype` 一起下发。
5. 只发起一次 `SpmmCsrHeteroLaunch`，返回 `[rows, F]`（一维特征时为 `[rows]`）。

arch22 额外计算 UB 预算并拒绝超宽特征；`min`/`max` 时用已有
`CachedHasNan` 缓存判断是否需要 NaN 修复。

## 4. arch22 内核

- 每个 block 负责输出行的一段连续区间；行按关系有序，因此 block 只需维护一个
  关系游标，越过 `dst_ptr[relation + 1]` 时前进，不重复扫描边界；
- 行 `i` 在关系 r 内的边区间为
  `indptr[dst_ptr[r] + r + i : dst_ptr[r] + r + i + 1]`，边长即聚合度数；
- 特征按行搬入 UB：float16 先扩到 float32，二元消息在 float32 上计算一次并
  舍入回内核 dtype，归约在 float32 累加器上进行，最终一次性写回；
- `sum`/`mean` 走向量 `Add`，`min`/`max` 走向量 `Min`/`Max`，`mean` 在核内
  除以度数，与同构 `spmm` 的归一位置一致；
- 向量 `Min`/`Max` 不传播 NaN，`hasNan` 为真时在归约后按元素重算消息并回填
  NaN，和同构内核的修复口径一致；
- 空关系不产生 block 工作；空行走 `empty_value`（`max`/`min`）或 0。

## 5. arch35 内核

- 一个 SIMT 线程负责一个输出元素 `(row, batch, feature)`；
- 线程用 `dst_ptr` 上的二分查找定位关系（R 通常不超过几十），随后按
  `rel_ptr` 得到边窗口，读取 `node_ptr[rel_src_type[r]] + indices[e]`；
- 消息与累加器统一使用 float32，float16 输入在写回时舍入一次；
- `min`/`max` 的 NaN 语义在逐元素比较中直接实现，不需要额外修复 pass；
- VF 参数预算：9 个 64 位指针占 18 个字，`SpmmCsrHeteroTiling` 控制在 10 个字
  （40 字节）以内，静态断言保证不超过 28 个 32 位参数槽。

## 6. 边界与错误

| 场景 | 行为 |
| --- | --- |
| R = 1 | 与同构 `spmm` 走同一段语义；float32 下结果逐位一致，float16 按 fp32 累加口径 |
| 空关系（`dst_cnt == 0`） | 不发射计算，输出段长度为 0 |
| 空行 | `sum`/`mean` 写 0；`max`/`min` 写 `empty_value` |
| 重复边 | 按出现次序累加，不做去重 |
| `F = 0` | 直接返回空特征维的输出 |
| 非连续输入 | Host 取 `.contiguous()` 后下发 |
| int32 / int64 | 同一 dtype 直接下发，不做全局窄化 |
| 局部 id 越界、`rel_src_type` 越界、指针非单调、块边界不符 | 抛出带具体原因的 `RuntimeError` |
| autograd | 不支持，前向 only（与 DGL `gspmm` 一致） |

## 7. 测试与性能口径

- `test/spmm_csr_hetero/arch22` 与 `arch35` 共用同一套 `golden.py` 和用例：
  R ∈ {1, 2, 8, 32}、空关系、空行、重复边、F ∈ {1, 7, 64}、
  int32/int64、非连续输入、全部 op × reduce、`out` 与非法输入；
- 精度：float32 `max_abs <= 1e-5`，float16 走混合容差，`min`/`max` 精确比对；
- 性能 baseline 为「Python 按关系循环调用 `ops_gnn.spmm`」，报告分段内核端到端
  耗时与 baseline 的比值；两个平台分别记录，不混合统计。

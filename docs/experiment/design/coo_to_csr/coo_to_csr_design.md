# coo_to_csr 算子设计

## 功能与接口

```python
ops_gnn.coo_to_csr(row, col, num_rows, data=None) -> (indptr, indices, data)
```

把 COO 边表按行分组为 CSR，语义对齐 DGL `COOToCSR`：

- `row`/`col` 为等长一维 `int32`/`int64` 张量，`row` 的每个取值落在 `[0, num_rows)`；
- `indptr` 长度 `num_rows + 1`，`indices` 与 `data` 长度等于边数 `E`；
- `data` 省略时输出数据是每条边的全局编号，给出时按同一置换搬移；
- 同一行的边保持输入先后顺序（稳定），重复边不合并，空行不占位；
- 结果只由输入决定，与 AIV 核数、分块方式无关，可逐位比较。

`num_rows` 上限为 `uint32` 可寻址范围；`int32` 输入额外要求 `E <= INT32_MAX`。
行号越界不做逐边校验，而是由 `indptr` 末项与 `E` 比对兜底：计数少一条即报
`RuntimeError`，不产生越界写。

## 数值语义

转换等价于对 `row` 做稳定计数排序：先按行累计直方图并做独占前缀和得到
`indptr`，再按全局边序把每条边放到所属行的下一个空位。两步都只做整数加减和
搬移，不涉及浮点，因此输出与 CPU 参考逐位一致。

`row` 是行号而不是排序键，因此不需要比较大小，也不需要按 `num_rows` 建桶：
计数直方图只覆盖当前处理的行区间，前缀和从上一段的末值继续。

调用不是纯异步：前缀和在 Host 完成，scatter 是最后一次设备操作，返回前会等待
设备完成，保证调用方的 COO 数组在算子返回后可以安全释放。

## Host 流程

1. 校验 device、dtype、长度、`num_rows` 范围，非连续输入在当前 stream 上连续化；
2. 查询当前 AIV 核数与 UB 容量，按两个 pass 各自的工作集规划 band；
3. count pass 逐 band 下发，等待该 band 完成，回读直方图并在 Host 做独占前缀和，
   得到整表 `indptr` 并上传；
4. scatter pass 逐 band 下发，全部入队后同步一次；
5. 返回 `(indptr, indices, data)`。

两个 pass 的 band 分开规划：count 的约束是每 block 的 UB 直方图，scatter 的约束
是 lane 游标工作区，二者容量不同，共用一个 band 会让其中一个明显偏小。每个 band
在设备上拥有独立的行切分表，相邻 band 的 launch 不会争用同一缓冲区。

## arch22 内核（A2/A3，dav-2201）

两遍都用 `DataCopyPad` 流式搬入 UB：

- count：每个 AIV 独占一段行区间，边按块流式扫描，命中本区间的行号在 UB 直方图上
  累加；同时输出本区间的最小/最大行号，供 Host 校验行区间归属；
- scatter：每个 AIV 独占同一段行区间，按全局边序扫描，把 `col`/`data` 放到
  `indptr` 给出的行内游标上。一个区间只由一个 AIV 写，所以行内顺序天然稳定；
- band 大小由 UB 预算决定，直方图与 scatter 游标都要放得下。

## arch35 内核（950，dav-3510）

arch35 用 SIMT 计数排序，不再复用 arch22 的内核头文件；共享的 tiling 结构与
launch 声明放在 `op_kernel/common/`，两个架构各自实现。

### count

- 每个 block 独占 band 内一段行区间，行区间互不重叠且铺满整个 band；
- 直方图放在 UB，由 `TBuf<VECCALC>` 分配后把物理地址交给 SIMT 向量函数；
- block 内所有线程按本 block 的线程数步进，扫描整条边表，只统计落在本区间内的
  行号，用 UB 原子加累加；
- 统计完成后按区间写回 `counts`，因此 `counts` 不需要预先清零，也不使用任何 GM
  原子；
- 每 block 的行数上限是 `COO_TO_CSR_SIMT_COUNT_ROWS = 2048`：SIMT 向量函数可寻址
  的 UB 窗口远小于整个 UB（每线程栈占去其余部分），实测 16 KB 直方图会触发设备
  异常，8 KB 稳定；
- 行数超过 `2048 × blocks` 时按 band 重放，Host 逐 band 做前缀和。

min/max 归约只为 arch22 的行区间校验服务，arch35 的分块由 Host 直接给出，因此
count 内核只写"空区间"哨兵，Host 跳过这些项。

### scatter

- 每个 block 独占一段行区间；block 内每条 lane 拥有边表的一段连续切片；
- lane 先把自己的切片按行计数到私有游标向量（`laneSplit` 的每 lane 一段），
  再按 lane 顺序把计数前缀化成"每 lane 每行的起始位置"，然后重放自己的切片，
  顺序写入 `outIndices`/`outData`；
- 一条行可能被多条 lane 命中，但写入位置按 lane 序拼接，等价于全局边序，因此
  行内稳定；lane 之间不共享游标，也就不需要跨 lane 原子或额外排序；
- lane 游标工作区按 `COO_TO_CSR_SIMT_LANE_BYTES = 128 MB` 预算分配一次：band 内
  行数为 `128 MB / (32 lanes × sizeof(IdT))`，`int64` 时约 52 万行；各 band 的
  scatter 在同一 stream 上串行执行，单块 `32 × rowsPerBand` 的 slab 按 band 复用，
  band 开始时先清零自己的行区间，工作区总量与总行数无关；
- 每个 block 都要过滤整条边表，因此 block 数取 AIV 核数（64）而不是更小的网格：
  实测 16 block 的 scatter 比 64 block 慢一倍。

### 与全局原子计数的取舍

计数也可以让每个 block 处理一段边、用 GM 原子加汇总到整表直方图，边只读一次，
但需要一次 `numRows` 的清零，且热点行会在多个 block 间竞争同一个计数器。实测
该方案在 100k 行/1M 边为 32.8 ms、300k 行/2M 边为 124 ms，均慢于行区间直方图的
20.3 ms 与 45.7 ms，因此 arch35 采用行区间直方图。

## 复杂度与存储

设边数 `E`、行数 `R`、`c = 2048`：

- count 的边读取总量约为 `ceil(R / (c × blocks)) × blocks × E ≈ R × E / c`；
- scatter 每个 band 把边表读 `blocks` 遍，band 数为 `ceil(R / laneRows)`；
- Host 前缀和为 `O(R)`，直方图回读与 `indptr` 上传各 `O(R)`。

额外存储：`counts` 为 `4R` 字节；lane 游标工作区固定不超过 128 MB（`int64`、
32 lane），各 band 复用同一 slab；行切分表为每个 band `(blocks + 1)` 项；输出为
`O(R + E)`。工作区随调用释放，不驻留。

## 测试与兼容性

测试位于 `test/coo_to_csr/{arch22,arch35}/`，每个目录只有 `golden.py`、
`test_coo_to_csr.py`、`benchmark_coo_to_csr.py`。golden 是独立的 CPU 实现（稳定
`argsort` + `bincount`），不导入 `ops_gnn`。

arch35 的三个文件只是对 arch22 同名模块的再导出：算子契约与参考实现都与架构无关，
用例与测量循环共用一份，避免两份几乎相同的代码随平台漂移。

功能测试覆盖：空输入、单行、单边、全同行为（含大量重复边）、单调/逆序行号、
宽表少边、band 边界（2048 的整数倍与两侧）、int32/int64、`data` 有/无、非连续
输入、输出元信息、确定性、空行占比高、越界行号报错、参数校验。

950（`Ascend950DT_9582`，CANN 9.2.1，torch 2.9.1+cpu）实测 44 项功能用例全部通过，
基准每次 10 个样本取中位数、重复 4 次再取中位数：

| 行数 | 边数 | ops-gnn (ms) | torch 组合 (ms) |
| ---: | ---: | ---: | ---: |
| 10,000 | 100,000 | 3.12 | 0.30 |
| 100,000 | 1,000,000 | 20.39 | 0.72 |
| 300,000 | 2,000,000 | 45.35 | 1.07 |
| 1,000,000 | 5,000,000 | 250.06 | 2.76 |

`torch 组合` 是 `scatter_add_` + `cumsum` + 稳定 `argsort` + `gather` 的等价实现。
该主机未安装 DGL，基准表里 DGL 两列输出 `-`；1M 行/5M 边一例单独用 CPU golden
逐位校验 `indptr`/`indices`/`data`，三者一致。组合实现更快的原因是 950 上
int 稳定排序走 AiCpu，且只需一遍边表；本算子的 count 与 scatter 都要按 block
重扫边表，这是行区间分块换取"无 GM 原子、无清零、结果稳定"的代价。

arch22 的数据在 A2（910B3）上采集：1M 行/5M 边 568.8 ms，同机 DGL 原生
3530.6 ms。两平台数据分别采集、分别记录，不混合统计。

未覆盖：图对象与 `row_sorted`/`col_sorted` 标志（不跟踪，交由调用方维护）、
反向（整数索引无梯度）。

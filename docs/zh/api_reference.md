<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# ops-gnn API文档和使用示例

本文档提供 ops-gnn 库的详细 API 接口说明，包括算子签名、参数说明、返回值和使用示例。

## 一、类型定义

### Tensor

```python
import torch
Tensor = torch.Tensor
```

NPU 设备上的 Tensor，由 PyTorch 管理内存。

### OptTensor

```python
from typing import Optional
OptTensor = Optional[torch.Tensor]
```

可选 Tensor 类型，用于可能有默认值的可选参数。`None` 在 pybind 层显式表示“未提供”；合法的空 Tensor 仍按真实 `out` 参数处理。

---

## 二、核心算子API

### nearest — 同 batch 最近邻索引

```python
def nearest(x: Tensor, y: Tensor,
            batch_x: Optional[Tensor] = None,
            batch_y: Optional[Tensor] = None) -> Tensor:
```

Ascend A2/A3（arch22 / `dav-2201`）与 Ascend 950（arch35）上为每个x点返回同batch最近y点的全局int64索引，输出形状[N]。x/y为同一NPU、相同float16或float32 dtype的[N,F]/[M,F]；一维输入按F=1处理。两种dtype提升到FP32计算，等距选最小全局y下标。

可选batch为同设备int64的一维非负非降序标签，长度分别为N/M；两侧非空标签集合须一致，省略的一侧视为batch 0。不合法batch抛ValueError。支持非连续输入；未传batch的空x返回空输出，非空x配空y报错。NaN/Inf坐标及F=0不支持。

```python
import torch
import ops_gnn

x = torch.tensor([[0., 0., 0.], [9., 0., 0.]], device="npu")
y = torch.tensor([[1., 0., 0.], [10., 0., 0.]], device="npu")
indices = ops_gnn.nearest(x, y)  # tensor([0, 1], device='npu:0')
```

NPU使用按架构分派的独立Ascend C内核（`arch35` 与 `arch22` / `dav-2201` 分别编译对应内核并通过 `torch.ops.torch_cluster.nearest` 分派，均在 Python 入口 `ops_gnn.nearest` 导出）；无CPU/scipy回退或梯度。N、M、F各不超过INT32_MAX，实际规模受内存限制。公共API校验包含同步，内核使用当前NPU stream；已安装torch_cluster时应先导入该包，由其提供schema。

精度参考固定为SciPy 1.18.0 / OpenBLAS 0.3.31.dev SkylakeX（该 SciPy 版本要求 Python ≥3.12）。不同CPU、BLAS或矩阵切分可能改变极近候选的整数标杆；极大FP32坐标导致中间距离溢出的精度不作保证。

测试位于`test/nearest/arch35/`与`test/nearest/arch22/`（arch22 单元测试为 `test/nearest/arch22/test_nearest.py`），arch35 分为两项并共用参考辅助文件`golden.py`：

- 功能测试：`test_nearest.py`，共338项，包含任务书附件的42项用例，以及功能、FP16、验收日志重建、108项数值压力和4项参考语义回归等296项补充用例。沿用本PR现有的参考计算和断言；最初9项失败场景由任务形状及跨1024平局用例覆盖。
- 性能测试：`benchmark_nearest.py`，18组形状×2 dtype，每点预热20次、计时100次，覆盖完整Python接口，要求标杆耗时/NPU耗时不低于0.45，并严格比较全部输出下标。

完成仓库构建并激活CANN和Python环境后，在仓库根目录执行（安装参考依赖 `scipy==1.18.0` 需要 Python ≥3.12）：

```bash
python -m pip install scipy==1.18.0 pytest
export NPU_DEVICE_ID=0
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
python -m pytest test/nearest/arch35/test_nearest.py -v
python test/nearest/arch35/benchmark_nearest.py --warmup 20 --iter 100
```

测试使用`torch.equal`比较int64下标。性能结果默认写入本地`artifacts/nearest/`，不提交仓库。CPU参考不切分batch，最大性能形状临时矩阵约4 GiB，建议至少8 GiB可用内存；请顺序执行NPU测试。

---

### segment_max_csr — CSR 分段最大值

本节描述提供旧入口的 Ascend 950 构建中，`int32` 指针仅返回值的路径。
`segment_max_csr` 使用 `out=`，历史关键字 `optional_out=` 可通过
`segment_max_csr_legacy` 使用。`int64` 指针算子族见下方
[`segment_csr`](#segment_csr--int64-csr-分段归约算子族)；两条路径的空段和返回值约定不同。

**函数签名：**

```python
def segment_max_csr(
    src: Tensor,
    indptr: Tensor,
    out: Optional[Tensor] = None,
) -> Tensor:
```

**参数说明：**

| 参数 | 类型 | 输入/输出 | 说明 |
|------|------|------|------|
| src | Tensor | 输入 | 输入数据 Tensor，必须位于 NPU 设备 |
| indptr | Tensor | 输入 | CSR 格式的索引指针 Tensor，dtype 必须为 `torch.int32`，必须位于 NPU 设备。最后一维的长度 - 1 决定分段数量 |
| out | Optional[Tensor] | 输入 | 位于 NPU 的可选 Tensor。若提供，对应位置的值也参与每个分段的最大值归约。 |

**返回值说明：**

返回一个新的 Tensor，dtype 与 `src` 相同。形状与 `src` 相同，但 `indptr` 最后一维对应的维度被缩减为 `nSegments = indptr_last_dim - 1`。

**功能说明：**

沿 CSR 格式的 `indptr` 指定的维度对 `src` 进行分段最大值规约。对于每个分段 `[indptr[seg], indptr[seg+1])`，计算该分段内所有元素的最大值。支持多维广播：当 `indptr` 的维度低于 `src` 时，沿对应的维度广播 indptr。

**实现架构：**

- **Kernel 模式**：Kernel 类模式（TPipe + Buffer + Event），4 文件实现
- **数据搬移**：DataCopy + 双缓冲流水线（MTE2 ↔ VECCALC ↔ MTE3）
- **Tiling**：`SegmentMaxCsrTilingData` 结构体，包含分块参数（coreDataNum、KloopTime、ALIGN_NUM 等）
- **多 AIV 核并行**：按 `E_1`（广播维度）均匀分配到各 AIV 核，每核独立处理

**调用链：**

```text
ops_gnn.segment_max_csr(src, indptr, out=out)
    → segment_max_csr_legacy(src, indptr, optional_out=out)
        → _pybind.segment_max_csr()           # PyTorch 绑定
            → segment_max_csr()                # Host 端：维度解析、Tiling 填充、dtype 分发
                → LaunchSegmentMaxCsrKernel<T>()  # Kernel Launch：获取 AIV 核数、<<<>>> 启动
                    → segment_max_csr_kernel<T>   # Device 端：Init → Process → Compute 流水线
```

**支持的 dtype：**

| dtype | 对应 fill 值（空 segment） |
|-------|--------------------------|
| `torch.float32` | `-3.4028235e+38`（-FLT_MAX） |
| `torch.float16` | `-inf` |
| `torch.int32` | `-2147483648`（INT32_MIN） |
| `torch.int16` | `-32768`（INT16_MIN） |

**注意事项：**

- `indptr` 的 dtype 必须为 `torch.int32`
- `indptr` 的值必须是非递减的（即 `indptr[seg] <= indptr[seg+1]`）
- 空分段（`indptr[seg] == indptr[seg+1]`）在省略 `out` 时填充对应 dtype 的最小值，提供 `out` 时拷贝其对应位置的值。
- 支持广播：1D indptr 可广播到多个 batch（`indptr.view(1, -1)`）
- 输入必须位于 NPU 设备（`device='npu'`）

**使用示例：**

#### 基本用法 — 1D indptr

```python
import torch
import os
import ops_gnn

device_id = int(os.environ.get("NPU_DEVICE_ID", 0))
torch.npu.set_device(device_id)
torch.manual_seed(42)

# 创建输入数据
# src shape: (4, 2)，4 个"行"，每行 2 个元素
src = torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=torch.float32, device='npu')
# indptr: [0, 2, 4] 表示第 0 个分段取 src[0:2]，第 1 个取 src[2:4]
indptr = torch.tensor([0, 2, 4], dtype=torch.int32, device='npu')

result = ops_gnn.segment_max_csr(src, indptr)
# result = [[3, 4], [7, 8]]  — shape: (2, 2)
#           分段0: max(src[0:2])  分段1: max(src[2:4])
```

#### 不同 dtype

```python
# float16
src = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float16, device='npu')
indptr = torch.tensor([0, 2], dtype=torch.int32, device='npu')
result = ops_gnn.segment_max_csr(src, indptr)

# int32
src = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32, device='npu')
indptr = torch.tensor([0, 2], dtype=torch.int32, device='npu')
result = ops_gnn.segment_max_csr(src, indptr)
```

#### 空 segment

```python
src = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32, device='npu')
# indptr: [0, 0, 2] — 第 0 个分段是空的，第 1 个取 src[0:2]
indptr = torch.tensor([0, 0, 2], dtype=torch.int32, device='npu')

result = ops_gnn.segment_max_csr(src, indptr)
# result[0] = [-3.4028235e+38, -3.4028235e+38]  — 空分段填充 float32 最小有限值（-FLT_MAX）
# result[1] = [3, 4]        — src[0:2] 的最大值
```

#### 通过 out 提供初始值

```python
src = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32, device='npu')
indptr = torch.tensor([0, 2], dtype=torch.int32, device='npu')
out = torch.tensor([[10, 20]], dtype=torch.float32, device='npu')

result = ops_gnn.segment_max_csr(src, indptr, out=out)
# result = [[10, 20]]
```

#### 2D indptr（每 batch 不同分段）

```python
src = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.float32, device='npu')
# 2D indptr: batch 0 用 [0, 2, 4]，batch 1 用 [0, 1, 3]
indptr = torch.tensor([[0, 2, 4], [0, 1, 3]], dtype=torch.int32, device='npu')

result = ops_gnn.segment_max_csr(src, indptr)
# result = [[2, 4],    — batch 0: seg0=src[0:2], seg1=src[2:4]
#           [5, 7]]    — batch 1: seg0=src[0:1], seg1=src[1:3]]
```

#### indptr 广播

```python
src = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.float32, device='npu')
# 1D indptr，view 成 (1, -1) 后广播到两个 batch
indptr = torch.tensor([0, 2, 4], dtype=torch.int32, device='npu').view(1, -1)

result = ops_gnn.segment_max_csr(src, indptr)
# result = [[2, 4],    — batch 0: seg0=src[0:2], seg1=src[2:4]
#           [6, 8]]    — batch 1: 同上分段
```

#### 复杂形状（3D src + 2D indptr）

```python
src = torch.randn(3, 8, 16, dtype=torch.float32, device='npu')
indptr = torch.tensor([[0, 4, 8]], dtype=torch.int32, device='npu')

result = ops_gnn.segment_max_csr(src, indptr)
# result shape: (3, 2, 16) — indptr 的最后一维从 3→2，其他维度不变
```

---

### segment_csr — int64 CSR 分段归约算子族

Ascend A2 / arch22 与 Ascend 950 / arch35 上按 CSR 行指针做确定性分段归约，支持 `sum`、`add`、
`mean`、`min`、`max`。归约维度为 `indptr.dim() - 1`，输出该维长度为
`indptr.size(-1) - 1`。每个输出由一个处理单元写回，不使用全局原子累加。

```python
segment_csr(src, indptr, out=None, reduce="sum")  # 仅返回值 Tensor
segment_sum_csr(src, indptr, out=None)            # Tensor
segment_add_csr(src, indptr, out=None)            # Tensor
segment_mean_csr(src, indptr, out=None)           # Tensor
segment_min_csr(src, indptr, out=None)            # (values, indices)
segment_max_csr(src, indptr, out=None)            # int64 indptr: (values, indices)
```

| 参数 | 约束 |
| --- | --- |
| `src` | NPU 张量；支持 float16、float32、bfloat16、int8、uint8、int32、int64 |
| `indptr` | 同设备 `int64` 张量；最后一维非降序，边界在归约维范围内；前导维可向 `src` 广播 |
| `out` | 可选，同设备、同 dtype、匹配输出形状；支持非连续视图 |
| `reduce` | 仅通用接口使用；不支持 `mul`，无 `dim_size` 参数 |

`min/max` 的 `indices` 为首次极值在输入归约维中的 `int64` 位置；空段值为零，
索引为输入归约维长度。空 `src` 且提供 `out` 时保留已有输出。
整数 `mean` 先按源 dtype 转换和及段长，再向零截断整数除法；浮点
`mean` 保留和及段长的舍入顺序。`int8/uint8` 段长转换为零时返回零。
A2 浮点 `mean` 使用完整 uint64 段长，超过 `INT32_MAX` 时不会复现 CPU
计数截断后回退为 1 的行为；FP16/BF16 仍保留源类型舍入及溢出规则。
A2 在归约前拒绝非法指针；非空 src 覆盖 out，非连续 out 写回原视图并返回同一对象。
A2 极值按 CPU 工作类型的有限极值初始化，仅严格改善时更新位置；NaN 不触发更新，
没有改善的非空段保留初始化值并沿用跨段/batch 的 arg 状态（初始为 0）。
非空 src 配合零段输出返回空张量；byte 零除数显式返回零，这两种情况按项目约定验证。
功能与精度测试使用独立 PyTorch golden，不依赖 torch_scatter。

```python
import torch
import torch_npu
import ops_gnn

src = torch.tensor([[1., 4.], [2., 3.], [5., 6.]], device="npu")
indptr = torch.tensor([0, 2, 3], dtype=torch.int64, device="npu")
summed = ops_gnn.segment_csr(src, indptr, reduce="sum")
values, indices = ops_gnn.segment_max_csr(src, indptr)
```

在提供旧入口的 Ascend 950 构建中，`segment_max_csr` 遇到 `int32` 指针时仍走原有的仅返回值路径；历史
`optional_out=` 关键字可通过 `segment_max_csr_legacy` 使用。

`segment_reduce(src, offsets, out=None, reduce="sum")` 是对 `segment_csr` 的薄封装，用于对齐 DGL
的分段归约约定 `out[i] = reduce(src[offsets[i]:offsets[i+1]])`。它只把 `int32` 的 `offsets` 提升为
`int64` 后转调 `segment_csr`，其余语义（段边界、空段结果、支持的类型与形状）与 `segment_csr` 完全一致；
`min/max` 仅返回值，不返回索引。

---

### segment_logsumexp — CSR 分段 logsumexp

在 Ascend A2/A3（arch22）与 Ascend 950（arch35）上按 CSR 行指针计算
`out[i] = log(sum(exp(src[j])))`。实现采用数值稳定形式
`max + log(sum(exp(src - max)))`，由独立设备侧算子
（`csrc/npu/segment_logsumexp`）完成，不再由 `segment_max_csr` /
`segment_sum_csr` 拼接：CSR 段是连续行区间，内核按「段 × 特征窗口」划分任务，
分三步归约——段内逐特征最大值、`sum(exp(src - max))`、`max + log(sum)`；
段数少于 AI 核数时，段内行再切块，用「块内最大值 → 归约 shift → 块内和 →
归约结果」的两级归约填满所有核。

```python
segment_logsumexp(src, indptr, out=None)  # Tensor
```

| 参数 | 约束 |
| --- | --- |
| `src` | NPU 张量；支持 float16、float32、bfloat16；第 0 维长度必须等于 `indptr[-1]` |
| `indptr` | 同设备 1 维 int32/int64 张量；非负、非降序；元素个数为段数 + 1 |
| `out` | 可选，同设备、同 dtype，形状为 `(indptr.numel() - 1, *src.shape[1:])` |

空段返回 `-inf`；`indptr.numel() == 1` 时返回零段张量。整段为 `-inf` 时返回
`-inf`，整段为 `+inf` 时返回 `+inf`。提供 `out` 时结果写回 `out` 并返回同一对象
（`out` 非连续时按 stride 拷回）。`indptr` 在内部转为 int32 传入设备，
因此要求 `src.size(0)` 不超过 `2**31 - 1`。

`indptr[0] > 0` 时前导行不属于任何段，会被忽略；本算子要求
`indptr[-1] == src.size(0)`，不接受段外的尾部行（比 `segment_csr` 更严格）。

---

### segment_mm_backward_b — 分段矩阵乘的右操作数梯度

按 `seglen_a` 把 `a` 与 `d_c` 的行切成相同的连续段，每段计算
`a_seg^T @ d_c_seg`，再把 R 个结果堆叠成三维输出：

```text
dB[r] = a[off:off+L]^T @ d_c[off:off+L]        # dB[r] 为 [n, m]
```

| 参数 | 类型 | 说明 |
|------|------|------|
| `a` | Tensor | `[N, n]`，float32，NPU |
| `d_c` | Tensor | `[N, m]`，float32，与 `a` 同设备；`d_c.shape[0]` 必须等于 `a.shape[0]` |
| `seglen_a` | Tensor | 长度 `R` 的 int32/int64，非负，元素和为 `N`；可在 CPU 或同一 NPU |
| `out` | OptTensor | 预分配输出 `[R, n, m]`；不得与输入共享存储 |

**返回值**：`[R, n, m]`，float32，与输入同设备。

```python
import torch
import ops_gnn

a = torch.randn(18, 8, device="npu")
d_c = torch.randn(18, 6, device="npu")
seglen = torch.tensor([10, 5, 0, 3], dtype=torch.int64)

db = ops_gnn.segment_mm_backward_b(a, d_c, seglen)          # [4, 8, 6]
```

**限制与说明**

- 仅支持 float32；half/double 会被拒绝并给出明确错误。
- 前向 only，无 autograd。段长度在 host 端读取，因此每次调用最多包含一次 device→host 拷贝。
- 空段（长度为 0）输出全零，`N == 0` 时直接返回全零输出，均不启动内核。
- 校验 rank、dtype、设备、两输入行数一致、`sum(seglen_a)`、非负长度、`n/m ≤ 65535`，以及 `out` 的形状/设备/连续/无梯度/不别名。段长校验对零维输入同样生效（`N == 0`、`n == 0`、`m == 0` 不会绕过）。
- 输入带 `requires_grad` 时直接报错（不支持 autograd，与 spmm 系列一致）。
- 段数远大于 Cube 核数时，逐段 host 发射开销会占主导（实测约 6 µs/段）；段数很大的场景建议合并为更少的调用。
- 当前仅提供 `arch22`（A2/A3，`dav-2201`）内核。

### scatter_softmax — 分组 softmax

在 Ascend A2/A3（arch22）与 Ascend 950（arch35）上按 `index` 分组计算
softmax，参数与 `torch_scatter.scatter_softmax` 一致（`dim` 默认 0，`index` 限定为一维）：

```python
scatter_softmax(src, index, dim=0, dim_size=None)  # Tensor
```

对每个分组 `g`，沿 `dim` 计算数值稳定的 softmax：

```text
out[i] = exp(src[i] - max_g) / sum_j exp(src[j] - max_g)
```

其中 `max_g` 是元素 `i` 所属分组的最大值，`j` 遍历该分组的全部元素；输出
形状、dtype 和设备均与 `src` 相同。

| 参数 | 约束 |
| --- | --- |
| `src` | NPU 张量；支持 float16、float32、bfloat16 |
| `index` | 同设备 1 维 int32/int64 张量；长度必须等于 `src.size(dim)`，取值非负且小于 `dim_size` |
| `dim` | 沿其计算 softmax 的维度，支持负维度，默认 0 |
| `dim_size` | 分组数；省略时取 `index.max() + 1`，可大于该值以保留空分组 |

实现为独立的设备侧算子（`csrc/npu/scatter_softmax`），arch22（A2/A3）与
arch35（950）共用同一份 AscendC 内核源码。`index` 不要求有序，逐组归约由 MTE3
原子单元完成（当整个归约工作区能放进 UB 时改为核内累加、末尾一次原子回写）：
前向三遍（逐组求最大值 → 计算 `exp(src - max)` 并逐组累加 → 归一化），反向两遍
（逐组累加 `out * grad` → `out * (grad - sum)`）。所有归约在 float32 中完成，
fp16/bf16 的单组长度不受 65504 上限限制；反向按分组 softmax 的 Jacobian 解析
计算，因此支持 autograd，可用于 GAT 等训练场景。空分组不产生输出元素；整组为
`-inf` 时输出 `NaN`；分组内含 `+inf` 时该特征列整列为 `NaN`（逐特征列独立判定），
均与 PyTorch `softmax` 语义一致。

> 精度与开销：逐组归约使用 fp32 工作区，大小为
> `2 × 分组数 × 尾部元素数 × 4` 字节（最大值与和），因此显存占用随分组数线性
> 增长。同一分组内元素的累加顺序由原子操作决定，由此带来的浮点舍入差异远小于
> 源 dtype 的容差；内核不使用 `argsort`/`bincount`，`index` 无序时也有稳定的
> 复杂度。启用梯度且源张量需要求导时，fp16/bf16 输入在设备上转为 fp32，
> 前向保留 fp32 结果供反向使用，增加临时张量和保存结果的显存开销。推理沿用
> 原输入精度，返回值和输入梯度均保持源 dtype。独立 golden 使用 float64 参考。
>
> 调度：每个核负责一段连续的行，按批（最多 64 行，按 UB 预算自适应）装载、计算、
> 写回，三个流水阶段每批只同步一次；当 `batch × 分组数 × 对齐后的尾部元素数`
> 不超过 16 KB 时，归约在核内 UB 累加，末尾每核只向显存回写一次，避免多核同时
> 原子更新同一行。

```python
import torch
import torch_npu
import ops_gnn

src = torch.tensor([[1., 2.], [3., 4.], [5., 6.]], device="npu")
index = torch.tensor([0, 1, 1], dtype=torch.int64, device="npu")
result = ops_gnn.scatter_softmax(src, index, dim=0, dim_size=2)
# 分组 0: [[1., 2.]]                 -> [[1., 1.]]
# 分组 1: [[3., 4.], [5., 6.]]       -> [[0.1192, 0.1192], [0.8808, 0.8808]]
```

> 说明：前向的逐组归约在 float32 中完成，因此 fp16/bf16 的单组长度不受 65504
> 上限限制。返回值按源 dtype 舍入，独立 golden 使用 float64 参考。
> 测试位于 `test/scatter_softmax/arch22/`、`test/scatter_softmax/arch35/`，
> 性能脚本为对应架构目录下的 `benchmark_scatter_softmax.py`。

---

### scatter_log_softmax — 分组 log-softmax

在 Ascend A2/A3（arch22）与 Ascend 950（arch35）上按 `index` 分组计算
log-softmax，参数与 `torch_scatter.scatter_log_softmax` 一致（`dim` 默认 0，
`index` 限定为一维）：

```python
scatter_log_softmax(src, index, dim=0, dim_size=None)  # Tensor
```

对每个分组 `g`，沿 `dim` 计算数值稳定的 log-softmax：

```text
out[i] = (src[i] - max_g) - log(sum_j exp(src[j] - max_g))
```

其中 `max_g` 是元素 `i` 所属分组的最大值，`j` 遍历该分组的全部元素；输出
形状、dtype 和设备均与 `src` 相同。

| 参数 | 约束 |
| --- | --- |
| `src` | NPU 张量；支持 float16、float32、bfloat16 |
| `index` | 同设备 1 维 int32/int64 张量；长度必须等于 `src.size(dim)`，取值非负且小于 `dim_size` |
| `dim` | 沿其计算 log-softmax 的维度，支持负维度，默认 0 |
| `dim_size` | 分组数；省略时取 `index.max() + 1`，可大于该值以保留空分组 |

实现复用 `scatter_softmax` 的设备内核（`csrc/npu/scatter_softmax/op_kernel/common`），
以编译期 log 模式打开同一套五遍流水：前向三遍（逐组求最大值 → 逐组累加
`exp(src - max)` → 写 `(src - max) - log(sum)`），反向两遍（逐组累加
`grad_out` → `grad_out - exp(out) * sum`）。归一化取分组和的对数而不是把指数
相除：分组内的 `exp` 全部下溢时 `log(sum)` 仍可计算，整组不会塌缩；指数本身
也不必写回显存，第二遍只贡献和。反向只需要 `grad_out` 的分组和，`exp(out)` 即为
softmax 概率，在归约之后作为权重相乘，因此比 `scatter_softmax` 的反向少读一份
张量。空分组不产生输出元素；整组为 `-inf` 时输出 `NaN`；分组内含 `+inf` 时该
特征列整列为 `NaN`，均与 PyTorch `log_softmax` 一致。参考值
`(src - max) - log(sum)` 超出 fp32 表示范围时输出 `-inf`。

> 精度与开销：工作区布局、fp32 归约方式与 `scatter_softmax` 完全相同——逐组
> 归约由 MTE3 原子单元完成，整个归约工作区不超过 16 KB 时改为核内累加、末尾
> 一次原子回写；`index` 无序时复杂度仍然稳定。所有归约在 float32 中完成，
> fp16/bf16 的单组长度不受 65504 上限限制；输出按源 dtype 舍入，独立 golden
> 使用 float64 参考。与 `scatter_softmax` 一样，启用梯度且源张量需要求导时，
> fp16/bf16 输入使用 fp32 计算并保存反向所需的对数概率，增加显存开销。
> 调度同样按核划分连续的行块，每批最多 64 行。

```python
import torch
import torch_npu
import ops_gnn

src = torch.tensor([[1., 2.], [3., 4.], [5., 6.]], device="npu")
index = torch.tensor([0, 1, 1], dtype=torch.int64, device="npu")
result = ops_gnn.scatter_log_softmax(src, index, dim=0, dim_size=2)
# 分组 0: [[1., 2.]]                 -> [[0., 0.]]
# 分组 1: [[3., 4.], [5., 6.]]       -> [[-2.1269, -2.1269], [-0.1269, -0.1269]]
```

> 测试位于 `test/scatter_log_softmax/arch22/`、`test/scatter_log_softmax/arch35/`，
> 性能脚本为对应架构目录下的 `benchmark_scatter_log_softmax.py`。

---

### scatter_logsumexp — 分组 log-sum-exp

在 Ascend A2/A3（arch22）与 Ascend 950（arch35）上按 `index` 分组计算
log-sum-exp，参数与 grouped softmax 系列一致（`dim` 默认 0，`index` 限定为一维）：

```python
scatter_logsumexp(src, index, dim=0, dim_size=None)  # Tensor
```

对每个分组 `g`，沿 `dim` 约简：

```text
out[g] = log(sum_j exp(src[j]))
```

其中 `j` 遍历分组 `g` 的全部元素。与 softmax 系列不同，返回值是约简结果：
每个 `(batch, group)` 对应一行，输出形状把 `src.size(dim)` 换成 `dim_size`。

| 参数 | 约束 |
| --- | --- |
| `src` | NPU 张量；支持 float16、float32、bfloat16 |
| `index` | 同设备 1 维 int32/int64 张量；长度必须等于 `src.size(dim)`，取值非负且小于 `dim_size` |
| `dim` | 沿其约简的维度，支持负维度，默认 0 |
| `dim_size` | 分组数；省略时取 `index.max() + 1`，可大于该值以保留空分组 |

实现复用 `scatter_softmax` 的设备内核（`csrc/npu/scatter_softmax/op_kernel/common`），
以编译期 log-sum-exp 模式打开同一套流水：前向三遍（逐组求最大值 → 逐组累加
`exp(src - max)` → 每组写 `max + log(sum)`），反向一遍（逐元素
`grad_out[group] * exp(src - out[group])`）。约简输出每个 `(batch, group)` 只有
一行，因此最后一遍按 `batch × 分组数` 单独划分核与行批，且不再读 `index`。反向
只需要源张量与前向的约简输出：`exp(src - out)` 即元素在组内的 softmax 概率。

边界取值与 `torch.logsumexp` 一致：空分组与整组 `-inf` 输出 `-inf`；分组内含
`+inf` 输出 `+inf`（指数遍把参与减法的最大值截断到最大有限值，含 `+inf` 的元素
贡献 `exp(+inf)`、同组有限元素贡献 `exp(-inf) = 0`，避免 `+inf - +inf` 产生
`NaN`）；分组内含 `NaN` 输出 `NaN`。反向：整组 `-inf` 时该组全部元素梯度为
`NaN`；`+inf` 元素的梯度为 `NaN`，同组有限元素的梯度为 `0`。

> 精度与开销：工作区布局、fp32 归约方式与 `scatter_softmax` 完全相同——逐组
> 归约由 MTE3 原子单元完成，整个归约工作区不超过 16 KB 时改为核内累加、末尾
> 一次原子回写；`index` 无序时复杂度仍然稳定。所有归约在 float32 中完成，
> fp16/bf16 的单组长度不受 65504 上限限制；输出按源 dtype 舍入，独立 golden
> 使用 float64 参考。低精度输入需要梯度时，反向使用舍入前的 float32 约简，
前向返回值及输入梯度仍保持原 dtype。反向不再需要归约工作区；分组数很少时它把约简输出与上游梯度
> 一并展成 fp32 常驻 UB，避免每个源行重复读同一行显存（缓存不适用时自动退回逐行读）。

```python
import torch
import torch_npu
import ops_gnn

src = torch.tensor([[1., 2.], [3., 4.], [5., 6.]], device="npu")
index = torch.tensor([0, 1, 1], dtype=torch.int64, device="npu")
result = ops_gnn.scatter_logsumexp(src, index, dim=0, dim_size=2)
# 分组 0: [[1., 2.]]                 -> [[1., 2.]]
# 分组 1: [[3., 4.], [5., 6.]]       -> [[5.1269, 6.1269]]
```

> 测试位于 `test/scatter_logsumexp/arch22/` 与 `test/scatter_logsumexp/arch35/`，
> 性能脚本为各自目录下的 `benchmark_scatter_logsumexp.py`。

---

### scatter_std — 分组标准差

在 Ascend A2/A3（arch22）与 Ascend 950（arch35）上按 `index` 分组计算标准差，
参数与 grouped softmax 系列一致（`dim` 默认 0，`index` 限定为一维）：

```python
scatter_std(src, index, dim=0, dim_size=None, unbiased=True)  # Tensor
```

对每个分组 `g`，沿 `dim` 约简：

```text
out[g] = sqrt(sum_j (src[j] - mean[g])**2 / (n - 1))   # unbiased=True
out[g] = sqrt(sum_j (src[j] - mean[g])**2 / n)         # unbiased=False
```

其中 `j` 遍历分组 `g` 的 `n` 个元素，`mean[g]` 是该组均值。与 softmax 系列不同，
返回值是约简结果：每个 `(batch, group)` 对应一行，输出形状把 `src.size(dim)`
换成 `dim_size`。

| 参数 | 约束 |
| --- | --- |
| `src` | NPU 张量；支持 float16、float32、bfloat16 |
| `index` | 同设备 1 维 int32/int64 张量；长度必须等于 `src.size(dim)`，取值非负且小于 `dim_size` |
| `dim` | 沿其约简的维度，支持负维度，默认 0 |
| `dim_size` | 分组数；省略时取 `index.max() + 1`，可大于该值以保留空分组 |
| `unbiased` | 为真时按 `n - 1` 归一（样本标准差），为假时按 `n`（总体标准差），默认真 |

实现复用 `scatter_softmax` 的设备内核（`csrc/npu/scatter_softmax/op_kernel/common`），
以编译期标准差模式打开同一套流水：前向两遍全量加一遍收尾——第 1 遍逐组累加
分组和并统计成员数，第 2 遍逐组累加中心化平方偏差 `(src - sum / n)^2`，第 3 遍
只写 `batch × 分组数` 行，算出均值（写回分组和的工作区供反向复用）、方差与标准差。
反向一遍逐元素完成：

```text
grad_src = grad_out[group] * (src - mean[group]) / ((n - correction) * out[group])
```

方差按“先求均值、再求平方偏差”的两遍中心化方式累加，而不是展开成
`sum(x^2) - n * mean^2`：后者在 `1000 ± 0.01` 这类数据上会让两个接近一百万的
float32 相减去还原 `1e-4` 量级的方差，有效位全部抵消。

边界取值与 `torch.std` 一致：空分组输出 `NaN`；`unbiased=True` 时单元素分组输出
`NaN`，`unbiased=False` 时输出 `0`；分组内含 `±inf` 或 `NaN` 时输出 `NaN`；组内元素
完全相同时标准差为 `0`，其梯度也为 `0`（`torch.std` 在反向先把方差梯度置 0）。

> 精度与开销：工作区布局、fp32 归约方式与 `scatter_softmax` 完全相同——逐组
> 归约由 MTE3 原子单元完成，整个归约工作区不超过 16 KB 时改为核内累加、末尾
> 一次原子回写；成员计数为每组一个 fp32 计数器，稠密计数区不超过 64 KB
> （`dim_size <= 16384`）时在核内累计、每组一次原子回写，超出时退化为每行一次
> 32 字节原子。所有归约在 float32 中完成，fp16/bf16 的
> 单组长度不受 65504 上限限制；输出按源 dtype 舍入，独立 golden 使用 float64
> 参考。反向不做归约。

```python
import torch
import torch_npu
import ops_gnn

src = torch.tensor([[1., 2.], [3., 4.], [5., 6.]], device="npu")
index = torch.tensor([0, 1, 1], dtype=torch.int64, device="npu")
result = ops_gnn.scatter_std(src, index, dim=0, dim_size=2)
# 分组 0: [[1., 2.]]                 -> [[nan, nan]]（单元素分组）
# 分组 1: [[3., 4.], [5., 6.]]       -> [[1.4142, 1.4142]]
```

> 测试位于 `test/scatter_std/arch22/` 与 `test/scatter_std/arch35/`，性能脚本为
> 各自目录下的 `benchmark_scatter_std.py`。

---

### edge_softmax — CSR 边 softmax

在 Ascend A2/A3（arch22）与 Ascend 950（arch35）上按 CSR 的每一行（每个目标节点
的入边）计算边 softmax，语义与 `dgl.nn.functional.edge_softmax` 一致：

```python
edge_softmax(src, indptr, edge_ids=None)  # Tensor
```

`indptr` 是 CSR 行指针，段数为 `indptr.numel() - 1`，`src` 第 0 维的长度为
`indptr[-1]`（每条边一行）。对段 `i` 的每条边 `e ∈ [indptr[i], indptr[i+1])`：

```text
out[e] = exp(src[e] - max_i) / sum_{j ∈ 段 i} exp(src[j] - max_i)
```

其中 `max_i` 是段 `i` 的最大值；尾部特征逐元素独立归一化，输出形状、dtype 与
设备均与 `src` 相同。提供 `edge_ids` 时，`src` 按原始边 ID 排列，
`edge_ids[position]` 给出 CSR/CSC 位置对应的原始边 ID（即 DGL 的 `csr.data`）；
实现先 gather 到 CSR 顺序，计算后 scatter 回原始边 ID 顺序。顺序映射不增加
gather/scatter。

| 参数 | 约束 |
| --- | --- |
| `src` | NPU 张量，形状 `(E, ...)`；支持 float16、float32、bfloat16 |
| `indptr` | 同设备 1 维 int32/int64 张量，长度 `段数 + 1`；必须以 0 开头、单调不减、末位等于 `E`；零节点图为 `[0]` |
| `edge_ids` | 可选，同设备 1 维 int32/int64 张量，长度为 `E`，必须是 `[0, E)` 的排列 |

实现复用 `scatter_softmax` 的设备内核（`csrc/npu/scatter_softmax/op_kernel/common`），
以编译期 CSR 模式打开同一套五遍流水：前向三遍（段内求最大值 → 计算
`exp(src - max)` 并段内累加 → 归一化），反向两遍（段内累加 `out * grad_out` →
`out * (grad_out - sum)`）。与 `scatter_softmax` 的唯一差别是组标记的来源：CSR 的
每一段就是一段连续的行，行按顺序遍历，因此每个段边界只读一次 `indptr`（核的首行
用二分定位起点），不必像 `ptr2ind` + `scatter_softmax` 那样先物化一条 E 长的索引
再读回内核。

边界取值与 `torch.softmax` 一致：零节点（`indptr=[0]`）或零边返回与 `src`
同形状的空输出；空段没有边，不产生输出；单边段输出 `1`；段内含 `+inf` 时该
特征列整列为 `NaN`；含 `NaN` 的段输出 `NaN`。

> 精度与开销：归约工作区为 `段数 × 对齐后的尾部元素数` 个 float32（最大值与和
> 各一份），与 `scatter_softmax` 的 `分组数 × 尾部元素数` 同阶；段内归约由 MTE3
> 原子单元完成，工作区不超过 16 KB 时改为核内累加、末尾每核一次回写。所有归约在
> float32 中完成，fp16/bf16 的段长不受 65504 上限限制。`indptr` 的取值检查在
> Python 层一次同步完成，非法指针（非 0 开头、递减、末位不等于 `E`）抛出带下标的
> `ValueError`。

```python
import torch
import torch_npu
import ops_gnn

src = torch.tensor([[1.], [2.], [3.], [4.]], device="npu")
indptr = torch.tensor([0, 2, 4], dtype=torch.int32, device="npu")
result = ops_gnn.edge_softmax(src, indptr)
# 段 0: [[1.], [2.]]  -> [[0.2689], [0.7311]]
# 段 1: [[3.], [4.]]  -> [[0.2689], [0.7311]]
```

> 测试位于 `test/edge_softmax/arch22/` 与 `test/edge_softmax/arch35/`，性能脚本为
> 各自目录下的 `benchmark_edge_softmax.py`。

需要自行实现 autograd（例如框架层接管反向）时，使用显式反向入口：

```python
edge_softmax_backward(output, grad_out, indptr)  # Tensor
```

启用自动求导且输入需要梯度时，float16 和 bfloat16 输入的概率按 CSR 顺序以
float32 保存，返回值转换为输入类型。显式反向接口直接使用传入的概率。
如果传入已舍入的低精度概率，梯度可能与自动求导结果有差异，尤其是上游梯度较大时。

`output` 是前向结果，`grad_out` 是其上游梯度（形状、dtype、设备均需与 `output`
一致），`indptr` 为前向使用的同一份 CSR 指针。返回

```text
grad_src[e] = output[e] * (grad_out[e] - sum_{j ∈ 段 e} output[j] * grad_out[j])
```

梯度由保存的前向结果直接求出，不需要用除法反解概率，因此概率下溢到 0 时仍然正确。

`indptr` 的取值默认会被校验（与前向一致，非法指针抛 `ValueError`）。该检查需要一次
device→host 同步，约 0.25 ms 且与规模无关；只在前向已经用同一份指针校验过时可以传
`validate=False` 跳过，此时必须保证传入的就是前向的那一份指针。

---

### radius / radius_graph — 半径内邻居搜索

与 `torch_cluster.radius` / `radius_graph`（>= 1.6.0）接口完全一致的 NPU 实现，
Ascend 950PR。对 `y` 中每个查询点，在 `x` 中查找欧氏距离 `dist² <= r²` 的所有
邻居（同 batch 内），超过 `max_num_neighbors` 时保留扫描顺序前 K 个（确定性）。
输出 `edge_index [2, E]`（int64）。

```python
def radius(
    x, y, r,
    batch_x=None, batch_y=None,
    max_num_neighbors=32, num_workers=1,
    batch_size=None, ignore_same_index=False,
) -> torch.Tensor          # [2, E] int64

def radius_graph(
    x, r,
    batch=None, loop=False,
    max_num_neighbors=32,
    flow='source_to_target', num_workers=1, batch_size=None,
) -> torch.Tensor          # [2, E] int64
```

| 参数 | 类型 | 输入/输出 | 描述 |
|------|------|-----------|------|
| `x` | Tensor [N,F] | 输入 | 邻居候选点集（float16/bf16/float32；float64 走 CPU 回退） |
| `y` | Tensor [M,F] | 输入 | 查询点集 |
| `r` | float | 输入 | 搜索半径（>0） |
| `batch_x` / `batch_y` | Tensor | 输入 | batch 归属（需已排序） |
| `max_num_neighbors` | int | 输入 | 每查询保留的邻居上限（默认 32），必须为正整数；不支持 `-1` 不限模式 |
| `ignore_same_index` | bool | 输入 | 跳过 `i == q` 自环 |
| `loop` / `flow` | bool/str | 输入 | radius_graph 自环与方向语义 |

```python
x = torch.randn(1000, 3, device='npu')
edge = ops_gnn.radius(x, x, 0.8)          # 找半径 0.8 内的邻居
edge_g = ops_gnn.radius_graph(x, 0.8)     # 构建半径邻居图（默认不含自环）
```

**实现架构：**

- **Kernel 模式**：Ascend C SIMT（`__simt_vf__` + `VF_CALL`），空间网格剪枝 + 排序数组 top-K + early-break
- **网格构建**：device 端完成（min/max、cell、sort、index_select、offsets），免 CPU sort 瓶颈
- **输出压缩**：device 端 `repeat_interleave` + `masked_select` 压缩为 `[2, E]`
- **适用场景**：3D 点云/GNN 邻域构图（PointNet++、DGCNN 等）

**注意事项：**

- `x` / `y` 须为同一 NPU 设备上的 Tensor（`device='npu'`），`F` 一致；非连续输入会在 host 入口自动连续化
- `batch_x` / `batch_y` 须 sorted；搜索限定在同一 batch 内
- 邻居数超过 `max_num_neighbors` 时保留扫描顺序前 K 个（确定性截断，与 CPU 参考一致）
- `radius_graph` 的 `loop` / `flow` 语义与 `torch_cluster` 一致
- L1 支持 float16 / bfloat16 / float32（NPU 路径）；float64 走 CPU 回退（bit-wise，不参与性能考核）
- 空输入返回 `[2, 0]` LongTensor，不进入 kernel

### graclus_cluster — 图贪心聚类

**产品支持情况：**

- <term>Ascend 950PR&950DT系列产品</term>：支持
- <term>Atlas A3系列产品</term>：支持
- <term>Atlas A2系列产品</term>：支持

**函数签名：**

```python
def graclus_cluster(
    row: Tensor,
    col: Tensor,
    weight: Optional[Tensor] = None,
    num_nodes: Optional[int] = None,
) -> Tensor:
```

**参数说明：**

| 参数 | 类型 | 输入/输出 | 说明 |
|------|------|-----------|------|
| row | Tensor | 输入 | COO 源节点索引，dtype 为 `torch.long` |
| col | Tensor | 输入 | COO 目标节点索引，dtype 为 `torch.long` |
| weight | Optional[Tensor] | 输入 | 可选边权，float16/bfloat16/float32 走 NPU 路径，float64 走 CPU 回退语义 |
| num_nodes | Optional[int] | 输入 | 节点数量；默认从 row/col 推断 |

**返回值说明：**

返回 `torch.long` Tensor，shape 为 `[num_nodes]`，每个元素为对应节点的 cluster ID。

**功能说明：**

Python 层复现 `torch_cluster.graclus_cluster` 预处理：推断 `num_nodes`、去除自环、无 weight 时随机打乱边顺序、按 row 排序并转 CSR。NPU L1 路径随后调用 Ascend C kernel 按随机节点顺序执行图贪心匹配：有 weight 时选择未标记邻居中权重最大的节点配对，无 weight 时选择第一个未标记邻居。float64 weight 按任务书 L2 口径使用 CPU 回退语义。

**注意事项：**

- `row` / `col` 必须为 1D `torch.long` Tensor。
- `row` / `col` / `weight` 必须位于同一设备。
- 算法包含随机性；固定 `torch.manual_seed` 后结果可复现。
- 自环会在 Python 层去除。

### gather_coo — COO 行扩展

**产品支持情况：**

- <term>Ascend 950PR&950DT系列产品</term>：支持
- <term>Atlas A3系列产品</term>：支持
- <term>Atlas A2系列产品</term>：支持

**函数签名：**

```python
def gather_coo(
    src: Tensor,
    index: Tensor,
    out: Optional[Tensor] = None,
) -> Tensor:
```

令 `dim = index.dim() - 1`，`index` 的前缀形状必须与 `src` 的前 `dim` 个维度一致。输出形状与 `src` 相同，仅将 `dim` 维替换为 `index.size(-1)`，并满足：

```text
out[..., e, ...] = src[..., index[..., e], ...]
```

`index` 必须是 NPU 上的 `torch.int64`，并满足任务书规定的非降序和值域前置条件。算子只实现前向原始位拷贝，不提供反向实现；支持 rank 1～8、非连续输入/输出、空 Tensor，以及 FP16/BF16/FP32、INT8/16/32、UINT8、FP64/INT64。

当提供 `out` 时，必须是与推导结果完全相同 shape、dtype 和 device 的 Tensor；返回值与 `out` 共享存储。`None` 与显式传入的空 `out` 不等价。

**示例：**

```python
import torch
import ops_gnn

device = torch.device("npu")  # 使用调用进程的当前 NPU，不硬编码设备序号
src = torch.arange(20, dtype=torch.float32, device=device).reshape(5, 4)
index = torch.tensor([0, 1, 1, 4], dtype=torch.int64, device=device)
out = ops_gnn.gather_coo(src, index)
# out.shape == (4, 4)，连续重复的 index=1 会复制同一行

provided = torch.empty_like(out)
returned = ops_gnn.gather_coo(src, index, out=provided)
assert returned.data_ptr() == provided.data_ptr()
```

**实现与性能说明：**

- Host 将输入展平为 `B × N × K`、`B × E` 和 `B × E × K`，使用 64-bit 长度/偏移；kernel 复用当前 PyTorch NPU stream，不创建或同步私有 ACL stream。
- 非连续 `src/index` 在当前 stream 上连续化；显式 `out` 通过连续临时结果回写，以覆盖非连续和别名场景。
- 有序的连续重复索引在单 UB tile 内复用源行；不按测试 case 或固定 shape 白名单路由。

---

### ind2ptr — 行索引转 CSR 行指针

**产品支持情况：**

- <term>Ascend 950PR&950DT系列产品</term>：支持
- <term>Atlas A3系列产品</term>：支持
- <term>Atlas A2系列产品</term>：支持

**函数签名：**

```python
def ind2ptr(
    ind: Tensor,
    num_rows: int,
) -> Tensor:
```

**参数说明：**

| 参数 | 类型 | 输入/输出 | 说明 |
|------|------|------|------|
| ind | Tensor | 输入 | 1-D `torch.long` 非降序行索引，必须位于 NPU |
| num_rows | int | 输入 | 行数（对应 torch_sparse 中的 `M`），输出长度为 `num_rows + 1` |

**返回值说明：**

返回 1-D `torch.long` CSR 行指针，形状为 `[num_rows + 1]`，与输入同 device。

**功能说明：**

将有序行索引转换为 CSR 行指针，API 对齐 `torch.ops.torch_sparse.ind2ptr(ind, M)`。

**注意事项：**

- `ind` 须为非降序；空输入返回全 0 的 `[num_rows + 1]`
- dtype 为 `torch.long`（int64）
- 支持非连续输入
- `ind` 的取值范围为 `[0, num_rows)`
- <term>Ascend 950PR&950DT系列产品</term>、<term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：非空输入在提交计算前同步校验取值范围和非降序约束，因此调用不是纯异步；950 会将索引拷回 Host 完成校验。
- 计算内核随后提交到当前 NPU stream。校验结束不代表输出已完成；如需在 Host 读取结果，请先同步该 stream。空输入跳过内容校验，在当前 stream 上提交输出清零。

**使用示例：**

```python
import torch
import ops_gnn

row = torch.tensor([2, 2, 4, 5, 5, 6], dtype=torch.long, device='npu')
rowptr = ops_gnn.ind2ptr(row, 8)
# tensor([0, 0, 0, 2, 2, 3, 5, 6, 6], device='npu:0')
```

---

### coo_get_data — COO 边对查询

**产品支持情况：**

- <term>Ascend 950PR&950DT系列产品</term>：不支持
- <term>Atlas A3系列产品</term>：支持
- <term>Atlas A2系列产品</term>：支持

**函数签名：**

```python
def coo_get_data(
    row: Tensor,
    col: Tensor,
    rows: Tensor,
    cols: Tensor,
    data: Optional[Tensor] = None,
) -> Tensor:
```

**参数说明：**

| 参数 | 类型 | 输入/输出 | 说明 |
|------|------|------|------|
| row | Tensor | 输入 | 1-D NPU int32/int64 COO 源节点 id，长度 E |
| col | Tensor | 输入 | 1-D NPU int32/int64 COO 目标节点 id，长度 E，dtype/device 与 `row` 一致 |
| rows | Tensor | 输入 | 1-D NPU 查询源节点 id，dtype/device 与 `row` 一致 |
| cols | Tensor | 输入 | 1-D NPU 查询目标节点 id，dtype/device 与 `row` 一致 |
| data | Tensor | 输入（可选） | 1-D NPU 边数据，长度 E，dtype/device 与 `row` 一致；省略或为空时返回全局边号 |

**返回值说明：**

返回 1-D NPU 张量，形状为 `[max(rows.numel(), cols.numel())]`，dtype 与 `row` 一致。每个位置返回首个匹配边的 `data` 值或全局边号；未命中返回 `-1`。

**功能说明：**

对齐 DGL `aten::COOGetData` 语义，供 COO-only 图的 `g.edge_ids` 使用。按 COO 存储顺序线性扫描，同一 `(row, col)` 重复出现时保留最早一条边，与 DGL CPU 参考实现一致。

**注意事项：**

- `rows`/`cols` 长度必须相同，或其中一侧长度为 1 进行广播；两侧必须同时为空或同时非空。
- `row`/`col` 的边数和查询数（`max(rows.numel(), cols.numel())`）均不得超过 `INT32_MAX`；`data` 非空时必须与边数一致。
- 在 A2/A3 上异步执行于当前 PyTorch NPU stream；如需在 Host 读取结果，请先 `torch.npu.synchronize()`。
- Host 按 `blocks = min(ceil(查询数 × 边数 / 262144), 查询数)` 选择并行度：
  每个 block 至少负责 1 个查询，因此查询数很少时按查询数封顶，单核比较次数可能超过
  256K（例如 Q=10、E=1e6 时约 1M 次）。
- 当前实现为线性扫描，复杂度为 `O(E × 查询数)`；大图查询建议后续使用排序/索引优化路径。

**使用示例：**

```python
import torch
import ops_gnn

row = torch.tensor([0, 1, 2, 0, 1], device='npu')
col = torch.tensor([1, 2, 0, 2, 0], device='npu')
rows = torch.tensor([0, 0], device='npu')
cols = torch.tensor([1, 2], device='npu')
eids = ops_gnn.coo_get_data(row, col, rows, cols)
# tensor([0, 3], device='npu:0')
```

---

### coo_get_data_and_indices — COO 多边查询

**产品支持情况：**

- <term>Ascend 950PR&950DT系列产品</term>：不支持
- <term>Atlas A3系列产品</term>：支持
- <term>Atlas A2系列产品</term>：支持

**函数签名：**

```python
def coo_get_data_and_indices(
    row: Tensor,
    col: Tensor,
    rows: Tensor,
    cols: Tensor,
    data: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor, Tensor]:
```

**参数说明：**

| 参数 | 类型 | 输入/输出 | 说明 |
|------|------|------|------|
| row | Tensor | 输入 | 1-D NPU int32/int64 COO 源节点 id，长度 E |
| col | Tensor | 输入 | 1-D NPU int32/int64 COO 目标节点 id，长度 E，dtype/device 与 `row` 一致 |
| rows | Tensor | 输入 | 1-D NPU 查询源节点 id，dtype/device 与 `row` 一致 |
| cols | Tensor | 输入 | 1-D NPU 查询目标节点 id，dtype/device 与 `row` 一致 |
| data | Tensor | 输入（可选） | 1-D NPU 边数据，长度 E，dtype/device 与 `row` 一致；省略或为空时返回全局边号 |

**返回值说明：**

返回三元组 `(out_rows, out_cols, out_data)`。三个张量均为 1-D NPU 张量，dtype 与 `row` 一致，长度等于匹配到的边数；无任何匹配时三者均为空张量。

**功能说明：**

对齐 DGL `aten::COOGetDataAndIndices` 语义：对每个查询 `(rows[i], cols[i])` 返回 COO 中**所有**匹配边，输出顺序为查询顺序升序、同一查询内按 COO 存储顺序升序。重复查询会重复输出，重复的 COO 项也会全部返回。`rows`/`cols` 长度为 1 的一侧会广播。

实现为两段式：先在设备上统计每个 block 的匹配数，Host 前缀和后分配输出，再在设备上 scatter 写入。因此调用会在统计段后同步一次以读取计数，不是全异步。

**注意事项：**

- `rows`/`cols` 长度必须相同，或其中一侧长度为 1 进行广播；两侧必须同时为空或同时非空。
- `row`/`col` 的边数不超过 `INT32_MAX`；`data` 非空时必须与边数一致。
- 与 DGL NPU 实现一致，`rows`/`cols` 的取值不在 Host 上做范围校验；越界查询只会匹配不到边。
- 并行度按 `查询数 × 边数` 的比较量估算（每个 block 至少负责 1 个查询，因此以查询数封顶）；结果先暂存 UB，再由 `DataCopyPad` 写出，避免相邻 block 跨 cache line 的标量写丢数据。
- 复杂度为 `O(E × 查询数)`；大图高频查询建议后续使用排序/索引优化路径。

**使用示例：**

```python
import torch
import ops_gnn

row = torch.tensor([0, 0, 1, 0], device='npu')
col = torch.tensor([1, 1, 0, 1], device='npu')
rows = torch.tensor([0, 1], device='npu')
cols = torch.tensor([1, 0], device='npu')
out_rows, out_cols, out_data = ops_gnn.coo_get_data_and_indices(row, col, rows, cols)
# out_rows: tensor([0, 0, 0, 1], device='npu:0')
# out_cols: tensor([1, 1, 1, 0], device='npu:0')
# out_data: tensor([0, 1, 3, 2], device='npu:0')
```

---

### binary_elewise_l — 整数张量与标量逐元素比较

**产品支持情况：**

- <term>Ascend 950PR&950DT系列产品</term>：不支持
- <term>Atlas A3系列产品</term>：支持
- <term>Atlas A2系列产品</term>：支持

**函数签名：**

```python
def binary_elewise_l(
    lhs: Tensor,
    scalar: int,
    op: str,
) -> Tensor:
```

**参数说明：**

| 参数 | 类型 | 输入/输出 | 说明 |
|------|------|------|------|
| lhs | Tensor | 输入 | 1-D `torch.int32` 或 `torch.int64` 张量，必须位于 NPU |
| scalar | int | 输入 | 比较标量（右操作数），按 `lhs` 的 dtype 截断 |
| op | str | 输入 | 比较算子，取值 `"lt"`、`"gt"`、`"le"`、`"ge"`、`"eq"`、`"ne"` |

**返回值说明：**

返回与 `lhs` 同形状、同 dtype、同 device 的 1-D 张量，比较为真处为 1，否则为 0。

**功能说明：**

迁移自 DGL Ascend `BinaryElewise` 的 L（标量）变体，计算 `lhs[i] <op> scalar`。

**注意事项：**

- 仅支持 1-D 张量，dtype 为 `torch.int32` 或 `torch.int64`
- 空输入直接返回空结果，不启动 kernel
- 标量按元素 dtype 截断（与 DGL 一致），例如超出 int32 范围的 int64 值会回绕
- 支持非连续输入
- 在该架构上于当前 NPU stream 异步执行；如需在 Host 读取结果，请先 `torch.npu.synchronize()`

**使用示例：**

```python
import torch
import ops_gnn

lhs = torch.tensor([-2, 0, 3], dtype=torch.int32, device='npu')
result = ops_gnn.binary_elewise_l(lhs, 0, 'lt')
# tensor([1, 0, 0], dtype=torch.int32, device='npu:0')
```

---

### index_select — 扁平张量按索引取值

**产品支持情况：**

- <term>Ascend 950PR&950DT系列产品</term>：支持
- <term>Atlas A3系列产品</term>：支持
- <term>Atlas A2系列产品</term>：支持

**函数签名：**

```python
def index_select(
    src: Tensor,
    index: Tensor,
) -> Tensor:

def index_select_scalar(
    src: Tensor,
    index: int,
) -> Union[int, float]:
```

**参数说明：**

| 参数 | 类型 | 输入/输出 | 说明 |
|------|------|------|------|
| src | Tensor | 输入 | NPU 张量，须满足 `src.shape[0] == src.numel()`（如 `(5,)` 或 `(5, 1)`）；dtype 为 int32/int64/float32/float64 |
| index | Tensor | 输入 | 1-D NPU `torch.int32` 或 `torch.int64` 索引 |
| index (int) | int | 输入 | `index_select_scalar` 的标量索引，取值 `[0, src.numel())` |

**返回值说明：**

`index_select` 返回 1-D NPU 张量，形状为 `index.shape`，dtype 与 `src` 相同，等价于 `src.reshape(-1)[index]`。`index_select_scalar` 返回对应的 Python 标量。

**功能说明：**

迁移自 DGL 的 `aten::IndexSelect`，用于按任意索引从扁平张量中取值。前向为原始位拷贝；`float32`/`float64` 源张量支持反向，把输出梯度按 `index` 累加回扁平源张量：`grad_src.reshape(-1)[i] = sum_{j : index[j] = i} grad_out[j]`。`float32` 反向由 NPU 上的 `scatter_sum` 前向完成；`float64` 反向经 `scatter_sum` 的同步 CPU 回退完成，伴随一次 device-to-host 拷贝与告警，且仅在已验证的 PyTorch 版本（2.7.1 / 2.12.0）上可用。`int32`/`int64` 源张量不能求导，保持仅前向。

**注意事项：**

- `src` 的首维必须等于元素总数；满足该约束的形状均可（如 `(n,)`、`(n, 1)`）
- host 侧会校验所有 `index` 落在 `[0, src.numel())` 内，越界（含负数）直接抛出错误，不会启动 kernel
- 空 `index` 直接返回空张量，不启动 kernel；`index` 非空时 `src` 不能为空
- 支持非连续 `src/index`；前向与 `float32` 反向使用当前 PyTorch NPU stream，不创建或同步私有 ACL stream；`float64` 反向的同步 CPU 回退会等待并做 device-to-host 拷贝
- `index_select_scalar` 为单元素 device-to-host 拷贝，调用同步

**使用示例：**

```python
import torch
import ops_gnn

src = torch.tensor([10, 20, 30, 40], dtype=torch.float32, device='npu')
out = ops_gnn.index_select(src, torch.tensor([3, 0, 0], device='npu'))
# tensor([40., 10., 10.], device='npu:0')

value = ops_gnn.index_select_scalar(src, 2)  # 30.0
```

---

### ptr2ind — CSR 行指针转行索引

**产品支持情况：**

- <term>Ascend 950PR&950DT系列产品</term>：支持
- <term>Atlas A3系列产品</term>：支持
- <term>Atlas A2系列产品</term>：支持

**函数签名：**

```python
def ptr2ind(
    ptr: Tensor,
    num_edges: int,
) -> Tensor:
```

**参数说明：**

| 参数 | 类型 | 输入/输出 | 说明 |
|------|------|------|------|
| ptr | Tensor | 输入 | 1-D `torch.long` CSR 行指针，长度 `num_rows + 1`，必须位于 NPU |
| num_edges | int | 输入 | 边数 / 非零元个数（对应 torch_sparse 中的 `E`），输出长度为 `num_edges` |

**返回值说明：**

返回 1-D `torch.long` 行索引，形状为 `[num_edges]`，与输入同 device。

**功能说明：**

将 CSR 行指针转换为行索引，API 对齐 `torch.ops.torch_sparse.ptr2ind(ptr, E)`。

**注意事项：**

- dtype 为 `torch.long`（int64）
- `num_edges == 0` 时返回空索引张量
- 支持非连续输入
- `ptr` 须非空、非降序，首项为 0，末项为 `num_edges`
- <term>Ascend 950PR&950DT系列产品</term>：在当前 NPU stream 上异步执行；如需在 Host 读取结果，请先 `torch.npu.synchronize()`。
- <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：调用包含设备同步。

**使用示例：**

```python
import torch
import ops_gnn

rowptr = torch.tensor([0, 0, 0, 2, 2, 3, 5, 6, 6], dtype=torch.long, device='npu')
row = ops_gnn.ptr2ind(rowptr, 6)
# tensor([2, 2, 4, 5, 5, 6], device='npu:0')
```

---

### csr_transpose — CSR 结构转置

**产品支持情况：**

- <term>Ascend 950PR&950DT系列产品</term>：支持
- <term>Atlas A3系列产品</term>：支持
- <term>Atlas A2系列产品</term>：支持

**函数签名：**

```python
def csr_transpose(
    indptr: Tensor,
    indices: Tensor,
    num_cols: Optional[int] = None,
) -> Tuple[Tensor, Tensor]:
```

**参数说明：**

| 参数 | 类型 | 输入/输出 | 说明 |
|------|------|------|------|
| indptr | Tensor | 输入 | 1-D `torch.long` CSR 行指针，长度 `N + 1`，非降序、首项为 0、末项为 `indices.numel()` |
| indices | Tensor | 输入 | 1-D `torch.long` 列索引，长度 `E`，取值在 `[0, num_cols)` |
| num_cols | int | 输入（可选）| 转置后的行数 `M`；省略时取 `indices.max() + 1`，会读取一次设备标量 |

**返回值说明：**

返回 `(out_indptr, out_indices)`：

- `out_indptr`：1-D `torch.long`，长度 `M + 1`，转置矩阵的行指针；
- `out_indices`：1-D `torch.long`，长度 `E`，转置矩阵的列索引（即原行号），每个分段内升序。

**功能说明：**

把 (N, M) CSR 的稀疏结构转置为 (M, N) CSR：每条边 `(row, column)` 变成 `(column, row)`。调用只重写两个索引数组，不搬移数值，也不合并重复边，相当于 `torch_sparse.transpose(..., coalesced=True)` 的结构部分，也是消息传递里构造反向图的步骤。

**注意事项：**

- 两个输入都必须是 `torch.long`，且位于同一 NPU 上；支持非连续输入。
- `indptr` 的取值不在 Host 上校验（与 `ind2ptr`/`ptr2ind` 一致），由调用方保证非降序、首项为 0、末项为 `indices.numel()`。
- 每个输出分段内的行号按升序排列，结果只取决于输入，与 AIV 核数无关，可逐位比较。
- `E == 0` 时返回长度 `M + 1` 的全 0 指针与空索引；此时省略 `num_cols` 则 `M = 0`。
- `num_cols == 0` 且 `E > 0` 属于矛盾输入，抛 `RuntimeError`。
- A2/A3（arch22）由三趟设备内核实现（按列直方图、前缀和、按列回填）；950（arch35）由原生算子组合实现（`scatter_add` 直方图 + 稳定 `argsort`）。两者输出逐位一致，均在当前 NPU stream 上异步执行。
- `indices` 非空时 `indptr` 至少要有一个行、即两个边界，否则抛 `RuntimeError`。

**使用示例：**

```python
import torch
import ops_gnn

indptr = torch.tensor([0, 1, 3], dtype=torch.long, device='npu')
indices = torch.tensor([0, 0, 1], dtype=torch.long, device='npu')
out_indptr, out_indices = ops_gnn.csr_transpose(indptr, indices, 2)
# out_indptr   -> tensor([0, 2, 3], device='npu:0')
# out_indices  -> tensor([0, 1, 1], device='npu:0')
```

---

### csr_to_coo — CSR 转 COO

**产品支持情况：**

- <term>Ascend 950PR&950DT系列产品</term>：支持（arch35 原生 SIMT 内核）
- <term>Atlas A3系列产品</term>：不支持
- <term>Atlas A2系列产品</term>：不支持

**函数签名：**

```python
def csr_to_coo(
    indptr: Tensor,
    indices: Tensor,
    data: Optional[Tensor] = None,
    data_as_order: bool = False,
) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
```

**参数说明：**

| 参数 | 类型 | 输入/输出 | 说明 |
|------|------|------|------|
| indptr | Tensor | 输入 | 长度 `num_rows + 1` 的 1-D int32/int64 行指针，位于 NPU；须从 0 开始、单调不减、末项等于 `indices.numel()` |
| indices | Tensor | 输入 | 1-D int32/int64 列号，与 `indptr` 同 dtype、同设备 |
| data | Optional[Tensor] | 输入 | 可选 1-D 逐条目 int32/int64 数据，与 `indices` 同 dtype、同设备、同长度；`data_as_order=True` 时其值必须是 `[0, nnz)` 的排列 |
| data_as_order | bool | 输入 | 是否把 `data` 当作输出 COO 的目标槽位，默认 `False` |

**返回值说明**：

返回 `(row, col, data)`：`row`、`col` 是长度 `nnz` 的 1-D 张量，dtype 与
`indices` 一致。`data_as_order=False` 时第三项为传入的 `data`（未传入时为
`None`）；`data_as_order=True` 时第三项恒为 `None`。

**功能说明**：

对齐 DGL `aten::CSRToCOO`：

- `data_as_order=False`：按 `indptr` 把每个存储位置展开为行号；`col` 与传入的 `data` 零拷贝返回；
- `data_as_order=True`：`data[e]` 是边 `e` 在输出 COO 中的目标槽位，按该槽位重排 `(row, col)`；DGL 的 data-as-order 分支返回空 data，因此第三项为 `None`；
- `data_as_order=True` 且未提供 `data` 时退化为普通转换，与 DGL 一致。

**注意事项**：

- 仅支持 Ascend 950（arch35）；A2/A3 不支持。
- 仅 int32/int64 索引；`indptr`、`indices`、`data` 必须同 dtype、同 NPU 设备。
- `indptr` 在 Host 侧校验：首项为 0、末项等于 `indices.numel()`、单调不减。
- 普通转换不合并重复边；行号按 `indptr` 行优先顺序展开。连续输入时 `col` 与传入的 `data` 直接返回（与输入共享存储）；非连续输入由 Host 拷贝为临时连续缓冲。
- `data_as_order=True` 且提供 `data` 时，输出使用 `-1` 哨兵检测重复或越界目标；只要存在不合法目标就抛 `RuntimeError`。该分支需要从设备读回校验标记，因此会同步；普通转换在输入非连续时也会因隐式拷贝而同步。
- 不提供 autograd；`data` 不支持 `requires_grad=True`。
- 行数较少且平均度数很高时按边并行（二分查找行号），否则按行并行；结果只取决于输入，与 AIV 核数无关。
- 不跟踪 DGL `COOMatrix` 的 `row_sorted` / `col_sorted` 标志。

**使用示例**：

```python
import torch
import ops_gnn

indptr = torch.tensor([0, 1, 3], dtype=torch.int64, device="npu")
indices = torch.tensor([0, 0, 1], dtype=torch.int64, device="npu")
row, col, data = ops_gnn.csr_to_coo(indptr, indices)
print(row)    # tensor([0, 1, 1], device='npu:0')
print(col)    # tensor([0, 0, 1], device='npu:0')
print(data)   # None

order = torch.tensor([2, 0, 1], dtype=torch.int64, device="npu")
row, col, data = ops_gnn.csr_to_coo(indptr, indices, order, True)
print(row)    # tensor([1, 1, 0], device='npu:0')
print(col)    # tensor([0, 1, 0], device='npu:0')
```

---

### coo_to_csr — COO 边表转 CSR

**产品支持情况：**

- <term>Ascend 950PR&950DT系列产品</term>：支持（arch35 原生 SIMT 计数排序内核）
- <term>Atlas A3系列产品</term>：支持
- <term>Atlas A2系列产品</term>：支持

**函数签名：**

```python
def coo_to_csr(
    row: Tensor,
    col: Tensor,
    num_rows: int,
    data: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor, Tensor]:
```

**参数说明：**

| 参数 | 类型 | 输入/输出 | 说明 |
|------|------|------|------|
| row | Tensor | 输入 | 1-D `torch.int32`/`torch.int64` 行号，长度 `E`，取值在 `[0, num_rows)` |
| col | Tensor | 输入 | 1-D 列号，与 `row` 同 dtype、同 device、同长度 |
| num_rows | int | 输入 | CSR 行数，非负且不超过 `2**32 - 1` |
| data | Optional[Tensor] | 输入 | 1-D 逐边数据，与 `row` 同 dtype、同 device、同长度；省略时输出数据为全局边号 |

**返回值说明：**

返回 `(indptr, indices, data)`，形状分别为 `[num_rows + 1]`、`[E]`、`[E]`，均为 1-D，
与 `row` 同 dtype、同 device。

**功能说明：**

把 COO 边表按行稳定地转成 CSR：同一行内的边保持输入相对顺序，空行不产生条目，重复边不合并。
`indptr` 由行直方图的主机端独占前缀和得到；`indices` 与 `data` 按 `indptr` 给出的游标回填。
省略 `data` 时输出数据为每条边的全局编号，与 DGL 的 `COOToCSR` 一致。

**注意事项：**

- 行号必须在 `[0, num_rows)` 内；越界或负数会抛 `RuntimeError`（由 `indptr` 末项与 `E` 是否相等兜底检测）。
- dtype 只支持 int32/int64，且 `row`/`col`/`data` 必须一致；int32 输入要求 `E <= INT32_MAX`。
- 支持非连续输入，内部会在当前 stream 上连续化。
- 结果只取决于输入，与 AIV 核数无关，可逐位比较；重复调用结果一致。
- 算子不是纯异步：行直方图的独占前缀和在 Host 完成，且 scatter 回填是最后一次设备操作，调用返回前会等待设备完成。
- 大规模行数会分成多个 band 重复两趟内核：arch22 按 UB 容量切分，arch35 按 lane 游标工作区上限切分。
- 不跟踪 DGL 的 `row_sorted`/`col_sorted` 标志；调用方如需保留请自行维护。

**使用示例：**

```python
import torch
import ops_gnn

row = torch.tensor([2, 0, 2], dtype=torch.int64, device='npu')
col = torch.tensor([1, 0, 3], dtype=torch.int64, device='npu')
indptr, indices, data = ops_gnn.coo_to_csr(row, col, 4)
# indptr   -> tensor([0, 1, 1, 3, 3], device='npu:0')
# indices  -> tensor([0, 1, 3], device='npu:0')
# data     -> tensor([1, 0, 2], device='npu:0')
```

---

### coo_is_nonzero — COO 边存在性判断

**产品支持情况：**

- <term>Ascend 950PR&950DT系列产品</term>：不支持
- <term>Atlas A3系列产品</term>：支持
- <term>Atlas A2系列产品</term>：支持

**函数签名：**

```python
def coo_is_nonzero(
    row: Tensor,
    col: Tensor,
    rows: Tensor,
    cols: Tensor,
) -> Tensor:
```

**参数说明：**

| 参数 | 类型 | 输入/输出 | 说明 |
|------|------|------|------|
| row | Tensor | 输入 | 1-D NPU int32/int64 COO 源节点 id，长度 E |
| col | Tensor | 输入 | 1-D NPU int32/int64 COO 目标节点 id，长度 E，dtype/device 与 `row` 一致 |
| rows | Tensor | 输入 | 1-D NPU 查询源节点 id，dtype/device 与 `row` 一致 |
| cols | Tensor | 输入 | 1-D NPU 查询目标节点 id，dtype/device 与 `row` 一致 |

**返回值说明：**

返回 1-D NPU 张量，形状为 `[max(rows.numel(), cols.numel())]`，dtype 与 `row` 一致。存在匹配边的位置为 `1`，不存在为 `0`。

**功能说明：**

语义对齐 DGL `aten::COOIsNonZero` 的底层逐对原语：按 COO 存储顺序扫描，任意一条匹配 `(row, col)` 的边即置 `1`，否则置 `0`。供 COO-only 图的 `g.has_edges_between` 使用。

**注意事项：**

- **前置条件：** `row`/`col` 必须是合法节点 id（`0 <= row < num_rows`、`0 <= col < num_cols`）。本算子不携带图行列数，因此不做越界校验；越界 id 会按未命中返回 `0`，而不是像 DGL CPU 版那样报 `Invalid row/col index`。DGL 的 `has_edges_between` 在 Python 层先用 `has_nodes` 预检并抛 `DGLError`，接入层必须保留该预检。
- `rows`/`cols` 长度必须相同，或其中一侧长度为 1 进行广播；两侧必须同时为空或同时非空。
- `row`/`col` 的边数不超过 `INT32_MAX`；查询数不超过 `INT32_MAX`。
- 在 A2/A3 上异步执行于当前 PyTorch NPU stream；如需在 Host 读取结果，请先 `torch.npu.synchronize()`。
- Host 按 `blocks = min(ceil(查询数 × 边数 / 262144), 查询数)` 选择并行度：
  每个 block 至少负责 1 个查询，因此查询数很少时按查询数封顶，单核比较次数可能超过
  256K（例如 Q=10、E=1e6 时约 1M 次）。
- 当前实现为线性扫描，复杂度为 `O(E × 查询数)`。

**使用示例：**

```python
import torch
import ops_gnn

row = torch.tensor([0, 1, 2, 0, 1], device='npu')
col = torch.tensor([1, 2, 0, 2, 0], device='npu')
rows = torch.tensor([0, 0], device='npu')
cols = torch.tensor([0, 1], device='npu')
flags = ops_gnn.coo_is_nonzero(row, col, rows, cols)
# tensor([0, 1], device='npu:0')
```

---

### index_sort — 稳定索引排序

**产品支持情况：**

- <term>Ascend 950PR&950DT系列产品</term>：支持
- <term>Atlas A3系列产品</term>：支持
- <term>Atlas A2系列产品</term>：支持

**函数签名：**

```python
def index_sort(
    inputs: Tensor,
    max_value: Optional[int] = None,
) -> Tuple[Tensor, Tensor]:
```

**参数说明：**

| 参数 | 类型 | 输入/输出 | 说明 |
|------|------|------|------|
| inputs | Tensor | 输入 | 1-D `torch.long` 非负整数键，必须位于 NPU |
| max_value | Optional[int] | 输入 | 键的上界（不含），即所有键均在 `[0, max_value)`；省略时取 `inputs.max() + 1` |

**返回值说明：**

返回 `(sorted_inputs, perm)`：排序后的键与产生它们的下标，均为 1-D `torch.long`，
长度与输入相同、与输入同 device。

**功能说明：**

对非负整数键做升序排序，API 对齐 `torch_geometric.utils.index_sort`。排序**稳定**：
相等键保持输入先后顺序，因此结果只由输入决定，与 AIV 核数无关，可逐位比较；
`perm` 可直接用于搬移任意载荷。

**注意事项：**

- `inputs` 必须是 1-D `torch.long`、位于 NPU，支持非连续输入。
- `max_value` 是调用方承诺的上界，不是被校验的属性：当它已能证明键位于 `2 ** 24` 以内时，
  算子不读取键，因此上界小于真实最大值属于未定义行为（与上游一致）。
  取值为 0 且输入非空、或为负数时抛错。
- 省略 `max_value`，或给定的上界超过 `2 ** 24` 时，算子会读取一次设备标量以选择实现路径，
  该调用包含设备同步；其余情况在当前 NPU stream 上异步执行。
- <term>Ascend 950PR&950DT系列产品</term>：使用原生 int64 稳定排序内核。
- <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：键全部小于 `2 ** 24`（16777216）时
  转成 float32 稳定排序再无损转回 int64，该范围内整数在 float32 中精确可表示；
  键的上界超过 `2 ** 24` 时回退 int64 排序。
- 空输入返回空键与空置换。

**使用示例：**

```python
import torch
import ops_gnn

keys = torch.tensor([2, 0, 2, 1], dtype=torch.long, device='npu')
sorted_keys, perm = ops_gnn.index_sort(keys, 3)
# sorted_keys -> tensor([0, 1, 2, 2], device='npu:0')
# perm        -> tensor([1, 3, 0, 2], device='npu:0')
```

---

### sort_edge_index — COO 边表排序

**产品支持情况：**

- <term>Ascend 950PR&950DT系列产品</term>：支持
- <term>Atlas A3系列产品</term>：支持
- <term>Atlas A2系列产品</term>：支持

**函数签名：**

```python
def sort_edge_index(
    edge_index: Tensor,
    edge_attr: Union[OptTensor, List[Tensor], str] = MISSING,
    num_nodes: Optional[int] = None,
    sort_by_row: bool = True,
) -> Union[Tensor, Tuple[Tensor, OptTensor], Tuple[Tensor, List[Tensor]]]:
```

**参数说明：**

| 参数 | 类型 | 输入/输出 | 说明 |
|------|------|------|------|
| edge_index | Tensor | 输入 | `(2, E)` 的 `torch.long` COO 边表，必须位于 NPU |
| edge_attr | Tensor / List[Tensor] | 输入（可选）| 每边一行的边属性，或这类张量组成的列表 |
| num_nodes | Optional[int] | 输入 | 节点数，须不小于 `edge_index.max() + 1`；省略时由 `edge_index.max() + 1` 推导 |
| sort_by_row | bool | 输入 | 为 True 时以源节点为主键，否则以目标节点为主键 |

**返回值说明：**

- 不传 `edge_attr`：只返回排好序的边表 `Tensor`；
- `edge_attr=None`：返回 `(edge_index, None)`；
- `edge_attr` 为 `Tensor`：返回 `(edge_index, edge_attr[perm])`；
- `edge_attr` 为 `list/tuple`：返回 `(edge_index, [attr[perm] for attr in edge_attr])`。

返回值均为 `torch.long` / 原属性 dtype，位于与输入相同的 NPU 上。

**功能说明：**

按「主键 + 次键」重排 COO 边表，API 对齐 `torch_geometric.utils.sort_edge_index`：
`sort_by_row=True` 时先按源节点、再按目标节点升序；`False` 时先按目标节点、再按源节点。
排序稳定，重复边保持输入顺序；边属性用同一置换搬移。

**注意事项：**

- `edge_index` 必须是 `(2, E)` 的 `torch.long`、位于 NPU，支持非连续输入；
  `EdgeIndex` 子类输入按普通张量处理，返回普通 `Tensor`。
- `num_nodes` 是调用方承诺的上界，不是被校验的属性；小于真实最大值时结果未定义（与上游一致）。
- 属性必须每边一行、与 `edge_index` 同 device；行数或 device 不符时抛错。
- 省略 `num_nodes` 时读取一次设备标量，该调用包含设备同步；其余情况在当前 stream 上异步执行。
- <term>Ascend 950PR&950DT系列产品</term>：构造 int64 复合键 `主键 * num_nodes + 次键` 单趟稳定排序；
  `num_nodes ** 2` 超出 int64 时改为「先次键、后主键」两趟稳定排序。
- <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：`num_nodes ** 2` 不超过 `2 ** 24` 时
  用 float32 复合键单趟排序；否则按「先次键、后主键」两趟稳定排序，与复合键结果逐位相同。
- 空边表返回 `(2, 0)`。

**使用示例：**

```python
import torch
import ops_gnn

edge_index = torch.tensor([[2, 1, 1, 0], [1, 2, 0, 1]], dtype=torch.long, device='npu')
edge_attr = torch.tensor([[1.], [2.], [3.], [4.]], device='npu')

sorted_index, sorted_attr = ops_gnn.sort_edge_index(edge_index, edge_attr)
# sorted_index -> tensor([[0, 1, 1, 2], [1, 0, 2, 1]], device='npu:0')
# sorted_attr  -> tensor([[4.], [3.], [2.], [1.]], device='npu:0')
```

---

### random_walk — NPU 随机游走

**函数签名：**

```python
def random_walk(
    row: Tensor,
    col: Tensor,
    start: Tensor,
    walk_length: int,
    p: float = 1,
    q: float = 1,
    coalesced: bool = True,
    num_nodes: Optional[int] = None,
    return_edge_indices: bool = False,
) -> Union[Tensor, Tuple[Tensor, Tensor]]:
```

**参数说明：**

| 参数 | 类型 | 输入/输出 | 说明 |
|------|------|-----------|------|
| row | Tensor | 输入 | COO 源节点，一维 `torch.int64` NPU Tensor |
| col | Tensor | 输入 | COO 目标节点，一维 `torch.int64` NPU Tensor，与 `row` 等长 |
| start | Tensor | 输入 | 游走起点，一维 `torch.int64` NPU Tensor |
| walk_length | int | 输入 | 游走步数，必须大于等于 0 |
| p | float | 输入 | node2vec 返回参数，必须有限且大于 0 |
| q | float | 输入 | node2vec BFS/DFS 参数，必须有限且大于 0 |
| coalesced | bool | 输入 | 为 True 时按 `(row, col)` 排序；为 False 时输入边须已按源节点分组 |
| num_nodes | Optional[int] | 输入 | 节点数；为 None 时由 `row`、`col`、`start` 的最大值推导 |
| return_edge_indices | bool | 输入 | 是否同时返回每一步的边位置 |

**返回值说明：**

返回 `node_seq`，其 dtype 为 `torch.int64`，shape 为 `[S, walk_length + 1]`。
当 `return_edge_indices=True` 时返回 `(node_seq, edge_seq)`，其中 `edge_seq` 的
dtype 为 `torch.int64`，shape 为 `[S, walk_length]`。孤立节点保持当前节点，
对应的 `edge_seq` 值为 `-1`。

**功能说明：**

从 COO 图上的多个起点执行均匀或 node2vec 偏置随机游走。Python 层在 NPU 上完成
COO 排序和 CSR 构造；Ascend 950 SIMT kernel 负责采样。当 `p=1, q=1` 时使用均匀
采样路径，否则按照 node2vec 转移概率执行拒绝采样。

**实现架构：**

- **Python 预处理**：参数校验、COO 排序、degree 统计及 CSR `rowptr` 构造
- **Host 层**：获取当前 PyTorch NPU stream 和 Philox seed/offset，计算 node2vec 整数门限
- **Kernel 模式**：Ascend C SIMT，每个线程负责一条 walk
- **输出路径**：`return_edge_indices=False` 时不写边序列

**注意事项：**

- `row`、`col`、`start` 必须位于同一 NPU 设备，节点编号满足 `0 <= index < num_nodes`
- `coalesced=False` 不会重新排列输入，边必须已经按源节点分组
- 排序开启时，edge index 对应排序后的 COO/CSR 位置
- 总边数及单节点出度不超过 `2^32-1`
- 仅支持前向计算；可使用 `torch.manual_seed(seed)` 固定 NPU 默认 Generator

**使用示例：**

```python
import torch
import ops_gnn

device = "npu:0"
row = torch.tensor([0, 1, 1, 2], dtype=torch.int64, device=device)
col = torch.tensor([1, 0, 2, 1], dtype=torch.int64, device=device)
start = torch.tensor([0, 2], dtype=torch.int64, device=device)

torch.manual_seed(202608)
nodes, edges = ops_gnn.random_walk(
    row, col, start, walk_length=8, p=0.5, q=2.0,
    return_edge_indices=True,
)
assert nodes.shape == (2, 9)
assert edges.shape == (2, 8)
```

---

### csr_get_row_nnz — CSR 每行非零元个数

**函数签名：**

```python
def csr_get_row_nnz(indptr: Tensor, rows: Tensor) -> Tensor:
```

按行 id 统计 CSR 每行存储的条目数（即入度/行长度）：

```text
out[i] = indptr[rows[i] + 1] - indptr[rows[i]]      # 0 <= rows[i] < num_rows
out[i] = 0                                          # rows[i] 越界或为负
```

| 参数 | 类型 | 说明 |
|------|------|------|
| `indptr` | Tensor | 长度 `num_rows + 1` 的 1 维 int32/int64，NPU；须从 0 开始、单调不减 |
| `rows` | Tensor | 1 维 int32/int64，与 `indptr` 同 dtype、同设备；可重复、无序、越界 |

**返回值**：与 `rows` 同 dtype、形状 `(len(rows),)` 的行长度。

```python
import torch
import ops_gnn

indptr = torch.tensor([0, 2, 2, 5, 9], dtype=torch.int64, device="npu")
rows = torch.tensor([0, 1, 2, 7], dtype=torch.int64, device="npu")
print(ops_gnn.csr_get_row_nnz(indptr, rows))   # tensor([2, 0, 3, 0], device='npu:0')
```

**限制与说明**

- 仅 int32/int64 索引；`indptr` 与 `rows` 必须同 dtype、同 NPU 设备。
- `rows` 中的越界 id（含负数）返回 0，不报错；重复与无序 id 按位置逐项计算。
- `indptr` 须为合法 CSR 行指针（首值为 0、逐元素非递减）；本算子只对两个边界做减法，不做值级校验，传入非法 `indptr` 会得到无意义结果（int64 可能为负、int32 可能回绕），不报错，需由调用方保证输入合法。
- arch22 在 UB 内暂存结果后用块拷贝写回，arch35 由 SIMT 线程逐个写回；调用在当前 NPU stream 上异步执行。
- 提供 `arch22`（A2/A3，`dav-2201`）与 `arch35`（950，`dav-3510`）原生内核。

---

### csr_get_data — CSR 边对查询

**函数签名：**

```python
def csr_get_data(
    indptr: Tensor,
    indices: Tensor,
    rows: Tensor,
    cols: Tensor,
    data: Optional[Tensor] = None,
    fill_value: float = -1,
) -> Tensor:
```

对每个 `(rows[i], cols[i])` 查询，在 CSR 的第 `rows[i]` 行中查找首个列号等于
`cols[i]` 的条目，返回它的值（对齐 DGL `CSRGetData`）：

```text
out[i] = data[edge]      # 命中，edge 为行内首个匹配条目
out[i] = edge            # 命中且未提供 data，返回全局边 id
out[i] = fill_value      # 未命中，或 rows[i] 不在 [0, num_rows) 内
```

`rows` 与 `cols` 长度相等，或其中一侧长度为 1 时广播；重复查询、重复边、乱序查询均按位置独立处理，重复边只取存储顺序中的第一条。

| 参数 | 类型 | 说明 |
|------|------|------|
| `indptr` | Tensor | 长度 `num_rows + 1` 的 1 维 int32/int64，NPU；须从 0 开始、单调不减、末项等于 `indices.numel()` |
| `indices` | Tensor | 1 维 int32/int64 边列号，与 `indptr` 同 dtype、同设备 |
| `rows` | Tensor | 1 维 int32/int64 查询行号，与 `indices` 同 dtype、同设备 |
| `cols` | Tensor | 1 维 int32/int64 查询列号，与 `rows` 同 dtype、同设备 |
| `data` | OptTensor | 可选 1 维逐条目值，长度等于 `indices.numel()`；dtype 决定输出 dtype，支持元素宽度为 1/2/4/8 字节的实数类型（含无符号整型）；不可带梯度 |
| `fill_value` | float | 未命中或行越界时写入的值，默认 `-1`；整型输出按目标 dtype 截断并按位回绕，因此 `-1` 对无符号类型即全 1 位模式 |

**返回值**：长度为 `max(len(rows), len(cols))` 的 1 维张量；提供 `data` 时 dtype 与 `data` 一致，否则与索引 dtype 一致。任一侧为空时返回空张量。

```python
import torch
import ops_gnn

indptr = torch.tensor([0, 3, 4, 6], dtype=torch.int64, device="npu")
indices = torch.tensor([5, 7, 5, 1, 2, 9], dtype=torch.int64, device="npu")
rows = torch.tensor([0, 0, 2, 3], dtype=torch.int64, device="npu")
cols = torch.tensor([5, 8, 9, 0], dtype=torch.int64, device="npu")
print(ops_gnn.csr_get_data(indptr, indices, rows, cols))   # tensor([0, -1, 5, -1])
```

**限制与说明**

- 仅 int32/int64 索引；`indptr`、`indices`、`rows`、`cols` 必须同 dtype、同 NPU 设备。
- `indptr` 在 Host 侧校验：首项为 0、末项等于 `indices.numel()`、单调不减；不满足时直接报错，避免内核越界读取。
- 列号不要求有序：按行内存储顺序扫描并取首个匹配；行号越界按未命中处理，不读取该行。
- `data` 按原始元素宽度拷贝，因此 float16、bfloat16、float32、float64 与各整数 dtype 均可；`fill_value` 按目标 dtype 转换，整型按 C 风格截断并回绕，超出 int64 范围会报错。
- `data` 不支持 autograd：`requires_grad=True` 会直接报错，需先调用 `.detach()`。
- A2/A3 使用 `arch22` AIV 内核（按查询分片、UB 暂存后块拷贝写回）；950 使用 `arch35` SIMT 内核（一线程一查询）。调用在当前 NPU stream 上异步执行。

---

### csr_get_data_and_indices — CSR 全匹配查询

**函数签名：**

```python
def csr_get_data_and_indices(
    indptr: Tensor,
    indices: Tensor,
    rows: Tensor,
    cols: Tensor,
    data: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
```

对每个 `(rows[i], cols[i])` 查询，返回 CSR 第 `rows[i]` 行中**所有**列号等于 `cols[i]`
的存储条目，按行内存储顺序排列。重复边全部返回。

本接口是 ops_gnn 的扩展接口：返回 `(out_edge_ids, out_data)` 两个数组，而不是 DGL
CPU/Ascend `CSRGetDataAndIndices` 的 `(matched_rows, matched_cols, data_or_edge_ids)`
三元组。需要对齐 DGL `edge_ids(..., return_uv=True)` 的 `(eu, ev, e)` 时，把每条存储
边的源节点数组作为 `data` 传入，则 `eu = out_data`、`ev = indices[out_edge_ids]`、
`e = out_edge_ids`；未提供 `data` 时 `out_data` 与 `out_edge_ids` 相同。

`rows` 与 `cols` 长度必须相同，或恰好一侧长度为 1 时广播；两侧长度不等且都大于 1 时
直接报错。结果按查询顺序分组：

```text
out_edge_ids[k], out_data[k] = (edge, data[edge])   # 提供 data 时
out_edge_ids[k], out_data[k] = (edge, edge)         # 未提供 data 时
```

`rows[i]` 越界（小于 0 或不小于 `num_rows`）或该行列号无匹配时贡献 0 个元素，不报错。
注意这与 DGL 参考实现不同：DGL 对越界 `rows` / `cols` 会报错，本接口沿用
`csr_get_data` 家族语义按无匹配处理。

| 参数 | 类型 | 说明 |
|------|------|------|
| `indptr` | Tensor | 长度 `num_rows + 1` 的 1 维 int32/int64，NPU；必须 0 开始、单调不减、末项等于 `indices.numel()` |
| `indices` | Tensor | 1 维 int32/int64 列号，与 `indptr` 同 dtype、同设备 |
| `rows` | Tensor | 1 维 int32/int64 查询行号，与 `indices` 同 dtype、同设备 |
| `cols` | Tensor | 1 维 int32/int64 查询列号，与 `rows` 同 dtype、同设备 |
| `data` | OptTensor | 可选 1 维条目值，长度等于 `indices.numel()`；dtype 决定第二个输出的 dtype，支持元素宽度为 1/2/4/8 字节的实数类型，不支持复数（含 complex32/complex64/complex128），不可携带梯度 |

**返回值**：`(out_edge_ids, out_data)` 两个等长 1 维张量，长度为全部匹配数量。
`out_edge_ids` 为全局边号，dtype 与 `indices` 一致；提供 `data` 时 `out_data` 的 dtype 与
`data` 一致，否则重复边号。查询侧为空、矩阵为空或无任何匹配时返回两个空张量。
`(0, 1)` / `(1, 0)` 按广播处理并返回空；`(0, N>1)` / `(N>1, 0)` 视为长度不匹配并报错。

```python
import torch
import ops_gnn

indptr = torch.tensor([0, 3, 4, 6], dtype=torch.int64, device="npu")
indices = torch.tensor([5, 7, 5, 1, 2, 9], dtype=torch.int64, device="npu")
rows = torch.tensor([0, 0, 2, 3], dtype=torch.int64, device="npu")
cols = torch.tensor([5, 8, 9, 0], dtype=torch.int64, device="npu")
edge_ids, values = ops_gnn.csr_get_data_and_indices(indptr, indices, rows, cols)
print(edge_ids)   # tensor([0, 2, 5])，行 0 的列 5 有两条（边号 0 与 2），行 2 的列 9 为边号 5
print(values)     # tensor([0, 2, 5])，未提供 data 时与边号相同
```

**限制与说明**

- 仅 int32/int64 索引；`indptr`、`indices`、`rows`、`cols` 必须同 dtype、同 NPU 设备。
- `indptr` 在 Host 侧校验：首项为 0、末项等于 `indices.numel()`、单调不减；不满足时直接报错，避免内核越界读取。
- 列号不要求有序：按行内存储顺序扫描并保留全部匹配；行号越界按无匹配处理，不读取该行。
- 输出长度在设备侧统计后回读一次，据此分配两个结果张量，再异步发起拷贝，因此结果不需要 Host 预分配。元数据校验（`.cpu()`）与长度回读（`total.item()`）各会同步一次，非连续输入还会在拷贝前后各同步一次，因此该调用不是全异步。
- 输出长度（全部查询的匹配总数）上限为 2^32 - 1 个元素，超过时直接报错，不会静默截断。
- 边号输出为全局存储下标，可再用于 `index_select` 等按边取值的算子。
- `data` 按原始元素宽度拷贝，因此 float16、bfloat16、float32、float64 与各整数 dtype 均可。
- `data` 不支持 autograd：`requires_grad=True` 会直接报错，需先调用 `.detach()`。
- A2/A3 使用 `arch22` AIV 内核（按查询分片、UB 暂存后块拷贝写回）；950 使用 `arch35` SIMT 内核（每个 SIMT 线程按查询分片，每个查询的行只扫描一次）。arch22 内核由 A2/A3 共用，当前实机验证覆盖 A2 与 950，A3 未单独实测。

---

### csr_get_row_data — CSR 行取值拼接

**函数签名：**

```python
def csr_get_row_data(
    indptr: Tensor,
    indices: Tensor,
    rows: Tensor,
    data: Optional[Tensor] = None,
) -> Tensor:
```

按 `rows` 给定的行号顺序，取出这些行的全部存储条目并首尾拼接为一维张量
（对齐 DGL `CSRGetRowData`）：

```text
out = concat([data[indptr[r] : indptr[r + 1]] for r in rows])   # 提供 data
out = concat([[indptr[r], ..., indptr[r + 1] - 1] for r in rows])  # 未提供 data，返回全局边 id
```

`rows` 中重复的 id 会重复贡献该行的全部条目；乱序 id 按 `rows` 的位置顺序输出；
不在 `[0, num_rows)` 内的 id 不贡献任何元素，也不报错。

| 参数 | 类型 | 说明 |
|------|------|------|
| `indptr` | Tensor | 长度 `num_rows + 1` 的 1 维 int32/int64，NPU；须从 0 开始、单调不减、末项等于 `indices.numel()` |
| `indices` | Tensor | 1 维 int32/int64 边列号，与 `indptr` 同 dtype、同设备 |
| `rows` | Tensor | 1 维 int32/int64 行号，与 `indptr` 同 dtype、同设备；可重复、可乱序、可越界 |
| `data` | OptTensor | 可选 1 维逐条目值，长度等于 `indices.numel()`；dtype 决定输出 dtype，支持元素宽度为 1/2/4/8 字节的实数类型（含无符号整型）；不可带梯度 |

**返回值**：长度为“所选行的存储条目总数”的 1 维张量；提供 `data` 时 dtype 与
`data` 一致，否则与索引 dtype 一致。空行列表、空矩阵或全部行号越界时返回空张量。

```python
import torch
import ops_gnn

indptr = torch.tensor([0, 3, 4, 6], dtype=torch.int64, device="npu")
indices = torch.tensor([5, 7, 5, 1, 2, 9], dtype=torch.int64, device="npu")
data = torch.tensor([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], dtype=torch.float32, device="npu")
rows = torch.tensor([2, 0], dtype=torch.int64, device="npu")
print(ops_gnn.csr_get_row_data(indptr, indices, rows, data))   # tensor([4.5000, 5.5000, 0.5000, 1.5000, 2.5000])
```

**限制与说明**

- 仅 int32/int64 索引；`indptr`、`indices`、`rows` 必须同 dtype、同 NPU 设备。
- `indptr` 在 Host 侧校验：首项为 0、末项等于 `indices.numel()`、单调不减；不满足时直接报错，避免内核越界读取。
- 输出长度取决于所选行的边数，调用会从设备回读一次总长度来申请输出；与 `csr_get_data` 一样，这次回读是调用内唯一的一次同步。
- `data` 按原始元素宽度拷贝，因此 float16、bfloat16、float32、float64 与各整数 dtype（含无符号）均可；`data` 不支持 autograd，`requires_grad=True` 会直接报错，需先调用 `.detach()`。
- 与 `csr_slice_rows` 的区别：本算子只产出拼接过的一维条目值，不构造输出 `indptr`，且 `data` 不限于索引 dtype。
- A2/A3 使用 `arch22` AIV 内核（按行分片、每行一次块拷贝，超长行分段）；950 使用 `arch35` SIMT 内核（一线程一片行）。调用在当前 NPU stream 上异步执行。

---

### gather_csr - CSR 分段展开

**函数签名：**

```python
def gather_csr(
    src: Tensor,
    indptr: Tensor,
    out: Optional[Tensor] = None,
) -> Tensor:
```

`gather_csr` 是 `segment_csr` 的逆向展开操作。令 `dim = indptr.dim() - 1`，
对每个 segment `i`，将 `src[..., i, ...]` 复制到：

```text
out[..., indptr[i]:indptr[i + 1], ...] = src[..., i, ...]
```

接口仅包含 `src`、`indptr` 和可选 `out`，不包含 `reduce`、`dim` 或
`dim_size` 参数。

| 参数 | 类型 | 说明 |
|------|------|------|
| `src` | Tensor | NPU Tensor；支持 float16、bfloat16、float32、int8、int16、int32、uint8、float64、int64 |
| `indptr` | Tensor | 同一 NPU 上的 int64 CSR 指针，最后一维非降序 |
| `out` | Optional[Tensor] | 可选输出；dtype、device、rank 和推导 Shape 必须匹配 `src` |

支持前缀广播、空段、空 Tensor，以及非连续的 `src`、`indptr` 和 `out`。
提供 `out` 时函数写入并返回原 Tensor；只提供前向计算。

**支持范围：**

| 项目 | 支持范围 |
|------|----------|
| 硬件 | Ascend 950PR（`dav-3510`）；Atlas A3系列产品、Atlas A2系列产品（`dav-2201`） |
| `src/out` dtype | float16、bfloat16、float32、int8、int16、int32、uint8、float64、int64 |
| `indptr` dtype | int64 |
| rank | `1 <= indptr.dim() <= src.dim()` |
| 布局 | 连续及非连续 Tensor |
| 特殊场景 | batch 广播、空段、空 Tensor、可选 `out` |
| 计算范围 | 仅前向 |

所有 dtype 均按原始字节复制，不进行数值计算或类型转换，因此结果与 CPU
参考实现逐位一致。float64 和 int64 属于 L2 功能路径，不参与性能验收。

**参数约束：**

- `src`、`indptr` 和可选 `out` 必须位于同一 NPU；
- `indptr.dim() <= src.dim()`，其前缀维可广播到 `src`；
- 当 `indptr.size(-1) > 0` 时，满足 `src.size(dim) == indptr.size(-1) - 1`；若 `indptr`
  的末维为空，则 `src.size(dim)` 必须为 `0`；
- 每行 `indptr` 非降序、值位于 `[0, endpoint]`，且 batch endpoint 相同；
- 未提供 `out` 时，输出的 `dim` 维长度为公共 endpoint；
- 提供 `out` 时，其 dtype、device、rank 和推导 Shape 必须匹配。

空 `src` 仍按 `indptr` endpoint 推导输出段维，并校验广播、单调性和范围；
`indptr` 为空时 endpoint 按 0 处理。

**实现说明：**

Host 层负责参数校验、`indptr` 广播、非连续 Tensor 规整、输出申请和 Tiling。
Ascend C Kernel 根据数据分布选择 `SegmentMajor` 或 `OutputMajor` 调度。
前者按 `(batch, segment)` 分核，后者在 segment 数过少或段长严重倾斜时按输出行
分核。完整且 32 字节对齐的 feature 使用 64 KB UB 重复缓冲区批量写出，其他
feature 按 16 KB tile 搬运。Kernel 使用当前 PyTorch NPU stream。

**使用示例：**

```python
import os
import torch
from ops_gnn import gather_csr

device_id = int(os.environ.get("NPU_DEVICE_ID", 0))
torch.npu.set_device(device_id)
src = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32, device="npu")
indptr = torch.tensor([0, 2, 5], dtype=torch.int64, device="npu")
out = gather_csr(src, indptr)
# [[1, 2], [1, 2], [3, 4], [3, 4], [3, 4]]
```

**构建与测试：**

```bash
# CPU 参考实现要求 torch_scatter >= 2.1.0。
cmake -S . -B build/cmake_release \
  -DNPU_ARCH=dav-3510 -DCMAKE_BUILD_TYPE=Release
cmake --build build/cmake_release -j4
export PYTHONPATH=$PWD/python
export NPU_DEVICE_ID=<device_id>
pytest -q test/gather_csr/arch35/test_gather_csr.py
python test/gather_csr/arch35/golden.py
python test/gather_csr/arch35/benchmark_gather_csr.py --ascendoptest \
  --ascendoptest-root /path/to/AscendOpTest
python test/gather_csr/arch35/benchmark_gather_csr.py --warmup 20 --iterations 101
```

---

### segment_mm — 分段矩阵乘

**函数签名：**

```python
def segment_mm(
    a: Tensor,
    b: Tensor,
    seglen_a: Tensor,
    b_trans: bool = False,
    out: OptTensor = None,
) -> Tensor:
```

按 `seglen_a` 把 `a` 的行切成连续块，每块与 `b` 中对应矩阵相乘，再把结果按行拼回：

```text
C[0:L0]     = a[0:L0]     @ b[0]
C[L0:L0+L1] = a[L0:L0+L1] @ b[1]
...
```

| 参数 | 类型 | 说明 |
|------|------|------|
| `a` | Tensor | `[N, k]`，float32，NPU |
| `b` | Tensor | `[R, k, n]`，float32；`b_trans=True` 时为 `[R, n, k]`，每个 `b[r]` 转置后参与乘法 |
| `seglen_a` | Tensor | 长度 `R` 的 int32/int64，非负，元素和为 `N`；可在 CPU 或同一 NPU |
| `b_trans` | bool | `b` 是否以转置形式 `[R, n, k]` 存储 |
| `out` | OptTensor | 预分配输出 `[N, n]`；不得与输入共享存储 |

**返回值**：`[N, n]`，float32，与输入同设备。

```python
import torch
import ops_gnn

a = torch.randn(18, 8, device="npu")
b = torch.randn(4, 8, 6, device="npu")
seglen = torch.tensor([10, 5, 0, 3], dtype=torch.int64)

c = ops_gnn.segment_mm(a, b, seglen)          # [18, 6]
```

**限制与说明**

- 仅支持 float32；half/double 会被拒绝并给出明确错误。
- 前向 only，无 autograd。块长度在 host 端读取，因此每次调用最多包含一次 device→host 拷贝。
- 零长度块输出全零，`k == 0` 时直接返回全零输出，均不启动内核。
- 校验 rank、dtype、设备、`len(seglen_a)`、`sum(seglen_a)`、非负长度、`k/n ≤ 65535`，以及 `out` 的形状/设备/连续/无梯度/不别名。段长校验对零维输入同样生效（`k == 0`、`n == 0`、`N == 0` 不会绕过）。
- 输入带 `requires_grad` 时直接报错（不支持 autograd，与 spmm 系列一致）。
- 段数远大于 Cube 核数时，逐段 host 发射开销会占主导（实测约 6 µs/段）；段数很大的场景建议合并为更少的调用。
- 当前仅提供 `arch22`（A2/A3，`dav-2201`）内核。

---

### csr_slice_rows — CSR 行切分

**函数签名：**

```python
def csr_slice_rows(indptr, indices, rows=None, *, start=None, end=None, data=None)
    -> (Tensor, Tensor, Tensor)
```

按行列表或连续行区间切出 CSR 子矩阵，返回 `(indptr, indices, data)`：

```text
rows 形式：  按 rows 的顺序拼接各行；重复行照常拼接，越界/负数行不产生元素
start/end：  取 [start, end)，边界数组整体减去 indptr[start]
```

| 参数 | 类型 | 说明 |
|------|------|------|
| `indptr` | Tensor | 长度 `num_rows + 1` 的 1 维 int32/int64，NPU |
| `indices` | Tensor | 1 维 int32/int64，与 `indptr` 同 dtype、同设备 |
| `rows` | OptTensor | 1 维行 id，可重复、无序、越界 |
| `start` / `end` | int | 连续区间，`0 <= start <= end <= num_rows` |
| `data` | OptTensor | 每条边的值，dtype 与索引一致；省略时输出全局边 id（与 `coo_to_csr` 约定一致） |

**返回值**：`(indptr, indices, data)`。`indptr` 长度为 `len(rows) + 1` 或 `end - start + 1`，`indices`/`data` 每个保留元素一项。

```python
import torch
import ops_gnn

indptr = torch.tensor([0, 2, 2, 5, 9], dtype=torch.int64, device="npu")
indices = torch.tensor([0, 3, 1, 2, 4, 0, 1, 2, 3], dtype=torch.int64, device="npu")

# 连续区间：out_indices 为视图，out_data 为生成的全局边 ID `[2, 3, 4]`
out_indptr, out_indices, out_data = ops_gnn.csr_slice_rows(
    indptr, indices, start=1, end=3)

# 行列表
out_indptr, out_indices, out_data = ops_gnn.csr_slice_rows(
    indptr, indices, torch.tensor([3, 0, 3], dtype=torch.int64, device="npu"))
```

**限制与说明**

- 仅 int32/int64 索引；`indptr`/`indices`/`rows`/`data` 必须同 dtype、同 NPU 设备。
- 行列表形式在单核上顺序构建边界前缀和，并读回一次总元素数用于裁剪输出；越界行按空行处理。
- 区间形式在设备上平移边界数组，并对 `indices` 和传入的 `data` 取切片。
  连续输入直接返回视图，非连续输入先转为连续张量。省略 `data` 时生成全局边 ID。
- 当前仅提供 `arch22`（A2/A3，`dav-2201`）内核。

---

### gather_mm — Gather 矩阵乘

**函数签名：**

```python
def gather_mm(
    a: Tensor,
    b: Tensor,
    idx_a: OptTensor = None,
    idx_b: OptTensor = None,
    out: OptTensor = None,
) -> Tensor:
```

按行索引取 `a` 与 `b` 的切片做矩阵乘：

```text
C[r, :] = A[idx_a[r], :] @ B[idx_b[r], :, :]        # C: [m, n]
```

| 参数 | 类型 | 说明 |
|------|------|------|
| `a` | Tensor | `[m, k]`，float32，NPU |
| `b` | Tensor | `[R, k, n]`，float32，与 `a` 同设备 |
| `idx_a` | OptTensor | 长度 `m` 的 int32/int64，取值 `[0, m)`；`None` 等价 `arange(m)` |
| `idx_b` | OptTensor | 长度 `m`，取值 `[0, R)`；`None` 等价 `arange(m)`（要求 `R >= m`） |
| `out` | OptTensor | 预分配输出 `[m, n]`；不得与任何输入共享存储 |

**返回值**：`[m, n]`，float32，与输入同设备。

```python
import torch
import ops_gnn

a = torch.randn(4, 8, device="npu")
b = torch.randn(3, 8, 6, device="npu")
idx_b = torch.tensor([1, 2, 0, 1], device="npu")

c = ops_gnn.gather_mm(a, b, idx_b=idx_b)          # [4, 6]
```

**限制与说明**

- 仅支持 float32；half/double 会被拒绝并给出明确错误。
- 前向 only，无 autograd。索引需在 host 端按 `idx_b` 做稳定排序分组，因此每次调用包含一次 device→host 拷贝。
- `k == 0`、`n == 0`、`m == 0` 直接返回全零/空输出，不启动内核。
- 索引越界、长度不匹配、dtype 不符、`out` 形状/设备/梯度不合法都会抛出 `RuntimeError`。
- 回写 AIV 的 UB 预算为 192 KB：需容纳 `16 * align8(n) + 4 * align8(ceil(m / blocks))` 字节（`blocks = min(m, min(AIC 核数, 20))`）。m/n 组合超出预算时在 host 端直接报错，不会静默跳过回写。
- 当前仅提供 `arch22`（A2/A3，`dav-2201`）内核。

### gather_mm_scatter — Gather 矩阵乘散射累加

**函数签名：**

```python
def gather_mm_scatter(
    a: Tensor,
    b: Tensor,
    idx_a: OptTensor = None,
    idx_b: OptTensor = None,
    idx_c: OptTensor = None,
    num_c: Optional[int] = None,
    out: OptTensor = None,
) -> Tensor:
```

在 `gather_mm` 的基础上按 `idx_c` 散射累加，`b` 的维度选择内核：

```text
B 3-D [R, k, n]:  C[idx_c[r], :]    += A[idx_a[r], :] @ B[idx_b[r], :, :]    # C: [num_c, n]
B 2-D [R, n]:     C[idx_c[r], :, :] += outer(A[idx_a[r], :], B[idx_b[r], :]) # C: [num_c, k, n]
```

| 参数 | 类型 | 说明 |
|------|------|------|
| `a` | Tensor | `[m, k]`，float32，NPU |
| `b` | Tensor | `[R, k, n]` 或 `[R, n]`，float32，与 `a` 同设备 |
| `idx_a` / `idx_b` | OptTensor | 长度 `m` 的 int32/int64；`None` 等价 `arange(m)` |
| `idx_c` | OptTensor | 散射目标，长度 `m`；`None` 退化为逐行写 |
| `num_c` | int, 可选 | 输出行数，默认 `max(idx_c) + 1`（`idx_c=None` 时为 `m`） |
| `out` | OptTensor | 预分配输出；进入内核前整块清零 |

**返回值**：`[num_c, n]`（B 3-D）或 `[num_c, k, n]`（B 2-D），float32，与输入同设备。

```python
import torch
import ops_gnn

a = torch.randn(4, 8, device="npu")
b = torch.randn(3, 8, 8, device="npu")
idx_b = torch.tensor([1, 2, 0, 1], device="npu")
idx_c = torch.tensor([0, 1, 0, 1], device="npu")

acc = ops_gnn.gather_mm_scatter(a, b, idx_b=idx_b, idx_c=idx_c)  # [2, 8]
```

**限制与说明**

- 仅支持 float32；half/double 会被拒绝并给出明确错误。
- `b` 为 3-D 时要求 `n % 8 == 0`，且 `out` 的起始地址需 32 字节对齐（带非零 storage offset 的视图会被拒绝）：原子累加写入的行首地址（`target * n` 个 float）需满足 32 字节对齐；2-D 路径无此限制。
- 前向 only，无 autograd；索引在 host 端分组，每次调用包含一次 device→host 拷贝。
- `m`、`k`、`n` 为 0 时直接返回清零后的输出，不启动内核。
- 索引越界、长度不匹配、dtype 不符、`out` 形状/设备/梯度不合法都会抛出 `RuntimeError`。
- 当前仅提供 `arch22`（A2/A3，`dav-2201`）内核。

### scatter — Scatter 系列归约

以下签名由各架构共用。A2 小节之前的参数与执行规则描述已有 arch35 实现；
A2 小节单独说明其 CPU 兼容行为和依赖。

`scatter` 系列的前向接口对齐 `torch_scatter` 2.1.2。最值平局规则见下文。

```python
ops_gnn.scatter(src, index, dim=-1, out=None, dim_size=None, reduce="sum")
ops_gnn.scatter_sum(src, index, dim=-1, out=None, dim_size=None)
ops_gnn.scatter_add(src, index, dim=-1, out=None, dim_size=None)
ops_gnn.scatter_mul(src, index, dim=-1, out=None, dim_size=None)
ops_gnn.scatter_mean(src, index, dim=-1, out=None, dim_size=None)
ops_gnn.scatter_min(src, index, dim=-1, out=None, dim_size=None)
ops_gnn.scatter_max(src, index, dim=-1, out=None, dim_size=None)
```

`scatter_min` 和 `scatter_max` 返回 `(out, arg_out)`，其他接口返回
`out`；`scatter_add` 与 `scatter_sum` 使用相同的归约语义。

以上七个公开 Python API 均无 `hot_target` 参数。原生 `scatter_forward` 绑定中的
`hot_target` 是仅在 arch35 生效的性能提示；A2 保留该参数以兼容绑定签名，
仍校验其值为 -1 或非负整数，但不用于 A2 调度。A2 专用原生入口
`scatter_a2_forward` 不接受该参数。

#### 参数

- `src`：输入 Tensor，支持 1 至 8 维。
- `index`：INT64 Tensor，可按 `torch_scatter` 规则广播到 `src`。
- `dim`：归约维度，支持负维度，默认为 `-1`。
- `out`：可选输出 Tensor；传入时在原对象上更新并保持对象身份。
- `dim_size`：可选输出归约维长度；省略时由 `index` 最大值推导。
- `reduce`：`sum`、`add`、`mul`、`mean`、`min` 或 `max`。

#### 数据类型与执行路径

| 级别 | `src/out` 数据类型 | 执行路径 | 支持的归约 |
|---|---|---|---|
| L1 | float16、bfloat16、float32、int8、int16、int32、uint8 | Ascend C NPU Kernel | 全部六种 |
| L2 | float64、int64 | 同步 CPU 回退并复制回原设备 | 全部六种 |

整数 `mean` 使用 floor 除法。多个输入元素在同一输出位置并列最值时，
`min/max` 的 `arg_out` 取这些元素沿 `dim` 的最大下标。`torch_scatter` 2.1.2
的 CPU 实现保留首次出现的最值。未写入位置的 `arg_out` 为 `src.size(dim)`，
未提供 `out` 时对应的值为零。接口支持显式 `dim_size`、空 Tensor、非连续
Tensor、无序或重复索引以及高冲突索引。
反向仅对加法型归约提供：`sum`/`add` 的源梯度为
`grad_src[i] = grad_out[index[i]]`，`mean` 再除以前向使用的除数：按 `index`
的元素个数统计每个输出位置的写入次数，`index` 沿 `dim` 未广播时即源元素个数，
`index` 沿 `dim` 广播（缺少该轴或长度为 1）时按 `index` 计数，与
`torch_scatter` 2.1.2 一致；`mul`/`min`/`max` 只提供前向，调用 `backward`
会抛出 `NotImplementedError`。传入 `out` 时为原地写入，不参与自动求导。

#### PyG 适配

`torch_geometric.utils.scatter` 的位置参数顺序为
`(src, index, dim, dim_size, reduce)`，而本接口对齐 `torch_scatter`，`out`
位于 `dim_size` 之前。直接把 `ops_gnn.scatter` 赋给
`torch_geometric.nn.aggr.base.scatter` 时，第 4 个位置参数会绑定到 `out`，
运行时报 `TypeError: out must be a tensor or None`。需要包一层：

```python
import ops_gnn
import torch_geometric.nn.aggr.base as aggr_base

def pyg_scatter(src, index, dim=0, dim_size=None, reduce="sum"):
    return ops_gnn.scatter(src, index, dim=dim, dim_size=dim_size,
                           reduce=reduce)

aggr_base.scatter = pyg_scatter   # MessagePassing 聚合
```

PyG 在模块导入时就绑定了 `softmax`/`scatter` 的名字，替换时要改实际调用模块。
以 `GATConv` 为例，替换 `gat_conv.softmax`，并区分 `index` 与 `ptr` 两条路径：

```python
import torch_geometric.nn.conv.gat_conv as gat_conv

def pyg_softmax(src, index, ptr=None, num_nodes=None):
    if ptr is not None:
        return ops_gnn.edge_softmax(src, ptr)
    return ops_gnn.scatter_softmax(src, index, dim=0, dim_size=num_nodes)

gat_conv.softmax = pyg_softmax
```

经包装后 `sum`/`add`/`mean` 仍保留自动求导，`mul`/`min`/`max` 仍仅前向。
环境安装 `torch_scatter` 时，PyG 的 `segment` 路径仍会调用
`torch_scatter.segment_csr`；在 NPU 上使用 `ptr` 路径时需在首次前向前完成
`softmax` 替换。

#### 示例

```python
import os
import torch
import ops_gnn

torch.npu.set_device(int(os.environ.get("NPU_DEVICE_ID", 0)))
src = torch.tensor([1.0, 2.0, 3.0, 4.0], device="npu")
index = torch.tensor([0, 1, 0, 1], dtype=torch.long, device="npu")

out = ops_gnn.scatter_sum(src, index)
# tensor([4., 6.], device='npu:0')

values, arg = ops_gnn.scatter_max(src, index)
# values: tensor([3., 4.], device='npu:0')
# arg:    tensor([2, 3], device='npu:0')
```

#### Ascend A2（910B，arch22）

以下规则适用于 A2 前向路径，语义参考固定为原版 `torch_scatter==2.1.2`
与 PyTorch 2.7.1 CPU 公开 API。其中，A2 的普通 min/max 平局保留首次有效
source 位置，上述 arch35 路径则选择最大下标。

#### A2 参数

- `src`：NPU 输入 Tensor，支持 1 至 8 维。
- `index`：与 src 同设备的 INT64 Tensor，可按 `torch_scatter` 规则广播到 `src`，允许无序和重复。
- `dim`：归约维度，支持负维度，默认为 `-1`。
- `out`：可选归约初值，dtype、device 及非归约维须与 src 相同；成功时原地更新，返回身份受下述 grad 状态规则影响。
- `dim_size`：可选输出归约维长度；无 out 且省略时由有效 index 推导。提供 out 时使用 out 的形状。
- `reduce`：`sum`、`add`、`mul`、`mean`、`min` 或 `max`。

#### A2 数据类型与执行路径

| 级别 | `src/out` 数据类型 | 执行路径 | 支持的归约 |
|---|---|---|---|
| L1 | float16、bfloat16、float32、int8、int16、int32、uint8 | A2 Ascend C；mean 使用符合条件的融合路径或原生 sum/count 组成 | 全部六种 |
| L2 | float64、int64 | 原版 torch_scatter CPU 扩展，D2H/H2D 后返回原 NPU 设备 | 全部六种 |

L1 无需安装 torch_scatter。L2 接受 PyTorch 2.7.1 和 2.12.0，要求安装针对
当前 PyTorch 编译且包含 CPU 扩展的原版 `torch_scatter==2.1.2`；
缺失时抛 ImportError，版本不匹配时抛 RuntimeError。
数值语义仍以 PyTorch 2.7.1 为参考；2.12.0 已完成独立 CPU 数值及 L2 等价核验，
前向 autograd 的版本差异见下文。此精确版本列表不代表支持其他 2.12.x 或其他版本。
L2 首次调用每种 dtype 会发出 RuntimeWarning。提供 out 时保留受支持的存储别名及 CPU 前向状态行为，
专用 min/max 的 value 和 INT64 arg 都返回 NPU；不通过降精度实现 FLOAT64/INT64 归约。

#### A2 的 out、计数与极值规则

- out 参与 sum/add 累加、mul 连乘及 min/max 比较；mean 先更新 out，再按 CPU 规则除计数。
- mean 按广播前 index 计数，count 使用 src dtype，溢出或舍入后将小于一的值置一。
  整数除法采用 floor；128 个 INT8 的一落入同桶时结果为 -128，300 个 UINT8 的一则为 1。
- min/max 仅严格改善时更新；普通平局保留沿 dim 的首次有效位置。
  已有 out 未被严格改善时，arg 保持 `src.size(dim)` 哨兵。
- 无 out 的 min/max 最终仍等于 CPU 初始化极值时，value 清零但 arg 保留哨兵。
  无命中桶为零；非空 src 的 mul 空桶为一，而整体空 src、无 out 时 mul 输出为零。
- 非连续 src/index 与广播零 stride 均可使用。非连续 out 的 sum/add/mean 原位写回，
  mul/min/max 抛 RuntimeError；重叠输入遵循 CPU 原语的校验和合法别名读写规则。

grad 开启时，requires_grad 叶子 out 的 sum/add/mean 在写入前报错，mul/min/max 在写入后报错。
sum/add/mean 的前置检查只校验原位修改是否合法，不写入 out，也不增加其版本计数。
requires_grad 叶子 view 的 mul 在 PyTorch 2.7.1 可成功；从
[PyTorch 2.8](https://github.com/pytorch/pytorch/releases/tag/v2.8.0) 起，
custom Function 增加了叶子 view 原位检查，该情形在写入后抛 RuntimeError。
适配层沿用运行时的检查，不绕过该版本差异；min/max 的叶子 view 也在写入后报错。

普通 inference out 在 inference_mode 外调用时先写入再报错，mean 只完成 sum 阶段。
若 inference out 同时是 requires_grad 叶子且 grad 开启，sum/add/mean 在 src 或 index
为普通 Tensor 时先报叶子原位错误，不写入 out；src/index/out 全为 inference Tensor 时，
则遵循 CPU 跳过 Autograd 前置检查的行为，仍在写入后报 inference 修改错误。
在 no_grad/inference_mode 中使用 requires_grad out，sum/add/mean 返回原对象，
mul/min/max 返回共享存储但 requires_grad=False 的另一 Tensor wrapper。
普通 out 成功时仍返回原对象。这里只保留前向异常与返回属性，backward 明确抛 NotImplementedError。

非空、紧凑一维 index 且 out 不与 src/index 共享字节时，优先使用稳定分组：
CPU 只从私有 index 快照构造 `rowptr`/rowlist，NPU 按原 source 行序执行 L1 数值归约。
默认启用索引元数据缓存，每次命中仍在 NPU 对完整 INT64 index 逐元素精确比较；
普通 owner 在不匹配时不写输出；部分无 out FLOAT32 Sum/add 热命中合并校验与归约，
仅在完整生产者完成且校验成功后公开私有输出。不匹配时丢弃私有结果，
在当前公开调用内重建后重跑，包括推导输出维度的变化。
`OPSGNN_SCATTER_GROUP_CACHE=0` 关闭复用，用于测量逐次冷构建成本。
其余路径在 NPU 统计物理 index 范围，仅取回每核 32 字节摘要。
精确校验、必要连续化、冷构建 D2H/H2D、归约和同步都计入完整接口时间。
内部校验 flags 通过有界资源池按设备和实际 stream 独占租赁；跨 stream 不复用同一资源。
可用时采用已注册 Host 映射并在 event 同步成功后读取，否则保留 D2H。
异步消费者保留 stream 生命周期记录；私有结果在完整生产者完成前强持所有权，完成后才公开。
池化不减少逐次完整索引校验。
mean 只有符合几何条件的无 out 浮点输入使用融合路径，其余保留原生 sum/count 组成。

#### A2 构建与测试

L1 功能、精度和 FLOAT16/FLOAT32 性能测试不依赖 torch_scatter。
完整功能与精度套件包含 FLOAT64/INT64 的 L2 用例，须先安装
原版 `torch_scatter==2.1.2` CPU 扩展，并与当前 PyTorch 2.7.1 或 2.12.0 编译匹配。
原数值语义参考为 PyTorch 2.7.1；2.12.0 为已核验 CPU 等价的兼容版本。
仅安装 Python 包或可导入包名并不足够，须能执行 CPU 扩展归约。

在已安装 PyTorch 2.7.1 或 2.12.0、setuptools、wheel、C++ 编译器和 Python 开发头文件的环境中，
可按以下方式从原版源码构建，包括没有匹配预编译 wheel 的 aarch64 环境。
`--no-deps` 与 `--no-build-isolation` 保留当前 PyTorch 安装并使用其构建头文件；
[上游构建选项](https://github.com/rusty1s/pytorch_scatter/blob/140d3ad677aae615767412873b90982cbf97d35d/setup.py)
`FORCE_ONLY_CPU=1` 限定只构建 CPU 扩展。

```bash
FORCE_CUDA=0 FORCE_ONLY_CPU=1 python3 -m pip install \
  --no-build-isolation --no-deps --no-binary=torch-scatter torch-scatter==2.1.2
python3 - <<'PYCPU'
import torch
import torch_scatter

assert torch.__version__.split("+", 1)[0] in ("2.7.1", "2.12.0")
assert torch_scatter.__version__ == "2.1.2"
src = torch.tensor([1., 2., 3.], dtype=torch.float64, device="cpu")
index = torch.tensor([0, 1, 0], dtype=torch.int64, device="cpu")
value = torch_scatter.scatter_mul(src, index, dim=0)
torch.testing.assert_close(value, torch.tensor([3., 2.], dtype=torch.float64), rtol=0, atol=0)
print(torch.__version__, torch_scatter.__version__, torch_scatter.__file__)
print("torch_scatter CPU extension: PASS")
PYCPU
```

依赖缺失时，pytest 仅跳过实际需要 L2 CPU 扩展的功能用例，并给出原因；
L1 用例、L1 无依赖验证及 L2 缺依赖错误契约继续执行。
跳过不计为通过，完整验收须安装依赖后执行全部用例。
CPU 等价核验及上述 autograd 版本差异说明不等于相应 PyTorch/CANN 组合
已通过完整设备验证；设备结果以实际验收记录为准。L2 仅接受 2.7.1 和 2.12.0。

加载所安装 CANN 的 `set_env.sh` 后，在仓库根目录执行：

```bash
CANN_TARGET=a2 NPU_ARCH=dav-2201 python3 -m pip install --no-build-isolation --no-deps -e .
CANN_TARGET=a2 NPU_DEVICE_ID=0 python3 -m pytest test/scatter/arch22/test_scatter.py -q \
  --junitxml=output/scatter-a2-functional.xml -o junit_family=xunit1
CANN_TARGET=a2 python3 test/scatter/arch22/benchmark_scatter.py \
  --device npu:0 --dtype float16 float32 --reduce sum mean min max \
  --official-shapes --json output/scatter-a2-performance.json
```

请选择空闲卡并替换设备编号。A2/A3 扩展位于 `python/ops_gnn/A2-A3/_pybind.so`，
kernel 为 `libopsgnn_npu_kernel-A2-A3.so`；验证时记录实际导入路径和库哈希。
普通 pytest 不自动执行巨型实验，性能脚本必须显式选择 shape 或 `--official-shapes`。
JUnit 按唯一 测试标识 保存 value/arg/out 比较次数与通过/失败数、新旧精度摘要和逐次记录；
CPU 参考生成不计作 NPU 比较，比较次数不等于唯一测试数，失败和跳过以 pytest 结果为准。

浮点精度采用 opbase 固定提交 `a5e8e716743b20bfb2ffa16e0213c4aa73b823b3`
的最新澄清版；旧版 `adbe441e9254676174937047457419b6e645e384` 仅并列诊断。
整数、arg 和 L2 使用严格比较。性能沿用原任务书 40 项 A100 表，官方参数下每项、每轮
均需 `T_A100/T_A2 >= 0.6`；mul、add 和其他 L1 dtype 缺少原数值时保留
`missing_baseline`，不能记为性能通过。完整资源、特殊值和验证规则见
[Scatter A2 设计](../experiment/design/scatter/scatter_A2_design.md)。

### spmm — CSR 通用聚合

```python
ops_gnn.spmm(
    indptr, indices, x=None, op="copy_lhs", reduce="sum",
    out=None, rhs=None, empty_value=None
) -> Tensor
```

使用 ops-gnn 自有 CSR Tensor 接口执行消息生成和目标行聚合，不依赖
`DGLGraph`、`SparseMatrix` 或 DGL FFI。

- `indptr`：目标行 CSR 指针，一维 NPU `int32` 或 `int64` Tensor。
- `indices`：CSR 边对应的源节点索引，dtype 和设备与 `indptr` 相同。
- `x`：源节点特征。`copy_rhs` 为兼容简写，也可以通过这里传入 CSR 顺序的边特征。
- `rhs`：二元消息操作使用的 CSR 顺序边特征。
- `op`：`copy_lhs`、`copy_rhs`、`add`、`sub`、`mul` 或 `div`。
- `reduce`：`sum`、`max`、`min` 或 `mean`。
- `out`：可选输出；输入需要梯度时不允许指定 `out`。
- `empty_value`：`max`/`min` 下空行（无入边）的输出值，取 `0`、`inf` 或 `-inf`；省略等价于 `0`。`sum`/`mean` 只允许省略或 `0`。

`copy_lhs` 使用 `x[indices]`，`copy_rhs` 直接使用边特征；二元操作计算
`op(x[indices], rhs)`，支持 PyTorch 广播。输入可以是一维标量特征或二维特征。
空 CSR 行在 `max`/`min` 下默认输出零，可用 `empty_value` 改为归约单位元（`-inf`/`inf`）。

```python
from ops_gnn import spmm

y = spmm(ptr, idx, node_features, reduce="sum")
y = spmm(ptr, idx, node_features, rhs=edge_features,
         op="mul", reduce="mean")
```

不需要梯度时，950（arch35）原生 SIMT Kernel 承担 `copy_lhs/copy_rhs` 与
`add/sub/mul/div` 全部消息操作，聚合覆盖 `sum/mean/max/min`，支持一维、二维
特征和广播，并直接实现 `empty_value`。A2/A3（arch22）上
`copy_lhs/copy_rhs + sum/max/min` 的不改形状调用继续使用迁移 Kernel；`mul + sum`
（float16/float32，二维或三维特征）使用融合的逐边乘、按行求和 Kernel；其余
二元消息、`mean`、高维特征和需要梯度的调用使用可求导的 NPU Tensor 组合实现。
`copy_rhs` 仅支持 float32；其他路径支持 float16 和 float32。A2/A3 的
`empty_value` 在 float32 的 `copy_lhs/copy_rhs` 内核路径上直接生效，其 float16
内核只支持 0，非零取值会走 Tensor 组合实现。

### spmm_coo — COO 通用聚合

```python
ops_gnn.spmm_coo(
    row, col, x=None, rhs=None, num_rows=None, num_cols=None,
    data=None, op="copy_lhs", reduce="sum", out=None, return_arg=False
) -> Tensor | (Tensor, (arg_x, arg_y))
```

直接以 COO 边表执行消息生成与目标节点聚合：对每条边 `e` 计算
`op(x[row[e]], rhs[data[e]])`，再按 `col[e]` 归约。

- `row` / `col`：一维 NPU `int32` 或 `int64` Tensor，分别是每条边的源、目标节点 id。
- `x`：源节点特征，`copy_lhs` 与二元操作使用。
- `rhs`：边特征，`copy_rhs` 与二元操作使用；`rhs.size(0)` 必须等于边数。
- `num_rows`：源节点数，缺省由 `x.size(0)` 推断；`num_cols`：目标节点数，省略 `out` 时必填。
- `data`：可选的边到 `rhs` 行映射，缺省为边在 COO 中的位置；dtype 与 `row` 相同。
- `op`：`copy_lhs`、`copy_rhs`、`add`、`sub`、`mul` 或 `div`。
- `reduce`：`sum`、`max` 或 `min`。
- `out`：可选输出，必须连续且不与输入共享存储。
- `return_arg`：`max`/`min` 下同时返回 `(arg_x, arg_y)`，即获胜消息的源节点 id
  与边 id，形状与 `out` 相同、dtype 与索引相同；`sum` 返回 `(None, None)`。

空目标行在 `sum` 下输出 `0`，`max` 输出 `-inf`，`min` 输出 `+inf`。原生 Kernel
支持 float16/float32、二维特征与三维批处理特征（`[节点, batch, dim]`），要求
参与计算的特征同秩且尾部形状一致。需要广播或秩不一致的 float32 调用走 NPU
Tensor 回退，float16 调用直接报错，与 DGL Ascend 分发一致。`max`/`min` 采用
严格比较，最先出现的极值获胜。

```python
from ops_gnn import spmm_coo

y = spmm_coo(row, col, x=node_features, num_cols=num_dst, reduce="sum")
y, (arg_x, arg_y) = spmm_coo(row, col, x=node_features, rhs=edge_features,
                             num_cols=num_dst, op="mul", reduce="max",
                             return_arg=True)
```

### bspmm — 批量 CSR 通用聚合

```python
ops_gnn.bspmm(
    indptr, indices, x=None, op="copy_lhs", reduce="sum",
    out=None, rhs=None
) -> Tensor
```

`bspmm` 与 `spmm` 支持相同的消息操作、归约、广播和 autograd。节点或边特征中
至少一个必须为三维或更高维。二元操作在数量维之后插入值为 1 的维度以对齐
特征 rank，再执行 PyTorch 广播；输出保留广播后的全部尾部特征维。950（arch35）
上 `bspmm` 同样走原生 SIMT Kernel，覆盖全部消息操作与归约，并把数量维之后的
所有维度折叠为批量维执行；A2/A3 上三维 FP16 `copy_lhs + sum/max/min` 使用迁移
的 BSpMM Kernel，更高维及其他组合由 NPU Tensor 运算完成。

```python
from ops_gnn import bspmm

# node_features: [K, 3, 1]，edge_features: [nnz, 2, 3, 4]
y = bspmm(ptr, idx, node_features, rhs=edge_features,
          op="mul", reduce="mean")
# y: [M, 2, 3, 4]
```


### spmm_csr_hetero — 异构 CSR 分段聚合

```python
ops_gnn.spmm_csr_hetero(
    indptr, indices, x=None, *, rel_ptr, dst_ptr, node_ptr, rel_src_type,
    op="copy_lhs", reduce="sum", out=None, rhs=None, empty_value=None
) -> Tensor

ops_gnn.spmm_csr_hetero_list(
    indptr_list, indices_list, x_list, src_types, dst_types,
    op="copy_lhs", reduce="sum"
) -> list[Tensor]
```

一次设备调用聚合异构图的全部关系，语义与 DGL 的 `SpMMCsrHetero` 一致。关系按
边类型顺序拼接：`indptr` 存放每条关系的 CSR 指针（每条关系 `dst_cnt_r + 1` 个），
`indices` 存放**关系源节点类型内部**的局部 id；内核读取源行时自动加上
`node_ptr[rel_src_type[r]]`，调用方无需手工平移。

- `indptr` / `indices` / `rel_ptr` / `dst_ptr` / `node_ptr` / `rel_src_type`：
  同一 NPU 上的一维 `int32` 或 `int64` Tensor，六者 dtype 必须一致。
- `rel_ptr`：`R + 1` 个非降边界，第 `r` 条关系在 `indices` 中的起始下标（即全局
  边号区间）；`rel_ptr[0] == 0`，`rel_ptr[-1] == indices.numel()`。
- `dst_ptr`：`R + 1` 个非降边界，关系 `r` 的输出是 `out[dst_ptr[r]:dst_ptr[r+1]]`，
  `dst_ptr[-1]` 为输出总行数；关系 `r` 的 CSR 指针块位于
  `indptr[dst_ptr[r] + r : dst_ptr[r+1] + r]`（每段 `dst_cnt_r + 1` 项，块内从 0 开始）。
- `node_ptr`：`T + 1` 个非降边界，`node_ptr[-1] == x.size(0)`；单节点类型时可传
  `[0, x.size(0)]`。
- `rel_src_type`：长度 `R`，取值 `[0, T)`，表示该关系的源节点类型。
- `x` / `rhs` / `op` / `reduce` / `out` / `empty_value`：与 `spmm` 相同。
  `copy_lhs` 使用 `x`，`copy_rhs` 通过 `rhs` 传入边特征，二元消息同时使用两者。

每条关系的 CSR 指针块是**局部**的：`indptr[dst_ptr[r] + r] == 0`，块尾等于该关系的
边数，块内单调不减；`indices` 的边窗口为 `[rel_ptr[r], rel_ptr[r+1])`。空关系（目标行数
为 0）不产生计算，空行按
`empty_value`（`max`/`min`，默认 0）或 0 写出。A2/A3（arch22）与 950（arch35）
各自有分段聚合内核，一次 launch 覆盖全部关系，不按关系循环调用 `spmm`。

```python
from ops_gnn import spmm_csr_hetero

out = spmm_csr_hetero(
    indptr, indices, node_features,
    rel_ptr=rel_ptr, dst_ptr=dst_ptr, node_ptr=node_ptr,
    rel_src_type=rel_src_type, op="copy_lhs", reduce="sum")
# out[dst_ptr[r]:dst_ptr[r + 1]] 是关系 r 的聚合结果
```

`spmm_csr_hetero_list` 是 Python 侧的薄封装：接收按关系的 `indptr_list`、
`indices_list` 与按节点类型的 `x_list`（`copy_rhs` 时为按关系的边特征），
自动拼接元数据并调用一次 `spmm_csr_hetero`，最后按关系切分输出。输出顺序跟随
关系顺序，因此 `dst_types` 只做长度校验。二元消息需要同时给出节点特征与边特征，
请直接使用 `spmm_csr_hetero`。


### sddmm_csr — CSR 广义 SDDMM

```python
ops_gnn.sddmm_csr(
    indptr, indices, lhs=None, rhs=None, op="dot",
    lhs_target="u", rhs_target="v", out=None
) -> Tensor
```

在 CSR 上逐边计算 `phi(lhs[lhs_target], rhs[rhs_target])`。CSR 的行是
`src`（target 0），列是 `dst`（target 2），边序号是 `edge`（target 1）。

- `op`：`dot`、`add`、`sub`、`mul`、`div`、`copy_lhs`、`copy_rhs`。
- `lhs_target` / `rhs_target`：`u/src/0`、`e/edge/1`、`v/dst/2`。
- `indptr` / `indices`：同一 NPU 上的一维 `int32`/`int64` CSR，二者 dtype 必须一致；
  `indptr` 非空、单调不减，且 `indptr[0] == 0`、`indptr[-1] == nnz`，`indices` 非负。
- `lhs` / `rhs`：同一 NPU、同 dtype、同 feature_dim 的一维或二维特征；
  `copy_lhs`/`copy_rhs` 只使用一个。
- `out`：可选输出；形状必须与结果一致，且与特征同设备、同 dtype、连续、
  `requires_grad=False`，不能与 `indptr`、`indices`、`lhs`、`rhs` 共享 storage。

`dot` 返回 `(nnz,)`；其他 op 返回 `(nnz, feature_dim)`；一维输入会按
`(rows, 1)` 处理并在最后 squeeze。仅支持 arch22 上的 float16/float32；
不支持 autograd、hetero、广播和 float64，超出范围时应使用 DGL 原生路径。

```python
from ops_gnn import sddmm_csr

edge_dot = sddmm_csr(ptr, idx, lhs, rhs, op="dot")
edge_sum = sddmm_csr(ptr, idx, lhs, rhs, op="add")
copied = sddmm_csr(ptr, idx, lhs, None, op="copy_lhs", lhs_target="v")
```

测试位于 `test/sddmm_csr/arch22/`。

### update_grad_minmax — hetero max/min 反向的条件原子 scatter-add

```python
ops_gnn.update_grad_minmax(feat, idx, idx_etype, type, out=None, dim_size=None) -> Tensor
```

对应 DGL `UpdateGradMinMax_hetero` 的单关系原语：对 `feat` 的每个元素 `(r, c)`，
当 `idx_etype[r, c] == type` 时执行 `out[idx[r, c], c] += feat[r, c]`（原子加）。
典型用途是 hetero 图 SpMM `max`/`min` 归约的反向：把一个关系的输出梯度写回
`type` 指定的节点/边类型的输入梯度。多关系遍历与 `copy_lhs` 的 (src, dst)
ntype 去重由调用方负责，与 DGL 原生 host 层的分工一致。

- `feat`：NPU 上的 float32，1~8 维；首维为梯度行，其余维展平为 feature_dim。
- `idx` / `idx_etype`：与 `feat` 同形，dtype 必须一致（int32 或 int64）；
  `idx` 取值必须落在 `[0, out.size(0))`，不做运行时边界检查。
- `type`：关系 id；`copy_lhs` 时为 src ntype，`copy_rhs` 时为 etype。
- `out`：预先初始化（通常为 0）的累加器，形状 `(M,) + feat.shape[1:]`，
  原地累加并返回，不能与任何输入共享 storage；省略时按 `dim_size` 分配零张量。
- 仅 arch22；不支持 autograd（该算子本身就是反向阶段）、float16/float64。
- `copy_lhs` 与 `copy_rhs` 共用同一 kernel，仅 `type` 的取值不同。

```python
from ops_gnn import update_grad_minmax

# dZ：某关系的输出梯度；arg/arg_etype：前向 max/min 产生的 argmax/argmin 与关系标记
grad_in = torch.zeros(num_src_nodes, d, device="npu")
update_grad_minmax(dZ, arg, arg_etype, src_ntype, grad_in)
# 或者不预设 out，由 dim_size 分配零累加器
grad_in = update_grad_minmax(dZ, arg, arg_etype, src_ntype, dim_size=num_src_nodes)
```

测试位于 `test/update_grad_minmax/arch22/`。

### backward_segment_cmp — Segment min/max 反向的直接散射赋值

```python
ops_gnn.backward_segment_cmp(feat, arg, m) -> Tensor
```

对应 DGL `BackwardSegmentCmp`：对展平特征中的每个元素 `(r, c)`，当
`arg[r, c] >= 0` 时执行 `out[arg[r, c], c] = feat[r, c]`，负数索引跳过。
输出形状为 `(m,) + feat.shape[1:]`，预先清零，因此未覆盖的位置保持 0。

- `feat`：NPU 上的 float32，至少为 1 维；首维之外的维度展平为特征维。
- `arg`：同一 NPU 上的 int32 或 int64，与 `feat` 同形。每个展平特征列内的
  非负索引必须唯一且位于 `[0, m)`；运行时不检查唯一性与边界。
- `m`：非负输出首维长度；非连续输入会转换为连续输入。
- 仅支持 arch22。直接拷贝会保留 NaN、±Inf 和 ±0；该算子本身属于反向阶段，
  不提供高阶自动微分。

```python
from ops_gnn import backward_segment_cmp

grad_in = backward_segment_cmp(grad_out, arg, num_input_rows)
```

测试位于 `test/backward_segment_cmp/arch22/`。

### csr_row_wise_sampling_biased — 按 tag 分桶的偏置 CSR 行采样

```python
ops_gnn.csr_row_wise_sampling_biased(
    indptr, indices, rows, num_samples, tag_offset, bias,
    replace=False, data=None, seed=None
) -> (row, col, data)
```

对应 DGL `CSRRowWiseSamplingBiased`：`tag_offset` 形状为
`[num_nodes, num_tags + 1]`，把每行的边窗口切成 `num_tags` 个桶；每次抽样先按
`剩余边数 * bias[桶]` 选桶，再在桶内均匀选边。`bias <= 0`（负数/NaN 会被 clamp 为 0）
的桶不会被选中。

- `bias`：float32/float64，负数与 NaN 归零后转 float32。
- `num_samples`：`-1` 选所有正 bias 边，`0` 空结果，其余为 fanout。
- `replace`：是否允许重复采样；`data` 可选，提供时返回 CSR data 值，否则返回全局边 id。
- 越界 seed 行按空行处理；`seed` 固定时可复现。
- 仅 arch22 前向，不支持 autograd、异构图、3D/batched。

```python
from ops_gnn import csr_row_wise_sampling_biased

row, col, edge = csr_row_wise_sampling_biased(
    indptr, indices, seeds, 8, tag_offset, bias, replace=False, seed=42)
```

测试位于 `test/csr_row_wise_sampling_biased/arch22/`。

### coo_row_wise_topk — COO 行 top-k 选择

```python
ops_gnn.coo_row_wise_topk(
    row, col, rows, k, weight, ascending=False
) -> (row, col, data)
```

对应 DGL `COORowWiseTopk`：把 COO（按行稳定排序、原始边 id 作为 CSR data）
组装为 CSR 后调用 CSR top-k；`weight` 按边 id 索引；返回的 `data` 为原始 COO 边 id。

- `k`：`-1` 选全部、`0` 空结果、其余为 fanout；`ascending=True` 取最小 k 条。
- `weight`：float32、float64、int32、int64。
- 越界 seed 行按空行处理；仅 arch22 前向，不支持 autograd、异构图、3D/batched。

```python
from ops_gnn import coo_row_wise_topk

out_row, out_col, edge = coo_row_wise_topk(row, col, seeds, 8, weight)
```

测试位于 `test/coo_row_wise_topk/arch22/`。

### csr_row_wise_topk — CSR 行 top-k 选择

```python
ops_gnn.csr_row_wise_topk(
    indptr, indices, rows, k, weight, ascending=False, data=None
) -> (row, col, data)
```

对应 DGL `CSRRowWiseTopk`：对每个 seed 行的邻居按 `weight` 选 top-k。
`ascending=True` 取最小的 k 条；`k == -1` 选全部边，`k == 0` 空结果。

- `weight`：按边 id 索引的一维权重；支持 `float32`、`float64`、`int32`、`int64`
  （非 float32 会先平移为 `weight - min` 再转 float32，保持行内顺序不变）。
- `data` 可选：提供时返回 CSR data 值，否则返回全局边 id。
- 越界 seed 行按空行处理；行宽超过 UB 窗口（910B3 上约 992）时抛出异常。
- 仅 arch22 前向，不支持 autograd、异构图、3D/batched。

```python
from ops_gnn import csr_row_wise_topk

row, col, edge = csr_row_wise_topk(indptr, indices, seeds, 8, weight)
```

测试位于 `test/csr_row_wise_topk/arch22/`。

### csr_row_wise_per_etype_sampling_uniform — 按边类型分组的 COO 行均匀采样

```python
ops_gnn.csr_row_wise_per_etype_sampling_uniform(
    row, col, rows, eid2etype_offset, num_samples,
    replace=False, data=None, seed=None
) -> (row, col, data)
```

对应 DGL `CSRRowWisePerEtypeSamplingUniform`：COO 边按边类型连续存放，
`eid2etype_offset` 给出每个边类型的边 id 区间；对每个边类型分别在其子图上做
uniform 行采样，最后按边类型顺序（etype-major）拼接返回。

- `eid2etype_offset`：长度 `num_etypes + 1`，从 0 开始、单调不减、最后等于 `row.numel()`。
- `num_samples`：可为单个 int（所有边类型共用）或长度 `num_etypes` 的序列；
  `-1` 选该行全部边，`0` 跳过该边类型，其余为 fanout。
- `replace`：是否允许重复采样；`data` 可选，提供时返回 COO data 值，否则返回全局边 id。
- 越界 seed 行按空行处理；`seed` 固定时可复现。
- 仅 arch22 前向，不支持 autograd、异构图、3D/batched。

实现说明：当前 COO→CSR 子图转换在 host 侧完成（未移植 DGL 的 coo2csr 缓存），
采样内核仍为 AscendC。

```python
from ops_gnn import csr_row_wise_per_etype_sampling_uniform

r, c, e = csr_row_wise_per_etype_sampling_uniform(
    coo_row, coo_col, seeds, eid2etype_offset, num_samples=[8, 4, -1], seed=42)
```

测试位于 `test/csr_row_wise_per_etype_sampling_uniform/arch22/`。

### coo_row_wise_sampling_uniform — COO 行均匀采样

```python
ops_gnn.coo_row_wise_sampling_uniform(
    row, col, rows, num_samples, replace=False, seed=None
) -> (row, col, data)
```

对应 DGL `COORowWiseSamplingUniform`：把 COO（按行稳定排序）组装为 CSR 后调用
CSR 均匀采样，返回的 `data` 为原始 COO 边 id。

- `num_samples`：`-1` 选全部、`0` 空结果、其余为 fanout。
- `replace` 控制是否有放回；`seed` 固定可复现；越界 seed 行按空行处理。
- 仅 arch22 前向，不支持 autograd、异构图、3D/batched。

```python
from ops_gnn import coo_row_wise_sampling_uniform

out_row, out_col, edge = coo_row_wise_sampling_uniform(row, col, seeds, 8, seed=42)
```

测试位于 `test/coo_row_wise_sampling_uniform/arch22/`。

### csr_row_wise_sampling_uniform — CSR 行均匀邻居采样

```python
ops_gnn.csr_row_wise_sampling_uniform(
    indptr, indices, rows, num_samples, replace=False, data=None, seed=None
) -> Tuple[Tensor, Tensor, Tensor, Tensor]
```

对应 DGL `CSRRowWiseSamplingUniform`：对 `rows` 指定的每个 CSR 行，从该行的
邻居中等概率采样 `num_samples` 条边（允许重复时用 `replace=True`）。

- `indptr` / `indices` / `rows`：同一 NPU 上的一维 `int32`/`int64`，三者 dtype 必须一致；
  `rows` 中的越界行按空行处理（返回 0 条边）。
- `num_samples`：`-1` 表示选取该行全部边；`0` 返回空结果；其余为 fanout。
  不放回时实际条数为 `min(fanout, degree)`；放回时非空行固定为 `fanout` 条。
- `replace`：是否允许重复采样。
- `data`：可选 CSR data；提供时返回值中的 `data` 为对应 CSR data 值，
  否则为全局边序号（`indptr[row] + local_index`）。
- `seed`：随机种子；`None` 时自动生成。固定 `seed` 可复现。

返回 `(row, col, data, out_ptr)`，全部与 `indptr` 同 dtype、同 device；
`out_ptr` 长度为 `rows.numel() + 1`，是采样结果的 CSR 指针。

```python
from ops_gnn import csr_row_wise_sampling_uniform

row, col, edge, ptr = csr_row_wise_sampling_uniform(
    indptr, indices, rows, num_samples=8, replace=False, seed=42)
```

仅支持 arch22 前向；不支持 autograd、异构图和 3D/batched 输入。
测试位于 `test/csr_row_wise_sampling_uniform/arch22/`。

### csr_row_wise_sampling — 带概率/掩码的 CSR 行采样

```python
ops_gnn.csr_row_wise_sampling(
    indptr, indices, rows, num_samples, prob,
    replace=False, data=None, seed=None
) -> (row, col, data)
```

对应 DGL `CSRRowWiseSampling`：按 `prob` 权重对每个 seed 行的邻居采样，
`prob <= 0` 的边不会被选中。

- `prob`：长度等于 `indices.numel()` 的一维权重/掩码；支持 `float32`、`float64`
  （转 float32）、`int8`/`uint8`（非零视为 1.0）。
- `num_samples`：`-1` 选该行所有 `prob > 0` 的边（CSR 顺序），`0` 空结果，
  其余为 fanout。不放回时实际条数 `min(fanout, 正权重边数)`；放回时非空行固定
  `fanout` 条。
- `replace`：是否允许重复采样；`data` 可选，提供时返回 CSR data 值，否则返回全局边 id。
- 越界 seed 行按空行处理；`seed` 固定时可复现。
- 仅 arch22 前向，不支持 autograd、异构图、3D/batched。

```python
from ops_gnn import csr_row_wise_sampling

row, col, edge = csr_row_wise_sampling(
    indptr, indices, seeds, 8, prob, replace=False, seed=42)
```

测试位于 `test/csr_row_wise_sampling/arch22/`。

### coo_row_wise_sampling — COO 概率/掩码加权行采样

```python
ops_gnn.coo_row_wise_sampling(
    row, col, rows, num_samples, prob, replace=False, seed=None
) -> (row, col, data)
```

对应 DGL `COORowWiseSampling`：把 COO（按行稳定排序、原始边 id 作为 CSR data）
组装为 CSR 后调用加权 CSR 采样；`prob` 按边 id 索引，`prob <= 0` 的边不选；
返回的 `data` 为原始 COO 边 id。

- `prob`：float32、float64（转 float32）、int8/uint8（非零 mask）。
- `num_samples`：`-1` 选全部正权重边、`0` 空结果、其余为 fanout。
- `replace` 控制是否有放回；`seed` 固定可复现；越界 seed 行按空行处理。
- 仅 arch22 前向，不支持 autograd、异构图、3D/batched。

```python
from ops_gnn import coo_row_wise_sampling

out_row, out_col, edge = coo_row_wise_sampling(row, col, seeds, 8, prob, seed=42)
```

测试位于 `test/coo_row_wise_sampling/arch22/`。

### coo_row_wise_per_etype_sampling — COO 按边类型加权行采样

```python
ops_gnn.coo_row_wise_per_etype_sampling(
    row, col, rows, eid2etype_offset, num_samples,
    prob_or_mask=None, replace=False, data=None, seed=None
) -> (row, col, data)
```

对应 DGL `COORowWisePerEtypeSampling`：`eid2etype_offset` 给出各边类型的边 id
窗口，每个边类型独立转成 CSR 切片并用该类型的概率/掩码加权采样。`prob_or_mask`
中 `None`（或整体为 `None`）表示该边类型均匀采样。

- `num_samples`：单个 fanout 或每个边类型一个值（`-1` 全选、`0` 跳过）。
- `data` 可选：提供时返回 COO data 值，否则返回全局边 id；输出按边类型分组。
- 越界 seed 行按空行处理；仅 arch22 前向，不支持 autograd、异构图、3D/batched。

```python
from ops_gnn import coo_row_wise_per_etype_sampling

out_row, out_col, edge = coo_row_wise_per_etype_sampling(
    row, col, seeds, eid2etype_offset, [8, 8, 8], prob_or_mask=[p0, None, p2], seed=42)
```

测试位于 `test/coo_row_wise_per_etype_sampling/arch22/`。

### csr_row_wise_sampling_uniform_fused — 融合 seed 映射的 CSR 行均匀采样

```python
ops_gnn.csr_row_wise_sampling_uniform_fused(
    indptr, indices, rows, num_samples, replace=False, data=None,
    seed_mapping=None, seed=None
) -> (block_indptr, picked_rows, picked_cols, picked_data, seed_mapping, new_seed_nodes)
```

对应 DGL `CSRRowWiseSamplingUniformFused`：在 uniform 行采样基础上，同时维护
seed 节点到采样结果行位置的映射。

- 采样语义与 `csr_row_wise_sampling_uniform` 一致：`num_samples == -1` 选全部边，
  `0` 空结果，其余为 fanout；`replace` 控制是否有放回；越界 seed 行按空行处理。
- `picked_rows` 返回的是**行位置**（`rows` 的下标），不是顶点 id。
- `block_indptr` 长度为 `rows.numel() + 1`，是采样结果的 CSR 指针。
- `seed_mapping` 可选：提供时原地更新，使 `seed_mapping[rows[i]] = i`
  （越界行跳过，重复行后者覆盖前者）；同时返回 `new_seed_nodes = rows.clone()`。
  不提供时两者均为 `None`。
- `data` 可选；提供时 `picked_data` 为 CSR data 值，否则为全局边序号。
- `seed` 固定时可复现。仅 arch22 前向，不支持 autograd、异构图、3D/batched。

```python
from ops_gnn import csr_row_wise_sampling_uniform_fused

mapping = torch.full((num_nodes,), -1, dtype=torch.int32).npu()
ptr_out, row_pos, col, edge, mapping, new_seed = \
    csr_row_wise_sampling_uniform_fused(
        indptr, indices, rows, 8, seed_mapping=mapping, seed=42)
```

测试位于 `test/csr_row_wise_sampling_uniform_fused/arch22/`。

### sddmm_coo — COO 广义 SDDMM

```python
ops_gnn.sddmm_coo(
    row, col, lhs=None, rhs=None, op="dot",
    lhs_target="u", rhs_target="v", out=None
) -> Tensor
```

在 COO 上逐边计算 `phi(lhs[lhs_target], rhs[rhs_target])`。`row` 是每边的
`src` 索引，`col` 是 `dst` 索引，边序号是 `edge`（target 1）。

- `op`：`dot`、`add`、`sub`、`mul`、`div`、`copy_lhs`、`copy_rhs`。
- `lhs_target` / `rhs_target`：`u/src/0`、`e/edge/1`、`v/dst/2`。
- `row` / `col`：同一 NPU 上等长的一维 `int32`/`int64` 索引，二者 dtype 必须一致；
  取值非负，`src`/`dst` target 下还需小于对应特征的行数。
- `lhs` / `rhs`：同一 NPU、同 dtype、同 feature_dim 的一维或二维特征；
  `copy_lhs`/`copy_rhs` 只使用一个。
- `out`：可选输出；形状必须与结果一致，且与特征同设备、同 dtype、连续、
  `requires_grad=False`，不能与 `row`、`col`、`lhs`、`rhs` 共享 storage。

`dot` 返回 `(nnz,)`；其他 op 返回 `(nnz, feature_dim)`；一维输入会按
`(rows, 1)` 处理并在最后 squeeze。仅支持 arch22 上的 float16/float32；
不支持 autograd、hetero、广播和 float64，超出范围时应使用 DGL 原生路径。
输出顺序与输入 `row`/`col` 的边顺序一致，不要求排序。

```python
from ops_gnn import sddmm_coo

edge_dot = sddmm_coo(row, col, lhs, rhs, op="dot")
edge_sum = sddmm_coo(row, col, lhs, rhs, op="add")
copied = sddmm_coo(row, col, lhs, None, op="copy_lhs", lhs_target="v")
```

测试位于 `test/sddmm_coo/arch22/`。

### disjoint_union_coo — 多个 COO 合并（对齐 DGL `DisjointUnionCoo`）

```python
ops_gnn.disjoint_union_coo(
    sources, dests, num_rows, num_cols, datas=None
) -> Tuple[Tensor, Tensor, OptTensor, int, int]
```

按 DGL `DisjointUnionCoo` 的语义把多个 COO 矩阵按累积偏移拼成一个。第 `i` 个矩阵贡献：

- `sources[i] + sum(num_rows[:i])` 作为行索引；
- `dests[i] + sum(num_cols[:i])` 作为列索引；
- `datas[i] + sum(nnz[:i])` 作为 data，其中 `nnz[j] = sources[j].numel()`。

`datas[i]` 为 `None` 时该矩阵用全局边序号 `sum(nnz[:i]) + arange(nnz[i])` 填充，
等价于 DGL 为无 data 的 COO 隐式构造的 `Range(0, nnz)`。当所有矩阵都没有 data 时，
返回的 data 为 `None`。这就是 `dgl.batch` 在底层把一批图的边表合并成一张大图时
走的路径。

- `sources` / `dests`：长度相同的一维 `int32`/`int64` NPU 张量列表，二者 dtype 与
  device 必须一致；非连续输入会自动连续化。
- `num_rows` / `num_cols`：每个矩阵的行数/列数（用于累积偏移），非负。
- `datas`：可选，长度与 `sources` 相同的列表，元素为该图的逐边 data 或 `None`；
  提供的 data 必须是一维、与索引同 dtype、同 device、长度等于该图边数。省略或传
  空序列表示所有矩阵都没有 data。
- 返回 `(source, dest, data, total_rows, total_cols)`；`source`/`dest`/`data`
  长度均为 `sum(nnz)`，`data` 在没有矩阵携带 data 时为 `None`。
- 拼接后的行数/列数/边数均不得超过 `INT32_MAX`（kernel 用 32 位偏移寻址）。
- 仅实现前向数据搬运，不支持 autograd；输入张量不会被改写。
- 只搬运边表数据：输入的 `row_sorted`/`col_sorted` 等有序性信息不由本接口维护，
  与 DGL 一样由调用方自行记录。
- NPU 上异步执行于当前 stream，读取结果前先 `torch.npu.synchronize()`。
- arch22（A2/A3）与 arch35（A5/950）均提供，与 DGL 的 Ascend 实现一致。

```python
import torch
import ops_gnn

src = [torch.tensor([0, 1], device="npu"), torch.tensor([0], device="npu")]
dst = [torch.tensor([1, 0], device="npu"), torch.tensor([0], device="npu")]
eid = [torch.tensor([0, 1], device="npu"), torch.tensor([0], device="npu")]
s, d, e, total_rows, total_cols = ops_gnn.disjoint_union_coo(
    src, dst, [3, 1], [3, 1], eid)
# s = [0, 1, 3], d = [1, 0, 3], e = [0, 1, 2]，rows/cols = 4/4
# 不传 datas 时所有矩阵都没有 data，第三个返回值为 None
```

实现说明：每个矩阵单独发射一次 kernel，偏移作为标量参数传入（无需 device 端
tiling 缓冲）。arch22 上 kernel 按 AIV 均分边区间，UB 分块后原地加偏移再写回；arch22
的向量单元没有 64 位加法，`int64` 走"窄化到低 32 位 → `Adds` → 扩回 64 位"，因此要求
平移后的 id/data 落在 int32 范围内——本接口已限制拼接后 rows/cols/nnz ≤ `INT32_MAX`，
合法 COO 天然满足；`int32` 直接一次向量 `Adds`。arch35 上 kernel 改为 SIMT：每条边一个
线程，按 grid 步长覆盖整段边区间，偏移在同一线程内完成加法；`int64` 走原生 64 位整数
运算，无需窄化。

测试位于 `test/disjoint_union_coo/arch22/` 与 `test/disjoint_union_coo/arch35/`。

### coalesce — PyG 边去重

```python
ops_gnn.coalesce(
    edge_index, edge_attr=None, num_nodes=None,
    reduce="sum", is_sorted=False, sort_by_row=True
) -> Tuple[Tensor, OptTensor]
```

对齐 `torch_geometric.utils.coalesce`：按 `(row, col)`（`sort_by_row=False` 时按
`(col, row)`）对边排序，合并重复边，并对 `edge_attr` 按 `reduce` 归约。

- `edge_index`：`[2, E]` `int64` NPU 张量；非连续输入会自动连续化。
- `edge_attr`：可选 `[E, ...]` `float16`/`float32` NPU 张量，首维必须等于边数 `E`；
  为 `None` 时仅排序去重、返回的 `edge_attr` 为 `None`。
- `num_nodes`：构造排序键的进制；为 `None` 时按 `max(edge_index)+1` 推导（对齐 PyG
  `maybe_num_nodes`），并要求 `num_nodes²` 不溢出 `int64`。
- `reduce`：重复边归约方式，取 `"sum"` / `"mean"` / `"min"` / `"max"`。
- `is_sorted`：为 `True` 时假定输入已按 `(row, col)` 有序并跳过排序，但仍执行去重与归约。
- `sort_by_row`：按行优先（`True`）或列优先（`False`）排序。
- 返回 `(edge_index, edge_attr)`：`edge_index` 为 `[2, U]` 去重且有序的边表，
  `edge_attr` 为 `[U, ...]` 归约结果（无属性时为 `None`）；`U` 为唯一边数。
- 所有端点必须非负，显式指定 `num_nodes` 时必须小于该值，否则在生成排序键前报错。
- 仅实现前向；输入张量不会被改写。非空输入会同步读取端点范围完成校验，随后在当前
  NPU stream 上计算；读取结果前先 `torch.npu.synchronize()`。A2/A3（arch22）与 Ascend 950（arch35）均提供。

```python
import torch
import ops_gnn

edge_index = torch.tensor([[0, 1, 0, 0], [1, 0, 1, 2]], device="npu")
edge_attr = torch.tensor([1.0, 2.0, 3.0, 4.0], device="npu")
edge_index, edge_attr = ops_gnn.coalesce(edge_index, edge_attr)
# edge_index = [[0, 0, 1], [1, 2, 0]]，edge_attr = [4.0, 4.0, 2.0]
```

实现说明：排序键 `key = row*num_nodes + col` 在 NPU 上构造，使用平台排序原语
（`torch.sort`）得到有序键与置换；相邻键比较 + `nonzero` 得到每个重复段的起点
`indptr` 与唯一边数 `U`，再用 `index_select` 取出每条唯一边的首个代表边。排序、
去重与参数校验由两个架构共用的 Host 流水线完成，仅段归约内核不同：

- A2/A3（`csrc/npu/coalesce/op_kernel/arch22/`）：Ascend C 向量归约，各 AIV 分担
  一段连续 segment，按 `indptr` 把排序后 `edge_attr` 的每个连续段归约成一行
  （`sum`/`mean`/`min`/`max`，fp16 在 fp32 累加后回写）。
- Ascend 950（`csrc/npu/coalesce/op_kernel/arch35/`）：SIMT 内核，一个输出元素由
  一个线程负责，线程在 `indptr` 限定的连续 segment 上顺序归约；fp32 累加，fp16
  只在最终回写时舍入一次；`min`/`max` 传播 NaN 并对相等值取段内首个；所有偏移
  都能落入 int32 时使用窄索引模板。

无重复输入退化为每段一行的情形。

测试位于 `test/coalesce/arch22/` 与 `test/coalesce/arch35/`（arch35 复用同一套用例）。

### grid_cluster — 规则网格聚类

将 `[N,D]` 点坐标映射为规则网格的线性 ID；落在同一网格单元的点得到相同 ID。接口兼容 `torch_cluster.grid_cluster`。

**函数签名：**

```python
def grid_cluster(
    pos: torch.Tensor,
    size: torch.Tensor,
    start: Optional[torch.Tensor] = None,
    end: Optional[torch.Tensor] = None,
) -> torch.Tensor: ...
```

**参数：**

| 参数 | 形状 | 说明 |
| --- | --- | --- |
| `pos` | `[N,D]` | NPU 上的点坐标；`N >= 0`、`D > 0`，支持 float16、bfloat16、float32、int8、uint8、int16、int32。 |
| `size` | `[D]` | 各维网格大小，所有元素必须为正有限值。 |
| `start` | `[D]` 或 `None` | 可选网格起点，默认取 `pos` 逐维最小值。 |
| `end` | `[D]` 或 `None` | 可选网格终点，默认取 `pos` 逐维最大值。 |

所有输入须在同一 NPU；提供的向量长度须等于 `D`。允许非连续输入；混合 dtype 按 PyTorch 类型提升规则计算。

**返回值：**同一 NPU 上形状为 `[N]` 的 `torch.int64` Tensor。空 `pos` 返回空 Tensor。

**示例：**

```python
import torch
import ops_gnn

pos = torch.tensor([[0., 0.], [0.4, 0.4], [1.2, 0.]], device="npu")
size = torch.tensor([1., 1.], device="npu")
cluster = ops_gnn.grid_cluster(pos, size)
# tensor([0, 0, 1], device='npu:0')
```

**语义与限制：**各维坐标由 `(pos - start) / size` 向零截断得到，再按第 0 维步长为 1 的顺序线性化。显式 `start/end` 不裁剪范围外的点。最终 ID 使用 `int64`，遵循 CPU 参考实现的溢出语义；不提供梯度计算。

---

### torch_sparse_spmm

为 torch_sparse COO/CSR 稀疏矩阵乘稠密矩阵提供 NPU 实现，支持 CSR
sum/add/mean/min/max、批量输入、可选边权，以及浮点 sum/mean 一阶梯度。
实现随 `ops_gnn` 统一编译和分发。

构建与测试见 [开发指南](development_guide.md#torch_sparse_spmm)，实现设计见 [设计文档](../experiment/design/torch_sparse_spmm/torch_sparse_spmm_design.md)。

#### 使用

在导入 torch_sparse/PyG 的前端别名前导入适配模块：

```python
import torch
import torch_npu
from ops_gnn import torch_sparse_spmm
from torch_sparse import spmm

torch.npu.set_device(0)
index = torch.tensor([[0, 0, 2], [1, 2, 0]], device="npu", dtype=torch.int64)
value = torch.tensor([0.5, 1.0, -1.0], device="npu", requires_grad=True)
dense = torch.randn(3, 16, device="npu", requires_grad=True)
out = spmm(index, value, 3, 3, dense)
out.square().sum().backward()
```

`SparseTensor.spmm/matmul` 的稠密输入路径和 `torch.ops.torch_sparse`
注册接口保持上游签名。`csr_spmm` 辅助接口可通过 `output_dtype` 选择混合输出：

```python
rowptr = torch.tensor([0, 2, 2, 3], device="npu", dtype=torch.int64)
col = index[1].contiguous()
out = torch_sparse_spmm.csr_spmm(rowptr, col, value, dense, reduce="mean")
with torch.no_grad():
    out, arg = torch_sparse_spmm.csr_spmm(rowptr, col, value, dense, reduce="max")
```

#### 接口约束

| 输入类型 | 输出类型 | 累加类型 |
| --- | --- | --- |
| FP32 | FP32 | FP32 |
| FP16 | FP16 或 FP32 | FP32 |
| BF16 | BF16 或 FP32 | FP32 |
| INT8 | INT32 或 FP32 | 对应 INT32 或 FP32 |

- 索引为同一 NPU 上的 int64，稠密输入为 `[..., N, K]`，输出为 `[..., M, K]`。
- 边权可省略，或为以 E 为首维、每条边 1 或 K 个权重的 Tensor；与稠密输入的类型、设备一致。
- COO 仅 sum，CSR 支持四种归约，add 等同 sum。空行输出 0，最值 arg 为 E。
- 最值忽略 NaN，平局保留第一条边；全 NaN 行返回 0/E。整数 mean 向零截断。
- FP16/BF16 使用 FP32 计算。浮点默认输出同输入，INT8 默认输出 INT32。
- sum/mean 支持浮点 value/mat 一阶梯度；min/max 梯度、二阶梯度及稀疏乘稀疏不支持。
- 输入合法性由 Python/Host 检查和设备端 CSR 验证共同保证；NPU 输入不回退 CPU 计算。
- 缓存仅复用索引拓扑，输入数值每次读取；原地 PyTorch 修改使缓存失效。
  无版本号的 inference Tensor 不缓存；外部裸指针写入后须清除缓存。
- `clear_validation_cache()` 清理缓存，`validation_cache_info()` 返回只读统计。
  `coo_to_csr` 用于独立转换计时，输入必须符合其文档约束。

### spspmm — 稀疏×稀疏矩阵乘

为 `torch_sparse.spspmm` 提供原生实现：两个 COO 稀疏矩阵相乘，返回合并（coalesced）后的
COO 结果。Ascend 950（arch35）使用 SIMT 内核，A2/A3（arch22）使用经典 AscendC 内核，
两者的接口、语义与输出布局完全一致。

#### 接口

```python
def spspmm(
    index_a: Tensor, value_a: Tensor,
    index_b: Tensor, value_b: Tensor,
    m: int, k: int, n: int,
    coalesced: bool = False,
) -> tuple[Tensor, Tensor]
```

| 参数 | 说明 |
| --- | --- |
| `index_a` / `index_b` | `[2, nnz]` 的 int64 COO 坐标，分别为 `(m, k)` 与 `(k, n)` 矩阵 |
| `value_a` / `value_b` | 一维边权，长度等于各自 `nnz`，dtype 须一致，支持 FP32/FP16 |
| `m` / `k` / `n` | 乘积形状：`m` 行、共享内维 `k`、`n` 列，均为非负整数 |
| `coalesced` | 为 `True` 时表示输入已按行主序排列且坐标唯一，跳过合并阶段 |

返回 `(index_c, value_c)`：`index_c` 是 `[2, nnzC]` 的 int64 坐标，`value_c` 是 `nnzC`
个与输入同 dtype 的边权，均位于输入所在的 NPU 上。

参数名按仓库的 snake_case 风格书写，位置顺序与 `torch_sparse.spspmm` 一致，按位置传参的
既有代码可以直接替换模块名使用。

#### 语义与限制

- 输出为行主序：行号升序，行内列号严格升序且不重复；同一坐标的多个乘积按和累加。
- 结构零保留：若某坐标的乘积抵消为零，该坐标仍出现在输出中，`value_c` 为 0。
- 默认 `coalesced=False` 会在设备上先对两个输入排序并合并重复坐标；`coalesced=True`
  时由设备校验行号升序、行内列号严格升序，不满足则报错而不是静默给出错误结果。
- `k == 0` 或 `n == 0` 且输入含边属于非法输入；`nnzA == 0`、`nnzB == 0` 或
  `n == 0` 时返回空结果。
- 乘积数与数据相关，内核先按行统计候选乘积上界再做候选区压缩；候选区超过
  `2^30` 个槽位时显式报错，不进入分配器。
- arch22 的逐行归并优先把 cursors 放在 UB；A 行超过 8192 项时由单个 block 使用
  设备 cursors 完成该行，因此不限制单行规模。
- 输出长度 `nnz(C)` 与数据相关，Host 需从设备回读若干标量（输入校验标志、候选区槽位数、
  `nnz(C)`），每次回读都会同步当前 NPU stream。
- 当前仅前向，不提供 autograd；输入带 `requires_grad` 时显式报错，避免静默丢梯度。

#### 使用

```python
import torch
import torch_npu
import ops_gnn

torch.npu.set_device(0)
index_a = torch.tensor([[0, 0, 1], [0, 1, 0]], device="npu", dtype=torch.int64)
value_a = torch.tensor([1.0, 2.0, 3.0], device="npu")
index_b = torch.tensor([[0, 1, 1], [0, 0, 1]], device="npu", dtype=torch.int64)
value_b = torch.tensor([4.0, 5.0, 6.0], device="npu")

index_c, value_c = ops_gnn.spspmm(index_a, value_a, index_b, value_b, 2, 2, 2)
```

测试与 benchmark 见 [开发指南](development_guide.md#spspmm)。

### spadd — 稀疏矩阵加法

为 `torch_sparse.spadd` 提供原生实现：两个同形状 COO 稀疏矩阵按 `A + alpha * B` 相加，
返回合并（coalesced）后的 COO 结果，语义对齐 PyG 稀疏张量加法（并集结构）。Ascend 950
（arch35）使用 SIMT 内核，A2/A3（arch22）使用经典 AscendC 内核，两者的接口、语义与输出
布局完全一致。

#### 接口

```python
def spadd(
    index_a: Tensor, value_a: Tensor,
    index_b: Tensor, value_b: Tensor,
    m: int, n: int,
    alpha: float = 1.0,
    coalesced: bool = False,
) -> tuple[Tensor, Tensor]
```

| 参数 | 说明 |
| --- | --- |
| `index_a` / `index_b` | `[2, nnz]` 的 int64 COO 坐标，两个矩阵均为 `(m, n)` |
| `value_a` / `value_b` | 一维边权，长度等于各自 `nnz`，dtype 须一致，支持 FP32/FP16 |
| `m` / `n` | 行数与列数，均为非负整数；带边时须大于 0 |
| `alpha` | 右操作数的缩放系数，须为有限值且不超过 float32 范围 |
| `coalesced` | 为 `True` 时表示输入已按行主序排列且坐标唯一，跳过合并阶段 |

返回 `(index_c, value_c)`：`index_c` 是 `[2, nnzC]` 的 int64 坐标，`value_c` 是 `nnzC`
个与输入同 dtype 的边权，均位于输入所在的 NPU 上。

参数名按仓库的 snake_case 风格书写，位置顺序与 `torch_sparse.spadd` 一致。

#### 语义与限制

- 输出为两个输入结构的并集，行主序：行号升序，行内列号严格升序且不重复。
- 同一坐标在两边都存在时取 `value_a + alpha * value_b`；只在一侧存在时，A 独有取
  `value_a`，B 独有取 `alpha * value_b`。
- 结构零保留：两侧相加抵消为零的坐标仍出现在输出中，`value_c` 为 0。
- 默认 `coalesced=False` 会先合并两个输入自身的重复坐标；`coalesced=True` 时由设备
  校验行号升序、行内列号严格升序，不满足则报错而不是静默给出错误结果。
- 坐标越界（`row` 不在 `[0, m)` 或 `col` 不在 `[0, n)`）属于非法输入：`coalesced=False`
  在合并前、`coalesced=True` 在设备端校验，两条路径都显式报错。
- `nnzA` 与 `nnzB` 同时为 0 时返回空结果；带边但 `m == 0` 或 `n == 0` 属于非法输入。
- `m`、`n` 与 `nnzA + nnzB` 均受 int32 上限约束，越界显式报错。
- 输出长度 `nnz(C)` 与数据相关，Host 需从设备回读若干标量（输入校验标志、`nnz(C)`），
  每次回读都会同步当前 NPU stream。
- 当前仅前向，不提供 autograd；输入带 `requires_grad` 时显式报错，避免静默丢梯度。

#### 使用

```python
import torch
import torch_npu
import ops_gnn

torch.npu.set_device(0)
index_a = torch.tensor([[0, 1], [0, 1]], device="npu", dtype=torch.int64)
value_a = torch.tensor([2.0, 3.0], device="npu")
index_b = torch.tensor([[0, 1], [1, 0]], device="npu", dtype=torch.int64)
value_b = torch.tensor([5.0, 7.0], device="npu")

index_c, value_c = ops_gnn.spadd(index_a, value_a, index_b, value_b, 2, 2)
# index_c = [[0, 0, 1, 1], [0, 1, 0, 1]]
# value_c = [2.0, 5.0, 7.0, 3.0]
```

测试与 benchmark 见 [开发指南](development_guide.md#spadd)。

---

### knn / knn_graph — 精确近邻搜索

本算子在 Ascend C SIMT 中执行精确候选点扫描与 Top-K，提供
`ops_gnn.knn` 和 Python 组合接口 `ops_gnn.knn_graph`。

#### 接口

```python
knn(x, y, k, batch_x=None, batch_y=None, cosine=False,
    num_workers=1, batch_size=None)
knn_graph(x, k, batch=None, loop=False, flow='source_to_target',
          cosine=False, num_workers=1, batch_size=None)
```

- `x[N,F]`、`y[M,F]`：同一 NPU、相同特征维和 dtype，支持 FP16/FP32；
  一维输入转为 `[N,1]`，非连续输入在调用中转为连续布局。
- 输出为 NPU int64 `[2,M*k]`，第一行是查询 y 的索引，第二行是候选 x
  的索引；若任一输入 `numel()==0`，输出 `[2,0]`。
- batch 为排序后的 int64 向量；多 batch 经 `bucketize` 生成指针，
  kernel 只扫描查询所在 batch，不允许跨 batch。
- `cosine=True` 在 NPU 上执行；零范数点对距离定义为 1。
- `knn_graph(loop=False)` 调用 `k+1` 后删除自环；支持两个 flow 方向。
  `num_workers` 保留但 NPU 路径忽略。

#### 当前边界与数值口径

要求 `1 <= k <= N`（查询所在 batch 的候选数）。k≤64 使用固定容量
局部状态，k>64 使用动态 Top-K 状态，不再施加参考 GPU 的 k≤100 上限。
当前 CPU 标杆定向回归覆盖 k=65/100/101/128/129/257、k=N 及图接口跨分派边界。
`loop=False` 的图接口须满足 `k+1 <= N`。
batch 必须 sorted；NaN/Inf 的排序行为不作为已验证接口承诺。

欧氏距离与 CPU torch_cluster 的 nanoflann L2_Adaptor 对齐：每四个
特征的平方差先按左结合求和，再加入距离累加器，尾部逐特征处理。FP16
在减法、平方及每个加法后显式舍入回 FP16，不是 FP32 累加。FP32
保留相同分组顺序，使用仓库默认编译参数。L2 等距点按
CPU 树查询顺序取舍，树元数据在 NPU 构建；cosine 使用 FP32 点积和
范数，等距按较小索引优先。

数值兼容目标为真实 CPU torch_cluster 1.6.3。按特征逐次 FP16 累加的
其他参考实现可能产生不同近邻集合，不能替代上述四项分组运算。

#### 实现组织

| 文件 | 职责 |
|---|---|
| `csrc/npu/knn/op_host/knn.cpp` | 参数检查、batch 指针校验、输出分配、当前 stream 启动 |
| `csrc/npu/knn/op_kernel/arch35/knn_kernel.cpp` | 查询分核、距离计算、稳定有序 Top-K |
| `csrc/npu/knn/op_kernel/arch35/knn_tree.h` | NPU 树分区、叶子次序和等距查询顺序；BSD 来源见[第三方来源](#knn-第三方来源) |
| `python/ops_gnn/knn.py`（仓库根目录相对路径） | 一维/连续化、bucketize、图接口组合 |

每 AIV 启动 256 个 SIMT 线程，每线程独立处理查询，串行扫描该 batch
全部候选。小 k 按 1/4/8/16/32/64 容量模板分派，F=3/16/32 且
容量不超过 32 时缓存查询值。大 k 分配 M×k FP32 距离状态，索引状态
直接存于输出 col；每个查询的存储切片互不重叠。不额外物化 M×N 候选
距离表；另分配 FP16 O(N)、FP32 O(N*F) 树元数据，计入完整 API 耗时。
每 batch 一个线程块。通常前 7 个 FIFO 节点由 256 线程协作；有效
建树维度不超过 3 时，batchN>=8192 用 31 节点，>=16384 用 63 节点。
FP16 建树只用第一维。其余不相交子树按前沿并行。8 KiB UB 用于块内
并行 min/max、整数归约和前缀计数；FP32 复用选中切分维已计算的范围，
临时交换索引复用尚未分配的节点空间，之后不再使用该临时列表。
k=N 时 Top-K 状态自然与全表同阶。没有跨调用答案缓存、CPU
距离计算或近似检索。

#### KNN 第三方来源

原作者版权及 MIT、BSD 许可全文统一保留在根目录 [LICENSE](../../LICENSE)，
中英文文档不重复嵌入许可全文。本仓新增部分的 [CANN 许可](../../LICENSE)
保持不变，不替代第三方许可条款。

##### Python 接口

`python/ops_gnn/knn.py` 的参数准备与图接口组合遵循 Matthias Fey 的
[pytorch_cluster 1.6.3 `torch_cluster/knn.py`](https://github.com/rusty1s/pytorch_cluster/blob/1.6.3/torch_cluster/knn.py)
（MIT）。改编范围为两个公共接口的参数名与默认值，以及 `_knn_impl`
中的空输入、一维/连续化、batch_size 推断和 bucketize 指针准备；
`_knn_graph_impl` 保留 k+1、去自环及 flow 语义。参数记录、
`Signature.bind` 和 NPU PyBind 派发是本仓适配。

未捆绑 torch_cluster 的 CPU/CUDA 检索源码或二进制。
测试使用 `test/knn/arch35/golden.py` 中的独立 PyTorch CPU 参考实现，
测试和 NPU 运行时都不需要安装 torch_cluster 包。

##### nanoflann 规则

树分区、遍历顺序和距离算术规则改编自
[pytorch_cluster 所附 nanoflann 头文件](https://github.com/rusty1s/pytorch_cluster/blob/e9a855c284b45edcbf0282cf70ac09bee0ce4e49/csrc/cpu/utils/nanoflann.hpp)，
原始提交为 `e9a855c284b45edcbf0282cf70ac09bee0ce4e49`，
路径为 `csrc/cpu/utils/nanoflann.hpp`（BSD，Jose Luis Blanco）。

| 本地文件和函数 | 上游对应规则 |
| --- | --- |
| `csrc/npu/knn/op_kernel/arch35/knn_tree.h` 的 `SelectSplit`、`SerialPartition`、`CooperativePartition` | `middleSplit_`、`planeSplit` 的选轴、切分阈值和双指针置换 |
| `csrc/npu/knn/op_kernel/arch35/knn_tree.h` 的建树函数和 `Earlier` | `divideTree`、`searchLevel` 的包围盒、叶子排列和访问顺序 |
| `csrc/npu/knn/op_kernel/arch35/knn_kernel.cpp` 的 `L2Distance`、`SquaredDifference` | `L2_Adaptor::evalMetric` 的四项分组算术 |
| `test/knn/arch35/golden.py` 的 `_TieOrder` | 独立实现的 CPU 分区和遍历规则，仅用于等距点顺序 |

上述为面向 NPU 的改编，未复制整个 nanoflann 头文件。NPU 内存布局、
协作归约/前缀、kernel 派发和流式 Top-K 在本实现中完成。
涉及第三方接口/规则的生产文件共三个：`knn.py`、`knn_tree.h` 和
`knn_kernel.cpp`，不是对整个项目作第三方归属声明。
不按 SCA 文本相似度推断改编范围；MIT 和 BSD 分别对应两个来源，不能
互相替代。涉及的源文件均保留原作者声明。

#### 构建与测试

实测环境：Ascend950PR (`dav-3510`)、CANN 9.1.0、PyTorch 2.7.1、
torch_npu 2.7.1.post8、Python 3.12.13。其他平台不记为已验证。
从仓库根目录、已配置的 Python 环境执行：

```bash
source /usr/local/Ascend/cann/set_env.sh
cmake -S . -B build/cmake_python -DWITH_PYTHON=ON \
      -DCMAKE_BUILD_TYPE=Release -DNPU_ARCH=dav-3510
cmake --build build/cmake_python -j 4
export PYTHONPATH="$PWD/python"
NPU_DEVICE_ID=0 python -m pytest test/knn/arch35 -v --maxfail=1
python test/knn/arch35/benchmark_knn.py --warmup 20 --iters 100 \
       --json-output /path/to/new-run/benchmark.json
```

测试目录包含功能测试、接口契约、独立 CPU 标杆、CPU 标杆自测和性能脚本。
`golden.py` 每次处理至多 32 条查询，穷举全部候选点，保留 FP16/FP32
四项分组舍入和 L2 树遍历等距顺序；树元数据仅用于等距排序，不剪枝。
实现不导入 `ops_gnn`、`torch_npu` 或 `torch_cluster`。
标杆自测已合入唯一测试入口 `test_knn.py`。无 NPU 及其扩展时，只选择
这些自测并绕过共享的设备架构 conftest：

```bash
python -m pytest test/knn/arch35/test_knn.py \
       --confcutdir=test/knn/arch35 -k test_golden_ -q
```

功能测试严格比较全部近邻边的多重集合；余弦距离使用 CPU double 标杆。
性能脚本覆盖 32 个形状、两种 dtype，每项要求
`reference_ms / measured_ms >= 0.45`。`--quick` 只用于诊断。
请将报告输出到仓库外的独立目录；运行结果随 PR 提供，不存放在源码树中。

#### 调用示例

```python
import torch
import torch_npu
from ops_gnn import knn, knn_graph

torch.npu.set_device(0)
x = torch.randn(128, 3, device="npu", dtype=torch.float32)
y = torch.randn(32, 3, device="npu", dtype=torch.float32)
edge = knn(x, y, k=8)           # [2, 256]，row 为 y，col 为 x
graph = knn_graph(x, k=8)       # 无自环，source_to_target
torch.npu.synchronize()
```

### fps — 最远点采样

#### 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Ascend 950PR&950DT系列产品（arch35） | √ |
| Atlas A2/A3 系列产品（arch22） | √ |

#### 功能说明

FPS（Farthest Point Sampling，最远点采样）在每个 batch 内迭代选择距离已选点集最远的点。第一个点由 `random_start` 决定，后续每轮计算各候选点到已选点集的最小平方欧氏距离，并选择该距离最大的点。

对于点集 $X=\{x_i\}_{i=0}^{N-1}$，第 $t$ 轮维护：

$$
d_i^{(t)}=\min\left(d_i^{(t-1)},\lVert x_i-x_{s_{t-1}}\rVert_2^2\right),
\qquad
s_t=\operatorname*{argmax}_i d_i^{(t)}.
$$

每个 batch 的采样数按 torch_cluster 1.6.3 CPU 路径计算：Python 标量 ratio 先转为 `src.dtype` Tensor，Tensor ratio 保留输入 dtype，再用 float32 degree 与 ratio 相乘并 ceil。输出为输入 `src` 中的全局 `int64` 下标。

#### Python 接口

```python
def fps(
    src: torch.Tensor,
    batch: Optional[Tensor] = None,
    ratio: Optional[Union[Tensor, float]] = None,
    random_start: bool = True,
    batch_size: Optional[int] = None,
    ptr: Optional[Union[Tensor, List[int]]] = None,
) -> torch.Tensor
```

##### 参数说明

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `src` | `float16`/`float32` Tensor `[N, *]` | 点特征；在 NPU 上执行，内部展平为 `[N, F]`。 |
| `batch` | 可选 `int64` Tensor `[N]` | batch 归属，默认单 batch。使用 `batch` 分段时，编号须按非递减顺序排列，同一 batch 的点连续。 |
| `ratio` | 可选 float 或浮点 Tensor | 范围 `(0, 1]`；可为标量或每个 batch 一个值，默认 `0.5`。 |
| `random_start` | bool | `False` 时每段从局部下标 0 开始；`True` 时与 torch_cluster 1.6.3 CPU 一致，使用进程全局 `libc rand() % degree`。 |
| `batch_size` | 可选 int | 给定 `batch` 时的 batch 数；默认 `max(batch) + 1`。 |
| `ptr` | 可选 `int64` Tensor 或 `List[int]` | CSR 分段边界；给定时优先于 `batch`。 |
| 返回值 | `int64` Tensor `[K]` | NPU 上的全局采样下标。 |

#### 约束说明

- `src` 必须位于 NPU，支持 `float16` 和 `float32`。
- `ratio` 中每个值必须满足 `0 < ratio <= 1`。
- `ptr` 必须单调非降，首项为 0，末项为 `N`。
- 空输入返回 NPU 上的空 `int64` Tensor。
- 距离和平局按真实 torch_cluster CPU 表达式 `(x - x[idx]).pow_(2).sum(1)` 与 `argmax` 首索引语义；相同最大距离选择最低绝对 index。
- `float16` 减法与平方保留 fp16 舍入，CPU `sum` 使用 fp32 中间累加并将距离结果舍回 fp16；最小距离状态保持 fp16。
- `random_start=True` 消费进程全局 libc RNG；`torch.manual_seed` 不控制它。精确对拍需在 CPU/NPU 调用前分别重置相同的 `libc srand`，多 batch CPU 对拍固定单线程。

#### 实现说明

- Host 层完成参数检查、输出长度计算、当前 stream 获取和 UB 容量规划。
- eager 模式使用低开销 pybind 入口；TorchScript 模式通过注册的 `torch.ops.ops_gnn.fps_batch` Dispatcher 入口调用同一 Host/Kernel 实现，四种 overload 均可编译执行。
- 常用性能形状在一个 AIV 核内使用 SoA 数据排布和向量指令，在 UB 中维护最小距离并完成最大值归约，减少每轮 GM 往返。
- 超过 16384 点或不适合向量 UB 路径的高维场景：arch35 使用 256 线程 SIMT 回退，arch22（`dav-2201`）使用分块向量化回退；距离计算、跨 lane/分块合并和平局比较保持当前 CPU 合同。
- 单 batch、标量 ratio 且 `random_start=False` 时走低开销入口，避免无关的小 Tensor 元数据搬运；arch22 单元测试位于 `test/fps/arch22/test_fps.py`。

#### 使用示例

```python
import torch
from ops_gnn import fps

src = torch.randn(4096, 4, dtype=torch.float16, device="npu")
index = fps(src, ratio=0.5, random_start=False)
sampled = src[index]
```

#### 构建与验证

在仓库根目录执行：

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
cmake -S . -B build/cmake_python_dav-3510 \
  -DNPU_ARCH=dav-3510 -DWITH_PYTHON=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/cmake_python_dav-3510 -j4
export PYTHONPATH=$PWD/python
NPU_DEVICE_ID=0 /usr/local/python3.12.13/bin/python3 -m pytest test/fps/arch35/test_fps.py -k npu_torchscript
NPU_DEVICE_ID=0 /usr/local/python3.12.13/bin/python3 -m pytest \
  test/fps/arch35/test_fps.py -v
NPU_DEVICE_ID=0 /usr/local/python3.12.13/bin/python3 test/fps/arch35/benchmark_fps.py \
  --warmup 20 --iter 100 --device npu
```


#### 测试方法

按照仓库说明，使用配套的 CANN、PyTorch 和 torch_npu 构建扩展，
然后在仓库根目录运行：

```bash
python -m pytest test/fps/arch35/test_fps.py -v
python -m pytest test/fps/arch35/test_fps.py -k npu_torchscript -v
python test/fps/arch35/benchmark_fps.py --help
```

功能测试调用公开的 `ops_gnn.fps()`。`golden.py` 仅依赖 PyTorch，
提供 CPU 贪心选点结果生成器，以及独立的逐步 CPU 序列检查。
正式 FPS 测试不导入 torch_cluster。标量 ratio 先存为输入 dtype，
再与 float32 的分段长度相乘并取 ceil；距离相同时选择首个索引。
返回值为全局 int64 索引，ptr 和 batch 分段分别测试。

随机首点场景需固定 seed，并向 CPU 参考提供各分段的明确起点。
原生 CPU 标杆使用 libc RNG，与 PyTorch RNG 独立；随机首点对拍
因此需要同时控制实际标杆的 RNG seed 和 PyTorch seed。

没有 NPU 扩展时，NPU 测试会跳过。CPU 计数和 TorchScript 元数据
测试不能证明 NPU 功能或性能通过。性能入口保留任务书的 42 个
dtype/shape 点及 0.45 性能比例门限。

对拍工具、历史附件和自测报告保留在独立验收材料中，不提交到
正式产品仓库。


---

### matrix_exp — 矩阵指数

对 batch 方阵计算矩阵指数 exp(A)，接口对齐 `torch.linalg.matrix_exp`，
支持 Ascend 950（arch35）。小矩阵使用 AIC Cube 和 AIV Vector 协作的专用内核。

**函数签名：**

```python
def matrix_exp(a: Tensor, *, out: Optional[Tensor] = None) -> Tensor:
```

**参数说明：**

| 参数 | 类型 | 输入/输出 | 说明 |
|------|------|------|------|
| a | Tensor | 输入 | 形状 `(..., n, n)` 的方阵（末两维相等），位于 NPU 设备；支持 float32 / float16 / bfloat16，内部统一 fp32 计算 |
| out | Optional[Tensor] | 输出 | 可选输出 Tensor；提供时校验 dtype / device / 形状，支持非连续视图（经连续缓冲计算后写回原视图） |

**返回值说明：**

返回与输入同 dtype、同形状 `(..., n, n)` 的 Tensor；未提供 `out` 时新分配。

**功能说明：**

- batch 内各矩阵独立计算，精度测试使用 FP64 参考
- `2 <= n <= 128` 使用专用缩放平方内核，按 Frobenius 范数确定缩放次数，并用 Horner 法求值
- `128 < n <= 2048` 使用 FP32 缩放平方，按矩阵 1-范数确定缩放次数。若 batch 中所有矩阵的 1-范数均不超过 1/8，则用 3 次批量矩阵乘求值 5 阶 Taylor 多项式。其余输入在平方前用 7 次批量矩阵乘求值 18 阶多项式
- n=1 走纯 Vector 逐元素 `exp` 快速路径（batch 维完全并行）
- 精度按 `||A||_F` 分桶验收：fp32 在范数 ≤ 8 达 1e-5，随范数增大逐级放宽至 1e-2；fp16 / bfloat16 由输出量化主导（不劣于 2e-3 / 2e-2）

**注意事项：**

- 最大矩阵阶数为 2048
- 不支持 float64 / complex（950 Cube 无 fp64），调用直接报错——与 torch 的显式差异
- 省略 `out` 时支持 autograd。输入梯度的形状和 dtype 与输入一致
- 非连续输入在 host 侧连续化；空 batch 直接返回空 Tensor
- kernel 使用当前 NPU stream 异步执行，Host 侧读取结果前需 `torch.npu.synchronize()`

**使用示例：**

```python
import torch
import ops_gnn

a = torch.zeros(2, 2, device='npu')
a[0, 0] = 1.0
out = ops_gnn.matrix_exp(a)
# tensor([[2.7183, 0.0000],
#         [0.0000, 1.0000]], device='npu:0')

batch = torch.randn(4, 8, 8, device='npu')
result = ops_gnn.matrix_exp(batch)   # (4, 8, 8)

provided = torch.empty_like(result)
ops_gnn.matrix_exp(batch, out=provided)  # 写入 provided 并返回同一 Tensor
```

**实现架构：**

- **小矩阵 Kernel 模式**：`KERNEL_TYPE_MIX_AIC_1_2`（每 block 1 AIC + 2 AIV，仅 subBlock 0 的 AIV 参与计算）
- **AIV**：GM→UB 搬入、Cast fp32、Frobenius 范数、s/σ 缩放因子、Horner 标量乘加、输出 Cast
- **AIC**：Horner 8 次 Mmad(A@E) + s 次 Mmad(E@E)，CANN SDK tensor_api（`AscendC::Te`）
- **数据交接**：fp32 全链路；E 每轮经 GM workspace 往返（3510 无 UB→L1 fp32 直通），nPad 方阵布局，CrossCore MODE4 flag 锁步
- 正确性测试运行 `pytest test/matrix_exp/arch35/test_matrix_exp.py -v`
- 性能测试运行 `python test/matrix_exp/arch35/benchmark_matrix_exp.py --n 2048 --batch 16 --norm 4`，输出前向、反向和前向加反向的中位延迟

实现设计见 [matrix_exp设计文档](../experiment/design/matrix_exp/matrix_exp_design.md)。

---

### coo_has_duplicate — COO 边对判重

判断 COO 图是否含重复的 `(row, col)` 边对，支撑 NPU 上 `g.is_multigraph`：至少两条边共享相同的源、目标节点 id 时，该 COO-only 图为多重图。

**函数签名：**

```python
def coo_has_duplicate(row: Tensor, col: Tensor) -> bool:
```

**参数说明：**

| 参数 | 类型 | 输入/输出 | 说明 |
|------|------|-----------|------|
| row | Tensor | 输入 | COO 源节点 id，1-D `torch.int32`/`torch.int64` NPU Tensor，长度 E |
| col | Tensor | 输入 | COO 目标节点 id，1-D，dtype、device、长度与 `row` 一致 |

**返回值说明：**

返回 `bool`：存在重复 `(row, col)` 边对时为 `True`，否则 `False`。`E < 2` 恒返回 `False`。

**功能说明：**

计算完全在 NPU 上进行，不依赖 dgl。在 dav-2201（arch22/910B）构建上，非负节点 id 最大值小于 4M（`2**22`）时默认走**单 kernel 多 block 的 LSD（最低有效位）计数排序**：各 block 对输入分片构造私有列直方图，经 Global Memory DMA 跨 block 合并，block 0 在同一个 kernel 内完成合并直方图前缀、按列稳定散射、行直方图/前缀及相邻相等判重。此多块 LSD 链路避免使用全局原子累加与跨 kernel 协调，规避 dav-2201 的多 kernel 启动故障及 AIV 无全局原子累加限制。节点 id 超出 4M 或不在 dav-2201 时，回退到内存安全的 `HasDuplicatePacked`：将有序对打包为 int64 key，设备端 `torch.sort` 后相邻相等检测。

**实现架构：**

- **多块并行**：单 kernel `blockDim = blocks`。默认块数为 `clamp(ceil(E/4096), 1, 16)`，并防御性限幅不超过 40，确保落在 dav-2201 单波 `SyncAll<true>()` AIV 块容量内（实测 B≤40 正常、B≥41 越波死锁）。
- **跨块合并**：跨 block 数据一律经 Global Memory DMA 合并（两次硬件跨块屏障 `SyncAll<true>()`），无标量跨核协调。
- **块数测试钩子**：环境变量 `OPSGNN_COO_HAS_DUP_BLOCKS`（正整数，有效范围 `[1, 40]`）仅用于测试套件通过公共接口触发 `n<B`/`n==B`/分块尾等结构路径；越界值回落默认块数，不影响生产默认路径，任何取值都不会映射到死锁 blockDim。
- **节点上限**：`kMaxNodeCount = 4M` distinct node ids。

**注意事项：**

- `row`、`col` 必须为 1-D、长度相等，dtype（`torch.int32` 或 `torch.int64`）与 device 相同，且必须位于 NPU。
- 节点 id 约束：spec 域为非负 id，值域上限由 `kMaxNodeCount`（4M）与 int64 打包溢出检查共同约束；当前对混合符号负 id 无强校验（已记录为非下发加固建议）。
- 返回为同步主机 `bool`；LSD 路径由 block 0 以同核标量 GM 写记录结果，host 经设备到主机同步副本读回。

**使用示例：**

```python
import torch
import ops_gnn

device = "npu"
row = torch.tensor([0, 1, 1, 2], dtype=torch.int64, device=device)
col = torch.tensor([1, 0, 2, 1], dtype=torch.int64, device=device)
print(ops_gnn.coo_has_duplicate(row, col))  # False

row = torch.tensor([0, 1, 1, 1], dtype=torch.int64, device=device)
col = torch.tensor([1, 0, 1, 1], dtype=torch.int64, device=device)
print(ops_gnn.coo_has_duplicate(row, col))  # True：边对 (1, 1) 重复
```

**测试：** 单个功能测试模块 `test/coo_has_duplicate/arch22/test_coo_has_duplicate.py`，不依赖 dgl，全部用例经公共入口对照独立 PyTorch CPU 参考 `golden.py`（`cpu_reference`），共 147 项：

- L0 功能（31）：12 类边场景 × int32/int64、大图（200/1000 节点、500+5 重复边）、无重复混合大图、≤3 节点小图穷举。
- DGL `is_multigraph` 语义移植（10）：官方逐步累加用例与 dgl-ascend PR#51 参考场景。
- 多块结构（71）：`n == B` / `n < B` 空闲分片、跨 block 重复边、越过节点域的空闲窗口边界（经内部块数钩子），以及 host 侧参数拦截。
- 白盒（35）：4M id 上界的 LSD/打包路由边界、radix 子窗口边界、块数钩子边界（有效上界 40、越界回落）与 packed key 溢出 guard。

```bash
export PYTHONPATH=$PWD/python
export NPU_DEVICE_ID=0
python -m pytest test/coo_has_duplicate/arch22 -v
```

测试目录保持仓内标准三文件结构（`golden.py`、`test_coo_has_duplicate.py` 与 `benchmark_coo_has_duplicate.py`）。性能脚本按 5 组（边数、节点域）形状、int32/int64、多图与无重复输入，计时整个公共调用：

```bash
NPU_DEVICE_ID=0 python test/coo_has_duplicate/arch22/benchmark_coo_has_duplicate.py
```

### sample — CSR 邻居采样（对齐 torch_sparse.sample）

**函数签名：**

```python
def sample(
    rowptr: Tensor,
    col: Tensor,
    num_neighbors: int,
    subset: Optional[Tensor] = None,
    seed: Optional[int] = None,
) -> Tensor:
```

PyG 生态 `torch_sparse.sample` 的 NPU 版本：对每个选中行有放回地均匀采样
`num_neighbors` 个邻居，返回 `[num_rows, num_neighbors]` 的邻居节点 id 张量。
也接受 `torch_sparse.SparseTensor` 作为第一个参数（调用形式
`sample(src, num_neighbors, subset=None, seed=None)`）。

**参数说明：**

| 参数 | 类型 | 输入/输出 | 说明 |
|------|------|-----------|------|
| rowptr | Tensor | 输入 | CSR 行偏移，一维 `torch.int32`/`torch.int64` NPU Tensor，长度 `N + 1` |
| col | Tensor | 输入 | CSR 列索引（邻居节点 id），与 `rowptr` 同 dtype、同设备 |
| num_neighbors | int | 输入 | 每行采样个数，范围 `[0, 2**31 - 1]`；允许重复采样 |
| subset | Optional[Tensor] | 输入 | 可选一维行 id（同 dtype、同设备）；省略时采样 `0..N-1` |
| seed | Optional[int] | 输入 | 可选随机种子，范围 `[0, 2**32)`；省略时从 CPU RNG 取种子 |

**返回值说明：**

返回形状 `[num_rows, num_neighbors]` 的 NPU Tensor，dtype/设备与 `col` 一致；
每个元素属于对应选中行的邻居集合。行度数为 0（或 `subset` 越界）的行输出全部为 `0`。

**功能说明：**

对每个选中 CSR 行，按 `(seed, 输出行号, 采样序号)` 的设备端 Mix32 计数器哈希
在 `[0, degree)` 内均匀选取邻居下标，并读取 `col[rowptr[row] + local]`。
同一输入与 `seed` 在 arch22/arch35 上输出逐元素一致且可复现，
不依赖多核调度顺序。

**实现架构：**

- **Host 层**：参数校验、输出分配、当前 NPU stream 发射；按行分片（arch22）或按输出元素分片（arch35）
- **arch22（A2/A3，`dav-2201`）**：Ascend C AIV 内核 `SampleEntryInt32/Int64`，按行区间多核并行，标量写入后统一刷新 DCache
- **arch35（Ascend 950）**：SIMT 内核 `SampleStageKernel<I>`，每个线程处理若干输出元素，统一使用相同 Mix32 哈希
- 不依赖 `torch_sparse`；`import ops_gnn` 后直接调用 `ops_gnn.sample`

**注意事项：**

- `rowptr`、`col`、`subset` 必须位于同一 NPU 设备；`rowptr` 非空，`rowptr`/`col` 同 dtype，
  `subset`（若有）同 dtype；仅支持 `int32`/`int64` 索引
- 假设 `rowptr` 为有效 CSR 指针（非负、非降、末元素不超过 `col.numel()`）；
  内核会做安全裁剪，不额外做设备值扫描校验
- 仅支持有放回采样；`num_neighbors == 0` 返回 `[num_rows, 0]`；空 `subset` 返回 `[0, K]`
- 仅前向，无 autograd

**使用示例：**

```python
import torch
import ops_gnn

rowptr = torch.tensor([0, 2, 5], dtype=torch.int64, device="npu")
col = torch.tensor([1, 2, 0, 1, 2], dtype=torch.int64, device="npu")
subset = torch.tensor([1, 0], dtype=torch.int64, device="npu")
out = ops_gnn.sample(rowptr, col, 4, subset, seed=42)
# out.shape == (2, 4)，每行元素来自对应节点在 col 中的邻居
```

**测试与性能：**

```bash
PYTHONPATH=python pytest test/sample/arch22/test_sample.py -v
NPU_DEVICE_ID=<device_id> PYTHONPATH=python python test/sample/arch22/benchmark_sample.py
PYTHONPATH=python pytest test/sample/arch35/test_sample.py -v
```

---

### subgraph — CSR 诱导子图

**函数签名：**

```python
def subgraph(
    rowptr: Tensor,
    col: Tensor,
    nodes: Tensor,
    return_edge_id: bool = True,
) -> Union[Tuple[Tensor, Tensor], Tuple[Tensor, Tensor, Tensor]]:
```

**参数说明：**

| 参数 | 类型 | 输入/输出 | 说明 |
|------|------|-----------|------|
| rowptr | Tensor | 输入 | CSR 行偏移，一维 `torch.int32` 或 `torch.int64` NPU Tensor，长度 `num_nodes + 1` |
| col | Tensor | 输入 | CSR 列索引，一维 Tensor，与 `rowptr` 同 dtype、同设备 |
| nodes | Tensor | 输入 | 被选中的节点，一维 Tensor，与 `rowptr` 同 dtype；节点编号在 `[0, num_nodes)` 内且不重复 |
| return_edge_id | bool | 输入 | 为 True 时同时返回每条输出边在原始 `col` 中的位置 |

**返回值说明：**

返回 `(out_rowptr, out_col)`；当 `return_edge_id=True` 时返回
`(out_rowptr, out_col, out_eid)`。所有输出与输入同 dtype，位于同一 NPU 设备。

- `out_rowptr`：shape `[len(nodes) + 1]`，行顺序与 `nodes` 一致
- `out_col`：被保留边的目标节点在 `nodes` 中的位置，shape `[num_kept_edges]`
- `out_eid`：每条保留边在原始 `col` 中的下标，shape `[num_kept_edges]`

**功能说明：**

按 `nodes` 顺序构建 CSR 图 `(rowptr, col)` 在节点子集上的诱导子图。
仅保留两端都在 `nodes` 中的边，目标节点重编号为它在 `nodes` 中的位置；
同一行内的重复边保持输入顺序。

**实现架构：**

- **Host 层**：参数校验，按形状选择执行路径；大子图依次启动 map / count /
  prefix / scatter 四个阶段，小子图走单遍实现
- **Kernel 模式**：Ascend C，多核按完整 64 字节 cache line 划分行区间
- **映射缓存**：`q <= 65536` 且 `n <= 65536` 时映射表驻留 UB（uint16 位模式），
  否则使用全局 int32 映射表

两个架构实现同一契约（行序、重编号、edge id 语义、重复边保序均相同），
但内核形态不同：

- **arch22（A2/A3，`dav-2201`）**：四阶段（或单遍）分阶段 Ascend C 内核，
  映射表可选驻留 UB
- **arch35（Ascend 950）**：SIMT 内核，每次调用固定六次 launch
  （map / count / 256 行分块扫描 / 分块总和扫描 / scatter）；
  映射表恒为全局 int32；`e <= 16 * n` 时 count 与 scatter 改为一个 warp
  负责 32 行（每 lane 一行，度数超过 16 的 hub 行交回整个 warp 并行处理），
  否则一个 warp 负责一行

**注意事项：**

- `rowptr`、`col`、`nodes` 必须同 dtype（int32 或 int64）、同 NPU 设备，
  且均为一维张量
- `nodes` 中的节点编号必须唯一且在 `[0, num_nodes)` 内；不满足 CSR 约束的输入不做检查
- 总节点数、总边数和选取节点数不超过 `2^31-1`
- 结果为整数精确匹配（无浮点误差）；仅支持前向计算
- 提供 `arch22`（A2/A3，`dav-2201`）与 `arch35`（Ascend 950，SIMT）两套内核

**使用示例：**

```python
import torch
import ops_gnn

device = "npu:0"
rowptr = torch.tensor([0, 2, 4, 6], dtype=torch.int64, device=device)
col = torch.tensor([1, 2, 0, 2, 0, 1], dtype=torch.int64, device=device)
nodes = torch.tensor([2, 0], dtype=torch.int64, device=device)

out_rowptr, out_col, out_eid = ops_gnn.subgraph(rowptr, col, nodes)
# out_rowptr = [0, 1, 2]; out_col = [1, 0]; out_eid = [4, 1]
```

**测试与性能：**

```bash
# 运行 subgraph 精度测试（arch22）
PYTHONPATH=python pytest test/subgraph/arch22/test_subgraph.py -v

# 运行 subgraph 性能测试（arch22）
NPU_DEVICE_ID=<device_id> PYTHONPATH=python \
    python test/subgraph/arch22/benchmark_subgraph.py

# arch35（Ascend 950）精度与性能测试；在 A2/A3 机器上由 conftest.py 跳过
PYTHONPATH=python pytest test/subgraph/arch35/test_subgraph.py -v
NPU_DEVICE_ID=<device_id> PYTHONPATH=python \
    python test/subgraph/arch35/benchmark_subgraph.py
```

### sample_adj — CSR 邻接采样

**函数签名：**

```python
def sample_adj(
    rowptr: Tensor,
    col: Tensor,
    idx: Tensor,
    num_neighbors: int,
    replace: bool = False,
    seed: Optional[int] = None,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
```

**参数说明：**

| 参数 | 类型 | 输入/输出 | 说明 |
|------|------|-----------|------|
| rowptr | Tensor | 输入 | CSR 行偏移，一维 `torch.int32` 或 `torch.int64` NPU Tensor，长度 `num_nodes + 1` |
| col | Tensor | 输入 | CSR 目标节点编号，一维 Tensor，与 `rowptr` 同 dtype、同设备；值必须非负 |
| idx | Tensor | 输入 | 待采样的查询节点，一维 Tensor，与 `rowptr` 同 dtype、同设备；每项位于 `[0, num_nodes)` |
| num_neighbors | int | 输入 | 每行最大采样边数；负数表示保留该行全部邻居，非负值不超过 `2^31 - 1` |
| replace | bool | 输入 | True 为有放回均匀采样，False 为无放回均匀采样 |
| seed | Optional[int] | 输入 | 可选确定性种子，范围 `[0, 2**32)`；`None` 时从 CPU RNG 取种子 |

**返回值说明：**

返回 `(out_rowptr, out_col, n_id, e_id)`，所有输出与输入索引同 dtype、同 NPU 设备：

- `out_rowptr`：shape `[len(idx) + 1]`，第 `i` 行的采样边位于 `[out_rowptr[i], out_rowptr[i+1])`
- `out_col`：采样边的局部目标节点编号，shape `[num_sampled_edges]`
- `n_id`：局部编号到原始节点编号的映射；前 `len(idx)` 项等于 `idx`，其余为未出现在 `idx` 中的唯一采样目标节点，按原始节点编号升序追加
- `e_id`：每条采样边在输入 `col` 中的原始边号，shape `[num_sampled_edges]`

**功能说明：**

对齐 `torch_sparse.sample_adj` / `pyg_lib.sampler.sample_adj`：对 `idx` 中每个源节点，在
CSR 图 `(rowptr, col)` 上采样邻居，并按 `idx` 顺序构造局部邻接矩阵。`num_neighbors < 0`
保留选中行全部边；`replace=True` 在非空行采样 `num_neighbors` 条边（零度行输出 0 条）；
`replace=False` 采样 `min(degree, num_neighbors)` 条不重复边（Knuth 选择采样）。每行输出列
按局部节点编号升序排列，同列按原始边号升序排列。节点 `idx` 占用局部编号
`0..len(idx)-1`（重复 `idx` 时映射取最后一次出现位置，与上游行为一致）；其余唯一采样目标按
原始节点编号升序编号并写入 `n_id` 尾部。

**实现架构：**

两个架构使用相同的确定性 Mix32 计数器哈希（依赖输出行号、采样序号/位置与 `seed`）和相同的
语义契约：

- **arch22（A2/A3，`dav-2201`）**：多阶段 Ascend C 内核（行计划、行前缀和、节点初始化、
  采样、存在性统计、块前缀、节点映射、局部列转换、UB 行排序、超大行回退排序）。按行/边块
  使用 MTE3 `DataCopyPad` 字节粒度写回，标量 GM 读写按 64 字节 cache line 归属分块。
- **arch35（Ascend 950）**：SIMT 分阶段内核（clear、plan/init、256 行分块前缀与总和扫描、
  采样、presence、节点分块扫描与总和扫描、map 赋值、局部列转换、按行排序）；使用 SIMT
  global 写一致性与 `AtomicOr/AtomicMax` 聚合错误与种子映射。

**注意事项：**

- `rowptr/col/idx` 必须同 dtype（int32 或 int64）、同 NPU 设备且为一维张量；`num_neighbors`
  是 int（不接受 bool），`replace` 是 bool，`seed` 为 `None` 或 `[0, 2**32)` 的 int
- 运行时校验选中行的 `rowptr` 区间、`idx` 范围和被采样边的 `col` 非负性；非法输入抛
  `RuntimeError`（`idx`/rowptr/负列号/输出规模超限）
- `idx` 允许重复；`n_id` 对唯一 `idx` 保证唯一
- 支持非连续输入（入口自动 `contiguous`）、`torch.inference_mode()` 和非默认 stream
- 支持 `col` 中大于 `num_nodes - 1` 的非负目标节点：内核先按 `domain = num_nodes` 执行，
  若检测到目标越界则以 `max(col) + 1` 为新的稠密映射域自动重跑一次；该稠密域受内存限制，
  当前实现要求不超过 `2^24`（16,777,216）
- 仅支持前向计算，无 autograd；节点数、边数、查询数和输出边数受 `2^31 - 1` 限制
- 提供 `arch22` 与 `arch35` 两套原生内核；arch35 目前已在交叉编译验证，待 Ascend 950 实机回归

**使用示例：**

```python
import torch
import ops_gnn

device = "npu:0"
rowptr = torch.tensor([0, 3, 5, 6, 6, 10], dtype=torch.int64, device=device)
col = torch.tensor([1, 2, 3, 0, 2, 3, 0, 1, 2, 3], dtype=torch.int64, device=device)
idx = torch.tensor([4, 0, 3], dtype=torch.int64, device=device)

out_rowptr, out_col, n_id, e_id = ops_gnn.sample_adj(
    rowptr, col, idx, num_neighbors=5, replace=False, seed=123)
# out_rowptr: 每行采样边偏移（shape [4]）
# n_id 前 3 项为 idx，其余为升序追加的唯一采样目标节点
```

**测试与性能：**

```bash
# 运行 sample_adj 精度测试（arch22）
PYTHONPATH=python pytest test/sample_adj/arch22/test_sample_adj.py -v

# 运行 sample_adj 性能测试（arch22）
NPU_DEVICE_ID=<device_id> PYTHONPATH=python \
    python test/sample_adj/arch22/benchmark_sample_adj.py

# arch35（Ascend 950）精度与性能测试；在 A2/A3 机器上由 conftest.py 跳过
PYTHONPATH=python pytest test/sample_adj/arch35/test_sample_adj.py -v
NPU_DEVICE_ID=<device_id> PYTHONPATH=python \
    python test/sample_adj/arch35/benchmark_sample_adj.py
```

---

## 三、测试指南

### neighbor_sampler — PyG 邻居采样

```python
def neighbor_sampler(
    rowptr: Tensor,
    col: Tensor,
    seed: Tensor,
    num_neighbors: Sequence[int],
    node_time: Optional[Tensor] = None,
    edge_time: Optional[Tensor] = None,
    seed_time: Optional[Tensor] = None,
    edge_weight: Optional[Tensor] = None,
    csc: bool = False,
    replace: bool = False,
    directed: bool = True,
    disjoint: bool = False,
    temporal_strategy: str = "uniform",
    return_edge_id: bool = True,
    rng_seed: Optional[int] = None,
    random_seed: Optional[int] = None,
) -> Tuple[Tensor, Tensor, Tensor, Optional[Tensor], List[int], List[int]]:
```

对齐 PyG `torch.ops.pyg.neighbor_sample`（`torch_geometric.sampler.NeighborSampler` 的底层原语），在 Ascend A2/A3（arch22 / `dav-2201`）上执行同构图多跳邻居采样，并直接输出采样后的本地子图与全局节点/边映射。`neighbor_sample` 是同实现的别名。

- `rowptr` / `col`：同一 NPU 上的一维 int32/int64 CSR（`csc=True` 时为 CSC 的 `colptr`/`row`）图；`rowptr` 长度 `N+1`，非降、首元素为 0、末元素等于 `col.numel()`，列值在 `[0, N)`。`seed` 为同 dtype/device 的一维种子节点，须在 `[0, N)`。
- `num_neighbors`：每跳 fanout 列表（也可传单个 int），每项为 `-1`（保留全部邻居）或非负整数；`replace=True` 时允许重复选边，否则无放回采样。`csc=True` 仅交换输出端点的语义方向，不改变输入邻接表的解释。
- `edge_weight`：可选一维非负浮点边权重（float16/float32/float64），按权重比例采样；与时间采样互斥。FP64 权重先在 double 精度下按行最大值归一化再转 FP32，避免极小正权重下溢；内核按行最大值缩放避免大权重求和溢出。无放回且 `count < population` 时严格返回 `count` 条不重复边（对齐 pyg-lib）：正权重耗尽后由剩余零权重边补足；有放回时零权重边不会被采中。
- 时间采样：`node_time`（长度 `N`）或 `edge_time`（长度 `E`）二选一，要求 `disjoint=True` 且每个邻接表按时间升序；`seed_time` 可覆盖种子时间，省略时使用 `node_time[seed]`。`edge_time` 必须提供 `seed_time`；`temporal_strategy` 为 `uniform` 或 `last`。时间采样暂不支持 `edge_weight`。
- `directed=False`（无向诱导子图）不支持，会显式报错。
- `disjoint=True` 时每个种子生成独立子图，`node` 输出形状 `[M, 2]`，每行为 `(batch_id, original_node_id)`；否则 `node` 为一维全局节点列表，种子在前，其余新节点按首次出现顺序追加。
- 返回 `(row, col, node, edge_id, num_sampled_nodes, num_sampled_edges)`：`row`/`col` 为采样边的本地端点（默认 `row` 为中心节点、`col` 为邻居；`csc=True` 时交换），`edge_id` 为原 `col` 数组中的边号（`return_edge_id=False` 时为 `None`），最后两项为各跳采样节点数和边数的 Python 列表，首项节点数等于 `seed.numel()`。所有索引张量与输入索引同 dtype/device。
- 随机序列由 `rng_seed`（或别名 `random_seed`，`[0, 2**32)`）确定，未提供时从 PyTorch CPU 随机源取种子。内核使用当前 NPU stream，并在读取各跳计数、裁剪精确输出长度时同步一次；输入校验包含少量设备标量读取。仅提供 `arch22` 原生内核（`csrc/npu/neighbor_sampler/`）。

```python
import torch
import ops_gnn

rowptr = torch.tensor([0, 2, 3, 3], dtype=torch.long, device="npu")
col = torch.tensor([1, 2, 0], dtype=torch.long, device="npu")
seed = torch.tensor([0], dtype=torch.long, device="npu")
row, col_out, node, edge_id, nodes_per_hop, edges_per_hop = \
    ops_gnn.neighbor_sampler(rowptr, col, seed, [-1], rng_seed=1)
# node -> [0, 1, 2], row -> [0, 0], col_out -> [1, 2], edge_id -> [0, 1]
```

测试位于 `test/neighbor_sampler/arch22/`：`golden.py` 提供 Python 参考实现与语义不变量检查，`test_neighbor_sampler.py` 覆盖 int32/int64、多跳、无放回/有放回、`csc`、`disjoint`、权重（含零权重补足、FP64 极小正权重与有限大权重）、节点/边时间采样、边界与非法输入，`benchmark_neighbor_sampler.py` 提供延迟基准。

### 运行测试

```sh
# 运行当前机器芯片型号对应的所有测试（pytest test/ 自动只收集对应目录）
pytest test/ -v

# 运行单个算子测试（950 上为 arch35，A2/A3 上为 arch22）
pytest test/spmm_max/arch22/test_spmm_max.py -v
pytest test/spmm_min/arch22/test_spmm_min.py -v
pytest test/spmm_sum/arch22/test_spmm_sum.py -v
pytest test/spmm_mul_sum/arch22/test_spmm_mul_sum.py -v
pytest test/unified_spmm/arch22/test_unified_spmm.py -v
pytest test/spmm/arch35/test_spmm.py -v
pytest test/spmm_sum/arch35/test_spmm_sum.py -v
pytest test/spmm_max/arch35/test_spmm_max.py -v
pytest test/spmm_min/arch35/test_spmm_min.py -v
pytest test/unified_spmm/arch35/test_unified_spmm.py -v
pytest test/gather_csr/arch35/test_gather_csr.py -v
pytest test/segment_max_csr/arch35/test_segment_max_csr.py -v
pytest test/graclus_cluster/arch35/test_graclus_cluster.py -v
pytest test/graclus_cluster/arch22/test_graclus_cluster.py -v
python -m pytest test/gather_coo/arch35/test_gather_coo.py -v
python -m pytest test/gather_coo/arch22/test_gather_coo.py -v
pytest test/random_walk/arch35/test_random_walk.py -v
pytest test/radius/arch35/test_radius.py -v
pytest test/sparse/arch35/test_sparse.py -v
pytest test/matrix_exp/arch35/test_matrix_exp.py -v
pytest test/coo_has_duplicate/arch22 -v

# 运行 random_walk 性能测试
NPU_DEVICE_ID=<device_id> python test/random_walk/arch35/benchmark_random_walk.py

# 运行 SpMM 性能测试
NPU_DEVICE_ID=<device_id> python test/spmm_max/arch22/benchmark_spmm_max.py
NPU_DEVICE_ID=<device_id> python test/spmm_min/arch22/benchmark_spmm_min.py
NPU_DEVICE_ID=<device_id> python test/spmm_sum/arch22/benchmark_spmm_sum.py
NPU_DEVICE_ID=<device_id> python test/spmm_mul_sum/arch22/benchmark_spmm_mul_sum.py
# 三维 BSpMM 示例；max/min 脚本同样支持 --batches
NPU_DEVICE_ID=<device_id> python test/spmm_sum/arch22/benchmark_spmm_sum.py --batches 4
NPU_DEVICE_ID=<device_id> python test/unified_spmm/arch22/benchmark_unified_spmm.py
# 高维二元广播：[N,3,1] 与 [E,2,3,4] 聚合为 [M,2,3,4]
NPU_DEVICE_ID=<device_id> python test/unified_spmm/arch22/benchmark_unified_spmm.py \
  --op mul --reduce mean --lhs-shape 3,1 --rhs-shape 2,3,4
# 950（arch35）原生内核性能测试，脚本按平台单独记录
NPU_DEVICE_ID=<device_id> python test/spmm/arch35/benchmark_spmm.py --op mul --reduce mean
NPU_DEVICE_ID=<device_id> python test/spmm/arch35/benchmark_spmm.py --batches 4
NPU_DEVICE_ID=<device_id> python test/spmm_sum/arch35/benchmark_spmm_sum.py
NPU_DEVICE_ID=<device_id> python test/spmm_max/arch35/benchmark_spmm_max.py
NPU_DEVICE_ID=<device_id> python test/spmm_min/arch35/benchmark_spmm_min.py
NPU_DEVICE_ID=<device_id> python test/unified_spmm/arch35/benchmark_unified_spmm.py

# 运行 radius 官方标杆性能测试
python test/radius/arch35/benchmark_radius.py

# 运行单个测试用例
pytest test/segment_max_csr/arch35/test_segment_max_csr.py::test_segment_max_csr_basic -v
```

### 测试编写模板

```python
import pytest
import torch
import ops_gnn

def test_my_operator():
    """测试基本功能"""
    device_id = int(os.environ.get("NPU_DEVICE_ID", 0))
    torch.npu.set_device(device_id)          # 1. 指定 NPU 设备
    torch.manual_seed(42)            # 2. 设置随机种子

    # 3. 创建 NPU Tensor
    src = torch.tensor([...], dtype=torch.float32, device=device)

    # 4. 调用算子
    result = ops_gnn.my_op(src)

    # 5. 验证：设备、形状、数值
    assert result.device.type == 'npu'
    assert result.shape == expected_shape
    assert torch.allclose(result, expected)
```

---

### segment_coo — 排序 COO 分段归约

`segment_coo(src, index, out=None, dim_size=None, reduce="sum")` 返回归约值。
`segment_sum_coo`、`segment_add_coo`、`segment_mean_coo` 参数相同但不接受
reduce；`segment_min_coo`、`segment_max_coo` 返回 `(values, indices)`。

index 为排序的非负 int64，归约维为 `index.dim()-1`，前部维度支持广播。
src rank 为 1–8，支持 float16/float32/bfloat16/int8/uint8/int32/int64。
支持非连续输入和 out；对齐暂存的结果写回原 out。提供 out 时由它确定
输出段数，否则使用 dim_size 或最大 index 加一。mul 不支持。

A2 前向语义：所有 reduce 都使用已有 out 初值；sum/add 累加，mean 在累加后
按段内计数计算，min/max 仅在严格改善时更新 value/arg。每个 batch 的首个非空段
使用 out[0]，即使其标签不为 0；后续段使用对应初值。空段和空输入保留已有 out。
普通极值平局保留首次位置；每个 feature 的 arg 状态初始为 0，跨非空段及 batch
延续，空段输出归约维长度哨兵且不改变状态。无 out 时用 dtype 有限极值初始化，
最终仍等于初始化值的结果置零，源 NaN 不更新极值；全 NaN 非空段的 arg 延续
之前的状态。INT8/UINT8 mean 的非空计数收窄为零时显式返回零，不执行设备除零。
这些规则只描述 NPU 前向，不提供反向传播或特殊 arg 的梯度正确性保证。

A2 同时允许 index 在归约维长度为 1 时广播。非连续 out 对照相同初值的连续 CPU
副本验证数值和 arg，并检查原视图写回、返回原 out 及视图外存储不变；这不声明
与 CPU 原始非连续 out API 的异常行为相同。

Ascend 950 保留原有行为：sum/add 覆盖 out、极值末次平局，以及 byte mean
零除数时的数学均值约定；本次 A2 修改不改变该后端。

```python
src = torch.tensor([[1., 2.], [3., 4.], [5., 6.]], device="npu")
index = torch.tensor([0, 0, 2], dtype=torch.int64, device="npu")
values = ops_gnn.segment_coo(src, index, dim_size=4, reduce="sum")
# [[4., 6.], [0., 0.], [5., 6.], [0., 0.]]
```

## 四、返回主文档

- **[返回 README](../../README.md)**
- **[查看开发指导](development_guide.md)**

## torch_sparse 工具接口

Ascend A2/A3（arch22）与 Ascend 950（arch35）均支持 `non_diag_mask` 以及 `SparseTensor.set_diag/fill_diag` 的 NPU 前端适配；A2/A3 的 `non_diag_mask` 使用 arch22 原生内核，语义与下文一致。`torch_sparse_random_walk*` 仍仅在 950 上提供原生内核，A2/A3 调用会抛出 `RuntimeError`。

A2/A3 上 `import ops_gnn` 同时安装 `torch_sparse.spmm`（COO）、`torch_sparse.matmul`、`SparseTensor.spmm/matmul/__matmul__` 以及 `torch.ops.torch_sparse.spmm_sum/spmm_mean` 的 NPU 前端。NPU 路径调用 ops-gnn 原生 CSR 内核（无权输入使用 `spmm_sum_csr`/`unified_spmm_csr`，加权输入使用 `spmm_mul_sum_csr`）；一阶反向对稠密操作数复用 `csr_transpose` 与上述 SpMM 内核，对边权重复用 `sddmm_csr`（`dot` 或 `mul`）。支持的归约为 `sum`/`add`/`mean`，稠密输入为 float16/float32 二维张量，`value` 可为一维或二维；A2/A3 上 `min`/`max` 与高维稠密输入分别抛出 `NotImplementedError` 或 `ValueError`。COO 输入先按行稳定排序转换为 CSR。PyG 的 `spmm` 工具及 GCN/GIN 别名会把 NPU `SparseTensor` 输入路由到该前端，CPU/CUDA 输入保持上游实现。

`torch_sparse.mul` / `mul_` 配合稠密行/列缩放张量时提供 NPU 前端适配：行缩放通过 `ops_gnn.gather_csr` 展开缩放张量，列缩放通过 `ops_gnn.index_select` 收集（float16/bfloat16 缩放张量先转换为 float32 再执行原生收集，随后按 `value.dtype` 转回，无权输入则转回缩放张量 dtype），缩放后的边值返回新的 `SparseTensor`（`mul_` 原地更新）。支持上游 `(rows, 1, ...)` / `(1, cols, ...)` 带特征尾维的缩放形状，二维缩放向量在 `value` 为多维时也可广播到尾部特征维。自动求导覆盖边 `value` 与缩放张量。非 NPU 输入及 SparseTensor × SparseTensor 分支保持上游实现。Ascend 950 构建尚未提供原生 `index_select` 绑定时，列缩放临时回退到 `torch.index_select`。

`torch_sparse.sum`（包括 `SparseTensor.sum` 与 `torch_sparse.reduce.reduction(..., reduce="sum")`）同样提供 NPU `SparseTensor` 前端适配：加权 `dim=0` 走 `ops_gnn.scatter`（保留反向），加权 `dim=1` 走 `ops_gnn.segment_csr`（反向复用 `ops_gnn.gather_csr` 原生内核），无权输入使用 scatter 计数或 rowptr 差分，`dim=None` 与 feature 维归约使用原生张量运算；非 NPU 输入保持上游实现。

### non_diag_mask

```text
non_diag_mask(row, col, M, N, k) -> Tensor
```

`row`、`col` 为同一 NPU 上长度相同的一维 int64 COO 索引，M、N 为非负矩阵尺寸，k 为有符号对角偏移。允许非连续输入，Host 在原设备上生成连续副本。

每个元素须满足 `0 <= row[i] < M`、`0 <= col[i] < N`。任一维度为零时输入必须没有元素；索引无需排序，可重复。Host 即时检查元数据，索引内容在 NPU 上检查，因此越界错误可能在 `torch.npu.synchronize()` 等同步点才以设备异常暴露。同步前返回 Tensor 不代表非法输入成功；发生错误后不能继续使用结果或复用该上下文计时。

输出为 bool 张量，长度为 `E + num_diag`。当 `k >= 0` 时，`num_diag = max(0, min(M, N-k))`；否则为 `max(0, min(M+k, N))`。前 E 个元素为 `col-row != k`，尾部补 `num_diag` 个 False。

这是任务定义的公共掩码排列。`SparseTensor.set_diag/fill_diag` 的 NPU 适配器另外完成 COO 排序与 CSR 缓存重建，不将该排列直接当作上游有序插入的散布索引。CPU/CUDA 前端保持原实现。

### 可选 SparseTensor 前端的替换值

有权输入的 `values` 可为 None、Python 数值标量，或能广播至 `[num_diag, *value.shape[1:]]` 的 Tensor。Tensor 必须与原权重处于同一设备（包括设备编号）；多元素及空 Tensor 的 dtype 也必须相同。单元素 Tensor 保留 PyTorch 标量转换，包含零维及 `[1,1]` 等形状；不能表示的转换或不兼容广播由框架报错。类型、设备和 dtype 检查发生在 native mask 调用之前，空对角线也不绕过检查。

无权输入忽略传入 values，输出继续无权。对于有权输入，None 将各对角 feature 填为 1；这是既有 NPU 扩展行为，不声称与上游所有广播边界完全等价。底层 Tensor 计算可在不安装可选 SparseTensor 包时独立测试。


### torch_sparse_random_walk

```text
torch_sparse_random_walk(rowptr, col, start, walk_length) -> Tensor
torch_sparse_random_walk_with_rand(rowptr, col, start, walk_length, rand) -> Tensor
```

前三个参数为同一 NPU 上的一维 int64 张量，分别为 CSR 指针、列索引和起点。`walk_length` 非负；输出 int64 `[S, walk_length+1]`，首列为起点。每一步均匀选择当前节点的邻居；遇到合法零度节点则终止，该行后续元素为 -1。非法 CSR、越界索引或非法起点会报错，不按合法死端处理。

公共入口从 NPU 生成器取得随机状态，在设备上执行 Philox。`torch_sparse_random_walk_with_rand` 接受同设备 float32 `[S, walk_length]` 随机数，供共享随机输入的数值对照。随机值须有限且处于 `[0, 1)`；索引乘法的 float32 舍入可能得到 degree，此时限制为 degree-1。

相同 seed 不意味着不同后端的随机序列一致。单邻居图和共享 rand 的路径可做逐元素对照；公共多邻居接口的跨后端一致性需同时对齐 RNG 算法及消费顺序。


### 实现与错误处理

- Host 校验 dtype、维度、设备、尺寸和输出长度溢出；内核融合内容范围检查，输出与连续副本始终留在 NPU。
- 内核提交到调用者当前 NPU stream。元信息错误立即抛出；设备内容错误通过设备异常在同步点暴露。负例应在独立进程中运行并显式同步，不能将异常后的设备上下文继续用作后续计时环境。
- 内核分别位于 `csrc/npu/non_diag_mask` 和 `csrc/npu/torch_sparse_random_walk`，避免与已有 random_walk 内核和构建对象重名。`non_diag_mask` 内核同时提供 `arch22` 与 `arch35` 实现，共用 host 端校验与参数接口。
- 公开 Host/Kernel C++ 接口统一处于 `opsgnn`；工具类游走参数命名为 `TorchSparseRandomWalkLaunchParams`，与原 node2vec 算子的参数类型区分。Dispatcher 命名空间与 C++ 命名空间分别维护。
- 兼容前端位于 `python/ops_gnn/torch_sparse_utils.py`。dispatcher 注册保留 `torch_sparse` 和辅助 `ops_gnn` 接口，不提供 CPU 计算回退。
- 内核不申请算法 workspace；随机输入、输出、连续副本及 SparseTensor 前端临时张量仍占用内存，不能据此称全调用零额外内存。


### csrmm — CSR 稀疏矩阵乘（对齐 DGL `CSRMM`）

```python
ops_gnn.csrmm(
    a_indptr, a_indices, a_weights, b_indptr, b_indices, b_weights,
    num_cols=None, a_eids=None, b_eids=None
) -> Tuple[Tensor, Tensor, Tensor]
```

计算 `C = A @ B`，其中 `A` 是 `(m, k)` CSR，`B` 是 `(k, n)` CSR。输出的稀疏结构是
A 的行经 B 可达列的**并集**（显式 0 保留），每一行的列索引按升序排列，与 DGL
`CSRMM` 语义一致。

- `a_indptr` / `a_indices` / `b_indptr` / `b_indices`：同一 NPU 上的一维 `int32`
  或 `int64` 张量，四个张量 dtype 必须一致；`a_indptr` 长度 `m+1`，`b_indptr`
  长度 `k+1`。
- `a_weights` / `b_weights`：与索引一一对应的一维 `float16`/`float32` 权重，
  二者 dtype 相同；FP16 按 float32 累加后一次性舍入回 FP16。
- `num_cols`：B 的列数 `n`；省略时取 `max(b_indices) + 1`。
- `a_eids` / `b_eids`：可选的边号数组，对应 DGL 的 `A.data` / `B.data`。给定时
  权重按 eid 解释，并在调用内核前重排为 CSR 顺序。

返回 `(c_indptr, c_indices, c_weights)`：`c_indptr`/`c_indices` 与输入索引同
dtype，`c_weights` 与输入权重同 dtype。

当某一行引用的 B 切片超出 UB 预算时抛出 `RuntimeError`；本算子不提供 CPU 回退。
不支持 autograd、批处理和 hetero，超出范围时应使用 DGL 原生路径。

```python
from ops_gnn import csrmm

c_indptr, c_indices, c_weights = csrmm(
    a_indptr, a_indices, a_weights, b_indptr, b_indices, b_weights, num_cols=n)
```

测试位于 `test/csrmm/arch22/`。

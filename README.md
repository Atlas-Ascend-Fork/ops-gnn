<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# ops-gnn

[English](README_en.md) | 简体中文

ops-gnn 是昇腾生态下针对图神经网络（GNN）推出的一款算子库，支持基于NPU对图神经网络进行加速。

## 项目结构

```text
ops-gnn/
├── csrc/                       # C++/AscendC源码目录
│   ├── pybind.cpp              # PyTorch绑定代码
│   └── npu/                    # NPU相关代码（按算子分类）
├── docs/                       # 文档目录（API 说明见 docs/*/api_reference.md）
├── python/                     # Python源码目录
│   └── ops_gnn/                # Python包目录
├── test/                       # 测试目录（按 <算子>/<架构> 组织）
├── scripts/                    # 构建脚本目录
│   └── build.sh                # 统一构建脚本
├── cmake/                      # CMake配置
│   └── OpsGNNConfig.cmake.in
├── CMakeLists.txt              # CMake构建配置
├── setup.py                    # Python 安装脚本（setuptools + CMake）
├── setup.cfg                   # setuptools配置
├── pyproject.toml              # 现代Python项目配置
├── MANIFEST.in                 # 打包清单
└── LICENSE                     # CANN 许可证
```

`csrc/npu` 下各算子目录包含 `op_host` 和 `op_kernel/<arch>`；测试按 `test/<算子>/<arch>` 组织，各架构子目录包含 `golden.py`、功能测试文件和性能测试文件。其中，`<arch>` 表示目标架构对应的目录名。默认编译 `arch22` 与 `arch35`；运行测试时只处理当前机器芯片型号对应的目录：950 → `arch35`，A2/A3 → `arch22`。

## 环境要求

- Python 3.9+
- CMake 3.18+
- CANN 9.1.0 及以上 + HDK（驱动/固件）25.7.rc1 及以上
- PyTorch 2.7+
- 与 PyTorch、CANN 匹配的 torch_npu
- CANN Toolkit (AscendC 编译器)
- C++17 或更高版本编译器
- 支持平台：Ascend 950（arch35）与 A2/A3（arch22）；其他平台不支持
- glibc 2.41 版本暂不支持

### CANN 环境配置

```bash
# 激活 CANN 环境
source /usr/local/Ascend/cann/set_env.sh
```

如果 CANN 安装在自定义路径，请执行：

```bash
source ${install_path}/cann/set_env.sh
```

## 安装方法

### 方法1：使用pip直接安装

```bash
# 安装开发模式
python3 -m pip install --no-build-isolation --no-deps -e .
```

### 方法2：使用构建脚本

```bash
cd scripts

# 构建 Python 包
./build.sh python
cd ..
```

构建脚本的 `cpp` 阶段默认最多并行 4 个任务，Python 包的原生扩展默认并行编译 4 个任务，以降低编译内存峰值。两者均可通过 `CMAKE_BUILD_PARALLEL_LEVEL` 指定并行数，例如在仓库根目录执行 `CMAKE_BUILD_PARALLEL_LEVEL=4 bash scripts/build.sh cpp` 或 `CMAKE_BUILD_PARALLEL_LEVEL=4 bash scripts/build.sh python`。

### 方法3：使用CMake（Linux）

```bash
mkdir -p build_cmake
cd build_cmake
cmake ..
cmake --build .
cd ..
```

### 构建产物与目标设备

执行 `bash scripts/build.sh python` 时，自动生成
`0.1.0.dev<北京时间 YYYYMMDD>` 版本（默认不带 `build tag`）；也可通过
`OPSGNN_BUILD_VERSION` 显式指定版本，同一版本重复构建时可通过
`OPSGNN_BUILD_TAG` 或 `--build-tag` 指定 PEP 427 构建序号（如 `1`、`2`，
生成 `ops_gnn-<version>-<build_tag>-<tags>.whl`）。
wheel 文件名、包内元数据及安装后的 `ops_gnn.__version__`
使用同一版本，上传时无需重命名。

三种方法均将可分发的 wheel 包保存到 `output/whl/`。方法 1、2 同时完成开发模式安装；
方法 3 在编译共享库后自动打包。
wheel 使用统一版本号。默认编译
arch22（A2、A3）和 arch35（950），并分别打包
`libopsgnn_npu_kernel-A2-A3.so`（A2/A3 共用）和
`libopsgnn_npu_kernel-950.so`。安装后导入 `ops_gnn` 时依据 `npu-smi`
检测设备，加载对应的原生扩展与 kernel；也可设置 `CANN_TARGET=a2/a3/950`
显式选择。A2/A3 的原生扩展和 kernel 共用 `python/ops_gnn/A2-A3/`，
950 使用 `python/ops_gnn/950/`；单独编译 a2 或 a3 生成的 wheel 均适用于 A2/A3。

只编译对应目标时，方法 1 设置 `CANN_TARGET` 环境变量，方法 2 使用
`--cann-target a2/a3/950`，方法 3 使用 `-DCANN_TARGET=a2/a3/950`。
也可用 `NPU_ARCH=dav-2201` 同时编译 A2/A3，或
`NPU_ARCH=dav-3510` 只编译 950。

## 功能测试

Ascend 950 的 torch_sparse SpMM 随 `ops_gnn` 一起构建和安装。安装
`torch_sparse` 后，在导入其前端函数前执行
`from ops_gnn import torch_sparse_spmm` 注册 NPU 路径。接口与约束见
[SpMM API 文档](docs/zh/api_reference.md#torch_sparse_spmm)，依赖、构建与测试命令见
[开发指南](docs/zh/development_guide.md#torch_sparse_spmm)。


```bash
# 安装测试依赖
pip install pytest pytest-cov scipy

# 快速开始：先跑当前架构的导入用例（950 上为 arch35，A2/A3 上为 arch22）
pytest test/common/test_import.py -v

# 运行当前机器芯片型号对应的所有功能测试（950→arch35，A2/A3→arch22）
pytest test/ -v
```

运行单个算子的功能测试：

```bash
NPU_DEVICE_ID=<device_id> python3 -m pytest test/<op>/<arch>/test_<op>.py -v
```

其中，`<arch>` 按芯片型号取 `arch35`（950）或 `arch22`（A2/A3），`<op>` 表示算子名，`<device_id>` 表示设备 ID。

## 性能测试

运行单个算子的性能测试：

```bash
NPU_DEVICE_ID=<device_id> python3 test/<op>/<arch>/benchmark_<op>.py
```

其中，`<arch>` 按芯片型号取 `arch35`（950）或 `arch22`（A2/A3），`<op>` 表示算子名，`<device_id>` 表示设备 ID。

## 使用示例

```python
import torch
import ops_gnn

# CSR 格式的分段最大值运算
src = torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=torch.float32, device='npu')
indptr = torch.tensor([0, 2, 4], dtype=torch.int32, device='npu')
result = ops_gnn.segment_max_csr(src, indptr)
print(result)  # 输出: tensor([[3, 4], [7, 8]], device='npu:0')

# torch_sparse 兼容：row indices <-> CSR rowptr
row = torch.tensor([2, 2, 4, 5, 5, 6], dtype=torch.long, device='npu')
rowptr = ops_gnn.ind2ptr(row, 8)          # 替换 torch.ops.torch_sparse.ind2ptr(row, 8)
row2 = ops_gnn.ptr2ind(rowptr, 6)         # 替换 torch.ops.torch_sparse.ptr2ind(rowptr, 6)

# COO 行扩展；index 必须为有序 int64
src = torch.arange(20, dtype=torch.float32, device='npu').reshape(5, 4)
index = torch.tensor([0, 1, 1, 4], dtype=torch.int64, device='npu')
result = ops_gnn.gather_coo(src, index)
print(result.shape)  # 输出: torch.Size([4, 4])

# 按 CSR 指针展开 segment 特征
src = torch.tensor([[1, 2], [3, 4]], dtype=torch.float16, device='npu')
indptr = torch.tensor([0, 2, 5], dtype=torch.int64, device='npu')
result = ops_gnn.gather_csr(src, indptr)
print(result.shape)  # torch.Size([5, 2])

# torch_scatter 兼容的 Scatter 归约
src = torch.randn(10, 6, 64, dtype=torch.float32, device='npu')
index = torch.randint(0, 4, (10,), dtype=torch.long, device='npu')
result = ops_gnn.scatter(src, index, dim=0, dim_size=4, reduce='sum')
print(result.shape)  # torch.Size([4, 6, 64])
```

## 算子列表

| 算子 | 功能 | 设备支持 | API 文档 |
|------|------|----------|----------|
| `gather_coo` | 按有序 COO 索引扩展源行 | NPU（A2/A3、950） | [gather_coo — COO 行扩展](docs/zh/api_reference.md#gather_coo--coo-行扩展) |
| `gather_csr` | 按 CSR 指针展开 segment 特征 | NPU | [gather_csr - CSR 分段展开](docs/zh/api_reference.md#gather_csr---csr-分段展开) |
| `index_select` / `index_select_scalar` | 扁平张量按索引取值（对齐 DGL `aten::IndexSelect`） | NPU（A2/A3 arch22、950 arch35） | [index_select — 扁平张量按索引取值](docs/zh/api_reference.md#index_select--扁平张量按索引取值) |
| `segment_mm` | 分段矩阵乘：`a` 的行按 `seglen_a` 分块后与 `b[r]` 相乘 | NPU（A2/A3，arch22） | [segment_mm — 分段矩阵乘](docs/zh/api_reference.md#segment_mm--分段矩阵乘) |
| `gather_mm_scatter` | 按 `idx_c` 散射累加的 Gather 矩阵乘 | NPU（A2/A3，arch22） | [gather_mm_scatter — Gather 矩阵乘散射累加](docs/zh/api_reference.md#gather_mm_scatter--gather-矩阵乘散射累加) |
| `disjoint_union_coo` | 多个 COO 按累积偏移合并（对齐 DGL `DisjointUnionCoo`） | NPU（A2/A3 arch22、950 arch35） | [disjoint_union_coo — 多个 COO 合并](docs/zh/api_reference.md) |
| `fps` | 与 torch_cluster 对齐的最远点采样 | NPU（A2/A3 arch22、950 arch35） | [fps — 最远点采样](docs/zh/api_reference.md#fps--最远点采样) |
| `random_walk` | COO 图上的均匀或 node2vec 偏置随机游走 | NPU | [random_walk — NPU 随机游走](docs/zh/api_reference.md#random_walk--npu-随机游走) |
| `sample` | CSR 行上有放回邻居采样（对齐 torch_sparse.sample） | NPU（A2/A3 arch22、950 arch35） | [sample — CSR 邻居采样](docs/zh/api_reference.md#sample--csr-邻居采样对齐-torch_sparsesample) |
| `subgraph` | CSR 图在节点子集上的诱导子图（按 `nodes` 重编号，返回可选原边号） | NPU（A2/A3 arch22、950 arch35） | [subgraph — CSR 诱导子图](docs/zh/api_reference.md#subgraph--csr-诱导子图) |
| `sample_adj` | CSR 邻居采样并构造局部邻接（对齐 torch_sparse / pyg_lib `sample_adj`，返回 `rowptr/col/n_id/e_id`） | NPU（A2/A3 arch22、950 arch35） | [sample_adj — CSR 邻接采样](docs/zh/api_reference.md#sample_adj--csr-邻接采样) |
| `segment_max_csr` | CSR 格式的分段最大值运算 | NPU | [segment_max_csr — CSR 分段最大值](docs/zh/api_reference.md#segment_max_csr--csr-分段最大值) |
| `segment_csr` / `segment_*_csr` | int64 CSR 分段归约算子族（sum/add/mean/min/max） | NPU（A2/A3、950） | [segment_csr — int64 CSR 分段归约算子族](docs/zh/api_reference.md#segment_csr--int64-csr-分段归约算子族) |
| `segment_coo` / `segment_*_coo` | 排序 COO 分段归约算子族（sum/add/mean/min/max） | NPU（A2/A3、950） | [segment_coo — 排序 COO 分段归约](docs/zh/api_reference.md#segment_coo--排序-coo-分段归约) |
| `segment_logsumexp` | CSR 格式的分段 logsumexp（数值稳定） | NPU（A2/A3、950） | [segment_logsumexp — CSR 分段 logsumexp](docs/zh/api_reference.md#segment_logsumexp--csr-分段-logsumexp) |
| `segment_mm_backward_b` | 分段矩阵乘的右操作数梯度：逐段堆叠 `a_seg^T @ d_c_seg` | NPU（A2/A3，arch22） | [segment_mm_backward_b — 分段矩阵乘的右操作数梯度](docs/zh/api_reference.md#segment_mm_backward_b--分段矩阵乘的右操作数梯度) |
| `scatter_softmax` | 按 index 分组的分组 softmax（torch_scatter 兼容，可求导） | NPU（A2/A3、950） | [scatter_softmax — 分组 softmax](docs/zh/api_reference.md#scatter_softmax--分组-softmax) |
| `scatter_log_softmax` | 按 index 分组的分组 log-softmax（torch_scatter 兼容，可求导） | NPU（A2/A3、950） | [scatter_log_softmax — 分组 log-softmax](docs/zh/api_reference.md#scatter_log_softmax--分组-log-softmax) |
| `scatter_logsumexp` | 按 index 分组约简 log-sum-exp（torch_scatter 兼容，可求导） | NPU（A2/A3、950） | [scatter_logsumexp — 分组 log-sum-exp](docs/zh/api_reference.md#scatter_logsumexp--分组-log-sum-exp) |
| `scatter_std` | 按 index 分组计算标准差（torch_scatter 兼容，可求导） | NPU（A2/A3、950） | [scatter_std — 分组标准差](docs/zh/api_reference.md#scatter_std--分组标准差) |
| `edge_softmax` | CSR 每段入边上的边 softmax（DGL 兼容，可求导） | NPU（A2/A3、950） | [edge_softmax — CSR 边 softmax](docs/zh/api_reference.md#edge_softmax--csr-边-softmax) |
| `radius` / `radius_graph` | 半径内邻居搜索（torch_cluster 兼容，Ascend 950PR） | NPU | [radius / radius_graph — 半径内邻居搜索](docs/zh/api_reference.md#radius--radius_graph--半径内邻居搜索) |
| `knn` / `knn_graph` | 精确近邻检索与图构建（Ascend 950PR） | NPU | [knn / knn_graph — 精确近邻搜索](docs/zh/api_reference.md#knn--knn_graph--精确近邻搜索) |
| `nearest` | 同batch最近y点的全局索引 | NPU（A2/A3、950） | [nearest](docs/zh/api_reference.md) |
| `grid_cluster` | 将点坐标映射为规则网格的线性 int64 ID（torch_cluster 兼容） | NPU（950，arch35） | [grid_cluster — 规则网格聚类](docs/zh/api_reference.md) |
| `matrix_exp` | 计算批量方阵的矩阵指数 | NPU（Ascend 950，arch35） | [matrix_exp — 矩阵指数](docs/zh/api_reference.md#matrix_exp--矩阵指数) |
| `graclus_cluster` | 图贪心聚类 | NPU（A2/A3、950） / CPU float64 回退 | [graclus_cluster — 图贪心聚类](docs/zh/api_reference.md#graclus_cluster--图贪心聚类) |
| `ind2ptr` | 有序行索引转 CSR 行指针（对齐 torch_sparse） | NPU | [ind2ptr — 行索引转 CSR 行指针](docs/zh/api_reference.md#ind2ptr--行索引转-csr-行指针) |
| `coo_get_data` | 按 (row, col) 查询首个匹配 COO 边（对齐 DGL `COOGetData`） | NPU（A2/A3，arch22） | [coo_get_data — COO 边对查询](docs/zh/api_reference.md#coo_get_data--coo-边对查询) |
| `coo_get_data_and_indices` | 按 (row, col) 查询全部匹配 COO 边并返回 (row, col, data)（对齐 DGL `COOGetDataAndIndices`） | NPU（A2/A3，arch22） | [coo_get_data_and_indices — COO 多边查询](docs/zh/api_reference.md#coo_get_data_and_indices--coo-多边查询) |
| `ptr2ind` | CSR 行指针转行索引（对齐 torch_sparse） | NPU | [ptr2ind — CSR 行指针转行索引](docs/zh/api_reference.md#ptr2ind--csr-行指针转行索引) |
| `csr_transpose` | CSR 结构转置为 CSC（torch_sparse `transpose` 的结构部分） | NPU（A2/A3、950） | [csr_transpose — CSR 结构转置](docs/zh/api_reference.md#csr_transpose--csr-结构转置) |
| `csr_to_coo` | CSR 转 COO：展开行号并可选按 `data_as_order` 重排（对齐 DGL `CSRToCOO`） | NPU（950，arch35） | [csr_to_coo — CSR 转 COO](docs/zh/api_reference.md#csr_to_coo--csr-转-coo) |
| `csr_get_row_nnz` | CSR 每行非零元个数（入度/行长度） | NPU（A2/A3 arch22；950 arch35） | [csr_get_row_nnz — CSR 每行非零元个数](docs/zh/api_reference.md#csr_get_row_nnz--csr-每行非零元个数) |
| `csr_slice_rows` | 按行列表或连续行区间切分 CSR，输出 CSR | NPU（A2/A3，arch22） | [csr_slice_rows — CSR 行切分](docs/zh/api_reference.md#csr_slice_rows--csr-行切分) |
| `csr_get_data` | CSR 边对查询：按 (row, col) 返回首个匹配条目的值（对齐 DGL `CSRGetData`） | NPU（A2/A3 arch22；950 arch35） | [csr_get_data — CSR 边对查询](docs/zh/api_reference.md#csr_get_data--csr-边对查询) |
| `csr_get_data_and_indices` | CSR 边对查询：返回所有匹配条目的全局边号与值（ops_gnn 扩展接口，非 DGL 三元组） | NPU（A2/A3 arch22；950 arch35） | [csr_get_data_and_indices — CSR 全匹配查询](docs/zh/api_reference.md#csr_get_data_and_indices--csr-全匹配查询) |
| `csr_get_row_data` | CSR 行取值：按行号拼接所选行的全部条目值（对齐 DGL `CSRGetRowData`） | NPU（A2/A3 arch22；950 arch35） | [csr_get_row_data — CSR 行取值拼接](docs/zh/api_reference.md#csr_get_row_data--csr-行取值拼接) |
| `index_sort` | 稳定索引排序，返回排序结果与置换（对齐 PyG） | NPU（A2/A3、950） | [index_sort — 稳定索引排序](docs/zh/api_reference.md#index_sort--稳定索引排序) |
| `sort_edge_index` | COO 边表按源/目标节点排序并搬移边属性（对齐 PyG） | NPU（A2/A3、950） | [sort_edge_index — COO 边表排序](docs/zh/api_reference.md#sort_edge_index--coo-边表排序) |
| `neighbor_sampler` / `neighbor_sample` | 多跳均匀/加权/时序邻居采样与本地子图映射（对齐 PyG `neighbor_sample`） | NPU（A2/A3，arch22） | [neighbor_sampler — PyG 邻居采样](docs/zh/api_reference.md#neighbor_sampler--pyg-邻居采样) |
| `scatter` / `scatter_*` | 与 torch_scatter 对齐的索引分组归约 | NPU / CPU float64、int64 回退 | [scatter — Scatter 系列归约](docs/zh/api_reference.md#scatter--scatter-系列归约) |
| `spmm` | CSR copy/binary 消息与 sum/max/min/mean 聚合 | NPU（A2/A3 arch22；950 arch35） | [spmm — 一维与二维 CSR 聚合](docs/zh/api_reference.md#spmm--csr-通用聚合) |
| `bspmm` | 三维及更高维 CSR copy/binary 消息聚合 | NPU（A2/A3 arch22；950 arch35） | [bspmm — 高维 CSR 聚合](docs/zh/api_reference.md#bspmm--批量-csr-通用聚合) |
| `spmm_csr_hetero` | 异构 CSR 分段聚合，一次 launch 覆盖全部关系 | NPU（A2/A3 arch22；950 arch35） | [spmm_csr_hetero — 异构 CSR 分段聚合](docs/zh/api_reference.md#spmm_csr_hetero--异构-csr-分段聚合) |
| `sddmm_csr` | CSR 广义 SDDMM | NPU（A2/A3，arch22） | [sddmm_csr — CSR 广义 SDDMM](docs/zh/api_reference.md#sddmm_csr--csr-广义-sddmm) |
| `sddmm_coo` | COO 广义 SDDMM | NPU（A2/A3，arch22） | [sddmm_coo — COO 广义 SDDMM](docs/zh/api_reference.md#sddmm_coo--coo-广义-sddmm) |
| `coo_row_wise_topk` | COO 行 top-k 选择（assembler） | NPU（A2/A3，arch22） | [coo_row_wise_topk — COO 行 top-k 选择](docs/zh/api_reference.md#coo_row_wise_topk--coo-行-top-k-选择) |
| `coo_row_wise_sampling_uniform` | COO 行均匀采样（assembler） | NPU（A2/A3，arch22） | [coo_row_wise_sampling_uniform — COO 行均匀采样](docs/zh/api_reference.md#coo_row_wise_sampling_uniform--coo-行均匀采样) |
| `csr_row_wise_sampling_biased` | 按 tag 分桶的偏置 CSR 行采样 | NPU（A2/A3，arch22） | [csr_row_wise_sampling_biased — 按 tag 分桶的偏置 CSR 行采样](docs/zh/api_reference.md#csr_row_wise_sampling_biased--按-tag-分桶的偏置-csr-行采样) |
| `csr_row_wise_topk` | CSR 行 top-k 选择 | NPU（A2/A3，arch22） | [csr_row_wise_topk — CSR 行 top-k 选择](docs/zh/api_reference.md#csr_row_wise_topk--csr-行-top-k-选择) |
| `csr_row_wise_per_etype_sampling_uniform` | 按边类型分组的 COO 行均匀采样 | NPU（A2/A3，arch22） | [csr_row_wise_per_etype_sampling_uniform — 按边类型分组的 COO 行均匀采样](docs/zh/api_reference.md#csr_row_wise_per_etype_sampling_uniform--按边类型分组的-coo-行均匀采样) |
| `coo_row_wise_sampling` | COO 概率/掩码加权行采样（assembler） | NPU（A2/A3，arch22） | [coo_row_wise_sampling — COO 概率/掩码加权行采样](docs/zh/api_reference.md#coo_row_wise_sampling--coo-概率掩码加权行采样) |
| `csr_row_wise_sampling_uniform` | CSR 行均匀邻居采样 | NPU（A2/A3，arch22） | [csr_row_wise_sampling_uniform — CSR 行均匀邻居采样](docs/zh/api_reference.md#csr_row_wise_sampling_uniform--csr-行均匀邻居采样) |
| `coo_row_wise_per_etype_sampling` | COO 按边类型加权行采样（assembler） | NPU（A2/A3，arch22） | [coo_row_wise_per_etype_sampling — COO 按边类型加权行采样](docs/zh/api_reference.md#coo_row_wise_per_etype_sampling--coo-按边类型加权行采样) |
| `csr_row_wise_sampling` | 带概率/掩码的 CSR 行采样 | NPU（A2/A3，arch22） | [csr_row_wise_sampling — 带概率/掩码的 CSR 行采样](docs/zh/api_reference.md#csr_row_wise_sampling--带概率掩码的-csr-行采样) |
| `coalesce` | PyG 边去重：排序 + 分段归约，对齐 `torch_geometric.utils.coalesce` | NPU（950 / A2 / A3） | [coalesce — PyG 边去重](docs/zh/api_reference.md#coalesce--pyg-边去重) |
| `coo_to_csr` | COO 边表按行稳定转 CSR（对齐 DGL `COOToCSR`） | NPU（A2/A3 arch22；950 arch35） | [coo_to_csr — COO 边表转 CSR](docs/zh/api_reference.md#coo_to_csr--coo-边表转-csr) |
| `coo_is_nonzero` | 按 (row, col) 判断 COO 边是否存在（对齐 DGL `COOIsNonZero`） | NPU（A2/A3，arch22） | [coo_is_nonzero — COO 边存在性判断](docs/zh/api_reference.md#coo_is_nonzero--coo-边存在性判断) |
| `csr_row_wise_sampling_uniform_fused` | 融合 seed 映射的 CSR 行均匀采样 | NPU（A2/A3，arch22） | [csr_row_wise_sampling_uniform_fused — 融合 seed 映射的 CSR 行均匀采样](docs/zh/api_reference.md#csr_row_wise_sampling_uniform_fused--融合-seed-映射的-csr-行均匀采样) |
| `spspmm` | 稀疏×稀疏矩阵乘（对齐 `torch_sparse.spspmm`），输出行主序合并 COO | NPU（950 / A2 / A3） | [spspmm — 稀疏×稀疏矩阵乘](docs/zh/api_reference.md#spspmm--稀疏稀疏矩阵乘) |
| `spadd` | 稀疏矩阵加法（对齐 `torch_sparse.spadd`），`alpha` 加权、输出行主序合并 COO | NPU（950 / A2 / A3） | [spadd — 稀疏矩阵加法](docs/zh/api_reference.md#spadd--稀疏矩阵加法) |

## experimental 算子

experimental 算子使用 `experimental/<op>/` 独立目录，与正式算子共用构建设施。
默认启用，`scripts/build.sh python --no-experimental` 或 pip 构建时设置
`OPSGNN_BUILD_EXPERIMENTAL=OFF` 可关闭；CMake 使用 `-DOPSGNN_BUILD_EXPERIMENTAL=OFF`。
切换后重新构建安装，OFF 时不安装 `ops_gnn.experimental`。

新增方式见
[开发指导：新增 experimental 算子](docs/zh/development_guide.md#七新增-experimental-算子)。

## 开发指南

### 添加新的 NPU 算子

1. 在 `csrc/npu/<op>/op_kernel/<arch>/` 中创建 AscendC 内核文件（`.cpp`）和头文件（`.h`）
2. 在 `csrc/npu/<op>/op_host/` 中创建算子接口实现（`.cpp`）和头文件（`.h`）
3. 在 `csrc/pybind.cpp` 中添加 PyTorch 绑定
4. 在 `python/ops_gnn/` 中创建 Python 接口声明文件
5. 更新 `python/ops_gnn/__init__.py` 导出新函数
6. 在 `test/<op>/<arch>/` 中添加 `golden.py`、`test_<op>.py` 和 `benchmark_<op>.py`

其中，`<op>` 表示算子名，`<arch>` 按芯片型号取 `arch35`（950）或 `arch22`（A2/A3）。

## 许可证

CANN Open Software License Agreement Version 2.0

第三方来源的版权和许可全文集中保留于 [LICENSE](LICENSE)，
KNN 的改编范围见[API 文档](docs/zh/api_reference.md#knn-第三方来源)。

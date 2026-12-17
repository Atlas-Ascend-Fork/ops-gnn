# ops-gnn 开发指导

本文档提供 ops-gnn 库的开发环境构建、算子开发指南和测试说明。

## 一、环境构建

### 安装 CANN 软件

#### 安装前准备

离线安装时，请单击[获取链接](https://www.hiascend.com/developer/download/community/result?module=cann)下载 CANN 软件包，并上传到安装环境任意路径。

#### 安装 CANN

请使用 CANN 9.1.0 及以上版本，并配套 HDK（驱动/固件）25.7.rc1 及以上版本，其他版本暂不支持。

```sh
chmod +x Ascend-cann-toolkit_${VERSION}_linux-$(arch).run
./Ascend-cann-toolkit_${VERSION}_linux-$(arch).run --install
```

其中 `${VERSION}` 表示对应的 CANN 版本（如 9.1.0），`$(arch)` 表示 CPU 架构。

#### 安装后配置

```bash
source /usr/local/Ascend/cann/set_env.sh
```

如果 CANN 安装在自定义路径，请执行：

```bash
source ${install_path}/cann/set_env.sh
```

### CANN 详细安装指南

开发者可访问[昇腾文档-昇腾社区](https://www.hiascend.com/document) → CANN 社区版 → 软件安装，查看 CANN 软件安装引导，根据机器环境、操作系统和业务场景选择后阅读详细安装步骤。

### 依赖安装

ops-gnn 依赖以下组件：

| 组件 | 版本要求 | 说明 |
|------|---------|------|
| Python | 3.9+ | |
| CMake | 3.18+ | C++ 构建系统 |
| GCC | 7.0+ | C++17 编译器 |
| PyTorch | 2.7+ | 需从昇腾社区获取 NPU 适配版本 |
| torch_npu | 与 PyTorch、CANN 匹配 | PyTorch NPU 设备后端 |
| CANN Toolkit | 9.1.0+ | AscendC 编译器、Bisheng 编译器、运行时库 |
| HDK（驱动/固件） | 25.7.rc1+ | Ascend 硬件驱动和固件 |

`torch` 和 `torch_npu` 需从[昇腾社区下载页面](https://www.hiascend.com/developer/download/community)获取适配 Ascend 硬件的版本。

支持平台为 Ascend 950（arch35）与 A2/A3（910B/910C，arch22），其他平台不支持。

glibc 2.41 版本暂不支持。

```sh
# 系统工具链
sudo apt install build-essential cmake

# 测试依赖（可选）
pip install pytest pytest-cov
```

### 安装 ops-gnn

```sh
# 方式一：pip 开发模式安装
python3 -m pip install --no-build-isolation --no-deps -e .

# 方式二：构建脚本安装
cd scripts
./build.sh python
cd ..

# 方式三：CMake 手动编译
mkdir build_cmake && cd build_cmake
cmake ..
cmake --build .
cd ..
```

## 二、项目架构

### 分层架构设计

ops-gnn 采用 PyTorch 扩展 + AscendC 内核的分层架构：

```text
┌─────────────────────────────────────────────┐
│              Python 接口层                   │
│   python/ops_gnn/<op>.py                    │
│   (类型注解、参数预处理、文档)                 │
├─────────────────────────────────────────────┤
│              PyTorch 绑定层                  │
│   csrc/pybind.cpp                           │
│   (PYBIND11_MODULE 注册、参数映射)            │
├─────────────────────────────────────────────┤
│              Host 端算子层                   │
│   csrc/npu/<op>/op_host/<op>.cpp/.h            │
│   (参数解析、Tiling 计算、Kernel 启动、流管理)  │
├─────────────────────────────────────────────┤
│              AscendC Kernel 层              │
│   csrc/npu/<op>/op_kernel/<arch>/<op>.cpp/.h          │
│   (AscendC SIMT/VF 编程、向量计算、数据搬移)    │
└─────────────────────────────────────────────┘
```

**架构说明：**

- **Python 接口层**：提供用户友好的 Python API，包含类型注解、docstring 和使用示例
- **PyTorch 绑定层**：通过 pybind11 将 C++ 函数暴露给 Python，处理 Tensor 参数传递
- **Host 端算子层**：运行在主机 CPU，负责参数校验、Tiling 数据计算、AscendC Kernel 启动和 Stream 同步
- **AscendC Kernel 层**：运行在 NPU 设备端（AIV 核），实现核心计算逻辑

### 目录结构

```text
ops-gnn
├── csrc/                           # C++/AscendC 源码目录
│   ├── pybind.cpp                  # PyTorch 绑定代码
│   └── npu/                        # NPU 相关代码（按算子分类）
├── docs/                           # 文档目录（API 说明见 docs/*/api_reference.md）
├── python/                         # Python 源码目录
│   └── ops_gnn/                    # Python 包目录
├── test/                           # 测试目录（按 <算子>/<架构> 组织）
├── scripts/                        # 构建脚本目录
│   └── build.sh                    # 统一构建/测试脚本（python/cpp/all/test）
├── cmake/                          # CMake 配置
│   └── OpsGNNConfig.cmake.in       # CMake 包配置模板
├── CMakeLists.txt                  # CMake 构建配置
├── setup.py                        # Python 安装脚本（setuptools + cmake）
├── setup.cfg                       # setuptools 配置
├── pyproject.toml                  # 现代 Python 项目配置
├── MANIFEST.in                     # 打包清单
└── LICENSE                         # CANN 许可证
```

`csrc/npu` 下各算子目录包含 `op_host` 和 `op_kernel/<arch>`；测试按 `test/<算子>/<arch>` 组织，各架构子目录包含 `golden.py`、功能测试文件和性能测试文件。其中，`<arch>` 表示目标架构对应的目录名。默认编译 `arch22` 和 `arch35`；测试只处理当前机器芯片型号对应的目录：950 → `arch35`，A2(910B)/A3(910C) → `arch22`。

### 核心文件说明

| 文件 | 功能说明 |
|------|---------|
| `csrc/pybind.cpp` | PyTorch 绑定入口，通过 `PYBIND11_MODULE` 注册所有 C++ 算子到 Python |
| `csrc/npu/<op>/op_host/<op>.h` | Host 端算子接口声明，定义函数签名 |
| `csrc/npu/<op>/op_host/<op>.cpp` | Host 端算子实现：Tensor 维度解析、Tiling 参数计算、dtype 分发、Stream 管理 |
| `csrc/npu/<op>/op_kernel/<arch>/<op>.h` | Kernel Launch 函数声明（Host 端调用入口） |
| `csrc/npu/<op>/op_kernel/<arch>/<op>.cpp` | Kernel Launch 实现 + 模板显式实例化 + `<<<>>>` 启动语法 |
| `csrc/npu/<op>/op_kernel/<arch>/<op>_kernel.h` | AscendC Kernel 核心类实现（Init → Process → Compute 流水线） |
| `csrc/npu/<op>/op_kernel/<arch>/<op>_tiling.h` | Tiling 数据结构定义（传递给 Device 端的参数结构体） |
| `python/ops_gnn/<op>.py` | Python 接口封装：类型注解、参数默认值处理、调用 `_pybind.<op>` |
| `python/ops_gnn/__init__.py` | 包入口，从各模块导入并注册到 `__all__` |
| `python/ops_gnn/typing.py` | 类型别名（`Tensor`, `OptTensor`） |

## 三、代码规范

### 命名规范

**C++ 层：**

- 文件名：小写下划线分隔，如 `segment_max_csr_kernel.h`
- 函数名：大驼峰，如 `LaunchSegmentMaxCsrKernel`
- 结构体名：大驼峰，如 `SegmentMaxCsrTilingData`
- 类名：大驼峰，如 `SegmentMaxCsrKernel`
- 模板参数：大驼峰或单字母大写，如 `typename T`

**Python 层：**

- 文件名：小写下划线分隔，如 `segment_max_csr.py`
- 函数名：小写下划线分隔，如 `segment_max_csr`
- 与 PyTorch 风格保持一致

### 代码风格

- C++ 遵循 C++17 标准，使用 `#pragma once` 头文件保护
- AscendC Kernel 使用 `__aicore__`、`__global__`、`__gm__` 等修饰符
- 使用 namespace `AscendC` 下的 API
- Python 接口使用类型注解（`Tensor`, `OptTensor`, `Optional[Tensor]`）
- 每个文件顶部包含 CANN Open Software License 版权声明

### 文件组织规范

每个算子严格遵循以下文件拆分：

```text
csrc/npu/<op>/
├── op_host/
│   ├── <op>.h          # Host 接口声明
│   └── <op>.cpp        # Host 实现
└── op_kernel/
    └── <arch>/
        ├── <op>.h               # Kernel Launch 声明
        ├── <op>.cpp             # Kernel Launch 实现 + 模板实例化
        ├── <op>_kernel.h        # Kernel 核心类（简单算子可合并到 <op>.cpp）
        └── <op>_tiling.h        # Tiling 结构体
```

## 四、构建系统

### CMake 构建

CMakeLists.txt 负责编译 AscendC Kernel 和 PyTorch 绑定库：

1. 使用 bisheng 编译器将 Kernel 源文件编译为 `libopsgnn_npu_kernel.so`
2. 将 `csrc/pybind.cpp` + host 端代码编译为 `_pybind.so`
3. 产物安装到 `output/kernel/`

关键 CMake 变量：

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `NPU_ARCH` | NPU 架构 | 默认构建两种架构；设置 `dav-3510` 仅构建 950，设置 `dav-2201` 构建 A2/A3 |
| `WITH_PYTHON` | 是否编译 Python 绑定 | `ON` |
| `ASCEND_HOME_PATH` | CANN 安装路径 | 从环境变量读取 |
| `Python3_ROOT_DIR` | Python 根目录 | build.sh 自动导出 |

### setuptools 构建

`setup.py` 调用 CMake 编译并生成 wheel 包。`build_with_cmake()` 构建前会自动清理旧 `CMakeCache.txt`，避免 pip 临时目录导致路径不一致。

## 五、测试指南

### 运行功能测试

```sh
# 运行当前机器芯片型号对应的所有功能测试（950→arch35，A2/A3→arch22）
pytest test/ -v
# 或直接指定目录
pytest test/spmm_max/arch22/test_spmm_max.py -v                       # arch22 单个算子测试
pytest test/segment_max_csr/arch35/test_segment_max_csr.py -v             # 单个算子测试
pytest test/segment_max_csr/arch35/test_segment_max_csr.py::test_segment_max_csr_basic -v  # 单个测试用例
```

> 说明：`pytest test/` 会依据本地芯片型号只收集对应目录 —— 950 上只跑 `arch35`（`arch22` 被忽略），A2/A3 上只跑 `arch22`（`arch35` 被忽略）。

### 运行性能测试

```sh
NPU_DEVICE_ID=<device_id> python test/<op>/<arch>/benchmark_<op>.py
```

其中，`<arch>` 按芯片型号取 `arch35`（950）或 `arch22`（A2/A3），`<op>` 表示算子名，`<device_id>` 表示设备 ID。

### 功能测试编写模式

1. `torch.npu.set_device(int(os.environ.get("NPU_DEVICE_ID", 0)))` 指定 NPU 设备
2. `torch.manual_seed(42)` 保证可复现
3. 用 `.npu()` 方法创建 NPU Tensor（如 `torch.randint(...).npu()`）
4. 调用 `ops_gnn.<op>(...)` 
5. 验证结果：设备类型、形状、数值正确性

### 功能测试覆盖要求

| 场景 | 说明 |
|------|------|
| 基本功能 | 典型输入 |
| 不同 dtype | float32, float16, int32, int16 |
| 边界情况 | 空 segment、单元素 |
| 可选参数 | optional_out |
| 多维输入 | 2D/3D Tensor |
| 广播场景 | indptr 广播 |

## 六、算子开发实例

本节以 `segment_max_csr` 为例，说明开发新算子的流程。

### 调用链分析

```text
用户代码
    └─→ ops_gnn.segment_max_csr(src, indptr, optional_out)
            │  python/ops_gnn/segment_max_csr.py
            │  （旧接口参数默认值处理；Gather COO 的 None 由 pybind 显式传递）
            └─→ _pybind.segment_max_csr(src, indptr, optional_out)
                    │  csrc/pybind.cpp
                    │  (PYBIND11_MODULE 注册)
                    └─→ segment_max_csr()  [Host]
                            │  csrc/npu/segment_max_csr/op_host/segment_max_csr.cpp
                            │  (维度解析、Tiling填充、dtype分发、Stream管理)
                            └─→ LaunchSegmentMaxCsrKernel<T>()
                                    │  csrc/npu/segment_max_csr/op_kernel/<arch>/segment_max_csr.cpp
                                    │  (获取AIV核数、<<<>>>启动)
                                    └─→ segment_max_csr_kernel<T>  [Device]
                                            │  segment_max_csr_kernel.h
                                            │  (Init → Process → Compute 流水线)
```

每层职责：

- **Python**（`python/ops_gnn/<op>.py`）：类型注解、可选参数默认值、调用 `_pybind.<op>`
- **PyBind**（`csrc/pybind.cpp`）：`m.def("<op>", &func, py::arg(...), ...)` 注册 C++ 函数
- **Host**（`csrc/npu/<op>/op_host/`）：Tensor 维度解析 → Tiling 参数计算 → `torch::empty` 创建输出 → 按 `scalar_type` 分发模板 Launch。旧算子可以自行管理 Stream；Gather COO 必须复用 PyTorch 当前 NPU stream，不创建、同步或销毁私有 ACL Stream。
- **Kernel Launch**（`csrc/npu/<op>/op_kernel/<arch>/<op>.cpp`）：`GetCoreNumAiv()` 获取核数 → `<<<coreNum, nullptr, stream>>>` 启动 → 显式模板实例化
- **Kernel 实现**（`<op>_kernel.h`）：`Init()` 解析 Tiling + 分配 Buffer/Event → `Process()` 按 Block 分配工作范围 → `Compute()` 双缓冲流水线（DataCopy → Max/Add → DataCopy）

### 新增算子文件清单

以 `segment_max_csr` 为模板，每个新算子需创建：

```text
csrc/npu/<op>/op_host/
├── <op>.h                   # torch::Tensor <op>(torch::Tensor ...);
└── <op>.cpp                 # Host 实现

csrc/npu/<op>/op_kernel/<arch>/
├── <op>.h                   # template<typename T> void Launch<Op>Kernel(...);
├── <op>.cpp                 # Launch 实现 + 模板实例化
├── <op>_kernel.h            # Kernel 核心类 (Init/Process/Compute)
└── <op>_tiling.h            # struct <Op>TilingData { uint32_t/uint64_t ... };

python/ops_gnn/
└── <op>.py                  # Python 接口

test/<op>/<arch>/
├── golden.py                # CPU/参考实现
├── test_<op>.py             # 功能测试
└── benchmark_<op>.py        # 性能测试
```

其中 `<arch>` 按芯片型号取 `arch35`（950）或 `arch22`（A2/A3）。

此外需修改两个文件：

- `csrc/pybind.cpp`：`#include "<op>/op_host/<op>.h"` + `m.def("<op>", ...)`
- `python/ops_gnn/__init__.py`：`from .<op> import <op>` + 加入 `__all__`

简单算子可合并文件：无 Tiling 时省略 `_tiling.h`，逻辑简单时 `<op>_kernel.h` 可合并到 `<op>.cpp`（参考 `ptr2ind`）。

### 两种 Kernel 模式

| 特性 | ptr2ind | segment_max_csr |
|------|-----------|----------------|
| 文件数 | 2个（.h + .cpp） | launch + kernel + tiling（4文件） |
| 编程模型 | SIMT (`__simt_vf__` + `VF_CALL`) | Kernel类 (TPipe + Buffer + Event) |
| 数据搬移 | 直接 GM 读写 | DataCopy + 双缓冲流水线 |
| Tiling | 无（标量参数直传） | Tiling 结构体 |
| 适用 | 逐元素操作 | 规约、分段、多级流水线 |

### 开发流程总结

1. 参照 `segment_max_csr` 创建目录结构和文件
2. 定义 Tiling 结构体（不含指针；形状、长度和地址相关字段按需使用 64-bit）
3. 实现 Kernel 核心类（Init → Process → Compute），用 TPipe + Event 做双缓冲流水线
4. 实现 Launch 函数，`<<<>>>` 用 `#pragma GCC diagnostic` 包围
5. Host 端：维度解析 → Tiling 填充 → `torch::empty` → dtype 分发 Launch；需要异步语义的算子复用当前 PyTorch NPU stream，不在算子内部创建或同步私有 Stream
6. 在 `pybind.cpp` 中 `m.def(...)` 注册
7. 编写 Python 接口（类型注解 + docstring + 默认值处理）
8. 更新 `__init__.py` 导出
9. 编写测试（至少覆盖基本功能、多个 dtype、边界情况）

### segment_csr 文件职责

Host 校验 Tensor 元数据，并在当前 NPU stream 上选择计算路径。
Kernel 入口为 `SegmentCsr` 和 `SegmentCsrVector`，Python 继续导出
`segment_*_csr` 算子族。Kernel 文件位于 `csrc/npu/segment_csr/op_kernel/arch35/`：

| 文件 | 职责 |
| --- | --- |
| `segment_csr.h` | 枚举、dtype 分发、向量路径条件和入口声明 |
| `segment_csr.cpp` | 通用 SIMT 归约及 packed 访存 |
| `segment_csr_vec_kernel.cpp` | AIV 搬运、同步和寄存器路径分发 |
| `segment_csr_extrema.h` | FP16/INT64 极值及首次出现索引 |
| `segment_csr_sum.h` | sum/mean 计算及各 dtype 的数值行为 |
| `segment_csr_uniform.h` | 快路径启用前逐项检查所有分段指针 |

主头文件和主翻译单元按算子名命名，与同仓算子及产品评审要求对齐。
SIMT 和 AIV 两种执行模型继续分别编译；本轮目录整改不改变计算与分发逻辑。

产品测试采用 `test/segment_csr/arch35/`，只保留四个文件：

| 文件 | 职责 |
| --- | --- |
| `test_segment_csr.py` | 将 API、跨调用语义和向量路径用例集中在一个参数化测试套件 |
| `test_segment_csr_golden.py` | CPU golden 的整数 mean 精确性回归用例 |
| `golden.py` | 纯 PyTorch CPU 值与首次极值索引参考 |
| `benchmark_segment_csr.py` | 独立的 29 组形状计时，输入和日志辅助函数内聚于该文件 |

合并保留所有原测试函数、断言和参数组合。扩展测试与向量回归的 dtype
常量分别命名，保留各自不同的支持范围。非连续输入继续在 NPU 上构造
并断言 stride，内部格式告警继续按失败处理。

任务专用基线表、验收报告编排器和 profiler 脚本放在 PR 验证附件的
`validation_inputs/` 中。完整的 464 项正确性与性能门禁独立于日常 pytest
收集。解压附件后，在产品仓根目录执行：

```bash
PYTHONPATH=python python -m pytest test/segment_csr/arch35 test/segment_max_csr -q
CSR_PRODUCT_ROOT="$PWD" PYTHONPATH=python python /path/to/evidence/validation_inputs/run_segment_csr_acceptance.py --all --warmup 20 --iter 100
```

外部验收脚本仅通过 `CSR_PRODUCT_ROOT` 定位产品源码和二进制；输入、参考
计算、计时方式及 0.45 门槛保持原样。Profiler 独立运行，用于诊断，不能替代接口计时。


### segment_coo 验证入口

功能用例集中在一个文件，参考和性能工具分别独立；验证环境需安装真实的
CPU torch_scatter 2.1.2（选择与当前 Python/PyTorch 匹配的 CPU wheel）。
测试不会用跳过或 mock 代替该参考。执行前加载 CANN 环境并构建扩展：

```bash
NPU_ARCH=dav-3510 python setup.py build_ext --inplace
PYTHONPATH=python python -m pytest test/segment_coo/arch35 -q -ra
for reduce in sum mean min max; do
  PYTHONPATH=python python test/segment_coo/arch35/benchmark_segment_coo.py \
    --reduce "$reduce" --warmup 20 --iter 100
done
```

### torch_sparse_spmm

接口约束和示例见 [API 文档](api_reference.md#torch_sparse_spmm)。

#### 文件职责

| 文件 | 职责 |
| --- | --- |
| `python/ops_gnn/torch_sparse_spmm.py` | torch_sparse 适配、输入检查、拓扑缓存与一阶梯度 |
| `csrc/npu/torch_sparse_spmm/op_host/torch_sparse_spmm.cpp` | ATen 接口、参数校验及当前 NPU stream 上的分发 |
| `csrc/npu/torch_sparse_spmm/op_kernel/arch35/torch_sparse_spmm.h` / `.cpp` | `TorchSparseSpmm` 及 ValueGrad、Validate、Convert、PermuteValues 辅助入口声明与实现 |
| `torch_sparse_spmm_kernel.h` / `torch_sparse_spmm_tiling.h` | 计算模板和形状参数 |
| `csrc/pybind.cpp` | 六个中央绑定，复用 ops_gnn 包 |

入口采用同仓 `SegmentCsr`、`SegmentCoo` 的算子名称格式。辅助入口使用 `TorchSparseSpmm` 前缀。

#### 构建与依赖

使用 Ascend 950（dav-3510）、CANN 9.1.0 及匹配的 PyTorch/torch_npu。
需要安装与 PyTorch 匹配的 torch_sparse、torch_scatter；PyG 测试另需
torch_geometric。Python 接口兼容仓库的 Python 3.9+ 范围。

在 ops-gnn 仓库根目录执行：

```bash
source /usr/local/Ascend/cann/set_env.sh
CANN_TARGET=950 NPU_ARCH=dav-3510 MAX_JOBS=2 python -m pip install --no-build-isolation --no-deps -e .
```

更新原生代码后重新构建。`dav-2201` 构建不提供此模块。
Host、Kernel 通过仓库 CMake 的架构目录扫描编译；绑定集中在
`csrc/pybind.cpp`，不创建独立扩展包。

#### 测试与性能测试

在仓库根目录执行，测试要求安装本模块和 NPU 依赖：

```bash
python -m pytest -q test/torch_sparse_spmm/arch35/test_torch_sparse_spmm.py
python test/torch_sparse_spmm/arch35/benchmark_torch_sparse_spmm.py --reduce sum --iter 100 --warmup 20
python test/torch_sparse_spmm/arch35/benchmark_torch_sparse_spmm.py --format coo --dtype fp32
```

测试目录仅包含 benchmark、golden 和功能测试三个文件。功能测试覆盖七种
精度组合、四种归约、梯度、参数防护、缓存失效和 PyG GCN/GIN。
PyG 依赖缺失时仅跳过 PyG 用例，其余功能测试继续执行。
benchmark 在脚本内生成输入，报告同步后的平均调用耗时（毫秒）。
COO 测量预热后的调用，包含边权重排和 SpMM；首次转换不计入该平均值。
任务验收用例、ATK 和 profiler 工具保存在 PR 的独立验证附件中。

### spspmm

接口约束和示例见 [API 文档](api_reference.md#spspmm--稀疏稀疏矩阵乘)。

#### 文件职责

| 文件 | 职责 |
| --- | --- |
| `python/ops_gnn/spspmm.py` | 公共接口、COO 参数校验、`coalesced=False` 时的排序合并 |
| `csrc/npu/spspmm/op_host/spspmm.cpp` | ATen 接口、int64→int32 收窄、缓冲区分配、`nnz(C)` 回读与当前 NPU stream 上的五段调度 |
| `csrc/npu/spspmm/op_kernel/common/spspmm_common.h` | 两架构共享的接口声明、扫描分块、候选槽位上限、错误标志宽度与 `SpspmmShape` |
| `csrc/npu/spspmm/op_kernel/arch35/spspmm.cpp` | 950 设备入口与 `<<<>>>` 启动（行直方图、前缀和、逐行归并、压缩） |
| `csrc/npu/spspmm/op_kernel/arch35/spspmm_kernel.h` | arch35 SIMT 内核：坐标收窄与校验、直方图、三遍前缀和、候选乘积计数、有序归并与 COO 压缩 |
| `csrc/npu/spspmm/op_kernel/arch35/spspmm_tiling.h` | 线程数与归并哨兵等 arch35 常量 |
| `csrc/npu/spspmm/op_kernel/arch22/spspmm.cpp` / `spspmm_kernel.h` | arch22 经典 AscendC 内核与启动：逐 block 直方图、分块三遍前缀和、逐行有序归并（UB cursors，超长行回落设备 cursors）与压缩 |
| `csrc/pybind.cpp` | `spspmm` 绑定，arch22 与 arch35 两个分支都注册 |

内核按 `count → 计算 → 压缩` 组织：行直方图加前缀和得到 CSR 行指针；逐行统计
`Σ nnzB(k)` 候选上界并前缀和；每行由一个执行单元（arch22 为 block，arch35 为线程）
用 cursors 做 k 路有序归并，按列升序累加得到唯一列；最后按唯一计数做前缀和，
回读 `nnz(C)` 后分配输出并压缩。
arch35 用 SIMT 线程、直方图阶段用设备原子加计数；arch22 以 `GetValue`/`SetValue` 标量
访问配合 `DataCopyPad` 写出，并对相邻 block 可能共享的 32 字节块做对齐处理。两个架构的
列合并阶段都不使用原子或共享内存，结构与数值均确定。

#### 构建与依赖

950 使用 CANN 9.1.0，A2/A3 使用 CANN 9.2.x，均只需匹配的 PyTorch/torch_npu，无额外第三方依赖。
在 ops-gnn 仓库根目录按目标平台执行：

```bash
source /usr/local/Ascend/cann/set_env.sh
# Ascend 950（arch35）
CANN_TARGET=950 NPU_ARCH=dav-3510 MAX_JOBS=2 python -m pip install --no-build-isolation --no-deps -e .
# A2/A3（arch22）
CANN_TARGET=a2 NPU_ARCH=dav-2201 MAX_JOBS=2 python -m pip install --no-build-isolation --no-deps -e .
```

新增算子目录由仓库 CMake 的架构目录扫描自动收集，无需修改 `CMakeLists.txt`。

#### 测试与性能测试

```bash
python -m pytest -q test/spspmm/arch35/test_spspmm.py
python test/spspmm/arch35/benchmark_spspmm.py --iter 20
python -m pytest -q test/spspmm/arch22/test_spspmm.py
python test/spspmm/arch22/benchmark_spspmm.py --iter 20
```

测试目录仅包含 benchmark、golden 和功能测试三个文件。golden 用 float64 在 CPU 上
独立累加，覆盖随机形状、空输入、`k == 1`、自环、重复坐标、零值抵消、hub 行、
超过一个前缀和分块的行数、`coalesced=True` 校验和非法输入防护。benchmark 分别测量
已合并输入的原生内核路径与默认合入路径，每项为三轮中位数。

### spadd

接口约束和示例见 [API 文档](api_reference.md#spadd--稀疏矩阵加法)。

#### 文件职责

| 文件 | 职责 |
| --- | --- |
| `python/ops_gnn/spadd.py` | 公共接口、COO 参数校验、`coalesced=False` 时的合并（arch22 用原生 `coalesce`，950 用 `argsort` + `scatter_add_`） |
| `csrc/npu/spadd/op_host/spadd.cpp` | ATen 接口、int64→int32 收窄、缓冲区分配、`nnz(C)` 回读与当前 NPU stream 上的五段调度 |
| `csrc/npu/spadd/op_kernel/common/spadd_common.h` | 两架构共享的接口声明、扫描分块、错误标志宽度与 `SpaddShape` |
| `csrc/npu/spadd/op_kernel/arch35/spadd.cpp` | 950 设备入口与 `<<<>>>` 启动（二分建行指针、逐行并集计数、三段 scan、逐行归并写回） |
| `csrc/npu/spadd/op_kernel/arch35/spadd_kernel.h` | arch35 SIMT 内核：坐标收窄与校验、行指针与列序校验、行并集计数、scan |
| `csrc/npu/spadd/op_kernel/arch35/spadd_merge.h` | arch35 有序并集归并与 COO 写回 |
| `csrc/npu/spadd/op_kernel/arch35/spadd_tiling.h` | 线程数等 arch35 常量 |
| `csrc/npu/spadd/op_kernel/arch22/spadd.cpp` / `spadd_kernel.h` / `spadd_merge.h` | arch22 经典 AscendC 内核与启动：窄化校验、行指针与列序校验、逐行并集计数、三段 scan、有序并集归并与 COO 压缩 |
| `csrc/pybind.cpp` | `spadd` 绑定，arch22 与 arch35 两个分支都注册 |

内核按 `窄化校验 → 行指针 → 逐行并集计数 → scan → 逐行归并写 COO` 组织：行指针直接由
已排序的行号二分加线性走查得到；每行由 k 路有序归并求两个操作数行的并集，同一列在两侧
都存在时累加 `value_a + alpha * value_b`，只有一侧存在时取该侧（B 侧乘 `alpha`）；并集
计数前缀和后回读 `nnz(C)`，再逐行写出 COO。两侧都不使用原子或共享内存，结构与数值均
确定。arch22 的 GM 写出统一走 `DataCopyPad`，并行阶段按 32 字节块对齐划分写区。

#### 构建与依赖

与 `spspmm` 相同：950 使用 CANN 9.1.0，A2/A3 使用 CANN 9.2.x，均只需匹配的
PyTorch/torch_npu，无额外第三方依赖。在 ops-gnn 仓库根目录按目标平台执行：

```bash
source /usr/local/Ascend/cann/set_env.sh
# Ascend 950（arch35）
CANN_TARGET=950 NPU_ARCH=dav-3510 MAX_JOBS=2 python -m pip install --no-build-isolation --no-deps -e .
# A2/A3（arch22）
CANN_TARGET=a2 NPU_ARCH=dav-2201 MAX_JOBS=2 python -m pip install --no-build-isolation --no-deps -e .
```

#### 测试与性能测试

```bash
python -m pytest -q test/spadd/arch35/test_spadd.py
python test/spadd/arch35/benchmark_spadd.py --iter 20
python -m pytest -q test/spadd/arch22/test_spadd.py
python test/spadd/arch22/benchmark_spadd.py --iter 20
```

测试目录仅包含 benchmark、golden 和功能测试三个文件。golden 用 float64 在 CPU 上独立
累加，覆盖随机形状、空输入、两侧独有坐标的并集、重复坐标合并、零值抵消、`alpha` 只作用
于右操作数、跨过 scan 分块的行数、hub 行、`coalesced` 校验和非法输入防护。benchmark
分别测量已合并输入的原生内核路径与默认合入路径，每项为三轮中位数。

## 七、新增 experimental 算子

正式算子沿用第六章的接入方式。本章说明如何新增到 `ops_gnn.experimental`。

### 1. 创建源码、测试与设计文档

以 `new_op` 为例，按实际支持范围创建 `arch22`（A2/A3）或 `arch35`（950）：

```text
experimental/
├── __init__.py
└── new_op/
    ├── __init__.py
    ├── new_op.py
    ├── op_host/new_op.h、new_op.cpp
    ├── op_kernel/arch22/...
    ├── op_kernel/arch35/...
    └── docs/
        ├── zh/new_op_design.md
        └── en/new_op_design_en.md
test/experimental/new_op/
├── __init__.py
└── arch22/或arch35/
    ├── __init__.py
    ├── golden.py
    ├── test_new_op.py
    └── benchmark_new_op.py
```

Host/kernel 内部组织沿用正式算子；没有实现的架构不要创建空的 kernel 目录。
测试各级目录放置 `__init__.py`，参考实现用 `from .golden import ...` 相对导入。
可选共享工具放 `experimental/common/`：Python 工具需有 `__init__.py`，安装到
`ops_gnn.experimental.common`；C++ 头文件通过 experimental include 路径复用，
`common` 不参与算子源码扫描。

### 2. 注册 native 接口

CMake 会按当前架构收集 `experimental/<op>/op_kernel/<arch>/` 及对应 Host，
生成清单和 `OPSGNN_EXPERIMENTAL_HAS_NEW_OP`。不要手工维护另一份支持列表，
也不需要为每个算子新增 CMake 编译目标。

在 `csrc/pybind.cpp` 中同时保护头文件包含与注册：

```cpp
#if defined(OPSGNN_WITH_EXPERIMENTAL) && defined(OPSGNN_EXPERIMENTAL_HAS_NEW_OP)
#include "experimental/new_op/op_host/new_op.h"
#endif
```

在已有 `PYBIND11_MODULE` 的 experimental 块中，把空子模块创建语句改为：

```cpp
#ifdef OPSGNN_WITH_EXPERIMENTAL
    py::module_ exp = m.def_submodule("experimental");
#ifdef OPSGNN_EXPERIMENTAL_HAS_NEW_OP
    exp.def("new_op", &opsgnn::NewOp);  // 按实际接口补充 py::arg 等参数
#endif
#endif
```

后续算子复用同一个 `exp` 子模块，各自使用对应的逐算子宏。

### 3. 添加 Python 封装与导出

`experimental/new_op/new_op.py` 从 `ops_gnn` 导入 `_pybind`，在调用时查询
`_pybind.experimental.new_op`；当前 variant 没有该 native 接口时，抛出说明
支持架构和重新构建方式的错误。不要在模块导入时就要求该 native 函数存在。

`experimental/new_op/__init__.py` 通过相对导入导出函数：

```python
from .new_op import new_op

__all__ = ["new_op"]
```

在 `experimental/__init__.py` 的空 `__all__` 后添加：

```python
try:
    from .new_op import new_op
except ModuleNotFoundError as exc:
    if exc.name != __name__ + ".new_op":
        raise
else:
    __all__.append("new_op")
```

普通安装只打包本次各 variant 实际编入算子的封装并集，因此某个子包可能未安装。
上面的保护只处理该子包缺席；子包内部缺失依赖仍须报错。
封装和各级入口均提交仓库。`setup.py` 自动映射安装目录，无需维护第二份源码，
也不要修改 `python/ops_gnn/__init__.py` 或将 experimental 接口加入正式 `__all__`。

### 4. 构建与调用

加载对应 CANN/PyTorch 环境后，使用 README 中任一种构建方法。默认启用
experimental；切换开关后需重新构建安装：

```bash
# 方法一
OPSGNN_BUILD_EXPERIMENTAL=OFF python3 -m pip install --no-build-isolation --no-deps -e .
# 方法二（仓库根目录执行）
(cd scripts && ./build.sh python --no-experimental)
# 方法三
cmake -S . -B build_cmake -DOPSGNN_BUILD_EXPERIMENTAL=OFF
cmake --build build_cmake
```

恢复启用时，方法一将环境变量改为 `ON`，方法二省略 `--no-experimental`，
方法三显式传 `-DOPSGNN_BUILD_EXPERIMENTAL=ON`，避免复用 OFF 缓存。
新增算子通过以下命名空间调用：

```python
import ops_gnn.experimental as exp
exp.new_op(...)
```

### 5. 更新文档

新增算子时，在中英文 README 的 experimental 章节补充算子说明和 API 文档链接，
并在 `docs/zh/api_reference.md` 中新增“experimental 算子”小节、
在 `docs/en/api_reference.md` 中新增“Experimental Operators”小节，
再在各小节下添加对应的 API 条目；已有小节时直接追加条目。
中英文设计文档保留在算子自身的 `docs/zh|en/`，不放入正式设计文档目录，
也不新增独立 README。

### 6. 验证说明

开发者自行运行对应架构的 Python API 用例，例如
`python3 -m pytest test/experimental/new_op/`。
OFF 时根 `test/conftest.py` 排除 experimental 子树，已安装包的内部加载错误不会被跳过。

验证时确认：默认构建编译正式与 experimental 算子，测试按当前架构收集两部分的全部用例；
设置 `OPSGNN_BUILD_EXPERIMENTAL=OFF` 或使用 `--no-experimental` 时，排除 experimental
算子的编译、Python 包安装和测试收集，正式算子的构建与测试不受影响。

## 八、更多资源

- **[返回 README](../../README.md)**
- **[AscendC 编程指南](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/910beta1/developerguide/ascendcdev/ascendcdev_0001.html)**
- **[PyTorch C++ Extensions](https://pytorch.org/tutorials/advanced/cpp_extension.html)**
- **[CANN 社区版文档](https://www.hiascend.com/document)**

## torch_sparse 工具接口

### 构建与启用

本模块面向 Ascend 950（`dav-3510`），使用仓库统一的 CMake 构建、`ops_gnn._pybind` 扩展和 `libopsgnn_npu_kernel.so`。在已加载 CANN 环境且安装匹配的 PyTorch、torch_npu 后，从仓库根目录安装：

```bash
NPU_ARCH=dav-3510 python3 -m pip install . --no-build-isolation
```

安装 `torch_sparse` 可启用其 `SparseTensor` 前端；导入 ops_gnn 安装 NPU 实现：

```python
import torch
import torch_npu
import ops_gnn

row = torch.tensor([0, 0, 1], dtype=torch.int64, device="npu")
col = torch.tensor([0, 1, 1], dtype=torch.int64, device="npu")
mask = ops_gnn.non_diag_mask(row, col, 2, 2, 0)
```

没有独立的 `_C.so` 或额外构建脚本。工具算子的随机游走合同与 `ops_gnn.random_walk` 的 node2vec/p/q 接口分别维护；后者的现有接口不变。950 以外架构不提供本模块的游走内核；在 Ascend A2/A3 上，`import ops_gnn` 同样会安装 `set_diag`/`fill_diag` 前端，并启用 arch22 的 `non_diag_mask` 内核，`torch_sparse_random_walk*` 仍仅支持 950。


### 测试

`test/torch_sparse_utils/arch35/` 仅保留功能、精度测试 `test_torch_sparse_utils.py`、`test_functional.py` 和独立 CPU 参考 `golden.py`。用例覆盖关键精度、元数据拦截、死端、共享随机数游走、原生 RNG 重复性、替换值合同、公开关键字参数、空起点、孤立图、CSR 转换和空稀疏输入。`test/torch_sparse_utils/arch22/` 覆盖 A2/A3 的掩码、对角插入、CSR 转换以及可选的 `torch_sparse` 前端合同；未安装 `torch_sparse` 时前端与 PyG 层用例跳过。测试依赖 PyTorch、torch_npu 和仓内扩展，通过 `NPU_DEVICE_ID` 选择设备。

```bash
NPU_DEVICE_ID=0 python -m pytest test/torch_sparse_utils/arch35 -q
NPU_DEVICE_ID=0 python -m pytest test/torch_sparse_utils/arch22 -q
```

性能看护由后续流水线执行，产品测试目录不包含性能脚本。任务书完整性能矩阵及既有逐例记录保留在独立验收材料中。

任务全量 fixtures、GPU 基线、400 项功能/性能工具、profiler 和可选上游兼容测试保存在 PR 验证附件。fixed2 是 mask200/walk200 的子集，性能唯一用例为 400 项而非 402 项；功能400使用另一套生成矩阵，不能把公共多邻居游走称为跨后端逐元素 EXACT。复现附件时保留原任务计时/内存口径、完整分母、失败/跳过及源码/二进制身份。

[返回 API 参考](api_reference.md)

## experimental 算子

experimental 算子通过 `ops_gnn.experimental` 命名空间提供接口。

默认启用；`scripts/build.sh python --no-experimental`、pip 构建环境变量
`OPSGNN_BUILD_EXPERIMENTAL=OFF` 或 CMake 的 `-DOPSGNN_BUILD_EXPERIMENTAL=OFF`
可关闭。关闭后需重新构建安装，导入该包报标准 `ModuleNotFoundError`，
`test/experimental/` 不参与 pytest 收集。

新增算子的目录、注册、导出与文档方式见
[新增 experimental 算子](#七新增-experimental-算子)。

### 算子 API 文档说明

新增 experimental 算子时，在 `docs/zh/api_reference.md` 和
`docs/en/api_reference.md` 的 experimental 独立章节中添加对应条目；
如果尚无该章节，接入算子时再创建。每条说明接口签名、参数含义与约束、返回值、
支持设备与架构，以及调用示例。
中英文 README 中的 API 文档链接指向这两份 API 文档中的对应算子条目。

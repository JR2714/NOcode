# 数值最优化课程作业

## 1. 研究内容

本仓库提供课程报告附录 A 对应的 8 个 Python 源文件、实验数据和插图。无约束部分在十维 Rosenbrock 和 Rastrigin 函数上考察步长选择、梯度计算精度和初始点对优化结果的影响。约束部分用 SLSQP 求解二维 Rosenbrock 问题，并以消元所得的全局最优解和 KKT 条件检验数值结果。

查阅实验结果可直接打开[无约束实验汇总表](archive/data/unconstrained/results.csv)、[约束实验汇总表](archive/data/constrained/results.csv)和[图 1～9](archive/figures/)。第 5 节给出了从初始点重新求解和绘图的命令。

## 2. 文件结构与程序说明

| 文件 | 内容 |
|---|---|
| [src/functions.py](src/functions.py) | 两个测试函数、解析梯度、Hessian 矩阵、前向差分和中心差分 |
| [src/evaluation.py](src/evaluation.py) | 函数与导数求值计数、预算检查、迭代记录和求解结果 |
| [src/steepest_descent.py](src/steepest_descent.py) | 最速下降法、定值步长、Armijo 回溯和强 Wolfe 线搜索 |
| [src/scipy_solvers.py](src/scipy_solvers.py) | BFGS、Nelder-Mead、trust-exact 的参数设置和迭代记录 |
| [src/metrics.py](src/metrics.py) | 误差计算、首次达标求值次数和固定预算下的迭代点选取 |
| [experiments/unconstrained.py](experiments/unconstrained.py) | 实验 A1～D 的初始点、算法配置、求解、计时和分组统计 |
| [experiments/constrained.py](experiments/constrained.py) | 实验 E 的约束及导数、SLSQP 求解、可行性和驻点残差计算 |
| [experiments/plots.py](experiments/plots.py) | 读取实验记录，生成 PDF 矢量图和 300 DPI PNG 图 |

自编最速下降法从 `steepest_descent` 进入。强 Wolfe 步长由 SciPy 的 `line_search` 搜索，程序复核充分下降和曲率条件。其余步长策略、差分梯度和迭代主循环均自行实现。三种对比算法及 SLSQP 通过 SciPy 的 `minimize` 调用。

## 3. 运行环境

实验使用 Windows 11、Intel Core i5-12400、CPython 3.12.16、NumPy 2.5.5、SciPy 1.18.1、pandas 3.1.2 和 Matplotlib 3.11.2。绘图使用宋体（SimSun）和 STIX 字体。复现原图时请先确认系统已安装宋体。

安装 [uv](https://docs.astral.sh/uv/) 后，在仓库根目录执行以下命令。`uv sync --locked` 按 `uv.lock` 安装依赖，在当前目录创建 `.venv`。

```bash
uv python install 3.12.16
uv sync --locked
uv pip check
```

## 4. 实验设计与参数

| 编号 | 比较内容 | 主要设置 |
|---|---|---|
| A1 | 定值步长 | Rosenbrock 取 0.0001、0.0005、0.001、0.002；Rastrigin 取 0.0005、0.0025、0.0045、0.006 |
| A2 | 步长策略 | 取 A1 中各函数的第二个步长为基准，与标准回溯、历史初始化回溯和强 Wolfe 线搜索比较 |
| B | 梯度精度 | 固定历史初始化回溯，比较解析梯度、前向差分和中心差分；差分步长均为 $10^{-5}$ |
| C | 典型初始点上的算法表现 | 最速下降法（SD）、BFGS、Nelder-Mead 和 trust-exact；SD 与 BFGS 采用相同的强 Wolfe 条件 |
| D | 初始点的影响 | 每个函数抽取 10 个随机点，四种算法逐点配对求解 |
| E | 约束优化 | 从可行线段内部、两个端点和两个不可行点出发；SLSQP 使用解析导数，`ftol=1e-12`，最多迭代 100 次 |

Rosenbrock 的典型初始点由 $(-1.2,1)$ 重复 5 次组成。用 `numpy.random.default_rng(2026)` 依次在 $[-0.2,0.2]^{10}$ 抽取 Rastrigin 典型点，在 $[-2,2]^{10}$ 和 $[-5.12,5.12]^{10}$ 分别抽取两个函数的随机点。A1～C 共用相同配置的求解结果，每个函数有 12 组典型点实验。加上 D 的 80 组，共 104 组无约束实验。

无约束实验的迭代次数和目标函数求值次数上限均为 500000。Armijo 回溯因子为 $1/4$，充分下降参数为 $10^{-4}$，强 Wolfe 曲率参数为 $0.9$。SD、BFGS 和 trust-exact 的梯度二范数容差为 $10^{-6}$；Nelder-Mead 的 `xatol` 和 `fatol` 均为 $10^{-8}$。

## 5. 实验复现

> [!WARNING]
> **再次运行整套实验前，请先将已有的 `results/` 改名或移走。** 即使上次运行中途停止，也请先检查该目录。若对应的输出子目录已存在，求解程序会报 `FileExistsError` 并停止，以保留已有记录。
>
> **首次运行无需创建目录。** `archive/` 存放报告使用的数据和插图，请保留原位。

在仓库根目录依次执行以下命令。前两条分别生成 `results/data/unconstrained/` 和 `results/data/constrained/`，第三条读取这两组数据，将图 1～9 写入 `results/figures/`。

```bash
uv run --locked python -m experiments.unconstrained
uv run --locked python -m experiments.constrained
uv run --locked python -m experiments.plots
```

两组求解都完成后，如需重新绘图，只执行第三条命令即可。绘图程序会覆盖 `results/figures/` 中的同名插图。

无约束实验中，每组记录一次完整轨迹。计时时关闭轨迹记录，典型点各预热一次、计时五次并取中位数，随机点每组计时一次。比较两次运行时，可先核对初始点、终止状态、求值次数和误差。耗时随处理器和系统负载变化。

## 6. 实验结果与数据说明

### 无约束实验

[无约束数据目录](archive/data/unconstrained/)中，`results.csv` 每行对应一次求解。例如 `Rosenbrock-06-p00` 表示从典型点出发，采用解析梯度和历史初始化回溯求解 Rosenbrock 问题。`06` 为 `configurations` 中从 01 开始的配置编号，`p01`～`p10` 对应随机点。`groups` 列给出该结果在报告中的实验编号。

| 文件 | 用途 |
|---|---|
| `environment.json`、`points.npz` | 查看实验环境、公共参数和各函数的初始点数组 |
| `results.csv` | 查看终止状态、迭代次数、各类求值次数、终点误差和首次达标成本 |
| 与 `run` 列同名的 `.npz` 文件 | 用 `numpy.load` 读取迭代点 `x`、函数值 `fx`、累计求值次数 `nfev` 和误差序列 |
| `budgets.csv` | 比较各预算内最后一个完整迭代状态 |
| `timings.csv` | 查看各次独立计时，单位为秒 |
| `random_summary.csv` | 按函数和算法汇总实验 D 每组全部 10 次求解的达标次数、中位数与四分位距 |

`nfev` 统计实际目标函数调用，包含差分采样、线搜索试探和额外的函数值记录。复用已有值不重复计数。试探失败时，已发生的调用计入总成本，轨迹保留到最后一个完整状态。

`solver_success` 表示算法是否按自身条件收敛。`x_error`、`f_error`、`true_grad_norm` 分别为解的欧氏距离误差、函数值绝对误差和解析梯度二范数，各以 $10^{-6}$ 为达标阈值。`hit_` 开头的列记录解误差首次达到相应阈值时的累计函数求值次数，空值表示未达到该精度。

### 约束实验

[约束数据目录](archive/data/constrained/)中，`results.csv` 给出五个初始点的求解结果。由等式消元得 $x_1=1-2x_0$，可行区间为 $1/3\leq x_0\leq\sqrt{3}-1$。参考解约为 $(0.4149443155,0.1701113690)$，仅用于求解后的误差计算。`violation` 为最大约束违反量，`stationarity` 为不等式及边界均不活跃时的 KKT 驻点残差。`history.csv` 保留初始点和 SLSQP 原始回调点，部分回调点可能不可行。

在提供 `sha256sum` 的终端中，可进入 `archive/data/` 校验归档文件。校验清单对应随仓库提供的原始记录，复跑后产生的计时文件会有差异。

```bash
cd archive/data
sha256sum -c unconstrained.sha256
sha256sum -c constrained.sha256
```

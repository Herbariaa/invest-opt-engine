# invest-opt-engine

带约束的均值-方差组合优化工具，包含 Python 参考实现、C++ 核心动态库（通过 ctypes 调用）和 FastAPI 服务，并附带收缩协方差估计、风险厌恶系数前沿扫描与带交易成本的滚动回测。

> 示例数据为合成的收益序列（固定随机种子），不构成投资建议。仓库不包含真实业务数据。

## 功能与范围

给定资产期望收益 $\mu$、协方差矩阵 $\Sigma$、风险厌恶系数 $\lambda$ 和每个资产的上下限，求解

$$
\min_{w}\quad \tfrac12 w^\top \Sigma w - \lambda \mu^\top w
\qquad\text{s.t.}\quad \sum_i w_i = 1,\quad l_i \le w_i \le u_i
$$

这是一个带箱约束的单纯形二次规划（默认 $l_i=0$，即不允许做空）。

| 模块 | 实现 | 位置 |
| --- | --- | --- |
| 协方差估计 | 样本协方差 + 向对角线收缩（数据驱动 delta，截断到 [0,1]） | `optengine/covariance.py` |
| 数值优化 | 箱约束 + 单纯形欧氏投影（二分求平移量）、FISTA 与自适应重启 | `optengine/optimizer.py`、`optengine/cpp/solver.cpp` |
| 跨语言调用 | C ABI 动态库 + `ctypes` 封装，`backend ∈ {auto, python, native}` | `optengine/native.py`、`Makefile` |
| HTTP 服务 | FastAPI：`/v1/optimize`、`/v1/frontier`、`/healthz` | `optengine/service/app.py` |
| 回测 | 滚动窗口估计 → 优化 → 持有 → 定期再平衡，按换手计成本 | `optengine/backtest.py` |

实现范围为 Python、C++ 与 FastAPI，未包含 CUDA 或 TensorRT 代码。

## 安装

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make                      # 编译 C++ 核心：optengine/cpp/liboptengine.dylib（macOS）/ .so（Linux）

python examples/demo.py   # 示例：收缩协方差 → 求解 → 前沿 → 回测
pytest                    # 23 个测试；未编译 C++ 时 native 测试自动跳过
```

也可以直接调用编译器（`Makefile` 会自动选择后缀）：

```bash
# macOS
c++ -O3 -std=c++17 -Wall -Wextra -pedantic -shared -fPIC optengine/cpp/solver.cpp -o optengine/cpp/liboptengine.dylib
# Linux
g++ -O3 -std=c++17 -Wall -Wextra -pedantic -shared -fPIC optengine/cpp/solver.cpp -o optengine/cpp/liboptengine.so
```

`OPTENGINE_LIB=/abs/path/liboptengine.so` 可指定动态库位置。找不到动态库时，`backend="auto"` 会回退到 Python 实现，`backend="native"` 会直接报错。

## 算法说明

**投影。** 对任意向量 $v$，欧氏投影到 $\{w: \sum_i w_i=1,\ l_i \le w_i \le u_i\}$ 的解可写为

$$
w_i(\tau)=\mathrm{clip}(v_i-\tau,\ l_i,\ u_i).
$$

$\sum_i w_i(\tau)$ 关于 $\tau$ 单调不增，因此可用二分法求满足预算约束的 $\tau$（实现中迭代 100 次）。求解前检查 $\sum_i l_i \le 1 \le \sum_i u_i$。

**步长。** 目标函数的梯度为 $\Sigma w - \lambda\mu$，Lipschitz 常数为 $\Sigma$ 的最大特征值 $L$。实现用幂迭代估计 $L$（最多 200 次），步长取 $1/L$；$\Sigma$ 为零矩阵时步长取 1。

**加速与重启。** 在投影梯度上使用 FISTA 的 Nesterov 加速，并加入两种重启条件：候选点目标值比当前点差（超过 $10^{-12}$）时回退到普通投影梯度步；当 $(y-w^+)^\top(w^+-w)>0$ 时重置动量。收敛判据为相邻两次迭代权重最大变化小于 `tol=1e-9`，结果中返回 `iterations`、`converged` 和投影梯度映射计算的 `kkt_residual`。

C++ 实现与 Python 实现使用相同的投影、幂迭代和 FISTA 循环，通过一个 C ABI 函数导出。这样可以在测试中直接对比两套实现的数值结果。

## 示例运行结果

环境：Apple M4 Pro / macOS 27.3.1 / Python 3.12.8 / numpy 2.5.5 / Apple clang 21（`-O3`）。合成数据为 1000 期 × 8 资产的一因子模型（公共因子漂移 + 特质噪声）。`python examples/demo.py` 的输出摘要：

```text
shrinkage delta (data-driven): 0.0031
bounds: [0.00, 0.35] per asset, risk_aversion=2.0

python: iterations=6 converged=True objective=-0.40988063 return=0.2152 vol=0.2023 sharpe=1.0637 kkt=0.00e+00
native: iterations=6 converged=True objective=-0.40988063 return=0.2152 vol=0.2023 sharpe=1.0637 kkt=0.00e+00
max |w_python - w_native| = 0.00e+00
weights (native): [0.0, 0.0, 0.0, 0.35, 0.0, 0.3, 0.0, 0.35]
median solve latency over 300 calls: python=1.310 ms, native=0.204 ms, speedup=6.41x

walk-forward backtest (lookback=120, rebalance_every=20, cost_bps=10):
total_return=0.8560  annualized_return=0.1937  annualized_volatility=0.1817
sharpe=1.0663  max_drawdown=0.1648  rebalances=44  total_turnover=23.79  total_cost=0.0238
```

结果说明：

- 6.41× 是单机、8 资产、300 次求解的中位数，计时包含参数校验与特征值估计。n=8 的问题 6 次迭代即收敛，结果会随资产数、约束紧度和协方差条件数变化，不代表其他规模下的加速比。
- 除示例外，另用 60 组随机规模（2–19 个资产）和随机风险厌恶系数做对比：Python 与 C++ 权重最大差为 `2.22e-16`，KKT 残差最大为 `9.38e-10`，全部收敛。测试套件中固化的 25 组对比以 `<1e-7` 为阈值。
- 回测是简化模型：日频收益、按换手线性收费，未建模冲击成本、滑点、整手约束、税费与行业约束。合成数据上的 Sharpe 只说明流程可以运行，不能用来推断策略表现。

## 与 OSQP / Clarabel 的对比

```bash
pip install -e ".[bench]"
python -m optengine.solver_benchmark --problems 60 --repeats 3 --out results/qp_solver_benchmark.json
```

同一组随机问题（固定种子 `20261228`，60 组，2–20 个资产，随机风险厌恶系数，箱约束与预算约束）分别交给 Python FISTA、C++ FISTA、OSQP 与 Clarabel 求解。计时为单次「建模/设置 + 求解」的墙钟时间中位数（每组重复 3 次，不做 warm start）；KKT 残差统一用投影梯度映射计算，目标值差以 C++ FISTA 为参考。环境：Apple M4 Pro / Python 3.12.8 / numpy 2.5.5 / OSQP 1.1.3 / Clarabel 0.11.1 / SciPy 1.18.1。

| 求解器 | 中位耗时 | 平均耗时 | P95 耗时 | 最大约束违反 | 最大 KKT 残差 | 最大目标值差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Python FISTA | 1.451 ms | 2.257 ms | 5.345 ms | 1.78e-15 | 4.04e-11 | 5.55e-16 |
| C++ FISTA（native） | 0.325 ms | 0.357 ms | 0.584 ms | 1.11e-15 | 4.04e-11 | 0 |
| OSQP | 0.395 ms | 0.437 ms | 0.618 ms | 2.22e-16 | 3.85e-17 | 4.44e-16 |
| Clarabel | 0.183 ms | 0.194 ms | 0.302 ms | 1.87e-10 | 7.13e-07 | 5.51e-10 |

怎么读这组结果：

- 在这个 2–20 资产的小规模问题上，C++ FISTA 与 OSQP 速度接近（中位数 0.325 vs 0.395 ms），Clarabel 更快（0.183 ms）；四者的目标值差都在 1e-9 以内，说明求解的是同一个 QP。
- OSQP 的 KKT 残差最小（3.85e-17），Clarabel 的 KKT 残差最大（7.13e-7），与各自的停止准则和精度设置有关；FISTA 的 4.04e-11 位于两者之间。不能只看目标值接近就忽略约束/KKT 指标。
- 这里没有 warm start，且问题规模很小、约束结构简单；结果只说明当前实现与成熟求解器在同一量级，不代表大规模或复杂约束下的性能。需要行业暴露、换手等一般线性约束时，OSQP/Clarabel 更合适；当前 FISTA 路径仍只支持预算 + 箱约束。
- 原始逐题结果与元数据见 [`results/qp_solver_benchmark.json`](results/qp_solver_benchmark.json)。

## API

```bash
curl -s localhost:8001/v1/optimize -H 'content-type: application/json' -d '{
  "mu": [0.08, 0.12, 0.16],
  "cov": [[0.04,0.01,0.0],[0.01,0.09,0.02],[0.0,0.02,0.16]],
  "risk_aversion": 2.0, "lower": 0.0, "upper": 0.7, "backend": "auto"
}'
```

返回 `weights, objective, expected_return, volatility, sharpe, risk_aversion, iterations, converged, backend, kkt_residual, message`。

```bash
curl -s localhost:8001/v1/frontier -H 'content-type: application/json' -d '{
  "mu": [0.08, 0.12, 0.16],
  "cov": [[0.04,0.01,0.0],[0.01,0.09,0.02],[0.0,0.02,0.16]],
  "n_points": 5, "upper": 0.7
}'
```

返回随风险厌恶系数（`geomspace(1e-3, 1e2)`）变化的前沿点序列。`lower` / `upper` 可以传标量或与资产数等长的数组。约束不可行返回 400；维度、对称性、非有限值等 schema 校验失败返回 422。

## 代码结构

```text
optengine/
  covariance.py          sample_covariance / shrink_covariance
  optimizer.py           project_box_simplex / solve_python / solve / trace_frontier
  native.py              ctypes 动态库查找与调用
  backtest.py            max_drawdown / run_backtest
  cpp/solver.cpp         C++ 核心（C ABI）
  service/app.py         FastAPI 应用工厂
examples/demo.py         演示脚本
tests/                   23 个测试（投影、KKT、边界、对拍、回测、API）
```

## 已知限制与后续计划

- 只支持预算约束和箱约束，没有行业或因子暴露约束。需要一般线性约束时，可接入 OSQP、Clarabel 等求解器；本仓库已提供同一随机问题上的对比基准。
- 协方差收缩使用对角目标和高斯近似方差，未实现完整的 Ledoit-Wolf 常量相关目标；尚未处理收益厚尾、缺失值和非同步交易。
- 在病态协方差或约束很紧时，`iterations` 可能接近上限并返回 `converged=False`。调用方应检查该字段或调大 `max_iter`；目前没有热启动和 activity-set 精修。
- 回测循环未向量化，n 与 T 较大时应改为批量或在线求解，并使用增量协方差更新。
- 后续计划：行业约束、换手上限，以及基于公开数据的因子协方差模型（OSQP / Clarabel 对比基准已在 v0.2.0 完成）。

## License

[MIT](LICENSE) © 2026 Chenglin Du

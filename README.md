# invest-opt-engine

带约束的均值-方差组合优化工具，包含 Python 参考实现、C++ 核心动态库（通过 ctypes 调用）、OSQP 一般线性约束路径和 FastAPI 服务，并附带收缩协方差估计、风险厌恶系数前沿扫描、行业暴露/换手上限与带交易成本的向量化滚动回测。

> 示例数据为合成的收益序列（固定随机种子），不构成投资建议。仓库不包含真实业务数据。

## 功能与范围

给定资产期望收益 $\mu$、协方差矩阵 $\Sigma$、风险厌恶系数 $\lambda$ 和每个资产的上下限，求解

$$
\min_{w}\quad \tfrac12 w^\top \Sigma w - \lambda \mu^\top w
\qquad\text{s.t.}\quad \sum_i w_i = 1,\quad l_i \le w_i \le u_i
$$

这是一个带箱约束的单纯形二次规划（默认 $l_i=0$，即不允许做空）。

在此之上可独立叠加两类线性约束（各自有开关，互不依赖）：

- **行业暴露上限**：给定暴露矩阵 $S \in \mathbb{R}^{m \times n}$（每行一个行业或因子），要求 $Sw \le c$；`sector_upper` 可传标量或每个行业一个上限。默认不启用。
- **换手上限**：给定上一期权重 $w^{prev}$，要求 $\|w - w^{prev}\|_1 \le \tau$（单边换手，即买入额与卖出额之和；`previous_weights` 缺省为等权）。默认不启用。

带任一一般线性约束时问题交给 OSQP 求解（`backend="osqp"`，或 `backend="auto"` 自动选择）；仅预算 + 箱约束时仍走 FISTA 的 Python / C++ 路径。

| 模块 | 实现 | 位置 |
| --- | --- | --- |
| 协方差估计 | 样本协方差 + 向对角线收缩（数据驱动 delta，截断到 [0,1]） | `optengine/covariance.py` |
| 数值优化（预算 + 箱） | 箱约束 + 单纯形欧氏投影（二分求平移量）、FISTA 与自适应重启 | `optengine/optimizer.py`、`optengine/cpp/solver.cpp` |
| 数值优化（一般线性约束） | OSQP：行业暴露上限 $Sw \le c$ 与 $L_1$ 换手上限（变量增广线性化），返回原生 OSQP KKT 残差 | `optengine/optimizer.py`（`solve_osqp`） |
| 跨语言调用 | C ABI 动态库 + `ctypes` 封装，`backend ∈ {auto, python, native, osqp}` | `optengine/native.py`、`Makefile` |
| HTTP 服务 | FastAPI：`/v1/optimize`、`/v1/frontier`、`/healthz`，支持行业/换手约束字段 | `optengine/service/app.py` |
| 回测 | 滚动窗口估计 → 优化 → 分块向量化持有与漂移 → 定期再平衡，按换手计成本 | `optengine/backtest.py` |
| 基准 | 求解器对比 `solver_benchmark.py`；回测在线 vs 向量化对比 `backtest_benchmark.py` | `optengine/`、`results/` |

实现范围为 Python、C++ 与 FastAPI，未包含 CUDA 或 TensorRT 代码。

## 安装

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make                      # 编译 C++ 核心：optengine/cpp/liboptengine.dylib（macOS）/ .so（Linux）

python examples/demo.py   # 示例：收缩协方差 → 求解 → 前沿 → 回测 → 行业/换手约束对比
pytest                    # 51 个测试；未编译 C++ 时 native 测试自动跳过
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

**行业暴露与换手约束（OSQP）。** 启用任一一般线性约束（或显式 `backend="osqp"`）时，问题写成

$$
\min_{w,t}\quad \tfrac12 w^\top \Sigma w - \lambda \mu^\top w
\quad\text{s.t.}\quad
\textstyle\sum_i w_i = 1,\ l \le w \le u,\ Sw \le c,
\quad t \ge w - w^{prev},\ t \ge 0,\ \textstyle\sum_i t_i \le \tau/2 .
$$

引入 $t \ge 0$ 线性化换手：由于 $\sum_i (w_i - w^{prev}_i) = 0$，有 $\|w - w^{prev}\|_1 = 2\sum_i (w_i - w^{prev}_i)_+$，最优解的 $t$ 取 $\max(w - w^{prev}, 0)$，故该约束与原换手约束等价。每行约束用上下界同时取等号表示（如预算约束、$t \ge w - w^{prev}$），OSQP 设置 `eps_abs=eps_rel=1e-8`、`polishing=True`、默认 `max_iter=20000`（一般约束收敛可能比 FISTA 慢：示例中 8 资产约束问题 125–800 次迭代）。返回的 `kkt_residual` 为 OSQP 原问题的 KKT 残差：驻点残差 $\|P x + q + A^\top y\|_\infty$、约束违反量以及互补项 $|y_i (x_i - l_i)|$ / $|y_i (u_i - x_i)|$（按对偶符号取一侧）的最大值。`status="primal infeasible"` 抛出 `ValueError("infeasible constraints: no portfolio satisfies bounds, sector and turnover limits")`；`"dual infeasible"` 抛出 `ValueError("problem is unbounded below; covariance must be positive semidefinite")`。`backend="native"` 不支持这两类约束（抛错），只有 `auto` / `python` / `osqp` 可用（`python` 此时实际路由到 OSQP，`converged` 以 OSQP 状态 `solved` 判定，`message` 为 `ok` 或 OSQP 状态名）。`trace_frontier` 同样透传这三个约束参数。

## 示例运行结果

环境：Apple M4 Pro / macOS 27.3.1 / Python 3.12.8 / numpy 2.5.5 / Apple clang 21（`-O3`）。合成数据为 1000 期 × 8 资产的一因子模型（公共因子漂移 + 特质噪声）。`python examples/demo.py` 的输出摘要（本机一次运行，毫秒计时会波动）：

```text
shrinkage delta (data-driven): 0.0031
bounds: [0.00, 0.35] per asset, risk_aversion=2.0

python: iterations=6 converged=True objective=-0.40988063 return=0.2152 vol=0.2023 sharpe=1.0637 kkt=0.00e+00
native: iterations=6 converged=True objective=-0.40988063 return=0.2152 vol=0.2023 sharpe=1.0637 kkt=0.00e+00
max |w_python - w_native| = 0.00e+00
median solve latency over 300 calls: python=1.116 ms, native=0.177 ms, speedup=6.31x

walk-forward backtest (lookback=120, rebalance_every=20, cost_bps=10):
total_return=0.855959  annualized_return=0.193736  annualized_volatility=0.181697
sharpe=1.066260  max_drawdown=0.164796  rebalances=44  total_turnover=23.789395  total_cost=0.023789

sector caps: [0.3, 0.3, 0.25, 0.3]; previous weights: equal weight; turnover limit: 0.3
    none: objective=-0.40988063 kkt=5.55e-17 iterations=150 turnover=1.2500 binding sectors=B, D
          weights: [-0.0, -0.0, -0.0, 0.35, -0.0, 0.3, -0.0, 0.35]
          sector exposures: [-0.0, 0.3, -0.0, 0.7]
  sector: objective=-0.38975828 kkt=5.55e-17 iterations=125 turnover=1.0000 binding sectors=B, C, D
          weights: [0.0, -0.0, 0.0, 0.3, 0.15, 0.3, 0.25, -0.0]
          sector exposures: [0.15, 0.3, 0.25, 0.3]
turnover: objective=-0.38502531 kkt=5.55e-17 iterations=800 turnover=0.3000 binding sectors=D
          weights: [0.0, 0.125, 0.1, 0.275, 0.125, 0.125, 0.125, 0.125]
          sector exposures: [0.125, 0.25, 0.225, 0.4]
    both: objective=-0.37632747 kkt=5.95e-10 iterations=175 turnover=0.3000 binding sectors=B, C, D
          weights: [-0.0, 0.125, 0.125, 0.2, 0.15, 0.175, 0.125, 0.1]
          sector exposures: [0.15, 0.3, 0.25, 0.3]
constrained backtest: total_return=0.8572 sharpe=1.0979 total_turnover=12.2871
max sector exposure over rebalances=0.3000 (cap 0.30); max turnover per rebalance=0.3000 (limit 0.30)
```

结果说明：

- 6.31× 是单机、8 资产、300 次求解的中位数，计时包含参数校验与特征值估计。n=8 的问题 6 次迭代即收敛，结果会随资产数、约束紧度和协方差条件数变化，不代表其他规模下的加速比。
- 除示例外，另用 60 组随机规模（2–19 个资产）和随机风险厌恶系数做对比：Python 与 C++ 权重最大差为 `2.22e-16`，KKT 残差最大为 `9.38e-10`，全部收敛。测试套件中固化的 25 组对比以 `<1e-7` 为阈值。
- 第 5 节：不启用约束时行业 D 的暴露为 0.70（超过上限 0.30）；只启用行业上限后 D 降到 0.30，只启用换手上限后换手从 1.25 降到 0.30，两者同时启用时目标值进一步变差（-0.4099 → -0.3763）。四个组合的目标值满足「约束越多、目标越差（越大）」。约束回测中每个再平衡日的目标权重都满足行业上限（最大暴露 0.30）与相对当前 drifted 权重的换手上限（最大 0.30）。
- 回测是简化模型：日频收益、按换手线性收费，未建模冲击成本、滑点、整手约束、税费；合成数据上的 Sharpe 只说明流程可以运行，不能用来推断策略表现。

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
- 这里没有 warm start，且问题规模很小、约束结构简单；结果只说明当前实现与成熟求解器在同一量级，不代表大规模或复杂约束下的性能。需要行业暴露、换手等一般线性约束时走 OSQP 路径（`solve_osqp`，见上）；FISTA 路径仍只支持预算 + 箱约束，`backend="native"` 不支持一般线性约束。
- 原始逐题结果与元数据见 [`results/qp_solver_benchmark.json`](results/qp_solver_benchmark.json)。

## 回测向量化基准

`optengine/backtest.py` 按持有区间分块处理：在一个再平衡周期内用 `np.cumprod(1 + r)` 得到资产累计增长因子 $G_{j,i}$，组合财富路径为 $\sum_i w_i G_{j,i}$，区间收益为相邻财富之比，期末权重为 $w_i G_{m,i}/\sum_k w_k G_{m,k}$。这与逐日 `w ← w(1+r)/Σw(1+r)` 的递推代数等价；任一资产单日收益 $\le -100\%$（$1+r \le 0$）时自动回退到逐日递推。`run_backtest_reference` 保留原逐日 Python 循环，作为回归对拍基准；`run_backtest` 是向量化的「批量」路径。

```bash
python -m optengine.backtest_benchmark --out results/backtest_benchmark.json
```

环境：Apple M4 Pro / macOS 27.3.1 arm64 / Python 3.12.8 / numpy 2.5.5 / 14 逻辑核 / C++ 核心已编译。数据为合成因子模型收益（回测种子 20261229，漂移核算子种子 7）；每项为多次重复的中位数（毫秒），每次回测后都校验两条路径的净值与逐期收益（阈值 `1e-9`）。原始结果与配置见 [`results/backtest_benchmark.json`](results/backtest_benchmark.json)。

漂移核算子（4000 个区块 × 每块 20 天 × 50 资产，重复 5 次）：

| 实现 | 中位耗时 | 加速 | 区间收益最大差 | 期末权重最大差 |
| --- | ---: | ---: | ---: | ---: |
| 逐日循环 | 114.1 ms | — | — | — |
| `compound_block` 向量化 | 18.9 ms | 6.04× | 1.00e-15 | 1.94e-16 |

完整 walk-forward 回测（在线参考 vs 批量向量化）：

| 用例（期数×资产，lookback，rebalance_every，backend） | 在线参考 | 批量向量化 | 加速 | 净值最大绝对差 |
| --- | ---: | ---: | ---: | ---: |
| `small_python`（1260×8，120，20，python） | 50.0 ms | 49.2 ms | 1.02× | 2.66e-14 |
| `wide_python`（1500×40，120，20，python） | 203.0 ms | 198.4 ms | 1.02× | 1.13e-14 |
| `small_native`（2000×8，120，20，native） | 23.2 ms | 20.6 ms | 1.12× | 5.28e-14 |
| `long_native`（4000×20，250，20，native） | 49.2 ms | 45.3 ms | 1.09× | 8.53e-14 |
| `annual_rebalance_native`（6000×40，250，250，native） | 15.3 ms | 8.0 ms | 1.90× | 1.82e-12 |
| `buy_and_hold_native`（8000×40，250，10000，native） | 11.3 ms | 1.6 ms | 7.00× | 1.45e-12 |
| `quarterly_constrained_osqp`（1500×10，120，60，osqp） | 24.8 ms | 23.2 ms | 1.07× | 3.08e-11 |

怎么读这组结果：

- 向量化只消除了 Python 层的日循环，求解器耗时不变：高频再平衡（每 20 期一次）时端到端加速有限（1.02–1.12×，宽表 `wide_python` 只有 1.02×，因为 40 资产 FISTA 求解占了绝大部分时间）；再平衡稀疏或买入持有时收益明显（1.90×–7.00×），单独测漂移/收益核算子为 6.04×。
- 两条路径的净值最大绝对差在 1e-14–3e-11 量级，远低于 1e-9 校验阈值；约束回测差异略大（3.08e-11）是因为换手上限把上一期权重的末位差异经 OSQP 容差放大。数值上可视为同一净值序列。
- 表中数字为当次运行的本机结果，共享机器负载会带来波动；可用上面的命令复现，种子与配置均写入 JSON。

## API

```bash
curl -s localhost:8001/v1/optimize -H 'content-type: application/json' -d '{
  "mu": [0.08, 0.12, 0.16],
  "cov": [[0.04,0.01,0.0],[0.01,0.09,0.02],[0.0,0.02,0.16]],
  "risk_aversion": 2.0, "lower": 0.0, "upper": 0.7, "backend": "auto"
}'
```

返回 `weights, objective, expected_return, volatility, sharpe, risk_aversion, iterations, converged, backend, kkt_residual, message`。带约束示例：

```bash
curl -s localhost:8001/v1/optimize -H 'content-type: application/json' -d '{
  "mu": [0.08, 0.12, 0.16, 0.10],
  "cov": [[0.04,0.01,0.0,0.0],[0.01,0.09,0.02,0.0],[0.0,0.02,0.16,0.01],[0.0,0.0,0.01,0.09]],
  "risk_aversion": 2.0, "lower": 0.0, "upper": 0.45,
  "sector_exposure": [[1,1,0,0],[0,0,1,1]], "sector_upper": [0.55, 0.6],
  "turnover_limit": 0.4, "previous_weights": [0.25,0.25,0.25,0.25],
  "backend": "auto"
}'
```

```bash
curl -s localhost:8001/v1/frontier -H 'content-type: application/json' -d '{
  "mu": [0.08, 0.12, 0.16],
  "cov": [[0.04,0.01,0.0],[0.01,0.09,0.02],[0.0,0.02,0.16]],
  "n_points": 5, "upper": 0.7
}'
```

返回随风险厌恶系数（`geomspace(1e-3, 1e2)`）变化的前沿点序列。`lower` / `upper` 可以传标量或与资产数等长的数组。两个接口都接受可选字段：`sector_exposure`（`n_sectors × n_assets` 的嵌套列表）、`sector_upper`（标量或每个行业一个上限，提供 `sector_exposure` 时必填）、`turnover_limit`（$\ge 0$，对 `previous_weights` 的 $L_1$ 换手）与 `previous_weights`（缺省等权）；`backend` 可为 `auto` / `python` / `native` / `osqp`。约束不可行返回 400；维度、对称性、非有限值、暴露矩阵形状等 schema 校验失败返回 422。

## 代码结构

```text
optengine/
  covariance.py          sample_covariance / shrink_covariance
  optimizer.py           project_box_simplex / solve_python / solve_osqp / solve / trace_frontier
  native.py              ctypes 动态库查找与调用
  backtest.py            max_drawdown / compound_block / run_backtest / run_backtest_reference
  solver_benchmark.py    Python/C++ FISTA vs OSQP/Clarabel 基准
  backtest_benchmark.py  逐日在线 vs 分块向量化回测基准
  cpp/solver.cpp         C++ 核心（C ABI，仅预算 + 箱约束）
  service/app.py         FastAPI 应用工厂
examples/demo.py         演示脚本（含约束对比）
results/                 基准原始 JSON
tests/                   51 个测试（投影、KKT、约束、对拍、回测、基准、API）
```

## 已知限制与后续计划

- 一般线性约束（行业暴露上限、$L_1$ 换手上限）只走 OSQP 路径：C++ FISTA 核心仍只支持预算 + 箱约束，`backend="native"` 遇到这类约束会报错；也没有为一般约束实现投影类一阶算法。约束支持的是行业/因子上限与总换手上限，不支持行业下限、单资产换手上限或多期交易成本优化。
- OSQP 是迭代法，在约束很紧或病态协方差下可能达到 `max_iter`（默认 20000）并返回 `converged=False`，调用方应检查该字段；不可行问题抛 `ValueError`，而不是返回近似解。
- 协方差收缩使用对角目标和高斯近似方差，未实现完整的 Ledoit-Wolf 常量相关目标；尚未处理收益厚尾、缺失值和非同步交易。
- 回测的持有区间已向量化（`run_backtest`），但每个再平衡日仍重新估计协方差并从头求解（无 warm start、无增量协方差更新）；因此高再平衡频率下求解器是瓶颈，端到端加速有限（见回测向量化基准）。`backend="native"` 的回测不支持行业/换手约束。
- 后续计划：支持行业下限与因子暴露区间、为 OSQP 增加 warm start、基于公开数据的因子协方差模型。

## License

[MIT](LICENSE) © 2026 Chenglin Du

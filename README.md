# invest-opt-engine

**带约束的均值-方差组合优化引擎**：同一条数值优化链路用三种形态交付 —— Python 参考实现 → C++ 核心动态库（ctypes）→ FastAPI 服务，并附带收缩协方差估计、风险厌恶系数扫描前沿与带交易成本的滚动回测。

> 个人开源工程练习，演示数据全部为合成收益序列（固定随机种子），**不构成任何投资建议**；不包含任何公司代码或真实业务数据。本项目没有 CUDA/TensorRT 代码——它只把「数学建模 → Python 原型 → C++ 核心库 → 动态库/SDK → FastAPI 服务」这条工程链路公开可复现。

## 它解决什么问题

给定资产期望收益 $\mu$、协方差矩阵 $\Sigma$、风险厌恶系数 $\lambda$ 以及每个资产的上下限，求解

$$
\min_{w}\quad \tfrac12 w^\top \Sigma w - \lambda \mu^\top w
\qquad\text{s.t.}\quad \sum_i w_i = 1,\quad l_i \le w_i \le u_i
$$

这是一个带箱约束的单纯形 QP（默认 $l_i=0$ 即禁止做空）。项目把四个环节拆开、每一步可验证：

| 环节 | 实现 | 在哪里 |
| --- | --- | --- |
| 协方差估计 | 样本协方差 + 向对角线收缩（数据驱动 delta，Ledoit-Wolf 风格，截断到 [0,1]） | `optengine/covariance.py` |
| 数值优化 | 精确的箱约束+单纯形欧氏投影（二分求平移量）+ 加速投影梯度 FISTA + 自适应重启 | `optengine/optimizer.py`（Python）、`optengine/cpp/solver.cpp`（C++） |
| 跨语言交付 | C ABI 动态库 + `ctypes` 封装，`backend ∈ {auto, python, native}`，未编译时自动回退 Python | `optengine/native.py`、`Makefile` |
| 服务化 | FastAPI：`/v1/optimize`、`/v1/frontier`、`/healthz`，Pydantic 校验维度/对称/有限值 | `optengine/service/app.py` |
| 回测 | 滚动窗口估计 → 优化 → 持有 → 定期再平衡，权重随收益漂移，按换手计成本 | `optengine/backtest.py` |

## 快速开始

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make                      # 编译 C++ 核心：optengine/cpp/liboptengine.dylib (macOS) / .so (Linux)

python examples/demo.py   # 端到端演示：收缩协方差 → 求解 → 前沿 → 回测
pytest                    # 23 passed（native 测试在未编译时自动 skip）

uvicorn optengine.service.app:app --port 8001
```

C++ 核心的编译方式（`Makefile` 自动选择后缀）：

```bash
# macOS
c++ -O3 -std=c++17 -Wall -Wextra -pedantic -shared -fPIC optengine/cpp/solver.cpp -o optengine/cpp/liboptengine.dylib
# Linux
g++ -O3 -std=c++17 -Wall -Wextra -pedantic -shared -fPIC optengine/cpp/solver.cpp -o optengine/cpp/liboptengine.so
```

`OPTENGINE_LIB=/abs/path/liboptengine.so` 可以指定非默认位置的动态库；找不到动态库时 `backend="auto"` 静默回退到 Python，`backend="native"` 则显式报错。

## 算法要点（面试可以展开讲的三个点）

**1. 投影是精确的，不是启发式裁剪。** 对偶推导后 $w(\tau)=\mathrm{clip}(v-\tau,l,u)$，且 $\sum_i w_i(\tau)$ 关于 $\tau$ 单调不增，因此二分 100 次即可求到满足预算约束的欧氏投影；先检查 $\sum l_i \le 1 \le \sum u_i$ 的可行性。

**2. 步长不靠手调。** 以幂迭代估计 $\Sigma$ 的最大特征值 $L$，取步长 $1/L$ 保证光滑梯度下降条件；梯度法只对光滑项 $\tfrac12w^\top\Sigma w-\lambda\mu^\top w$ 求导，约束全部交给精确投影。

**3. 加速 + 自适应重启。** FISTA 动量在目标函数上升时回退到普通投影梯度步；当动量方向与进展方向相反（$(y-w^+)^\top(w^+-w)>0$）时重置动量。`kkt_residual` 用投影梯度映射计算，测试中用它而不是「目标值差不多」来证明收敛。C++ 实现与 Python 逐行同构，因此可以做数值独立性对拍。

## 真实运行结果

环境：Apple M4 Pro / macOS 27.3.1 / Python 3.12.8 / numpy 2.5.5 / Apple clang 21（`-O3`）。合成数据：1000 期 × 8 资产的一因子模型（公共因子漂移 + 特质噪声）。运行 `python examples/demo.py` 的本机输出摘要：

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

边界与诚实说明：

- 这里的 **6.41× 是单机、8 资产、300 次求解的中位数**（计时包含参数校验与特征值估计），不是普适加速比；n=8 问题 6 次迭代就收敛，结果对问题规模、约束是否紧、协方差条件数敏感。要复现请在本机运行示例。
- 除示例外，我另外用 60 组随机规模（2–19 个资产）和随机风险厌恶做对拍：Python 与 C++ 权重最大差 `2.22e-16`，KKT 残差最大 `9.38e-10`，全部收敛。测试套件中固化的 25 组对拍以 `<1e-7` 为阈值。
- 回测是**研究用简化模型**：日频收益、按换手线性收费，未建模冲击成本、滑点、整手约束、税费与集中度行业约束。合成数据上的 1.07 夏普只说明流程跑通，**不说明策略有效**。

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

返回随风险厌恶系数（`geomspace(1e-3, 1e2)`）变化的前沿点序列。`lower` / `upper` 既可传标量，也可传与资产数等长的数组。约束不可行返回 400；维度、对称性、非有限值等 schema 校验失败返回 422。

## 代码结构

```text
optengine/
  covariance.py          sample_covariance / shrink_covariance
  optimizer.py           project_box_simplex / solve_python / solve / trace_frontier
  native.py              ctypes 动态库查找与调用
  backtest.py            max_drawdown / run_backtest
  cpp/solver.cpp         与 Python 同构的 C++ 核心（C ABI）
  service/app.py         FastAPI 应用工厂
examples/demo.py         可复现演示脚本
tests/                   23 个测试（投影、KKT、边界、对拍、回测、API）
```

## 已知局限 / 下一步

- 目前只支持预算约束 + 箱约束，没有行业/因子暴露约束；需要时可在同一投影-梯度框架里换投影算子，或接 OSQP/Clarabel 等成熟锥规划求解器。
- 协方差收缩用的是对角目标与高斯近似方差，不是完整的 Ledoit-Wolf 常量相关目标；对收益厚尾、缺失值、非同步交易尚未处理。
- `iterations` 较大时（病态协方差、约束很紧）可能报 `converged=False`，调用方应检查该字段或调大 `max_iter`；当前没有热启动和 activity-set 精修。
- 回测未向量化，n 与 T 都很大时应改为批量/在线求解与增量协方差更新。
- 下一步：OSQP 对比基准、行业约束、换手率上限约束、真实量价数据的因子协方差模型（仅用公开数据）。

## License

[MIT](LICENSE) © 2026 Chenglin Du

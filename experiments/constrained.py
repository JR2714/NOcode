"""实验 E：用 SLSQP 求解题目（1.3），在求解结束后独立验证结果。"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.functions import make_rosenbrock

PROBLEM = make_rosenbrock(2)
BOUNDS = ((0., 1.), (-0.5, 2.))
# 消元后在 [1/3, sqrt(3)-1] 上严格凸。参考解来自报告推导，不参与搜索。
X_REF = np.array([0.4149443154885244, 0.1701113690229512])
F_REF = PROBLEM.fun(X_REF)
STARTS = [
    (0.4, 0.2),                         # 可行线段的相对内部
    (1/3, 1/3),                         # 左端点：线性不等式活跃
    (np.sqrt(3)-1, 3-2*np.sqrt(3)),     # 右端点：第三个不等式活跃
    (0., 0.),                           # 仅违反等式
    (1., 1.),                           # 无约束最优点，违反多个约束
]


def equality(x):
    return 2*x[0] + x[1] - 1


def equality_jac(x):
    return np.array([2., 1.])


def inequality(x):
    # SciPy 的 ineq 要求非负，故返回原题三个不等式的松弛量。
    u, v = x
    return np.array([1-u-2*v, 1-u**2-v, 1-u**2+v])


def inequality_jac(x):
    return np.array([[-1., -2.], [-2*x[0], -1.], [-2*x[0], 1.]])


def feasibility(x):
    """返回最大违反量、最小不等式松弛量和最小边界松弛量。"""
    slack = inequality(x).min()
    bound = min(min(value-lo, hi-value) for value, (lo, hi) in zip(x, BOUNDS))
    return max(abs(equality(x)), -slack, -bound), slack, bound


def evaluate(x):
    violation, slack, bound = feasibility(x)
    # 仅在所有不等式与边界均明显不活跃时，将其乘子置零。
    # 若终点靠近边界，不把仅含等式的投影误报为完整 KKT 驻点残差。
    multiplier = stationarity = np.nan
    if min(slack, bound) > 1e-8:
        g, a = PROBLEM.grad(x), equality_jac(x)
        # L = f + lambda*h；使 ||g + lambda*a|| 最小的等式乘子。
        multiplier = -(a @ g) / (a @ a)
        stationarity = np.linalg.norm(g + multiplier*a)
    return dict(x_error=np.linalg.norm(x-X_REF), f_error=abs(PROBLEM.fun(x)-F_REF),
                violation=violation, min_slack=slack, min_bound_slack=bound,
                multiplier=multiplier, stationarity=stationarity)


def solve(key, start):
    """保留初始点及所有回调，包括重复点、不可行点；最终解以 result.x 为准。"""
    points = [np.array(start, dtype=float)]

    def callback(xk):
        points.append(xk.copy())

    result = minimize(
        PROBLEM.fun, start, method="SLSQP", jac=PROBLEM.grad, bounds=BOUNDS,
        constraints=[
            {"type": "eq", "fun": equality, "jac": equality_jac},
            {"type": "ineq", "fun": inequality, "jac": inequality_jac},
        ],
        callback=callback, options={"ftol": 1e-12, "maxiter": 100},
    )
    # 事后补算轨迹指标，不计入 SciPy 的 nfev、njev。
    history = [dict(run=key, record=i, source="initial" if i == 0 else "callback",
                    x0=x[0], x1=x[1], fun=PROBLEM.fun(x), violation=feasibility(x)[0])
               for i, x in enumerate(points)]
    x = result.x
    row = dict(run=key, start0=start[0], start1=start[1], x0=x[0], x1=x[1],
               fun=result.fun, nit=result.nit, nfev=result.nfev, njev=result.njev,
               success=result.success, status=result.status, message=result.message,
               **evaluate(x))
    return row, history


def run(folder: Path):
    """五组实验共享相同设置，写入新目录，避免覆盖已归档的数据。"""
    folder.mkdir(parents=True)
    results, history = [], []
    for i, start in enumerate(STARTS, 1):
        row, records = solve(f"E-{i:02d}", start)
        results.append(row)
        history.extend(records)
        print(row["run"], row["message"], row["fun"])
    pd.DataFrame(results).to_csv(folder / "results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(history).to_csv(folder / "history.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    run(Path("results/data/constrained"))

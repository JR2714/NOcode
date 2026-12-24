"""10 维无约束实验 A～D。项目根目录执行 python -m experiments.unconstrained。"""

import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scipy

from src.functions import make_rastrigin, make_rosenbrock
from src.metrics import evaluate_final, evaluate_history, first_hit_nfev, state_at_budget
from src.scipy_solvers import scipy_solve
from src.steepest_descent import SteepestDescentConfig, steepest_descent

SEED = 2026
LIMIT = 500_000
BUDGETS = (100, 1000, 10_000, 50_000, 100_000, 150_000, 200_000, LIMIT)


def initial_points():
    """每个函数第 0 行是 A～C 的典型点，其余 10 行用于 D 的配对比较。"""
    rng = np.random.default_rng(SEED)
    local = rng.uniform(-0.2, 0.2, 10)  # 首先生成，保持与预实验相同的非对称点。
    return {
        "Rosenbrock": np.vstack(([-1.2, 1.] * 5, rng.uniform(-2, 2, (10, 10)))),
        "Rastrigin": np.vstack((local, rng.uniform(-5.12, 5.12, (10, 10)))),
    }


def configurations(name):
    """按 01～12 排列；同一典型点的多项研究共用一次求解。"""
    steps = ((0.0001, 0.0005, 0.001, 0.002) if name == "Rosenbrock"
             else (0.0005, 0.0025, 0.0045, 0.006))
    # 定值步长按曲率尺度选取，每组的第二个步长作为 A2 的比较基准。
    # A1、A2 固定解析梯度比较步长，B 固定历史初始化回溯比较梯度。
    # 每项依次为研究组、算法、最速下降法参数。C 统一适用的 Wolfe 条件。
    fixed = [("A1 A2" if i == 2 else "A1", "SD", dict(step_method="fixed", fixed_alpha=a))
             for i, a in enumerate(steps, 1)]
    return fixed + [
        ("A2", "SD", dict(step_method="armijo", warm_start=False)),
        ("A2 B", "SD", dict(step_method="armijo", warm_start=True)),
        ("A2 C", "SD", dict(step_method="wolfe")),
        ("B", "SD", dict(step_method="armijo", warm_start=True, gradient="forward")),
        ("B", "SD", dict(step_method="armijo", warm_start=True, gradient="central")),
        ("C", "BFGS", {}), ("C", "Nelder-Mead", {}), ("C", "trust-exact", {}),
    ]


def save_history(path, history, errors):
    """每组一个压缩文件。数组按正式状态对齐，不把整批轨迹拼成大表。"""
    columns = {key: np.array([getattr(row, key) for row in history], dtype=float)
               for key in ("fx", "grad_norm", "alpha", "initial_alpha", "n_backtracks")}
    for key in vars(history[0].counts):
        columns[key] = np.array([getattr(row.counts, key) for row in history])
    for key in ("x_error", "f_error", "true_grad_norm"):
        columns[key] = np.array([getattr(row, key) for row in errors])
    np.savez_compressed(path, x=np.stack([row.x for row in history]), **columns)


def run_case(folder, problem, x0, point, number, case, limit, timings, checkpoints):
    groups, method, options = case
    key = f"{problem.name}-{number:02d}-p{point:02d}"

    def solve(record):
        common = dict(max_iter=limit, max_nfev=limit, record_history=record)
        if method == "SD":
            return steepest_descent(problem, x0, SteepestDescentConfig(**options, **common))
        return scipy_solve(problem, x0, method, **common)

    result = solve(True)
    # 典型点预热一次、测五次；随机点只测一次。外部复核与文件操作不计时。
    times = []
    for repeat in (range(6) if point == 0 else [1]):
        start = perf_counter()
        timed = solve(False)
        seconds = perf_counter() - start
        if (timed.status != result.status or timed.counts != result.counts
                or timed.nit != result.nit or timed.fun != result.fun
                or not np.array_equal(timed.x, result.x) or not np.array_equal(timed.jac, result.jac)):
            raise RuntimeError(f"{key} 计时与详细记录模式终局不一致")
        if repeat:
            times.append(seconds)
            timings.append(dict(run=key, repeat=repeat, seconds=seconds))

    errors = evaluate_history(problem, result)
    if result.history:
        save_history(folder / f"{key}.npz", result.history, errors)
    # 固定预算不插值、不挑历史最优。终止成本可能包含未完成的试探。
    for budget in sorted({b for b in BUDGETS if b < limit} | {limit}):
        row = state_at_budget(result, budget)
        if row is not None:
            checkpoints.append(dict(run=key, budget=budget, state=row.iteration,
                                    stopped=result.counts.nfev <= budget,
                                    **errors[row.iteration]._asdict()))

    info = result.scipy_info or {}
    q1, median, q3 = np.percentile(times, [25, 50, 75])
    return dict(run=key, problem=problem.name, point=point, config=number,
                groups=groups if point == 0 else "D", method=method,
                gradient=options.get("gradient", "analytic") if method != "Nelder-Mead" else None,
                step_method=options.get("step_method"), fixed_alpha=options.get("fixed_alpha"),
                warm_start=options.get("warm_start"),
                status=result.status, message=result.message, nit=result.nit, fun=result.fun,
                **vars(result.counts), **evaluate_final(problem, result),
                **{f"scipy_{k}": v for k, v in info.items()},
                **{f"hit_{e:g}": first_hit_nfev(errors, e) for e in (1e-2, 1e-4, 1e-6, 1e-8)},
                seconds=median, seconds_iqr=q3-q1 if point == 0 else None)


def run(folder: Path, limit=LIMIT):
    """新建输出目录，不覆盖旧数据。limit 仅供测试缩小预算，正式入口固定为 LIMIT。"""
    folder.mkdir(parents=True)
    points = initial_points()
    np.savez(folder / "points.npz", **points)
    env = dict(seed=SEED, dimension=10, max_iter=limit, max_nfev=limit,
               cpu=platform.processor(), system=platform.platform(), python=platform.python_version(),
               numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__,
               gtol=1e-6, h=1e-5, rho=0.25, c1=1e-4, c2=0.9, xatol=1e-8, fatol=1e-8)
    (folder / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    results, timings, checkpoints = [], [], []
    for problem in (make_rosenbrock(10), make_rastrigin(10)):
        cases = configurations(problem.name)
        for point, x0 in enumerate(points[problem.name]):
            for number, case in enumerate(cases, 1):
                if point and "C" not in case[0].split():
                    continue  # 随机点只比较典型点 C 组的四种算法。
                row = run_case(folder, problem, x0, point, number, case, limit, timings, checkpoints)
                results.append(row)
                print(row["run"], row["status"], row["nfev"], flush=True)

    # D 组以全部尝试为分母，不删除未收敛的样本。成本分布按初始点统计。
    data = pd.DataFrame(results)
    grouped = data[data.groups == "D"].groupby(["problem", "method"])
    summary = grouped.agg(attempts=("run", "size"), converged=("solver_success", "sum"),
                          stationary=("stationary_success", "sum"), x_hits=("x_success", "sum"),
                          f_hits=("f_success", "sum"), median_x_error=("x_error", "median"),
                          median_nfev=("nfev", "median"), median_seconds=("seconds", "median"))
    for col in ("nfev", "seconds", "x_error"):
        summary[f"{col}_iqr"] = grouped[col].quantile(.75) - grouped[col].quantile(.25)
    summary.to_csv(folder / "random_summary.csv", encoding="utf-8-sig")
    for name, rows in [("results", results), ("timings", timings), ("budgets", checkpoints)]:
        pd.DataFrame(rows).to_csv(folder / f"{name}.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    run(Path("results/data/unconstrained"))

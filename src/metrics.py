"""无约束优化的事后评价：直接用解析导数复核，不经过求解器的计数器。"""

from numbers import Integral, Real
from typing import NamedTuple

import numpy as np

from .functions import FloatArray, TestProblem
from .evaluation import IterationRecord, OptimizationResult


class HistoryMetrics(NamedTuple):
    """与正式轨迹逐行对应，不再复制设计变量。"""

    nfev: int
    x_error: float
    f_error: float
    true_grad_norm: float


def _errors(problem: TestProblem, x: FloatArray, fx: float) -> tuple[float, float, float]:
    if x.shape != problem.x_opt.shape:
        raise ValueError("求解结果与参考解维数不一致")
    return (float(np.linalg.norm(x - problem.x_opt)), float(abs(fx - problem.f_opt)),
            float(np.linalg.norm(problem.grad(x))))


def evaluate_final(problem: TestProblem, result: OptimizationResult) -> dict:
    """返回可直接汇入实验表的指标；无有效点时保留缺失值，不误判为零误差。"""
    x, fx = result.x, result.fun
    ex = ef = eg = minimum = None
    if x is not None and fx is not None and np.isfinite(x).all() and np.isfinite(fx):
        ex, ef, eg = _errors(problem, x, fx)
        # 最小特征值只诊断局部曲率，分解失败不影响其他指标。
        try:
            hessian = problem.hess(x)
            if np.isfinite(hessian).all():
                minimum = float(np.linalg.eigvalsh(hessian)[0])
        except np.linalg.LinAlgError:
            pass

    return {
        "x_error": ex, "f_error": ef, "true_grad_norm": eg,
        "solver_success": result.success,
        "stationary_success": eg is not None and eg <= 1e-6,
        "x_success": ex is not None and ex <= 1e-6,
        "f_success": ef is not None and ef <= 1e-6,
        "min_hessian_eigenvalue": minimum,
    }


def _history(result: OptimizationResult) -> list[IterationRecord]:
    # 计时模式缺少观测数据，不能误报为从未达标。
    if not result.history and result.x is not None:
        raise ValueError("缺少迭代历史，请用 record_history=True 运行")
    return result.history


def evaluate_history(problem: TestProblem, result: OptimizationResult) -> list[HistoryMetrics]:
    """按正式状态顺序计算误差，保留重复点与各自的累计成本。"""
    return [HistoryMetrics(row.counts.nfev, *_errors(problem, row.x, row.fx))
            for row in _history(result)]


def first_hit_nfev(history: list[HistoryMetrics], epsilon: float) -> int | None:
    """首次达到指定解距离时的实际成本；未达到返回 None，不用总成本替代。"""
    if (isinstance(epsilon, bool) or not isinstance(epsilon, Real)
            or not np.isfinite(epsilon) or epsilon < 0):
        raise ValueError("epsilon 必须是有限非负数")
    return next((row.nfev for row in history if row.x_error <= epsilon), None)


def state_at_budget(result: OptimizationResult, budget: int) -> IterationRecord | None:
    """返回预算内最后正式状态，不在两次记录之间插值，也不挑选历史最佳点。"""
    if isinstance(budget, bool) or not isinstance(budget, Integral) or budget < 0:
        raise ValueError("budget 必须是非负整数")
    return next((row for row in reversed(_history(result)) if row.counts.nfev <= budget), None)

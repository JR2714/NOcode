"""自编最速下降法：仅使用求解所需的函数和导数，不依赖已知最优解。"""

from dataclasses import dataclass
from numbers import Integral, Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import line_search

from .evaluation import EvaluationBudgetExceeded, Evaluator, IterationRecord, OptimizationResult
from .functions import FloatArray, TestProblem, _as_vector


@dataclass(frozen=True)
class SteepestDescentConfig:
    """单次实验的配置。迭代与求值上限暂用预实验值，正式实验可显式覆盖。"""

    gradient: Literal["analytic", "forward", "central"] = "analytic"
    step_method: Literal["fixed", "armijo", "wolfe"] = "armijo"
    fixed_alpha: float | None = None
    warm_start: bool = True
    gtol: float = 1e-6
    max_iter: int = 50000
    max_nfev: int = 100000
    record_history: bool = True

    def __post_init__(self) -> None:
        """求解前检查策略和预算，避免错误配置被初始点收敛掩盖。"""
        if self.gradient not in ("analytic", "forward", "central"):
            raise ValueError("未知梯度策略")
        if self.step_method not in ("fixed", "armijo", "wolfe"):
            raise ValueError("未知步长策略")
        for name in ("max_iter", "max_nfev"):
            value = getattr(self, name)
            if not isinstance(value, Integral) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} 必须是非负整数")
        if not isinstance(self.warm_start, bool) or not isinstance(self.record_history, bool):
            raise ValueError("warm_start 和 record_history 必须是布尔值")
        if (not isinstance(self.gtol, Real) or isinstance(self.gtol, bool)
                or not np.isfinite(self.gtol) or self.gtol < 0):
            raise ValueError("gtol 必须是有限非负数")
        if self.step_method == "fixed":
            alpha = self.fixed_alpha
            if (not isinstance(alpha, Real) or isinstance(alpha, bool)
                    or not np.isfinite(alpha) or alpha <= 0):
                raise ValueError("定值步长 fixed_alpha 必须是有限正数")


@dataclass
class LineSearchResult:
    """成功时保存接受点，失败时用 message 说明原因，不返回未接受的点。"""

    alpha: float | None = None
    x_new: FloatArray | None = None
    f_new: float | None = None
    g_new: FloatArray | None = None
    initial_alpha: float | None = None
    n_backtracks: int | None = None
    message: str = ""


def armijo_backtracking(
    evaluator: Evaluator,
    x: FloatArray,
    fx: float,
    grad: FloatArray,
    *,
    previous_alpha: float | None = None,
    rho: float = 0.25,
    c1: float = 1e-4,
    max_backtracks: int = 50,
) -> LineSearchResult:
    """复用当前点的 fx 和 grad，返回首个满足充分下降条件的有限试探点。

    previous_alpha 为上次接受步长；首次搜索及标准对照每轮均传 None。
    max_backtracks 限制缩减次数，不包含最开始的一次试探。
    """
    if not 0 < rho < 1 or not 0 < c1 < 1:
        raise ValueError("rho 和 c1 必须在 (0, 1) 内")
    if not isinstance(max_backtracks, Integral) or isinstance(max_backtracks, bool) or max_backtracks < 0:
        raise ValueError("max_backtracks 必须是非负整数")
    if previous_alpha is not None and (not np.isfinite(previous_alpha) or previous_alpha <= 0):
        raise ValueError("历史步长必须是有限正数")

    g2 = grad @ grad
    if not np.isfinite(g2) or g2 <= 0 or not np.isfinite(fx):
        return LineSearchResult(message="梯度平方范数无效或函数值非有限")

    # 先尝试放大一级；若超过上限则从 1 开始。每次缩步都以同一个 x 为基点。
    initial = 1.0 if previous_alpha is None else min(1.0, previous_alpha / rho)
    alpha = initial
    for m in range(max_backtracks + 1):
        trial = x - alpha * grad
        value = evaluator.fun(trial, "line_search")
        # 不能接受 -Inf；可恢复的非有限试探同样计费，之后继续回溯。
        if (np.isfinite(value) and np.isfinite(trial).all()
                and value <= fx - c1 * alpha * g2):
            return LineSearchResult(alpha, trial, value, initial_alpha=initial, n_backtracks=m)
        if m == max_backtracks or alpha * rho == 0:
            break
        alpha *= rho

    return LineSearchResult(initial_alpha=initial, n_backtracks=m,
                            message="Armijo 未找到满足充分下降条件的正步长")


def strong_wolfe(
    evaluator: Evaluator,
    x: FloatArray,
    fx: float,
    grad: FloatArray,
    gradient: str,
    *,
    c1: float = 1e-4,
    c2: float = 0.9,
    maxiter: int = 10,
) -> LineSearchResult:
    """用 SciPy 搜索强 Wolfe 步长。梯度方法与外层迭代一致。

    fx、grad 均来自当前点；成功时一并返回新梯度，避免下一轮重复计算。
    SciPy 的迭代上限不是函数预算，预算异常由 Evaluator 直接传给求解器。
    """
    if not 0 < c1 < c2 < 1:
        raise ValueError("强 Wolfe 参数必须满足 0 < c1 < c2 < 1")
    if not isinstance(maxiter, Integral) or isinstance(maxiter, bool) or maxiter < 1:
        raise ValueError("maxiter 必须是正整数")
    g2 = grad @ grad
    if not np.isfinite(g2) or g2 <= 0 or not np.isfinite(fx):
        return LineSearchResult(message="梯度平方范数无效或函数值非有限")

    # 缓存仅在本次搜索内有效。SciPy 可能先求试探值，再请求同一点的前向差分。
    last_x = None
    last_fx = None

    def trial_fun(point: FloatArray) -> float:
        nonlocal last_x, last_fx
        value = evaluator.fun(point, "line_search")
        last_x, last_fx = point.copy(), value
        return value

    def trial_grad(point: FloatArray) -> FloatArray:
        # 近似匹配会把相邻差分点误认为同一点，因此必须逐分量严格相等。
        fx_trial = last_fx if gradient == "forward" and np.array_equal(point, last_x) else None
        return evaluator.grad(point, gradient, fx=fx_trial)

    # 只使用求值器的实际计数，不再累加 SciPy 的 fc、gc。
    alpha, _, _, f_new, _, g_new = line_search(
        trial_fun, trial_grad, x, -grad, gfk=grad, old_fval=fx,
        c1=c1, c2=c2, maxiter=maxiter,
    )
    # SciPy 达到迭代上限时可能仍给出 alpha，却没有确认新梯度。不能只看步长。
    if alpha is None or not np.isfinite(alpha) or alpha <= 0 or f_new is None or g_new is None:
        return LineSearchResult(message="强 Wolfe 搜索未收敛")

    x_new = x - alpha * grad
    # 代入负梯度方向，分别复核充分下降和强曲率条件。
    if not (np.isfinite(x_new).all() and np.isfinite(f_new) and np.isfinite(g_new).all()
            and f_new <= fx - c1 * alpha * g2
            and abs(g_new @ grad) <= c2 * g2):
        return LineSearchResult(message="试探结果非有限或未满足强 Wolfe 条件")
    return LineSearchResult(alpha, x_new, f_new, g_new)


def steepest_descent(
    problem: TestProblem,
    x0: ArrayLike,
    config: SteepestDescentConfig = SteepestDescentConfig(),
) -> OptimizationResult:
    """从 x0 出发，沿未归一化的负梯度方向迭代。

    config 决定梯度、步长、停止规则与记录模式。返回的 jac 为内部梯度，
    success 只表示它满足阈值。真实误差和计时由外部实验程序独立评价。
    """
    candidate = _as_vector(x0).copy()
    if candidate.size != problem.n:
        raise ValueError("初始点维数与测试问题不一致")
    evaluator = Evaluator(problem, max_nfev=config.max_nfev)

    history: list[IterationRecord] = []
    x = fx = grad = None  # 三者始终指向同一完整状态，不提前写入候选点。
    nit = small_steps = 0

    def finish(status: str, message: str) -> OptimizationResult:
        # 终局计数包括失败试探和中断前的差分，不回退到上一条轨迹的快照。
        return OptimizationResult(x, fx, grad, nit, evaluator.snapshot(), status, message, history)

    if not np.isfinite(candidate).all():
        return finish("NONFINITE", "初始点含非有限坐标")

    try:
        # 定值步长无需函数值做决策，但前向差分仍需它作为基准值。
        monitor_only = config.step_method == "fixed" and config.gradient != "forward"
        value = evaluator.fun(candidate, "monitor" if monitor_only else "ordinary")
        step = LineSearchResult(x_new=candidate, f_new=value)  # 初始点没有步长。

        while True:
            # 初始点与后续点共用同一套完整性检查。先获得梯度，再提交状态。
            candidate, value = step.x_new, step.f_new
            if not np.isfinite(value):
                return finish("NONFINITE", "目标函数值非有限")
            if step.g_new is not None:
                gradient = step.g_new
            else:
                gradient = evaluator.grad(candidate, config.gradient, fx=value)
            norm = float(np.linalg.norm(gradient))
            if not np.isfinite(norm):
                return finish("NONFINITE", "梯度范数非有限")

            unchanged = False
            if x is not None:
                unchanged = np.array_equal(candidate, x)
                tiny = np.linalg.norm(candidate - x) <= 1e-14 * max(1.0, np.linalg.norm(x))
                small_steps = small_steps + 1 if tiny else 0
                nit += 1
            x, fx, grad = candidate, value, gradient
            if config.record_history:
                history.append(IterationRecord(
                    iteration=nit, x=x.copy(), fx=fx, grad_norm=norm, alpha=step.alpha,
                    initial_alpha=step.initial_alpha, n_backtracks=step.n_backtracks,
                    counts=evaluator.snapshot(),
                ))

            # 恰好在最后一步达标仍算收敛；微小位移本身不代表一阶最优。
            if norm <= config.gtol:
                return finish("CONVERGED", "内部梯度二范数已达标")
            if unchanged or small_steps >= 5:
                return finish("STAGNATION", "变量不再变化或连续五步位移过小")
            if nit >= config.max_iter:
                return finish("MAX_ITER", "达到最大迭代次数")

            # 三种策略均沿负梯度更新；定值步长不要求函数值下降。
            if config.step_method == "fixed":
                alpha = config.fixed_alpha
                candidate = x - alpha * grad
                # 沿用定值步长的观测计数；前向差分可直接复用该值。
                value = evaluator.fun(candidate, "monitor")
                if not np.isfinite(candidate).all() or not np.isfinite(value):
                    return finish("NONFINITE", "定值步长产生非有限结果")
                step = LineSearchResult(alpha, candidate, value, initial_alpha=alpha)
            elif config.step_method == "armijo":
                previous = step.alpha if config.warm_start else None
                step = armijo_backtracking(evaluator, x, fx, grad, previous_alpha=previous)
            else:
                step = strong_wolfe(evaluator, x, fx, grad, config.gradient)

            if step.message:
                return finish("LINE_SEARCH_FAILED", step.message)

    except EvaluationBudgetExceeded as exc:
        return finish("MAX_NFEV", str(exc))
    except (OverflowError, FloatingPointError) as exc:
        return finish("NONFINITE", f"数值运算异常：{exc}")

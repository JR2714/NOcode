"""SciPy 无约束对比算法：只观察正式状态，不用已知最优解干预求解。"""

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import OptimizeResult, minimize

from .evaluation import EvaluationBudgetExceeded, Evaluator, IterationRecord, OptimizationResult
from .functions import FloatArray, TestProblem, _as_vector


def _status(method: str, raw: OptimizeResult) -> str:
    """状态码因方法而异，例如 2 对单纯形表示迭代上限，对 BFGS 表示精度损失。"""
    if raw.success:
        return "CONVERGED"
    if method == "Nelder-Mead":
        return {1: "MAX_NFEV", 2: "MAX_ITER"}.get(raw.status, "SOLVER_FAILED")
    if method == "BFGS" and raw.status == 3:
        return "NONFINITE"
    return "MAX_ITER" if raw.status == 1 else "SOLVER_FAILED"


def scipy_solve(
    problem: TestProblem,
    x0: ArrayLike,
    method: str,
    *,
    max_iter: int = 50000,
    max_nfev: int = 100000,
    record_history: bool = True,
) -> OptimizationResult:
    """共享实际求值预算。正常返回采用原生 nit，中断时只计已完成的迭代。"""
    if method not in ("BFGS", "Nelder-Mead", "trust-exact"):
        raise ValueError("未知 SciPy 求解方法")
    # 单纯形初始化算一次迭代，trust-exact 也在完成一步后才检查上限。
    if max_iter <= 0:
        raise ValueError("SciPy 的 max_iter 必须为正")
    start = _as_vector(x0).copy()
    if start.size != problem.n:
        raise ValueError("初始点维数与测试问题不一致")
    evaluator = Evaluator(problem, max_nfev)
    simplex = method == "Nelder-Mead"
    history: list[IterationRecord] = []
    x = fx = jac = None
    nit = 0
    # 仅观察初始化阶段：默认单纯形按顺序求值 n+1 次，之后不再收集试探点。
    vertices: list[FloatArray] = []
    values: list[float] = []
    initial_value = None
    latest_grad_x = latest_grad = None

    def save(point: FloatArray, value: float) -> None:
        nonlocal x, fx, jac
        # SciPy 可原地修改工作数组。计时模式也保留最后状态，以便预算中断时返回。
        x, fx = point.copy(), float(value)
        jac = latest_grad if np.array_equal(x, latest_grad_x) else None
        if record_history:
            norm = None if jac is None else float(np.linalg.norm(jac))
            history.append(IterationRecord(len(history), x.copy(), fx, norm,
                                           None, None, None, evaluator.snapshot()))

    def fun(point: FloatArray) -> float:
        nonlocal initial_value, nit
        value = evaluator.fun(point)
        if not np.isfinite(value) or not np.isfinite(point).all():
            raise FloatingPointError("目标函数或坐标非有限")
        if initial_value is None:
            initial_value = value
            if simplex:
                save(point, value)  # 四种算法共同的起点，不等同于完整单纯形。
        if simplex and nit == 0:
            vertices.append(point.copy())
            values.append(value)
            if len(values) == problem.n + 1:
                # 对齐锁定版 SciPy 1.18.1 初始化的两次排序，含函数值并列情形。
                order = np.argsort(values)
                best = order[np.argsort(np.asarray(values)[order])[0]]
                nit = 1
                save(vertices[best], values[best])
                vertices.clear()
                values.clear()
        return value

    def grad(point: FloatArray) -> FloatArray:
        nonlocal latest_grad_x, latest_grad, jac
        g = evaluator.grad(point)
        if not np.isfinite(g).all():
            raise FloatingPointError("解析梯度非有限")
        latest_grad_x, latest_grad = point.copy(), g.copy()
        if x is None:
            # 初始点的函数值来自 SciPy 已有的实际求值，不主动补算。
            save(point, initial_value)
        elif np.array_equal(point, x):
            # trust-exact 可能先回调再请求当前梯度，不回填历史时刻的成本。
            jac = latest_grad
        return g

    def hess(point: FloatArray) -> FloatArray:
        matrix = evaluator.hess(point)
        if not np.isfinite(matrix).all():
            raise FloatingPointError("解析 Hessian 非有限")
        return matrix

    def callback(intermediate_result: OptimizeResult) -> None:
        # 参数名是 SciPy 选择 OptimizeResult 回调协议的依据。即使当前点没变，
        # 信赖域拒绝或单纯形变换仍消耗资源，不能按坐标去重。
        nonlocal nit
        nit += 1
        save(intermediate_result.x, intermediate_result.fun)

    def finish(status: str, message: str, raw: OptimizeResult | None = None) -> OptimizationResult:
        info = None
        if raw is not None:
            info = dict(status=int(raw.status), message=str(raw.message), nfev=raw.nfev,
                        njev=raw.get("njev"), nhev=raw.get("nhev"))
        return OptimizationResult(x, fx, jac, nit, evaluator.snapshot(), status, message, history, info)

    # 容差按算法固定，不作为实验变量。单纯形检查顶点差异，而非梯度。
    options = {"maxiter": max_iter}
    if simplex:
        # 原生 maxfev 可能在单纯形变换中途触发回调，改由 Evaluator 统一限额。
        options.update(xatol=1e-8, fatol=1e-8, adaptive=False, maxfev=np.inf)
    elif method == "BFGS":
        options.update(gtol=1e-6, norm=2, c1=1e-4, c2=0.9)
    else:  # trust-exact
        options.update(gtol=1e-6)

    if not np.isfinite(start).all():
        return finish("NONFINITE", "初始点含非有限坐标")
    try:
        raw = minimize(fun, start, method=method, jac=None if simplex else grad,
                       hess=hess if method == "trust-exact" else None,
                       callback=callback, options=options)
    except EvaluationBudgetExceeded as exc:
        return finish("MAX_NFEV", str(exc))
    except (FloatingPointError, OverflowError) as exc:
        return finish("NONFINITE", str(exc))
    except np.linalg.LinAlgError as exc:
        return finish("SOLVER_FAILED", str(exc))

    nit = int(raw.nit)
    # 例如在初始化即停止时，不一定有回调。只在终点确实不同时补记。
    if not np.array_equal(x, raw.x) or fx != raw.fun:
        save(raw.x, raw.fun)
    if not simplex:
        jac = raw.jac.copy()
    return finish(_status(method, raw), str(raw.message), raw)

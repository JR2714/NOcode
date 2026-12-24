"""单次求解的调用计数与目标函数预算；缓存和已接受点由求解器管理。"""

from dataclasses import dataclass, replace
from numbers import Integral

from numpy.typing import ArrayLike

from .functions import FloatArray, TestProblem, numerical_gradient


class EvaluationBudgetExceeded(RuntimeError):
    """下一次目标函数计算会超出预算；求解器应保留最后一个完整接受的状态。"""


@dataclass
class EvaluationCounts:
    """各类调用次数。三个 nfev 子项互斥，均已包含在总数 nfev 中。"""

    nfev: int = 0
    nfev_monitor: int = 0
    nfev_difference: int = 0
    nfev_line_search: int = 0
    ngev_analytic: int = 0
    ngev_numerical: int = 0
    nhev: int = 0


class Evaluator:
    """每次求解创建一个实例，所有目标函数调用共用 max_nfev 次预算。"""

    def __init__(self, problem: TestProblem, max_nfev: int) -> None:
        # 允许零预算以表示禁止任何新求值；拒绝布尔值和非整数，避免上限歧义。
        if isinstance(max_nfev, bool) or not isinstance(max_nfev, Integral) or max_nfev < 0:
            raise ValueError("max_nfev 必须是非负整数")
        self._problem = problem
        self.max_nfev = int(max_nfev)
        self._counts = EvaluationCounts()

    def snapshot(self) -> EvaluationCounts:
        """复制当前计数，后续求值不会改写历史轨迹中的成本。"""
        return replace(self._counts)

    def fun(self, x: ArrayLike, purpose: str = "ordinary") -> float:
        """按直接用途分类。SciPy 内部用途不可见的求值归入 ordinary。"""
        if purpose not in ("ordinary", "monitor", "difference", "line_search"):
            raise ValueError("未知目标函数求值用途")
        counts = self._counts
        if counts.nfev >= self.max_nfev:
            raise EvaluationBudgetExceeded(f"目标函数计算预算已耗尽：{self.max_nfev} 次")

        # 拦截的请求不计费；已开始的计算即使返回非有限值或抛出异常也算一次。
        counts.nfev += 1
        if purpose == "monitor":
            counts.nfev_monitor += 1
        elif purpose == "difference":
            counts.nfev_difference += 1
        elif purpose == "line_search":
            counts.nfev_line_search += 1
        return self._problem.fun(x)

    def grad(self, x: ArrayLike, method: str = "analytic", *, fx: float | None = None) -> FloatArray:
        """前向差分可复用同一点的 fx；解析梯度不消耗目标函数预算。"""
        if method == "analytic":
            self._counts.ngev_analytic += 1
            return self._problem.grad(x)
        if method not in ("forward", "central"):
            raise ValueError("未知梯度方法")

        # 即使在线搜索中请求梯度，扰动求值也只计入差分。中断仍记一次梯度调用。
        self._counts.ngev_numerical += 1
        return numerical_gradient(lambda point: self.fun(point, "difference"), x, method, fx=fx)

    def hess(self, x: ArrayLike) -> FloatArray:
        """返回解析 Hessian，与求解器内部构造的近似矩阵区分。"""
        self._counts.nhev += 1
        return self._problem.hess(x)


@dataclass
class IterationRecord:
    """正式状态快照。iteration 是轨迹序号，不一定等于库的原生迭代次数。"""

    iteration: int
    x: FloatArray
    fx: float
    grad_norm: float | None
    alpha: float | None
    initial_alpha: float | None
    n_backtracks: int | None
    counts: EvaluationCounts


@dataclass
class OptimizationResult:
    """最后正式状态及总成本。无有效点时 x、fun 为空；无可用梯度时 jac 为空。"""

    x: FloatArray | None
    fun: float | None
    jac: FloatArray | None
    nit: int
    counts: EvaluationCounts
    status: str
    message: str
    history: list[IterationRecord]
    # SciPy 未返回原始结果（如预算中断）时不虚构原生计数。
    scipy_info: dict | None = None

    @property
    def success(self) -> bool:
        """求解器正常终止不等于达到全局最优解。"""
        return self.status == "CONVERGED"

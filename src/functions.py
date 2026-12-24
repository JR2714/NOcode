"""课程作业（1.1）、（1.2）：测试函数、解析导数与数值差分，统一使用 float64 向量。"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def _as_vector(x: ArrayLike) -> FloatArray:
    """统一输入精度，拒绝会引起意外广播的行矩阵或列矩阵。"""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or x.size < 2:
        raise ValueError("x 必须是长度至少为 2 的一维向量")
    return x


def rosenbrock(x: ArrayLike) -> float:
    """计算 Rosenbrock 函数值，返回相邻变量对的惩罚项之和。"""
    x = _as_vector(x)
    # x[:-1] 对应每一对的左端 x_i，x[1:] 对应右端 x_{i+1}。
    left = x[:-1]
    residual = x[1:] - left**2
    return float(np.sum(100 * residual**2 + (1 - left) ** 2))


def rosenbrock_grad(x: ArrayLike) -> FloatArray:
    """返回长度为 n 的解析梯度，按每个相邻变量对的左右贡献累加。"""
    x = _as_vector(x)
    left = x[:-1]
    residual = x[1:] - left**2
    grad = np.zeros_like(x)
    # 对左端求导时，残差的导数为 -2*x_i；对右端求导时为 1。
    grad[:-1] = -400 * left * residual + 2 * (left - 1)
    # 中间变量既是上一对的右端，又是下一对的左端，不能覆盖已有贡献。
    grad[1:] += 200 * residual
    return grad


def rosenbrock_hess(x: ArrayLike) -> FloatArray:
    """返回 n×n 对称三对角 Hessian，按 trust-exact 的接口使用稠密存储。"""
    x = _as_vector(x)
    # 左端二阶导数贡献给前 n-1 项，右端二阶导数 200 贡献给后 n-1 项。
    diagonal = np.zeros_like(x)
    diagonal[:-1] = 1200 * x[:-1] ** 2 - 400 * x[1:] + 2
    diagonal[1:] += 200
    hess = np.diag(diagonal)
    # 只有同一对中相邻的两个变量有混合偏导，且上下两条副对角线相同。
    i = np.arange(x.size - 1)
    hess[i, i + 1] = hess[i + 1, i] = -400 * x[:-1]
    return hess


def rastrigin(x: ArrayLike) -> float:
    x = _as_vector(x)
    # 1 - cos(2πx) = 2 sin²(πx)。避免靠近零点时两个相近数相减丢失精度。
    return float(np.sum(x**2 + 20 * np.sin(np.pi * x) ** 2))


def rastrigin_grad(x: ArrayLike) -> FloatArray:
    x = _as_vector(x)
    return 2 * x + 20 * np.pi * np.sin(2 * np.pi * x)


def rastrigin_hess(x: ArrayLike) -> FloatArray:
    """返回 n×n 对角 Hessian；变量间无耦合，混合偏导均为零。"""
    x = _as_vector(x)
    return np.diag(2 + 40 * np.pi**2 * np.cos(2 * np.pi * x))


def numerical_gradient(
    fun: Callable[[FloatArray], float], x: ArrayLike, method: str,
    h: float = 1e-5, *, fx: float | None = None,
) -> FloatArray:
    """逐坐标差分。前向差分复用基点值时求值 n 次，否则 n+1 次；中心差分求值 2n 次。"""
    # 前向差分的截断误差为 O(h)，中心差分为 O(h²)。
    # 实验 B 统一取 h=1e-5，比较差分精度对优化性能的影响。
    if method not in ("forward", "central"):
        raise ValueError("差分方法必须是 forward 或 central")
    if not np.isfinite(h) or h <= 0:
        raise ValueError("差分步长 h 必须是有限正数")

    x = _as_vector(x)
    if method == "forward" and fx is None:  # 基点值为零时也应复用。
        fx = fun(x)

    # 只扰动副本。预算中断时直接传播异常，不返回未完成的梯度。
    work = x.copy()
    grad = np.empty_like(x)
    for i in range(x.size):
        work[i] = x[i] + h
        f_plus = fun(work)
        if method == "forward":
            grad[i] = (f_plus - fx) / h
        else:
            # 对称采样点间距为 2h，相减消去泰勒展开中的偶数阶项。
            work[i] = x[i] - h
            grad[i] = (f_plus - fun(work)) / (2 * h)
        work[i] = x[i]  # 直接恢复原值，避免舍入误差传到下一分量。
    return grad


@dataclass(frozen=True)
class TestProblem:
    """x_opt 和 f_opt 仅供事后评价，不参与迭代或停止判断。"""

    name: str
    n: int
    fun: Callable[[ArrayLike], float]
    grad: Callable[[ArrayLike], FloatArray]
    hess: Callable[[ArrayLike], FloatArray]
    x_opt: FloatArray
    f_opt: float

    def __post_init__(self) -> None:
        """检查参考解维数；frozen 只保护字段绑定，还需防止数组元素被改写。"""
        if self.n < 2 or self.x_opt.shape != (self.n,):
            raise ValueError("维数 n 至少为 2，且必须与最优解长度一致")
        self.x_opt.setflags(write=False)


def make_rosenbrock(n: int) -> TestProblem:
    """构造 n 维 Rosenbrock 问题；所有平方项在全 1 向量处同时为零。"""
    return TestProblem(
        name="Rosenbrock", n=n, fun=rosenbrock, grad=rosenbrock_grad, hess=rosenbrock_hess,
        x_opt=np.ones(n), f_opt=0.0,
    )


def make_rastrigin(n: int) -> TestProblem:
    """构造 n 维 Rastrigin 问题；各非负项在全 0 向量处同时为零。"""
    return TestProblem(
        name="Rastrigin", n=n, fun=rastrigin, grad=rastrigin_grad, hess=rastrigin_hess,
        x_opt=np.zeros(n), f_opt=0.0,
    )

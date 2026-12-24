"""课程报告插图：在项目根目录执行 python -m experiments.plots，不重跑优化。"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.constrained import F_REF, X_REF

DATA = Path('results/data/unconstrained')
FIGURES = Path('results/figures')
PROBLEMS = ('Rosenbrock', 'Rastrigin')
# 参考定值在各图始终用蓝色实线；其余线型兼顾黑白打印。
BLUE, ORANGE, GREEN, PURPLE = '#0072B2', '#D55E00', '#008563', '#87539B'
FIXED = [(GREEN, '-.'), (BLUE, '-'), (ORANGE, '--'), (PURPLE, ':')]
MARKERS = {'CONVERGED': 'o', 'MAX_NFEV': 's', 'MAX_ITER': 's', 'STAGNATION': '^'}


def panels(height):
    """按报告正文宽度排双子图，高度单位为毫米。"""
    fig, axes = plt.subplots(1, 2, figsize=(165/25.4, height/25.4), layout='constrained')
    for ax, label in zip(axes, ('(a) Rosenbrock', '(b) Rastrigin')):
        ax.set_title(label, pad=5)
    return fig, axes


def save(fig, name):
    fig.savefig(FIGURES / f'{name}.pdf')
    fig.savefig(FIGURES / f'{name}.png', dpi=300)
    plt.close(fig)


def plot_functions():
    """图 1：二维切勿与正式 10 维实验混淆；等高线标签为原函数值。"""
    fig, axes = panels(85)
    for ax, name in zip(axes, PROBLEMS):
        rose = name == 'Rosenbrock'
        u, v = np.meshgrid(np.linspace(-2, 2, 501), np.linspace(-1 if rose else -2,
                                                                3 if rose else 2, 501))
        if rose:
            z = 100*(v-u**2)**2 + (1-u)**2
            levels = [0.1, 1, 4, 10, 30, 100, 300, 1000]
            optimum = 1
        else:
            z = u**2 + v**2 + 20*(np.sin(np.pi*u)**2 + np.sin(np.pi*v)**2)
            levels = [2, 8, 16, 24, 32, 40]
            optimum = 0
        lines = ax.contour(u, v, z, levels, cmap='Blues_r', vmin=0, vmax=levels[-1]*1.6,
                           linewidths=.7)
        # 每级只标一次，避免多峰函数重复标注和图框处文字裁切。
        locations = ([(-.65, .16), (-1.2, 1.65), (.3, 1.1), (1.85, .26)] if rose
                     else [(-1.14, 1), (1.28, .21), (.5, -1.5)])
        for level, xy in zip(levels[1::2], locations):
            ax.clabel(lines, [level], manual=[xy], fmt='%g', fontsize=8,
                      colors='#163455', inline_spacing=2)
        ax.plot(optimum, optimum, '*', color=ORANGE, ms=10, mec='white', mew=.5)
        ax.set(aspect='equal', xlabel=r'$x_0$', ylabel=r'$x_1$')
        ax.set_xticks(range(-2, 3))
    save(fig, '01-functions')


def plot_steps(results):
    """图 2：线性成本轴聚焦收敛段。截断曲线不在窗口边界伪造终点。"""
    fig, axes = panels(85)
    for ax, name, limit, scale in zip(axes, PROBLEMS, (300000, 100), (10000, 1)):
        for i, (color, style) in enumerate(FIXED, 1):
            key = f'{name}-{i:02d}-p00'
            row = results.loc[key]
            with np.load(DATA / f'{key}.npz') as data:
                cost, error = data['nfev'], data['x_error']
            # 只截显示范围；非正误差不取对数。当前两组数据的解误差均为正。
            end = np.searchsorted(cost, limit, side='right')
            label = f'{row.fixed_alpha:g}' + ('（基准）' if i == 2 else '')
            ax.plot(cost[:end]/scale, np.ma.log10(error[:end]), style, color=color, label=label)
            if end == len(cost):
                ax.plot(cost[-1]/scale, np.log10(error[-1]), MARKERS.get(row.status, 'x'),
                        color=color, mfc='white', ms=4)
        ax.set_xlim(0, limit/scale)
        ax.set_xlabel(r'函数求值次数 $N_f$' + (r'（$\times 10^4$）' if scale > 1 else ''),
                      fontfamily='SimSun')
        ax.legend(ncol=2, loc='upper center', bbox_to_anchor=(.5, -.235),
                  columnspacing=.8, handletextpad=.4, borderpad=0, frameon=False)
        ax.grid(True)
    axes[0].set_ylabel(r'$\lg\Vert x_k-x^*\Vert_2$')
    fig.supxlabel('最大步长仅展示前段，两组均在 500 000 次函数求值时耗尽预算。', fontsize=9)
    save(fig, '02-fixed-step')


def plot_oscillation(results):
    """图 3：两图均取第二分量。模长可能恒定，用原始状态显示交替变化。"""
    fig, axes = panels(62)
    for ax, name in zip(axes, PROBLEMS):
        key = f'{name}-04-p00'
        row = results.loc[key]
        with np.load(DATA / f'{key}.npz') as data:
            tail = data['x'][-12:]
        # 自编算法含第 0 步；以末步为原点，避免横轴反复显示六位数。
        k = np.arange(1-len(tail), 1)
        ax.plot(k, tail[:, 1], '-o', color=PURPLE, ms=4, mfc='white')
        ax.set_xticks(range(-10, 1, 2))
        ax.set_xlabel(r'$k-k_{\mathrm{end}}$')
        ax.set_title(ax.get_title() + rf'  $\alpha={row.fixed_alpha:g}$')
        ax.margins(y=.17)
        ax.grid(True)
    axes[0].set_ylabel(r'$x_{k,1}$')
    save(fig, '03-oscillation')


def comparison(results, filename, methods, *, iterations=False, log_cost=False):
    """图 4～6：按实际求值成本画曲线。仅梯度实验增加按更新次数对照的一行。"""
    rows = 2 if iterations else 1
    fig, axes = plt.subplots(rows, 2, squeeze=False, layout='constrained',
                             figsize=(165/25.4, (133 if iterations else 77)/25.4))
    for j, name in enumerate(PROBLEMS):
        for number, label, color, style in methods:
            key = f'{name}-{number:02d}-p00'
            with np.load(DATA / f'{key}.npz') as data:
                cost, y = data['nfev'], np.ma.log10(data['x_error'])
            marker = MARKERS.get(results.loc[key, 'status'], 'x')
            for i, ax in enumerate(axes[:, j]):
                # 最速下降从第 0 步开始。差分初始梯度消耗的函数调用也算在横轴中。
                x = np.arange(len(y)) if i else cost
                ax.plot(x, y, style, color=color, label=label)
                ax.plot(x[-1], y[-1], marker, color=color, ms=4, mfc='white')

        for i, ax in enumerate(axes[:, j]):
            letter = 'abcd'[2*i+j]
            ax.set_title(f'({letter}) {name}', pad=4)
            if j == 0:
                ax.set_ylabel(r'$\lg\Vert x_k-x^*\Vert_2$')
            if log_cost:
                ax.set_xscale('log')
            else:
                ax.set_xlim(left=0)
                if j == 0:
                    ax.ticklabel_format(axis='x', style='sci', scilimits=(4, 4), useMathText=True)
            ax.set_xlabel(r'迭代次数 $k$' if i else r'函数求值次数 $N_f$', fontfamily='SimSun')
            ax.grid(True)
            if i == 1:
                ax.text(.46, .89, '解析梯度与中心差分近乎重合', transform=ax.transAxes,
                        fontsize=8.5, color='#383838', ha='center')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside upper center',
               ncol=len(methods), frameon=False, columnspacing=1.3)
    save(fig, filename)


def plot_comparisons(results):
    # 同一配置跨图使用相同颜色。图 5 先画解析梯度，再用间断线显示接近的中心差分。
    comparison(results, '04-step-search', [
        (2, '基准定值', BLUE, '-'), (5, '标准 Armijo', ORANGE, '--'),
        (6, '历史 Armijo', GREEN, '-.'), (7, '强 Wolfe', PURPLE, ':'),
    ])
    comparison(results, '05-gradients', [
        (6, '解析梯度', GREEN, '-'), (8, '前向差分', ORANGE, '--'),
        (9, '中心差分', BLUE, '-.'),
    ], iterations=True)
    comparison(results, '06-algorithms', [
        (7, '最速下降（强 Wolfe）', PURPLE, ':'), (10, 'BFGS', BLUE, '-'),
        (11, 'Nelder-Mead', ORANGE, '--'), (12, 'trust-exact', GREEN, '-.'),
    ], log_cost=True)


def plot_multistart(results):
    """图 7：组内横向位置表示共享的初始点编号，不按终点排序或随机抖动。"""
    fig, axes = panels(80)
    methods = ['SD', 'BFGS', 'Nelder-Mead', 'trust-exact']
    colors = [PURPLE, BLUE, ORANGE, GREEN]
    random = results[results.groups == 'D']
    for ax, name in zip(axes, PROBLEMS):
        rose = name == 'Rosenbrock'
        samples = random[random.problem == name]
        for j, (method, color) in enumerate(zip(methods, colors)):
            group = samples[samples.method == method].sort_values('point')
            x = j + (group.point.to_numpy() - 5.5) * .08
            values = group['x_error' if rose else 'fun'].to_numpy()
            # 在原始尺度求中位数，再变换到绘图坐标；失败样本也参与统计。
            median = np.median(values)
            if rose:
                values, median = np.log10(values), np.log10(median)
            ax.hlines(median, j-.43, j+.43, color='black', lw=1.1)
            ok = group.solver_success.to_numpy()
            ax.scatter(x[ok], values[ok], s=13, c=color, edgecolors='white', lw=.35, zorder=3)
            ax.scatter(x[~ok], values[~ok], s=18, facecolors='white', edgecolors=color,
                       lw=1, zorder=3)
        ax.set_xticks(range(4), ['最速下降', 'BFGS', 'Nelder-Mead', 'trust-exact'], fontsize=8)
        ax.set_xlim(-.5, 3.5)
        ax.set_ylabel(r'$\lg\Vert x_{\mathrm{end}}-x^*\Vert_2$' if rose else r'$f(x_{\mathrm{end}})$')
        ax.grid(axis='y')
    fig.supxlabel('组内从左到右为初始点 01～10；实心为正常终止，空心为求解失败，黑线为中位数。',
                  fontsize=8.5)
    save(fig, '07-multistart')


def plot_constraints():
    """图 8：三幅图的横纵跨度比均为 1:2.5，蓝线始终是同一条等高线。"""
    fig, axes = plt.subplots(1, 3, figsize=(165/25.4, 77/25.4), layout='constrained')
    # 每个窗口由左下角和宽度确定，虚框指向下一幅图的范围。
    windows = [(0, -.5, 1), (.40, .115, .05), (.413, .165, .004)]
    titles = ['(a) 约束与可行集', '(b) 等高线转折', '(c) 最优点相切']
    levels = [[1, 5, 20, 50, 100, 200, 300], [.32, .38, .5, .7], [.3424, .3434, .3445, .346]]
    # 用谷底偏移量参数化蓝线的上下两支，避免全局网格过粗而断开。
    theta = np.linspace(-np.pi/2, np.pi/2, 4001)
    u = 1 - np.sqrt(F_REF)*np.cos(theta)
    v = u**2 + np.sqrt(F_REF)*np.sin(theta)/10
    t = np.array([1/3, np.sqrt(3)-1])
    for j, ax in enumerate(axes):
        x, y, w = windows[j]
        a = np.linspace(x, x+w, 501)
        b = np.linspace(y, y+2.5*w, 501)
        z = 100*(b[:, None]-a**2)**2 + (1-a)**2
        ax.contour(a, b, z, levels[j], colors='#b2bfca', linewidths=.6)
        if j == 0:
            ax.plot(a, (1-a)/2, '--', color='#99601c', label=r'$g_1=0$')
            ax.plot(a, 1-a**2, '-.', color=GREEN, label=r'$g_2=0$')
            ax.plot(a, a**2-1, ':', color=PURPLE, label=r'$g_3=0$')
            ax.plot(a, 1-2*a, '-', color='.45', lw=.75, label=r'$h=0$')
            ax.plot(1, 1, '*', color=ORANGE, ms=10, mfc='white', mew=1.2, clip_on=False, zorder=5)
            ax.legend(loc='upper left', ncol=2, fontsize=8, columnspacing=.6, handlelength=1.6)
        ax.plot(u, v, color=BLUE)
        ax.plot(t, 1-2*t, '--o', color=ORANGE, lw=1.9, ms=3.5, dashes=(3.5, 2.2))
        if j < 2:
            xx, yy, ww = windows[j+1]
            ax.add_patch(plt.Rectangle((xx, yy), ww, 2.5*ww, fill=False, ls='--',
                                       ec='black', lw=.9, zorder=4))
        ax.plot(*X_REF, '*', color='black', ms=6 if j < 2 else 9, mec='white', mew=.4, zorder=5)
        ax.set(xlim=(x, x+w), ylim=(y, y+2.5*w), xlabel=r'$x_0$', title=titles[j])
        ax.set_box_aspect(1.35)
        ax.set_xticks(np.linspace(x, x+w, 3))
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel(r'$x_1$')
    fig.supxlabel(r'粗实线为 $f=f^*$，粗虚线为可行集；空心星、实心星分别表示无约束和约束最优点，虚框标出放大范围。',
                  fontfamily='SimSun', fontsize=8.5)
    save(fig, '08-constraints')


def plot_slsqp():
    """图 9：消元验证与五条回调轨迹。等式成立时第一分量即可确定二维点。"""
    fig, (ax, trace) = panels(86)
    left, right = 1/3, np.sqrt(3)-1
    t = np.linspace(left, right, 501)
    values = 100*(1-2*t-t**2)**2 + (1-t)**2
    ax.plot(t, values, color=BLUE)
    ax.plot(t[[0, -1]], values[[0, -1]], 'o', color=BLUE, ms=4)
    ax.plot(X_REF[0], F_REF, '*', color=ORANGE, ms=10)
    ax.set_yscale('log')
    ax.set_xticks([left, X_REF[0], .5, .6, right],
                  [r'$1/3$', r'$t^*$', '0.5', '0.6', r'$\sqrt{3}-1$'])
    ax.set_title('(a) 消元后的目标函数')
    ax.set(xlabel=r'$t=x_0$', ylabel=r'$\varphi(t)$')
    ax.grid(True)

    history = pd.read_csv(DATA.parent / 'constrained/history.csv')
    trace.axhspan(left, right, color=GREEN, alpha=.19)
    trace.axhline(X_REF[0], color='.4', lw=.9, ls='--')
    styles = [(PURPLE, 'o'), (BLUE, 's'), (GREEN, '^'), (ORANGE, 'D'), ('#8a543a', 'v')]
    for (key, group), (color, marker) in zip(history.groupby('run'), styles):
        trace.plot(group.record, group.x0, marker=marker, color=color, label=key,
                   ms=3.5, lw=1, mfc='white')
        # 依据原始二维约束违反量标记，不仅判断第一分量是否落入区间。
        bad = group[group.violation > 1e-8]
        trace.scatter(bad.record, bad.x0, s=52, edgecolors='black', facecolors='none', lw=.7, zorder=5)
    trace.set_title('(b) SLSQP 回调轨迹')
    trace.set(xlabel='记录序号（0 为初始点）', ylabel=r'$x_0$', xticks=range(0, 15, 2))
    trace.set_ylim(-.06, 1.06)
    trace.legend(loc='upper right', ncol=2, fontsize=8, columnspacing=.8, handlelength=1.6)
    fig.supxlabel(r'右图阴影区域表示可行点的 $x_0$ 取值范围，虚线为参考值，黑圈表示 $V(x)>10^{-8}$。',
                  fontsize=8.5, fontfamily='SimSun')
    save(fig, '09-slsqp')


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        'font.family': ['STIXGeneral', 'SimSun'], 'mathtext.fontset': 'stix',
        'font.size': 9.5, 'axes.titlesize': 10, 'axes.linewidth': .65,
        'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
        'lines.linewidth': 1.35, 'axes.axisbelow': True, 'grid.color': '#dddddd',
        'grid.linewidth': .45, 'pdf.fonttype': 42,
    })
    results = pd.read_csv(DATA / 'results.csv').set_index('run')
    plot_functions()
    plot_steps(results)
    plot_oscillation(results)
    plot_comparisons(results)
    plot_multistart(results)
    plot_constraints()
    plot_slsqp()


if __name__ == '__main__':
    main()

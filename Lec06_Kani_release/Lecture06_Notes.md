# Lecture 6 - 原始优化 (Primal Optimization)

> **ECE364 - Programming Methods for Machine Learning**  
> **讲师**: Nickvash Kani

---

## 📋 本节概要

| 主题 | 核心内容 |
|------|----------|
| **原始优化与对偶优化** | 优化问题的基本形式 |
| **凸性 (Convexity)** | 为什么凸性对优化至关重要 |
| **最速下降法** | 方向与步长的选择策略 |
| **步长选择** | 精确线搜索与 Armijo 准则 |
| **动量梯度下降** | 用动量加速收敛、减少振荡 |

---

## 1. 什么是原始优化？

### 🎓 教学目标
理解优化问题的基本形式——原始问题 (Primal Problem) 与对偶问题 (Dual Problem) 的区别，以及为什么在机器学习中我们主要关注原始问题。

### 1.1 原始优化问题 (Primal Problem)

原始问题是我们**真正想要求解**的优化问题。它通常被表述为一个带约束的最小化（或最大化）问题：

$$
\min_{x} \quad f(x)
$$
$$
\text{subject to } g_i(x) \leq 0, \quad i = 1, ..., m
$$
$$
h_j(x) = 0, \quad j = 1, ..., p
$$

其中：
- $f(x)$ 是**目标函数 (objective function)**
- $g_i(x)$ 是**不等式约束 (inequality constraints)**
- $h_j(x)$ 是**等式约束 (equality constraints)**
- $x$ 是**决策变量 (decision variables)**

> 💡 **关键洞察**：在机器学习中，$f(x)$ 通常就是损失函数，$x$ 就是模型参数（权重和偏置）。

### 1.2 对偶优化问题 (Dual Problem)

对偶问题是通过**拉格朗日乘子 (Lagrange multipliers)** 从原始问题推导出来的：

**构造拉格朗日函数**：

$$
L(x, \lambda, \nu) = f(x) + \sum_{i=1}^{m} \lambda_i g_i(x) + \sum_{j=1}^{p} \nu_j h_j(x)
$$

其中：
- $\lambda_i \geq 0$ 是不等式约束的**对偶变量**
- $\nu_j$ 是等式约束的**对偶变量**

**对偶函数**：

$$
\theta(\lambda, \nu) = \inf_x L(x, \lambda, \nu)
$$

**对偶优化问题** 为：

$$
\max_{\lambda \geq 0, \nu} \theta(\lambda, \nu)
$$

对偶问题提供了原始问题的一个**下界**（最小化问题中）。在满足特定条件时（如 Slater 条件），**强对偶性 (strong duality)** 成立，即原始问题和对偶问题的解相等。

> ⚠️ **注意**：本课程不要求深入了解对偶优化，了解其存在即可。

### 1.3 回到我们的优化问题

更一般地，我们关注的问题形式是：

$$
\min_{x} \quad f(x)
$$
$$
\text{subject to } g_i(x) \leq 0, \quad i = 1, ..., m
$$

**解** $x^*$ 是在所有满足约束的 $x$ 中使 $f(x^*)$ 取最小值的点。

**核心问题**：
1. **什么时候**能找到最优解？
2. 有哪些**算法**可以找到最优解？
3. 找到最优解需要**多长时间**？

---

## 2. 凸性 (Convexity)

### 🎓 教学目标
理解凸函数的定义和性质，以及凸性为什么是优化理论中最重要的性质之一。

### 2.1 凸函数的定义

一个函数 $f: \mathbb{R}^n \to \mathbb{R}$ 是**凸的 (convex)**，当且仅当对所有 $x, y \in \mathbb{R}^n$ 和所有 $\lambda \in [0,1]$，有：

$$
\boxed{f(\lambda x + (1-\lambda) y) \leq \lambda f(x) + (1-\lambda) f(y)}
$$

### 🧠 直观理解

> 凸函数上任意两点之间的**线段**，始终位于函数图像的**上方或与之重合**。即函数不会有意外的"凹陷"或"山谷"。

形象地说：
- ✅ 一个碗的形状是凸的
- ❌ 一个有多个凹坑的地形不是凸的

### 2.2 凸函数的常见例子

| 函数 | 凸性条件 |
|------|----------|
| 指数函数 $\exp(ax)$ | 在 $\mathbb{R}$ 上对所有 $a$ 凸 |
| 负对数 $-\log(x)$ | 在 $\mathbb{R}_{++}$ (正实数) 上凸 |
| 负熵 $x\log(x)$ | 在 $\mathbb{R}_{++}$ 上凸 |
| 范数 $\|w\|_p$ | 当 $p \geq 1$ 时凸 |
| Log-Sum-Exp $\log(\exp(w_1) + \dots + \exp(w_d))$ | 凸 |

### 2.3 保持凸性的运算

掌握这些规则，就能判断复杂函数是否为凸函数：

1. **非负加权和**：若 $\alpha_i \geq 0$ 且 $f_i$ 都是凸的，则 $g = \alpha_1 f_1 + \alpha_2 f_2 + \dots$ 也是凸的
2. **仿射复合**：若 $f$ 是凸的，则 $g(\mathbf{w}) = f(A\mathbf{w} + b)$ 也是凸的
3. **逐点取最大值**：若 $f_1, f_2$ 都是凸的，则 $g(\mathbf{w}) = \max\{f_1(\mathbf{w}), f_2(\mathbf{w})\}$ 也是凸的

> 🚀 **实际意义**：机器学习中的 MSE 损失函数就是凸的（它是残差的平方和），这保证了线性回归有唯一的全局最优解。

### 2.4 为什么凸性如此重要？

#### ✅ 全局最优性保证

如果 $f(x)$ 是凸函数，那么：

$$
\nabla f(x^*) = 0 \implies x^* \text{ 是全局最小值}
$$

**任何局部最小值同时也是全局最小值！** 这意味着梯度下降不会陷入局部最优。

#### ✅ 高效算法

凸优化问题可以使用以下成熟的算法高效求解：
- **梯度下降** (Gradient Descent)：适用于光滑凸函数
- **牛顿法** (Newton's Method)：适用于强凸函数
- **内点法** (Interior-Point Methods)：适用于约束凸优化
- **单纯形法** (Simplex Method)：适用于线性规划

> 💡 **批判性思考**：深度神经网络的损失函数通常是**非凸的**，但梯度下降在实践中仍然有效。这是深度学习理论中的一个开放研究问题——为什么非凸优化在神经网络中表现得如此好？

---

## 3. 如何找到最小值？— 迭代算法

### 🎓 教学目标
理解优化算法的通用迭代框架，为梯度下降法的深入分析奠定基础。

### 3.1 通用迭代框架

```
1. 选择初始猜测 w
2. 对 k = 1, 2, 3, ... 迭代：
   a. 选择下降方向 d_k
   b. 选择步长 α_k
   c. 更新：w ← w + α_k * d_k
   d. 检查是否应该停止（如 ∇f(w) ≈ 0）
```

### 3.2 下降方向 (Descent Direction)

下降方向 $d_k$ 必须满足：

$$
\nabla f(\mathbf{w})^\top d_k < 0
$$

这确保了 $f$ 沿着 $d_k$ 方向是**递减的**。

#### 最速下降方向

最常见的选择是**负梯度方向**：

$$
\boxed{d_k = -\nabla f(\mathbf{w}_k)}
$$

> 🧠 **为什么是负梯度？** 梯度 $\nabla f$ 指向函数值增长最快的方向，取反就是下降最快的方向。

#### 其他下降方向

- **缩放梯度**：$d_k = -D_k \nabla f(\mathbf{w}_k)$，其中 $D_k$ 是缩放矩阵（也称预条件器 preconditioner）
- 例如牛顿法中，$D_k = [\nabla^2 f(\mathbf{w}_k)]^{-1}$（Hessian 逆矩阵）

---

## 4. 步长选择 (Step Size Selection)

### 🎓 教学目标
理解步长选择对梯度下降算法收敛性和稳定性的影响，掌握常数步长和自适应步长的区别。

### 4.1 两种基本策略

| 策略 | 公式 | 特点 |
|------|------|------|
| **精确线搜索** | $\alpha_k = \arg\min_{\alpha \geq 0} f(\mathbf{w}_k + \alpha d_k)$ | 最优但计算昂贵 |
| **常数步长** | $\alpha_k = \text{常数}$ | 简单但可能不稳定 |

> 💡 **关键观察**：最速下降 + 常数步长 = **标准梯度下降！** 这就是我们在 Lecture 5 中使用的方法。

### 4.2 精确线搜索 (Optimal Line Search)

在每次迭代 $k$ 中，精确线搜索计算最优步长：

$$
\varepsilon_k = \arg \min_{\varepsilon \geq 0} f(\mathbf{x}_k + \varepsilon d_k)
$$

**问题**：每次迭代都要求解一个一维优化子问题，**计算代价高且困难**。

### 4.3 Armijo 准则 (Armijo's Rule)

为了解决精确线搜索太昂贵的问题，Armijo 准则提供了一种**回溯 (backtracking)** 方法来找到合适的步长。

#### 算法步骤

1. **初始化**步长 $\alpha = s$
2. **检查** Armijo 条件是否成立：

$$
\boxed{f(\mathbf{w}_k + \alpha d_k) - f(\mathbf{w}_k) \leq \sigma \alpha \nabla f(\mathbf{w}_k)^\top d_k}
$$

3. 若条件**不满足**，缩减步长：$\alpha = \beta \alpha$（例如 $\beta = 0.5$）
4. **重复**直到找到合适的 $\alpha$

#### 参数含义

| 参数 | 含义 | 典型值 |
|------|------|--------|
| $\sigma \in (0,1)$ | 控制所需下降量的比例 | $\approx 0.1$ |
| $\beta \in (0,1)$ | 步长缩减因子 | $= 0.5$ |
| $s$ | 初始步长 | 依问题而定 |

#### 🧠 为什么 Armijo 条件有效？

Armijo 条件基于**一阶泰勒近似**：

$$
f(\mathbf{w}_k + \alpha d_k) \approx f(\mathbf{w}_k) + \alpha \nabla f(\mathbf{w}_k)^\top d_k
$$

条件确保函数值的**实际下降量**至少是**一阶近似预测下降量**的 $\sigma$ 倍。

> 🚀 **实际工业应用**：虽然现代深度学习主要使用固定或衰减的学习率（constant/decay schedule），但 Armijo 线搜索在传统优化（如 L-BFGS）中仍然广泛使用。PyTorch 的 `torch.optim.LBFGS` 优化器就内置了线搜索功能。

> 💡 **互动工具**：可以通过 [交互式网页工具](https://fa.bianp.net/teaching/2018/COMP-652/gradient_descent.html) 直观感受不同步长对梯度下降的影响。

---

## 5. 梯度下降的问题：无记忆性

### 🎓 教学目标
理解标准梯度下降在不同维度梯度尺度差异很大时的振荡问题，引出动量的必要性。

### 5.1 振荡问题

标准梯度下降**没有记忆**：
- 如果梯度指向左，就往左走
- 下一次迭代如果梯度指向右，就往右走
- 完全不考虑之前走过的方向

**这在不同维度的梯度尺度差距很大时尤其严重**。

### 5.2 条件数 (Condition Number)

考虑一个椭圆形的等高线图，椭圆最长轴和最短轴的比值定义了**条件数**：

$$
\kappa = \left(\frac{a}{b}\right)^2
$$

> ⚠️ **重要结论**：要使梯度下降在精度 $\epsilon$ 内收敛到最小值，至少需要 $\geq \kappa \log\left(\frac{1}{\epsilon}\right)$ 次迭代。

**条件数越大**（即椭圆越"扁"）→ 收敛越慢 → **振荡越严重**。

### 5.3 代码演示：振荡现象

```python
import torch
import numpy as np
import matplotlib.pyplot as plt

# 损失函数 f(x1, x2) = (x1 - 20)² / 20 + 2 * x2²
# 注意：x1 方向比 x2 方向"平坦"得多 → 条件数大！
def loss_function(x):
    return (x[0] - 20) ** 2 / 20 + 2 * x[1] ** 2

def compute_gradient(x):
    grad_x1 = 2 * (x[0] - 20) / 20   # x1 方向梯度小
    grad_x2 = 2 * 2 * x[1]            # x2 方向梯度大
    return torch.tensor([grad_x1, grad_x2])

learning_rate = 0.48
iterations = 50
x_gd = torch.tensor([-5.0, -5.0])

gd_trajectory = [x_gd.numpy()]
for _ in range(iterations):
    grad_gd = compute_gradient(x_gd)
    x_gd = x_gd - learning_rate * grad_gd
    gd_trajectory.append(x_gd.numpy())
```

> 🧪 **实验**：尝试将 `learning_rate` 从 0.48 改为 0.1，观察 $x_2$ 方向的振荡如何减少，但收敛速度也变慢了！

---

## 6. 动量梯度下降 (Gradient Descent with Momentum)

### 🎓 教学目标
掌握动量的数学原理和直觉，理解它如何加速收敛、减少振荡。

### 6.1 标准梯度下降 vs 动量梯度下降

#### 标准梯度下降

$$
\mathbf{w}_{k+1} = \mathbf{w}_k - \alpha \nabla f(\mathbf{w}_k)
$$

#### 动量梯度下降

引入**速度项 (velocity term)** $v_k$：

$$
\boxed{
\begin{aligned}
v_{k+1} &= \beta v_k - \alpha \nabla f(\mathbf{w}_k) \\
\mathbf{w}_{k+1} &= \mathbf{w}_k + v_{k+1}
\end{aligned}
}
$$

其中：
- $\alpha$ 是**学习率 (learning rate)**
- $\beta \in [0,1]$ 是**动量系数 (momentum coefficient)**，通常为 **0.9**
- $v_k$ 是**速度项**，用于跟踪累积的梯度方向

### 6.2 直观理解

> 🎾 **物理类比**：想象一个球滚下山坡——它会在一个方向上积累速度，并抵抗微小的变化。

```mermaid
graph LR
    A[当前梯度 ∇f] --> C[新速度 v_k+1]
    B[上一步速度 βv_k] --> C
    C --> D[更新参数 w_k+1]
```

**没有动量**时，更新方向完全由**当前梯度**决定 → 容易左右摇摆。

**有动量**时，更新方向是**当前梯度**和**历史方向的加权平均** → 惯性使运动更平滑。

### 6.3 动量的三大优势

| 优势 | 解释 |
|------|------|
| **平滑更新** | 累积过去的梯度，避免因单次噪声梯度而大幅改变方向 |
| **加速收敛** | 在梯度方向一致时不断积累速度，如同下坡越滚越快 |
| **减少振荡** | 在梯度方向交替变化的维度上，正负抵消从而减小振幅 |

### 6.4 代码实现

```python
import torch
import numpy as np

def loss_function(x):
    return (x[0] - 20) ** 2 / 20 + 2 * x[1] ** 2

def compute_gradient(x):
    grad_x1 = 2 * (x[0] - 20) / 20
    grad_x2 = 2 * 2 * x[1]
    return torch.tensor([grad_x1, grad_x2])

# 优化参数
learning_rate = 0.2
momentum = 0.9
iterations = 50

# 两种方法从同一起点出发
x_gd = torch.tensor([-5.0, -5.0])   # 标准梯度下降
x_gdm = torch.tensor([-5.0, -5.0])  # 动量梯度下降

gd_trajectory = [x_gd.numpy()]
gdm_trajectory = [x_gdm.numpy()]
velocity = torch.tensor([0.0, 0.0])  # 初始速度为 0

for _ in range(iterations):
    grad_gd = compute_gradient(x_gd)
    grad_gdm = compute_gradient(x_gdm)

    # 标准梯度下降
    x_gd = x_gd - learning_rate * grad_gd
    gd_trajectory.append(x_gd.numpy())

    # 动量梯度下降
    velocity = momentum * velocity - learning_rate * grad_gdm
    x_gdm = x_gdm + velocity
    gdm_trajectory.append(x_gdm.numpy())
```

### 6.5 可视化对比

#### 学习率 $\alpha = 0.2$ 时

- **标准 GD**（红色）：在 $x_2$ 方向缓慢收敛，在 $x_1$ 方向移动很慢
- **动量 GD**（蓝色）：更快地到达最优点 $(20, 0)$，路径更平滑

#### 学习率 $\alpha = 0.5$ 时

- **标准 GD**：开始出现明显振荡
- **动量 GD**：虽然初期可能会"冲过头"(overshoot)，但最终更快收敛

> 🧪 **建议实验**：
> 1. 尝试 $\alpha = 0.2, 0.5$ 对比两种方法的轨迹
> 2. 改变动量系数 $\beta$ 从 0.5 到 0.99，观察收敛行为
> 3. 尝试 $\beta = 0$ 的情况——此时动量退化为标准梯度下降

---

## 7. 数学深入：为什么动量有效？

### 7.1 指数加权移动平均 (Exponentially Weighted Moving Average)

将速度更新公式展开：

$$
\begin{aligned}
v_1 &= -\alpha \nabla f(\mathbf{w}_0) \\
v_2 &= -\alpha \beta \nabla f(\mathbf{w}_0) - \alpha \nabla f(\mathbf{w}_1) \\
v_3 &= -\alpha \beta^2 \nabla f(\mathbf{w}_0) - \alpha \beta \nabla f(\mathbf{w}_1) - \alpha \nabla f(\mathbf{w}_2) \\
&\vdots \\
v_k &= -\alpha \sum_{i=0}^{k-1} \beta^{k-1-i} \nabla f(\mathbf{w}_i)
\end{aligned}
$$

> 🧠 **本质上**，速度项 $v_k$ 是过去所有梯度的**指数加权平均**，越久远的梯度权重越小（$\beta^{k-1-i}$ 指数衰减）。

### 7.2 收敛性分析

对于条件数为 $\kappa$ 的二次函数：
- **标准梯度下降**收敛率：$O\left(\frac{\kappa - 1}{\kappa + 1}\right)$
- **动量梯度下降**收敛率：$O\left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)$

当 $\kappa$ 很大时，动量带来的加速非常显著！

---

## 8. 总结与展望

### ✅ 本讲要点

1. **原始优化**是机器学习的核心——找到使损失函数最小的参数
2. **凸性**保证了局部最优即全局最优，使优化变得可控
3. **最速下降法 = 负梯度方向 + 步长选择**
4. **Armijo 准则**是一种实用的自适应步长策略
5. **动量**通过累积历史梯度信息，加速收敛并减少振荡

### 🔮 预告

> 下一讲将讨论**线性回归 (Linear Regression)**——将优化理论应用到实际的机器学习模型中！

### 🧪 建议实验

1. 在 [交互式工具](https://fa.bianp.net/teaching/2018/COMP-652/gradient_descent.html) 中尝试不同的学习率和初始点
2. 修改代码中的条件数（调整 $x_1$ 和 $x_2$ 的系数比），观察振荡如何改变
3. 实现 Armijo 准则的回溯线搜索，与固定步长对比收敛速度

---

## 📚 关键术语表

| 英文 | 中文 | 定义 |
|------|------|------|
| Primal Problem | 原始问题 | 需要求解的原始优化问题 |
| Dual Problem | 对偶问题 | 通过拉格朗日乘子变换得到的等价问题 |
| Convex Function | 凸函数 | 任意两点连线位于函数图像上方的函数 |
| Condition Number | 条件数 | 衡量优化问题难度的指标，椭圆长短轴比的平方 |
| Steepest Descent | 最速下降 | 沿负梯度方向移动的策略 |
| Line Search | 线搜索 | 在给定下降方向上搜索最优步长 |
| Armijo's Rule | Armijo 准则 | 一种保证充分下降的回溯步长选择策略 |
| Momentum | 动量 | 利用历史梯度加速收敛的技术 |
| Velocity Term | 速度项 | 动量中累积历史梯度信息的变量 |
| Oscillation | 振荡 | 参数在最优解附近来回摆动的现象 |

## 📖 参考资料

1. Dimitrios Katselis, "Lecture 3: Steepest and Gradient Descent-Part I" [链接](https://katselis.web.engr.illinois.edu/ECE586/Lecture3.pdf)
2. Lewis Mitchell, "Gradient descent: steepest descent" [视频](https://www.youtube.com/watch?v=8hau2T9bghA)
3. Visually Explained, "Accelerate Gradient Descent with Momentum" [视频](https://www.youtube.com/watch?v=iudXf5n_3ro&t=60s)

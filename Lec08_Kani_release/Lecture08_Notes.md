# Lecture 8 - 线性分类 II：多参数回归、多项式回归与正则化

> **ECE364 - Programming Methods for Machine Learning**  
> **讲师**: Nickvash Kani

---

## 📋 本节概要

| 主题 | 核心内容 |
|------|----------|
| **多参数线性回归** | 从一维扩展到多维输入的线性回归 |
| **多项式回归** | 使用特征映射拟合非线性数据 |
| **矩阵解** | 多项式回归的闭式解 |
| **过拟合** | 高阶多项式的风险 |
| **L2 正则化 (Ridge 回归)** | 通过惩罚项控制模型复杂度 |

---

## 1. 多参数线性回归 (Multiple Linear Regression)

### 🎓 教学目标
理解如何将简单线性回归（一个输入变量）推广到多个输入变量的情况，掌握多参数线性回归的数学形式和代码实现。

### 1.1 从简单线性回归到多参数线性回归

在上一讲中，我们讨论了**简单线性回归 (Simple Linear Regression)**：

$$
y = mx + b
$$

这里只有一个输入变量 $x$。但在实际问题中，预测目标往往受多个因素影响。例如，房价可能取决于面积、房间数、位置等多个特征。

**多参数线性回归 (Multiple Linear Regression)** 将模型扩展为：

$$
y = m_n x_n + \cdots + m_3 x_3 + m_2 x_2 + m_1 x_1 + b
$$

或用向量形式表达：

$$
y = \mathbf{w}^T \mathbf{x}
$$

其中 $\mathbf{w} = [b, m_1, m_2, \ldots, m_n]^T$，$\mathbf{x} = [1, x_1, x_2, \ldots, x_n]^T$。

> 💡 **关键洞察**：多参数线性回归与简单线性回归的优化方法**完全相同**——只是参数从标量变为向量，损失函数的形式没有本质改变。

### 1.2 代码实现：3D 线性回归

```python
import numpy as np
import torch
import matplotlib.pyplot as plt

# 生成二维输入的回归数据
np.random.seed(42)
DN = 11
x = torch.linspace(0, 10, DN)
y = torch.linspace(0, 10, DN)
points = torch.stack(torch.meshgrid(x, y)).T.reshape(-1, 2)
X = torch.column_stack((torch.ones(points.shape[0]), points))
N = X.shape[0]

# 真实参数
true_m1 = 3
true_m2 = 1
true_b = 3

t = torch.clone(true_m2 * X[:, 2] + true_m1 * X[:, 1] + true_b
                 + np.random.normal(0, 6, size=len(X)))

# 梯度下降求解
w_gd = torch.randn((3), requires_grad=True)
n_iter = 10000
alpha = 10e-3
for n in range(n_iter):
    errors = t - (X @ w_gd)
    loss = torch.sum((errors) ** 2) / N
    loss.backward()
    with torch.no_grad():
        w_gd -= alpha * w_gd.grad
        w_gd.grad = None
```

### 1.3 矩阵闭式解的验证

同样，矩阵闭式解也适用于多参数情况：

$$
W = (X^T X)^{-1} X^T t
$$

```python
W = torch.linalg.inv(X.t() @ X) @ X.t() @ t
print(W)  # 应接近 [3, 3, 1]
```

> 🧠 **核心思想**：无论是 1 个特征还是 100 个特征，矩阵闭式解的形式不变。向量化使得多参数回归的实现变得优雅而统一。

### 1.4 真实数据集：加州房价

```python
from sklearn.datasets import fetch_california_housing

california_housing = fetch_california_housing()
X = california_housing.data        # 8 个特征
t = california_housing.target      # 房价中位数

X_tensor = torch.tensor(X, dtype=torch.float32)
t_tensor = torch.tensor(t, dtype=torch.float32).view(-1, 1)
```

加州房价数据集有 **8 个特征**（如收入中位数、房龄、房间数等），是多参数线性回归的典型应用场景。

> ⚠️ **实际问题**：直接在真实数据上运行梯度下降可能遇到**数值稳定性**问题——不同特征的尺度差异很大（例如收入 vs 房间数），会导致梯度在不同维度上尺度失衡。**特征缩放 (Feature Scaling)** 是解决此问题的关键预处理步骤。

> 🚀 **工业实践**：在生产环境中，我们通常会对特征进行标准化 (`StandardScaler`) 或归一化 (`MinMaxScaler`)，这在 `sklearn.preprocessing` 中有现成的实现。

---

## 2. 多项式回归 (Polynomial Regression)

### 🎓 教学目标
理解如何通过特征映射 (Feature Map) 将线性回归框架扩展到非线性数据拟合，同时保持数学上的"线性"结构。

### 2.1 动机：线性模型不够用怎么办？

当数据呈现明显的非线性趋势时（例如抛物线、三次曲线），用一条直线去拟合显然不理想。

> 💡 **核心想法**：虽然数据与 $x$ 之间的关系是非线性的，但我们可以构造新的特征（$x^2, x^3, \ldots$），使得模型在**新特征空间**中仍然是线性的！

### 2.2 特征映射 (Feature Map)

定义特征映射 $\phi(x)$：

$$
\phi(x) = \begin{pmatrix} 1 \\ x \\ x^2 \\ x^3 \end{pmatrix}
$$

则回归模型变为：

$$
\boxed{y = \mathbf{w}^T \phi(x)}
$$

从参数 $\mathbf{w}$ 的角度看，这仍然是一个**线性模型**！所有之前推导的公式（梯度下降、矩阵解）都**直接适用**。

### 2.3 直观理解

```mermaid
graph LR
    A[原始输入 x] -->|特征映射 φ| B["增强特征 [1, x, x², x³]"]
    B -->|线性回归| C[预测值 y = w^T φ(x)]
```

| 原始空间 | 特征空间 |
|----------|----------|
| 对 $x$ 非线性 | 对 $\phi(x)$ 线性 |
| 无法用直线拟合 | 可以用"直线"拟合 |
| 关系复杂 | 关系简单 |

### 2.4 代码实现：三次多项式拟合

```python
import numpy as np
import torch

np.random.seed(42)
N = 10
x = torch.linspace(-10, 10, N)

# 真实函数：三次多项式
def f(x):
    return 0.25 * x**3 - 0.5 * x**2 - 10 * x + 20

t = torch.clone(f(x) + np.random.normal(0, 15, size=len(x)))

# 设置多项式阶数
order = 3

# 使用动量梯度下降
w_gd = torch.randn((order + 1), requires_grad=True)
n_iter = 200000
alpha = 1e-6
momentum = 0.9
velocity = torch.zeros(order + 1)

for n in range(n_iter):
    y = sum(w_gd[i] * x**i for i in torch.arange(order + 1))
    errors = t - y
    loss = torch.sum((errors) ** 2) / N
    loss.backward()
    with torch.no_grad():
        velocity.mul_(momentum).add_(w_gd.grad, alpha=-alpha)
        w_gd.add_(velocity)
        w_gd.grad.zero_()
```

> 🧠 **注意细节**：这里使用了**动量梯度下降** (Lecture 6 学过的!)，因为高阶多项式的拟合问题条件数较大，标准梯度下降收敛很慢。

### 2.5 矩阵解用于多项式回归

构造 **Vandermonde 矩阵**：

$$
X = \begin{bmatrix}
1 & x_1 & x_1^2 & \cdots & x_1^m \\
1 & x_2 & x_2^2 & \cdots & x_2^m \\
\vdots & \vdots & \vdots & \ddots & \vdots \\
1 & x_n & x_n^2 & \cdots & x_n^m
\end{bmatrix}
$$

然后使用与上一讲相同的闭式解：

$$
\boxed{W = (X^T X)^{-1} X^T t}
$$

```python
# 构造 Vandermonde 矩阵
X = np.ones(N)
for i in range(order):
    XC = x ** (i + 1)
    X = np.column_stack((X, XC))

# 闭式解
w = np.matmul(np.matmul(np.linalg.inv(np.matmul(X.transpose(), X)),
              X.transpose()), t)
```

> 🚀 **实际意义**：这展示了特征工程 (Feature Engineering) 的威力——通过巧妙地构造特征，我们可以用"简单"的线性模型解决看似复杂的非线性问题。这也是早期机器学习的核心思想。

---

## 3. 过拟合 (Overfitting)

### 🎓 教学目标
理解过拟合的概念和危害，认识到模型复杂度与数据量之间的平衡关系。

### 3.1 高阶多项式的诱惑

有了多项式回归的工具，一个自然的想法是：**用更高阶的多项式不就能拟合得更好吗？**

例如，用 9 阶多项式拟合 10 个数据点：

> ⚠️ **危险！** 9 阶多项式有 10 个参数，恰好可以**完美**通过所有 10 个数据点。但它真的学到了数据的底层规律吗？

### 3.2 过拟合 vs 欠拟合

| 概念 | 描述 | 表现 |
|------|------|------|
| **欠拟合 (Underfitting)** | 模型太简单，无法捕捉数据的真实模式 | 训练误差高，测试误差高 |
| **适当拟合 (Good Fit)** | 模型复杂度与数据匹配 | 训练误差低，测试误差低 |
| **过拟合 (Overfitting)** | 模型过于复杂，"记住"了噪声 | 训练误差极低，测试误差高 |

> 💡 **核心原则**：模型的表达能力不应超过数据所能支撑的复杂度。一个通过所有数据点的高阶多项式看起来"完美"，但在新数据上的预测可能荒谬。

### 3.3 批判性思考

> 🧠 **为什么过拟合是有害的？** 我们建模的目标不是在训练数据上做到完美，而是在**未见过的数据**上做出准确预测。过拟合的模型本质上是在"背诵答案"而不是"理解规律"。

> 🧪 **实验建议**：在 notebook 中尝试将 `order` 从 1 改到 9，观察：
> 1. 多项式阶数从 1 → 3 → 9 时，拟合曲线的变化
> 2. 在高阶时，曲线在数据点附近剧烈振荡的现象
> 3. 思考：如果在 $x = 12$ 处做预测，哪个模型更可靠？

---

## 4. 正则化 (Regularization)

### 🎓 教学目标
掌握 L2 正则化（Ridge 回归）的数学原理和直觉，理解为什么正则化能有效缓解过拟合。

### 4.1 为什么需要正则化？

当数据中存在**噪声**或**异常点 (outliers)** 时，模型参数可能被极端值"拉偏"：

- 少数异常数据点可能导致某些参数被赋予**极大的绝对值**
- 这使得模型对噪声过度敏感，泛化能力下降

> 💡 **直觉**：如果我们知道真实参数应该大致在**同一数量级**，那么可以"鼓励"模型让参数保持较小的值。

### 4.2 L2 正则化 (L2 Regularization)

在损失函数中加入一个**L2 惩罚项**：

$$
\boxed{\mathcal{L}(w) = \underbrace{\sum_{i=1}^{n} (y^i - w x^i)^2}_{\text{数据拟合项}} + \underbrace{\lambda \sum_{j=0}^{d} w_j^2}_{\text{L2 惩罚项}}}
$$

其中：
- 第一项是标准的 **MSE 损失**，衡量模型对数据的拟合程度
- 第二项是参数的 **L2 范数的平方**，惩罚过大的参数值
- $\lambda \geq 0$ 是**正则化强度**，控制惩罚的力度

> 🧠 **为什么叫"L2"？** 因为惩罚项是参数向量的 L2 范数：$\|\mathbf{w}\|_2^2 = \sum_j w_j^2$。

### 4.3 Ridge 回归 (Ridge Regression)

加入 L2 正则化的线性回归被称为 **Ridge 回归**。

#### 几何直觉

在参数空间中：
- **MSE 损失**的等高线是以最优解为中心的椭圆
- **L2 惩罚**的等高线是以原点为中心的圆

Ridge 回归的解是两组等高线的**折中点**——它不会恰好在 MSE 的最优解上，但参数值更小、更稳定。

```
MSE 最优解 (红色)    ●─────────→ Ridge 解 (绿色) ←──── L2 中心 (蓝色, 原点)
参数大，拟合好          参数适中，泛化好              参数为 0，不拟合
```

### 4.4 正则化强度 $\lambda$ 的影响

| $\lambda$ 值 | 效果 | 风险 |
|---------------|------|------|
| $\lambda = 0$ | 标准线性回归，无正则化 | 可能过拟合 |
| $\lambda$ 适中 | 参数被适度压缩，泛化能力好 | 需要调参 |
| $\lambda \to \infty$ | 所有参数趋向于 0，模型退化 | 严重欠拟合 |

> 🧪 **实验建议**：在 notebook 中分别设置 `lambda = 0`, `50`, `1000`，观察：
> 1. $\lambda = 0$ 时异常点如何拉偏回归线
> 2. $\lambda = 50$ 时回归线变得更"理性"
> 3. $\lambda = 1000$ 时回归线几乎变为水平线

### 4.5 Ridge 回归的矩阵闭式解

将 L2 正则化写入矩阵形式：

$$
L(w) = \|y - Xw\|^2 + \lambda \|w\|_2^2
$$

对 $w$ 求梯度：

$$
\nabla_w L = -2X^T(y - Xw) + 2\lambda w
$$

令梯度为零，求解：

$$
\begin{aligned}
0 &= -2X^T(y - Xw) + 2\lambda w \\
X^T y &= X^T X w + \lambda w \\
X^T y &= (X^T X + \lambda I_d) w
\end{aligned}
$$

得到闭式解：

$$
\boxed{w = (X^T X + \lambda I_d)^{-1} X^T y}
$$

> 💡 **关键观察**：与标准线性回归 $w = (X^T X)^{-1} X^T y$ 对比，唯一的区别是在 $X^T X$ 上加了 $\lambda I_d$。

#### 🧠 为什么加 $\lambda I_d$ 是有益的？

1. **数值稳定性**：当 $X^T X$ 接近奇异（不可逆）时，加上 $\lambda I_d$ 使其变得正定，从而可逆
2. **参数缩减**：正则化将参数向原点"拉"，避免极端值
3. **偏差-方差权衡**：引入少量偏差 (bias)，换取大量方差 (variance) 的减少

### 4.6 代码实现

```python
import numpy as np
import torch

np.random.seed(42)
N = 10
xlims = [-10, 10]
x = torch.linspace(xlims[0], xlims[1], N)

def f(x):
    return -1 * x + 1

# 人为加入异常点
random_spikes = np.zeros(N)
random_spikes[1] = 35   # 异常高的点
random_spikes[7] = 55   # 异常高的点
t = f(x) + np.random.normal(0, 0.5, size=len(x)) + random_spikes

order = 1
X = np.ones(N)
for i in range(order):
    XC = x ** (i + 1)
    X = np.column_stack((X, XC))

# 改变 lambda 观察效果
lambdaa = 50  # 尝试 0, 50, 1000
w = np.matmul(
    np.matmul(
        np.linalg.inv(np.matmul(X.transpose(), X)
                      + lambdaa * np.identity(order + 1)),
        X.transpose()),
    t)
```

> 🚀 **工业实践**：
> - 在 scikit-learn 中，Ridge 回归直接用 `sklearn.linear_model.Ridge(alpha=lambda_value)`
> - $\lambda$ 的选择通常通过**交叉验证 (Cross-Validation)** 来确定
> - 除了 L2 正则化，还有 **L1 正则化** (Lasso)，它倾向于产生稀疏解（部分参数为 0），具有**特征选择**的效果

---

## 5. 总结与展望

### ✅ 本讲要点

1. **多参数线性回归**：从单变量到多变量的自然扩展，矩阵解形式不变
2. **多项式回归**：通过特征映射 $\phi(x)$ 将非线性问题转化为线性问题
3. **过拟合警告**：高阶多项式虽能完美拟合训练数据，但泛化能力可能很差
4. **L2 正则化 (Ridge 回归)**：通过 $\lambda \|\mathbf{w}\|_2^2$ 惩罚项约束参数大小
5. **Ridge 闭式解**：$w = (X^T X + \lambda I_d)^{-1} X^T y$，仅比标准解多了 $\lambda I$

### 🔮 预告

> 下一讲将讨论**线性分类 (Linear Classification)**——从回归连续值转向预测离散类别，包括分类器的基本概念、支持向量机 (SVM) 和逻辑回归 (Logistic Regression)！

### 🧪 建议实验

1. 修改多项式阶数 `order`（从 1 到 9），观察拟合效果和过拟合
2. 在正则化代码中调整 `lambdaa` 值（0, 10, 50, 100, 1000），体会正则化的作用
3. 尝试对加州房价数据集使用闭式解和梯度下降，对比结果
4. **挑战**：尝试实现 L1 正则化 (Lasso)，观察它与 L2 的区别

---

## 📚 关键术语表

| 英文 | 中文 | 定义 |
|------|------|------|
| Simple Linear Regression | 简单线性回归 | 只有一个输入变量的线性回归 |
| Multiple Linear Regression | 多参数线性回归 | 有多个输入变量的线性回归 |
| Polynomial Regression | 多项式回归 | 使用多项式特征进行回归 |
| Feature Map | 特征映射 | 将原始输入变换到新的特征空间的函数 |
| Vandermonde Matrix | Vandermonde 矩阵 | 多项式回归中的设计矩阵 |
| Overfitting | 过拟合 | 模型在训练数据上表现好但泛化差 |
| Underfitting | 欠拟合 | 模型过于简单，连训练数据都拟合不好 |
| Regularization | 正则化 | 在损失函数中加入惩罚项以控制复杂度 |
| L2 Regularization | L2 正则化 | 使用参数的 L2 范数平方作为惩罚项 |
| Ridge Regression | 岭回归 | 带 L2 正则化的线性回归 |
| Regularization Strength | 正则化强度 | 控制惩罚项权重的超参数 $\lambda$ |
| Bias-Variance Tradeoff | 偏差-方差权衡 | 模型复杂度的增加降低偏差但增加方差 |

## 📖 参考资料

1. Roger Grosse CSC321 lectures - https://www.cs.toronto.edu/~rgrosse/courses/csc321_2018/
2. Friendly ML Tutorial - Linear regression with regularization - https://aunnnn.github.io/ml-tutorial/html/blog_content/linear_regression/linear_regression_regularized.html

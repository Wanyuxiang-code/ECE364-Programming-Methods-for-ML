# Lecture 9 - 分类与逻辑回归

> **ECE364 - Programming Methods for Machine Learning**  
> **讲师**: Nickvash Kani

---

## 📋 本节概要

| 主题 | 核心内容 |
|------|----------|
| **分类问题概述** | 从回归到分类——预测离散类别 |
| **二元线性分类** | 最简单的分类模型及其简化 |
| **布尔函数与线性可分性** | NOT, AND, XOR 与分类的局限 |
| **线性分类的缺陷** | 为什么更多数据反而会"毁掉"分类器 |
| **支持向量机 (SVM)** | Hinge Loss 与最大间隔分类 |
| **逻辑回归** | Sigmoid 函数、极大似然估计与负对数似然 |

---

## 1. 从回归到分类

### 🎓 教学目标
理解分类问题与回归问题的根本区别，认识到为什么分类问题需要不同的模型和损失函数。

### 1.1 为什么需要分类？

在前几讲中，我们学习了**线性回归**——拟合一个线性模型来预测**连续值** (continuous values)，例如房价、温度等。

但现实中大量问题涉及**离散类别** (discrete categories)：
- 邮件是 **垃圾邮件** 还是 **正常邮件**？
- 肿瘤是 **良性** 还是 **恶性**？
- 图片中是 **猫** 还是 **狗**？

这些都不是连续变量，无法直接用线性回归来拟合。我们需要的是能预测**分类标签**的模型。

> 💡 **关键区别**：回归预测的是 $y \in \mathbb{R}$（连续值），分类预测的是 $y \in \{0, 1\}$ 或 $y \in \{-1, 1\}$（离散标签）。

---

## 2. 二元线性分类 (Binary Linear Classification)

### 🎓 教学目标
掌握二元线性分类器的数学形式，理解如何通过简化消除偏置和阈值。

### 2.1 基本模型

一个**二元线性分类器**的工作方式是：

1. **计算线性得分**：

$$
z = \mathbf{w}^T \mathbf{x} + b
$$

2. **通过阈值判定类别**：

$$
y = \begin{cases}
1 & \text{if } z \geq r \\
0 & \text{if } z < r
\end{cases}
$$

其中：
- $\mathbf{w}$ 是权重向量
- $b$ 是偏置 (bias)
- $r$ 是阈值 (threshold)
- **正例** (positive examples)：标签 $t = 1$
- **负例** (negative examples)：标签 $t = 0$

### 2.2 简化模型

#### 消除阈值

注意到：
$$
\mathbf{w}^T \mathbf{x} + b \geq r \Longleftrightarrow \mathbf{w}^T \mathbf{x} + (b - r) \geq 0
$$

令 $b' = b - r$，则可以**不失一般性地** (WLOG) 假设阈值 $r = 0$。

#### 消除偏置

添加一个恒为 1 的**虚拟特征** $x_0 = 1$，则权重 $w_0$ 自然扮演偏置的角色。

#### 最终简化形式

$$
z = \mathbf{w}^T \mathbf{x}
$$

$$
y = \begin{cases}
1 & \text{if } z \geq 0 \\
0 & \text{if } z < 0
\end{cases}
= H(z)
$$

其中 $H(z)$ 是 **Heaviside 阶跃函数**。类似于 $\text{sign}(z)$ 函数（在 $\{-1, 1\}$ 之间跳变）。

> 🧠 **几何直觉**：线性分类器本质上是在特征空间中找一个**超平面** (hyperplane) $\mathbf{w}^T \mathbf{x} = 0$，超平面一侧是正类，另一侧是负类。

---

## 3. 布尔函数与线性可分性

### 🎓 教学目标
通过简单的布尔函数示例，直观理解线性分类器的能力边界——什么问题它能解决，什么问题它不能解决。

### 3.1 NOT 函数

| $x_0$ | $x_1$ | $t$ |
|:------:|:------:|:---:|
| 1 | 0 | 1 |
| 1 | 1 | 0 |

需要满足：$b > 0$ 且 $b + w < 0$

**解**：$b = 1, \quad w = -2$

✅ **线性可分**——一个简单的线性分类器就能实现 NOT。

### 3.2 AND 函数

| $x_0$ | $x_1$ | $x_2$ | $t$ |
|:------:|:------:|:------:|:---:|
| 1 | 0 | 0 | 0 |
| 1 | 0 | 1 | 0 |
| 1 | 1 | 0 | 0 |
| 1 | 1 | 1 | 1 |

需要满足的约束：
$$
\begin{aligned}
b &< 0 \\
b + w_2 &< 0 \\
b + w_1 &< 0 \\
b + w_1 + w_2 &> 0
\end{aligned}
$$

**解**：$b = -1.5, \quad w_1 = 1, \quad w_2 = 1$

✅ **线性可分**——AND 函数可以被一条直线分开。

### 3.3 XOR 函数 ⚠️

| $x_0$ | $x_1$ | $x_2$ | $t$ |
|:------:|:------:|:------:|:---:|
| 1 | 0 | 0 | 0 |
| 1 | 0 | 1 | 1 |
| 1 | 1 | 0 | 1 |
| 1 | 1 | 1 | 0 |

❌ **XOR 不是线性可分的！** 无论你怎么画，都不可能用一条直线将 XOR 的输出分开。

> 🧠 **历史意义**：1969 年 Minsky 和 Papert 在《Perceptrons》一书中证明了单层感知器无法解决 XOR 问题，这直接导致了第一次 AI 寒冬。直到多层感知器 (MLP) 和反向传播的出现，才突破了这一限制。

### 3.4 特征映射拯救 XOR

虽然 XOR 在原始特征空间中不可分，但通过巧妙的**特征映射**可以变得可分：

$$
\phi(\mathbf{x}) = \begin{pmatrix} x_1 \\ x_2 \\ x_1 x_2 \end{pmatrix}
$$

| $x_1$ | $x_2$ | $\phi_1$ | $\phi_2$ | $\phi_3 = x_1 x_2$ | $t$ |
|:------:|:------:|:--------:|:--------:|:-------------------:|:---:|
| 0 | 0 | 0 | 0 | 0 | 0 |
| 0 | 1 | 0 | 1 | 0 | 1 |
| 1 | 0 | 1 | 0 | 0 | 1 |
| 1 | 1 | 1 | 1 | 1 | 0 |

在增强的特征空间中，XOR **变得线性可分了**！

> 💡 **与多项式回归的联系**：这与上一讲中的多项式特征映射 $\phi(x) = [1, x, x^2, x^3]^T$ 思想完全一致——通过扩展特征空间来"线性化"非线性问题。

> ⚠️ **但是**：并不是所有函数都能通过手工特征映射变得线性可分。这也是为什么后来发展出了**核方法 (Kernel Methods)** 和**深度学习**。

---

## 4. 线性分类器的缺陷

### 🎓 教学目标
通过一个"更多数据反而让模型变差"的反直觉例子，深刻理解为什么直接用线性回归做分类是有问题的。

### 4.1 用线性回归做分类

我们可以尝试直接用线性回归的闭式解来做分类：

$$
w = (X X^T)^{-1} X y
$$

然后用 $\text{sign}(w^T x)$ 来做预测。

```python
import torch

# 生成两类数据
x1 = torch.cat([0.5 * torch.randn((100,)) - 2,
                0.5 * torch.randn((100,)) + 2], dim=0)
y = torch.cat([-torch.ones(100, 1),
                torch.ones(100, 1)], dim=0)

# 线性回归闭式解
XT = torch.cat([x1.unsqueeze(0),
                torch.ones_like(x1).unsqueeze(0)], dim=0).t()
w = torch.inverse(XT.t() @ XT) @ XT.t() @ y

# 分类决策
regressionoutput = XT_new @ w
clfoutput = torch.sign(regressionoutput)
```

初始数据上效果还不错——回归线穿过两类数据中间，$\text{sign}$ 函数产生了合理的分类边界。

### 4.2 问题出现：更多数据 → 更差的结果！

当我们添加**更多远离边界的正例**数据时：

```python
# 增加远处的正类数据
x1_new = torch.cat([x1, 0.5 * torch.randn((100,)) + 10], dim=0)
y_new = torch.cat([y, torch.ones(100, 1)], dim=0)

# 重新拟合
XT_new = torch.cat([x1_new.unsqueeze(0),
                    torch.ones_like(x1_new).unsqueeze(0)], dim=0).t()
w_new = torch.inverse(XT_new.t() @ XT_new) @ XT_new.t() @ y_new
```

> ⚠️ **反直觉结果**：新模型的分类效果**更差了**！虽然新增的数据都是很明确的正例，但它们"拉"动了回归线，导致原本正确分类的点被错误分类。

### 4.3 根本原因

**线性回归做分类的核心问题**：

1. **所有点同等贡献**：回归试图让回归线尽量**靠近所有点**，无论这些点是否已经被正确分类
2. **远离边界的点不应影响边界**：一个远在正类区域深处的点，不应该影响分类边界的位置
3. **回归优化的是连续误差**：而分类真正关心的只是**正确/错误**，不是"离标签有多远"

> 🧠 **关键教训**：回归 ≠ 分类。我们需要专门为分类设计的损失函数和模型！

---

## 5. 支持向量机 (Support Vector Machines, SVM)

### 🎓 教学目标
理解 SVM 的核心思想——最大间隔分类，以及 Hinge Loss 的数学形式。

### 5.1 核心思想

上一节暴露的问题是：**所有数据点都平等地影响分类边界**。SVM 的解决思路是：

> **只关心离边界最近的点（支持向量），忽略已经被正确分类且远离边界的点。**

### 5.2 数学形式

对于每个训练样本 $(x^{(i)}, t^{(i)})$，其中 $t^{(i)} \in \{-1, +1\}$：

- **正确分类**：$t^{(i)} \cdot W x^{(i)} > 1$（在间隔之外）
- **错误分类或在间隔内**：$t^{(i)} \cdot W x^{(i)} < 1$

利用标签 $t^{(i)}$ 的符号，统一表达：

$$
1 - t^{(i)} \cdot W x^{(i)} < 0 \quad \text{（希望成立）}
$$

### 5.3 Hinge Loss（铰链损失）

如果已经正确分类且在间隔外（$t^{(i)} \cdot W x^{(i)} > 1$），**损失为 0**——"够了就别管了"。

$$
\text{Hinge Loss} = \max\left(0, 1 - t^{(i)} \cdot W x^{(i)}\right)
$$

```mermaid
graph LR
    A["t·Wx > 1<br>正确且在间隔外"] -->|损失 = 0| C[不用管]
    B["t·Wx < 1<br>在间隔内或错误"] -->|损失 > 0| D[需要优化]
```

### 5.4 最大间隔 (Maximum Margin)

SVM 还有一个目标：**最大化决策边界两侧的间隔宽度**。

间隔的几何推导：
- 正类边界：$W x_1 = 1$
- 负类边界：$W x_2 = -1$
- 两条边界的距离：$\frac{2}{\|W\|}$

**最大化间隔** $\frac{2}{\|W\|}$ 等价于**最小化** $\frac{\|W\|}{2}$。

### 5.5 完整 SVM 损失函数

$$
\boxed{\mathcal{L} = \underbrace{\frac{\|W[1:]\|}{2}}_{\text{最大化间隔}} + C \underbrace{\sum \max\left(0, 1 - t^{(i)} \cdot W x^{(i)}\right)^2}_{\text{Hinge Loss}}}
$$

其中：
- 第一项鼓励**大间隔**（参数小 → 间隔大）
- 第二项要求数据被**正确分类**
- $C > 0$ 是超参数，控制间隔和分类精度的**权衡**：
  - $C$ 大：更重视正确分类（间隔可以小一些）
  - $C$ 小：更重视大间隔（允许部分误分类）

> 💡 **与 Ridge 回归的联系**：注意第一项 $\frac{\|W\|}{2}$ 就是 L2 正则化！SVM 天然包含正则化思想。

### 5.6 代码实现

```python
import numpy as np
import torch
from sklearn.datasets import make_classification

np.random.seed(42)
xa, ta = make_classification(n_features=2, n_redundant=0,
                             random_state=25, n_informative=2,
                             n_clusters_per_class=2, n_classes=2)
# 将标签转为 {-1, +1}
for i in range(len(ta)):
    if ta[i] == 0: ta[i] = 1
    else: ta[i] = -1

x = torch.tensor(xa)
t = torch.tensor(ta, dtype=torch.float64)
X = torch.column_stack((torch.ones(x.shape[0]), x))

# 初始化参数
w_gd = torch.randn((3), requires_grad=True, dtype=torch.float64)

C = 500  # 分类惩罚系数
n_iter = 1000
alpha = 1e-6

for n in range(n_iter):
    error = torch.ones(X.shape[0]) - t * (X @ w_gd)
    loss_lin, q = torch.max(
        torch.column_stack((torch.zeros(X.shape[0]), error)), dim=1)
    loss = w_gd.t() @ w_gd + C * (loss_lin.t() @ loss_lin)
    loss.backward()
    with torch.no_grad():
        w_gd -= alpha * w_gd.grad
        w_gd.grad = None
```

> 🧠 **代码解析**：
> - `torch.max(..., 0)` 实现了 $\max(0, \cdot)$ 操作，即 Hinge Loss
> - `w_gd.t() @ w_gd` 是 $\|W\|^2$，正则化项
> - `C * (loss_lin.t() @ loss_lin)` 是分类损失

> 🚀 **工业实践**：在生产中，SVM 通常使用 `sklearn.svm.SVC`，它底层使用了高效的 libsvm 库。SVM 在高维、小样本数据上表现优异，至今仍在文本分类等任务中广泛使用。

---

## 6. 逻辑回归 (Logistic Regression)

### 🎓 教学目标
掌握逻辑回归的完整推导链——从 Sigmoid 函数到概率建模，到极大似然估计，到负对数似然损失，最终到梯度的计算。

### 6.1 动机：从硬决策到软概率

线性分类器和 SVM 给出的是**硬决策**——$+1$ 或 $-1$，没有"可能性"的概念。

> **核心想法**：如果我们能输出一个**概率**——"这个样本有 87% 的可能性是正类"，岂不是更好？

### 6.2 Sigmoid 函数

将线性得分 $z = \mathbf{w}^T \mathbf{x}$ 通过 **Sigmoid 函数** 映射到 $[0, 1]$ 区间：

$$
\boxed{\sigma(z) = \frac{1}{1 + \exp(-z)} \in [0, 1]}
$$

Sigmoid 函数的性质：
- 当 $z \to +\infty$ 时，$\sigma(z) \to 1$
- 当 $z \to -\infty$ 时，$\sigma(z) \to 0$
- 当 $z = 0$ 时，$\sigma(z) = 0.5$（决策边界）
- 关于 $(0, 0.5)$ **点对称**

### 6.3 概率建模

#### 目标

对于标签 $t^{(i)} \in \{-1, 1\}$：

- 当 $t^{(i)} = 1$ 时，我们希望 $\sigma(\mathbf{w}^T \mathbf{x}^{(i)})$ 尽可能**接近 1**
- 当 $t^{(i)} = -1$ 时，我们希望 $\sigma(\mathbf{w}^T \mathbf{x}^{(i)})$ 尽可能**接近 0**

#### 统一表达

注意到一个巧妙的数学性质：

$$
1 - \sigma(z) = 1 - \frac{1}{1 + \exp(-z)} = \frac{1}{1 + \exp(z)} = \sigma(-z)
$$

因此，两种情况可以统一为：

$$
\boxed{p(t^{(i)} | x^{(i)}) = \frac{1}{1 + \exp(-t^{(i)} \mathbf{w}^T \mathbf{x}^{(i)})}}
$$

无论 $t^{(i)}$ 是 $+1$ 还是 $-1$，我们都希望这个概率尽可能大。

### 6.4 极大似然估计 (Maximum Likelihood Estimation)

给定数据集 $\mathcal{D} = \{(x^{(i)}, t^{(i)})\}$，我们要找使所有数据的**联合概率**最大的参数 $w$：

$$
\arg\max_w \prod_{(x^{(i)}, t^{(i)}) \in \mathcal{D}} p(t^{(i)} | x^{(i)})
$$

> 🧠 **为什么用乘法？** 假设数据点之间**独立同分布 (i.i.d.)**，联合概率等于各点概率的乘积。

### 6.5 负对数似然 (Negative Log-Likelihood)

#### 第一步：取对数

对数是**单调递增**函数，不改变最优解：

$$
\arg\max_w \log \prod_{(x^{(i)}, t^{(i)}) \in \mathcal{D}} p(t^{(i)} | x^{(i)}) = \arg\max_w \sum_{i} \log p(t^{(i)} | x^{(i)})
$$

> 💡 **为什么取对数？** 乘法变加法，避免数值下溢（很多小于 1 的数相乘会趋向 0）。

#### 第二步：最大化 → 最小化

PyTorch 等框架习惯做**最小化**，所以取负号：

$$
\arg\min_w \sum_{i} -\log p(t^{(i)} | x^{(i)})
$$

#### 第三步：代入 Sigmoid

$$
\boxed{\mathcal{L}(w) = \sum_{(x^{(i)}, t^{(i)}) \in \mathcal{D}} \log\left(1 + \exp(-t^{(i)} \mathbf{w}^T \mathbf{x}^{(i)})\right)}
$$

这就是**逻辑回归的损失函数**——也叫**交叉熵损失 (Cross-Entropy Loss)** 的一种形式。

### 6.6 梯度推导

$$
\frac{\partial \mathcal{L}}{\partial w} = \sum_{(x^{(i)}, t^{(i)}) \in \mathcal{D}} \frac{\exp(-t^{(i)} \mathbf{w}^T \mathbf{x}^{(i)})}{1 + \exp(-t^{(i)} \mathbf{w}^T \mathbf{x}^{(i)})} \cdot (-t^{(i)} x^{(i)})
$$

推导过程使用了**链式法则 (Chain Rule)**：

1. 外层：$\frac{d}{du} \log(1 + e^u) = \frac{e^u}{1 + e^u}$
2. 内层：$\frac{d}{dw}(-t^{(i)} \mathbf{w}^T \mathbf{x}^{(i)}) = -t^{(i)} x^{(i)}$

> 💡 **注意**：逻辑回归的损失函数是**凸的**！这意味着梯度下降一定能找到全局最优解。

### 6.7 代码实现

```python
import torch
import numpy as np

xa = torch.cat([0.5 * torch.randn((100,)) - 2,
                0.5 * torch.randn((100,)) + 2], dim=0)
ta = torch.cat([-torch.ones(100, 1), torch.ones(100, 1)], dim=0)
x = torch.tensor(xa, dtype=torch.float64)
t = torch.tensor(ta, dtype=torch.float64)
X = torch.column_stack((torch.ones(x.shape[0]), x))

# 初始化参数
w_gd = torch.randn((2), requires_grad=True, dtype=torch.float64)

n_iter = 1000
alpha = 1e-3

for n in range(n_iter):
    # 逻辑回归损失 = 负对数似然
    loss = torch.sum(torch.log(1 + torch.exp(-(X @ w_gd) * t)))
    loss.backward()
    with torch.no_grad():
        w_gd -= alpha * w_gd.grad
        w_gd.grad = None
```

> 🧠 **代码关键行解读**：`torch.log(1 + torch.exp(-(X @ w_gd) * t))` 直接对应公式 $\log(1 + \exp(-t \cdot w^T x))$。PyTorch 的 autograd 自动计算梯度，无需手动实现复杂的导数。

### 6.8 可视化

```python
xx = torch.arange(min(x), max(x), 0.01)
yy = 1 / (1 + torch.exp(w1_vals[-1] * xx + b_vals[-1]))
ax.plot(xx, yy)  # Sigmoid 曲线
```

Sigmoid 曲线在两类数据之间平滑过渡，给出了每个点属于正类的**概率估计**。

---

## 7. 三种分类方法对比

| 特性 | 线性回归分类器 | SVM | 逻辑回归 |
|------|---------------|-----|----------|
| **损失函数** | MSE | Hinge Loss + L2 | 负对数似然 |
| **输出** | 连续值 → sign | 硬决策 ±1 | 概率 [0, 1] |
| **对远离边界的点** | 影响大 | 不影响（支持向量） | 影响小 |
| **概率解释** | ❌ 无 | ❌ 无 | ✅ 有 |
| **凸性** | ✅ 凸 | ✅ 凸 | ✅ 凸 |
| **更多数据的鲁棒性** | ❌ 可能变差 | ✅ 鲁棒 | ✅ 鲁棒 |

> 💡 **关键总结**：
> - **线性回归分类器**简单但有根本缺陷——不应在实际中使用
> - **SVM** 关注边界附近的点，生成最大间隔，适合结构化数据
> - **逻辑回归** 提供概率输出，是现代深度学习中分类层（Softmax）的基础

---

## 8. 总结与展望

### ✅ 本讲要点

1. **分类 ≠ 回归**：离散标签需要专门的模型和损失函数
2. **线性分类器**使用超平面 $\mathbf{w}^T \mathbf{x} = 0$ 分隔两类
3. **线性可分性**：NOT 和 AND 可分，XOR **不可分**（除非使用特征映射）
4. **线性回归做分类的缺陷**：远离边界的数据会错误影响决策边界
5. **SVM**：只关心边界附近的点，最大化间隔，使用 Hinge Loss
6. **逻辑回归**：通过 Sigmoid 输出概率，使用极大似然/负对数似然损失

### 🔮 预告

> 下一讲将继续深入分类和逻辑回归，讨论多分类问题和更复杂的决策边界！

### 🧪 建议实验

1. 修改 SVM 的 $C$ 值（尝试 1, 100, 500, 5000），观察间隔宽度和分类精度的变化
2. 在逻辑回归代码中增加训练迭代次数，观察 Sigmoid 曲线变得更"陡峭"
3. 手动实现 XOR 的特征映射，验证加入 $x_1 x_2$ 特征后分类正确
4. **挑战**：对比 SVM 和逻辑回归在相同数据上的决策边界形状

---

## 📚 关键术语表

| 英文 | 中文 | 定义 |
|------|------|------|
| Classification | 分类 | 预测离散类别标签的任务 |
| Binary Classification | 二元分类 | 只有两个类别的分类问题 |
| Linear Classifier | 线性分类器 | 使用线性函数作为决策函数的分类器 |
| Linearly Separable | 线性可分 | 存在一个超平面能完美分开两类的数据 |
| Heaviside Step Function | 阶跃函数 | 在 0 处从 0 跳变到 1 的函数 |
| Feature Map | 特征映射 | 将原始特征变换到新空间的函数 |
| Support Vector Machine | 支持向量机 | 基于最大间隔原理的分类算法 |
| Hinge Loss | 铰链损失 | $\max(0, 1 - t \cdot Wx)$，SVM 的损失函数 |
| Margin | 间隔 | 决策边界两侧的"安全区域"宽度 |
| Support Vectors | 支持向量 | 恰好落在间隔边界上的数据点 |
| Sigmoid Function | Sigmoid 函数 | $\sigma(z) = 1/(1+e^{-z})$，将实数映射到 (0,1) |
| Logistic Regression | 逻辑回归 | 使用 Sigmoid 输出概率的分类模型 |
| Maximum Likelihood | 极大似然 | 寻找使数据概率最大的参数的方法 |
| Negative Log-Likelihood | 负对数似然 | 极大似然的等价最小化形式 |
| Cross-Entropy Loss | 交叉熵损失 | 逻辑回归的损失函数 |

## 📖 参考资料

1. Roger Grosse CSC321 lectures - https://www.cs.toronto.edu/~rgrosse/courses/csc321_2018/
2. Marton Trencseni "SVM with PyTorch" - https://bytepawn.com/svm-with-pytorch.html

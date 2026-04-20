# Lecture 13 - 期中复习

> **ECE364 - Programming Methods for Machine Learning**  
> **讲师**: Nickvash Kani

---

## 📋 本节概要

| 主题 | 核心内容 |
|------|----------|
| **张量基础** | 数据类型、存储、视图、in-place 操作 |
| **切片与真值数组** | 高效数据提取技巧 |
| **线性代数** | 点积、矩阵运算、梯度、Jacobian |
| **微分与链式法则** | 多变量函数的求导 |
| **梯度下降与反向传播** | 计算图、前向/反向传播 |
| **线性回归** | 一维/多维、闭式解、变换 |
| **分类模型** | 线性分类、SVM、逻辑回归 |
| **PyTorch 工程** | `nn.Module`、优化器、`Dataset`、`DataLoader` |

---

## 1. PyTorch 基础：张量、存储与内存

### 🎓 教学目标
回顾 PyTorch 张量的核心概念——数据类型选择、内存模型、视图与 in-place 操作的区别。

### 1.1 核心概念总结

| 概念 | 要点 |
|------|------|
| **张量 (Tensor)** | PyTorch 的基本数据结构，用于存储和操作数据 |
| **数据类型** | 选择合适的 `dtype` 对内存效率至关重要 |
| **视图 (View)** | 与原张量共享底层存储的新张量对象 |
| **In-place 操作** | 以 `_` 结尾的操作，直接修改原张量，不分配新内存 |

### 1.2 典型考题：内存共享

```python
import torch
a = torch.zeros(3, 2)
b = a.cos_()    # in-place 操作
c = a + b       # 创建新张量
```

**问题 a**：`b` 与 `a` 是否共享同一存储？

```python
def same_storage(x, y):
    return x.storage().data_ptr() == y.storage().data_ptr()

print(same_storage(a, b))  # → True ✅
```

**`cos_()` 是 in-place 操作**（注意末尾的 `_`），它直接修改 `a` 的数据，`b` 是 `a` 的引用——两者指向**同一块内存**。

**问题 b**：`c` 与 `a` 是否共享同一存储？

```python
print(same_storage(a, c))  # → False ❌
```

**`a + b` 是普通操作**，它创建了一个**全新的张量**，分配了新的内存。

**问题 c**：`print(a, b, c)` 输出什么？

由于 `a.cos_()` 修改了 `a`（`cos(0) = 1`），且 `b` 与 `a` 共享内存：

| 变量 | 值 | 原因 |
|------|----|----|
| `a` | `[[1,1],[1,1],[1,1]]` | `cos_(0) = 1`，in-place 修改了 `a` |
| `b` | `[[1,1],[1,1],[1,1]]` | `b` 与 `a` 共享内存，值相同 |
| `c` | `[[2,2],[2,2],[2,2]]` | `c = a + b = 1 + 1 = 2`，新分配内存 |

> 🧠 **关键要点**：
> - In-place 操作（带 `_`）= 修改原始数据，不分配新内存
> - 普通操作 = 返回新张量，分配新内存
> - 这对于理解**自动微分中的 `requires_grad`** 和内存管理至关重要

---

## 2. 切片与真值数组 (Slicing & Truth Arrays)

### 🎓 教学目标
掌握高效的张量索引技巧——切片和布尔索引是数据预处理的核心工具。

### 2.1 切片操作

对于一个 $10 \times 10$ 的随机整数张量：

```python
a = torch.randint(low=-99, high=100, size=(10, 10))
```

**提取右上象限**（前 5 行，后 5 列）：

```python
d = a[0:5, 5:10]
# 等价于
d = a[:a.shape[0]//2, a.shape[1]//2:]
```

切片语法 `a[start:end, start:end]`：
- `0:5` → 行索引 0, 1, 2, 3, 4
- `5:10` → 列索引 5, 6, 7, 8, 9

### 2.2 真值数组 (Boolean Indexing)

**提取第三列中所有 4 的倍数**：

```python
# 方法 1：分步
e = a[:, 3]          # 取第 3 列（所有行）
i = e % 4 == 0       # 布尔真值数组
h = e[i]             # 用布尔数组索引

# 方法 2：一行搞定
h = a[:, 3][a[:, 3] % 4 == 0]
```

| 步骤 | 表达式 | 结果类型 |
|------|--------|---------|
| 取列 | `a[:, 3]` | 张量 `[10]` |
| 条件判断 | `e % 4 == 0` | 布尔张量 `[10]` |
| 布尔索引 | `e[i]` | 满足条件的元素 |

> 💡 **布尔索引 vs. 循环**：
> ```python
> # ❌ 低效的循环方式
> h = []
> for i in range(len(e)):
>     if e[i] % 4 == 0:
>         h.append(e[i])
> 
> # ✅ 高效的向量化方式
> h = e[e % 4 == 0]
> ```
> 布尔索引是**向量化操作**，在底层用 C/CUDA 实现，比 Python 循环快几个数量级。

---

## 3. 线性代数复习

### 🎓 教学目标
回顾与机器学习直接相关的线性代数概念——点积、矩阵运算、梯度和 Jacobian。

### 3.1 核心概念速览

| 操作 | 符号 | PyTorch 实现 |
|------|------|-------------|
| 点积 | $a \cdot b = a^\top b$ | `torch.dot(a, b)` 或 `a @ b` |
| 矩阵乘法 | $AB$ | `A @ B` 或 `torch.matmul(A, B)` |
| 元素乘法 | $A \odot B$ | `A * B` |
| 转置 | $A^\top$ | `A.T` 或 `A.t()` |
| 逆矩阵 | $A^{-1}$ | `torch.linalg.inv(A)` |
| L2 范数 | $\|x\|_2$ | `torch.norm(x)` |

### 3.2 标量函数的梯度

对于标量函数 $f: \mathbb{R}^n \to \mathbb{R}$，梯度 $\frac{\partial f}{\partial x}$ 的**形状与 $x$ 相同**：

$$
f(x, y, A) = y^\top A x \in \mathbb{R}, \quad x \in \mathbb{R}^n, y \in \mathbb{R}^n, A \in \mathbb{R}^{n \times n}
$$

$$
\frac{\partial f}{\partial x} = \begin{bmatrix} \frac{\partial f}{\partial x_1} & \frac{\partial f}{\partial x_2} & \cdots & \frac{\partial f}{\partial x_n} \end{bmatrix}^\top \in \mathbb{R}^n
$$

> 🧠 **黄金法则**：梯度的形状总是与参数的形状匹配。这在实际实现中尤为重要——如果 $\frac{\partial f}{\partial x}$ 和 $x$ 的形状不同，说明求导出了错。

### 3.3 向量函数的 Jacobian

对于向量函数 $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$，Jacobian 矩阵 $J \in \mathbb{R}^{m \times n}$：

$$
\mathbf{f}(x, A) = Ax \in \mathbb{R}^m, \quad x \in \mathbb{R}^n, A \in \mathbb{R}^{m \times n}
$$

$$
J = \frac{\partial \mathbf{f}}{\partial x} = \begin{bmatrix}
\frac{\partial f_1}{\partial x_1} & \frac{\partial f_1}{\partial x_2} & \cdots & \frac{\partial f_1}{\partial x_n}\\
\frac{\partial f_2}{\partial x_1} & \frac{\partial f_2}{\partial x_2} & \cdots & \frac{\partial f_2}{\partial x_n}\\
\vdots & \vdots & \ddots & \vdots\\
\frac{\partial f_m}{\partial x_1} & \frac{\partial f_m}{\partial x_2} & \cdots & \frac{\partial f_m}{\partial x_n}
\end{bmatrix} \in \mathbb{R}^{m \times n}
$$

### 3.4 例题：L2 范数的梯度

**问题**：设 $x \in \mathbb{R}^n$，$A \in \mathbb{R}^{m \times n}$，求 $\frac{\partial f}{\partial x}$，其中 $f(x) = \frac{1}{2}\|Ax\|_2^2$。

**方法一：链式法则 + Jacobian**

令 $y = Ax$：

$$
\frac{\partial f}{\partial x} = \frac{\partial f}{\partial y} \cdot \frac{\partial y}{\partial x}
$$

1. $f(y) = \frac{1}{2} y^\top y \implies \frac{\partial f}{\partial y} = y$
2. $y = Ax \implies J_y = \frac{\partial y}{\partial x} = A \in \mathbb{R}^{m \times n}$

因此：

$$
\frac{\partial f}{\partial x} = J_y^\top \frac{\partial f}{\partial y} = A^\top y = A^\top Ax
$$

**方法二：直接展开**

$$
f(x) = \frac{1}{2}(Ax)^\top(Ax)
$$

使用乘积法则：

$$
\frac{\partial f}{\partial x} = \frac{1}{2}\left(\frac{\partial (Ax)^\top}{\partial x}Ax + (Ax)^\top\frac{\partial (Ax)}{\partial x}\right) = A^\top Ax
$$

> ⚠️ **链式法则中的转置**：使用 Jacobian 做链式法则时要注意维度匹配。$J_y^\top \frac{\partial f}{\partial y}$ 给出 $\frac{\partial f}{\partial x} \in \mathbb{R}^n$，而 $\left(\frac{\partial f}{\partial y}\right)^\top J_y$ 给出行向量 $\in \mathbb{R}^{1 \times n}$。两者在数学上等价但形状不同。

$$
\boxed{\frac{\partial}{\partial x}\left(\frac{1}{2}\|Ax\|_2^2\right) = A^\top Ax}
$$

---

## 4. 梯度下降与反向传播

### 🎓 教学目标
回顾梯度下降的迭代更新公式、计算图的结构、以及反向传播算法的两阶段工作原理。

### 4.1 梯度下降

大多数实际问题无法通过令导数为零来找到闭式解，因此使用迭代优化：

$$
\boxed{x^{(k+1)} = x^{(k)} - \alpha \nabla f(x^{(k)})}
$$

| 概念 | 说明 |
|------|------|
| $x^{(k)}$ | 第 $k$ 步的参数值 |
| $\alpha$ | **学习率** (step size)——控制每步更新的幅度 |
| $\nabla f(x^{(k)})$ | 当前位置的梯度（最陡上升方向） |
| $-\nabla f$ | 负梯度 = **最陡下降方向** |

### 4.2 计算图 (Computational Graph)

自动微分引擎通过**有向无环图 (DAG)** 将复杂函数分解为简单操作：

- **节点**：中间变量 $w_i$
- **边**：基本运算（加、乘、cos、log 等）
- **叶节点**：输入变量
- **根节点**：目标函数值

### 4.3 反向传播的两阶段

| 阶段 | 操作 | 存储内容 |
|------|------|----------|
| **前向传播** | 从输入到输出依次计算 | **缓存**每个节点的中间值 |
| **反向传播** | 从输出到输入回传梯度 | 利用缓存值计算局部梯度 |

反向传播中，每个节点 $i$ 的**伴随量 (adjoint)** $\bar{w}_i = \frac{\partial f}{\partial w_i}$ 由链式法则给出：

$$
\boxed{\bar{w}_i = \sum_{j \in \text{successors}(i)} \bar{w}_j \cdot \frac{\partial w_j}{\partial w_i}}
$$

### 4.4 例题：反向传播实战

**函数**：$f(x, y) = 2\cos^2(xy) + \ln(\cos(xy))$

**步骤 b) 前向传播——计算图节点值**：

$$
\begin{aligned}
w_1 &= x & w_2 &= y\\
w_3 &= w_1 w_2 & w_4 &= \cos(w_3)\\
w_5 &= w_4^2 & w_6 &= 2w_5\\
w_7 &= \ln(w_4) & w_8 &= w_6 + w_7
\end{aligned}
$$

**步骤 c) 局部偏导数**：

$$
\begin{aligned}
\frac{\partial w_8}{\partial w_7} &= 1 & \frac{\partial w_8}{\partial w_6} &= 1\\
\frac{\partial w_7}{\partial w_4} &= \frac{1}{w_4} & \frac{\partial w_6}{\partial w_5} &= 2\\
\frac{\partial w_5}{\partial w_4} &= 2w_4 & \frac{\partial w_4}{\partial w_3} &= -\sin(w_3)\\
\frac{\partial w_3}{\partial w_2} &= w_1 & \frac{\partial w_3}{\partial w_1} &= w_2
\end{aligned}
$$

**步骤 d) 反向传播——计算伴随量**：

$$
\begin{aligned}
\bar{w}_8 &= 1 & \bar{w}_7 &= 1\\
\bar{w}_6 &= 1 & \bar{w}_5 &= 2\\
\bar{w}_4 &= \underbrace{\bar{w}_7 \cdot \frac{\partial w_7}{\partial w_4}}_{\frac{1}{w_4}} + \underbrace{\bar{w}_5 \cdot \frac{\partial w_5}{\partial w_4}}_{4w_4} &= \frac{1}{w_4} + 4w_4\\
\bar{w}_3 &= \bar{w}_4 \cdot \frac{\partial w_4}{\partial w_3} &= \left(\frac{1}{w_4} + 4w_4\right)(-\sin(w_3))\\
\bar{w}_1 &= \bar{w}_3 \cdot w_2 & \bar{w}_2 &= \bar{w}_3 \cdot w_1
\end{aligned}
$$

**验证**：代入 $w_3 = xy$，$w_4 = \cos(xy)$：

$$
\boxed{\begin{aligned}
\frac{\partial f}{\partial x} &= \bar{w}_1 = -4y\cos(xy)\sin(xy) - \frac{y\sin(xy)}{\cos(xy)}\\
\frac{\partial f}{\partial y} &= \bar{w}_2 = -4x\cos(xy)\sin(xy) - \frac{x\sin(xy)}{\cos(xy)}
\end{aligned}}
$$

> 🧠 **反向传播的核心**：每个节点只需要知道两件事：
> 1. 来自后继节点的伴随量 $\bar{w}_j$（"有多少误差传到我这里"）
> 2. 局部偏导 $\frac{\partial w_j}{\partial w_i}$（"我对后继节点的影响有多大"）
> 
> 两者相乘并求和——这就是链式法则的**局部性**，使得反向传播可以高效地一个节点一个节点地计算。

---

## 5. 线性回归

### 🎓 教学目标
回顾线性回归的一维/多维形式、闭式解，以及通过变换扩展到非线性回归。

### 5.1 一维线性回归

对于数据集 $\mathcal{D} = \{(x_i, t_i)\}_{i=1}^{N}$，最小化：

$$
\min_{w_1, w_0} \frac{1}{2}\sum_{i=1}^{N}(t_i - w_1 x_i - w_0)^2
$$

### 5.2 矩阵形式

$$
\min_{w} \frac{1}{2}\|\mathbf{X}^\top w - t\|_2^2
$$

其中：

$$
\mathbf{X}^\top = \begin{bmatrix}
x_1 & 1\\
x_2 & 1\\
\vdots & \vdots\\
x_N & 1
\end{bmatrix}
$$

### 5.3 闭式解（正规方程）

令梯度为零，得到闭式解：

$$
\boxed{w^* = (\mathbf{X}\mathbf{X}^\top)^{-1}\mathbf{X}t}
$$

### 5.4 变换扩展

通过输入变换 $\Phi(x)$，线性回归可以拟合非线性关系。例如三阶多项式回归：

$$
\min_{w_3, w_2, w_1, w_0} \frac{1}{2}\sum_{i=1}^{N}(t_i - w_3 x_i^3 - w_2 x_i^2 - w_1 x_i - w_0)^2
$$

闭式解变为：

$$
w^* = (\Phi\Phi^\top)^{-1}\Phi t
$$

> ⚠️ **维度陷阱**：当特征维度 $d > N$（样本数）时，$\mathbf{X}\mathbf{X}^\top$ 不可逆！这在高维问题中很常见，需要使用正则化（如岭回归）或伪逆来解决。

---

## 6. 分类模型

### 🎓 教学目标
系统回顾从简单线性分类器到逻辑回归再到多分类 Softmax 模型的演进脉络。

### 6.1 二元线性分类

$$
z = \mathbf{w}^\top \mathbf{x} + b
$$

$$
y = \begin{cases}
1 & \text{if } z \geq 0 \\
0 & \text{if } z < 0
\end{cases} = H(z)
$$

**问题**：Heaviside 阶跃函数不可微分，无法用梯度下降训练。

### 6.2 支持向量机 (SVM)

SVM 的核心思想：只关注**边界附近**的点（支持向量），最大化决策边界的**间隔 (margin)**。

$$
\mathcal{L} = \frac{|W_{[1:]}|}{2} + C\sum \max\left(0, t^{(i)} \cdot W x^{(i)}\right)^2
$$

| 项 | 作用 |
|----|------|
| $\frac{\|W\|}{2}$ | 最大化间隔（参数越小 → 间隔越大） |
| $C \sum \max(\cdot)^2$ | 分类误差惩罚 |
| $C$ | 权衡间隔大小与分类精度 |

### 6.3 逻辑回归

用 Sigmoid 替代阶跃函数，输出概率：

$$
f_\theta(x) = P(Y=1|x) = \frac{1}{1 + e^{-(w^\top x + b)}}
$$

使用**二元交叉熵 (BCE)** 作为损失函数：

$$
\mathcal{L}_{BCE} = -[t \log(f_\theta(x)) + (1-t)\log(1 - f_\theta(x))]
$$

### 6.4 多分类逻辑回归 (Softmax 回归)

将二元逻辑回归扩展到 $M$ 个类别：

$$
z = Wx + b = \begin{bmatrix}
w_1^\top\\
w_2^\top\\
\vdots\\
w_M^\top
\end{bmatrix} x + \begin{bmatrix}
b_1\\
b_2\\
\vdots\\
b_M
\end{bmatrix} = \begin{bmatrix}
z_1\\
z_2\\
\vdots\\
z_M
\end{bmatrix}
$$

用 **Softmax** 将 logits 转为概率：

$$
\text{softmax}(z)_k = P(\text{Class } y = k | x) = \frac{e^{z_k}}{\sum_{j=1}^{M} e^{z_j}}
$$

使用**多分类交叉熵**作为损失：

$$
\ell_{ce} = -\sum_{i=1}^{N} \log\left(f_{y_i}(x_i; \theta)\right)
$$

### 6.5 模型演进总结

```mermaid
graph LR
    A["线性分类<br>H(w·x+b)"] -->|"不可微"| B["SVM<br>max-margin"]
    A -->|"用 Sigmoid"| C["逻辑回归<br>σ(w·x+b)"]
    C -->|"扩展到多类"| D["Softmax 回归<br>softmax(Wx+b)"]
    B --> E["BCE / Hinge Loss"]
    C --> F["BCE Loss"]
    D --> G["Cross-Entropy Loss"]
```

---

## 7. PyTorch 工程实践

### 🎓 教学目标
回顾 PyTorch 的四大核心组件及其协作方式——`nn.Module`、优化器、`Dataset`、`DataLoader`。

### 7.1 `nn.Module` —— 模型基类

```python
import torch
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self):
        super().__init__()          # ⚠️ 必须调用！
        self.fc = nn.Linear(2, 3)   # 定义层

    def forward(self, x):
        return self.fc(x)           # 定义前向传播
```

**关键特性**：
- `super().__init__()` 初始化基类的参数管理机制
- `model.parameters()` 自动收集所有 `nn.Parameter`
- 调用 `model(x)` 而非 `model.forward(x)`

### 7.2 优化器

```python
optimizer = torch.optim.SGD(
    model.parameters(),  # 自动收集的参数
    lr=1e-2,
    momentum=0.99,
    weight_decay=1e-3
)
```

| 优化器 | 特点 |
|--------|------|
| `SGD` | 基础版，可加动量和权重衰减 |
| `Adam` | 自适应学习率，通常是安全的默认选择 |
| `RMSprop` | Adam 的前身 |

### 7.3 `Dataset` 类

```python
from torch.utils.data import Dataset

class MyDataset(Dataset):
    def __init__(self, ...):        # 加载/创建数据
        ...
    def __len__(self):              # 返回数据集大小
        return N
    def __getitem__(self, idx):     # 返回第 idx 个样本
        return x, y
```

**与 `nn.Module` 的区别**：`Dataset` **不需要** `super().__init__()`。

### 7.4 `DataLoader`

```python
from torch.utils.data import DataLoader, SubsetRandomSampler

train_loader = DataLoader(
    dataset,
    batch_size=16,
    sampler=SubsetRandomSampler(train_indices)
)
```

### 7.5 完整训练循环模板

```python
# ===== 准备 =====
model = MyModel()
criterion = nn.CrossEntropyLoss()          # 或 nn.BCELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.99)

# ===== 训练 =====
for epoch in range(n_epoch):
    for x_batch, y_batch in train_loader:
        optimizer.zero_grad()              # ① 清零梯度
        predictions = model(x_batch)       # ② 前向传播
        loss = criterion(predictions, y_batch)  # ③ 计算损失
        loss.backward()                    # ④ 反向传播
        optimizer.step()                   # ⑤ 更新参数

    # ===== 验证 =====
    with torch.no_grad():
        for x_val, y_val in val_loader:
            val_pred = model(x_val)
            # 计算验证指标...
```

### 7.6 训练循环核心步骤

```mermaid
graph TD
    A["① optimizer.zero_grad()<br>清零梯度"] --> B["② model(x_batch)<br>前向传播"]
    B --> C["③ criterion(pred, label)<br>计算损失"]
    C --> D["④ loss.backward()<br>反向传播"]
    D --> E["⑤ optimizer.step()<br>更新参数"]
    E --> A
```

> ⚠️ **最常见的错误清单**：
> 1. 忘记 `optimizer.zero_grad()` → 梯度累加，训练爆炸
> 2. 忘记 `super().__init__()` → 参数无法被收集
> 3. 在 `CrossEntropyLoss` 之前加了 Softmax → 双重 Softmax
> 4. `BCELoss` 接受概率，`CrossEntropyLoss` 接受 logits → 搞混会静默地训练失败
> 5. 验证时忘记 `torch.no_grad()` → 浪费内存

---

## 8. 完整实战示例

### 🎓 教学目标
将所有知识整合——一个端到端的二分类训练示例。

```python
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler

# ========== 模型 ==========
class LogisticRegression(nn.Module):
    def __init__(self, N):
        super().__init__()
        self.w = nn.Parameter(torch.ones(N))
        self.b = nn.Parameter(torch.zeros(1))
    def forward(self, x):
        return 1 / (1 + torch.exp(-(self.w @ x + self.b)))

# ========== 数据集 ==========
class TwoClassDataset(Dataset):
    def __init__(self, N, sigma):
        self.N = N
        self.sigma = sigma
        self.plus_class = self.sigma * torch.randn(N, 2) + torch.tensor([-1, 1])
        self.negative_class = self.sigma * torch.randn(N, 2) + torch.tensor([1, -1])
        self.data = torch.cat((self.plus_class, self.negative_class), dim=0)
        self.labels = torch.cat((torch.ones(self.N), torch.zeros(self.N)))
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

# ========== 精度计算 ==========
def model_accuracy(model, input_data, labels):
    predictions = model(input_data.unsqueeze(-1)).squeeze(-1)
    positive_preds = predictions >= 0.5
    negative_preds = predictions < 0.5
    n_correct = torch.sum(positive_preds * labels) + torch.sum(negative_preds * (1 - labels))
    return n_correct

# ========== 数据准备 ==========
dataset = TwoClassDataset(N=100, sigma=1.5)
N_train, N_val, N_test = 60, 20, 20
indices = np.arange(len(dataset))
np.random.shuffle(indices)

train_loader = DataLoader(dataset, batch_size=8,
                          sampler=SubsetRandomSampler(indices[:N_train]))
val_loader   = DataLoader(dataset, batch_size=8,
                          sampler=SubsetRandomSampler(indices[N_train:N_train+N_val]))

# ========== 训练 ==========
model = LogisticRegression(2)
criterion = nn.BCELoss(reduction='mean')
optimizer = torch.optim.SGD(model.parameters(), lr=1e-2, 
                            momentum=0.99, weight_decay=1e-3)

n_epoch = 100
loss_values, train_accuracies, val_accuracies = [], [], []

for n in range(n_epoch):
    epoch_loss, epoch_acc = 0, 0
    for x_batch, y_batch in train_loader:
        optimizer.zero_grad()
        predictions = model(x_batch.unsqueeze(-1)).squeeze(-1)
        loss = criterion(predictions, y_batch)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        epoch_acc += model_accuracy(model, x_batch, y_batch)
    
    loss_values.append(epoch_loss / len(train_loader))
    train_accuracies.append(epoch_acc / N_train)
    
    val_acc = 0
    for x_batch, y_batch in val_loader:
        with torch.no_grad():
            val_acc += model_accuracy(model, x_batch, y_batch)
    val_accuracies.append(val_acc / N_val)
```

---

## 9. 总结与考试建议

### ✅ 全课程核心知识点

| 模块 | 关键概念 | 重点 |
|------|----------|------|
| **张量** | 存储、视图、in-place、数据类型 | 理解内存共享机制 |
| **索引** | 切片、真值数组、fancy indexing | 向量化思维 |
| **线性代数** | 矩阵运算、梯度、Jacobian | 维度匹配法则 |
| **微分** | 链式法则、偏导数 | 计算图的局部性 |
| **梯度下降** | 学习率、收敛、局部最小值 | SGD 与全批量的区别 |
| **反向传播** | 前向/反向传播、伴随量 | 手动计算计算图 |
| **线性回归** | 闭式解、多维、变换 | 正规方程推导 |
| **分类** | SVM、逻辑回归、Softmax | 损失函数的选择 |
| **PyTorch** | Module、优化器、Dataset、DataLoader | 训练循环五步法 |

### 📝 考试策略

1. **手动反向传播**：熟练画计算图、写节点值、算局部导数、反向传播伴随量
2. **矩阵求导**：牢记 $\frac{\partial (Ax)}{\partial x} = A$，$\frac{\partial (x^\top A x)}{\partial x} = (A + A^\top)x$
3. **PyTorch 代码**：能手写训练循环，理解每一行的作用
4. **概念辨析**：`BCELoss` vs. `CrossEntropyLoss`、`forward` vs. `__call__`、`Dataset` vs. `DataLoader`
5. **调试能力**：给出有 bug 的代码，找出问题所在

> 💡 **复习建议**：所有讲座和作业中出现过的内容都可能成为考试题目。重点复习讲座代码和作业实现，确保能够独立写出完整的训练循环。

---

## 📚 关键术语速查表

| 英文 | 中文 | 考试重点 |
|------|------|---------|
| Tensor | 张量 | 存储与视图 |
| In-place Operation | 原地操作 | 带 `_` 后缀，共享内存 |
| Truth Array | 真值数组 | 布尔索引 |
| Gradient | 梯度 | 标量函数对向量的偏导 |
| Jacobian | 雅可比矩阵 | 向量函数的偏导矩阵 |
| Chain Rule | 链式法则 | 反向传播的数学基础 |
| Computational Graph | 计算图 | 有向无环图 (DAG) |
| Adjoint | 伴随量 | $\bar{w}_i = \frac{\partial f}{\partial w_i}$ |
| Gradient Descent | 梯度下降 | $x_{k+1} = x_k - \alpha \nabla f$ |
| SGD | 随机梯度下降 | mini-batch 上的梯度下降 |
| Normal Equation | 正规方程 | $w^* = (XX^\top)^{-1}Xt$ |
| Sigmoid | S 形函数 | $\sigma(z) = 1/(1+e^{-z})$ |
| Softmax | 归一化指数 | 多分类概率归一化 |
| Cross-Entropy | 交叉熵 | 分类的标准损失函数 |
| nn.Module | 模型基类 | `__init__` + `forward` |
| nn.Linear | 线性层 | $y = xW^\top + b$ |
| Dataset | 数据集 | `__len__` + `__getitem__` |
| DataLoader | 数据加载器 | batch + shuffle + sampler |
| Epoch | 训练轮次 | 遍历完整训练集一次 |
| Overfitting | 过拟合 | 训练好但泛化差 |
| Regularization | 正则化 | 防过拟合（L2 / weight decay） |

## 📖 参考资料

1. 全部授课幻灯片与 Jupyter Notebook
2. 全部课程作业
3. PyTorch 官方文档 - https://pytorch.org/docs/stable/
4. PyTorch 自动微分教程 - https://pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html

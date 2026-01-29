# Lecture 3 - Linear Algebra II 详细注释

本文档基于 LEARNING_GUIDE.md 的教学框架，对 ECE364 Lecture 3 进行详细的概念解释和注释。

---

## 📚 课程总览

**本节课主要内容：**
1. 更多矩阵操作 - 张量切片 (Tensor Slicing)
2. 广播机制 (Broadcasting)
3. 求解线性方程组 (Solving Systems of Linear Equations)
4. 矩阵微积分入门 - 雅可比矩阵 (Matrix Calculus & Jacobian)

**为什么这些内容重要？**
- 切片是数据预处理和特征工程的基础操作
- 广播机制让批量计算更高效，是 PyTorch 的核心特性
- 线性方程组求解是最小二乘法、回归分析的数学基础
- 雅可比矩阵是 **反向传播（Backpropagation）** 的数学基础

---

## Part 1: 张量切片 (Tensor Slicing)

### 🎓 教学目标（Pedagogical Intent）

**为什么教授要讲这个？**
- 机器学习中的数据通常是多维的（如图像是 `[batch, height, width, channels]`）
- 数据预处理、数据增强、特征提取都需要熟练掌握切片操作
- 理解多维索引是使用 PyTorch 的基本功

**核心要点：**
- 掌握 `[start:end:step]` 语法
- 理解多维张量的索引顺序
- 区分 `a[0]` 和 `a[0:1]` 的维度差异

---

### 🧠 概念深入：3D 张量的结构

#### 创建和理解 3D 张量

```python
import torch

a = torch.tensor([[[1, 2, 3, 4, 5, 6, 7, 8],
                   [10, 11, 12, 13, 14, 15, 16, 17]],
                    
                  [[71, 72, 73, 74, 75, 76, 77, 78],
                   [81, 82, 83, 84, 85, 86, 87, 88]]])

print(a.shape)  # torch.Size([2, 2, 8])
```

**形状解析 `[2, 2, 8]`：**

```
维度 0（最外层）: 2 个"平面"或"批次"
│
├── 平面 0: [[1, 2, 3, 4, 5, 6, 7, 8],
│            [10, 11, 12, 13, 14, 15, 16, 17]]
│
└── 平面 1: [[71, 72, 73, 74, 75, 76, 77, 78],
             [81, 82, 83, 84, 85, 86, 87, 88]]

维度 1（中间层）: 每个平面有 2 行
维度 2（最内层）: 每行有 8 个元素
```

**索引顺序：`a[平面, 行, 列]` 或 `a[batch, row, column]`**

---

### 🔍 切片语法详解

#### 基本语法：`[start:end:step]`

| 语法 | 含义 | 示例 |
|------|------|------|
| `a[i]` | 选择第 i 个元素（降维） | `a[0]` 取第一个平面，shape 减少 |
| `a[start:end]` | 从 start 到 end-1（保持维度） | `a[0:1]` 取索引 0，shape 保持 |
| `a[::step]` | 每隔 step 取一个 | `a[::2]` 取偶数索引 |
| `a[start:end:step]` | 组合使用 | `a[0:8:2]` → 索引 0,2,4,6 |

#### 关键区别：`a[0]` vs `a[0:1]`

```python
a = torch.tensor([[[1, 2, 3, 4, 5, 6, 7, 8],
                   [10, 11, 12, 13, 14, 15, 16, 17]],
                  [[71, 72, 73, 74, 75, 76, 77, 78],
                   [81, 82, 83, 84, 85, 86, 87, 88]]])

# 单索引 - 降维
b = a[0]
print(b.shape)  # torch.Size([2, 8]) ← 维度从 3D 变成 2D

# 切片 - 保持维度
c = a[0:1]
print(c.shape)  # torch.Size([1, 2, 8]) ← 仍然是 3D
```

**为什么这很重要？**
- 在神经网络中，batch 维度通常需要保持
- 某些操作要求输入维度一致

---

### 📋 切片示例详解

#### 示例 1：获取第一行的偶数索引元素

```python
print(a[0:1, 0:1, :8:2])
# 输出: tensor([[[1, 3, 5, 7]]])
# 解释:
#   0:1  → 第一个平面（保持维度）
#   0:1  → 第一行（保持维度）
#   :8:2 → 从索引 0 到 7，每隔 2 取一个 → [0,2,4,6]
```

#### 示例 2：获取子矩阵

```python
print(a[0:1, 0:2, :3])
# 输出: tensor([[[ 1,  2,  3],
#                [10, 11, 12]]])
# 解释:
#   0:1  → 第一个平面
#   0:2  → 前两行
#   :3   → 前三列
```

#### 示例 3：跨平面切片

```python
print(a[0:2, 1, 0:8])
# 输出: tensor([[10, 11, 12, 13, 14, 15, 16, 17],
#               [81, 82, 83, 84, 85, 86, 87, 88]])
# 形状: torch.Size([2, 8])
# 解释:
#   0:2 → 两个平面
#   1   → 每个平面的第二行（单索引，维度被压缩）
#   0:8 → 所有 8 列
```

---

### 🧪 动手实验

**挑战 1**：从张量中提取 `[72, 74, 76, 78]`（第二个平面的第一行的偶数索引元素）

```python
result = a[1, 0, 1::2]  # 从索引 1 开始，每隔 2 取一个
print(result)  # tensor([72, 74, 76, 78])
```

**挑战 2**：提取两个平面的右下角 2×2 子矩阵

```python
result = a[:, -2:, -2:]
print(result)
# tensor([[[  7,   8],
#          [ 16,  17]],
#         [[ 77,  78],
#          [ 87,  88]]])
```

---

## Part 2: 广播机制 (Broadcasting)

### 🎓 教学目标

**为什么教授要讲这个？**
- 广播是 NumPy/PyTorch 最强大但也最容易误解的特性
- 正确使用广播可以**避免写显式循环**，使代码更简洁且更快
- 广播机制在批量计算、特征标准化、注意力机制中广泛使用

**核心要点：**
- 理解广播规则（从右往左比较）
- 能够预测广播后的形状
- 识别不能广播的情况

---

### 🧠 概念深入：广播规则

#### 核心规则

**从右往左逐维比较，两个维度兼容当且仅当：**
1. 它们相等，或
2. 其中一个是 1

```
示例 1: 标量 + 向量
    1   (标量，维度为空，等价于 1)
  + [4] (向量，形状为 4)
  ─────
    [4] (结果形状为 4)

示例 2: 矩阵 + 向量
    (4, 3)  矩阵
  + (   3)  向量
  ─────────
    (4, 3)  结果（向量被广播到每一行）

示例 3: 列向量 + 行向量
    (3, 1)  列向量
  + (1, 3)  行向量
  ─────────
    (3, 3)  结果（外积的形式）
```

---

### 🔍 广播示例代码

#### 示例 1：标量 + 向量

```python
import numpy as np

a = np.array([1, 2, 3, 4])
b = a + 1  # 1 被广播成 [1, 1, 1, 1]

print(b)  # [2 3 4 5]
```

**图示：**
```
    1       →  [1, 1, 1, 1]  （被"拉伸"）
  + [1, 2, 3, 4]  [1, 2, 3, 4]
  ─────────────────────────────
  = [2, 3, 4, 5]
```

#### 示例 2：矩阵 × 向量（逐行广播）

```python
import torch

a = torch.arange(12).view(4, 3)  # shape: (4, 3)
b = torch.arange(3).view(1, 3)   # shape: (1, 3)

print(a)
# tensor([[ 0,  1,  2],
#         [ 3,  4,  5],
#         [ 6,  7,  8],
#         [ 9, 10, 11]])

print(b)
# tensor([[0, 1, 2]])

print(a * b)
# tensor([[ 0,  1,  4],
#         [ 0,  4, 10],
#         [ 0,  7, 16],
#         [ 0, 10, 22]])
```

**理解：**
- `b` 的形状是 `(1, 3)`
- 广播时，第一维从 1 被扩展到 4
- 每一行的 `[0, 1, 2]` 与 `a` 的对应行相乘

#### 示例 3：外积（列向量 + 行向量）

```python
import torch

a = torch.arange(2).view(-1, 1)  # shape: (2, 1) - 列向量
b = torch.arange(2).view(1, -1)  # shape: (1, 2) - 行向量

print(a)
# tensor([[0],
#         [1]])

print(b)
# tensor([[0, 1]])

print(a + b)
# tensor([[0, 1],
#         [1, 2]])
```

**广播过程：**
```
    a: (2, 1)     b: (1, 2)
    [[0],         [[0, 1]]
     [1]]
    
    广播后:
    a: [[0, 0],    b: [[0, 1],
        [1, 1]]        [0, 1]]
    
    相加:
       [[0, 1],
        [1, 2]]
```

---

### 🚨 不能广播的情况

```python
import torch

a = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]])  # shape: (2, 4)
b = torch.tensor([[0, 1, 2]])                    # shape: (1, 3)

print(a * b)
# RuntimeError: The size of tensor a (4) must match the size of tensor b (3) 
# at non-singleton dimension 1
```

**为什么出错？**
```
从右往左比较:
    a: (2, 4)
    b: (1, 3)
         ↑  ↑
         │  └─ 4 vs 3: 不相等，且都不是 1 → 不兼容！
         └──── 2 vs 1: 可以广播
```

---

### 🚀 深入与扩展：利用广播创建高维数组

```python
import torch

size = 10

a = torch.arange(size).view(-1, 1, 1, 1)  # Shape (10, 1, 1, 1)
b = torch.arange(size).view(1, -1, 1, 1)  # Shape (1, 10, 1, 1)
c = torch.arange(size).view(1, 1, -1, 1)  # Shape (1, 1, 10, 1)
d = torch.arange(size).view(1, 1, 1, -1)  # Shape (1, 1, 1, 10)

# 创建一个 4D 数组，每个元素的值是其索引的组合
z = a * 1000 + b * 100 + c * 10 + d
print(z.shape)  # torch.Size([10, 10, 10, 10])
print(z[1, 2, 3, 4])  # tensor(1234)
```

**应用场景：**
- 创建网格坐标（meshgrid）
- 位置编码（positional encoding）
- 高维特征组合

---

### 🧪 动手实验

**挑战：利用广播创建乘法表**

```python
row = torch.arange(1, 10).view(1, -1)  # [1, 9] - 行向量
col = torch.arange(1, 10).view(-1, 1)  # [9, 1] - 列向量
multiplication_table = row * col        # [9, 9] 自动广播！

print(multiplication_table)
```

**预测结果**：一个 9×9 的乘法表，`table[i, j] = (i+1) * (j+1)`

---

## Part 3: 求解线性方程组

### 🎓 教学目标

**为什么教授要讲这个？**
- 线性方程组求解是机器学习的数学基础
- 最小二乘法、线性回归的核心就是求解 $Ax = b$
- 神经网络的前向传播本质上是一系列矩阵运算

**核心要点：**
- 将线性方程组转化为矩阵形式 $Ax = b$
- 使用 `torch.linalg.solve` 而非手动求逆
- 理解数值稳定性的重要性

---

### 🧠 概念深入：从方程到矩阵

#### 线性方程组的一般形式

$$\begin{array}{c}
a_{11}x_{1}+a_{12}x_{2}+\ldots+a_{1n}x_{n}=b_{1}\\
a_{21}x_{1}+a_{22}x_{2}+\ldots+a_{2n}x_{n}=b_{2}\\
\vdots\\
a_{m1}x_{1}+a_{m2}x_{2}+\ldots+a_{mn}x_{n}=b_{m}
\end{array}$$

#### 矩阵形式

$$Ax = b$$

其中：

$$A=\begin{bmatrix}a_{11} & a_{12} & \ldots & a_{1n}\\a_{21} & a_{22} & \vdots & a_{2n}\\\vdots & \vdots & \ddots & \vdots\\a_{m1} & a_{m2} & \ldots & a_{mn}\end{bmatrix}, \quad x=\begin{bmatrix}x_{1}\\x_{2}\\\vdots\\x_{n}\end{bmatrix}, \quad b=\begin{bmatrix}b_{1}\\b_{2}\\\vdots\\b_{m}\end{bmatrix}$$

#### 向量方程视角（重要的几何直觉）

$$x_{1}\begin{bmatrix}a_{11}\\a_{21}\\\vdots\\a_{m1}\end{bmatrix}+x_{2}\begin{bmatrix}a_{12}\\a_{22}\\\vdots\\a_{m2}\end{bmatrix}+\cdots+x_{n}\begin{bmatrix}a_{1n}\\a_{2n}\\\vdots\\a_{mn}\end{bmatrix}=\begin{bmatrix}b_{1}\\b_{2}\\\vdots\\b_{m}\end{bmatrix}$$

**解读**：我们在寻找一组权重 $(x_1, x_2, ..., x_n)$，使得矩阵 $A$ 的列向量的**线性组合**等于向量 $b$。

---

### 🔍 代码解析：求解线性方程组

#### 具体例子

给定方程组：
$$2x_1 + x_2 + x_3 = 4$$
$$x_1 + 3x_2 + 2x_3 = 5$$
$$x_1 = 6$$

转化为矩阵形式：

$$\begin{bmatrix} 2 & 1 & 1 \\ 1 & 3 & 2 \\ 1 & 0 & 0 \end{bmatrix} \begin{bmatrix} x_1 \\ x_2 \\ x_3 \end{bmatrix} = \begin{bmatrix} 4 \\ 5 \\ 6 \end{bmatrix}$$

#### 方法 1：使用逆矩阵（不推荐）

```python
import torch

A = torch.tensor([[2, 1, 1], [1, 3, 2], [1, 0, 0]], dtype=float)
b = torch.tensor([4, 5, 6], dtype=float)

A_inv = A.inverse()
x = A_inv @ b

print(x)  # tensor([  6.0000,  15.0000, -23.0000], dtype=torch.float64)
```

#### 方法 2：使用 `torch.linalg.solve`（推荐）

```python
x = torch.linalg.solve(A, b)
print(x)  # tensor([  6.0000,  15.0000, -23.0000], dtype=torch.float64)
```

---

### 🚀 为什么用 `torch.linalg.solve` 而不是 `A.inverse() @ b`？

| 方面 | `A.inverse() @ b` | `torch.linalg.solve(A, b)` |
|------|-------------------|---------------------------|
| **数值稳定性** | ❌ 对病态矩阵误差放大 | ✅ 使用 LU 分解，更稳定 |
| **计算复杂度** | $O(n^3) + O(n^2)$ | $O(n^3)$（但常数更小） |
| **内存使用** | 需要存储 $n \times n$ 逆矩阵 | 不需要存储逆矩阵 |

#### 性能对比实验

```python
import torch
import time

n = 1000
A = torch.randn(n, n)
A = A @ A.T + n * torch.eye(n)  # 确保可逆
B = torch.randn(n)

# 方法 1: torch.linalg.solve
start = time.time()
x_solve = torch.linalg.solve(A, B)
time_solve = time.time() - start

# 方法 2: 逆矩阵
start = time.time()
A_inv = torch.linalg.inv(A)
x_inv = A_inv @ B
time_inv = time.time() - start

print(f"torch.linalg.solve: {time_solve:.6f} 秒")
print(f"inverse + multiply: {time_inv:.6f} 秒")
```

**典型结果：**
```
torch.linalg.solve: 0.012212 秒
inverse + multiply: 0.016959 秒
```

**结论**：`torch.linalg.solve` 大约快 30-40%！

---

### 🧪 动手实验

**验证解的正确性：**

```python
A = torch.tensor([[2, 1, 1], [1, 3, 2], [1, 0, 0]], dtype=float)
b = torch.tensor([4, 5, 6], dtype=float)
x = torch.linalg.solve(A, b)

# 验证: A @ x 应该等于 b
print(torch.allclose(A @ x, b))  # True

# 代入原方程验证
print(f"2*{x[0]:.0f} + {x[1]:.0f} + {x[2]:.0f} = {2*x[0] + x[1] + x[2]:.0f}")  # = 4
print(f"{x[0]:.0f} + 3*{x[1]:.0f} + 2*{x[2]:.0f} = {x[0] + 3*x[1] + 2*x[2]:.0f}")  # = 5
print(f"{x[0]:.0f} = {x[0]:.0f}")  # = 6
```

---

## Part 4: 矩阵微积分与雅可比矩阵

### 🎓 教学目标

**为什么教授要讲这个？**
- 这是 **反向传播（Backpropagation）** 的数学基础！
- 理解多变量函数的导数才能理解神经网络如何学习
- 为下周的自动微分课程做铺垫

**核心要点：**
- 偏导数与梯度向量
- 雅可比矩阵的定义和计算
- 两个重要的矩阵微积分公式

---

### 🧠 概念深入：从标量到向量的导数

#### 回顾：单变量函数的导数

$$\frac{df}{dx} = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$$

#### 多变量函数：偏导数与梯度

对于 $f(x, y) = 3x^2y$，我们需要分别考虑对 $x$ 和 $y$ 的变化率。

**偏导数：**
- $\frac{\partial f}{\partial x} = 6xy$ （把 $y$ 当常数）
- $\frac{\partial f}{\partial y} = 3x^2$ （把 $x$ 当常数）

**梯度向量：**
$$\nabla f(x,y) = \left[ \frac{\partial f}{\partial x}, \frac{\partial f}{\partial y} \right] = [6xy, 3x^2]$$

---

### 📐 雅可比矩阵的定义

#### 从梯度到雅可比

当我们有**多个函数**时，可以将它们的梯度堆叠成矩阵。

给定两个函数：
- $f_0(x_0, x_1) = 3x_0^2 x_1$
- $f_1(x_0, x_1) = 2x_0 + x_1^8$

**雅可比矩阵 $J$：**

$$J = \begin{bmatrix} \nabla f_0 \\ \nabla f_1 \end{bmatrix} = \begin{bmatrix} \frac{\partial f_0}{\partial x_0} & \frac{\partial f_0}{\partial x_1} \\ \frac{\partial f_1}{\partial x_0} & \frac{\partial f_1}{\partial x_1} \end{bmatrix} = \begin{bmatrix} 6x_0x_1 & 3x_0^2 \\ 2 & 8x_1^7 \end{bmatrix}$$

**在点 $(x_0, x_1) = (1, 1)$ 处：**

$$J = \begin{bmatrix} 6 & 3 \\ 2 & 8 \end{bmatrix}$$

#### 一般定义

对于函数 $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$，雅可比矩阵是 $m \times n$ 矩阵：

$$J = \begin{bmatrix} \frac{\partial f_1}{\partial x_1} & \frac{\partial f_1}{\partial x_2} & \cdots & \frac{\partial f_1}{\partial x_n} \\ \frac{\partial f_2}{\partial x_1} & \frac{\partial f_2}{\partial x_2} & \cdots & \frac{\partial f_2}{\partial x_n} \\ \vdots & \vdots & \ddots & \vdots \\ \frac{\partial f_m}{\partial x_1} & \frac{\partial f_m}{\partial x_2} & \cdots & \frac{\partial f_m}{\partial x_n} \end{bmatrix}$$

**直觉理解：**
- 第 $i$ 行：第 $i$ 个输出对所有输入的敏感度
- 第 $j$ 列：所有输出对第 $j$ 个输入的敏感度

---

### 🔍 PyTorch 计算雅可比矩阵

```python
import torch

def f(x): 
    return (3 * (x[0]**2) * x[1], 2*x[0] + x[1]**8)

x = torch.tensor([1.0, 1.0])
J = torch.autograd.functional.jacobian(f, x)

print(J)
# (tensor([6., 3.], dtype=torch.float64), 
#  tensor([2., 8.], dtype=torch.float64))
```

**输出解释：**
- 第一个元组元素 `[6., 3.]` 是 $\nabla f_0 = [6x_0x_1, 3x_0^2]|_{(1,1)} = [6, 3]$
- 第二个元组元素 `[2., 8.]` 是 $\nabla f_1 = [2, 8x_1^7]|_{(1,1)} = [2, 8]$

---

### 📋 两个重要的矩阵微积分公式

#### 公式 1: $\frac{\partial Ax}{\partial x} = A$

**证明：**

设 $A$ 是 $m \times n$ 矩阵，$x$ 是 $n \times 1$ 向量。

$(Ax)_i = \sum_{j=1}^{n} A_{ij} x_j$

对 $x_k$ 求偏导：

$$\frac{\partial (Ax)_i}{\partial x_k} = A_{ik}$$

因此，雅可比矩阵就是 $A$ 本身。

**应用：** 这是**神经网络全连接层反向传播的基础**。

#### 公式 2: $\frac{\partial x^T x}{\partial x} = 2x$

**证明：**

$$x^T x = x_0^2 + x_1^2 + \ldots + x_n^2 = \|x\|^2$$

对 $x_i$ 求偏导：

$$\frac{\partial (x^T x)}{\partial x_i} = 2x_i$$

因此，梯度向量是 $2x$。

**应用：** 这在 **L2 正则化和损失函数计算** 中非常常见。

---

### 🧪 动手实验

#### 实验 1：验证公式 $\frac{\partial x^T x}{\partial x} = 2x$

```python
import torch

x = torch.tensor([3.0, 4.0], requires_grad=True)
y = x @ x  # 等价于 x.T @ x = 3² + 4² = 25

y.backward()
print(x.grad)  # tensor([6., 8.])，即 2*[3, 4]
```

#### 实验 2：验证公式 $\frac{\partial Ax}{\partial x} = A$

```python
import torch

A = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=False)
x = torch.tensor([1.0, 1.0], requires_grad=True)

# y = Ax，取第一个分量
y = (A @ x)[0]  # y = 1*1 + 2*1 = 3

y.backward()
print(x.grad)  # tensor([1., 2.])，即 A 的第一行
```

---

## 🚀 总结与扩展

### 本节课的核心收获

| 主题 | 关键要点 | ML 中的应用 |
|------|----------|-----------|
| **张量切片** | `a[start:end:step]`，注意维度保持 | 数据预处理、batch 提取 |
| **广播机制** | 从右往左比较，维度相等或为 1 | 批量计算、特征标准化 |
| **线性方程组** | 用 `torch.linalg.solve`，不要用逆矩阵 | 最小二乘、参数求解 |
| **雅可比矩阵** | 向量函数对向量输入的导数 | **反向传播的数学基础** |

---

### 📋 函数速查表

#### 切片操作

```python
a[start:end:step]        # 基本切片
a[:, 0]                  # 选择列
a[0, :]                  # 选择行
a[0]                     # 降维索引
a[0:1]                   # 保持维度的切片
a[::2]                   # 每隔一个取
a[-1]                    # 最后一个
a[-3:]                   # 最后三个
```

#### 广播相关

```python
# 检查是否可以广播
torch.broadcast_shapes(a.shape, b.shape)

# 常见广播模式
a.view(-1, 1)            # 变成列向量
a.view(1, -1)            # 变成行向量
a.unsqueeze(0)           # 在前面添加维度
a.unsqueeze(-1)          # 在后面添加维度
```

#### 线性方程组

```python
torch.linalg.solve(A, b)  # 求解 Ax = b
torch.linalg.inv(A)       # 求逆矩阵（不推荐）
torch.linalg.det(A)       # 行列式
torch.linalg.matrix_rank(A)  # 矩阵秩
```

#### 雅可比矩阵

```python
torch.autograd.functional.jacobian(func, inputs)  # 计算雅可比
torch.autograd.functional.hessian(func, inputs)   # 计算海森矩阵
```

---

### 🎯 为下周做准备

下周的 **自动微分（Auto-differentiation）** 课程将直接使用今天学到的：

1. **链式法则**：通过雅可比矩阵的乘积实现
2. **计算图**：每个操作节点存储局部雅可比
3. **反向传播**：从输出到输入累积梯度

**建议复习：**
- 复合函数求导（链式法则）
- 本讲的雅可比矩阵定义
- `torch.autograd` 的基本用法

---

## 📖 参考资源

1. [PyTorch Tensor Indexing](https://pytorch.org/docs/stable/tensor_indexing.html)
2. [NumPy Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html)
3. [PyTorch Linear Algebra](https://pytorch.org/docs/stable/linalg.html)
4. [Matrix Calculus for Deep Learning](https://explained.ai/matrix-calculus/)

# Lecture 4 - 矩阵微积分与计算图 详细讲解

## 📚 课程概述

本讲是深度学习数学基础的核心内容，涵盖以下主题：

1. **矩阵微积分回顾** - 导数、链式法则、偏导数
2. **Jacobian矩阵** - 向量函数的导数表示
3. **全导数法则** - 处理多路径依赖
4. **计算图** - 前向传播与反向传播的可视化表示

---

## 第一部分：矩阵微积分回顾

### 🎓 教学意图

#### 为什么从矩阵微积分开始？

教授在这里采用**快速问答(Q/A)** 的形式，目的是：
1. **唤醒记忆**：确保学生对基础导数概念有扎实理解
2. **建立桥梁**：从标量微积分过渡到向量/矩阵微积分
3. **奠定基础**：为后续的反向传播算法做数学准备

#### 关键要点
> 掌握**Jacobian矩阵**的构造方式——它是理解神经网络梯度计算的核心工具。

---

### 🧠 概念深入

#### 1. 标量对向量函数的导数

**问题**：给定标量 $x$ 和向量函数 $f = [f_1, f_2, \ldots, f_n]$，$\frac{\partial f}{\partial x}$ 是什么？

**答案**：
$$\frac{\partial f}{\partial x} = \left[\frac{\partial f_1}{\partial x}, \frac{\partial f_2}{\partial x}, \ldots, \frac{\partial f_n}{\partial x}\right]$$

**直观理解**：当输入是标量时，对每个输出分量分别求导，结果是一个向量。

---

#### 2. 向量对向量函数的导数（Jacobian矩阵）

**问题**：给定向量 $X$ 和向量函数 $f = [f_1, f_2, \ldots, f_m]$，$\frac{\partial f}{\partial X}$ 是什么？

**答案**：这就是著名的**Jacobian矩阵**：

$$
J = \frac{\partial f}{\partial X} =
\begin{bmatrix}
\frac{\partial f_1}{\partial x_1} & \frac{\partial f_1}{\partial x_2} & \cdots & \frac{\partial f_1}{\partial x_n} \\
\frac{\partial f_2}{\partial x_1} & \frac{\partial f_2}{\partial x_2} & \cdots & \frac{\partial f_2}{\partial x_n} \\
\vdots & \vdots & \ddots & \vdots \\
\frac{\partial f_m}{\partial x_1} & \frac{\partial f_m}{\partial x_2} & \cdots & \frac{\partial f_m}{\partial x_n}
\end{bmatrix}
$$

**记忆技巧**：
- **行** = 输出函数的索引（$f_i$）
- **列** = 输入变量的索引（$x_j$）
- 第 $(i,j)$ 元素 = $\frac{\partial f_i}{\partial x_j}$

---

#### 3. 矩阵乘法的导数

**问题**：矩阵 $A$（$m \times n$）与向量 $X$（$n \times 1$）相乘，$\frac{\partial (AX)}{\partial X}$ 是什么？

**推导过程**：

首先展开 $AX$：
$$
(AX)_i = \sum_{j=1}^{n} A_{ij} x_j
$$

然后计算Jacobian：
$$
\frac{\partial (AX)}{\partial X} = A
$$

**核心结论**：
> ⭐ 线性变换 $AX$ 对 $X$ 的导数就是矩阵 $A$ 本身！

这就是为什么神经网络中权重矩阵在反向传播时可以直接使用。

---

#### 4. 恒等函数的导数

**问题**：向量对自身的导数 $\frac{\partial x}{\partial x}$ 是什么？

**答案**：**单位矩阵 $I$**

$$
\frac{\partial x}{\partial x} = I = \begin{bmatrix}
1 & 0 & \cdots & 0 \\
0 & 1 & \cdots & 0 \\
\vdots & \vdots & \ddots & \vdots \\
0 & 0 & \cdots & 1
\end{bmatrix}
$$

**解释**：$\frac{\partial x_i}{\partial x_j} = \delta_{ij}$（Kronecker delta）

---

#### 5. Hadamard积（逐元素乘法）的导数

**问题**：给定向量 $w$ 和 $x$，$\frac{\partial(w \otimes x)}{\partial x}$ 是什么？

**答案**：
$$
\frac{\partial(w \otimes x)}{\partial x} = \text{diag}(w)
$$

**解释**：因为 $(w \otimes x)_i = w_i \cdot x_i$，所以 $\frac{\partial (w_i x_i)}{\partial x_j} = w_i \delta_{ij}$

---

### 📋 常用矩阵导数速查表

| 运算 | 对 $x$ 的偏导 | 对 $w$ 的偏导 |
|------|---------------|---------------|
| $w + x$ | $I$ | $I$ |
| $w - x$ | $-I$ | $I$ |
| $w \otimes x$ (逐元素乘) | $\text{diag}(w)$ | $\text{diag}(x)$ |
| $w \oslash x$ (逐元素除) | $\text{diag}(-w/x^2)$ | $\text{diag}(1/x)$ |
| $\text{sum}(x)$ | $\vec{1}^T$ | - |
| $Ax$ | $A$ | - |

---

### 🚀 深化与扩展

#### 批判性思考

**为什么Jacobian是对角矩阵的情况很重要？**

当 $f_i(x) = f_i(x_i)$（即每个输出只依赖对应的输入分量）时，Jacobian矩阵是对角的。这在神经网络中非常常见：

- **ReLU**: $f(x)_i = \max(0, x_i)$
- **Sigmoid**: $f(x)_i = \sigma(x_i)$
- **Tanh**: $f(x)_i = \tanh(x_i)$

对角Jacobian意味着**反向传播可以逐元素计算**，大大提高效率！

#### 实际应用

在PyTorch中，这些导数规则被自动应用：

```python
import torch

# 线性变换的梯度
A = torch.randn(3, 4)
x = torch.randn(4, 1, requires_grad=True)
y = A @ x
y.sum().backward()  # 需要标量才能backward

# x.grad 实际上是 A^T @ (dy/dy) = A^T @ 1
print(x.grad)  # 应该等于 A.T.sum(dim=1, keepdim=True)
```

---

### 🧪 主动实验

#### 实验1：验证 $\frac{\partial(AX)}{\partial X} = A$

```python
import torch

# 创建随机矩阵和向量
A = torch.randn(3, 4)
x = torch.randn(4, requires_grad=True)

# 计算 Ax
y = A @ x

# 对y的每个分量分别求导，构建Jacobian
jacobian = torch.zeros(3, 4)
for i in range(3):
    if x.grad is not None:
        x.grad.zero_()
    y[i].backward(retain_graph=True)
    jacobian[i] = x.grad

print("计算得到的Jacobian:\n", jacobian)
print("\n原矩阵A:\n", A)
print("\n差异:", (jacobian - A).abs().max().item())
```

**预测**：Jacobian应该等于A，差异应该接近0。

#### 实验2：观察逐元素操作的对角Jacobian

```python
import torch

x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
w = torch.tensor([4.0, 5.0, 6.0])

# Hadamard积
y = w * x

# 构建Jacobian
jacobian = torch.zeros(3, 3)
for i in range(3):
    if x.grad is not None:
        x.grad.zero_()
    y[i].backward(retain_graph=True)
    jacobian[i] = x.grad

print("Jacobian:\n", jacobian)
print("diag(w):\n", torch.diag(w))
```

**预测**：Jacobian应该是对角矩阵，对角元素等于w。

---

## 第二部分：单变量链式法则

### 🎓 教学意图

#### 为什么讲这个？

教授通过一个具体的复合函数例子，展示：
1. **链式法则的机械应用**
2. **与PyTorch自动微分的对比验证**
3. **为引入"全导数"概念埋下伏笔**

#### 关键要点
> 链式法则是反向传播的数学基础，但当变量通过多条路径影响输出时，需要使用**全导数法则**。

---

### 🧠 概念深入

#### 示例函数

$$f(x) = \sin(\log(x^2+1))$$

分解为基本操作：
- $e(x) = x^2$
- $g(e) = e + 1$
- $h(g) = \log(g)$
- $k(h) = \sin(h)$

**计算图**：
```
x → [x²] → e → [+1] → g → [log] → h → [sin] → k = f
```

#### 链式法则应用

$$\frac{df}{dx} = \frac{dk}{dh} \cdot \frac{dh}{dg} \cdot \frac{dg}{de} \cdot \frac{de}{dx}$$

代入具体导数：
$$\frac{df}{dx} = \cos(h) \cdot \frac{1}{g} \cdot 1 \cdot 2x = \frac{2x\cos(\log(x^2+1))}{x^2+1}$$

在 $x=1$ 处：$\frac{df}{dx} = 0.7692$

---

### 🔴 陷阱警示：变量的多路径依赖

#### 新问题

如果把函数改为 $f(x) = \sin(\log(x^2+x))$，注意 $g = e + x$ 而不是 $g = e + 1$。

**计算图变成**：
```
    ┌─────────────────┐
    │                 ↓
x ──┼→ [x²] → e → [+] → g → [log] → h → [sin] → k
    └─────────────────↑
```

**问题**：$x$ 通过两条路径影响 $g$：
1. 直接路径：$x \to g$
2. 间接路径：$x \to e \to g$

#### 错误的计算

**Option 1**（只考虑间接路径）：
$$\frac{df}{dx} = \frac{dk}{dh} \cdot \frac{dh}{dg} \cdot \frac{dg}{de} \cdot \frac{de}{dx} = \frac{2x\cos(\log(x^2+x))}{x^2+x}$$

在 $x=1$：$0.7692$（错！）

**Option 2**（只考虑直接路径）：
$$\frac{df}{dx} = \frac{dk}{dh} \cdot \frac{dh}{dg} \cdot \frac{dg}{dx} = \frac{\cos(\log(x^2+x))}{x^2+x}$$

在 $x=1$：$0.3846$（也错！）

**PyTorch给出的正确答案**：$1.1539$

---

### 🎯 全导数法则 (Total Derivative Rule)

#### 核心公式

当 $g$ 依赖于 $e$ 和 $x$，而 $e$ 又依赖于 $x$ 时：

$$\frac{dg(e,x)}{dx} = \frac{\partial g}{\partial x} + \frac{\partial g}{\partial e} \cdot \frac{de}{dx}$$

**直观理解**：必须**累加所有从 $x$ 到 $g$ 的路径的贡献**！

#### 正确计算

$$\frac{df}{dx} = \frac{dk}{dh} \cdot \frac{dh}{dg} \cdot \left(\frac{\partial g}{\partial e} \cdot \frac{de}{dx} + \frac{\partial g}{\partial x}\right)$$

$$= \cos(h) \cdot \frac{1}{g} \cdot (1 \cdot 2x + 1) = \frac{(2x+1)\cos(\log(x^2+x))}{x^2+x}$$

在 $x=1$：$\frac{3 \cdot \cos(\log 2)}{2} = 1.1539$ ✓

---

### 🚀 深化与扩展

#### 这在神经网络中何时发生？

**残差连接 (Skip Connection)**！

```
x ──┬─→ [Layer] → z ──┬→ [+] → output
    └─────────────────┘
```

ResNet中的残差块正是这种结构，$x$ 通过两条路径影响输出：
1. 通过Layer的变换
2. 直接的恒等映射

反向传播时，梯度必须从两条路径累加：
$$\frac{\partial \text{output}}{\partial x} = \frac{\partial \text{output}}{\partial z} \cdot \frac{\partial z}{\partial x} + \frac{\partial \text{output}}{\partial x}\bigg|_{\text{skip}}$$

---

### 🧪 主动实验

#### 实验：验证全导数法则

```python
import torch

# 方法1：让PyTorch自动计算
x = torch.tensor([1.0], requires_grad=True)
e = x**2
g = e + x  # x通过两条路径影响g
h = torch.log(g)
k = torch.sin(h)
k.backward()
print(f"PyTorch自动微分: {x.grad.item():.4f}")

# 方法2：手动使用全导数法则
x_val = 1.0
manual = (2*x_val + 1) * torch.cos(torch.log(torch.tensor(x_val**2 + x_val))) / (x_val**2 + x_val)
print(f"手动计算（全导数）: {manual.item():.4f}")

# 方法3：错误地只用一条路径
wrong1 = 2*x_val * torch.cos(torch.log(torch.tensor(x_val**2 + x_val))) / (x_val**2 + x_val)
wrong2 = torch.cos(torch.log(torch.tensor(x_val**2 + x_val))) / (x_val**2 + x_val)
print(f"错误方法1（只算间接）: {wrong1.item():.4f}")
print(f"错误方法2（只算直接）: {wrong2.item():.4f}")
```

**思考题**：如果把 `g = e + x` 改成 `g = e * x`，正确的导数是多少？

---

## 第三部分：计算图

### 🎓 教学意图

#### 为什么引入计算图？

1. **可视化复杂计算**：将数学公式变成直观的图结构
2. **算法化求导**：提供系统性的梯度计算方法
3. **理解PyTorch内部机制**：这正是`autograd`的工作原理

#### 关键要点
> 计算图将求导问题转化为**图遍历问题**——前向传播计算值，反向传播计算梯度。

---

### 🧠 概念深入

#### 示例函数

$$f(x, y) = x^2\cos(xy) + 1$$

**分解**：
- $w_1 = x$, $w_2 = y$（输入节点）
- $w_3 = w_1^2 = x^2$
- $w_4 = w_1 \cdot w_2 = xy$
- $w_5 = \cos(w_4) = \cos(xy)$
- $w_6 = w_3 \cdot w_5 = x^2\cos(xy)$
- $w_7 = w_6 + 1 = f(x,y)$（输出/种子节点）

#### 前向传播 (Forward Pass)

从输入开始，沿边的方向计算每个节点的值。

以 $(x, y) = (2, \frac{\pi}{2})$ 为例：
- $w_1 = 2$, $w_2 = \frac{\pi}{2}$
- $w_3 = 4$
- $w_4 = \pi$
- $w_5 = \cos(\pi) = -1$
- $w_6 = 4 \times (-1) = -4$
- $w_7 = -4 + 1 = -3$

#### 反向传播 (Backward Pass)

从种子节点开始，逆向计算每个节点的**伴随值(adjoint)**。

**伴随值定义**：
$$\bar{w}_i = \frac{\partial f}{\partial w_i}$$

**递推公式**：
$$\bar{w}_i = \sum_{j \in \text{successors}(w_i)} \bar{w}_j \cdot \frac{\partial w_j}{\partial w_i}$$

**逐步计算**：

1. **种子节点**：$\bar{w}_7 = \frac{\partial f}{\partial w_7} = 1$

2. **$w_6$ 的伴随**：
   $$\bar{w}_6 = \bar{w}_7 \cdot \frac{\partial w_7}{\partial w_6} = 1 \cdot 1 = 1$$

3. **$w_5$ 的伴随**：
   $$\bar{w}_5 = \bar{w}_6 \cdot \frac{\partial w_6}{\partial w_5} = 1 \cdot w_3 = 4$$

4. **$w_4$ 的伴随**：
   $$\bar{w}_4 = \bar{w}_5 \cdot \frac{\partial w_5}{\partial w_4} = 4 \cdot (-\sin(w_4)) = -4\sin(\pi) = 0$$

5. **$w_3$ 的伴随**：
   $$\bar{w}_3 = \bar{w}_6 \cdot \frac{\partial w_6}{\partial w_3} = 1 \cdot w_5 = -1$$

6. **$w_2$ 的伴随**（$y$ 的梯度）：
   $$\bar{w}_2 = \bar{w}_4 \cdot \frac{\partial w_4}{\partial w_2} = 0 \cdot w_1 = 0$$

7. **$w_1$ 的伴随**（$x$ 的梯度）：
   $w_1$ 有两个后继节点 $w_3$ 和 $w_4$：
   $$\bar{w}_1 = \bar{w}_3 \cdot \frac{\partial w_3}{\partial w_1} + \bar{w}_4 \cdot \frac{\partial w_4}{\partial w_1}$$
   $$= (-1) \cdot 2w_1 + 0 \cdot w_2 = -4$$

---

### 🔑 核心洞察：反向传播是动态规划

反向传播的效率来自于**重用已计算的伴随值**：

- 计算 $\bar{w}_1$ 时，重用了 $\bar{w}_3$ 和 $\bar{w}_4$
- 计算 $\bar{w}_3$ 时，重用了 $\bar{w}_6$
- ...

这避免了指数级的重复计算，使得梯度计算的复杂度与前向传播相当。

---

### 🚀 深化与扩展

#### PyTorch中的计算图

```python
import torch

x = torch.tensor([-1.0], requires_grad=True)
y = torch.tensor([torch.pi/3], requires_grad=True)

# 前向传播（自动构建计算图）
w3 = x**2
w4 = x * y
w5 = torch.cos(w4)
w6 = w3 * w5
w7 = w6 + 1
f = w7

# 反向传播（遍历计算图计算梯度）
f.backward()

print(f"∂f/∂x = {x.grad.item():.4f}")
print(f"∂f/∂y = {y.grad.item():.4f}")
```

#### retain_grad()的作用

默认情况下，PyTorch只保留叶子节点（输入）的梯度。要查看中间节点的梯度，需要调用`retain_grad()`：

```python
w3.retain_grad()
w4.retain_grad()
w5.retain_grad()
w6.retain_grad()

f.backward()

print(f"w̄_3 = {w3.grad}")  # 中间节点的伴随值
```

---

### 🧪 主动实验

#### 实验：手动 vs 自动反向传播

```python
import torch
import numpy as np

x = torch.tensor([float(-1)], requires_grad=True)
y = torch.tensor([np.pi/3], requires_grad=True)

# 前向传播
w1, w2 = x, y
w3 = w1**2
w4 = w1 * w2
w5 = torch.cos(w4)
w6 = w3 * w5
w7 = w6 + 1
f = w7

# 手动计算伴随值
with torch.no_grad():
    w7_bar = 1
    w6_bar = 1
    w5_bar = w3.item()
    w4_bar = -w3.item() * np.sin(w4.item())
    w3_bar = w5.item()
    w2_bar = w4_bar * w1.item()
    w1_bar = w3_bar * 2 * w1.item() + w4_bar * w2.item()

# 自动微分
w3.retain_grad()
w4.retain_grad()
w5.retain_grad()
w6.retain_grad()
w7.retain_grad()
f.backward()

print("节点 | 手动计算 | PyTorch")
print("-" * 35)
print(f"w̄_7 | {w7_bar:.4f} | {w7.grad.item():.4f}")
print(f"w̄_6 | {w6_bar:.4f} | {w6.grad.item():.4f}")
print(f"w̄_5 | {w5_bar:.4f} | {w5.grad.item():.4f}")
print(f"w̄_4 | {w4_bar:.4f} | {w4.grad.item():.4f}")
print(f"w̄_3 | {w3_bar:.4f} | {w3.grad.item():.4f}")
print(f"w̄_2 | {w2_bar:.4f} | {y.grad.item():.4f}")
print(f"w̄_1 | {w1_bar:.4f} | {x.grad.item():.4f}")
```

**挑战**：修改输入值 $(x, y) = (1, \pi/4)$，重新手动计算所有伴随值，然后与PyTorch验证。

---

## 第四部分：扩展内容 - 矩阵链式法则

### 🎓 教学意图

这部分内容将标量链式法则推广到向量/矩阵情况，为理解深层网络的梯度流动打下基础。

---

### 🧠 概念深入

#### 向量函数的复合

设：
- $f(x): \mathbb{R} \to \mathbb{R}^2$，$f(x) = [f_1(x), f_2(x)]$
- $g(y): \mathbb{R}^2 \to \mathbb{R}^2$，$g(y) = [g_1(y_1, y_2), g_2(y_1, y_2)]$

复合函数 $g(f(x))$ 的导数：

$$
\frac{\partial g}{\partial x} = \frac{\partial g}{\partial f} \cdot \frac{\partial f}{\partial x}
$$

这是**Jacobian矩阵相乘**！

$$
\frac{\partial g}{\partial x} = 
\begin{bmatrix}
\frac{\partial g_1}{\partial f_1} & \frac{\partial g_1}{\partial f_2} \\
\frac{\partial g_2}{\partial f_1} & \frac{\partial g_2}{\partial f_2}
\end{bmatrix}
\begin{bmatrix}
\frac{\partial f_1}{\partial x} \\
\frac{\partial f_2}{\partial x}
\end{bmatrix}
$$

---

### 🔑 神经网络中的应用

考虑一个两层网络：
$$y = f_2(f_1(x)) = \sigma(W_2 \cdot \sigma(W_1 x))$$

输出对输入的Jacobian：
$$\frac{\partial y}{\partial x} = \frac{\partial f_2}{\partial f_1} \cdot \frac{\partial f_1}{\partial x} = J_2 \cdot J_1$$

这就是为什么深层网络会遇到**梯度消失/爆炸**问题——多个Jacobian相乘可能导致数值问题。

---

## 📝 总结与关键概念

### 核心公式速记

| 概念 | 公式 |
|------|------|
| Jacobian矩阵 | $J_{ij} = \frac{\partial f_i}{\partial x_j}$ |
| 链式法则 | $\frac{df}{dx} = \frac{df}{dg} \cdot \frac{dg}{dx}$ |
| 全导数 | $\frac{dg(e,x)}{dx} = \frac{\partial g}{\partial x} + \frac{\partial g}{\partial e}\frac{de}{dx}$ |
| 伴随递推 | $\bar{w}_i = \sum_{j \in \text{succ}(i)} \bar{w}_j \frac{\partial w_j}{\partial w_i}$ |

### 关键洞察

1. **矩阵微积分**：线性变换 $Ax$ 对 $x$ 的导数就是 $A$
2. **全导数**：当变量通过多条路径影响输出时，必须累加所有路径的贡献
3. **计算图**：将求导转化为图遍历，前向算值，反向算梯度
4. **反向传播**：本质是动态规划，通过重用伴随值避免重复计算

### 与PyTorch的联系

- `requires_grad=True`：标记需要追踪梯度的张量
- `backward()`：触发反向传播，从种子节点开始
- `retain_grad()`：保留中间节点的梯度
- `torch.no_grad()`：在此上下文中不构建计算图

---

## 📚 参考资料

1. Kevin Clark, "Computing Neural Networks" - Stanford CS224n
2. Terence Parr & Jeremy Howard, "The Matrix Calculus You Need for Deep Learning"
3. PyTorch官方文档: Autograd Mechanics

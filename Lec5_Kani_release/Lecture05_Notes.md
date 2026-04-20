# Lecture 5 - 梯度下降 (Gradient Descent)

> **ECE364 - Programming Methods for Machine Learning**  
> **讲师**: Nickvash Kani

---

## 📋 本节概要

| 主题 | 核心内容 |
|------|---------|
| **动机** | 为什么机器学习需要寻找函数最小值 |
| **一维梯度下降** | 基本原理与更新方程 |
| **目标函数与损失函数** | MSE（均方误差）的引入 |
| **自动微分** | 从手动求导到自动反向传播 |
| **函数拟合** | 使用 PyTorch 进行参数回归 |

---

## 1. 动机：为什么要最小化函数？

### 🎓 教学目标
机器学习的核心任务是找到使某个目标函数（损失函数）最小化的参数值。这一节从简单函数出发，引出寻找复杂函数最小值的需求。

### 关键洞察

对于简单函数，我们可以直接求解最小值：
- $f = \sin(x)$：最小值 $f = -1$ 发生在 $x = \frac{3}{2}\pi$
- $f = ax^2 + bx + c$：若 $a > 0$，最小值在 $x = \frac{-b}{2a}$

但对于复杂函数呢？

$$
f(x) = \frac{1}{3}(x-1)^6 - (x-2)^5 + 5x^4
$$

这个函数没有简单的解析解！

### 迭代方法的问题

一种朴素的方法是**迭代搜索**：从初始点出发，沿曲线移动直到到达最小值。

```python
x_start = 1.7
delta = 0.25  # 初始步长

while True:
    if f(x + delta) > f(x):
        delta = -delta / 2  # 反转并减小步长
    x = x + delta
    if abs(delta) < tolerance:
        break
```

**问题**：
1. **依赖初始值**：若选择 $x = 100$，收敛会非常慢
2. **步长选择**：错误的步长会导致越过最小值

> 💡 **关键观察**：越接近最小值，斜率越小。因为最小值处 $\frac{df}{dx} = 0$。能否用导数来自适应调整步长？

---

## 2. 梯度下降算法

### 🧠 核心原理

- **梯度**指向函数**最陡上升**的方向
- 要**最小化**函数，应沿**负梯度方向**移动

### 梯度下降更新方程

$$
\boxed{x^{(k+1)} = x^{(k)} - \alpha \nabla f(x)}
$$

其中：
- $x^{(k)}$：第 $k$ 次迭代的参数值
- $\alpha > 0$：**步长** (step size / learning rate)
- $\nabla f(x)$：目标函数在 $x$ 处的梯度

```python
def gradient_descent(f, grad_f, x_init, alpha, n_iter):
    x = x_init
    for _ in range(n_iter):
        gradient = grad_f(x)
        x = x - alpha * gradient
    return x
```

### 实战示例

对于函数 $f(x) = \frac{1}{3}(x-1)^6 - (x-2)^5 + 5x^4$：

$$
\frac{df}{dx} = 2(x-1)^5 - 5(x-2)^4 + 20x^3
$$

```python
n_iter = 100
x_init = 1.7
alpha = 1e-3  # 步长 10^{-3}

x = x_init
for n in range(n_iter):
    gradient = 2*(x-1)**5 - 5*(x-2)**4 + 20*x**3
    x = x - alpha * gradient
```

---

## 3. 梯度下降的局限性：局部最小值

### ⚠️ 问题演示

考虑复杂函数：

$$
f(x) = \sin(\log(x^2 + 1))
$$

其导数为：

$$
\frac{df}{dx} = \frac{2x \cos(\log(x^2+1))}{x^2+1}
$$

这个函数有**多个局部最小值**！梯度下降会收敛到距离初始点最近的局部最小值，而不一定是全局最小值。

```python
x_init = 1.7  # 可尝试改变初始点
alpha = 1e-3
x = x_init

for n in range(100):
    gradient = 2*x*np.cos(np.log(x**2+1))/(x**2+1)
    x = x - alpha * gradient
```

> 🧪 **实验**：尝试将 `x_init` 改为 `2.5`，观察收敛到不同的最小值！

---

## 4. 目标函数与损失函数

### 🎓 教学目标
引入"损失函数"的概念，将任意条件（如"函数值等于某个目标"）转化为优化问题。

### 问题设定

不是要找最小值，而是想知道 **$f(x) = 0.5$ 时 $x$ 的值**？

**解决方案**：构造一个新的目标函数，使得当 $f(x) = 0.5$ 时该函数最小。

### 均方误差 (MSE)

$$
\boxed{\ell_{\text{mse}} = (y - f(x))^2}
$$

- $y$：目标值（这里是 0.5）
- $f(x)$：函数在 $x$ 处的值

**为什么要平方？** 使正误差和负误差受到同等对待。

### 示例代码

$$
\ell_{\text{mse}} = (0.5 - f(x))^2 = (0.5 - \sin(\log(x^2+1)))^2
$$

对 $\ell_{\text{mse}}$ 求导：

$$
\frac{\partial \ell_{\text{mse}}}{\partial x} = 2(0.5 - f(x)) \cdot \left(-\frac{\partial f(x)}{\partial x}\right)
$$

```python
for n in range(n_iter):
    gradient = 2*(0.5 - f(x)) * (-1) * 2*x*np.cos(np.log(x**2+1))/(x**2+1)
    x = x - alpha * gradient
```

---

## 5. 多数据点的参数估计

### 问题描述

给定数据集 $\mathcal{D} = \{(x_i, y_i)\}_{i=1}^{N}$，找到参数使函数最佳拟合数据。

### MSE 损失（对整个数据集）

$$
\boxed{\ell_{\text{mse}} = \frac{1}{N} \sum_{i=1}^{N} (y_i - f(x_i))^2}
$$

### 二次函数回归示例

拟合函数 $f(x; a, b, c) = ax^2 + bx + c$

```mermaid
graph LR
    X[x] --> X2[x²]
    X2 --> W3[ax²]
    X --> W4[bx]
    W3 --> W5[ax² + bx]
    W4 --> W5
    C[c] --> W6[ax² + bx + c]
    W5 --> W6
    Y[y] --> L[MSE Loss]
    W6 --> L
```

**计算图上的反向传播**：

$$
\begin{aligned}
\frac{\partial \ell}{\partial a} &= -2x^2(y - f(x)) \\
\frac{\partial \ell}{\partial b} &= -2x(y - f(x)) \\
\frac{\partial \ell}{\partial c} &= -2(y - f(x))
\end{aligned}
$$

---

## 6. 自动微分 (Automatic Differentiation)

### 🎓 教学目标
理解为什么需要自动微分，以及三种求导方法的对比。

### 问题

手动计算梯度很繁琐，且当参数数量达到成百上千时不可行！

### 三种方法对比

| 方法 | 描述 | 优缺点 |
|------|------|--------|
| **数值微分** | $\frac{f(x+h) - f(x)}{h}$ | 简单但不精确，h 的选择敏感 |
| **符号微分** | 用数学规则推导闭式解 | 精确但表达式可能爆炸式增长 |
| **反向传播** | 构建计算图，链式法则累积 | ✅ 精确且高效，**我们使用这种！** |

---

## 7. PyTorch 实现梯度下降

### 🎓 教学目标
掌握 PyTorch 自动微分的核心 API，理解计算图的工作原理。

### 二次函数拟合

```python
import torch

# 目标参数（假装我们不知道）
a, b, c = 3, 2, 1

# 生成数据集
N = 20
x = torch.linspace(-2, 2, N)
y = a*x**2 + b*x + c

# 初始化待学习参数
a_gd = torch.randn((), requires_grad=True)
b_gd = torch.randn((), requires_grad=True)
c_gd = torch.randn((), requires_grad=True)

# 梯度下降循环
n_iter = 100
alpha = 1e-2

for n in range(n_iter):
    # 前向传播：计算损失
    errors = y - (a_gd*x**2 + b_gd*x + c_gd)
    loss = torch.sum(errors**2) / N
    
    # 反向传播：计算梯度
    loss.backward()
    
    # 更新参数
    with torch.no_grad():
        a_gd -= alpha * a_gd.grad
        b_gd -= alpha * b_gd.grad
        c_gd -= alpha * c_gd.grad
        
        # 清零梯度
        a_gd.grad = None
        b_gd.grad = None
        c_gd.grad = None
```

### 🚀 关键 API 解析

| API | 作用 |
|-----|------|
| `requires_grad=True` | 声明该张量需要计算梯度 |
| `.backward()` | 触发反向传播，计算所有梯度 |
| `torch.no_grad()` | 该作用域内的操作不记录梯度 |
| `.grad` | 访问张量的梯度值 |
| `.data.item()` | 提取张量中的标量值 |
| `.detach()` | 从计算图中分离张量 |

### ⚠️ 重要注意事项

1. **使用 `-=` 而非 `=`**：  
   `a_gd = a_gd - alpha * a_gd.grad` 会新创建张量，丢失 `requires_grad`

2. **必须清零梯度**：  
   梯度会累积，每次迭代后需要设为 `None` 或调用 `.zero_()`

3. **`torch.no_grad()` 的重要性**：  
   更新参数时不希望产生新的计算图

4. **绘图时的处理**：  
   需要 `.detach().numpy()` 来转换用于绘图的张量

---

## 8. Sigmoid 函数拟合案例

### 问题设定

拟合带参数的 Sigmoid 函数：

$$
\tilde{\sigma}(x) = \frac{1}{1 + \exp\left(-\frac{x - b}{\tau}\right)}
$$

其中 $b$ 和 $\tau$ 分别控制中心位置和过渡锐度。

### PyTorch 实现

```python
# 未知参数
b = -0.75
tau = 2.25

# 生成数据
N = 30
x = torch.linspace(-10, 10, N)
y = 1 / (1 + torch.exp(-(x - b) / tau))

# 初始化参数
b_gd = torch.randn((), requires_grad=True)
tau_gd = torch.rand((), requires_grad=True)

# 训练循环
n_iter = 500
alpha = 1.0  # 注意：更大的学习率

for n in range(n_iter):
    f_x = 1 / (1 + torch.exp(-(x - b_gd) / tau_gd))
    loss = torch.mean((y - f_x)**2)
    loss.backward()
    
    with torch.no_grad():
        b_gd -= alpha * b_gd.grad
        tau_gd -= alpha * tau_gd.grad
        b_gd.grad = None
        tau_gd.grad = None
```

---

## 9. 总结与展望

### ✅ 本讲要点

1. **梯度下降**是机器学习中最基本的优化算法
2. **更新规则**：$\theta^{(k+1)} = \theta^{(k)} - \alpha \nabla_\theta f$
3. **MSE 损失**将"函数拟合"转化为"最小化问题"
4. **PyTorch 自动微分**消除了手动求导的需要

### 🔮 预告

> 在后续讲座中，`nn.Module` 和 `torch.optim` 将大大简化上述代码到只需几行！

### 🧪 建议实验

1. 改变学习率 $\alpha$，观察收敛速度的变化
2. 尝试不同的初始值，看看是否收敛到不同结果
3. 将迭代次数增加到 1000，观察是否过拟合

---

## 📚 关键术语表

| 英文 | 中文 | 定义 |
|------|------|------|
| Gradient Descent | 梯度下降 | 沿负梯度方向更新参数的优化算法 |
| Learning Rate (α) | 学习率 | 控制每次更新步长的超参数 |
| Loss Function | 损失函数 | 衡量预测与真实值差距的函数 |
| MSE | 均方误差 | $(y - \hat{y})^2$ 的平均值 |
| Backpropagation | 反向传播 | 通过链式法则计算梯度的算法 |
| Computational Graph | 计算图 | 记录运算过程的有向图结构 |
| `requires_grad` | 需要梯度 | 标记张量是否参与梯度计算 |

# ECE364 期中考试全面复习资料

> **覆盖范围**: Lecture 0-12 + 作业中证明的结论
> **考试特点**: 教授喜欢出新题型，不要死记 sample exam；重视概念理解、手动计算和代码调试

---

# 第一部分：PyTorch 基础与张量操作

## 1.1 张量存储与内存模型

### 核心函数

```python
a = torch.randn(4, 3)
a.shape                     # torch.Size([4, 3])
a.size(1)                   # 3
a.storage().data_ptr()      # 内存地址（整数）
a.element_size()            # 每元素字节数（float32 = 4）
a.stride()                  # 每维步长
a.is_contiguous()           # 是否连续
a.contiguous()              # 返回连续副本
a.cpu() / a.cuda()          # 设备传输
```

### Stride（步长）详解

对于形状 `(m, n)` 的行优先张量，stride = `(n, 1)`：

```python
a = torch.arange(12).view(3, 4)
a.stride()   # (4, 1) —— 行方向跳4个元素，列方向跳1个

b = a.t()    # 转置
b.stride()   # (1, 4) —— 步长交换
b.is_contiguous()  # False！转置后不连续
```

**判断连续性的规则**: 如果 stride 从左到右严格递减，则连续。`(4,1)` 递减 -> 连续；`(1,4)` 递增 -> 不连续。

### View vs Copy

**共享存储的情况**（修改一个会影响另一个）：
- 切片 `b = a[1:3, 1:2]`
- view / reshape（连续张量）
- 转置 `.t()`
- `.cpu()` 当张量已在 CPU 时
- in-place 操作的返回值

**创建新存储的情况**（独立内存）：
- 普通运算 `c = a + b`
- `.clone()`
- `.contiguous()` 当张量不连续时

### In-place 操作

带 `_` 后缀的操作直接修改原张量，不分配新内存：

```python
a.cos_()    # in-place，修改 a 本身
a.add_(1)   # in-place，a = a + 1
a.zero_()   # in-place，a 全部置零
```

### 经典考题：内存共享判断

```python
import torch
a = torch.zeros(3, 2)
b = a.cos_()    # in-place: b IS a（共享内存）
c = a + b       # 普通运算: c 是新张量

# Q1: b 和 a 共享存储？ -> True（cos_ 是 in-place）
# Q2: c 和 a 共享存储？ -> False（a+b 创建新张量）
# Q3: 打印值？
#   cos(0) = 1, 所以 a = b = [[1,1],[1,1],[1,1]]
#   c = a + b = [[2,2],[2,2],[2,2]]
```

## 1.2 索引操作

### 基本切片

```python
a = torch.arange(100).view(10, 10)

# [start:end:step] 语法
a[0:5, 5:10]      # 前5行，后5列（右上象限）
a[::2, 1:5:3]     # 行0,2,4,6,8; 列1和4

# 注意：PyTorch 不支持负步长（不能用 [::-1]）
```

### 布尔索引（Truth Array）

```python
e = a[:, 3]           # 取第3列
mask = e % 4 == 0     # 布尔真值数组
h = e[mask]           # 用布尔数组索引 -> 1D结果

# 一行写法
h = a[:, 3][a[:, 3] % 4 == 0]
```

### torch.where

```python
x = torch.randn(2, 3)
y = torch.ones(2, 3)
z = torch.where(x > 0, x, y)  # x>0 取 x，否则取 y
```

### 广播机制（Broadcasting）

规则：从右向左对齐维度，每个维度要么相同，要么其中一个为 1。

```python
# 标量 + 向量: 标量广播到每个元素
a = torch.tensor([1, 2, 3])
b = a + 5  # [6, 7, 8]

# (3,1) + (1,4) -> (3,4) 外积形式
a = torch.tensor([[1], [2], [3]])  # shape (3,1)
b = torch.tensor([[10, 20, 30, 40]])  # shape (1,4)
c = a + b  # shape (3,4)

# 不能广播的情况: (3,) + (4,) -> ERROR
```

---

# 第二部分：矩阵操作与线性代数

## 2.1 基本矩阵运算

| 操作 | 数学符号 | PyTorch |
|------|---------|---------|
| 点积 | $a \cdot b = a^T b$ | `torch.dot(a, b)` 或 `a @ b` |
| 矩阵乘法 | $AB$ | `A @ B` 或 `torch.matmul(A, B)` |
| 逐元素乘 | $A \odot B$ | `A * B` |
| 转置 | $A^T$ | `A.T` 或 `A.t()` |
| 逆矩阵 | $A^{-1}$ | `torch.linalg.inv(A)` |
| 求解 $Ax=b$ | $x = A^{-1}b$ | `torch.linalg.solve(A, b)` |
| L2 范数 | $\|x\|_2$ | `torch.norm(x)` |

**关键性质**：
- $(AB)^T = B^T A^T$
- $(AB)^{-1} = B^{-1}A^{-1}$
- 矩阵乘法维度：$(m \times n) \cdot (n \times p) = (m \times p)$

## 2.2 `torch.matmul` 的行为

| 输入维度 | 行为 |
|---------|------|
| 1D, 1D | 点积（标量） |
| 2D, 2D | 矩阵乘法 |
| 1D, 2D | 1D 视为行向量 |
| 2D, 1D | 1D 视为列向量 |
| 3D+ | 批量矩阵乘法 |

## 2.3 线性方程组

给定 $Ax = b$，求 $x$：

```python
# 方法1：逆矩阵（不推荐，数值不稳定）
x = torch.linalg.inv(A) @ b

# 方法2：直接求解（推荐）
x = torch.linalg.solve(A, b)
```

---

# 第三部分：微分与矩阵微积分

## 3.1 基本导数公式

| 函数 $f(x)$ | 导数 $f'(x)$ |
|------------|-------------|
| $x^p$ | $px^{p-1}$ |
| $e^x$ | $e^x$ |
| $\ln(x)$ | $1/x$ |
| $\sin(x)$ | $\cos(x)$ |
| $\cos(x)$ | $-\sin(x)$ |
| $\sigma(x) = \frac{1}{1+e^{-x}}$ | $\sigma(x)(1-\sigma(x))$ |

## 3.2 链式法则

### 单变量链式法则

$$\frac{df}{dx} = \frac{df}{dg} \cdot \frac{dg}{dx}$$

**例题**: $f(x) = \sin(\log(x^2+1))$

分解: $g = x^2+1$, $h = \log(g)$, $f = \sin(h)$

$$\frac{df}{dx} = \cos(\log(x^2+1)) \cdot \frac{1}{x^2+1} \cdot 2x = \frac{2x\cos(\log(x^2+1))}{x^2+1}$$

### 多变量全导数法则

当变量 $x$ 通过**多条路径**影响 $f$ 时，总梯度是各路径贡献之和。

例: $g = e + x$，则 $\frac{\partial f}{\partial x}$ 有通过 $e$ 的路径和直接路径。

## 3.3 矩阵微积分核心公式

### 黄金法则

**梯度的形状总是与被求导参数的形状匹配。**

如果 $f: \mathbb{R}^n \to \mathbb{R}$，$x \in \mathbb{R}^n$，则 $\frac{\partial f}{\partial x} \in \mathbb{R}^n$。

### Jacobian 矩阵

向量函数 $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$ 的 Jacobian $J \in \mathbb{R}^{m \times n}$：

$$J_{ij} = \frac{\partial f_i}{\partial x_j}$$

### 必背求导公式

| 函数 | 对 $x$ 的导数 |
|------|-------------|
| $Ax$（$A$ 是常数矩阵）| $\frac{\partial(Ax)}{\partial x} = A$ |
| $x^T x$ | $\frac{\partial(x^Tx)}{\partial x} = 2x$ |
| $x^T A x$ | $\frac{\partial(x^TAx)}{\partial x} = (A + A^T)x$ |
| $\frac{1}{2}\|Ax\|_2^2$ | $A^T A x$ |
| $y^T A x$（对 $x$）| $A^T y$ |

### 链式法则中的 Jacobian

$$\frac{\partial f}{\partial x} = J_y^T \frac{\partial f}{\partial y}$$

**例题推导**: $f(x) = \frac{1}{2}\|Ax\|_2^2$

令 $y = Ax$，则 $f(y) = \frac{1}{2}y^T y$

1. $\frac{\partial f}{\partial y} = y = Ax$
2. $J_y = \frac{\partial y}{\partial x} = A$

$$\frac{\partial f}{\partial x} = J_y^T \frac{\partial f}{\partial y} = A^T \cdot Ax = A^TAx$$

---

# 第四部分：计算图与反向传播

## 4.1 计算图结构

- **节点**: 中间变量 $w_i$
- **边**: 基本运算（加、乘、sin、cos、log 等）
- **叶节点**: 输入变量（$x$, $y$ 等）
- **根节点**: 目标函数值 $f$

## 4.2 反向传播两阶段

| 阶段 | 方向 | 操作 |
|------|------|------|
| 前向传播 | 输入 → 输出 | 依次计算每个节点的值，缓存 |
| 反向传播 | 输出 → 输入 | 用链式法则回传梯度 |

## 4.3 伴随量（Adjoint）递推公式

每个节点 $i$ 的伴随量:

$$\bar{w}_i = \frac{\partial f}{\partial w_i} = \sum_{j \in \text{successors}(i)} \bar{w}_j \cdot \frac{\partial w_j}{\partial w_i}$$

**关键理解**: 每个节点只需知道：
1. 来自后继节点的伴随量 $\bar{w}_j$
2. 局部偏导 $\frac{\partial w_j}{\partial w_i}$

## 4.4 完整例题：手动反向传播

**函数**: $f(x, y) = 2\cos^2(xy) + \ln(\cos(xy))$

### Step 1: 构建计算图节点

$$\begin{aligned}
w_1 &= x,\quad w_2 = y \\
w_3 &= w_1 \cdot w_2 \quad\text{(乘法)} \\
w_4 &= \cos(w_3) \\
w_5 &= w_4^2 \\
w_6 &= 2 \cdot w_5 \\
w_7 &= \ln(w_4) \\
w_8 &= w_6 + w_7 \quad\text{(= f)}
\end{aligned}$$

### Step 2: 前向传播（代入具体值计算每个 $w_i$）

### Step 3: 局部偏导数

$$\begin{aligned}
\frac{\partial w_8}{\partial w_7} &= 1, \quad \frac{\partial w_8}{\partial w_6} = 1 \\
\frac{\partial w_7}{\partial w_4} &= \frac{1}{w_4}, \quad \frac{\partial w_6}{\partial w_5} = 2 \\
\frac{\partial w_5}{\partial w_4} &= 2w_4, \quad \frac{\partial w_4}{\partial w_3} = -\sin(w_3) \\
\frac{\partial w_3}{\partial w_1} &= w_2, \quad \frac{\partial w_3}{\partial w_2} = w_1
\end{aligned}$$

### Step 4: 反向传播伴随量

$$\begin{aligned}
\bar{w}_8 &= 1 \\
\bar{w}_7 &= \bar{w}_8 \cdot 1 = 1 \\
\bar{w}_6 &= \bar{w}_8 \cdot 1 = 1 \\
\bar{w}_5 &= \bar{w}_6 \cdot 2 = 2 \\
\bar{w}_4 &= \bar{w}_7 \cdot \frac{1}{w_4} + \bar{w}_5 \cdot 2w_4 = \frac{1}{w_4} + 4w_4 \\
\bar{w}_3 &= \bar{w}_4 \cdot (-\sin(w_3)) = \left(\frac{1}{w_4} + 4w_4\right)(-\sin(w_3)) \\
\bar{w}_1 &= \bar{w}_3 \cdot w_2 = \frac{\partial f}{\partial x} \\
\bar{w}_2 &= \bar{w}_3 \cdot w_1 = \frac{\partial f}{\partial y}
\end{aligned}$$

### 注意 $w_4$ 的伴随量

$w_4$ 有**两个后继节点**（$w_5$ 和 $w_7$），所以它的伴随量是两条路径贡献之和：

$$\bar{w}_4 = \underbrace{\bar{w}_5 \cdot 2w_4}_{\text{通过 } w_5 \text{ 的路径}} + \underbrace{\bar{w}_7 \cdot \frac{1}{w_4}}_{\text{通过 } w_7 \text{ 的路径}}$$

### 最终结果

$$\frac{\partial f}{\partial x} = -4y\cos(xy)\sin(xy) - \frac{y\sin(xy)}{\cos(xy)}$$
$$\frac{\partial f}{\partial y} = -4x\cos(xy)\sin(xy) - \frac{x\sin(xy)}{\cos(xy)}$$

## 4.5 PyTorch 自动微分

```python
x = torch.tensor(2.0, requires_grad=True)
y = torch.tensor(3.0, requires_grad=True)

f = 2 * torch.cos(x * y)**2 + torch.log(torch.cos(x * y))
f.backward()

print(x.grad)  # df/dx
print(y.grad)  # df/dy
```

- `requires_grad=True`: 告诉 PyTorch 追踪此变量的梯度
- `f.backward()`: 触发反向传播
- `x.grad`: 访问梯度值
- `retain_grad()`: 保留中间节点的梯度（默认只保留叶节点）
- `torch.no_grad()`: 关闭梯度追踪

---

# 第五部分：激活函数

## 5.1 ReLU

$$\text{ReLU}(x) = \max(0, x)$$

- 导数: $x > 0$ 时为 1，$x < 0$ 时为 0，$x = 0$ 时未定义
- 优点: 计算简单，缓解梯度消失
- 缺点: "死亡神经元"（永远输出 0）
- PyTorch: `torch.nn.ReLU()` 或 `torch.nn.functional.relu(x)`

## 5.2 Sigmoid

$$\sigma(x) = \frac{1}{1 + e^{-x}}$$

- 值域: $(0, 1)$
- 导数: $\sigma'(x) = \sigma(x)(1 - \sigma(x))$
- 性质: $\sigma(-z) = 1 - \sigma(z)$（关于 $(0, 0.5)$ 对称）
- 变体:
  - 温度: $\sigma(x/\tau)$，$\tau$ 越小越陡峭，趋近阶跃函数
  - 偏移: $\sigma(x - b)$，中心点移到 $x = b$
- 缺点: 饱和区梯度消失，输出不以 0 为中心
- PyTorch: `torch.nn.Sigmoid()` 或 `torch.sigmoid(x)`

## 5.3 Softmax

$$\text{softmax}(\mathbf{v})_c = \frac{e^{v_c}}{\sum_{j=0}^{C-1} e^{v_j}}$$

- 将任意实数向量 -> 概率分布（非负，和为 1）
- **平移不变性**: $\text{softmax}(\mathbf{v} + c) = \text{softmax}(\mathbf{v})$
- **与 Sigmoid 的关系**: 当 $C=2$ 时退化为 Sigmoid
  $$\frac{e^{v_1}}{e^{v_0} + e^{v_1}} = \frac{1}{1 + e^{-(v_1 - v_0)}} = \sigma(v_1 - v_0)$$
- 比 LinearNormalize 好：能处理负数，不会产生负概率
- PyTorch: `torch.nn.functional.softmax(x, dim=d)`

---

# 第六部分：优化

## 6.1 梯度下降

$$x^{(k+1)} = x^{(k)} - \alpha \nabla f(x^{(k)})$$

- $\alpha$ = 学习率/步长
- $-\nabla f$ = 最陡下降方向
- 下降方向条件: $\nabla f(\mathbf{w})^T d_k < 0$

### 步长问题

| 步长 | 效果 |
|------|------|
| 太大 | 发散或振荡 |
| 太小 | 收敛极慢 |
| 恰当 | 稳定收敛到最小值 |

### Armijo 准则（自适应步长）

条件: $f(\mathbf{w}_k + \alpha d_k) - f(\mathbf{w}_k) \leq \sigma \alpha \nabla f(\mathbf{w}_k)^T d_k$

算法: 初始 $\alpha = s$，不满足则 $\alpha \leftarrow \beta \alpha$，重复直到满足。
- $\sigma \approx 0.1$，$\beta = 0.5$

## 6.2 凸性

$$f(\lambda x + (1-\lambda)y) \leq \lambda f(x) + (1-\lambda)f(y), \quad \forall \lambda \in [0,1]$$

- **凸函数的局部最优 = 全局最优**
- 常见凸函数: $e^{ax}$, $-\log(x)$, $\|w\|_p$（$p \geq 1$）, LogSumExp, MSE 损失
- 保凸运算: 非负加权和、仿射复合、逐点取 max

### 条件数

$$\kappa = \left(\frac{a}{b}\right)^2$$

- 条件数越大 -> 椭圆越"扁" -> 收敛越慢 -> 振荡越明显
- 收敛至少需要 $\geq \kappa \log(1/\epsilon)$ 次迭代

## 6.3 动量梯度下降

$$\begin{aligned}
v_{k+1} &= \beta v_k - \alpha \nabla f(\mathbf{w}_k) \\
\mathbf{w}_{k+1} &= \mathbf{w}_k + v_{k+1}
\end{aligned}$$

- $\beta \in [0, 1)$: 动量系数，通常 0.9
- $v_k$: 速度项，累积历史梯度方向
- 当 $\beta = 0$: 退化为标准梯度下降

### 动量的三大优势

1. **平滑更新**: 避免因单次噪声梯度而大幅改变方向
2. **加速收敛**: 梯度方向一致时不断积累速度
3. **减少振荡**: 交替方向的梯度正负抵消

### 数学本质

速度项 $v_k$ 是过去所有梯度的**指数加权移动平均**：

$$v_k = -\alpha \sum_{i=0}^{k-1} \beta^{k-1-i} \nabla f(\mathbf{w}_i)$$

### 收敛率对比

- 标准 GD: $O\left(\frac{\kappa - 1}{\kappa + 1}\right)$
- 动量 GD: $O\left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)$ —— 当 $\kappa$ 大时显著更快

---

# 第七部分：回归模型

## 7.1 简单线性回归

模型: $y = wx + b$

### 代价函数（MSE）

$$\mathcal{E}(w, b) = \frac{1}{2N} \sum_{i=1}^{N} (wx^{(i)} + b - t^{(i)})^2$$

### 符号技巧：消除偏置

令 $x_0 = 1$, $W = [w_0, w_1]$, $X = [1, x]$，则 $y = W^T X$

### 梯度下降更新

$$w_j \leftarrow w_j - \alpha \frac{1}{N} \sum_{i=1}^{N} x_j^{(i)} (y^{(i)} - t^{(i)})$$

### 正规方程（闭式解）

$$\boxed{W = (X^T X)^{-1} X^T T}$$

各项含义:
- $X^T X$: 数据的协方差矩阵
- $(X^T X)^{-1}$: 协方差矩阵的逆
- $X^T T$: 数据与目标的互相关

### 正规方程 vs 梯度下降

| 因素 | 正规方程 | 梯度下降 |
|------|---------|---------|
| 计算复杂度 | $O(D^3)$ | $O(ND)$ 每次迭代 |
| 特征数很大 | 不可行 | 高效 |
| 数值稳定性 | $X^TX$ 可能不可逆 | 无此问题 |
| 非线性模型 | 不适用 | 通用 |
| 结论 | 小数据+低维 | 大数据/高维/非线性 |

## 7.2 多参数线性回归

$$y = \mathbf{w}^T \mathbf{x} = m_1 x_1 + m_2 x_2 + \cdots + m_n x_n + b$$

闭式解**形式不变**: $W = (X^T X)^{-1} X^T T$

## 7.3 多项式回归

### 特征映射

$$\phi(x) = \begin{pmatrix} 1 \\ x \\ x^2 \\ \vdots \\ x^m \end{pmatrix}$$

模型: $y = \mathbf{w}^T \phi(x)$ —— **对参数 $w$ 仍为线性！**

### Vandermonde 矩阵

$$X = \begin{bmatrix}
1 & x_1 & x_1^2 & \cdots & x_1^m \\
1 & x_2 & x_2^2 & \cdots & x_2^m \\
\vdots & \vdots & \vdots & \ddots & \vdots \\
1 & x_n & x_n^2 & \cdots & x_n^m
\end{bmatrix}$$

闭式解: $W = (X^T X)^{-1} X^T T$（Vandermonde 矩阵代入）

## 7.4 过拟合

- **欠拟合**: 模型太简单，训练误差高，测试误差高
- **适当拟合**: 训练误差低，测试误差低
- **过拟合**: 训练误差极低，**测试误差高** —— 模型"记住"了噪声

高阶多项式（如 9 阶拟合 10 个点）完美拟合训练数据但泛化差。

## 7.5 L2 正则化 / Ridge 回归

$$\boxed{\mathcal{L}(w) = \sum_{i=1}^{n} (y^i - wx^i)^2 + \lambda \sum_{j=0}^{d} w_j^2}$$

### Ridge 闭式解

$$\boxed{w = (X^T X + \lambda I_d)^{-1} X^T y}$$

与标准回归唯一区别: $X^TX$ 上加了 $\lambda I_d$

### $\lambda$ 的作用

| $\lambda$ | 效果 |
|-----------|------|
| $= 0$ | 标准线性回归，可能过拟合 |
| 适中 | 参数适度压缩，泛化好 |
| $\to \infty$ | 所有参数趋向 0，严重欠拟合 |

### 为什么加 $\lambda I_d$ 有用

1. **数值稳定性**: 使接近奇异的 $X^TX$ 变正定可逆
2. **参数缩减**: 将参数向原点"拉"
3. **偏差-方差权衡**: 少量偏差换取大量方差减少

---

# 第八部分：分类模型

## 8.1 二元线性分类

$$z = \mathbf{w}^T \mathbf{x} + b$$

$$y = H(z) = \begin{cases} 1 & z \geq 0 \\ 0 & z < 0 \end{cases}$$

- 通过添加 $x_0 = 1$ 消除偏置，简化为 $z = \mathbf{w}^T \mathbf{x}$
- **问题**: Heaviside 阶跃函数不可微，无法用梯度下降

### 线性可分性

| 函数 | 线性可分？ | 说明 |
|------|----------|------|
| NOT | 是 | $b=1, w=-2$ |
| AND | 是 | $b=-1.5, w_1=1, w_2=1$ |
| **XOR** | **否** | 无法用一条直线分开 |

**XOR 的解决方案**: 特征映射 $\phi(\mathbf{x}) = [x_1, x_2, x_1 x_2]^T$，在增强特征空间中变得线性可分。

### 线性回归做分类的缺陷

用 $w = (XX^T)^{-1}Xy$ + $\text{sign}(w^Tx)$：
- **所有点同等贡献**，远离边界的点不应影响边界
- **更多数据反而可能让分类更差！**（反直觉）

## 8.2 支持向量机 (SVM)

**核心思想**: 只关注**边界附近的点**（支持向量），最大化决策边界的间隔。

### Hinge Loss

$$\text{Hinge}(x, t) = \max(0, 1 - t^{(i)} \cdot Wx^{(i)})$$

- $t^{(i)} \cdot Wx^{(i)} > 1$（正确且在间隔外）: 损失 = 0
- $t^{(i)} \cdot Wx^{(i)} < 1$（间隔内或错误）: 损失 > 0

### 最大间隔

- 正类边界: $Wx = 1$，负类边界: $Wx = -1$
- 间隔宽度: $\frac{2}{\|W\|}$
- **最大化间隔** = **最小化** $\frac{\|W\|}{2}$

### SVM 完整损失

$$\boxed{\mathcal{L} = \frac{\|W_{[1:]}\|}{2} + C \sum \max(0, 1 - t^{(i)} \cdot Wx^{(i)})^2}$$

- 第一项: 最大化间隔（L2 正则化）
- 第二项: 分类误差惩罚
- $C$ 大: 更重视正确分类；$C$ 小: 更重视大间隔

## 8.3 逻辑回归

### Sigmoid 概率模型

$$f_\theta(x) = P(Y=1|x) = \frac{1}{1 + e^{-(w^T x + b)}}$$

### 统一概率表达（标签 $t \in \{-1, +1\}$）

$$p(t^{(i)} | x^{(i)}) = \frac{1}{1 + \exp(-t^{(i)} \mathbf{w}^T \mathbf{x}^{(i)})}$$

利用 $\sigma(-z) = 1 - \sigma(z)$，无论 $t=+1$ 还是 $-1$，都希望此概率最大。

### 极大似然 -> 负对数似然

$$\arg\max_w \prod p(t^{(i)}|x^{(i)}) \xrightarrow{\text{取对数取负}} \arg\min_w \sum \log(1 + \exp(-t^{(i)} \mathbf{w}^T \mathbf{x}^{(i)}))$$

### 交叉熵损失（标签 $t \in \{0, 1\}$ 形式）

$$\mathcal{L}_{BCE} = -[t \log y + (1-t) \log(1-y)]$$

### 梯度

$$\frac{\partial \mathcal{L}}{\partial w} = \sum \frac{\exp(-t^{(i)} w^T x^{(i)})}{1 + \exp(-t^{(i)} w^T x^{(i)})} \cdot (-t^{(i)} x^{(i)})$$

**逻辑回归的损失是凸的** -> 梯度下降一定能找到全局最优。

## 8.4 多分类：Softmax 回归

### 模型

每个类 $c$ 有权重向量 $w_c$:

$$z = Wx + b = \begin{bmatrix} w_1^T \\ w_2^T \\ \vdots \\ w_M^T \end{bmatrix} x + \begin{bmatrix} b_1 \\ \vdots \\ b_M \end{bmatrix}$$

### Softmax 概率

$$P(\text{class } k | x) = \frac{e^{z_k}}{\sum_{j=1}^{M} e^{z_j}}$$

### 多分类交叉熵损失

$$\mathcal{L} = \sum_{i} \left[-w_{t^{(i)}}^T x^{(i)} + \log \sum_{c=0}^{C-1} \exp(w_c^T x^{(i)})\right]$$

- 第一项: 鼓励正确类的 logit 变大
- 第二项 (LogSumExp): 惩罚所有类 logit 都大（正则化效果）

### One-vs-Rest 的局限

- 扩展性差（1000 类 = 1000 个分类器）
- 概率不保证和为 1
- 训练不平衡

## 8.5 三种分类方法对比

| 特性 | 线性回归分类器 | SVM | 逻辑回归 |
|------|-------------|-----|---------|
| 损失函数 | MSE | Hinge + L2 | 负对数似然 |
| 输出 | 连续值 -> sign | 硬决策 | 概率 [0,1] |
| 远离边界的点 | 影响大 | 不影响 | 影响小 |
| 概率解释 | 无 | 无 | 有 |
| 更多数据鲁棒性 | 可能变差 | 鲁棒 | 鲁棒 |

---

# 第九部分：损失函数详解

## 9.1 损失函数汇总

| 损失函数 | 公式 | 适用场景 | PyTorch |
|---------|------|---------|---------|
| MSE | $\frac{1}{2}(y-t)^2$ | 回归 | `nn.MSELoss` |
| BCE | $-[t\log y + (1-t)\log(1-y)]$ | 二分类（概率输入） | `nn.BCELoss` |
| Hinge | $\max(0, 1 - t \cdot Wx)$ | SVM | 手动实现 |
| CE | $-\log\frac{e^{z_y}}{\sum_j e^{z_j}}$ | 多分类（logits） | `nn.CrossEntropyLoss` |

## 9.2 三种二元分类损失对比（核心考点）

### 方案1: 线性回归 + MSE

$y = w^Tx + b$, $\mathcal{L} = \frac{1}{2}(y-t)^2$

**缺陷**: 惩罚高置信度的正确预测。当 $y \gg 1$（很确定是正类），$(y-1)^2$ 仍然很大。

### 方案2: Sigmoid + MSE

$y = \sigma(w^Tx + b)$, $\mathcal{L} = \frac{1}{2}(y-t)^2$

**缺陷**: 梯度消失。$\frac{d\mathcal{L}}{dz} = (y-t) \cdot \sigma(z)(1-\sigma(z))$，当预测严重错误但 Sigmoid 饱和时，梯度趋近 0。

### 方案3: Sigmoid + Cross-Entropy（正确）

$y = \sigma(w^Tx + b)$, $\mathcal{L} = -[t\log y + (1-t)\log(1-y)]$

**优点**: 高置信度的错误预测受到极大惩罚，梯度信号在最需要时最强。

| 场景 | MSE 梯度 | CE 梯度 |
|------|---------|---------|
| 预测正确且置信高 | 小 | 小 |
| **预测错误且置信高** | **小（不合理）** | **大（合理）** |
| 预测接近边界 | 中等 | 中等 |

---

# 第十部分：PyTorch 库与工程实践

## 10.1 `nn.Module` — 模型基类

```python
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self):
        super().__init__()          # 必须调用！
        self.fc = nn.Linear(2, 3)   # 定义层

    def forward(self, x):
        return self.fc(x)           # 定义前向传播
```

**关键规则**:
- `super().__init__()` 必须在第一行
- `model.parameters()` 自动收集所有 `nn.Parameter`
- 用 `model(x)` 而非 `model.forward(x)`（`__call__` 会执行额外的 hooks）

### `nn.Parameter`

```python
self.w = nn.Parameter(torch.ones(N))
```

- 自动设置 `requires_grad=True`
- 被 `model.parameters()` 收集
- 支持 `model.to('cuda')` 一键迁移

## 10.2 损失函数

```python
criterion = nn.MSELoss(reduction='mean')   # 回归
criterion = nn.BCELoss(reduction='mean')   # 二分类，输入是概率
criterion = nn.CrossEntropyLoss()           # 多分类，输入是 logits
```

### `reduction` 参数

| 值 | 行为 |
|----|------|
| `'mean'` | 取均值（默认，最常用） |
| `'sum'` | 求和 |
| `'none'` | 不聚合，返回每个样本的损失 |

### 关键区别

| | BCELoss | CrossEntropyLoss |
|-|---------|-----------------|
| 输入 | **概率**（经过 Sigmoid） | **Logits**（未经 Softmax） |
| 标签 | float | **long (int64)** |
| 内部操作 | 直接算 BCE | 自动做 Softmax + NLL |
| 分类类型 | 二分类 | 多分类 |

## 10.3 `nn.Linear`

```python
layer = nn.Linear(in_features=N, out_features=M, bias=True)
# 计算: output = x @ W^T + b
# W 的形状: (M, N)
# b 的形状: (M,)
```

- 自动管理权重和偏置
- 不需要手动 `unsqueeze`/`squeeze`

## 10.4 优化器

```python
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=1e-2,
    momentum=0.99,       # 动量
    weight_decay=1e-3     # L2 正则化
)
```

### 动量

$$G^{(k)} = g^{(k)} + \mu \cdot G^{(k-1)}, \quad \theta^{(k+1)} = \theta^{(k)} - \alpha \cdot G^{(k)}$$

### 权重衰减（= L2 正则化）

$$\ell_{\text{total}} = \ell(f_\theta(x), y) + \frac{\lambda}{2} \|\theta\|_2^2$$

- $\lambda$ 太大: 损失和精度振荡（"拉扯"循环）
- $\lambda$ 适中: 决策边界更平滑，泛化更好

## 10.5 `Dataset` 类

```python
from torch.utils.data import Dataset

class MyDataset(Dataset):
    def __init__(self, ...):       # 加载数据（不需要 super().__init__()！）
        self.data = ...
        self.labels = ...

    def __len__(self):             # len(dataset)
        return len(self.labels)

    def __getitem__(self, idx):    # dataset[i]
        return self.data[idx], self.labels[idx]
```

**Dataset 不需要 `super().__init__()`**（与 `nn.Module` 不同！）

大数据: `__init__` 只存路径，`__getitem__` 再加载（懒加载）。

## 10.6 `DataLoader`

```python
from torch.utils.data import DataLoader, SubsetRandomSampler

train_loader = DataLoader(
    dataset,
    batch_size=16,
    sampler=SubsetRandomSampler(train_indices)
)
# 注意：使用 sampler 时不能同时设置 shuffle=True！
```

### 数据集划分

```python
N_train, N_val, N_test = 60, 20, 20
indices = np.arange(len(dataset))
np.random.shuffle(indices)

train_loader = DataLoader(dataset, batch_size=8,
                          sampler=SubsetRandomSampler(indices[:N_train]))
val_loader = DataLoader(dataset, batch_size=8,
                        sampler=SubsetRandomSampler(indices[N_train:N_train+N_val]))
```

### 训练 / 验证 / 测试集

| 数据集 | 用途 | 关键规则 |
|--------|------|---------|
| 训练集 | 学习参数 | 模型唯一"看过"的数据 |
| 验证集 | 调超参数 | 用来做决策（lr, epoch, lambda 等） |
| 测试集 | 最终评估 | **不能**用于任何决策，只在最后用一次 |

典型比例: 60/20/20 或 70/15/15 或 80/10/10

## 10.7 完整训练循环模板

```python
# ===== 准备 =====
model = MyModel()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.99)

# ===== 训练 =====
for epoch in range(n_epoch):
    for x_batch, y_batch in train_loader:
        optimizer.zero_grad()                   # 1. 清零梯度
        predictions = model(x_batch)            # 2. 前向传播
        loss = criterion(predictions, y_batch)  # 3. 计算损失
        loss.backward()                         # 4. 反向传播
        optimizer.step()                        # 5. 更新参数

    # ===== 验证 =====
    with torch.no_grad():                       # 关闭梯度！
        for x_val, y_val in val_loader:
            val_pred = model(x_val)
            # 计算验证指标...
```

### 五步核心

```
zero_grad -> model(x) -> criterion(pred, label) -> backward -> step
```

### 梯度累积

PyTorch 默认不清零梯度的原因：支持梯度累积。

```python
accumulation_steps = 4
optimizer.zero_grad()
for i, (x, y) in enumerate(loader):
    loss = criterion(model(x), y) / accumulation_steps
    loss.backward()                  # 梯度累加
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()             # 每4步更新一次
        optimizer.zero_grad()
```

## 10.8 常见错误清单（考试常考！）

| 错误 | 后果 | 修复 |
|------|------|------|
| 忘记 `optimizer.zero_grad()` | 梯度累加，训练爆炸 | 每次迭代开头调用 |
| 忘记 `super().__init__()` | `nn.Module` 不工作，参数无法收集 | 在 `__init__` 第一行 |
| `CrossEntropyLoss` 前加 Softmax | 双重 Softmax，结果错误 | 直接传 logits |
| BCELoss/CrossEntropyLoss 搞混 | 静默训练失败 | BCE 要概率，CE 要 logits |
| 验证时忘记 `torch.no_grad()` | 浪费内存 | 用 `with torch.no_grad():` |
| 标签未用 `.long()` 给 CE | 报错 | 标签类型转为 `torch.long` |
| Dataset 中加了 `super().__init__()` | 不会出错但不必要 | Dataset 不需要 super |
| 使用 sampler 同时设置 shuffle=True | 报错 | 二选一 |

---

# 第十一部分：关键概念辨析

## 11.1 损失函数 vs 代价函数

- **损失函数** (Loss): 单个样本的误差
- **代价函数** (Cost): 所有样本损失的平均

## 11.2 Epoch vs Iteration

- **Iteration**: 处理一个 batch
- **Epoch**: 遍历整个训练集一次
- 关系: iterations/epoch = ceil(N_train / batch_size)

## 11.3 正规方程的维度陷阱

当特征维度 $d > N$（样本数）时，$X^TX$ 不可逆。解决方案：
- Ridge 回归（加 $\lambda I$）
- 伪逆 `np.linalg.pinv`

## 11.4 PyTorch `torch.matmul` vs `@` vs `*`

- `torch.matmul(A, B)` 或 `A @ B`: 矩阵乘法
- `A * B`: 逐元素乘法（Hadamard 积）

## 11.5 view vs reshape

- `view`: 要求张量连续，共享存储
- `reshape`: 不要求连续，可能创建新存储

---

# 第十二部分：考试实战练习题

## 练习题 1: 张量内存

```python
a = torch.arange(6).view(2, 3)
b = a.t()
c = b.contiguous()
d = a[0:1, :]
```

Q: 哪些与 `a` 共享存储？
- `b`: 是（转置是 view）
- `c`: 否（contiguous 在非连续时创建新存储）
- `d`: 是（切片是 view）

## 练习题 2: 矩阵求导

设 $f(x) = \frac{1}{2}\|Ax - b\|_2^2$，求 $\frac{\partial f}{\partial x}$。

$$f = \frac{1}{2}(Ax-b)^T(Ax-b) = \frac{1}{2}(x^TA^TAx - 2b^TAx + b^Tb)$$

$$\frac{\partial f}{\partial x} = A^TAx - A^Tb = A^T(Ax - b)$$

## 练习题 3: 计算图反向传播

$f(x) = (x^2 + 1)^3$, 求 $f'(2)$。

节点: $w_1 = x$, $w_2 = w_1^2$, $w_3 = w_2 + 1$, $w_4 = w_3^3$

前向（$x=2$）: $w_1=2$, $w_2=4$, $w_3=5$, $w_4=125$

反向:
- $\bar{w}_4 = 1$
- $\bar{w}_3 = \bar{w}_4 \cdot 3w_3^2 = 1 \cdot 75 = 75$
- $\bar{w}_2 = \bar{w}_3 \cdot 1 = 75$
- $\bar{w}_1 = \bar{w}_2 \cdot 2w_1 = 75 \cdot 4 = 300$

所以 $f'(2) = 300$。验证: $f'(x) = 3(x^2+1)^2 \cdot 2x = 6x(x^2+1)^2 = 6(2)(5)^2 = 300$

## 练习题 4: 梯度下降

$f(x) = x^2 + 2x + 1$, $\alpha = 0.1$, $x_0 = 5$

$\nabla f(x) = 2x + 2$

$x_1 = 5 - 0.1 \cdot (2 \cdot 5 + 2) = 5 - 1.2 = 3.8$

$x_2 = 3.8 - 0.1 \cdot (2 \cdot 3.8 + 2) = 3.8 - 0.96 = 2.84$

最优解: $x^* = -1$（令 $f'(x) = 0$）

## 练习题 5: 逻辑回归

给定 $w = [1, -1]^T$，$x = [2, 3]^T$，计算 $P(Y=1|x)$。

$z = w^Tx = 1(2) + (-1)(3) = -1$

$P(Y=1|x) = \sigma(-1) = \frac{1}{1+e^1} \approx 0.269$

## 练习题 6: Softmax

给定 logits $z = [2, 1, 0]$，计算 Softmax 概率。

$\text{softmax}(z)_0 = \frac{e^2}{e^2 + e^1 + e^0} = \frac{7.389}{7.389+2.718+1} = \frac{7.389}{11.107} \approx 0.665$

$\text{softmax}(z)_1 = \frac{e^1}{11.107} = \frac{2.718}{11.107} \approx 0.245$

$\text{softmax}(z)_2 = \frac{e^0}{11.107} = \frac{1}{11.107} \approx 0.090$

验证: $0.665 + 0.245 + 0.090 = 1.000$

## 练习题 7: 找 Bug

```python
class Classifier(nn.Module):
    def __init__(self, N, M):
        self.fc = nn.Linear(N, M)        # Bug 1: 忘记 super().__init__()

    def forward(self, x):
        return torch.softmax(self.fc(x), dim=1)  # Bug 2: 不需要 Softmax

model = Classifier(10, 3)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

for x, y in train_loader:
    predictions = model(x)
    loss = criterion(predictions, y.float())  # Bug 3: CE 要 long 标签
    loss.backward()
    optimizer.step()                          # Bug 4: 忘记 zero_grad()
```

修复:
1. 加 `super().__init__()`
2. `forward` 只返回 `self.fc(x)`（不加 Softmax）
3. `y.long()` 而非 `y.float()`
4. 在循环开头加 `optimizer.zero_grad()`

## 练习题 8: Ridge 回归

数据: $X = \begin{bmatrix} 1 & 1 \\ 1 & 2 \\ 1 & 3 \end{bmatrix}$, $t = \begin{bmatrix} 2 \\ 3 \\ 5 \end{bmatrix}$, $\lambda = 1$

$X^TX = \begin{bmatrix} 3 & 6 \\ 6 & 14 \end{bmatrix}$

$X^TX + \lambda I = \begin{bmatrix} 4 & 6 \\ 6 & 15 \end{bmatrix}$

$X^Tt = \begin{bmatrix} 10 \\ 23 \end{bmatrix}$

$(X^TX + I)^{-1} = \frac{1}{4 \cdot 15 - 6 \cdot 6}\begin{bmatrix} 15 & -6 \\ -6 & 4 \end{bmatrix} = \frac{1}{24}\begin{bmatrix} 15 & -6 \\ -6 & 4 \end{bmatrix}$

$w = \frac{1}{24}\begin{bmatrix} 15 & -6 \\ -6 & 4 \end{bmatrix}\begin{bmatrix} 10 \\ 23 \end{bmatrix} = \frac{1}{24}\begin{bmatrix} 150-138 \\ -60+92 \end{bmatrix} = \frac{1}{24}\begin{bmatrix} 12 \\ 32 \end{bmatrix} = \begin{bmatrix} 0.5 \\ 1.333 \end{bmatrix}$

---

# 关键术语速查表

| 英文 | 中文 | 考试重点 |
|------|------|---------|
| Tensor | 张量 | 存储与视图 |
| In-place Operation | 原地操作 | 带 `_` 后缀 |
| Stride | 步长 | 判断连续性 |
| Contiguous | 连续 | view 要求连续 |
| Broadcasting | 广播 | 维度匹配规则 |
| Gradient | 梯度 | 形状=参数形状 |
| Jacobian | 雅可比矩阵 | 向量函数导数 |
| Chain Rule | 链式法则 | 反向传播基础 |
| Adjoint | 伴随量 | $\bar{w}_i$ |
| Computational Graph | 计算图 | DAG |
| Gradient Descent | 梯度下降 | $x - \alpha\nabla f$ |
| Momentum | 动量 | 指数加权平均 |
| Convexity | 凸性 | 局部=全局 |
| Condition Number | 条件数 | 收敛难度 |
| Normal Equation | 正规方程 | $(X^TX)^{-1}X^Tt$ |
| Feature Map | 特征映射 | $\phi(x)$ |
| Ridge Regression | 岭回归 | $+\lambda I$ |
| Overfitting | 过拟合 | 训练好泛化差 |
| Sigmoid | S 形函数 | $1/(1+e^{-z})$ |
| Softmax | 归一化指数 | 多分类概率 |
| Logits | 逻辑值 | Softmax 前的值 |
| Cross-Entropy | 交叉熵 | 分类标准损失 |
| Hinge Loss | 铰链损失 | SVM |
| nn.Module | 模型基类 | `__init__`+`forward` |
| nn.Linear | 线性层 | $xW^T+b$ |
| nn.Parameter | 可学习参数 | 自动收集 |
| Dataset | 数据集 | `__len__`+`__getitem__` |
| DataLoader | 数据加载器 | batch+shuffle |
| Epoch | 训练轮次 | 遍历全训练集 |
| SGD | 随机梯度下降 | mini-batch |
| Weight Decay | 权重衰减 | L2 正则化 |
| Gradient Accumulation | 梯度累积 | 大 batch 技巧 |

---
---

# 附录 A：Tensor 考点深度指南

> 本节是对第一、二部分的大幅扩展，覆盖所有可能的 Tensor 相关考点。

---

## A.1 数据类型 (dtype)

PyTorch 张量有明确的数据类型，影响内存占用和计算精度：

| dtype | 说明 | 字节/元素 | `element_size()` |
|-------|------|----------|-----------------|
| `torch.float32` (默认) | 单精度浮点 | 4 | 4 |
| `torch.float64` | 双精度浮点 | 8 | 8 |
| `torch.int32` | 32 位整数 | 4 | 4 |
| `torch.int64` / `torch.long` | 64 位整数 | 8 | 8 |
| `torch.bool` | 布尔 | 1 | 1 |

**考试要点**：
- `CrossEntropyLoss` 要求标签为 `torch.long`
- 默认创建的张量是 `float32`
- `element_size()` 返回每个元素的字节数

```python
a = torch.randn(4, 3)
a.dtype            # torch.float32
a.element_size()   # 4（字节）
```

---

## A.2 张量创建方式汇总

```python
torch.tensor([1, 2, 3])           # 从 Python list
torch.zeros(3, 4)                 # 全零
torch.ones(3, 4)                  # 全一
torch.randn(3, 4)                 # 标准正态随机
torch.randint(0, 10, (3, 4))      # 随机整数
torch.arange(start, end, step)    # 等差序列
torch.linspace(start, end, steps) # 等分序列
torch.eye(n)                      # 单位矩阵
torch.ones_like(a)                # 与 a 同形的全一
torch.zeros_like(a)               # 与 a 同形的全零
```

---

## A.3 存储模型与 `data_ptr()` 深度解析

### 底层原理

每个 Tensor 由两部分组成：
1. **Storage**: 一段连续的一维内存块，存放实际数据
2. **View/Metadata**: shape, stride, offset 等元信息

多个 Tensor 可以共享同一个 Storage：

```python
a = torch.arange(12).view(3, 4)
b = a[1]        # b 是 a 的第 1 行，共享 Storage
c = a.t()       # c 是 a 的转置，共享 Storage
d = a + 0       # d 是新 Storage（即使值相同）

a.storage().data_ptr() == b.storage().data_ptr()  # True
a.storage().data_ptr() == c.storage().data_ptr()  # True
a.storage().data_ptr() == d.storage().data_ptr()  # False
```

### 判断是否共享存储的方法

```python
def same_storage(x, y):
    return x.storage().data_ptr() == y.storage().data_ptr()
```

### 哪些操作共享存储？哪些不共享？

**共享存储（View 操作，修改一个影响另一个）**：
| 操作 | 示例 | 说明 |
|------|------|------|
| 切片 | `b = a[1:3]` | 视图，共享 |
| `view` / `reshape`（连续时） | `b = a.view(2, 6)` | 视图，共享 |
| 转置 | `b = a.t()` | 视图，共享但不连续 |
| `unsqueeze` | `b = a.unsqueeze(0)` | 视图，共享 |
| `squeeze` | `b = a.squeeze()` | 视图，共享 |
| `expand` | `b = a.expand(3, 4)` | 视图，共享 |
| `narrow` | `b = a.narrow(0, 1, 2)` | 视图，共享 |
| `permute` | `b = a.permute(1, 0)` | 视图，共享 |
| in-place 操作返回值 | `b = a.cos_()` | b IS a |
| `.cpu()` 当已在 CPU | `b = a.cpu()` | 共享！ |

**不共享存储（新内存）**：
| 操作 | 示例 | 说明 |
|------|------|------|
| 普通运算 | `c = a + b` | 新张量 |
| `.clone()` | `c = a.clone()` | 显式深拷贝 |
| `.contiguous()` 当不连续时 | `c = a.t().contiguous()` | 新内存 |
| `torch.cat` | `c = torch.cat([a, b])` | 新张量 |
| 布尔索引 | `c = a[a > 0]` | 新张量（不是视图） |
| `.to(device)` 跨设备 | `c = a.cuda()` | 新内存 |

---

## A.4 Stride 详解与连续性判定

### Stride 的含义

Stride 告诉你：在内存中，沿每个维度前进一步需要跳过多少个元素。

```python
a = torch.arange(24).view(2, 3, 4)
# shape: (2, 3, 4)
# stride: (12, 4, 1)
#
# 解读：
#   维度0前进一步 = 跳过 3*4 = 12 个元素
#   维度1前进一步 = 跳过 4 个元素
#   维度2前进一步 = 跳过 1 个元素
```

### 连续性判定规则

**行优先存储（C order）下，连续张量满足**：
$$\text{stride}[i] = \text{stride}[i+1] \times \text{shape}[i+1]$$

最后一维的 stride 必须为 1。

即 stride 从左到右严格递减（或说 stride[i] = 后面所有维度大小的乘积）。

```python
# 连续的例子
a = torch.arange(12).view(3, 4)
# shape=(3,4), stride=(4,1)
# 验证: stride[0]=4 == stride[1]*shape[1] = 1*4 = 4 ✓
# stride[1]=1（最后一维） ✓
a.is_contiguous()  # True

# 不连续的例子
b = a.t()
# shape=(4,3), stride=(1,4)
# 验证: stride[0]=1 != stride[1]*shape[1] = 4*3 = 12 ✗
b.is_contiguous()  # False

# 切片的例子
c = a[:, ::2]   # 每隔一列取
# shape=(3,2), stride=(4,2)
# 验证: stride[0]=4 == stride[1]*shape[1] = 2*2 = 4 ✓
# 但 stride[1]=2 != 1（最后一维步长不为1）
c.is_contiguous()  # False
```

### 哪些操作会导致不连续？

| 操作 | 结果连续？ | 原因 |
|------|----------|------|
| `a.t()` / `a.T` | 否 | stride 翻转 |
| `a.permute(...)` | 通常否 | stride 重排 |
| `a.transpose(i, j)` | 通常否 | stride 交换 |
| `a[::2]` | 否 | stride 加倍 |
| `a[:, ::2]` | 否 | 最后一维 stride != 1 |
| `a[1:3]` | 是 | 连续子区间 |
| `a[:, 1:3]` | 否 | 每行不连续 |
| `a.view(...)` | 是（要求输入连续） | view 保持连续 |
| `a.expand(...)` | 通常否 | stride 可能含 0 |

### `view()` vs `reshape()` vs `contiguous().view()`

```python
a = torch.arange(12).view(3, 4)
b = a.t()  # 不连续

# b.view(12)   # ERROR! view 要求连续
b.reshape(12)  # OK，如果需要会自动拷贝
b.contiguous().view(12)  # OK，先显式拷贝再 view
```

| 方法 | 要求连续 | 可能拷贝 | 推荐场景 |
|------|---------|---------|---------|
| `view()` | 是 | 永不 | 确定连续时 |
| `reshape()` | 否 | 必要时会 | 不确定时安全选择 |

---

## A.5 In-place 操作完整指南

### 识别 in-place 操作

所有带 `_` 后缀的方法都是 in-place：

```python
a.add_(1)       # a = a + 1
a.mul_(2)       # a = a * 2
a.zero_()       # a 全部置零
a.fill_(5)      # a 全部填充 5
a.cos_()        # a = cos(a)
a.clamp_(0, 1)  # a = clamp(a, 0, 1)
a.uniform_(0, 1) # a 填充均匀随机数
```

### In-place 操作的关键特性

1. **返回值是自身**：`b = a.cos_()` 后，`b is a` 为 True
2. **不分配新内存**：`data_ptr` 不变
3. **所有视图都受影响**：如果 `b = a[1:3]`，修改 `a` 也会改变 `b`
4. **可能破坏 autograd**：对 `requires_grad=True` 的叶张量做 in-place 可能出错

### 经典考题扩展

```python
# 场景 1
a = torch.tensor([1.0, 2.0, 3.0])
b = a
a += 1  # 注意：这不是 in-place！这创建了新张量并重新绑定 a
print(b)  # tensor([1., 2., 3.])  b 没变！

# 场景 2
a = torch.tensor([1.0, 2.0, 3.0])
b = a
a.add_(1)  # 这是 in-place！
print(b)  # tensor([2., 3., 4.])  b 也变了！

# 场景 3
a = torch.zeros(2, 3)
b = a.view(3, 2)       # view，共享存储
c = a.cos_()            # in-place cos，a 和 c 是同一对象
print(same_storage(a, b))  # True
print(same_storage(a, c))  # True
print(a is c)              # True（不仅共享存储，就是同一个对象）
# a, b, c 的值都变成了 cos(0) = 1.0
```

---

## A.6 索引操作深度指南

### 切片 vs 整数索引：维度变化

```python
a = torch.arange(24).view(2, 3, 4)
# shape: (2, 3, 4)

a[0]          # shape: (3, 4)     —— 整数索引，降1维
a[0:1]        # shape: (1, 3, 4)  —— 切片，保持维度
a[0, 1]       # shape: (4,)       —— 两个整数索引，降2维
a[0:1, 1:2]   # shape: (1, 1, 4)  —— 两个切片，保持维度
a[0, :, 2]    # shape: (3,)       —— 混合
a[:, :, 0]    # shape: (2, 3)     —— 取每个平面每行第0个元素
```

**规则**：整数索引消除该维度，切片保留该维度。

### 负索引

```python
a = torch.arange(10)
a[-1]     # 9（最后一个）
a[-3:]    # tensor([7, 8, 9])（最后3个）
a[:-2]    # tensor([0, 1, 2, 3, 4, 5, 6, 7])（除了最后2个）
```

### 布尔索引的返回值

```python
a = torch.tensor([[1, 2, 3],
                  [4, 5, 6],
                  [7, 8, 9]])

mask = a > 4
# tensor([[False, False, False],
#         [False,  True,  True],
#         [ True,  True,  True]])

result = a[mask]
# tensor([5, 6, 7, 8, 9])  —— 总是返回 1D！
# 注意：布尔索引返回的是新张量，不共享存储！
```

### `torch.where` 的两种用法

```python
# 用法 1：条件选择（三参数）
x = torch.tensor([1, -2, 3, -4])
y = torch.zeros(4)
z = torch.where(x > 0, x, y)
# z = tensor([1., 0., 3., 0.])

# 用法 2：返回满足条件的索引（单参数）
indices = torch.where(x > 0)
# (tensor([0, 2]),)  —— 返回索引 0 和 2
```

---

## A.7 广播机制深度指南

### 完整广播规则

1. 如果两个张量维数不同，**较少维度的张量左侧补 1**
2. 从右向左逐维比较：
   - 维度相等 -> 通过
   - 其中一个为 1 -> 广播（拉伸到另一个的大小）
   - 都不为 1 且不相等 -> **报错**

### 广播形状推断练习

| A 形状 | B 形状 | 能否广播？ | 结果形状 |
|--------|--------|----------|---------|
| `(5, 3)` | `(3,)` | 是 | `(5, 3)` |
| `(5, 3)` | `(5, 1)` | 是 | `(5, 3)` |
| `(5, 3)` | `(4, 3)` | **否** | ERROR |
| `(5, 1, 3)` | `(1, 4, 3)` | 是 | `(5, 4, 3)` |
| `(3, 1)` | `(1, 4)` | 是 | `(3, 4)` |
| `(2, 1, 3)` | `(4, 3)` | 是 | `(2, 4, 3)` |
| `(5,)` | `(4,)` | **否** | ERROR |
| `(1,)` | `(4,)` | 是 | `(4,)` |
| `()` | `(4, 3)` | 是 | `(4, 3)` |

### 广播与 `matmul` 的区别

**普通运算**（+, -, *, /）：所有维度都广播。

**`matmul`**：最后两维做矩阵乘法，只有前面的 batch 维度广播。

```python
# 普通乘法广播
A = torch.randn(3, 4)    # (3, 4)
B = torch.randn(4)       # (4,)
C = A * B                # (3, 4) —— B 广播到每行

# matmul 广播
A = torch.randn(5, 3, 4)  # (5, 3, 4)
B = torch.randn(4, 2)     # (4, 2)
C = A @ B                  # (5, 3, 2) —— B 在 batch 维广播
```

---

## A.8 形状操作大全

### `view` / `reshape`

```python
a = torch.arange(12)
a.view(3, 4)       # (3, 4)
a.view(3, -1)      # (3, 4)，-1 自动推断
a.view(-1)         # (12,)，展平
a.view(2, 2, 3)    # (2, 2, 3)
```

### `unsqueeze` / `squeeze`

```python
a = torch.arange(3)        # shape: (3,)
a.unsqueeze(0)              # shape: (1, 3)  在前面加维度
a.unsqueeze(1)              # shape: (3, 1)  在后面加维度
a.unsqueeze(0).unsqueeze(0) # shape: (1, 1, 3)

b = torch.zeros(1, 3, 1, 4)
b.squeeze()                 # shape: (3, 4)  移除所有大小为1的维度
b.squeeze(0)                # shape: (3, 1, 4)  只移除第0维
b.squeeze(2)                # shape: (1, 3, 4)  只移除第2维
```

### `permute` / `transpose`

```python
a = torch.randn(2, 3, 4)   # shape: (2, 3, 4)
a.permute(2, 0, 1)          # shape: (4, 2, 3)  任意重排
a.transpose(0, 2)           # shape: (4, 3, 2)  交换两个维度
# 对于 2D 张量，transpose(0,1) 等价于 .t() 或 .T
```

### `expand` vs `repeat`

```python
a = torch.tensor([[1, 2, 3]])  # shape: (1, 3)

# expand: 不分配新内存，只改变 stride（共享存储）
a.expand(4, 3)   # shape: (4, 3)，每行都是 [1,2,3]

# repeat: 分配新内存，物理复制
a.repeat(4, 1)   # shape: (4, 3)，同样效果但独立内存
```

### `cat` / `stack`

```python
a = torch.tensor([1, 2, 3])
b = torch.tensor([4, 5, 6])

torch.cat([a, b])            # tensor([1,2,3,4,5,6])  shape: (6,)
torch.stack([a, b])          # tensor([[1,2,3],[4,5,6]])  shape: (2,3)
torch.stack([a, b], dim=1)   # tensor([[1,4],[2,5],[3,6]])  shape: (3,2)
```

- `cat`: 在**已有维度**上拼接
- `stack`: 在**新维度**上堆叠

---

## A.9 `.item()` 与标量提取

```python
a = torch.tensor(3.14)
a.item()              # 3.14 (Python float)

b = torch.tensor([42])
b.item()              # 42 (Python int/float)

c = torch.tensor([1, 2, 3])
c.item()              # ERROR! 只能用于单元素张量

# 常见用法：记录 loss
loss_value = loss.item()  # 从计算图中提取纯数值
```

---

## A.10 常见 Tensor 考题类型总结

### 类型 1：判断存储共享

> 给一段代码，问哪些变量共享存储。

关键：识别 view 操作 vs 新建操作。

### 类型 2：推断输出值

> `a.cos_()` 后 `a`, `b`, `c` 的值分别是什么？

关键：追踪 in-place 操作对共享存储的影响。

### 类型 3：推断 shape 和 stride

> 给定操作后张量的 shape 和 stride 是什么？是否连续？

关键：掌握 stride 计算规则和连续性判定。

### 类型 4：切片和索引

> 从给定张量中提取特定子集。

关键：`[start:end:step]`、布尔索引、整数索引 vs 切片的维度差异。

### 类型 5：广播判断

> 两个张量能否做运算？结果 shape 是什么？

关键：从右向左对齐、维度相等或为 1。

### 类型 6：view/reshape 能否使用

> 给定张量能否 view 为某个 shape？

关键：总元素数必须相同 + 张量必须连续（view 的要求）。

```python
a = torch.arange(12).view(3, 4)
b = a.t()           # shape (4,3), stride (1,4), 不连续
# b.view(12)        # ERROR! 不连续不能 view
# b.view(2, 6)      # ERROR!
b.reshape(12)        # OK
b.contiguous().view(12)  # OK
```

# Lecture 2 - Linear Algebra I 详细注释

本文档基于 LEARNING_GUIDE.md 的教学框架，对 ECE364 Lecture 2 进行详细的概念解释和注释。

---

## 📚 课程总览

**本节课主要内容：**
1. 回顾计算图（Computation Graphs）
2. 各种矩阵操作

---

## Part 1: 计算图 (Computation Graphs)

### 🎓 教学目标（Pedagogical Intent）

**为什么教授要讲这个？**
- 计算图是理解深度学习框架（如 PyTorch、TensorFlow）自动微分机制的核心
- 这是反向传播算法的基础，是训练神经网络的关键
- 理解计算图有助于调试和优化模型

**核心要点：**
- PyTorch 通过 `requires_grad=True` 自动构建计算图
- 计算图记录了每一步操作及其对应的反向梯度函数

---

### 🧠 概念深入：反向传播与链式法则

#### 复合函数示例

课程使用了一个简单的复合函数来演示：

$$f(x) = \sin(\log(x^2+1))$$

这个函数可以分解为：
- $g(x) = x^2 + 1$ （多项式函数）
- $h(g) = \log(g)$ （对数函数）
- $k(h) = \sin(h)$ （三角函数）

因此：$f(x) = k(h(g(x)))$

#### 链式法则的应用

$$\frac{df}{dx} = \frac{dk}{dh}\bigg|_{h(g)} \cdot \frac{dh}{dg}\bigg|_{g(x)} \cdot \frac{dg}{dx}\bigg|_x$$

代入各个导数：
- $\frac{dk}{dh} = \cos(h)$
- $\frac{dh}{dg} = \frac{1}{g}$
- $\frac{dg}{dx} = 2x$

最终结果：
$$\frac{df}{dx} = \frac{2x\cos(\log(x^2+1))}{x^2+1}$$

---

### 🔍 代码解析：PyTorch 中的计算图构建

```python
import torch

# Function to compute y = sin(log(x^2 + 1))
def func(x):
    g = x**2 + 1       # 步骤1: 平方并加1
    h = torch.log(g)   # 步骤2: 取对数
    k = torch.sin(h)   # 步骤3: 取正弦
    return k

# 创建需要梯度追踪的张量
x = torch.tensor([1.0], requires_grad=True)

# 使用 Adam 优化器
optimizer = torch.optim.Adam([x], lr=0.1)
```

#### 关键概念解释：

| 代码 | 说明 |
|------|------|
| `requires_grad=True` | 告诉 PyTorch 创建计算图，追踪所有操作 |
| `optimizer.zero_grad()` | 清零之前累积的梯度（PyTorch 默认累加梯度） |
| `y.backward()` | 执行反向传播，计算所有 `requires_grad=True` 变量的梯度 |
| `x.grad` | 存储反向传播后计算出的梯度值 |
| `optimizer.step()` | 根据梯度更新参数 |

---

### 🔧 计算图的内部机制

#### 1. 初始化节点

```python
x = torch.tensor([1.0], requires_grad=True)
```

当设置 `requires_grad=True` 时，PyTorch 会：
- 分配一个 `AutogradMeta` 对象
- 这个对象存储图的信息、导数函数和值

#### 2. 构建图节点

```python
g1 = x**2     # 创建 PowBackward0 节点
g = g1 + 1    # 创建 AddBackward0 节点
```

每次对带有 `requires_grad` 标志的张量执行操作时：
- PyTorch 自动创建一个新的计算图节点
- 节点包含 `grad_fn` 字段，指向反向传播时使用的函数

#### 3. 继续构建

```python
h = torch.log(g)  # 创建 LogBackward0 节点
k = torch.sin(h)  # 创建 SinBackward0 节点
```

---

### 🚀 深入与扩展

#### 关键细节

1. **PyTorch 的导数存储**：PyTorch 在 `tools/autograd/derivatives.yaml` 文件中预定义了大多数常用函数的导数规则

2. **自动 vs 手动梯度验证**：代码中同时计算了自动梯度和手动梯度，验证它们相等：
   ```python
   manual = 2*x*torch.cos(torch.log(x**2+1))/(x**2+1)
   # 与 x.grad 比较，确保一致
   ```

#### 工业实践

- 在生产环境中，我们通常使用 `torch.nn.Module` 来封装网络
- TensorBoard 可以可视化计算图（使用 `tensorboard --logdir=runs` 命令）

---

### 🧪 动手实验

**实验 1：改变学习率**
- 尝试将 `lr=0.1` 改为 `lr=0.5` 或 `lr=0.01`
- 预测：学习率过大可能导致震荡，过小则收敛缓慢

**实验 2：改变初始值**
- 尝试将初始值从 `1.0` 改为 `5.0` 或 `-2.0`
- 观察优化路径的变化

---

## Part 2: 机器学习中的线性代数

### 🎓 教学目标

**为什么要学线性代数？**
- 线性代数是机器学习（尤其是深度学习）的核心数学基础
- 神经网络的每一层本质上都是矩阵运算
- 高效的矩阵运算是 GPU 加速的基础

---

### 🧠 基本概念回顾

#### 标量、向量、矩阵和张量

| 概念 | 定义 | 维度 | PyTorch 示例 |
|------|------|------|--------------|
| **标量 (Scalar)** | 单个数字 | 0-D | `torch.tensor(3.14)` |
| **向量 (Vector)** | 一维数字列表 | 1-D | `torch.tensor([1, 2, 3])` |
| **矩阵 (Matrix)** | 二维数字列表 | 2-D | `torch.tensor([[1,2], [3,4]])` |
| **张量 (Tensor)** | N维数字列表 | N-D | `torch.randn(2, 3, 4)` |

**关键理解**：在深度学习中，三维或更高维度的数据统称为"张量"。

---

### 📐 矩阵转置 (Matrix Transpose)

#### 数学定义

矩阵转置就是将矩阵的行和列互换：

$$A=\begin{bmatrix}a_{11} & a_{12} & \ldots & a_{1n}\\a_{21} & a_{22} & \vdots & a_{2n}\\\vdots & \vdots & \ddots & \vdots\\a_{m1} & a_{m2} & \ldots & a_{mn}\end{bmatrix}$$

转置后：

$$A^{T}=\begin{bmatrix}a_{11} & a_{21} & \ldots & a_{m1}\\a_{12} & a_{22} & \vdots & a_{m2}\\\vdots & \vdots & \ddots & \vdots\\a_{1n} & a_{2n} & \ldots & a_{mn}\end{bmatrix}$$

#### PyTorch 实现

```python
import torch
a = torch.tensor([
    [1, 2, 3],
    [1, 2, 3]
])

# 方法1: torch.t() - 只适用于2D张量
transpose_a = torch.t(a)

# 方法2: torch.transpose() - 更通用
transpose_a = torch.transpose(a, 0, 1)  # 交换第0维和第1维
```

#### 🎓 关键要点

- `torch.t()` 只能用于 ≤2D 的张量
- `torch.transpose(tensor, dim0, dim1)` 可以交换任意两个维度
- 转置操作在神经网络中非常常见，如计算权重更新

---

### 🔢 向量内积 (Inner/Dot Product)

#### 数学定义

两个相同大小向量的内积：

$$\vec{a} \cdot \vec{b} = \sum_{i=1}^{n} a_i \times b_i$$

例如：
$$\begin{bmatrix}1\\2\\3\end{bmatrix} \cdot \begin{bmatrix}4\\5\\6\end{bmatrix} = 1\times4 + 2\times5 + 3\times6 = 32$$

#### PyTorch 实现

```python
import torch
a = torch.tensor([1, 2, 3])
b = torch.tensor([4, 5, 6])

ab = torch.dot(a, b)  # 结果: 32
```

#### 🎓 关键要点

1. **向量必须相同大小**：如果尝试对不同大小的向量求内积，会报错
2. **内积是交换律的**：`torch.dot(a, b) == torch.dot(b, a)`
3. **几何意义**：内积衡量两个向量的相似度（方向越相近，内积越大）

---

### 📊 矩阵-向量乘法 (Matrix-Vector Multiplication)

#### 数学定义

矩阵 $A_{m×n}$ 与向量 $\vec{x}_{n×1}$ 的乘积产生向量 $\vec{y}_{m×1}$：

$$\vec{y} = A\vec{x}$$

#### PyTorch 实现

```python
# 使用 torch.mv() - 矩阵-向量乘法
result = torch.mv(A, v)

# 或使用 torch.mm() - 需要reshape向量
result = torch.mm(A, v.view(-1, 1))
```

#### 🎓 为什么 `torch.mv()` 存在？

虽然 `torch.mm()` 也能做矩阵-向量乘法，但 `torch.mv()` 更高效！

课程中的性能测试显示：
- `torch.mv`: ~0.0097 秒
- `torch.mm`: ~0.0123 秒

**原因**：`torch.mv()` 针对矩阵-向量乘法进行了专门优化，避免了不必要的内存分配和计算。

---

### ⊙ Hadamard 积（逐元素乘法）

#### 数学定义

两个相同形状矩阵的逐元素乘法：

$$(A \odot B)_{ij} = A_{ij} \times B_{ij}$$

#### PyTorch 实现

```python
import torch
a = torch.tensor([[1, 2], [3, 4]])
b = torch.tensor([[5, 6], [7, 8]])

# 逐元素乘法
ab = a * b  # 结果: [[5, 12], [21, 32]]
```

#### 🎓 关键要点

- **不要与矩阵乘法混淆**：`*` 是逐元素操作，不是矩阵乘法
- **应用场景**：激活函数的mask、注意力机制中的权重应用

---

### 🔷 矩阵乘法 (Matrix Multiplication)

#### 数学定义

矩阵 $A_{m×n}$ 与矩阵 $B_{n×p}$ 的乘积产生矩阵 $C_{m×p}$：

$$C_{ij} = \sum_{k=1}^{n} A_{ik} \times B_{kj}$$

**关键约束**：第一个矩阵的列数必须等于第二个矩阵的行数！

#### PyTorch 实现

```python
# 方法1: torch.mm() - 仅用于2D矩阵
a = torch.arange(1, 7).view(2, 3)  # 2×3
b = torch.arange(1, 7).view(3, 2)  # 3×2
c = torch.mm(a, b)  # 结果: 2×2

# 方法2: torch.matmul() - 更通用（支持广播）
c = torch.matmul(a, b)
```

#### 🎓 关键要点

1. **矩阵乘法不满足交换律**：$AB \neq BA$
2. **维度必须匹配**：$(m×n) \times (n×p) = (m×p)$
3. **`torch.mm()` vs `torch.matmul()`**：
   - `torch.mm()`: 仅支持2D矩阵，不支持广播
   - `torch.matmul()`: 支持任意维度，支持广播

---

### 🧮 torch.matmul() 详解

`torch.matmul()` 是最通用的矩阵乘法函数，根据输入维度自动选择操作：

| 参数1维度 | 参数2维度 | 执行的操作 |
|-----------|-----------|------------|
| 1D | 1D | 向量内积 (dot product) |
| 2D | 2D | 矩阵乘法 (matrix multiply) |
| 1D | 2D | 向量-矩阵乘法 |
| 2D | 1D | 矩阵-向量乘法 |
| ≥3D | ≥3D | 批量矩阵乘法 (batched matmul) |

#### 示例

```python
# 1D × 1D = 标量
vec_1 = torch.tensor([3, 6, 2])
vec_2 = torch.tensor([4, 1, 9])
result = torch.matmul(vec_1, vec_2)  # = 12 + 6 + 18 = 36

# 2D × 2D = 矩阵
mat_1 = torch.tensor([[1, 2, 3], [4, 3, 8], [1, 7, 2]])
mat_2 = torch.tensor([[2, 4, 1], [1, 3, 6], [2, 6, 5]])
result = torch.matmul(mat_1, mat_2)  # 3×3 矩阵

# 1D × 2D = 向量
result = torch.matmul(vec_1, mat_1)  # 广播后相乘
```

---

## 🚀 总结与扩展

### 本节课的核心收获

1. **计算图**：理解 PyTorch 如何自动构建和追踪计算图，这是自动微分的基础
2. **链式法则**：反向传播本质上是链式法则的系统化应用
3. **张量操作**：掌握转置、内积、矩阵乘法等基本操作

### 工业实践建议

| 操作 | 推荐函数 | 原因 |
|------|----------|------|
| 向量内积 | `torch.dot()` | 专门优化 |
| 矩阵-向量乘法 | `torch.mv()` | 比 `mm` 更快 |
| 2D矩阵乘法 | `torch.mm()` | 简洁明确 |
| 通用矩阵乘法 | `torch.matmul()` | 支持广播和批量操作 |
| 逐元素乘法 | `*` 或 `torch.mul()` | - |

### 🧪 动手实验建议

1. **验证梯度计算**：尝试更复杂的复合函数，比较自动梯度和手动推导
2. **性能测试**：对比不同矩阵操作函数的性能
3. **维度错误调试**：故意制造维度不匹配的情况，学会读懂错误信息

---

## Part 3: PyTorch 实用技巧补充

### 🔧 `.item()` 函数

`.item()` 用于**从只包含单个元素的张量中提取 Python 标量值**。

```python
import torch

x = torch.tensor([3.14])
print(x)        # tensor([3.1400])  ← 仍然是张量类型
print(x.item()) # 3.14              ← 纯 Python float
```

**为什么需要 `.item()`？**

| 不用 `.item()` | 用 `.item()` |
|---------------|-------------|
| `tensor([0.7692])` | `0.7692` |
| 无法直接用于 f-string 格式化 | 可以用 `:.4f` 等格式化 |
| 仍占用 GPU/计算图内存 | 纯 Python 数值，轻量 |

**注意**：只能用于**单元素张量**，多元素会报错：
```python
torch.tensor([1, 2, 3]).item()  # ❌ RuntimeError
```

---

### 🖨️ Python 格式化 print (f-string)

Lecture 2 中使用了格式化输出：

```python
print(f"Iteration {i}, x: {x.item():.4f}, y: {y.item():.6f}")
#                  ↑           ↑    ↑
#                  │           │    └─ 保留6位小数
#                  │           └─ 提取张量中的数值
#                  └─ 直接插入变量 i
```

#### 常用格式说明符

| 格式 | 含义 | 示例 | 输出 |
|------|------|------|------|
| `:.4f` | 保留4位小数 | `f"{3.14159:.4f}"` | `3.1416` |
| `:.2f` | 保留2位小数 | `f"{3.14159:.2f}"` | `3.14` |
| `:8.4f` | 总宽度8，小数4位 | `f"{3.14:8.4f}"` | `  3.1400` |
| `:.2e` | 科学计数法 | `f"{1234.5:.2e}"` | `1.23e+03` |
| `:.2%` | 百分比 | `f"{0.856:.2%}"` | `85.60%` |
| `:5d` | 整数宽度5 | `f"{42:5d}"` | `   42` |
| `:<10` | 左对齐，宽度10 | `f"{'AI':<10}"` | `AI        ` |
| `:>10` | 右对齐，宽度10 | `f"{'AI':>10}"` | `        AI` |

---

### 📊 TensorBoard 可视化代码解析

```python
import torch
from torch.utils.tensorboard import SummaryWriter

# 创建 TensorBoard 日志写入器
writer = SummaryWriter('runs/experiment_2')

# 定义神经网络类
class OurNet(torch.nn.Module):
    def __init__(self):
        super(OurNet, self).__init__()  # 调用父类构造函数
    
    def forward(self, x):
        # 复合函数 f(x) = sin(log(x²+1))
        g1 = x**2
        g = g1 + 1
        h = torch.log(g)
        k = torch.sin(h)
        return k

graph = OurNet()
writer.add_graph(graph, torch.randn((1)))  # 记录计算图
writer.close()

# 查看命令: tensorboard --logdir=runs
```

| 组件 | 作用 |
|------|------|
| `torch.nn.Module` | PyTorch 所有神经网络的基类 |
| `forward()` | 定义前向传播逻辑 |
| `SummaryWriter` | TensorBoard 日志记录器 |
| `add_graph()` | 将网络结构可视化记录 |

---

### 📏 1D 张量的显示方式

```python
a = torch.tensor([1, 2, 3])
print(a)        # tensor([1, 2, 3])  ← 横着显示
print(a.shape)  # torch.Size([3])    ← 只有一个维度
```

**核心理解：1D 张量既不是行向量也不是列向量，它只是一个"序列"。**

| 类型 | 代码 | Shape | 显示 |
|------|------|-------|------|
| 1D 张量 | `torch.tensor([1,2,3])` | `(3,)` | `tensor([1, 2, 3])` |
| 行向量 | `torch.tensor([[1,2,3]])` | `(1, 3)` | `tensor([[1, 2, 3]])` |
| 列向量 | `torch.tensor([[1],[2],[3]])` | `(3, 1)` | 竖着显示 |

**转换方法：**
```python
a = torch.tensor([1, 2, 3])
col = a.view(-1, 1)   # 转成列向量 (3, 1)
row = a.view(1, -1)   # 转成行向量 (1, 3)
```

---

### 🔢 `torch.arange()` - 创建等差序列

类似 Python 的 `range()`，但返回张量。

```python
# 基本用法: arange(end)
a = torch.arange(5)           # tensor([0, 1, 2, 3, 4])

# 指定起点: arange(start, end)
b = torch.arange(1, 6)        # tensor([1, 2, 3, 4, 5])

# 指定步长: arange(start, end, step)
c = torch.arange(0, 10, 2)    # tensor([0, 2, 4, 6, 8])

# 支持浮点数
d = torch.arange(0, 1, 0.2)   # tensor([0.0, 0.2, 0.4, 0.6, 0.8])
```

---

### 🔄 `tensor.view()` - 改变张量形状

**不改变数据，只改变"看"数据的方式。**

```python
a = torch.arange(1, 7)  # tensor([1, 2, 3, 4, 5, 6]), shape: (6,)

# 变成 2行3列
b = a.view(2, 3)
# tensor([[1, 2, 3],
#         [4, 5, 6]])

# 变成 3行2列
c = a.view(3, 2)
# tensor([[1, 2],
#         [3, 4],
#         [5, 6]])
```

#### `-1` 的妙用：自动计算维度

```python
a = torch.arange(12)  # 12个元素

a.view(3, -1)    # 3行，列数自动算 → (3, 4)
a.view(-1, 4)    # 4列，行数自动算 → (3, 4)
a.view(2, -1, 3) # → (2, 2, 3)
```

#### `view()` vs `reshape()`

| 特性 | `view()` | `reshape()` |
|------|----------|-------------|
| 要求内存连续 | ✅ 必须 | ❌ 不必须 |
| 可能复制数据 | ❌ 从不 | ✅ 必要时会 |
| 推荐场景 | 确定内存连续时 | 不确定时更安全 |

---

### ✂️ 张量切片 (Slicing)

与 Python/NumPy 切片语法相同：`tensor[start:end:step]`

```python
a = torch.arange(10)  # tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])

# 基本切片
a[2:5]      # tensor([2, 3, 4])       索引2到4
a[:3]       # tensor([0, 1, 2])       前3个
a[7:]       # tensor([7, 8, 9])       从索引7到末尾
a[::2]      # tensor([0, 2, 4, 6, 8]) 每隔一个取

# 负索引
a[-1]       # tensor(9)               最后一个
a[-3:]      # tensor([7, 8, 9])       最后3个
```

#### 2D 张量切片

```python
b = torch.arange(1, 10).view(3, 3)
# tensor([[1, 2, 3],
#         [4, 5, 6],
#         [7, 8, 9]])

b[0]        # tensor([1, 2, 3])       第0行
b[:, 0]     # tensor([1, 4, 7])       第0列
b[0:2]      # 前2行
b[:, 1:]    # 第1列之后的所有列
b[0:2, 1:3] # 子矩阵
b[1, 2]     # tensor(6)               单个元素
```

---

## Part 4: 高维张量乘法与广播机制

### 🌐 广播机制 (Broadcasting)

广播是一种自动扩展张量维度的机制，使得**不同形状的张量可以进行运算**。

#### 广播规则

**从右向左逐维比较，满足以下任一条件即可广播：**

1. **维度相等**
2. **其中一个维度为 1**
3. **其中一个张量缺少该维度**

```
张量A:      (4, 3)
张量B:         (3)
           ─────────
比较结果:   ✅  ✅     → 可以广播！
结果shape: (4, 3)
```

#### 广播示例

```python
# 标量与张量
a = torch.tensor([[1, 2], [3, 4]])  # (2, 2)
b = 10
result = a + b  # 10 被广播成 [[10,10], [10,10]]

# 向量与矩阵
a = torch.tensor([[1, 2, 3],    # (2, 3)
                  [4, 5, 6]])
b = torch.tensor([10, 20, 30])  # (3,)
result = a + b
# tensor([[11, 22, 33],
#         [14, 25, 36]])

# 列向量与行向量 → 生成矩阵
col = torch.tensor([[1], [2], [3]])  # (3, 1)
row = torch.tensor([10, 20, 30])     # (3,)
result = col + row
# tensor([[11, 21, 31],
#         [12, 22, 32],
#         [13, 23, 33]])
```

#### 广播对齐可视化

```
规则：从右向左对齐，缺的维度用 1 补齐

    A: (8, 1, 6, 1)
    B:    (7, 1, 5)
─────────────────────
补齐: (8, 1, 6, 1)
      (1, 7, 1, 5)
─────────────────────
结果: (8, 7, 6, 5)    ← 每个维度取最大值
```

**不能广播的情况：**
```
    A: (3, 4)
    B: (2, 4)
─────────────
比较: 3 vs 2  ❌ 都不是1，且不相等 → 无法广播！
```

---

### 📐 `torch.matmul()` 的高维广播

对于 `matmul`，广播只作用于 **batch 维度**（非最后两维），最后两维必须满足矩阵乘法规则。

#### 规则

```
A: (..., m, n)  ← 最后两维是矩阵
B: (..., n, p)  ← n 必须匹配
─────────────────
结果: (..., m, p)  ← batch 维度广播
```

#### 高维 matmul 规则表

| A shape | B shape | 结果 shape | 说明 |
|---------|---------|-----------|------|
| `(m, n)` | `(n, p)` | `(m, p)` | 基本矩阵乘法 |
| `(b, m, n)` | `(n, p)` | `(b, m, p)` | B 广播到每个 batch |
| `(b, m, n)` | `(b, n, p)` | `(b, m, p)` | 逐 batch 相乘 |
| `(b1, b2, m, n)` | `(b2, n, p)` | `(b1, b2, m, p)` | 多层 batch 广播 |

---

### 🔍 3D × 1D 乘法详解

Lecture 2 中的例子：

```python
mat_1 = torch.randn(2, 3, 3)  # shape: (2, 3, 3) - 2个 3×3 矩阵
mat_2 = torch.randn(3)        # shape: (3,) - 1个向量

result = torch.matmul(mat_1, mat_2)  # shape: (2, 3)
```

**理解维度：**
```
mat_1: (2, 3, 3)
        ↑  ↑  ↑
        │  │  └─ 每个矩阵有 3 列
        │  └──── 每个矩阵有 3 行
        └─────── 有 2 个这样的矩阵 (batch)

mat_2: (3,)
        ↑
        └─ 一个长度为 3 的向量
```

**运算过程：**
```
mat_1[0] × mat_2 → result[0]    # (3,3) × (3,) = (3,)
mat_1[1] × mat_2 → result[1]    # (3,3) × (3,) = (3,)

最终结果 shape: (2, 3)
```

**具体计算示例：**
```python
mat_1 = torch.tensor([
    [[1, 2, 3],      # 第一个 3×3 矩阵
     [4, 5, 6],
     [7, 8, 9]],
    [[1, 0, 0],      # 第二个矩阵（单位矩阵）
     [0, 1, 0],
     [0, 0, 1]]
])

mat_2 = torch.tensor([1, 2, 3])

result = torch.matmul(mat_1, mat_2)
# tensor([[14, 32, 50],    ← [1,2,3]·[1,2,3]=14, [4,5,6]·[1,2,3]=32, ...
#         [ 1,  2,  3]])   ← 单位矩阵 × 向量 = 向量本身
```

---

### 🚀 实际应用：Attention 机制

```python
# Transformer 中的注意力计算
batch_size = 32
seq_len = 100
num_heads = 8
d_k = 64

Q = torch.randn(batch_size, num_heads, seq_len, d_k)  # (32, 8, 100, 64)
K = torch.randn(batch_size, num_heads, seq_len, d_k)  # (32, 8, 100, 64)

# Q × K^T
attention = torch.matmul(Q, K.transpose(-2, -1))  # (32, 8, 100, 100)

# 每个 batch、每个 head 独立计算 (100, 64) × (64, 100) = (100, 100)
```

---

### 📋 张量操作速查表

```python
# 创建
torch.arange(5)              # [0,1,2,3,4]
torch.arange(1, 6)           # [1,2,3,4,5]
torch.arange(0, 10, 2)       # [0,2,4,6,8]

# 形状操作
x.view(2, 3)                 # 变形为 2×3
x.view(-1, 3)                # 行数自动计算
x.unsqueeze(0)               # 在第0维添加维度
x.squeeze()                  # 移除大小为1的维度

# 切片
x[1:4]                       # 索引1到3
x[:, 0]                      # 第0列
x[0:2, 1:3]                  # 子矩阵

# 矩阵乘法
torch.dot(a, b)              # 向量点积
torch.mv(A, v)               # 矩阵-向量
torch.mm(A, B)               # 2D矩阵乘法
torch.matmul(A, B)           # 通用（支持广播）
A @ B                        # matmul 简写

# 检查广播
torch.broadcast_shapes(a.shape, b.shape)
```

---

## 📖 参考资源

1. [PyTorch Computational Graphs](https://pytorch.org/blog/computational-graphs-constructed-in-pytorch/)
2. [PyTorch Autograd Engine](https://pytorch.org/blog/overview-of-pytorch-autograd-engine/)
3. [PyTorch Internals](http://blog.ezyang.com/2019/05/pytorch-internals/)
4. [PyTorch Broadcasting Semantics](https://pytorch.org/docs/stable/notes/broadcasting.html)
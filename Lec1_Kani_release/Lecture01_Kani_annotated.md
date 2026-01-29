# Lecture 1 - PyTorch 存储、索引、数据类型与函数 详细注释

本文档基于 LEARNING_GUIDE.md 的教学框架，对 ECE364 Lecture 1 进行详细的概念解释和注释。

---

## 📚 课程总览

**本节课主要内容：**
1. 张量存储 (Tensor Storage)
2. 内存连续性 (Contiguity)
3. 高级切片和索引 (Advanced Slicing and Indexing)
4. 常用激活函数 (Common Activation Functions)
5. 复合函数的导数 (Multi-function Derivations)
6. 计算图 (Computation Graph)

---

## Part 1: 张量存储 (Tensor Storage)

### 🎓 教学目标（Pedagogical Intent）

**为什么教授要讲这个？**
- 理解数据在内存中的存储方式是优化性能的基础
- 深度学习涉及大量数据，内存管理至关重要
- CPU 和 GPU 之间的数据传输是常见的性能瓶颈

**核心要点：**
- 数据存储位置影响计算速度
- PyTorch 提供了灵活的内存管理工具

---

### 🧠 概念深入：内存层次结构

```
速度快 ←──────────────────────────────→ 容量大
┌─────────┬─────────┬─────────┬─────────┐
│ 寄存器  │ L1/L2   │   RAM   │  磁盘   │
│ (最快)  │ Cache   │         │ (最慢)  │
└─────────┴─────────┴─────────┴─────────┘
```

**关键问题（开发数据密集型应用时必须考虑）：**
- 数据在哪里？
- 如何把数据传输到需要的地方？
- 所有数据能否一次性放入内存？
- 是否需要从磁盘反复加载数据？

---

### 🔍 代码解析：张量存储函数

```python
import torch
a = torch.randn([4, 3])

# 检查张量是否在连续内存中
a.is_contiguous()           # True/False

# 获取张量的形状/大小
a.size()                    # torch.Size([4, 3])
a.shape                     # torch.Size([4, 3])
a.size(1)                   # 3 (第1维的大小)

# 获取内存地址
a.storage().data_ptr()      # 内存地址（整数）

# CPU/GPU 数据传输
b = a.cpu()                 # 复制到 CPU（如果已在 CPU 则返回相同引用）
c = a.cuda()                # 复制到 GPU（需要 CUDA 支持）

# 元素大小
a.element_size()            # 每个元素的字节数（float32 = 4字节）

# 步长
a.stride()                  # 每个维度的步长
```

#### 关键概念：视图 (View) vs 副本 (Copy)

```python
a = torch.randn([4, 3])
b = a.cpu()  # 如果 a 已在 CPU，b 和 a 共享同一内存！

print(a.storage().data_ptr())  # 例如: 4699699392
print(b.storage().data_ptr())  # 相同: 4699699392

a[1, 1] = 0  # 修改 a
print(b[1, 1])  # b 也被修改了！→ 0
```

**🚨 重要警告**：当两个张量共享存储时，修改一个会影响另一个！

---

## Part 2: 内存连续性 (Contiguity)

### 🎓 教学目标

**为什么连续性重要？**
- 连续内存访问可以利用 CPU/GPU 缓存，显著提升性能
- 某些操作（如 `view()`）要求张量必须连续
- 理解连续性有助于调试性能问题

---

### 🧠 概念深入：什么是连续性？

**连续张量**：元素在内存中按行优先顺序连续存储。

```python
a = torch.tensor([[0, 1, 2],
                  [3, 4, 5],
                  [6, 7, 8]])
# 内存布局: [0, 1, 2, 3, 4, 5, 6, 7, 8]
# a.is_contiguous() → True
```

**非连续张量**：元素在内存中不连续（例如切片、转置后）。

```python
b = a[1:3, 1:3]  # 子矩阵 [[4, 5], [7, 8]]
# 内存中实际是: [..., 4, 5, 6, 7, 8, ...]
#                    ↑  ↑     ↑  ↑
#                    b的元素是跳跃的！
# b.is_contiguous() → False
```

**图示：**
```
原始矩阵 a 的内存布局:
┌───┬───┬───┬───┬───┬───┬───┬───┬───┐
│ 0 │ 1 │ 2 │ 3 │ 4 │ 5 │ 6 │ 7 │ 8 │
└───┴───┴───┴───┴───┴───┴───┴───┴───┘

切片 b = a[1:3, 1:3] 的视图:
                    ┌───┬───┐   ┌───┬───┐
                    │ 4 │ 5 │   │ 7 │ 8 │
                    └───┴───┘   └───┴───┘
                    ↑ 中间有间隔（元素 6），所以不连续
```

---

### 🔍 性能对比实验

```python
import torch
import time

data = torch.randn(1000, 1000)

# 转置会创建非连续张量
non_contiguous = data.transpose(0, 1)
print(non_contiguous.is_contiguous())  # False

# 创建连续副本
contiguous = non_contiguous.contiguous()

# 非连续张量的矩阵乘法
start = time.time()
result1 = torch.matmul(non_contiguous, non_contiguous)
print(f"非连续: {time.time() - start:.4f}s")  # ~0.0026s

# 连续张量的矩阵乘法
start = time.time()
result2 = torch.matmul(contiguous, contiguous)
print(f"连续: {time.time() - start:.4f}s")    # ~0.0018s
```

**结论**：连续张量的操作通常快 30-50%！

---

### 📋 连续性相关函数

| 函数 | 作用 |
|------|------|
| `tensor.is_contiguous()` | 检查是否连续 |
| `tensor.contiguous()` | 返回连续副本（如已连续则返回自身） |
| `tensor.stride()` | 返回步长（每维跳过多少元素） |

**步长解释：**
```python
a = torch.arange(12).view(3, 4)
print(a.stride())  # (4, 1)
# 意味着：行方向跳4个元素，列方向跳1个元素

b = a.t()  # 转置
print(b.stride())  # (1, 4) - 步长变了，不连续！
```

---

## Part 3: 索引 (Indexing)

### 🎓 基本索引

```python
a = torch.arange(12).view([4, 3])
# tensor([[ 0,  1,  2],
#         [ 3,  4,  5],
#         [ 6,  7,  8],
#         [ 9, 10, 11]])

# 基本切片
b = a[1:3, 1:2]  # 行1-2，列1
# tensor([[4],
#         [7]])

# 修改 b 会影响 a（共享存储）！
b[1, 0] = 0
# a 变成:
# tensor([[ 0,  1,  2],
#         [ 3,  4,  5],
#         [ 6,  0,  8],  ← 这里被修改了
#         [ 9, 10, 11]])
```

---

### 🔍 高级切片语法

```python
a = torch.arange(100).view(10, 10)

# [start:end:step] 语法
b = a[::2, 1:5:3]
#   ↑      ↑
#   │      └─ 列：从1到5，步长3 → 列1和列4
#   └─ 行：每隔一行 → 行0,2,4,6,8

# 结果是 5×2 的张量
# tensor([[ 1,  4],
#         [21, 24],
#         [41, 44],
#         [61, 64],
#         [81, 84]])
```

**⚠️ 注意**：PyTorch 不支持负步长！（不能用 `[::-1]` 反转）

---

### 🧮 高级索引

#### 布尔索引

```python
a = torch.randn(3, 4)
mask = a > 0
b = a[mask]  # 返回所有大于0的元素（1D张量）
```

#### `torch.where()` - 条件选择

```python
x = torch.randn(2, 3)
y = torch.ones(2, 3)

# 如果 x>0 选 x，否则选 y
z = torch.where(x > 0, x, y)
```

**图示：**
```
x = [[-0.5,  1.2, -0.3],    y = [[1, 1, 1],
     [ 0.8, -1.1,  2.0]]         [1, 1, 1]]

条件 x>0:
     [[False, True, False],
      [True, False, True]]

结果 z:
     [[1.0,  1.2,  1.0],    ← 负数位置用 y 的值
      [0.8,  1.0,  2.0]]    ← 正数位置保留 x 的值
```

---

## Part 4: PyTorch 函数

### 🎓 基本逐元素函数

```python
import torch

a = torch.tensor([1.0, 2.0, 3.0])

torch.exp(a)    # e^x: [2.718, 7.389, 20.086]
torch.log(a)    # ln(x): [0, 0.693, 1.099]
torch.sqrt(a)   # √x: [1, 1.414, 1.732]
torch.sin(a)    # sin(x)
torch.cos(a)    # cos(x)
torch.abs(a)    # |x|
torch.pow(a, 2) # x²: [1, 4, 9]
```

---

## Part 5: 激活函数 (Activation Functions)

### 🎓 教学目标

**为什么需要激活函数？**
- 引入非线性，使神经网络能学习复杂模式
- 不同激活函数有不同特性，适用于不同场景
- 激活函数的选择影响训练速度和效果

---

### 📈 ReLU (Rectified Linear Unit)

**数学定义：**
$$\text{ReLU}(x) = \max(0, x)$$

**图形：**
```
      y
      │    /
      │   /
      │  /
──────┼─/────── x
      │
```

**PyTorch 实现：**
```python
relu = torch.nn.ReLU()
a = torch.linspace(-3, 3, 1000)
b = relu(a)

# 或使用函数式接口
b = torch.nn.functional.relu(a)
```

**特点：**
- 计算简单高效
- 缓解梯度消失问题
- 可能导致"神经元死亡"（永远输出0）

---

### 📈 Sigmoid 函数

**数学定义：**
$$\sigma(x) = \frac{1}{1 + e^{-x}}$$

**图形：**
```
      y
    1 │    ────────
      │   /
  0.5 │──/
      │ /
    0 │/────────── x
```

**PyTorch 实现：**
```python
sigmoid = torch.nn.Sigmoid()
a = torch.linspace(-10, 10, 1000)
b = sigmoid(a)
```

**特点：**
- 输出范围 (0, 1)，适合概率输出
- 容易梯度消失（输入很大或很小时）
- 输出不以0为中心

#### Sigmoid 变体

**带温度参数（控制陡峭程度）：**
$$\sigma(x, \tau) = \frac{1}{1 + e^{-x/\tau}}$$

```python
def sigmoid_with_temperature(x, tau):
    return 1 / (1 + torch.exp(-x / tau))

# tau=0.25: 更陡峭
# tau=1: 标准 sigmoid
# tau=4: 更平缓
```

**带偏移参数（移动中心点）：**
$$\sigma(x, b) = \frac{1}{1 + e^{-(x-b)}}$$

```python
def sigmoid_with_shift(x, b):
    return 1 / (1 + torch.exp(-(x - b)))
```

---

### 📈 Softmax 函数

**数学定义：**
$$\text{softmax}(x_i) = \frac{e^{x_i}}{\sum_j e^{x_j}}$$

**核心特性：**
- 将任意向量转换为概率分布
- 所有输出之和 = 1
- 保持相对大小关系（大的变大）

**PyTorch 实现：**
```python
a = torch.randn(2, 4)

# 沿维度0（列）做 softmax，每列和为1
b = torch.nn.functional.softmax(a, dim=0)

# 沿维度1（行）做 softmax，每行和为1
c = torch.nn.functional.softmax(a, dim=1)

# 使用 nn.Softmax 类
softmax = torch.nn.Softmax(dim=1)
d = softmax(a)
```

#### 🎓 为什么用 Softmax 而不是简单归一化？

**对比 LinearNormalize：**
$$\text{LinearNormalize}(x_i) = \frac{x_i}{\sum_j x_j}$$

**Softmax 的优势：**

1. **处理负数**：LinearNormalize 对负数会产生负概率，Softmax 不会
2. **平移不变性**：对所有元素加常数，Softmax 结果不变
   ```python
   x = torch.tensor([1.0, 2.0, 3.0])
   softmax(x) == softmax(x + 100)  # True!
   ```

---

## Part 6: 导数与链式法则

### 🎓 教学目标

**为什么要学导数？**
- 导数是梯度下降优化的基础
- 理解链式法则才能理解反向传播
- 为计算图的自动微分做铺垫

---

### 🧠 导数的定义

**导数 = 函数的斜率**

$$\frac{df}{dx} = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$$

**例子**：计算 $f(x) = x^2$ 的导数

$$\frac{d(x^2)}{dx} = \lim_{h \to 0} \frac{(x+h)^2 - x^2}{h} = \lim_{h \to 0} \frac{2xh + h^2}{h} = 2x$$

---

### 📋 常用导数公式

| 函数 $f(x)$ | 导数 $\frac{df}{dx}$ |
|-------------|---------------------|
| $x^p$ | $px^{p-1}$ |
| $e^x$ | $e^x$ |
| $\ln(x)$ | $\frac{1}{x}$ |
| $\sin(x)$ | $\cos(x)$ |
| $\cos(x)$ | $-\sin(x)$ |

---

### 🔗 链式法则

**对于复合函数 $f(x) = k(h(g(x)))$：**

$$\frac{df}{dx} = \frac{dk}{dh} \cdot \frac{dh}{dg} \cdot \frac{dg}{dx}$$

**例子**：$f(x) = \sin(\log(x^2 + 1))$

分解：
- $g(x) = x^2 + 1$
- $h(g) = \log(g)$
- $k(h) = \sin(h)$

计算各个导数：
- $\frac{dg}{dx} = 2x$
- $\frac{dh}{dg} = \frac{1}{g} = \frac{1}{x^2+1}$
- $\frac{dk}{dh} = \cos(h) = \cos(\log(x^2+1))$

链式法则组合：
$$\frac{df}{dx} = \cos(\log(x^2+1)) \cdot \frac{1}{x^2+1} \cdot 2x = \frac{2x\cos(\log(x^2+1))}{x^2+1}$$

---

## Part 7: 计算图 (Computation Graph)

### 🎓 教学目标

**为什么需要计算图？**
- 自动化链式法则的计算
- 是 PyTorch 自动微分的核心机制
- 理解计算图有助于调试和优化

---

### 🧠 概念深入

**计算图**：将复合函数表示为有向图，节点是操作，边是数据流。

**例子**：$f(x) = \sin(\log(x^2 + 1))$

```
   x
   │
   ▼
 [x²] ← PowBackward
   │
   ▼
 [+1] ← AddBackward
   │
   ▼
 [log] ← LogBackward
   │
   ▼
 [sin] ← SinBackward
   │
   ▼
   f
```

---

### 🔍 TensorBoard 可视化

```python
from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter('runs/experiment_1')

# 创建一个简单的网络
softmax = torch.nn.Softmax(dim=1)
relu = torch.nn.ReLU()
tanh = torch.nn.Tanh()
graph = torch.nn.Sequential(tanh, relu, softmax)

# 记录计算图
writer.add_graph(graph, torch.randn((5, 7)))
writer.close()

# 运行: tensorboard --logdir=runs
```

---

## 🚀 总结与扩展

### 本节课的核心收获

1. **内存管理**：理解张量存储、连续性对性能的影响
2. **索引操作**：掌握基本和高级索引，理解视图 vs 副本
3. **激活函数**：ReLU、Sigmoid、Softmax 的特性和使用场景
4. **导数与链式法则**：为理解反向传播打基础
5. **计算图**：PyTorch 自动微分的核心概念

---

### 📋 函数速查表

#### 张量属性

```python
tensor.is_contiguous()     # 检查连续性
tensor.contiguous()        # 返回连续副本
tensor.storage().data_ptr() # 内存地址
tensor.stride()            # 步长
tensor.shape / tensor.size() # 形状
tensor.element_size()      # 每元素字节数
tensor.cpu() / tensor.cuda() # 设备传输
```

#### 索引操作

```python
a[start:end:step]          # 切片
a[mask]                    # 布尔索引
torch.where(cond, x, y)    # 条件选择
```

#### 激活函数

```python
torch.nn.ReLU()            # max(0, x)
torch.nn.Sigmoid()         # 1/(1+e^-x)
torch.nn.Softmax(dim=d)    # 归一化为概率
torch.nn.Tanh()            # 双曲正切

# 函数式接口
torch.nn.functional.relu(x)
torch.nn.functional.sigmoid(x)
torch.nn.functional.softmax(x, dim=d)
```

---

### 🧪 动手实验建议

1. **连续性实验**：创建各种切片和转置，检查连续性，测量性能差异
2. **Sigmoid 变体**：实现带温度和偏移的 sigmoid，画图观察变化
3. **手动求导**：选一个复合函数，手动用链式法则求导，与 PyTorch 的 `.backward()` 对比

---

## 📖 参考资源

1. [PyTorch Tensor Views](https://pytorch.org/docs/stable/tensor_view.html)
2. [PyTorch nn.functional](https://pytorch.org/docs/stable/nn.functional.html)
3. [PyTorch Autograd Mechanics](https://pytorch.org/docs/stable/notes/autograd.html)

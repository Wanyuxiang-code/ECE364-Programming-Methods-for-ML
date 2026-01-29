# Lecture 0 - PyTorch 基础与张量入门 详细注释

本文档基于 LEARNING_GUIDE.md 的教学框架，对 ECE364 Lecture 0 进行详细的概念解释和注释。

---

## 📚 课程总览

**本节课主要内容：**
1. PyTorch 简介
2. 张量 (Tensor) 基础
3. 张量操作
4. 张量视图 (Views)
5. 张量步长 (Strides)
6. 张量组合与维度操作

---

## Part 1: PyTorch 简介

### 🎓 教学目标

**为什么选择 PyTorch？**
- 动态计算图，调试更方便
- Python 风格，易于学习
- 强大的 GPU 加速支持
- 工业界和学术界广泛使用

**课程目标：**
- 学习机器学习基础（线性代数、回归、分类）
- 构建深度神经网络
- 大语言模型基础

---

## Part 2: 张量基础 (Introduction to Tensors)

### 🎓 什么是张量？

**张量 = 多维数组**，是 PyTorch 中最基本的数据结构。

| 维度 | 数学名称 | 例子 |
|------|----------|------|
| 0D | 标量 (Scalar) | 单个数字 `5` |
| 1D | 向量 (Vector) | `[1, 2, 3]` |
| 2D | 矩阵 (Matrix) | 表格、图像（灰度） |
| 3D | 3阶张量 | 彩色图像 (H×W×C) |
| 4D | 4阶张量 | 批量图像 (B×C×H×W) |

---

### 🔧 创建张量的方法

#### 1. 从 Python 列表创建

```python
import torch

# 从列表创建
a = [[1, 2, 3], [4, 5, 6]]
a_tensor = torch.tensor(a)
print(a_tensor)
# tensor([[1, 2, 3],
#         [4, 5, 6]])
```

#### 2. 特殊初始化函数

```python
shape = (2, 3, 4)

# 随机张量 (0-1 均匀分布)
rand_tensor = torch.rand(shape)

# 全 1 张量
ones_tensor = torch.ones(shape)

# 全 0 张量
zeros_tensor = torch.zeros(shape)

# 标准正态分布随机张量
randn_tensor = torch.randn(shape)

# 等差序列
arange_tensor = torch.arange(0, 10, 2)  # [0, 2, 4, 6, 8]

# 等间距序列
linspace_tensor = torch.linspace(0, 1, 5)  # [0, 0.25, 0.5, 0.75, 1]

# 单位矩阵
eye_tensor = torch.eye(3)  # 3×3 单位矩阵

# 未初始化张量（快但值随机）
empty_tensor = torch.empty(shape)

# 指定值填充
full_tensor = torch.full(shape, 7)  # 全部填充 7
```

---

### 📋 张量属性

```python
tensor = torch.rand(3, 4)

# 形状
tensor.shape        # torch.Size([3, 4])
tensor.size()       # torch.Size([3, 4])
tensor.size(0)      # 3 (第0维大小)

# 数据类型
tensor.dtype        # torch.float32

# 存储设备
tensor.device       # cpu 或 cuda:0

# 元素总数
tensor.numel()      # 12

# 维度数
tensor.ndim         # 2
```

#### 常用数据类型

| 类型 | PyTorch 表示 | 说明 |
|------|-------------|------|
| 32位浮点 | `torch.float32` / `torch.float` | **默认类型** |
| 64位浮点 | `torch.float64` / `torch.double` | 高精度 |
| 32位整数 | `torch.int32` / `torch.int` | |
| 64位整数 | `torch.int64` / `torch.long` | 索引常用 |
| 布尔 | `torch.bool` | True/False |

---

### 🔢 张量索引

#### 基本索引

```python
a = torch.arange(12).view(3, 4)
# tensor([[ 0,  1,  2,  3],
#         [ 4,  5,  6,  7],
#         [ 8,  9, 10, 11]])

# 单元素
a[1, 2]         # tensor(6)

# 行/列
a[0]            # tensor([0, 1, 2, 3]) - 第0行
a[:, 1]         # tensor([1, 5, 9]) - 第1列

# 切片
a[0:2, 1:3]     # tensor([[1, 2], [5, 6]])
a[::2]          # 每隔一行: tensor([[0,1,2,3], [8,9,10,11]])
```

#### 高级索引

```python
# 布尔索引
mask = a > 5
a[mask]         # tensor([6, 7, 8, 9, 10, 11])

# 花式索引
indices = torch.tensor([0, 2])
a[indices]      # 选择第0和第2行
```

---

## Part 3: 基本张量操作

### 🧮 算术运算

```python
a = torch.tensor([[1, 2], [3, 4]], dtype=torch.float)
b = torch.tensor([[5, 6], [7, 8]], dtype=torch.float)

# 加法
a + b           # 或 torch.add(a, b)

# 减法
a - b           # 或 torch.sub(a, b)

# 乘法（逐元素）
a * b           # 或 torch.mul(a, b)

# 除法
a / b           # 或 torch.div(a, b)

# 矩阵乘法
a @ b           # 或 torch.matmul(a, b)
```

---

### 📐 逐元素函数

```python
a = torch.tensor([1.0, 2.0, 3.0])

torch.exp(a)     # e^x
torch.log(a)     # ln(x)
torch.sqrt(a)    # √x
torch.sin(a)     # sin(x)
torch.cos(a)     # cos(x)
torch.abs(a)     # |x|
torch.pow(a, 2)  # x²
torch.clamp(a, min=0, max=2)  # 截断到 [0, 2]
```

---

### ⚡ 原地操作 (In-place Operations)

**原地操作**：直接修改张量，不创建新张量。函数名以 `_` 结尾。

```python
a = torch.tensor([1.0, 2.0, 3.0])

# 普通操作（创建新张量）
b = a.add(1)     # a 不变，b = [2, 3, 4]

# 原地操作（直接修改 a）
a.add_(1)        # a 变成 [2, 3, 4]
```

**常用原地操作：**
```python
tensor.add_(x)      # 加
tensor.sub_(x)      # 减
tensor.mul_(x)      # 乘
tensor.div_(x)      # 除
tensor.zero_()      # 清零
tensor.fill_(x)     # 填充
```

**⚠️ 注意**：原地操作会破坏计算图，在需要梯度计算时要谨慎使用。

---

### 🔄 与 NumPy 交互

```python
import numpy as np

# Tensor → NumPy
tensor = torch.ones(4)
numpy_array = tensor.numpy()

# NumPy → Tensor
numpy_array = np.ones(4)
tensor = torch.from_numpy(numpy_array)
```

**⚠️ 重要**：两者**共享内存**，修改一个会影响另一个！

```python
tensor = torch.ones(5)
numpy_array = tensor.numpy()

tensor.add_(1)          # tensor 变成 [2, 2, 2, 2, 2]
print(numpy_array)      # numpy 也变成 [2, 2, 2, 2, 2]！
```

---

## Part 4: 张量视图 (Tensor Views)

### 🎓 教学目标

**为什么需要视图？**
- 避免不必要的内存分配
- 高效地改变张量的"形状"
- 理解何时共享内存、何时复制数据

---

### 🧠 视图 vs 副本

| 操作 | 是否共享内存 | 示例 |
|------|-------------|------|
| **视图 (View)** | ✅ 是 | `view()`, `transpose()`, `squeeze()` |
| **副本 (Copy)** | ❌ 否 | `clone()`, `detach()`, `to()` |

```python
a = torch.arange(16).view(4, 4)
b = a.view(2, 8)    # b 是 a 的视图

# 验证是否共享存储
def same_storage(x, y):
    return x.storage().data_ptr() == y.storage().data_ptr()

print(same_storage(a, b))  # True - 共享内存！

# 修改 b 会影响 a
b[0, 0] = 100
print(a[0, 0])  # 100
```

---

### 📋 视图操作 vs 复制操作

| 创建视图（共享内存） | 创建副本（新内存） |
|---------------------|-------------------|
| `view()` - 改变形状 | `clone()` - 显式复制 |
| `transpose()` - 交换维度 | `detach()` - 脱离计算图 |
| `permute()` - 多维度交换 | `to()` - 设备/类型转换 |
| `squeeze()` - 移除大小为1的维度 | `copy()` - 复制数据 |
| `unsqueeze()` - 添加大小为1的维度 | |
| `narrow()` - 提取子集 | |

---

### 🔄 `view()` 详解

```python
a = torch.arange(12)  # [0,1,2,3,4,5,6,7,8,9,10,11]

# 改变形状
b = a.view(3, 4)      # 3×4
c = a.view(2, 2, 3)   # 2×2×3
d = a.view(-1, 4)     # -1 自动计算 → 3×4

# 展平
e = b.view(-1)        # [0,1,2,...,11]
```

**`view()` vs `reshape()`：**

| 特性 | `view()` | `reshape()` |
|------|----------|-------------|
| 要求内存连续 | ✅ 必须 | ❌ 不必须 |
| 可能复制数据 | ❌ 从不 | ✅ 必要时会 |
| 总是返回视图 | ✅ 是 | ❌ 不一定 |

---

## Part 5: 张量步长 (Tensor Strides)

### 🎓 教学目标

**什么是步长？**
- 步长定义了如何从内存地址计算元素位置
- 是实现视图的底层机制
- 理解步长有助于理解连续性

---

### 🧠 步长的含义

**张量元素在内存中的地址计算：**

```
address = base_ptr + (i × stride[0] + j × stride[1] + ...) × element_size
```

**例子：**
```python
a = torch.arange(12).view(3, 4)
# tensor([[ 0,  1,  2,  3],
#         [ 4,  5,  6,  7],
#         [ 8,  9, 10, 11]])

print(a.stride())  # (4, 1)
# stride[0]=4: 行方向每跳一行，跳过4个元素
# stride[1]=1: 列方向每跳一列，跳过1个元素

# 元素 a[1, 2] 的位置:
# offset = 1×4 + 2×1 = 6 → 值为 6 ✓
```

---

### 📊 转置与步长

```python
a = torch.arange(12).view(3, 4)
print(a.stride())         # (4, 1) - 连续

b = a.transpose(0, 1)     # 转置
print(b.stride())         # (1, 4) - 步长互换，不连续！
print(b.is_contiguous())  # False
```

**图示：**
```
原始 a (3×4), stride=(4,1):
内存: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
       └──行0──┘  └──行1──┘  └──行2────┘

转置 b (4×3), stride=(1,4):
内存还是: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
但访问方式变了：
b[0] = [0, 4, 8]   (跳4取)
b[1] = [1, 5, 9]
...
```

---

## Part 6: 组合张量

### 🔗 `torch.cat()` - 拼接

沿**现有维度**拼接张量。

```python
a = torch.randn(2, 3)

# 沿 dim=0（行方向）拼接
b = torch.cat((a, a, a), dim=0)
print(b.shape)  # torch.Size([6, 3])

# 沿 dim=1（列方向）拼接
c = torch.cat((a, a, a), dim=1)
print(c.shape)  # torch.Size([2, 9])
```

**图示：**
```
a (2×3)        cat(dim=0)     cat(dim=1)
┌─────┐        ┌─────┐        ┌───────────────┐
│ a   │   →    │ a   │   或   │ a │ a │ a    │
└─────┘        │ a   │        └───────────────┘
               │ a   │         (2×9)
               └─────┘
                (6×3)
```

---

### 📚 `torch.stack()` - 堆叠

沿**新维度**堆叠张量。

```python
a = torch.randn(2, 3)

# 沿 dim=0 堆叠（添加新的第0维）
b = torch.stack((a, a, a, a), dim=0)
print(b.shape)  # torch.Size([4, 2, 3])

# 沿 dim=1 堆叠
c = torch.stack((a, a, a, a), dim=1)
print(c.shape)  # torch.Size([2, 4, 3])
```

**`cat` vs `stack`：**

| 操作 | 维度变化 | 例子 |
|------|---------|------|
| `cat` | 维度数不变 | `(2,3) + (2,3) → (4,3)` |
| `stack` | 增加一个维度 | `(2,3) + (2,3) → (2,2,3)` |

---

## Part 7: 维度操作

### ➕ `unsqueeze()` - 添加维度

在指定位置插入大小为 1 的新维度。

```python
a = torch.randn(2, 3)  # shape: (2, 3)

b = a.unsqueeze(0)     # shape: (1, 2, 3) - 在最前面加
c = a.unsqueeze(1)     # shape: (2, 1, 3) - 在中间加
d = a.unsqueeze(-1)    # shape: (2, 3, 1) - 在最后加
```

---

### ➖ `squeeze()` - 移除维度

移除所有（或指定）大小为 1 的维度。

```python
a = torch.randn(1, 2, 1, 3, 1)  # shape: (1, 2, 1, 3, 1)

b = a.squeeze()        # shape: (2, 3) - 移除所有大小为1的维度
c = a.squeeze(0)       # shape: (2, 1, 3, 1) - 只移除第0维
d = a.squeeze(2)       # shape: (1, 2, 3, 1) - 只移除第2维
```

---

## Part 8: 数据类型转换

### 🔄 `to()` 方法

```python
x = torch.ones(2, 4, dtype=torch.int32)
print(x.dtype)  # torch.int32

# 转换数据类型
y = x.to(torch.float64)
print(y.dtype)  # torch.float64

# 转换设备
z = x.to('cuda')      # 移到 GPU
w = x.to('cpu')       # 移到 CPU

# 同时转换
v = x.to(device='cuda', dtype=torch.float32)
```

---

## 🚀 总结与速查表

### 张量创建

```python
torch.tensor(data)          # 从数据创建
torch.zeros(shape)          # 全0
torch.ones(shape)           # 全1
torch.rand(shape)           # 均匀分布 [0,1)
torch.randn(shape)          # 标准正态分布
torch.arange(start, end, step)  # 等差序列
torch.linspace(start, end, n)   # 等间距 n 个点
torch.eye(n)                # n×n 单位矩阵
```

### 形状操作

```python
tensor.view(shape)          # 改变形状（要求连续）
tensor.reshape(shape)       # 改变形状（更灵活）
tensor.transpose(d0, d1)    # 交换两个维度
tensor.permute(dims)        # 多维度重排
tensor.squeeze()            # 移除大小为1的维度
tensor.unsqueeze(dim)       # 添加大小为1的维度
tensor.flatten()            # 展平
```

### 组合操作

```python
torch.cat(tensors, dim)     # 拼接（沿现有维度）
torch.stack(tensors, dim)   # 堆叠（创建新维度）
torch.split(tensor, size, dim)  # 分割
```

### 属性检查

```python
tensor.shape / tensor.size()  # 形状
tensor.dtype                  # 数据类型
tensor.device                 # 设备
tensor.stride()               # 步长
tensor.is_contiguous()        # 是否连续
tensor.numel()                # 元素总数
tensor.ndim                   # 维度数
```

---

### 🧪 动手实验建议

1. **视图实验**：创建张量，用 `view()` 改变形状，验证是否共享内存
2. **步长实验**：转置张量后检查 `stride()` 和 `is_contiguous()`
3. **cat vs stack**：对比两者的区别，理解维度变化

---

## 📖 参考资源

1. [PyTorch Tensor Tutorial](https://pytorch.org/tutorials/beginner/blitz/tensor_tutorial.html)
2. [PyTorch Tensor Views](https://pytorch.org/docs/stable/tensor_view.html)
3. [PyTorch 官方文档](https://pytorch.org/docs/stable/tensors.html)

# Lecture 11 - PyTorch nn 模块与优化器

> **ECE364 - Programming Methods for Machine Learning**  
> **讲师**: Nickvash Kani

---

## 📋 本节概要

| 主题 | 核心内容 |
|------|----------|
| **面向对象回顾** | 类、对象、`self`、`__init__` 速览 |
| **`nn.Module` 基类** | PyTorch 模型的统一基础架构 |
| **`nn.Parameter`** | 自动追踪的可学习参数 |
| **逻辑回归 Module 示例** | 用 `nn.Module` 实现完整分类模型 |
| **`torch.nn` 损失函数** | MSELoss、BCELoss、CrossEntropyLoss |
| **`torch.optim` 优化器** | SGD、动量 (Momentum)、权重衰减 (Weight Decay) |
| **完整训练循环** | PyTorch 标准训练 recipe |
| **超参数实验** | 动量与权重衰减对训练效果的影响 |

---

## 1. 知识回顾：机器学习四要素

### 🎓 教学目标
建立统一的心智模型——所有 ML 任务都由四个核心组件构成。

过去两周我们一直在围绕以下四个要素展开：

| 要素 | 数学表示 | 说明 |
|------|---------|------|
| **数据集** | $\mathcal{D} = \{(x_i, y_i)\}_{i=0}^{N-1}$ | 训练样本 |
| **模型** | $f_\theta(x)$ | 含可学习参数 $\theta$ 的函数 |
| **损失函数** | $\ell(f_\theta(x_i), y_i)$ | 衡量预测与真实值的差距 |
| **学习算法** | 梯度下降等 | 用损失函数的梯度更新参数 |

### 1.1 以逻辑回归为例

| 要素 | 逻辑回归的具体形式 |
|------|-------------------|
| **数据集** | $\mathcal{D} = \{(x_i, y_i)\}$，$x_i \in \mathbb{R}^3$，$y_i \in \{0, 1\}$ |
| **模型** | $f_\theta(x) = P(y=1|x) = \frac{1}{1 + e^{-(w^T x + b)}}$，$\theta = \{w, b\} \in \mathbb{R}^4$ |
| **损失函数** | 二元交叉熵 $\mathcal{L}_{BCE} = -[(1-y)\log(1-f_\theta(x)) + y\log(f_\theta(x))]$ |
| **学习算法** | 通过反向传播计算 $\frac{\partial \mathcal{L}_{BCE}}{\partial w}$ 和 $\frac{\partial \mathcal{L}_{BCE}}{\partial b}$，然后梯度下降 |

> 💡 **本讲的核心**：PyTorch 为这四个要素分别提供了优雅的抽象——`nn.Module`（模型）、`nn.*Loss`（损失）、`torch.optim`（优化器）、`.backward()`（反向传播）。

---

## 2. 面向对象编程速览

### 🎓 教学目标
回顾 Python OOP 的核心概念，为理解 `nn.Module` 的继承机制做准备。

### 2.1 关键概念

| 概念 | 说明 |
|------|------|
| **类 (Class)** | 属性和方法的集合，定义了一类对象的通用行为 |
| **对象 (Object)** | 类的一个实例——"水果"类可以有"苹果"和"香蕉"两个对象 |
| **`self`** | 代表当前对象的引用，用于访问对象自身的属性和方法 |
| **`__init__`** | 构造函数——对象创建时自动调用，初始化属性 |

> 🧠 **什么时候不需要 `self`？** 静态方法 (`@staticmethod`)——它们只是"住在类里面"的普通函数，不依赖具体的对象实例。

---

## 3. `nn.Module` —— PyTorch 模型的基石

### 🎓 教学目标
掌握 `nn.Module` 的核心机制——如何通过继承创建自定义模型，理解 `__init__` 和 `forward` 的分工。

### 3.1 核心概念

`torch.nn.Module` 是 PyTorch 中**所有神经网络的基类**。要创建自定义模型，只需：

1. **继承** `nn.Module`
2. 在 `__init__` 中定义**模型结构**（层、参数）
3. 在 `forward` 中定义**前向传播**逻辑

### 3.2 示例：三阶多项式回归

$$
f_\theta(x) = ax^3 + bx^2 + cx + d, \quad \theta = \{a, b, c, d\}
$$

```python
import torch
import torch.nn as nn

class ThirdOrderPolynomial(nn.Module):
    def __init__(self):
        super().__init__()  # ⚠️ 必须调用父类构造函数！
        self.a = nn.Parameter(torch.rand(1))
        self.b = nn.Parameter(torch.rand(1))
        self.c = nn.Parameter(torch.rand(1))
        self.d = nn.Parameter(torch.rand(1))

    def forward(self, x):
        return self.a * x**3 + self.b * x**2 + self.c * x + self.d

# 创建模型实例
my_model = ThirdOrderPolynomial()

# 查看参数
print(my_model.a)  # Parameter containing: tensor([0.xxxx], requires_grad=True)
print(my_model.b)

# 使用模型
x_input = torch.tensor([1])
prediction = my_model(x_input)  # 内部自动调用 forward()
```

### 3.3 关键要点

#### `super().__init__()` 不可忘！

```python
def __init__(self):
    super().__init__()  # ← 必须在第一行！
    ...
```

如果忘记调用 `super().__init__()`，`nn.Module` 的内部机制不会被初始化，后续的参数注册、GPU 迁移等功能全部失效。

#### `nn.Parameter` 的魔法

```python
self.a = nn.Parameter(torch.rand(1))
```

`nn.Parameter` 是一个特殊的 `Tensor`，它告诉 PyTorch："这是一个**需要被优化的参数**"。`nn.Module` 会自动收集所有 `nn.Parameter`：

```python
for p in my_model.parameters():
    print(p)
# 输出全部 4 个参数
```

> 💡 **与普通 Tensor 的区别**：
> - `nn.Parameter` 自动设置 `requires_grad=True`
> - 被 `model.parameters()` 自动收集
> - 可以通过 `model.to('cuda')` 一键迁移到 GPU
> - 在保存/加载模型时自动包含

#### `forward()` vs. `__call__()`

```python
# 两种调用方式等价吗？
my_model.forward(x)  # ❌ 直接调用 forward（不推荐）
my_model(x)           # ✅ 通过 __call__（推荐！）
```

`model(x)` 内部不仅调用 `forward(x)`，还会执行**钩子 (hooks)** 等额外逻辑。始终使用 `model(x)` 而非 `model.forward(x)`。

---

## 4. 实战：逻辑回归 Module

### 🎓 教学目标
将理论落地——用 `nn.Module` 实现一个完整的逻辑回归分类器。

### 4.1 模型定义

$$
f_\theta(x) = P(y = 1 | x) = \frac{1}{1 + e^{-(w^T x + b)}}
$$

```python
import torch
import torch.nn as nn

class LogisticRegression(nn.Module):
    def __init__(self, N):
        """
        N: 输入特征维度
        """
        super().__init__()
        self.w = nn.Parameter(torch.ones(N))  # 权重向量
        self.b = nn.Parameter(torch.zeros(1))  # 偏置

    def forward(self, x):
        return 1 / (1 + torch.exp(-(self.w @ x + self.b)))

# 创建模型
N = 1
my_logreg = LogisticRegression(N)

# 测试
x = torch.randn(N)
y = my_logreg(x)  # 输出一个 [0, 1] 之间的概率
```

### 4.2 可视化初始模型

```python
import matplotlib.pyplot as plt

L = 100
x_values = torch.linspace(-5, 5, L)
with torch.no_grad():
    y_values = [my_logreg(x_values[i].view(-1, 1)) for i in range(L)]

plt.plot(x_values.numpy(), y_values, 'b', label="Logistic Function")
plt.xlabel('x')
plt.ylabel('σ')
plt.legend()
plt.grid(True)
plt.show()
```

> 🧠 **`torch.no_grad()` 的作用**：在推理或可视化时，不需要计算梯度。`torch.no_grad()` 上下文管理器关闭梯度追踪，节省内存和计算。

---

## 5. `torch.nn` 损失函数

### 🎓 教学目标
掌握 PyTorch 内置损失函数的使用方式，理解 `reduction` 参数的含义。

### 5.1 损失函数作为对象

PyTorch 将损失函数实现为**类**，而非单纯的函数。这允许通过属性配置损失函数的行为。

```python
import torch
import torch.nn as nn

# 三种 reduction 模式
criterion_mean = nn.MSELoss(reduction='mean')  # 求均值（默认）
criterion_sum  = nn.MSELoss(reduction='sum')   # 求和
criterion_none = nn.MSELoss(reduction='none')  # 不聚合

x = torch.zeros(4)
y = torch.ones(4)

print(criterion_mean(x, y))  # tensor(1.)     → (0-1)²的均值
print(criterion_sum(x, y))   # tensor(4.)     → (0-1)²的求和
print(criterion_none(x, y))  # tensor([1., 1., 1., 1.]) → 每个元素的损失
```

### 5.2 `reduction` 参数详解

| 值 | 行为 | 应用场景 |
|----|------|---------|
| `'mean'` | 对所有样本的损失取均值 | **最常用**，默认选项 |
| `'sum'` | 对所有样本的损失求和 | 当需要与样本数量成正比的梯度时 |
| `'none'` | 返回每个样本的损失（不聚合） | 需要自定义加权、掩码等高级用法 |

### 5.3 常用损失函数

```python
# 使用模式（统一接口）
criterion = nn.SomeLoss(reduction='mean')  # 创建损失对象
predictions = model(inputs)                 # 前向传播
loss = criterion(predictions, targets)      # 计算损失
loss.backward()                             # 反向传播
```

| 损失函数 | 用途 | 输入要求 |
|---------|------|---------|
| `nn.MSELoss` | 回归 | 预测值和真实值形状相同 |
| `nn.BCELoss` | 二元分类 | 预测值是概率 $\in [0, 1]$ |
| `nn.CrossEntropyLoss` | 多分类 | 预测值是 **logits**（未经 Softmax） |

> ⚠️ **常见错误**：
> - `BCELoss` 的输入必须是**概率**（经过 Sigmoid）
> - `CrossEntropyLoss` 的输入必须是 **logits**（未经 Softmax）
> - 搞反了不会报错，但训练结果会很差！

> 💡 **自定义损失函数**：如果内置损失不满足需求，可以自己实现——写一个 `nn.Module` 子类或普通函数，只要返回值可以调用 `.backward()` 即可。

---

## 6. `torch.optim` 优化器

### 🎓 教学目标
理解 PyTorch 优化器的统一接口，深入掌握 SGD 及其两个关键增强——动量和权重衰减。

### 6.1 为什么需要优化器？

在之前的代码中，我们手动更新参数：

```python
# 手动梯度下降 —— 繁琐且易出错
with torch.no_grad():
    for param in model.parameters():
        param -= lr * param.grad
    # 还要手动清零梯度！
    model.zero_grad()
```

`torch.optim` 封装了这一切：

```python
# 使用优化器 —— 简洁优雅
optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
optimizer.zero_grad()  # 清零梯度
loss.backward()        # 反向传播
optimizer.step()       # 更新参数
```

### 6.2 随机梯度下降 (SGD)

**SGD** = 在随机子集（mini-batch）上计算梯度，而非使用全部数据。

| 特点 | 说明 |
|------|------|
| **优势** | 比全批量梯度下降**更快**；噪声梯度有助于跳出局部最小值 |
| **劣势** | 梯度有噪声，收敛可能不稳定 |

> 💡 **特殊情况**：当 batch size = 整个数据集时，SGD 退化为普通梯度下降。

### 6.3 动量 (Momentum) 🚀

#### 问题
SGD 的梯度是有噪声的（因为每次只看一小部分数据），可能导致参数更新"来回震荡"。

#### 解决方案
用历史梯度的**指数加权移动平均**来平滑更新方向：

$$
\boxed{
\begin{aligned}
G^{(k)} &= g^{(k)} + \mu \cdot G^{(k-1)} \\
\theta^{(k+1)} &= \theta^{(k)} - \alpha \cdot G^{(k)}
\end{aligned}
}
$$

其中：
- $g^{(k)}$：当前 batch 的梯度
- $G^{(k)}$：累积动量
- $\mu \in [0, 1)$：动量系数（常用 $0.9$ 或 $0.99$）
- $\alpha$：学习率

#### 直觉理解

想象一个球在山坡上滚动：
- **没有动量**：球在每个位置都停下来重新决定方向 → 容易在峡谷中来回弹跳
- **有动量**：球积累了速度，能更快地冲过平坦区域，也能在震荡中保持总体方向

> 🧠 **数学本质**：第 $m$ 步的梯度在第 $k$ 步的贡献权重为 $\mu^{k-m}$。当 $\mu = 0.9$ 时，10 步前的梯度贡献衰减为 $0.9^{10} \approx 0.35$；当 $\mu = 0.99$ 时，衰减为 $0.99^{10} \approx 0.90$。

### 6.4 权重衰减 (Weight Decay) / L2 正则化

#### 目标
防止权重过大导致**过拟合**。

#### 数学形式

$$
\boxed{\ell_{\text{total}} = \ell(f_\theta(x), y) + \frac{\lambda}{2} \|\theta\|_2^2}
$$

对梯度的影响：原始梯度加上 $\lambda \theta$，相当于每步都把参数**往零的方向拉**一点。

#### 超参数 $\lambda$ 的影响

| $\lambda$ 值 | 效果 |
|:----------:|------|
| 太小（$10^{-5}$） | 几乎没有正则化效果 |
| 适中（$10^{-2}$） | 决策边界更平滑，泛化性更好 |
| 太大（$0.4$） | 参数被压得太小，模型欠拟合，损失和精度振荡 |

> 🧠 **振荡的根本原因**（$\lambda$ 过大时）：
> 1. 模型参数增长 → 分类精度提高
> 2. 权重衰减项 $\frac{\lambda}{2}\|\theta\|^2$ 变得很大，主导损失
> 3. 优化器开始压缩参数 → 精度下降
> 4. 参数缩小后权重衰减项变小 → 又开始学习 → 回到步骤 1
>
> 形成了一种"拉扯"循环！

### 6.5 初始化优化器

```python
optimizer = torch.optim.SGD(
    model.parameters(),  # ← model.parameters() 自动收集所有可训练参数
    lr=1e-3,             # 学习率
    momentum=0.99,       # 动量系数
    weight_decay=1e-4    # L2 正则化系数
)
```

> 💡 **其他优化器**：
> - `torch.optim.Adam`：自适应学习率，每个参数有独立的学习率，通常是最安全的默认选择
> - `torch.optim.Adagrad`：适合稀疏梯度场景
> - `torch.optim.RMSprop`：Adam 的前身

### 6.6 学习率调度器 (Learning Rate Scheduler)

在训练中动态调整学习率是常见实践：

- **直觉**：训练初期用大学习率快速接近最优解，后期用小学习率精细调整
- **触发策略**：
  - 每 N 步衰减
  - 损失停止下降时衰减
  - 余弦退火 (Cosine Annealing)

```python
# 示例：当损失 plateau 时降低学习率
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10)
```

> 🚀 **工业实践**：现代大规模训练通常使用 **warmup + cosine decay** 策略——先从极小的学习率线性增长到目标值（warmup），然后按余弦曲线缓慢衰减。

---

## 7. 完整训练循环 —— PyTorch Recipe

### 🎓 教学目标
掌握 PyTorch 训练循环的标准模板——这是所有 PyTorch 项目的核心。

### 7.1 前提条件

训练开始前需要准备好：

1. ✅ **模型** — 已实例化的 `nn.Module` 对象
2. ✅ **数据集** — 准备好的输入和标签
3. ✅ **损失函数** — 已实例化的 `nn.*Loss` 对象
4. ✅ **优化器** — 已实例化的 `torch.optim.*` 对象

### 7.2 标准训练循环

```python
# 准备阶段
model = LogisticRegression(N)
criterion = nn.BCELoss(reduction='mean')
optimizer = torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.99)

# 训练循环
n_iter = 200
batch_size = 16

for n in range(n_iter):
    # ① 清零梯度
    optimizer.zero_grad()
    
    # ② 采样 mini-batch
    batch_indices = np.random.choice(len(labels), size=batch_size)
    input_batch = input_data[batch_indices].unsqueeze(-1)
    label_batch = labels[batch_indices]
    
    # ③ 前向传播
    predictions = model(input_batch).squeeze(-1)
    
    # ④ 计算损失
    loss = criterion(predictions, label_batch)
    
    # ⑤ 反向传播
    loss.backward()
    
    # ⑥ 更新参数
    optimizer.step()
    
    # ⑦ (可选) 记录日志
    loss_values.append(loss.item())
    accuracies.append(compute_accuracy(model, data, labels))
```

### 7.3 训练循环的六步核心

```mermaid
graph TD
    A[① zero_grad] --> B[② 采样 mini-batch]
    B --> C[③ 前向传播 model]
    C --> D[④ 计算损失 criterion]
    D --> E[⑤ 反向传播 .backward]
    E --> F[⑥ 参数更新 optimizer.step]
    F --> A
```

> ⚠️ **最容易犯的错误**：忘记 `optimizer.zero_grad()`！如果不清零，梯度会**累加**，导致参数更新越来越大，训练爆炸。

> 💡 **为什么 PyTorch 默认累加梯度？** 有些场景需要：当 GPU 内存不够放一个完整 batch 时，可以分成多个 mini-mini-batch 前向传播，累加梯度后再一起更新——这就是**梯度累积 (Gradient Accumulation)**。

---

## 8. 完整实战：2D 分类

### 🎓 教学目标
将所有概念整合——数据准备、模型定义、训练循环、可视化——完成一个端到端的分类任务。

### 8.1 数据准备

```python
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

N = 50  # 每类 50 个点
plus_class = 0.75 * torch.randn(N, 2) + torch.tensor([-1, 1])
negative_class = 0.75 * torch.randn(N, 2) + torch.tensor([1, -1])

input_data = torch.cat((plus_class, negative_class), dim=0)
labels = torch.cat((torch.ones(N), torch.zeros(N)))

print(input_data.shape)  # torch.Size([100, 2])
print(labels.shape)      # torch.Size([100])
```

### 8.2 2D 逻辑回归模型

```python
class LogisticRegression(nn.Module):
    def __init__(self, N):
        super().__init__()
        self.w = nn.Parameter(torch.ones(N))
        self.b = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return 1 / (1 + torch.exp(-(self.w @ x + self.b)))

logreg_model = LogisticRegression(2)
```

### 8.3 可视化工具

```python
def plot_model_probs(model, plus_class, negative_class):
    """绘制模型在 2D 空间中的概率热力图"""
    x = torch.linspace(-4, 4, 100)
    y = torch.linspace(-4, 4, 100)
    X, Y = torch.meshgrid(x, y, indexing='ij')
    meshgrid_inputs = torch.stack((X.flatten(), Y.flatten()), dim=1).unsqueeze(-1)
    
    with torch.no_grad():
        outputs = model(meshgrid_inputs)
    
    plt.contourf(X.numpy(), Y.numpy(),
                 outputs.reshape(100, 100).numpy(),
                 cmap='RdBu_r', levels=100)
    plt.colorbar()
    plt.scatter(plus_class[:, 0], plus_class[:, 1],
                color='tomato', s=50, edgecolor='black')
    plt.scatter(negative_class[:, 0], negative_class[:, 1],
                color='cornflowerblue', s=50, edgecolor='black')

def model_accuracy(model, input_data, labels):
    """计算分类精度"""
    predictions = model(input_data.unsqueeze(-1)).squeeze(-1)
    correct = ((predictions >= 0.5) == labels).float()
    return correct.mean()
```

---

## 9. 超参数实验

### 🎓 教学目标
通过对比实验，直观理解动量和权重衰减对训练过程和最终模型的影响。

### 9.1 实验 A：有无动量的对比

**设置**：$\alpha = 10^{-2}$，200 次迭代，batch size = 16

| 指标 | 无动量 | 有动量 ($\mu = 0.99$) |
|------|--------|---------------------|
| 收敛速度 | 慢 | **快** |
| 最终 Loss | 较高 | **较低** |
| 精度曲线 | 缓慢提升 | **快速达到最优** |

```python
# 无动量
optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)

# 有动量
optimizer = torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.99)
```

> 🧠 **观察结果**：动量使损失值更低，精度更快地达到最佳水平。动量的平滑效果让优化路径更稳定。

### 9.2 实验 B：权重衰减的效果

**设置**：$\alpha = 10^{-2}$，$\mu = 0.99$，200 次迭代

| 指标 | 无权重衰减 | 有权重衰减 ($\lambda = 10^{-2}$) |
|------|-----------|-------------------------------|
| 决策边界 | 陡峭 | **更平缓** |
| Loss 值 | 较低 | 略高 |
| 泛化性 | 可能过拟合 | **更好** |
| 精度 | 相似 | 相似 |

```python
# 无权重衰减
optimizer = torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.99)

# 有权重衰减
optimizer = torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.99,
                            weight_decay=1e-2)
```

> 💡 **决策边界的变化**：
> - **无 weight decay**：概率从 0 到 1 的过渡非常**陡峭**——模型对边界附近的预测非常"自信"
> - **有 weight decay**：概率过渡更**平缓**——模型承认边界附近存在不确定性
>
> 这种"谦虚"的预测通常泛化性更好！

> ⚠️ **$\lambda$ 过大 ($0.4$) 的灾难**：
> - 损失和精度出现剧烈振荡
> - 损失和精度**负相关**——模型不断在"学习"和"被压制"之间摇摆
> - 这是正则化过强的典型症状

---

## 10. 总结与展望

### ✅ 本讲要点

1. **`nn.Module`** 是 PyTorch 模型的基类——继承它、实现 `__init__` 和 `forward`
2. **`nn.Parameter`** 自动注册可学习参数，被 `model.parameters()` 收集
3. **损失函数** 是对象——`nn.MSELoss`、`nn.BCELoss`、`nn.CrossEntropyLoss`
4. **`torch.optim`** 封装了参数更新逻辑——`.zero_grad()` → `.backward()` → `.step()`
5. **动量** 平滑梯度更新，加速收敛
6. **权重衰减** = L2 正则化，防止过拟合，让决策边界更平滑
7. **训练循环六步**：zero_grad → 采样 → 前向 → 损失 → 反向 → 更新

### 🔮 预告

> 下一讲将讨论 PyTorch 的数据集管理 (Dataset & DataLoader)，学习如何高效地加载和处理大规模数据！

### 🧪 建议实验

1. 将学习率从 $10^{-2}$ 改为 $10^{-1}$ 和 $10^{-4}$，观察训练曲线的区别
2. 比较 `torch.optim.SGD` 和 `torch.optim.Adam` 在相同任务上的表现
3. 实现一个**两层**逻辑回归（中间加一个 ReLU 非线性），观察决策边界是否变成非线性
4. 将 weight_decay 设为 $0.4$，亲自观察损失和精度的"拉锯战"振荡
5. **挑战**：实现自定义损失函数（例如 Focal Loss），观察它对类别不平衡数据的效果

---

## 📚 关键术语表

| 英文 | 中文 | 定义 |
|------|------|------|
| nn.Module | 神经网络模块 | PyTorch 中所有模型的基类 |
| nn.Parameter | 可学习参数 | 自动追踪的、需要梯度更新的张量 |
| forward pass | 前向传播 | 模型从输入计算输出的过程 |
| super().__init__() | 父类构造函数 | 初始化基类 nn.Module 的内部状态 |
| Loss Function | 损失函数 | 衡量预测与真实值差距的函数 |
| reduction | 聚合方式 | 损失值的汇总方式（mean/sum/none） |
| BCELoss | 二元交叉熵 | 二分类概率输出的损失函数 |
| torch.optim | 优化器包 | 包含 SGD、Adam 等优化算法 |
| SGD | 随机梯度下降 | 在 mini-batch 上计算梯度的优化算法 |
| Momentum | 动量 | 用历史梯度的指数移动平均平滑更新 |
| Weight Decay | 权重衰减 | L2 正则化，惩罚过大的参数 |
| Learning Rate | 学习率 | 控制每步参数更新幅度的超参数 |
| Batch Size | 批大小 | 每次梯度更新使用的样本数 |
| Gradient Accumulation | 梯度累积 | 多次前向传播累积梯度后再更新 |
| Learning Rate Scheduler | 学习率调度器 | 动态调整学习率的策略 |
| Overfitting | 过拟合 | 模型在训练数据上表现好但泛化性差 |
| Regularization | 正则化 | 防止过拟合的技术（如 L2 正则化） |

## 📖 参考资料

1. PyTorch nn.Module 文档 - https://pytorch.org/docs/stable/generated/torch.nn.Module.html
2. PyTorch optim 文档 - https://pytorch.org/docs/stable/optim.html
3. PyTorch Loss Functions - https://pytorch.org/docs/stable/nn.html#loss-functions

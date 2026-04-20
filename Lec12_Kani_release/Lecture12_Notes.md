# Lecture 12 - PyTorch 数据集与 DataLoader

> **ECE364 - Programming Methods for Machine Learning**  
> **讲师**: Nickvash Kani

---

## 📋 本节概要

| 主题 | 核心内容 |
|------|----------|
| **实验设计方法论** | 训练集 / 验证集 / 测试集的作用与划分 |
| **`torch.utils.data.Dataset`** | 自定义数据集类——`__init__`、`__len__`、`__getitem__` |
| **`torch.utils.data.DataLoader`** | 批量采样、数据打乱、子集采样器 |
| **改进版训练循环** | 基于 DataLoader 的 epoch 训练 |
| **`nn.Linear` 层** | 矩阵参数化的线性变换 |
| **多分类逻辑回归** | 4 类分类 + `CrossEntropyLoss` 完整实战 |
| **梯度累积机制** | 为什么 PyTorch 默认累加梯度 |

---

## 1. 机器学习实验设计：训练 / 验证 / 测试集

### 🎓 教学目标
理解为什么仅靠训练精度无法评估模型质量，掌握数据集三分法的原理和最佳实践。

### 1.1 核心问题

机器学习模型的终极目标不是在训练数据上表现好，而是对**新的、未见过的数据**有良好的**泛化 (generalization)** 能力。一个模型可能在训练数据上达到接近 100% 的准确率，但在新数据上表现很差——这就是**过拟合 (overfitting)**。

### 1.2 三类数据划分

对于数据集 $\mathcal{D} = \{(x_i, y_i)\}_{i=1}^{N}$，我们将其划分为三个**互不相交**的子集：

| 数据集 | 符号 | 用途 | 关键规则 |
|--------|------|------|----------|
| **训练集** (Training Set) | $\mathcal{D}_{\text{train}}$ | 模型在此数据上学习参数 | 是模型唯一"看过"的数据 |
| **验证集** (Validation Set) | $\mathcal{D}_{\text{val}}$ | 评估模型在新数据上的表现 | 用来**调整超参数**（学习率、epoch 数、正则化强度等） |
| **测试集** (Test Set) | $\mathcal{D}_{\text{test}}$ | 最终评估模型泛化能力 | **不能**用来指导任何决策，只在最后评估一次 |

### 1.3 划分比例常见选择

| 方案 | 训练 | 验证 | 测试 | 适用场景 |
|------|------|------|------|----------|
| 60 / 20 / 20 | 60% | 20% | 20% | 中等规模数据集（本课常用） |
| 70 / 15 / 15 | 70% | 15% | 15% | 通用默认 |
| 80 / 10 / 10 | 80% | 10% | 10% | 大规模数据集 |

> ⚠️ **关键约束**：三个子集**必须完全不重叠**。如果测试集中的数据出现在了训练集中（称为"数据泄露"），则测试结果无法反映真实的泛化能力。

> 🧠 **验证集 vs. 测试集的区别**：
> - **验证集**是用来**做决策**的——"学习率是 0.01 好还是 0.001 好？"
> - **测试集**是用来**报告结果**的——"我的模型最终精度是多少？"
> - 如果你用测试集来选超参数，那测试集实际上就变成了第二个验证集，你需要另一个"真正的"测试集。

---

## 2. PyTorch `Dataset` 类

### 🎓 教学目标
掌握 PyTorch 数据集的抽象接口——通过实现三个方法来创建任意自定义数据集。

### 2.1 三个必须实现的方法

`torch.utils.data.Dataset` 是一个**抽象基类**，任何继承它的子类必须实现以下三个方法：

| 方法 | Python 魔法 | 用途 |
|------|-------------|------|
| `__init__` | 构造函数 | 初始化数据集——加载数据、设置属性 |
| `__len__` | `len(dataset)` | 返回数据集的大小 |
| `__getitem__` | `dataset[i]` | 根据索引返回第 $i$ 个 $(x, y)$ 样本对 |

> 💡 **与 `nn.Module` 的区别**：`Dataset` 的 `__init__` 中**不需要**调用 `super().__init__()`，因为 `Dataset` 基类没有需要初始化的内部状态。

### 2.2 示例：二分类玩具数据集

```python
import torch
from torch.utils.data import Dataset

class TwoClassDataset(Dataset):
    def __init__(self, N, sigma):
        self.N = N                    # 每类的样本数
        self.sigma = sigma            # 类别间的噪声程度
        # 正类：以 (-1, 1) 为中心
        self.plus_class = self.sigma * torch.randn(N, 2) + torch.tensor([-1, 1])
        # 负类：以 (1, -1) 为中心
        self.negative_class = self.sigma * torch.randn(N, 2) + torch.tensor([1, -1])
        # 合并数据和标签
        self.data = torch.cat((self.plus_class, self.negative_class), dim=0)
        self.labels = torch.cat((torch.ones(self.N), torch.zeros(self.N)))

    def __len__(self):
        return len(self.labels)  # 总样本数 = 2N

    def __getitem__(self, idx):
        x = self.data[idx]       # 第 idx 个样本的特征
        y = self.labels[idx]     # 第 idx 个样本的标签
        return x, y              # 返回 (输入, 标签) 对
```

### 2.3 使用数据集

```python
N = 50
sigma = 1.5
dataset = TwoClassDataset(N, sigma)

# 像普通 Python 对象一样使用
print(f'Dataset has {len(dataset)} points')           # → 100
x, y = dataset[2]                                      # 索引第 2 个样本
print(f'Point at index 2: x={x}, label y={y}')
```

### 2.4 `Dataset` 的设计哲学

```mermaid
graph LR
    A["原始数据<br>(文件/API/内存)"] --> B["Dataset.__init__<br>加载 & 预处理"]
    B --> C["Dataset.__getitem__<br>按需取样"]
    C --> D["DataLoader<br>批量 & 打乱"]
    D --> E["训练循环<br>模型学习"]
```

> 🚀 **工业实践**：对于大规模数据集（例如 ImageNet 有 1400 万张图片），`__init__` 通常只存储文件路径列表，实际的数据加载放在 `__getitem__` 中——这种**懒加载 (lazy loading)** 策略避免了一次性将所有数据载入内存。

> 💡 **预置数据集**：除了自定义数据集，PyTorch 和 Torchvision 还提供了大量[预置数据集](https://pytorch.org/vision/stable/datasets.html)，例如 MNIST、CIFAR-10、ImageNet 等，它们都实现了相同的 `Dataset` 接口。

---

## 3. PyTorch `DataLoader` 类

### 🎓 教学目标
掌握 DataLoader 如何自动化批量采样、数据打乱和训练/验证/测试集的划分。

### 3.1 为什么需要 DataLoader？

有了 `Dataset` 之后，我们仍然需要手动处理：
- 每次训练迭代**随机采样**一个 mini-batch
- 每个 epoch **打乱**数据顺序
- 将数据集**拆分**为训练 / 验证 / 测试集

`DataLoader` 封装了这一切！

### 3.2 核心参数

```python
from torch.utils.data import DataLoader

loader = DataLoader(
    dataset,           # Dataset 对象
    batch_size=8,      # 每批的样本数
    shuffle=True,      # 每个 epoch 是否打乱数据
    sampler=None       # 自定义采样策略（与 shuffle 互斥）
)
```

| 参数 | 类型 | 说明 |
|------|------|------|
| `dataset` | `Dataset` | 要加载数据的数据集对象 |
| `batch_size` | `int` | 每批返回的样本数 |
| `shuffle` | `bool` | 每个 epoch 开始时是否打乱顺序 |
| `sampler` | `Sampler` | 自定义采样器，例如 `SubsetRandomSampler` |

### 3.3 使用 `SubsetRandomSampler` 拆分数据集

关键洞察：不需要将数据复制三份——只需要告诉 DataLoader **从哪些索引**采样！

```python
import numpy as np
from torch.utils.data import DataLoader, SubsetRandomSampler

# 1. 生成并打乱索引
N_train, N_val, N_test = 60, 20, 20
indices = np.arange(len(dataset))  # [0, 1, 2, ..., 99]
np.random.shuffle(indices)         # 随机打乱

# 2. 按比例切分索引
train_indices = indices[:N_train]
val_indices   = indices[N_train:N_train+N_val]
test_indices  = indices[N_train+N_val:]

# 3. 为每个子集创建 DataLoader
batch_size = 8
train_loader = DataLoader(dataset, batch_size=batch_size, 
                          sampler=SubsetRandomSampler(train_indices))
val_loader   = DataLoader(dataset, batch_size=batch_size, 
                          sampler=SubsetRandomSampler(val_indices))
test_loader  = DataLoader(dataset, batch_size=batch_size, 
                          sampler=SubsetRandomSampler(test_indices))
```

### 3.4 DataLoader 是可迭代的

```python
# DataLoader 可以直接用 for 循环遍历
for x_batch, y_batch in val_loader:
    print(x_batch.shape)  # torch.Size([8, 2]) — 8个样本，每个2维
    print(y_batch.shape)  # torch.Size([8])    — 8个标签
```

> 🧠 **`sampler` 与 `shuffle` 互斥**：使用 `SubsetRandomSampler` 时不能同时设置 `shuffle=True`，因为采样器本身已经实现了随机抽样。

> 💡 **Epoch 的概念**：一个 **epoch** = 遍历整个训练集一次。用 DataLoader 时，一个 epoch 就是一个完整的 `for x, y in train_loader` 循环。每个 epoch 中，DataLoader 会自动将训练集分成 $\lceil N_{\text{train}} / \text{batch\_size} \rceil$ 个 batch。

---

## 4. 改进版训练循环

### 🎓 教学目标
将 Dataset + DataLoader 整合进训练循环，形成更规范、更可扩展的训练代码。

### 4.1 回顾：Lecture 11 的训练循环

在上一讲中，我们手动采样 mini-batch：

```python
# 旧版（手动采样）
for n in range(n_iter):
    optimizer.zero_grad()
    batch_indices = np.random.choice(len(labels), size=batch_size)  # 手动随机采样
    input_batch = input_data[batch_indices]
    label_batch = labels[batch_indices]
    ...
```

### 4.2 新版：基于 DataLoader 的 epoch 训练

```python
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, SubsetRandomSampler

# 模型定义（来自上一讲）
class LogisticRegression(nn.Module):
    def __init__(self, N):
        super().__init__()
        self.w = nn.Parameter(torch.ones(N))
        self.b = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return 1 / (1 + torch.exp(-(self.w @ x + self.b)))

# 精度计算函数
def model_accuracy(model, input_data, labels):
    predictions = model(input_data.unsqueeze(-1)).squeeze(-1)
    positive_preds = predictions >= 0.5
    negative_preds = predictions < 0.5
    n_correct = torch.sum(positive_preds * labels) + torch.sum(negative_preds * (1 - labels))
    return n_correct

# ===== 数据准备 =====
dataset = TwoClassDataset(N=50, sigma=1.5)
N_train, N_val, N_test = 60, 20, 20
indices = np.arange(len(dataset))
np.random.shuffle(indices)
train_loader = DataLoader(dataset, batch_size=8,
                          sampler=SubsetRandomSampler(indices[:N_train]))
val_loader   = DataLoader(dataset, batch_size=8,
                          sampler=SubsetRandomSampler(indices[N_train:N_train+N_val]))

# ===== 训练设置 =====
logreg_model = LogisticRegression(2)
criterion = nn.BCELoss(reduction='mean')
optimizer = torch.optim.SGD(logreg_model.parameters(), lr=1e-2, 
                            momentum=0.99, weight_decay=1e-3)

# ===== 训练循环 =====
n_epoch = 50
loss_values, train_accuracies, val_accuracies = [], [], []

for n in range(n_epoch):
    epoch_loss, epoch_acc = 0, 0
    
    # --- 训练阶段 ---
    for x_batch, y_batch in train_loader:          # DataLoader 自动分 batch！
        optimizer.zero_grad()                       # ① 清零梯度
        predictions = logreg_model(
            x_batch.unsqueeze(-1)).squeeze(-1)      # ② 前向传播
        loss = criterion(predictions, y_batch)      # ③ 计算损失
        loss.backward()                             # ④ 反向传播
        optimizer.step()                            # ⑤ 更新参数
        # 记录日志
        epoch_loss += loss.item()
        epoch_acc += model_accuracy(logreg_model, x_batch, y_batch)
    
    loss_values.append(epoch_loss / len(train_loader))
    train_accuracies.append(epoch_acc / N_train)
    
    # --- 验证阶段 ---
    val_acc = 0
    for x_batch, y_batch in val_loader:
        with torch.no_grad():                      # 验证时不需要梯度！
            val_acc += model_accuracy(logreg_model, x_batch, y_batch)
    val_accuracies.append(val_acc / N_val)
```

### 4.3 新旧训练循环对比

| 特性 | 旧版（手动采样） | 新版（DataLoader） |
|------|-------------------|---------------------|
| 迭代单位 | `n_iter` 次迭代 | `n_epoch` 个 epoch |
| 数据采样 | `np.random.choice` | DataLoader 自动处理 |
| 每次迭代看到的数据 | 随机 batch（可能重复） | 每个 epoch 遍历一次训练集 |
| 训练/验证拆分 | 手动管理 | `SubsetRandomSampler` |
| 验证评估 | 需要额外代码 | 独立的 `val_loader` 循环 |

> 🧠 **`n_iter` vs. `n_epoch`**：
> - **迭代 (iteration)**：处理一个 batch 
> - **Epoch**：遍历整个训练集一次
> - 关系：$\text{iterations per epoch} = \lceil N_{\text{train}} / \text{batch\_size} \rceil$
> - 例如：60 个训练样本，batch size 8 → 每个 epoch 有 $\lceil 60/8 \rceil = 8$ 次迭代

> ⚠️ **验证阶段使用 `torch.no_grad()`**：验证时只是评估模型，不需要计算梯度。关闭梯度追踪可以节省内存和计算。

---

## 5. `nn.Linear` —— 矩阵参数化

### 🎓 教学目标
掌握 `nn.Linear` 层的工作原理，理解它如何用矩阵乘法统一表示多分类模型的参数。

### 5.1 从向量参数到矩阵参数

回顾 Lecture 10 的多分类逻辑回归：每个类别 $k$ 有自己的权重向量 $w_k \in \mathbb{R}^n$ 和偏置 $b_k$。

$$
z_k = w_k^\top x + b_k
$$

将所有类别的参数组合成矩阵形式：

$$
z = Ax + b = \begin{bmatrix}
\rule[.6ex]{4ex}{0.75pt} & w_1^\top & \rule[.6ex]{4ex}{0.75pt}\\
\rule[.6ex]{4ex}{0.75pt} & w_2^\top & \rule[.6ex]{4ex}{0.75pt}\\
& \vdots & \\
\rule[.6ex]{4ex}{0.75pt} & w_M^\top & \rule[.6ex]{4ex}{0.75pt}\\
\end{bmatrix}\begin{bmatrix}
\rule[-1ex]{0.5pt}{4ex}\\
x\\
\rule[1ex]{0.5pt}{4ex}\\
\end{bmatrix}
+\begin{bmatrix}
b_1\\
b_2\\
\vdots\\
b_M
\end{bmatrix}
= \begin{bmatrix}
z_1\\
z_2\\
\vdots\\
z_M
\end{bmatrix}
$$

### 5.2 `nn.Linear` 的接口

```python
import torch.nn as nn

layer = nn.Linear(in_features=N, out_features=M, bias=True)
# N: 输入维度
# M: 输出维度（= 类别数）
# bias: 是否包含偏置项 b
```

`nn.Linear(N, M)` 内部维护：
- **权重矩阵** $W \in \mathbb{R}^{M \times N}$（自动创建为 `nn.Parameter`）
- **偏置向量** $b \in \mathbb{R}^{M}$（如果 `bias=True`）

计算过程：$\text{output} = x W^\top + b$

### 5.3 为什么使用 `nn.Linear`？

| 对比 | 手动 `nn.Parameter` | `nn.Linear` |
|------|---------------------|-------------|
| 参数定义 | 需要手动创建 w 和 b | 自动创建权重和偏置 |
| 矩阵乘法 | 手动实现 `w @ x + b` | 自动计算 |
| 维度管理 | 需要自己 squeeze/unsqueeze | **自动处理！** |
| 初始化 | 手动设定初始值 | 内置合理的默认初始化 |

> 💡 **关键优势**：使用 `nn.Linear` 后，我们不再需要手动做 `unsqueeze(-1)` 和 `squeeze(-1)` 来匹配维度！这是因为 `nn.Linear` 期望的输入格式是 `[batch_size, in_features]`，这与 DataLoader 返回的张量形状天然匹配。

---

## 6. 多分类逻辑回归实战

### 🎓 教学目标
用 `nn.Module` + `nn.Linear` + `CrossEntropyLoss` + `DataLoader` 实现一个完整的 4 分类模型。

### 6.1 模型定义

```python
class MulticlassLogisticRegression(nn.Module):
    def __init__(self, N, M):
        super().__init__()
        self.N = N  # 输入维度
        self.M = M  # 类别数
        self.weight_matrix = nn.Linear(N, M, bias=True)
        # nn.Linear(2, 4) → 权重矩阵 4×2 + 偏置 4×1
        # 输入 x ∈ ℝ² → 输出 z ∈ ℝ⁴（4个类别的 logits）

    def forward(self, x):
        return self.weight_matrix(x)
        # 注意：不需要手动加 softmax！
        # CrossEntropyLoss 内部会处理
```

> ⚠️ **为什么 `forward` 不加 Softmax？** PyTorch 的 `nn.CrossEntropyLoss` 期望输入是 **logits**（原始得分），它内部会自动计算 Softmax + 负对数似然。如果你在模型中额外加了 Softmax，等于做了**两次** Softmax，结果会错误。

### 6.2 回顾：交叉熵损失

对于模型输出 logits $z = f_\theta(x)$，交叉熵损失为：

$$
\ell_{ce}(f_\theta(x), y) = -\log\left(\text{softmax}(f_\theta(x))_y\right) = -\log\left(\frac{e^{z_y}}{\sum_{j=1}^{M} e^{z_j}}\right)
$$

其中 $y$ 是正确类别的索引。

### 6.3 四分类数据集

```python
import torch
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler

class FourClassDataset(Dataset):
    def __init__(self, N, sigma):
        self.N = N
        self.sigma = sigma
        # 4 个类别，中心分别在 (1,1), (-1,1), (-1,-1), (1,-1)
        self.class_zero  = self.sigma * torch.randn(N, 2) + torch.tensor([1, 1])
        self.class_one   = self.sigma * torch.randn(N, 2) + torch.tensor([-1, 1])
        self.class_two   = self.sigma * torch.randn(N, 2) + torch.tensor([-1, -1])
        self.class_three = self.sigma * torch.randn(N, 2) + torch.tensor([1, -1])
        self.data = torch.cat((self.class_zero, self.class_one, 
                               self.class_two, self.class_three), dim=0)
        self.labels = torch.cat((
            torch.zeros(self.N), torch.ones(self.N),
            2 * torch.ones(self.N), 3 * torch.ones(self.N)
        )).long()  # ← 注意：CrossEntropyLoss 要求标签是 long 类型！

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = self.data[idx]
        y = self.labels[idx]
        return x, y
```

> 🧠 **`.long()` 的重要性**：`nn.CrossEntropyLoss` 要求标签是 `torch.long`（即 `int64`）类型。如果使用 `float` 类型的标签会报错。这是因为标签是类别**索引**，不是连续值。

### 6.4 完整训练代码

```python
import numpy as np

# 创建数据集
N = 50
sigma = 0.6
dataset = FourClassDataset(N, sigma)

# ===== 数据拆分（60:20:20）=====
N_train, N_val, N_test = 120, 40, 40
batch_size = 16
indices = np.arange(len(dataset))
np.random.shuffle(indices)
train_loader = DataLoader(dataset, batch_size=batch_size,
                          sampler=SubsetRandomSampler(indices[:N_train]))
val_loader   = DataLoader(dataset, batch_size=batch_size,
                          sampler=SubsetRandomSampler(indices[N_train:N_train+N_val]))
test_loader  = DataLoader(dataset, batch_size=batch_size,
                          sampler=SubsetRandomSampler(indices[N_train+N_val:]))

# ===== 模型 + 损失 + 优化器 =====
N_features = 2  # 2D 输入
M_classes = 4   # 4 个类别
model = MulticlassLogisticRegression(N_features, M_classes)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=1e-4, momentum=0.99)

# ===== 精度计算 =====
def multiclass_model_accuracy(model, input_data, labels):
    predictions = model(input_data)            # 不需要 squeeze/unsqueeze！
    predicted_classes = torch.argmax(predictions, dim=1)  # 取最高分的类别
    n_correct = torch.sum(torch.eq(predicted_classes, labels))
    return n_correct

# ===== 训练循环 =====
n_epoch = 300
loss_values, train_accuracies, val_accuracies = [], [], []

for n in range(n_epoch):
    epoch_loss, epoch_acc = 0, 0
    
    for x_batch, y_batch in train_loader:
        optimizer.zero_grad()
        predictions = model(x_batch)            # 前向传播（无需维度调整！）
        loss = criterion(predictions, y_batch)  # 交叉熵损失
        loss.backward()                         # 反向传播
        optimizer.step()                        # 更新参数
        epoch_loss += loss.item()
        epoch_acc += multiclass_model_accuracy(model, x_batch, y_batch)
    
    loss_values.append(epoch_loss / len(train_loader))
    train_accuracies.append(epoch_acc / N_train)
    
    # 验证
    val_acc = 0
    for x_batch, y_batch in val_loader:
        with torch.no_grad():
            val_acc += multiclass_model_accuracy(model, x_batch, y_batch)
    val_accuracies.append(val_acc / N_val)
```

### 6.5 精度计算解析

```python
def multiclass_model_accuracy(model, input_data, labels):
    predictions = model(input_data)                        # shape: [batch, 4]
    predicted_classes = torch.argmax(predictions, dim=1)   # shape: [batch]
    n_correct = torch.sum(torch.eq(predicted_classes, labels))
    return n_correct
```

| 步骤 | 操作 | 维度变化 |
|------|------|----------|
| 前向传播 | `model(x)` | `[16, 2]` → `[16, 4]` |
| 取 argmax | `torch.argmax(, dim=1)` | `[16, 4]` → `[16]` |
| 比较 | `torch.eq(pred, label)` | `[16]` → `[16]`（布尔） |
| 求和 | `torch.sum(...)` | `[16]` → 标量 |

> 💡 **`dim=1` 的含义**：`torch.argmax(predictions, dim=1)` 在**列方向**上取最大值的索引——即对每个样本找到得分最高的类别。

---

## 7. 为什么 PyTorch 默认累加梯度？

### 🎓 教学目标
理解 PyTorch "梯度不自动清零"这一设计选择背后的工程考量。

### 7.1 问题

在我们的训练代码中，总是需要手动调用：

```python
optimizer.zero_grad()    # 或
w_gd.grad = 0            # 早期手动版本
```

**为什么 PyTorch 不在每次 `.backward()` 后自动清零梯度？**

### 7.2 原因：梯度累积 (Gradient Accumulation)

在实际场景中，数据集可能非常庞大，一个完整 batch 的数据可能**无法放入 GPU 内存**。解决方案是**梯度累积**：

```python
# 假设想要 effective_batch_size = 64，但 GPU 只能放 16 个样本
accumulation_steps = 4  # 64 / 16

optimizer.zero_grad()
for i, (x, y) in enumerate(dataloader):
    loss = criterion(model(x), y)
    loss = loss / accumulation_steps   # 平均梯度
    loss.backward()                     # 梯度累加！
    
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()               # 每 4 步才更新一次
        optimizer.zero_grad()          # 更新后清零
```

| 策略 | 等效 batch size | GPU 内存需求 |
|------|----------------|--------------|
| 直接大 batch | 64 | 64 样本的内存 |
| 梯度累积 (4×16) | 64 | 仅 16 样本的内存 |

> 🧠 **设计哲学**：PyTorch 默认累加梯度给了用户更大的灵活性。如果默认清零，梯度累积就需要更复杂的 workaround。而默认累加，只需一行 `zero_grad()` 就能实现"不累加"的行为。

> 🚀 **工业实践**：梯度累积在训练大型语言模型（如 GPT、Llama）时非常常用。这些模型即使在多块 A100 GPU 上也可能放不下一个理想的 batch size，梯度累积是关键的工程技巧。

---

## 8. 总结与展望

### ✅ 本讲要点

1. **训练/验证/测试集**是 ML 实验设计的基础——三者各有不同的角色，不能混用
2. **`Dataset`** 类通过 `__init__`、`__len__`、`__getitem__` 三个方法定义数据接口
3. **`DataLoader`** 自动化了 batch 采样、数据打乱和子集划分
4. **`SubsetRandomSampler`** 允许用索引拆分数据集，无需复制数据
5. **`nn.Linear`** 用矩阵乘法实现线性变换，自动管理权重和偏置
6. **多分类模型**使用 `nn.Linear` + `CrossEntropyLoss`，不需要手动 Softmax
7. **梯度累积**是 PyTorch 默认不清零梯度的设计原因——支持大规模训练

### 🔮 预告

> 下一讲为**期中复习**，将系统回顾 PyTorch 基础、张量操作、自动微分、反向传播、线性回归、分类模型、数据集与训练循环。

### 🧪 建议实验

1. 修改 `sigma` 的值（从 0.6 到 1.5），观察分类精度如何下降
2. 对比不同的 batch size（4, 16, 64）对训练速度和精度的影响
3. 尝试用 `torch.optim.Adam` 替换 SGD，比较收敛速度
4. 将数据集扩展到 6 个或 8 个类别，观察模型是否仍能学到合理的决策边界
5. **挑战**：实现一个从图片文件夹加载数据的自定义 `Dataset`（使用懒加载模式）

---

## 📚 关键术语表

| 英文 | 中文 | 定义 |
|------|------|------|
| Training Set | 训练集 | 模型从中学习参数的数据子集 |
| Validation Set | 验证集 | 用于调整超参数的数据子集，模型不在上面训练 |
| Test Set | 测试集 | 最终评估模型泛化能力的数据子集 |
| Generalization | 泛化 | 模型在未见过的数据上表现良好的能力 |
| Data Leakage | 数据泄露 | 测试/验证数据意外出现在训练集中 |
| Dataset | 数据集类 | PyTorch 中定义数据接口的抽象基类 |
| DataLoader | 数据加载器 | 自动化 batch 采样和数据打乱的工具 |
| SubsetRandomSampler | 子集随机采样器 | 从指定索引中随机采样的采样器 |
| Epoch | 训练轮次 | 遍历整个训练集一次 |
| nn.Linear | 线性层 | 实现 $y = xW^\top + b$ 的参数化层 |
| Gradient Accumulation | 梯度累积 | 多个 mini-batch 累积梯度后再更新参数 |
| Lazy Loading | 懒加载 | 按需加载数据而非一次性全部载入内存 |
| argmax | 取最大值索引 | 找到张量中最大元素的索引位置 |

## 📖 参考资料

1. PyTorch Dataset 文档 - https://pytorch.org/docs/stable/data.html#torch.utils.data.Dataset
2. PyTorch DataLoader 文档 - https://pytorch.org/docs/stable/data.html#torch.utils.data.DataLoader
3. PyTorch nn.Linear 文档 - https://pytorch.org/docs/stable/generated/torch.nn.Linear.html
4. Torchvision 预置数据集 - https://pytorch.org/vision/stable/datasets.html

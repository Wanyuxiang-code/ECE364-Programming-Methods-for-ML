# Lecture 14 - 多层感知机 (Multi-layer Perceptrons)

> **ECE364 - Programming Methods for Machine Learning**  
> **讲师**: Nickvash Kani

---

## 📋 本节概要

| 主题 | 核心内容 |
|------|----------|
| **逻辑回归的局限** | 线性决策边界无法拟合非线性数据 |
| **多层线性模型的问题** | 多层线性变换等价于单层线性变换 |
| **非线性激活函数** | ReLU 打破线性坍缩，实现分段线性决策边界 |
| **常见激活函数** | ReLU、Sigmoid、Tanh、Leaky ReLU |
| **多层感知机 (MLP)** | 深度神经网络的基础架构 |
| **FashionMNIST 实验** | 用 MLP 进行图像分类 |
| **全连接层的问题** | 参数随输入维度爆炸增长 |

---

## 1. 逻辑回归的局限 (Limits of Logistic Regression)

### 🎓 教学目标
理解为什么逻辑回归在面对非线性可分数据时会失败，从而引出对更强大模型的需求。

### 1.1 回顾：多分类逻辑回归

多分类逻辑回归通过矩阵-向量乘法将输入 $x \in \mathbb{R}^N$ 映射为类别得分 $z \in \mathbb{R}^M$：

$$
z = Wx + b = \begin{bmatrix}
\rule[.6ex]{4ex}{0.75pt} & w_1^\top & \rule[.6ex]{4ex}{0.75pt}\\
\rule[.6ex]{4ex}{0.75pt} & w_2^\top & \rule[.6ex]{4ex}{0.75pt}\\
& \vdots & \\
\rule[.6ex]{4ex}{0.75pt} & w_M^\top & \rule[.6ex]{4ex}{0.75pt}\\
\end{bmatrix}\begin{bmatrix}
x_1\\
x_2\\
\vdots\\
x_N
\end{bmatrix}
+\begin{bmatrix}
b_1\\
b_2\\
\vdots\\
b_M
\end{bmatrix}
$$

再通过 Softmax 将得分转为概率：

$$
\text{softmax}(z)_k = P(\text{Class } y = k | x) = \frac{e^{z_k}}{\sum_{j=1}^{M} e^{z_j}}
$$

PyTorch 中使用 `nn.Linear(N, M, bias=True)` 实现。

### 1.2 两半月数据集 (Two Moons Dataset)

本节使用一个经典的非线性可分数据集——**两半月数据集**来演示逻辑回归的局限：

```python
class TwoMoonsDataset(Dataset):
    def __init__(self, sigma, N):
        self.sigma = sigma
        self.N = N
        self.radius = 1
        # 生成两个半月形分布的数据
        # 正类：上半月
        # 负类：下半月（偏移后）
        self.positive_data = ...  # 上半月 + 高斯噪声
        self.negative_data = ...  # 下半月 + 高斯噪声
        self.data = torch.cat((self.positive_data, self.negative_data), dim=0)
        self.labels = torch.cat((torch.ones(N), torch.zeros(N))).long()
```

### 1.3 逻辑回归在两半月上的表现

```python
class MulticlassLogisticRegression(nn.Module):
    def __init__(self, N, M):
        super().__init__()
        self.weight_matrix = nn.Linear(N, M, bias=True)

    def forward(self, x):
        return self.weight_matrix(x)
```

**结果**：逻辑回归只能学到一条**直线**作为决策边界，无法完美分离两半月数据。

> 🧠 **核心问题**：逻辑回归的决策边界由 $w^\top x + b = 0$ 定义——这永远是一个**超平面**（2D中是直线）。对于需要**曲线**决策边界的数据，逻辑回归束手无策。

```
单层逻辑感知机：
       x₁ ──┐
             ├──→ [W·x + b] ──→ softmax ──→ ŷ
       x₂ ──┘
       
       只能画出一条直线作为决策边界！
```

---

## 2. 为什么不能简单堆叠线性层？

### 🎓 教学目标
理解为什么简单地堆叠多个线性层并不能增强模型的表达能力——这是引入非线性激活函数的关键动机。

### 2.1 尝试：两层线性模型（无激活函数）

如果我们天真地将两个线性层串联起来，会发生什么？

```python
class MulticlassLogisticRegression_Test3(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight_matrix = nn.Linear(N, 2, bias=True)    # W₁
        self.weight_matrix_2 = nn.Linear(2, M, bias=True)  # W₂

    def forward(self, x):
        x = self.weight_matrix(x)
        # ❌ 没有激活函数！
        z = self.weight_matrix_2(x)
        return z
```

### 2.2 数学分析：线性坍缩

没有 ReLU，两个线性层**坍缩**为一个线性变换：

$$
\text{Output} = W_2(W_1 x + b_1) + b_2 = \underbrace{(W_2 W_1)}_{\text{等价的单一矩阵}} x + \underbrace{(W_2 b_1 + b_2)}_{\text{等价的偏置}}
$$

**结论**：无论堆叠多少个线性层，最终效果等价于**一个**线性变换——决策边界仍然是一条直线。

> ⚠️ **关键洞察**：$n$ 个线性函数的组合仍然是线性函数。要打破线性，**必须**在层之间注入非线性操作。

---

## 3. 非线性激活函数：ReLU 的引入

### 🎓 教学目标
理解 ReLU 如何通过引入非线性来打破多层线性变换的坍缩，使神经网络能够学习复杂的决策边界。

### 3.1 ReLU 函数

**整流线性单元** (Rectified Linear Unit, ReLU)：

$$
\text{ReLU}(z) = \max\{0, z\}
$$

简单地将负数阈值为零。虽然看起来非常简单，但它是一个**非线性**函数。

### 3.2 带 ReLU 的两层模型

在两个线性层之间加入 ReLU：

$$
x_1 = W_1 x + b_1
$$
$$
x_2 = \text{ReLU}(x_1)
$$
$$
z = W_2 x_2 + b_2
$$

```python
class MulticlassLogisticRegression_Test2(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight_matrix = nn.Linear(N, 2, bias=True)    # W₁
        self.weight_matrix_2 = nn.Linear(2, M, bias=True)  # W₂

    def forward(self, x):
        x = self.weight_matrix(x)
        x = torch.nn.functional.relu(x)  # ✅ ReLU 非线性！
        z = self.weight_matrix_2(x)
        return z
```

### 3.3 ReLU 如何实现非线性决策边界

ReLU 通过**弯折输入空间**来发挥作用：

1. **选择性激活**：ReLU 将中间向量的负分量置零
2. **分区域行为**：网络在输入空间的不同区域表现出不同的线性行为
3. **分段线性函数**：整体模型变成一个**分段线性函数**而非单一线性函数
4. **组合效果**：多个分段线性区域组合起来形成**非线性**的曲线决策边界

> 💡 **直觉理解**：
> - 没有 ReLU：所有空间区域使用同一组线性变换 → 直线
> - 有 ReLU：不同空间区域使用不同的线性变换组合 → 折线/曲线
> 
> 每个 ReLU 神经元在 "开"（正值）和 "关"（零值）之间切换，不同组合的开关状态定义了输入空间的不同区域。

### 3.4 两层模型在两半月数据上的实战

```python
class TwoLayerModel(nn.Module):
    def __init__(self, N, L, M):
        super().__init__()
        self.weight_matrix1 = nn.Linear(N, L, bias=True)  # 第1层
        self.weight_matrix2 = nn.Linear(L, M)              # 第2层

    def forward(self, x):
        x = self.weight_matrix1(x)
        x = torch.nn.functional.relu(x)  # ReLU
        z = self.weight_matrix2(x)
        return z
```

设置超参数：
- 输入维度 $N = 2$（二维数据）
- 隐藏层维度 $L = 8$
- 输出维度 $M = 2$（二分类）

**结果**：仅用 2 层和 8 个隐藏单元，模型就能学到一条**曲线**决策边界，完美分离两半月数据！

> 🚀 **从直线到曲线的飞跃**：
> 
> | 模型 | 决策边界 | 两半月表现 |
> |------|----------|-----------|
> | 逻辑回归 (1层) | 直线 | ❌ 无法分离 |
> | 2层线性 (无ReLU) | 直线 | ❌ 等价于1层 |
> | 2层 + ReLU | 曲线 | ✅ 完美分离 |

---

## 4. 常见激活函数

### 🎓 教学目标
了解深度学习中常用的激活函数及其特性，理解不同激活函数的优缺点。

### 4.1 激活函数一览

| 名称 | 公式 | 特性 | PyTorch |
|------|------|------|---------|
| **ReLU** | $\sigma(z) = \max\{0, z\}$ | 简单高效，可能有"死神经元" | `nn.ReLU()` |
| **Sigmoid** | $\sigma(z) = \frac{1}{1+e^{-z}}$ | 输出 $(0,1)$，梯度可能消失 | `nn.Sigmoid()` |
| **Tanh** | $\sigma(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}$ | 输出 $(-1,1)$，零中心化 | `nn.Tanh()` |
| **Leaky ReLU** | $\sigma_\tau(z) = \begin{cases} z & z \geq 0 \\ -\tau z & z < 0 \end{cases}$ | 避免死神经元（小负斜率 $\tau$） | `nn.LeakyReLU()` |

### 4.2 各激活函数详解

#### ReLU（最常用）
$$
\sigma(z) = \begin{cases}
z, & z \geq 0 \\
0, & z < 0
\end{cases} = \max\{0, z\}
$$

- ✅ 计算高效（只是一个 `max` 操作）
- ✅ 不会出现梯度消失（正区间梯度为 1）
- ❌ **死神经元问题**：一旦输入全为负，梯度永远为 0，神经元"死掉"

#### Sigmoid
$$
\sigma(z) = \frac{1}{1+e^{-z}}
$$

- ✅ 输出在 $(0, 1)$——可解释为概率
- ❌ **梯度消失**：$|z|$ 很大时，$\sigma'(z) \approx 0$
- ❌ 不是零中心——输出全为正

#### Tanh
$$
\sigma(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}} = 2\text{sigmoid}(2z) - 1
$$

- ✅ 零中心化——输出在 $(-1, 1)$
- ❌ 仍有梯度消失问题

#### Leaky ReLU
$$
\sigma_\tau(z) = \begin{cases}
z, & z \geq 0 \\
-\tau z, & z < 0
\end{cases}
$$

- ✅ 解决死神经元问题（负区间有小梯度 $\tau$，通常 $\tau = 0.01$）
- ✅ 保持 ReLU 的计算效率

> 🧠 **实践建议**：
> - **默认选择 ReLU**——简单且在大多数情况下效果很好
> - 如果遇到死神经元问题，尝试 **Leaky ReLU**
> - Sigmoid 主要用于输出层（二分类概率），很少用于隐藏层
> - Tanh 在某些 RNN 架构中仍有使用

---

## 5. 多层感知机 (Multi-layer Perceptron, MLP)

### 🎓 教学目标
理解 MLP 的架构——深度和宽度的概念，以及如何在 PyTorch 中实现 MLP。

### 5.1 MLP 的定义

上面创建的两层模型就是一个**两层感知机**。一般地：

- **感知机 (Perceptron)**：一个将输入向量变换到另一个向量的权重矩阵
- **多层感知机 (MLP)**：多个感知机通过非线性激活函数串联而成
- **全连接网络 (Fully-Connected Network)**：MLP 的另一个名称

$$
f_\theta(x) = W_K \sigma(W_{K-1} \sigma(W_{K-2} \cdots W_2 \sigma(W_1 x)))
$$

其中 $\theta = \{W_1, W_2, \ldots, W_K\}$ 是所有待学习参数。

### 5.2 MLP 的关键概念

| 术语 | 含义 |
|------|------|
| **层 (Layer)** | 一个线性变换 + 激活函数 |
| **隐藏层 (Hidden Layer)** | 位于输入和输出之间、带有激活函数的层 |
| **深度 (Depth)** | 网络的层数 $K$ |
| **宽度 (Width)** | 每个隐藏层的维度 $d_1, d_2, \ldots, d_{K-1}$ |
| **超参数 (Hyperparameter)** | 需要手动设定的参数（如层数、宽度） |
| **模型架构 (Architecture)** | 网络的结构设计 |

> MLP 是本课程中的**第一个深度神经网络 (Deep Neural Network)**！

### 5.3 MLP 的架构示意

对于一个 3 层 MLP（2 个隐藏层）：

```
输入层        隐藏层1       隐藏层2       输出层
  ○ ──────→ ○ ──σ──→ ○ ──σ──→ ○
  ○ ──────→ ○ ──σ──→ ○ ──σ──→ ○
  ○ ──────→ ○ ──σ──→ ○ ──σ──→ ○
  ○ ──────→ ○ ──σ──→            
            
  N维        d₁维      d₂维      M维
```

每条箭头代表一个权重乘法；每个节点的值 = 所有输入箭头的加权和 + 激活函数。

### 5.4 PyTorch 实现

```python
class MyMLPModel(nn.Module):
    def __init__(self, input_dim, h1, output_dim, activation_fn):
        super().__init__()
        # 使用 nn.Linear 定义全连接层
        self.fc1 = nn.Linear(input_dim, h1)     # 输入层 → 隐藏层
        self.fc2 = nn.Linear(h1, output_dim)     # 隐藏层 → 输出层
        self.activation = activation_fn          # 激活函数

    def forward(self, x):
        x = self.fc1(x)           # 线性变换
        x = self.activation(x)    # 非线性激活
        z = self.fc2(x)           # 线性变换到输出
        return z                  # 返回 logits（不加 softmax！）
```

> ⚠️ **注意**：`forward` 返回的是 **logits**（原始得分），而不是概率。因为 `nn.CrossEntropyLoss` 内部已经包含了 Softmax 操作。

---

## 6. 实战：MLP 进行 FashionMNIST 图像分类

### 🎓 教学目标
将 MLP 应用于真实的图像分类任务，理解数据预处理、模型构建和训练流程。

### 6.1 FashionMNIST 数据集

| 属性 | 值 |
|------|-----|
| 图像大小 | $28 \times 28$ 灰度图 |
| 类别数 | 10 |
| 类别 | T恤、长裤、套头衫、连衣裙、外套、凉鞋、衬衫、运动鞋、包、踝靴 |
| 训练集 | 60,000 张 |

### 6.2 数据预处理：图像展平

**关键步骤**：MLP 接受向量输入，因此需要将 $28 \times 28$ 的图像**展平 (flatten)** 为长度 $784$ 的一维向量：

```python
class FashionMNIST(Dataset):
    def __init__(self):
        self.data = torchvision.datasets.FashionMNIST(
            root='./', download=True, train=True,
            transform=transforms.Compose([transforms.ToTensor()])
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image, label = self.data[idx]
        return image.reshape(-1), label  # ← 展平为 784 维向量
```

### 6.3 模型与训练配置

```python
# 模型参数
input_dim = 784   # 28×28 展平后
h1 = 128          # 隐藏层宽度
output_dim = 10   # 10 个类别
activation_fn = nn.ReLU()

model = MyMLPModel(input_dim, h1, output_dim, activation_fn)

# 损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=1e-3,
    momentum=0.99,
    weight_decay=1e-4
)
```

### 6.4 训练结果

- **训练准确率**：接近 100%（几乎完美拟合训练数据）
- **验证准确率**：约 80%
- **过拟合现象**：训练准确率远高于验证准确率 → 模型记住了训练数据但泛化能力有限

> 🧠 **实践观察**：仅用简单的两层 MLP（784 → 128 → 10）就能在 FashionMNIST 上达到约 80% 的验证准确率。这已经很不错了，但还有提升空间。

---

## 7. 全连接层的致命问题

### 🎓 教学目标
理解全连接层在高维输入（如大图像）上面临的参数爆炸问题，引出对更好架构（CNN）的需求。

### 7.1 参数爆炸

考虑一个全连接层，输入和输出都是 $256 \times 256$ 的图像：

- 输入维度：$256 \times 256 = 65,536$
- 输出维度：$256 \times 256 = 65,536$
- **权重数量**：$65,536 \times 65,536 = 2^{32} = 4,294,967,296$

$$
\boxed{256^2 \times 256^2 = 2^{32} \approx 43 \text{亿参数！}}
$$

> ⚠️ 这大约等于很多小型 LLM 的参数量，但这只是网络中的**一层**，而且它的能力远不及 LLM！

### 7.2 问题总结

| 问题 | 说明 |
|------|------|
| **参数量巨大** | 全连接层的参数 $= N_{\text{in}} \times N_{\text{out}}$，随输入维度**二次增长** |
| **忽略空间结构** | 图像的像素被展平为一维向量，**相邻像素的空间关系被完全丢弃** |
| **计算开销** | 巨大的权重矩阵导致前向/反向传播极其缓慢 |
| **内存压力** | 存储和更新数十亿参数需要大量 GPU 内存 |

### 7.3 解决方向

> 💡 **预告**：下一节课（Lecture 15）将介绍**卷积神经网络 (CNN)**——通过**局部连接**和**权重共享**两个核心思想，同时解决参数爆炸和空间结构丢失的问题。

---

## 8. 总结

### ✅ 核心知识点

```mermaid
graph TD
    A["逻辑回归<br>线性决策边界"] -->|"堆叠线性层？"| B["多层线性 = 单层线性<br>❌ 无法突破"]
    A -->|"加入 ReLU"| C["两层 + ReLU<br>✅ 分段线性决策边界"]
    C -->|"继续加深"| D["多层感知机 MLP<br>深度神经网络的基础"]
    D -->|"应用于图像"| E["FashionMNIST ~80%<br>但参数量巨大"]
    E -->|"问题"| F["全连接层参数爆炸<br>丢失空间信息"]
    F -->|"解决方案"| G["卷积神经网络 CNN<br>Lecture 15 →"]
```

### 📝 关键要点

1. **逻辑回归 = 线性**：决策边界是超平面，无法处理非线性可分数据
2. **线性堆叠无用**：$W_2 \cdot W_1 = W'$，多层线性等价于单层
3. **ReLU 是关键**：在层间注入非线性，使得网络能学习分段线性函数
4. **MLP = 线性层 + 激活函数交替堆叠**：深度和宽度是核心超参数
5. **全连接层的问题**：参数量随输入维度二次增长，且丢失空间信息

### 📖 关键术语速查表

| 英文 | 中文 | 要点 |
|------|------|------|
| Perceptron | 感知机 | 单个线性变换单元 |
| Multi-layer Perceptron (MLP) | 多层感知机 | 多个感知机 + 激活函数 |
| Activation Function | 激活函数 | 逐元素非线性函数 |
| ReLU | 整流线性单元 | $\max\{0, z\}$，最常用 |
| Hidden Layer | 隐藏层 | 带激活函数的中间层 |
| Depth | 深度 | 网络层数 |
| Width | 宽度 | 隐藏层维度 |
| Piecewise Linear | 分段线性 | ReLU 网络的函数类型 |
| Dead Neuron | 死神经元 | ReLU 输出恒为 0 |
| Flatten | 展平 | 将多维张量变为一维向量 |
| Hyperparameter | 超参数 | 手动设定的参数（层数、宽度等） |
| Model Architecture | 模型架构 | 网络的结构设计 |

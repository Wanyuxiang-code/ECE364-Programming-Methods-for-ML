# Lecture 15 - 卷积神经网络 (Convolutional Neural Networks)

> **ECE364 - Programming Methods for Machine Learning**  
> **讲师**: Nickvash Kani

---

## 📋 本节概要

| 主题 | 核心内容 |
|------|----------|
| **MLP 的问题回顾** | 置换不变性、参数爆炸、空间信息丢失 |
| **MLP 对平移敏感** | 图像平移几个像素就导致分类失败 |
| **卷积运算** | 1D/2D 卷积的数学定义与直觉 |
| **卷积神经网络** | 用卷积替代全连接层的深度网络 |
| **CNN 的关键参数** | stride、padding、kernel size |
| **池化层** | 最大池化、平均池化、全局池化 |
| **分类头** | 全局池化 + 全连接层 |
| **FashionMNIST 实战** | CNN vs MLP 的对比实验 |

---

## 1. MLP 的问题回顾

### 🎓 教学目标
通过对比实验，深入理解 MLP 的两个根本缺陷：**置换不变性**和**对平移的敏感性**，从而引出 CNN 的必要性。

### 1.1 实验设置：正常 vs 打乱的 FashionMNIST

本节设计了一个精巧的对比实验：

- **正常 FashionMNIST**：$28 \times 28$ 灰度图像，展平为 784 维向量
- **打乱 FashionMNIST**：用**同一个随机排列**打乱所有图像的像素顺序

```python
class ScrambledFashionMNIST(Dataset):
    def __init__(self):
        self.data = torchvision.datasets.FashionMNIST(...)
        # 生成一个固定的随机排列
        self.permutation = torch.randperm(len(self.data[0][0].view(-1)))

    def __getitem__(self, idx):
        image, label = self.data[idx]
        image = image.reshape(-1)
        image = image[self.permutation]  # ← 用固定排列打乱像素
        return image, label
```

人类完全**无法辨认**被打乱的图像，但 MLP 的表现如何呢？

### 1.2 三层 MLP 模型

```python
class ThreeLayerMLP(nn.Module):
    def __init__(self, input_dim, h1, h2, output_dim, activation_fn):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, h1)   # 784 → 128
        self.fc2 = nn.Linear(h1, h2)           # 128 → 64
        self.fc3 = nn.Linear(h2, output_dim)   # 64 → 10
        self.activation = activation_fn

    def forward(self, x):
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        z = self.fc3(x)
        return z
```

参数量计算：

$$
\begin{align}
\text{Layer 1} &= 784 \times 128 + 128 = 100,480 \text{ 参数}\\
\text{Layer 2} &= 128 \times 64 + 64 = 8,256 \text{ 参数}\\
\text{Layer 3} &= 64 \times 10 + 10 = 650 \text{ 参数}\\
\text{总计} &= 109,386 \text{ 参数}
\end{align}
$$

### 1.3 置换不变性 (Permutation Invariance)

**实验结果**：在正常数据和打乱数据上训练的两个 MLP，其**损失值和准确率几乎完全相同**！

> 🧠 **核心发现**：MLP 是**置换不变的**——打乱输入数据的顺序不影响训练结果。
> 
> 这意味着 MLP **完全忽略了空间结构**。对 MLP 来说，像素 (0,0) 在像素 (27,27) 旁边还是在像素 (5,5) 旁边，没有任何区别。

**当然，两个模型不能互相评估对方的数据**：

```python
# 在正常数据上训练的模型评估正常数据: ~80%
# 在打乱数据上训练的模型评估打乱数据: ~80%
# 在正常数据上训练的模型评估打乱数据: ~10% (随机猜测)
# 在打乱数据上训练的模型评估正常数据: ~10% (随机猜测)
```

### 1.4 对平移的敏感性

更严重的问题：如果图像仅仅**向右平移 2 个像素**呢？

```python
class ShiftedFashionMNIST(Dataset):
    def __init__(self, n=0, m=0):
        self.n = n  # 右移像素数
        self.m = m  # 下移像素数
        ...

    def __getitem__(self, idx):
        image, label = self.data[idx]
        # 将图像向右平移 n 个像素，顶部/左侧补零
        shifted_image = torch.zeros_like(image)
        shifted_image[:, y_start:y_end, x_start:x_end] = \
            image[:, 0:H-self.m, 0:W-self.n]
        return shifted_image.reshape(-1), label
```

**结果**：在正常数据上训练的 MLP，面对仅仅平移了 2 个像素的图像，**准确率大幅下降**！

> ⚠️ **致命问题**：
> 1. MLP **忽略空间结构** → 不能利用"相邻像素相关"的先验
> 2. MLP **对平移敏感** → 即使微小平移也会导致分类失败
> 3. MLP **参数量巨大** → 仅 $28 \times 28$ 图像就需要 10 万+参数

---

## 2. 从全连接到卷积：三种连接方式

### 🎓 教学目标
理解从全连接层到卷积层的演进——通过局部连接和权重共享，解决 MLP 的两大问题。

### 2.1 全连接层 (Fully Connected Layer)

每个隐藏单元**查看整个图像**：

```
输入（所有像素）──────→ 每个输出神经元
                        （与所有输入相连）
```

- 参数量：$N_{\text{in}} \times N_{\text{out}}$
- ❌ 参数量随输入维度二次增长
- ❌ 无空间感知能力

### 2.2 局部连接层 (Locally Connected Layer)

每个隐藏单元只查看**图像的一小块区域**：

```
输入（局部区域）──→ 输出神经元 1 (独立权重)
输入（另一区域）──→ 输出神经元 2 (独立权重)
         ...
```

- ✅ 利用了空间局部性
- ❌ 每个位置的权重仍然独立，参数量仍然很多

### 2.3 卷积层 (Convolutional Layer)

每个隐藏单元查看**小区域**，且**所有位置共享同一组权重**：

```
输入（局部区域）──→ 输出神经元 1 ┐
输入（另一区域）──→ 输出神经元 2 ├── 共享权重！
输入（另一区域）──→ 输出神经元 3 ┘
```

- ✅ **局部连接**：只看小区域 → 参数少
- ✅ **权重共享**：所有位置用同一卷积核 → 参数更少
- ✅ **平移等变**：无论特征出现在哪，都能检测到

> 💡 **卷积层的两大核心思想**：
> 1. **局部性 (Locality)**：滤波器只覆盖小的感受野
> 2. **权重共享 (Weight Sharing)**：同一滤波器在所有位置重复使用

---

## 3. 卷积运算 (Convolution)

### 🎓 教学目标
理解卷积的数学定义——从1D到2D，建立对卷积作为"滑动模板匹配"的直觉。

### 3.1 连续时间卷积

对于连续时间信号 $x(t)$ 和 $h(t)$：

$$
y(t) = x(t) * h(t) = \int_{-\infty}^{\infty} x(\tau) h(t - \tau) d\tau
$$

概念上：**翻转**一个信号，**滑动**它，在每个位置计算两个信号的**内积**。

### 3.2 离散时间卷积

$$
y[n] = x[n] * h[n] = \sum_{k=-\infty}^{\infty} x[k] h[n-k]
$$

**例题**：$x[n] = \{2, 1, -3, 0, 4\}$ 与 $h[n] = \{1, 0, -1\}$ 的卷积：

$$
y[n] = \{2, 1, -5, -1, 7, 0, -4\}
$$

> 💡 **直觉**：在每个滑动位置，卷积计算移位信号与固定信号重叠部分的**点积**。因此，卷积本质上是一种**模板匹配 (template matching)**——评估模板与信号各局部区域的**相似度**。

### 3.3 卷积的矩阵视角

卷积也可以表示为矩阵乘法。以上面的例子为例：

$$
[2, 1, -3, 0, 4] * [1, 0, -1] = \begin{bmatrix}
2 & & \\
1 & 2 & \\
-3 & 1 & 2 \\
0 & -3 & 1 \\
4 & 0 & -3 \\
& 4 & 0 \\
& & 4
\end{bmatrix} \begin{bmatrix}
1 \\ 0 \\ -1
\end{bmatrix}
$$

> 虽然矩阵形式看起来效率不高，但在现代 GPU 上，使用**专用的张量乘法单元**实际上更高效。

### 3.4 二维卷积

对于图像 $X[i,j] \in \mathbb{R}^{H \times W}$ 和卷积核 $H[i,j] \in \mathbb{R}^{K \times K}$：

$$
Y[i, j] = \sum_{k_1=0}^{H-1}\sum_{k_2=0}^{W-1} X[k_1, k_2] \cdot H[i-k_1, j-k_2]
$$

**实际操作**：将卷积核在图像上**滑动**，在每个位置计算逐元素乘积之和。

**示例**：

$$
X = \begin{bmatrix}
3 & 3 & 2 & 1 & 0\\
0 & 0 & 1 & 3 & 1\\
3 & 1 & 2 & 2 & 3\\
2 & 0 & 0 & 2 & 2\\
2 & 0 & 0 & 0 & 1
\end{bmatrix}\quad
H = \begin{bmatrix}
0 & 1 & 2\\
2 & 2 & 0\\
0 & 1 & 2
\end{bmatrix}
$$

卷积核在 $5 \times 5$ 图像上滑动，每个位置输出一个标量（$3 \times 3$ 区域与核的逐元素乘积之和），最终得到 $3 \times 3$ 的输出。

### 3.5 卷积的实际效果

使用不同的卷积核可以实现不同的图像处理效果：

```python
# 边缘检测核 (Laplacian)
kernel = np.array([[1,  1, 1],
                   [1, -8, 1],
                   [1,  1, 1]])
```

将此核应用于灰度图像，可以**检测出图像中的边缘/轮廓**。这正是卷积神经网络学到的滤波器类型——低层网络学习边缘检测，高层网络学习更复杂的特征。

> 🧠 **实践注意**：在深度学习中，我们不需要手动设计卷积核——**核的权重是通过反向传播自动学习的**！

---

## 4. 卷积神经网络 (CNN)

### 🎓 教学目标
理解 CNN 的架构——如何用卷积层替代全连接层，以及 CNN 的两大优势。

### 4.1 CNN 的数学定义

CNN 用卷积操作替代了 MLP 中的矩阵乘法：

$$
f_\theta(x) = H_K * \sigma(H_{K-1} * \sigma(H_{K-2} \cdots H_2 * \sigma(H_1 * x)))
$$

$$
\theta = \{H_1, H_2, H_3, \ldots, H_K\}
$$

其中每个卷积算子 $H_k \in \mathbb{R}^{C_{\text{out}} \times K_1 \times K_2 \times C_{\text{in}}}$ 具有：
- $C_{\text{in}}$：输入通道数
- $C_{\text{out}}$：输出通道数（特征图数量）
- $K_1 \times K_2$：卷积核大小

### 4.2 CNN 的两大优势

| 优势 | 全连接层 (MLP) | 卷积层 (CNN) |
|------|---------------|-------------|
| **参数量** | 随输入尺寸二次增长 | 只取决于核大小和通道数 |
| **空间信息** | 完全丢失 | 保留空间局部关系 |

### 4.3 多通道卷积

在实际的 CNN 中，每一层可能有多个输入通道和多个输出通道：

- **输入**：$C_{\text{in}}$ 个通道（例如 RGB 图像有 3 个通道）
- **一个卷积核**：$C_{\text{in}}$ 个独立的 $K \times K$ 滤波器叠在一起
- **一个输出通道**：每个核与输入做卷积，得到**一个**特征图
- **多个输出通道**：使用 $C_{\text{out}}$ 个独立的核，产生 $C_{\text{out}}$ 个特征图

```
输入 (C_in 个通道)
    ↓
卷积核 1 → 特征图 1 ┐
卷积核 2 → 特征图 2 ├── 输出 (C_out 个通道)
    ...              │
卷积核 C_out → 特征图 C_out ┘
```

**参数量**（不含偏置）：$C_{\text{out}} \times K_1 \times K_2 \times C_{\text{in}}$

---

## 5. CNN 的关键组件

### 🎓 教学目标
掌握 stride、padding、kernel size 的含义以及输出尺寸的计算公式。

### 5.1 卷积层参数

| 参数 | 含义 | 常见值 |
|------|------|--------|
| **Kernel Size ($K$)** | 卷积核的大小 | $3 \times 3$, $5 \times 5$, $7 \times 7$ |
| **Stride ($s$)** | 滤波器每次滑动的步长 | 1 或 2 |
| **Padding ($p$)** | 图像边缘补零的圈数 | 通常 $\frac{K-1}{2}$（保持尺寸） |

#### Stride（步长）
- **stride=1**（默认）：滤波器每次移动 1 个像素
- **stride=2**：滤波器每次移动 2 个像素 → 输出高宽各减半

#### Padding（填充）
- **padding=0**：不填充，输出尺寸小于输入
- **padding=$\frac{K-1}{2}$**：对奇数核保持输入输出尺寸相同（"same" padding）

#### Kernel Size（核大小）
- 通常选择**奇数**大小（如 3, 5, 7），以确保核有一个中心像素
- **小核更受欢迎**：两个 $3 \times 3$ 核堆叠的感受野等于一个 $5 \times 5$ 核，但参数更少

### 5.2 输出尺寸公式 ⭐

对于输入 $X \in \mathbb{R}^{C_{\text{in}} \times H_{\text{in}} \times W_{\text{in}}}$，卷积层的输出尺寸：

$$
\boxed{H_{\text{out}} = \left\lfloor\frac{H_{\text{in}} + 2p - (K_H - 1) - 1}{s} + 1\right\rfloor}
$$

$$
\boxed{W_{\text{out}} = \left\lfloor\frac{W_{\text{in}} + 2p - (K_W - 1) - 1}{s} + 1\right\rfloor}
$$

**常见简化情况**：

| 配置 | stride | padding | 公式 | 效果 |
|------|--------|---------|------|------|
| 保持尺寸 | $s=1$ | $p=\frac{K-1}{2}$ | $H_{\text{out}} = H_{\text{in}}$ | 尺寸不变 |
| 尺寸减半 | $s=2$ | $p=\frac{K-1}{2}$ | $H_{\text{out}} = \lceil\frac{H_{\text{in}}}{2}\rceil$ | 高宽各减半 |

---

## 6. 池化层 (Pooling Layers)

### 🎓 教学目标
理解池化层的作用——降低特征图尺寸、减少参数、增加平移不变性。

### 6.1 为什么需要池化？

- **问题 1**：网络越深，需要越多计算 → 需要**减小特征图尺寸**
- **问题 2**：相邻特征图的值通常是**冗余的** → 可以压缩

### 6.2 最大池化 (Max Pooling)

取每个窗口内的**最大值**：

```
输入特征图 (4×4):          Max Pool (2×2, stride=2):
┌───┬───┬───┬───┐         ┌───┬───┐
│ 1 │ 3 │ 2 │ 4 │         │ 4 │ 6 │
├───┼───┼───┼───┤   →     ├───┼───┤
│ 2 │ 4 │ 1 │ 6 │         │ 8 │ 4 │
├───┼───┼───┼───┤         └───┴───┘
│ 8 │ 2 │ 3 │ 1 │
├───┼───┼───┼───┤
│ 1 │ 5 │ 2 │ 4 │
└───┴───┴───┴───┘
```

- 核大小 = 2, 步长 = 2 → 特征图高宽各**减半**
- PyTorch: `nn.MaxPool2d(kernel_size=2, stride=2)`

### 6.3 平均池化 (Mean/Average Pooling)

取每个窗口内的**平均值**。

### 6.4 全局池化 (Global Pooling)

将整个特征图压缩为**一个值**：

$$
\text{GlobalPooling}(Z_K) \in \mathbb{R}^{C}
$$

- **全局平均池化**：每个通道取所有空间位置的平均
- **全局最大池化**：每个通道取最大值
- PyTorch: `nn.AdaptiveAvgPool2d(output_size=(1, 1))`

> 💡 **全局池化的作用**：将任意尺寸的特征图压缩为固定长度的向量，从而可以接上全连接层做分类。

---

## 7. CNN 分类网络的典型结构

### 🎓 教学目标
理解端到端的 CNN 分类网络架构——从卷积到分类头。

### 7.1 典型 CNN 结构

```mermaid
graph LR
    A["输入图像<br>C×H×W"] --> B["Conv + ReLU<br>特征提取"]
    B --> C["Conv + ReLU<br>+ Pool"]
    C --> D["Conv + ReLU<br>+ Pool"]
    D --> E["Global Pool<br>C×1×1 → C"]
    E --> F["FC Layer<br>C → M"]
    F --> G["类别得分<br>M维"]
```

### 7.2 五层 CNN 实例

以输入为 RGB 图像 ($3 \times 28 \times 28$)、5 个类别为例：

```python
class FiveLayerCNN(nn.Module):
    def __init__(self, in_channels, n_classes):
        super().__init__()
        # 卷积层
        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=3, padding=1, stride=1, bias=False)
        self.conv2 = nn.Conv2d(16, 16, kernel_size=3, padding=1, stride=1, bias=False)
        self.conv3 = nn.Conv2d(16, 32, kernel_size=5, padding=2, stride=1, bias=False)
        self.conv4 = nn.Conv2d(32, 32, kernel_size=5, padding=2, stride=1, bias=False)
        self.conv5 = nn.Conv2d(32, 64, kernel_size=3, padding=1, stride=1, bias=False)
        # 池化层
        self.pooling = nn.MaxPool2d(kernel_size=2, stride=2)
        self.global_pooling = nn.AdaptiveAvgPool2d(output_size=(1, 1))
        # 激活函数
        self.activation_fn = nn.ReLU()
        # 分类头
        self.fc = nn.Linear(64, n_classes, bias=True)

    def forward(self, x):
        B = x.size(0)
        # 阶段1：两层卷积 + 池化
        x = self.activation_fn(self.conv1(x))     # → 16×28×28
        x = self.activation_fn(self.conv2(x))     # → 16×28×28
        z1 = self.pooling(x)                       # → 16×14×14

        # 阶段2：两层卷积 + 池化
        z1 = self.activation_fn(self.conv3(z1))   # → 32×14×14
        z1 = self.activation_fn(self.conv4(z1))   # → 32×14×14
        z2 = self.pooling(z1)                      # → 32×7×7

        # 阶段3：卷积 + 全局池化
        z2 = self.activation_fn(self.conv5(z2))   # → 64×7×7
        z3 = self.global_pooling(z2).view(B, -1)  # → 64

        # 分类
        z4 = self.fc(z3)                           # → 5 (类别得分)
        return z4
```

### 7.3 各层特征图形状分析

| 阶段 | 操作 | 输出形状 | 说明 |
|------|------|----------|------|
| 输入 | — | $3 \times 28 \times 28$ | RGB 图像 |
| Conv1 | $3 \times 3$, pad=1 | $16 \times 28 \times 28$ | 保持尺寸 |
| Conv2 | $3 \times 3$, pad=1 | $16 \times 28 \times 28$ | 保持尺寸 |
| MaxPool | $2 \times 2$, stride=2 | $16 \times 14 \times 14$ | 尺寸减半 |
| Conv3 | $5 \times 5$, pad=2 | $32 \times 14 \times 14$ | 保持尺寸 |
| Conv4 | $5 \times 5$, pad=2 | $32 \times 14 \times 14$ | 保持尺寸 |
| MaxPool | $2 \times 2$, stride=2 | $32 \times 7 \times 7$ | 尺寸减半 |
| Conv5 | $3 \times 3$, pad=1 | $64 \times 7 \times 7$ | 保持尺寸 |
| GlobalAvgPool | → $(1,1)$ | $64$ | 全局平均池化 |
| FC | $64 \to 5$ | $5$ | 分类得分 |

### 7.4 参数量计算 ⭐

$$
\begin{align}
\text{Conv1} &= 3 \times 16 \times 3 \times 3 = 432\\
\text{Conv2} &= 16 \times 16 \times 3 \times 3 = 2,304\\
\text{Conv3} &= 16 \times 32 \times 5 \times 5 = 12,800\\
\text{Conv4} &= 32 \times 32 \times 5 \times 5 = 25,600\\
\text{Conv5} &= 32 \times 64 \times 3 \times 3 = 18,432\\
\text{FC} &= 64 \times 5 + 5 = 325\\\\
\textbf{总计} &= \mathbf{59,893} \text{ 参数}
\end{align}
$$

> 🧠 **对比**：
> - MLP (784→128→64→10) = **109,386** 参数，处理 $28 \times 28$ 图像
> - 五层 CNN = **59,893** 参数，同样处理 $28 \times 28$ 图像
> - CNN 参数更少，且**不受输入图像尺寸影响**（卷积核大小固定）！

### 7.5 卷积层参数量公式

$$
\boxed{\text{参数量} = C_{\text{out}} \times C_{\text{in}} \times K_H \times K_W \quad (\text{不含偏置})}
$$

- **关键**：参数量**不依赖于输入图像的大小** $H_{\text{in}}, W_{\text{in}}$
- 对比全连接层：参数量 = $N_{\text{in}} \times N_{\text{out}}$ = $(C \times H \times W) \times N_{\text{out}}$

---

## 8. FashionMNIST 实战：CNN vs MLP

### 🎓 教学目标
通过实验对比 CNN 和 MLP 在 FashionMNIST 上的表现，验证 CNN 对平移的鲁棒性。

### 8.1 CNN 模型定义

```python
class MyCNNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False)
        self.pooling = nn.MaxPool2d(stride=2, kernel_size=2)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.activation = nn.ReLU()
        self.fc = nn.Linear(128, 10)

    def forward(self, x):
        B = x.size(0)
        x = self.activation(self.conv1(x))    # 32×28×28
        x = self.pooling(x)                    # 32×14×14
        x = self.activation(self.conv2(x))    # 64×14×14
        x = self.pooling(x)                    # 64×7×7
        x = self.activation(self.conv3(x))    # 128×7×7
        x = self.gap(x).view(B, -1)           # 128
        z = self.fc(x)                         # 10
        return z
```

**注意**：CNN 的输入是 **2D 图像** $1 \times 28 \times 28$，而不是展平后的 784 维向量！

```python
class FashionMNIST2D(Dataset):
    def __getitem__(self, idx):
        image, label = self.data[idx]
        return image, label  # ← 保持 2D！不再 reshape(-1)
```

### 8.2 分类准确率对比

| 指标 | MLP | CNN |
|------|-----|-----|
| 训练准确率 | ~100% | ~100% |
| 验证准确率 | ~80% | ~80% |
| 参数量 | 109,386 | 更少 |

**分类准确率相似**，但 CNN 有其他关键优势...

### 8.3 平移鲁棒性测试 ⭐

将测试图像向右平移 2 个像素后：

| 模型 | 正常数据准确率 | 平移数据准确率 |
|------|--------------|--------------|
| **MLP** | ~80% | **大幅下降** ❌ |
| **CNN** | ~80% | **基本保持** ✅ |

> 🎯 **CNN 的核心优势**：
> 1. **平移等变性**：卷积操作天然地对图像平移具有等变性——如果输入平移，输出也相应平移（而非完全改变）
> 2. **权重共享**：同一卷积核在所有位置使用，无论特征出现在图像的哪个位置都能检测到
> 3. **参数高效**：不受输入维度影响，更容易处理高分辨率图像

---

## 9. 总结

### ✅ 核心知识点

```mermaid
graph TD
    A["MLP 的问题<br>置换不变 \u0026 平移敏感"] --> B["需要利用空间信息"]
    B --> C["卷积运算<br>1D/2D 滑动模板匹配"]
    C --> D["CNN<br>Conv + ReLU + Pool"]
    D --> E["优势1: 参数不依赖输入尺寸"]
    D --> F["优势2: 保留空间结构"]
    D --> G["优势3: 平移等变性"]
    D --> H["典型结构<br>Conv blocks → Global Pool → FC"]
```

### 📝 关键公式

| 公式 | 用途 |
|------|------|
| $H_{\text{out}} = \lfloor\frac{H_{\text{in}} + 2p - K + 1}{s}\rfloor$ | 卷积输出尺寸 |
| 参数量 $= C_{\text{out}} \times C_{\text{in}} \times K^2$ | 卷积层参数（无偏置） |
| MLP: $f(x) = W_K \sigma(\cdots W_1 x)$ | 全连接网络 |
| CNN: $f(x) = H_K * \sigma(\cdots H_1 * x)$ | 卷积网络 |

### 📘 MLP vs CNN 全面对比

| 属性 | MLP | CNN |
|------|-----|-----|
| 连接方式 | 全连接 | 局部连接 + 权重共享 |
| 空间感知 | ❌ 无 | ✅ 有 |
| 参数效率 | ❌ 随输入尺寸增长 | ✅ 只取决于核大小 |
| 置换不变 | ✅ 是（但这是问题） | ❌ 不是（这是优点） |
| 平移鲁棒 | ❌ 敏感 | ✅ 等变 |
| 输入格式 | 展平向量 | 保持 2D/3D 结构 |
| 适用场景 | 表格数据 | 图像/信号数据 |

### 📖 关键术语速查表

| 英文 | 中文 | 要点 |
|------|------|------|
| Convolution | 卷积 | 滑动模板匹配操作 |
| Convolutional Neural Network (CNN) | 卷积神经网络 | 用卷积层替代全连接层 |
| Feature Map | 特征图 | 卷积层的输出 |
| Kernel/Filter | 卷积核/滤波器 | 可学习的小矩阵 |
| Stride | 步长 | 滤波器滑动的步幅 |
| Padding | 填充 | 图像边缘补零 |
| Max Pooling | 最大池化 | 取窗口内最大值 |
| Global Average Pooling | 全局平均池化 | 压缩每个通道为一个值 |
| Receptive Field | 感受野 | 输出位置所"看到"的输入区域 |
| Permutation Invariance | 置换不变性 | MLP 的属性，忽略顺序 |
| Translation Equivariance | 平移等变性 | CNN 的属性，对平移鲁棒 |
| Weight Sharing | 权重共享 | 同一核在所有位置使用 |
| Classification Head | 分类头 | 全局池化 + FC 层 |
| `nn.Conv2d` | 2D卷积层 | `(in_ch, out_ch, kernel_size, ...)` |
| `nn.MaxPool2d` | 最大池化层 | `(kernel_size, stride)` |
| `nn.AdaptiveAvgPool2d` | 自适应平均池化 | `(output_size)` |

### 📚 参考资料

1. Roger Grosse CSC321 lectures - https://www.cs.toronto.edu/~rgrosse/courses/csc321_2018/
2. Wikipedia - Convolution - https://en.wikipedia.org/wiki/Convolution
3. PyTorch `nn.Conv2d` 文档 - https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html
4. PyTorch `nn.MaxPool2d` 文档 - https://pytorch.org/docs/stable/generated/torch.nn.MaxPool2d.html

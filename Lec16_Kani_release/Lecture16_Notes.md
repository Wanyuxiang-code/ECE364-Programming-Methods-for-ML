# Lecture 16 - CNN 进阶与循环神经网络 (CNNs and RNNs)

> **ECE364 - Programming Methods for Machine Learning**  
> **讲师**: Nickvash Kani

---

## 📋 本节概要

| 主题 | 核心内容 |
|------|----------|
| **`nn.Sequential` 的使用** | 用 Sequential 容器简化 CNN 模型构建 |
| **全卷积网络 (FCN)** | 编码器-解码器架构、转置卷积、语义分割 |
| **模型泛化技术** | 图像增强、Dropout、Batch Normalization |
| **`model.train()` / `model.eval()`** | 训练与评估模式的切换 |
| **CNN 历史** | LeNet → ImageNet → AlexNet → VGG → ResNet |
| **循环神经网络 (RNN)** | 隐藏状态、时间递推、PyTorch 实现 |
| **RNN 变体** | 双向 RNN、堆叠 RNN、LSTM、GRU |
| **RNN 应用** | 名字分类的完整实战代码 |

---

## 1. `nn.Sequential` 对象

### 🎓 教学目标
学习使用 `nn.Sequential` 容器将多个操作打包为一个模块，从而让复杂 CNN 的定义更加清晰、简洁。

### 1.1 为什么需要 `nn.Sequential`？

在之前的 Lecture 中，我们将每一层都定义为 `nn.Module` 的独立属性：

```python
self.conv1 = nn.Conv2d(...)
self.conv2 = nn.Conv2d(...)
self.relu = nn.ReLU()
self.pool = nn.MaxPool2d(...)
```

当网络变深时，`__init__` 中的属性列表和 `forward` 中的调用链会变得冗长。**`nn.Sequential`** 允许我们将一组按顺序执行的层**捆绑成一个 block**。

### 1.2 示例：6 层 CNN

```python
class ExampleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # Block 1: 2 × Conv + ReLU + MaxPool
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1, stride=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=16, out_channels=16, kernel_size=3, padding=1, stride=1),
            nn.ReLU(),
            nn.MaxPool2d(stride=2, kernel_size=2)
        )
        # Block 2: 通道数 16 → 32
        self.block2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1, stride=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, stride=1),
            nn.ReLU(),
            nn.MaxPool2d(stride=2, kernel_size=2)
        )
        # Block 3: 通道数 32 → 64
        self.block3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, stride=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, stride=1),
            nn.ReLU(),
            nn.MaxPool2d(stride=2, kernel_size=2)
        )
        self.gap = nn.AdaptiveAvgPool2d((1, 1))  # 全局平均池化
        self.fc = nn.Linear(64, 10)              # 假设 10 个类别

    def forward(self, x):
        B = x.size(0)
        x = self.block1(x)           # 整个 block 一步调用
        x = self.block2(x)
        x = self.block3(x)
        x = self.gap(x).view(B, -1)  # 展平为向量
        z = self.fc(x)
        return z
```

### 1.3 特征图形状追踪

假设输入为 $3 \times H \times W$（RGB 图像）：

| 层/Block | 操作 | 输出形状 |
|----------|------|----------|
| Block 1 | 2×Conv(3→16) + MaxPool | $16 \times \frac{H}{2} \times \frac{W}{2}$ |
| Block 2 | 2×Conv(16→32) + MaxPool | $32 \times \frac{H}{4} \times \frac{W}{4}$ |
| Block 3 | 2×Conv(32→64) + MaxPool | $64 \times \frac{H}{8} \times \frac{W}{8}$ |
| GAP | AdaptiveAvgPool2d(1,1) | $64 \times 1 \times 1$ → $64$ |
| FC | Linear(64, 10) | $10$ |

> 💡 **最佳实践**：`nn.Sequential` 不是必须的，但它让代码更模块化、更具可读性。在实际项目中几乎是标准写法。

---

## 2. 全卷积网络 (Fully Convolutional Networks)

### 🎓 教学目标
理解编码器-解码器（autoencoder）架构——现代计算机视觉中用于**像素级预测任务**的核心架构。

### 2.1 超越图像分类

CNN 不仅仅用于图像分类。许多任务需要**输出另一张图像**：

| 任务 | 输入 | 输出 | 特点 |
|------|------|------|------|
| **图像去噪 (Denoising)** | 噪声图像 | 干净图像 | 输出与输入同尺寸 |
| **超分辨率 (Super-Resolution)** | 低分辨率图像 | 高分辨率图像 | 输出比输入更大 |
| **语义分割 (Semantic Segmentation)** | RGB 图像 | 类别标签图 | 每个像素一个类别 |
| **目标检测 (Object Detection)** | RGB 图像 | 边框 + 类别 | 定位 + 分类 |

### 2.2 编码器-解码器架构

```
输入图像 ──→ [编码器: 逐步降低分辨率] ──→ 瓶颈层 ──→ [解码器: 逐步恢复分辨率] ──→ 输出图像
              Conv + Pool ↓                              ↑ Upsample/TransConv
              Conv + Pool ↓                              ↑ Upsample/TransConv
              Conv + Pool ↓                              ↑ Upsample/TransConv
```

- **编码器 (Encoder)**：与普通 CNN 的特征提取部分相同——卷积层 + 池化层逐步降低空间分辨率
- **瓶颈层 (Bottleneck)**：编码器与解码器的交汇处，特征图尺寸最小
- **解码器 (Decoder)**：使用**上采样 (upsampling)** 或 **转置卷积 (transposed convolution)** 逐步恢复空间分辨率
- **最终层**：使用 $1 \times 1$ 卷积将通道数映射为类别数

### 2.3 全卷积网络的特点

全卷积网络 (FCN) 的意思是：网络中**没有全连接层**（甚至可以避免所有池化层）。

> 🧠 **为什么叫"全卷积"？**  全连接层要求输入尺寸固定，而全卷积网络可以接受**任意尺寸的输入**——只需要调整中间特征图的大小。这使得 FCN 非常灵活。

> 💡 **工业实践**：U-Net（2015）是最经典的编码器-解码器架构之一，广泛用于医学图像分割。它在编码器和解码器之间添加了**跳跃连接 (skip connections)** 来保留细节信息。

---

## 3. 提升模型泛化的技术

### 🎓 教学目标
掌握三种直接面向提升**泛化能力**的技术——图像增强、Dropout 和 Batch Normalization。

### 3.1 图像增强 (Image Augmentations)

#### 3.1.1 动机

深度学习模型通过识别训练数据中的**共同模式**来学习。如果数据量不足，模型容易**过拟合**——记住了训练集中的噪声和特例，而非通用特征。

**图像增强**通过对输入数据施加**不改变标签的变换**来人为扩充训练集。

#### 3.1.2 常用图像增强方法

| 方法 | 描述 | 注意事项 |
|------|------|----------|
| **随机翻转 (Random Flip)** | 以概率 $p$ 水平翻转图像 | 文字/数字识别**不能**用翻转 |
| **随机裁剪 (Random Crop)** | 随机截取一个矩形区域 | 裁剪范围需要合理 |
| **模糊 (Blur)** | 用模糊滤波器平滑图像 | 模拟拍照模糊 |
| **颜色调整 (Color Jitter)** | 调整亮度、对比度、色调、饱和度 | 模拟不同光照条件 |
| **仿射变换 (Affine)** | 旋转、平移、剪切 | 通过仿射矩阵表示 |

```python
# PyTorch 中的图像增强示例
import torchvision.transforms as T

train_transform = T.Compose([
    T.RandomHorizontalFlip(p=0.5),        # 50%概率水平翻转
    T.RandomCrop(28, padding=4),           # 随机裁剪（四周补4像素后再裁回28）
    T.ColorJitter(brightness=0.2, contrast=0.2),  # 颜色微调
    T.ToTensor(),
])

# 增强只在训练时使用！测试时不增强。
test_transform = T.Compose([
    T.ToTensor(),
])
```

> ⚠️ **关键点**：图像增强**只在训练时应用**，测试/验证时不使用——我们评估的是模型在真实数据上的表现。

### 3.2 Dropout

#### 3.2.1 什么是 Dropout？

对于概率 $p \in (0, 1)$，Dropout 层会**随机将输入特征图中的每个元素以概率 $p$ 设为零**。

$$
\text{Dropout}(x_i) = \begin{cases} 0 & \text{以概率 } p \\ \frac{x_i}{1-p} & \text{以概率 } 1-p \end{cases}
$$

> 🧠 **除以 $(1-p)$ 的原因**：在测试时不使用 Dropout，所有神经元都活跃。为了保持期望值一致，训练时需要将幸存的激活值放大 $\frac{1}{1-p}$ 倍。

#### 3.2.2 直觉理解

- **问题**：深度学习模型过度参数化 → 容易记住训练数据中的特定模式
- **解决**：Dropout 强迫模型**不能依赖任何单一特征**来做判断
- **类比**：相当于每次训练都用一个**不同的子网络**——最终效果类似于**模型集成 (ensemble)**

```python
self.dropout = nn.Dropout(p=0.5)  # 50% 的神经元被随机关闭
```

### 3.3 Batch Normalization

#### 3.3.1 问题背景

深度网络中，经过非线性激活后的值**没有任何"好"的分布保证**。例如 ReLU 只输出非负值，且可以是任意大的正数。这种不稳定的分布会导致训练困难。

#### 3.3.2 公式定义

对于一个 batch 中的激活值 $Z \in \mathbb{R}^{N \times C \times H \times W}$，Batch Normalization 对**每个通道 $c$** 独立计算均值 $\mu_c$ 和标准差 $\sigma_c$：

$$
\boxed{\text{BatchNorm}(Z_c) = \frac{Z_c - \mu_c}{\sigma_c} \cdot \gamma_c + \beta_c}
$$

其中：
- $\mu_c = \frac{1}{N \cdot H \cdot W}\sum_{n,h,w} Z_{n,c,h,w}$ — 通道 $c$ 在整个 batch 中的均值
- $\sigma_c$ — 通道 $c$ 的标准差
- $\gamma_c, \beta_c$ — **可学习参数**，允许网络在需要时偏离标准正态分布

#### 3.3.3 训练 vs 测试

| 阶段 | 均值/标准差来源 | 说明 |
|------|---------------|------|
| **训练** | 当前 mini-batch 的统计量 | 同时维护**运行均值/标准差** |
| **测试** | 训练阶段积累的运行统计量 | 避免单个 batch 的随机波动 |

```python
# BatchNorm 层会自动跟踪运行统计量
self.bn = nn.BatchNorm2d(num_features=64)  # 64 个通道 → 128 个可学习参数
```

> 💡 **参数量**：BatchNorm 层有 $2C$ 个可学习参数（每个通道的 $\gamma_c$ 和 $\beta_c$）。

### 3.4 `.train()` 和 `.eval()` 方法

由于 **Dropout** 和 **BatchNorm** 在训练和推理时有不同的行为，PyTorch 提供了统一的模式切换接口：

```python
# 训练时（启用 Dropout、使用 batch 统计量）
model.train()
for batch in train_loader:
    output = model(batch)
    loss.backward()
    optimizer.step()

# 评估时（关闭 Dropout、使用全局运行统计量）
model.eval()
with torch.no_grad():
    output = model(test_batch)
```

> ⚠️ **常见错误**：忘记在评估时调用 `model.eval()`，导致 Dropout 仍然随机置零、BatchNorm 使用 batch 统计量 → 评估结果不稳定且偏低。

---

## 4. 卷积神经网络发展史

### 🎓 教学目标
了解 CNN 的历史演进——从 LeNet 到 ResNet，每个里程碑都解决了什么问题、引入了什么创新。

### 4.1 LeNet-5 (1998)

- **开发者**：Yann LeCun 等人，Bell 实验室
- **任务**：MNIST 手写数字识别
- **应用**：支票和邮政编码的自动处理
- **地位**：第一个有重大实际成功的 CNN

### 4.2 ImageNet 数据集 (2009-)

- **开发者**：Fei-Fei Li 等人
- **规模**：ImageNet1K 版本包含 **1,000 个类别**、**1,281,167 张图像**
- **影响**：ImageNet Large Scale Visual Recognition Challenge (ILSVRC) 催化了整个深度学习革命

### 4.3 AlexNet (2012) ⭐

| 属性 | 详情 |
|------|------|
| **开发者** | Alex Krizhevsky, Ilya Sutskever (OpenAI联合创始人), Geoffrey Hinton (诺贝尔奖) |
| **成就** | 首个赢得 ILSVRC 的 CNN，top-5 错误率 15.3%（比第二名低 10.8%） |
| **关键创新** | 更深更大的网络（8层）、ReLU 激活函数、GPU 训练 |
| **历史意义** | 标志着深度学习取代传统 SVM 成为计算机视觉的主流方法 |

> 🧠 **为什么 AlexNet 是转折点？** 在 2012 年之前，尽管 LeNet 早在 1998 年就成功了，但计算能力和硬件限制使得 CNN 一直未被广泛采用。AlexNet 证明了 GPU + 大数据 + 深模型的威力。

### 4.4 VGG (2014)

**核心洞察**：**用更小的卷积核构建更深的网络**

VGG-16/VGG-19 只使用 $3 \times 3$ 卷积核，而非之前常用的 $5 \times 5$ 或 $7 \times 7$。

#### 感受野等价性

三个 $3 \times 3$ 卷积核堆叠 = 一个 $7 \times 7$ 卷积核的感受野，但参数量更少：

$$
\begin{align}
\text{单个 } 7 \times 7 \text{ 层} &= 7 \times 7 \times C \times C = 49C^2 \text{ 参数}\\
\text{三个 } 3 \times 3 \text{ 层} &= 3 \times (3 \times 3 \times C \times C) = 27C^2 \text{ 参数}
\end{align}
$$

> 💡 **直觉**：小卷积核 + 深网络 = 大感受野 + 少参数 + 更多的非线性（每层之间有激活函数）。

### 4.5 ResNet (2015) ⭐

#### 4.5.1 深度悖论

一个反直觉的现象：模型越深，性能反而**变差**了！而理论上 $N+L$ 层的模型至少应该和 $N$ 层一样好（多余的 $L$ 层可以学习恒等映射）。

#### 4.5.2 残差块 (Residual Block)

**问题**：深层网络难以学习恒等映射 $\mathcal{F}(x) = x$

**解决**：改为学习**残差** $\mathcal{F}(x) = 0$，然后通过**跳跃连接**恢复：

$$
\boxed{\mathcal{H}(x) = \mathcal{F}(x) + x}
$$

```
输入 x ──→ [Conv → ReLU → Conv] ──→ ╋ ──→ ReLU ──→ 输出
   │                                  ↑
   └── 跳跃连接 (skip connection) ─────┘
```

- 如果额外的层不需要，$\mathcal{F}(x)$ 只需学习到 $0$ 即可 → 比学习恒等映射容易得多
- 跳跃连接也帮助**梯度流**通过整个深层网络，缓解梯度消失问题

#### 4.5.3 ResNet 的影响

- 成功训练了 34、50、101 甚至 152 层的网络
- **残差连接**成为现代深度学习的基石，几乎所有大型模型（Transformer、大语言模型等）都使用

---

## 5. 循环神经网络 (Recurrent Neural Networks)

### 🎓 教学目标
理解 RNN 的核心思想——为什么需要"记忆"，以及如何通过隐藏状态实现时间依赖性。

### 5.1 为什么需要 RNN？

之前的 MLP 和 CNN 都是**前馈网络 (feed-forward)**：
- 输入 → 前向传播 → 输出
- **没有记忆**：处理第 $t$ 个输入时，不知道前面发生了什么

但很多数据是**序列型**的：
- 自然语言（词序很重要）
- 时间序列（股价、天气）
- 音频信号
- 视频帧序列

> 🧠 **核心需求**：我们需要一种能**记住之前处理过什么**的神经网络架构。

### 5.2 RNN 的数学定义

设序列数据 $x = \{x_0, x_1, \ldots, x_{T-1}\}$，其中 $x_t \in \mathbb{R}^d$。

RNN 在每个时间步 $t$ 接收两个输入：
1. 当前输入 $x_t$
2. 前一时间步的**隐藏状态** $h_{t-1} \in \mathbb{R}^H$

$$
\boxed{h_t = f(x_t, h_{t-1})}
$$

展开后就像一条时间链：

```
x_0 ──→ [f] ──→ h_0
          ↓
x_1 ──→ [f] ──→ h_1
          ↓
x_2 ──→ [f] ──→ h_2
          ↓
         ...
x_{T-1} → [f] ──→ h_{T-1} ──→ 输出
```

> 💡 **关键特征**：**同一个函数 $f$（同一组权重）在所有时间步重复使用**——这类似于 CNN 的权重共享思想。

### 5.3 简单 RNN 的具体实现

最简单的 RNN 如下：将当前时间步的输入 $x_t$ 和上一步的隐藏状态 $h_{t-1}$ 拼接，然后通过两个线性层分别计算新的隐藏状态和输出。

$$
\text{combined} = [x_t \| h_{t-1}] \in \mathbb{R}^{d+H}
$$

$$
\begin{align}
h_t &= L_h(\text{combined}) = W_h \cdot \text{combined} + b_h \\
o_t &= \text{softmax}(L_o(\text{combined}))
\end{align}
$$

---

## 6. RNN 实战：名字国籍分类

### 🎓 教学目标
通过一个完整的端到端项目——将名字（字符序列）分类为 19 种国籍——掌握 RNN 的实践流程。

### 6.1 问题设定

- **输入**：一个名字（如 "John", "Sakagami", "Babinov"）
- **输出**：国籍类别（Arabic, German, Irish, Japanese, Russian 等 19 类）
- **序列处理**：每次输入**一个字符**

### 6.2 One-Hot 编码

将每个字符表示为一个 one-hot 向量：

| 字符 | One-Hot 向量 |
|------|-------------|
| "a" | [1, 0, 0, 0, 0, ...] |
| "b" | [0, 1, 0, 0, 0, ...] |
| "c" | [0, 0, 1, 0, 0, ...] |

字母表包括大小写字母和标点，共 $N = 57$ 个字符。因此每个字符对应一个 57 维的 one-hot 向量。

一个名字 "Jones" 转化为形状为 $(5, 1, 57)$ 的张量——5 个时间步，batch size 为 1，每步 57 维。

```python
ALL_LETTERS = string.ascii_letters + " .,;'"  # 共 57 个字符

def line_to_tensor(line):
    tensor = torch.zeros(len(line), 1, N_LETTERS)  # (seq_len, batch, features)
    for i, letter in enumerate(line):
        tensor[i][0][letter_to_index(letter)] = 1
    return tensor
```

### 6.3 模型定义

```python
class RNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(RNN, self).__init__()
        self.hidden_size = hidden_size
        # 将输入和隐藏状态拼接后映射到新的隐藏状态
        self.Lh = nn.Linear(input_size + hidden_size, hidden_size)
        # 将拼接向量映射到输出
        self.Lo = nn.Linear(input_size + hidden_size, output_size)
        self.softmax = nn.LogSoftmax(dim=1)

    def forward(self, input_tensor, hidden_tensor):
        combined = torch.cat((input_tensor, hidden_tensor), 1)  # 拼接
        hidden = self.Lh(combined)    # 新的隐藏状态
        output = self.Lo(combined)    # 输出 logits
        output = self.softmax(output) # 输出概率（log 空间）
        return output, hidden

    def init_hidden(self):
        return torch.zeros(1, self.hidden_size)  # 初始隐藏状态为全零
```

> 🧠 **注意**：这是从零构建的 RNN，而非使用 `nn.RNN`。目的是帮你理解 RNN 的内部机制。

### 6.4 训练循环

```python
def train(line_tensor, category_tensor):
    hidden = rnn.init_hidden()

    # 逐字符处理整个名字
    for i in range(line_tensor.size()[0]):
        output, hidden = rnn(line_tensor[i], hidden)
        # hidden 在每步更新，携带了之前所有字符的"记忆"

    # 只用最后一步的输出来计算损失
    loss = criterion(output, category_tensor)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return output, loss.item()
```

> 💡 **关键理解**：
> - 每个字符 $x_t$ 被依次输入 RNN
> - 隐藏状态 $h_t$ 在每步更新，**积累了从 $x_0$ 到 $x_t$ 的所有信息**
> - 最终用 $h_{T-1}$（最后一个隐藏状态）进行分类

---

## 7. RNN 变体

### 🎓 教学目标
了解 RNN 的各种改进架构——如何解决不同的问题、如何在 PyTorch 中快速实现。

### 7.1 PyTorch 内置 RNN

PyTorch 提供了 `nn.RNN` 模块：

```python
class RNN(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super().__init__()
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        # batch_first=True → 输入形状为 (batch, seq_len, input_size)
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(device)
        out, _ = self.rnn(x, h0)   # out 包含所有时间步的隐藏状态
        out = out[:, -1, :]         # 取最后一个时间步
        out = self.fc(out)          # 全连接层分类
        return out
```

### 7.2 双向 RNN (Bidirectional RNN)

#### 7.2.1 问题

单向 RNN 只能利用当前及之前的上下文，无法看到**未来的信息**。

**例子**：
- "An **apple** is something I eat everyday." → 水果
- "**Apple** is something that simply can not be reproduced by other tech companies." → 公司

仅从左往右看，"apple" 在两句中的表示几乎一样——但后面的上下文完全不同！

#### 7.2.2 解决方案

双向 RNN 同时运行**正向**和**反向**两个 RNN：

```
正向: x_0 → x_1 → x_2 → x_3  →  h_forward
反向: x_0 ← x_1 ← x_2 ← x_3  ←  h_backward
```

每个时间步的输出结合了两个方向的隐藏状态。

```python
# PyTorch 实现——只需一个参数
nn.RNN(input_size, hidden_size, bidirectional=True)
```

### 7.3 堆叠 RNN (Stacked RNN)

将多层 RNN **垂直堆叠**——第 $l$ 层的输出作为第 $l+1$ 层的输入：

```
         x_0    x_1    x_2    x_3
          ↓      ↓      ↓      ↓
Layer 1: [RNN]→[RNN]→[RNN]→[RNN]  ← 学习细粒度特征（如词性）
          ↓      ↓      ↓      ↓
Layer 2: [RNN]→[RNN]→[RNN]→[RNN]  ← 学习抽象特征（如时态、语态）
          ↓      ↓      ↓      ↓
         o_0    o_1    o_2    o_3
```

> 🧠 **研究发现**：在两层堆叠 LSTM 中，第一层倾向于学习**词性标注**等细粒度特征，第二层学习**时态、语态**等更抽象的句子特征。

```python
nn.RNN(input_size, hidden_size, num_layers=2)  # 2 层堆叠
```

### 7.4 长短期记忆网络 (LSTM) ⭐

#### 7.4.1 动机

简单 RNN 面临**梯度消失/爆炸**问题——当序列很长时，早期时间步的信息在反向传播中逐渐消失。LSTM 通过引入**门控机制**来解决这个问题。

#### 7.4.2 LSTM 的组成部分

LSTM 在每个时间步维护两个状态：
- **隐藏状态 (hidden state)** $h_t$ — 类似于普通 RNN
- **细胞状态 (cell state)** $c_t$ — 充当**长期记忆的信息高速公路**

以及四个门控：

$$
\begin{align}
i_t &= \sigma(W_{ii}x_t + W_{hi}h_{t-1}) \in [0,1] \quad &\text{输入门 (Input Gate)}\\
f_t &= \sigma(W_{if}x_t + W_{hf}h_{t-1}) \in [0,1] \quad &\text{遗忘门 (Forget Gate)}\\
g_t &= \tanh(W_{ig}x_t + W_{hg}h_{t-1}) \in [-1,1] \quad &\text{细胞门 (Cell Gate)}\\
o_t &= \sigma(W_{io}x_t + W_{ho}h_{t-1}) \in [0,1] \quad &\text{输出门 (Output Gate)}
\end{align}
$$

#### 7.4.3 状态更新

$$
\boxed{c_t = f_t \odot c_{t-1} + i_t \odot g_t}
$$

$$
\boxed{h_t = o_t \odot \tanh(c_t)}
$$

其中 $\odot$ 表示逐元素乘积 (Hadamard product)。

#### 7.4.4 直觉理解

| 门 | 输出范围 | 作用 |
|---|---------|------|
| **遗忘门 $f_t$** | $[0,1]$ | 决定**丢弃**多少旧的细胞状态（0=完全遗忘，1=完全保留） |
| **输入门 $i_t$** | $[0,1]$ | 决定**写入**多少新信息到细胞状态 |
| **细胞门 $g_t$** | $[-1,1]$ | 生成**候选新信息**（可增可减） |
| **输出门 $o_t$** | $[0,1]$ | 决定从细胞状态中**读取**多少到隐藏状态 |

```
                   f_t × c_{t-1}    +    i_t × g_t
                   ↑                     ↑
        保留多少旧信息            写入多少新信息
                   ↓
                 c_t  (更新后的细胞状态)
                   ↓
               o_t × tanh(c_t)
                   ↓
                 h_t  (输出的隐藏状态)
```

#### 7.4.5 PyTorch 实现

```python
class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super().__init__()
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # LSTM 需要初始化 h0 和 c0
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(device)
        out, _ = self.lstm(x, (h0, c0))   # 注意传入 (h0, c0) 元组
        out = out[:, -1, :]                # 最后一个时间步
        out = self.fc(out)
        return out
```

> 💡 **与 RNN 的关键区别**：LSTM 的 `forward` 需要传入 **两个** 初始状态 $(h_0, c_0)$，而普通 RNN 只需 $h_0$。

### 7.5 门控循环单元 (GRU)

GRU 是 LSTM 的**简化版本**：

| 对比 | LSTM | GRU |
|------|------|-----|
| 状态数量 | 2个（$h_t$ 和 $c_t$） | 1个（$h_t$） |
| 门数量 | 4个 | 2个（重置门 + 更新门） |
| 参数量 | 更多 | 更少 |
| 性能 | 通常相当 | 通常相当，略快 |

- **重置门 (Reset Gate)**：决定忘记多少之前的隐藏状态
- **更新门 (Update Gate)**：决定将多少候选激活向量融入新的隐藏状态

```python
class GRU(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super().__init__()
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(device)
        out, _ = self.gru(x, h0)    # GRU 只需 h0
        out = out[:, -1, :]
        out = self.fc(out)
        return out
```

---

## 8. RNN 的广泛应用

### 🎓 教学目标
认识到 RNN 框架的灵活性——几乎所有问题都可以重新表述为某种 RNN 架构。

### 8.1 五种输入-输出模式

| 模式 | 应用例子 | 描述 |
|------|---------|------|
| **One-to-One** | 图像分类 | 单输入 → 单输出 |
| **One-to-Many** | 图像字幕生成 | 单输入 → 序列输出 |
| **Many-to-One** | 情感分类 | 序列输入 → 单输出 |
| **Many-to-Many (异步)** | 机器翻译 | 读完整个输入序列后再生成输出序列 |
| **Many-to-Many (同步)** | 词性标注 | 每个输入时间步都产生一个输出 |

---

## 9. 总结

### ✅ 核心知识点

```mermaid
graph TD
    A["CNN 进阶"] --> B["nn.Sequential<br>模块化构建"]
    A --> C["全卷积网络 FCN<br>编码器-解码器"]
    A --> D["泛化技术"]
    D --> D1["图像增强<br>扩充训练集"]
    D --> D2["Dropout<br>防止过拟合"]
    D --> D3["BatchNorm<br>稳定训练"]
    A --> E["CNN 历史<br>LeNet→AlexNet→VGG→ResNet"]

    F["RNN"] --> G["隐藏状态<br>序列记忆"]
    F --> H["变体"]
    H --> H1["Bidirectional<br>双向"]
    H --> H2["Stacked<br>堆叠"]
    H --> H3["LSTM<br>门控长短期记忆"]
    H --> H4["GRU<br>简化版 LSTM"]
```

### 📝 关键公式

| 公式 | 用途 |
|------|------|
| $\text{BatchNorm}(Z_c) = \frac{Z_c - \mu_c}{\sigma_c} \gamma_c + \beta_c$ | 批归一化 |
| $\mathcal{H}(x) = \mathcal{F}(x) + x$ | ResNet 残差块 |
| $h_t = f(x_t, h_{t-1})$ | RNN 基本递推 |
| $c_t = f_t \odot c_{t-1} + i_t \odot g_t$ | LSTM 细胞状态更新 |
| $h_t = o_t \odot \tanh(c_t)$ | LSTM 隐藏状态更新 |

### 📘 RNN 变体对比

| 属性 | Vanilla RNN | LSTM | GRU |
|------|------------|------|-----|
| 状态 | $h_t$ | $h_t, c_t$ | $h_t$ |
| 门 | 无 | 4个 | 2个 |
| 长距离依赖 | ❌ 弱 | ✅ 强 | ✅ 强 |
| 参数量 | 最少 | 最多 | 中等 |
| PyTorch | `nn.RNN` | `nn.LSTM` | `nn.GRU` |

### 📖 关键术语速查表

| 英文 | 中文 | 要点 |
|------|------|------|
| `nn.Sequential` | 顺序容器 | 将多层打包为一个 block |
| Fully Convolutional Network (FCN) | 全卷积网络 | 没有全连接层，输出图像 |
| Encoder-Decoder / Autoencoder | 编码器-解码器 | 先压缩再恢复分辨率 |
| Transposed Convolution | 转置卷积 | 上采样操作 |
| Image Augmentation | 图像增强 | 不改变标签的数据变换 |
| Dropout | 随机丢弃 | 训练时随机置零特征 |
| Batch Normalization | 批归一化 | 标准化激活值分布 |
| `.train()` / `.eval()` | 训练/评估模式 | 切换 Dropout 和 BN 行为 |
| Residual Block | 残差块 | 跳跃连接 $\mathcal{H}(x)=\mathcal{F}(x)+x$ |
| Skip Connection | 跳跃连接 | 将输入直接加到输出 |
| Recurrent Neural Network (RNN) | 循环神经网络 | 带有时间递推的网络 |
| Hidden State | 隐藏状态 | RNN 的内部记忆 |
| Cell State | 细胞状态 | LSTM 的长期记忆 |
| Gate | 门 | 控制信息流的 sigmoid 机制 |
| One-Hot Encoding | 独热编码 | 用 0/1 向量表示离散类别 |
| Long Short-Term Memory (LSTM) | 长短期记忆 | 门控 RNN，解决梯度消失 |
| Gated Recurrent Unit (GRU) | 门控循环单元 | LSTM 的简化版 |

### 📚 参考资料

1. Patrick Loeber's tutorials on RNNs - https://www.youtube.com/watch?=WEV61GmmPrk
2. Roger Grosse CSC321 lectures - https://www.cs.toronto.edu/~rgrosse/courses/csc321_2018/
3. Andrej Karpathy, "The Unreasonable Effectiveness of RNNs" - https://karpathy.github.io/2015/05/21/rnn-effectiveness/
4. PyTorch Tutorials "NLP From Scratch" - https://pytorch.org/tutorials/intermediate/char_rnn_classification_tutorial.html
5. Colah's blog "Understanding LSTMs" - https://colah.github.io/posts/2015-08-Understanding-LSTMs/
6. Chung et al. "Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling" - https://arxiv.org/abs/1412.3555

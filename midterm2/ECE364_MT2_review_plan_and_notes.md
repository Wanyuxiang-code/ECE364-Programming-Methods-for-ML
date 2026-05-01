# ECE364 Midterm 2 复习规划与综合笔记

> 覆盖依据：`midterm2/ECE364_MT2_skillset.pdf` 明确写明 Midterm 2 覆盖 Lecture 14 through 23，并且 homework assignments 中证明过的结果也可能被考。
>
> 本笔记融合来源：Lecture 14-23 notes、`ECE364_MT2_sample_sols.pdf`、`ECE364_MT2_sol_sp25_final.pdf`、`ECE364_MT2_cheatsheet.pdf`、`Workbook_hw10_q1/q2/q3.ipynb`。

---

# 0. 考试画像与复习优先级

## 0.1 考试基本信息

从 sample 与 SP25 真题解答看，考试形式非常稳定：

- 时间：75 分钟。
- 允许：cheatsheet 和试卷背面 scratch paper。
- 不允许：除 cheatsheet 外的资源。
- 作答要求：答案写在指定区域内，概念题需要简洁解释。
- 风格：不只考记忆，重点是能否把公式、代码、形状、概念陷阱落到具体问题。

## 0.2 官方 skillset 覆盖范围

Lecture 14-23，对应主题如下：

| 范围 | 主题 | 必须掌握到什么程度 |
|---|---|---|
| Lec14 | Deep linear nets / MLP / ReLU | 解释多层线性为何等价于单层线性；能手写一个小 ReLU 网络表示线性/分段线性函数 |
| Lec15 | CNN | 卷积层、stride、padding、pooling、参数量、输出尺寸、多通道/分组卷积 |
| Lec16 | CNN advanced / RNN / LSTM / GRU / optimization tricks | Dropout、BatchNorm、`.train()`/`.eval()`；RNN hidden state；LSTM/GRU 门控与梯度消失 |
| Lec17 | PCA | 主成分、协方差、特征值/特征向量、投影、重构、方差解释 |
| Lec18 | K-means / GMM | K-means 算法与损失；GMM 概率模型、EM、responsibility；二者区别 |
| Lec19 | GAN | Generator/Discriminator；saturating 与 non-saturating loss；mode collapse；训练不稳定 |
| Lec20 | Image tasks | Semantic segmentation、object detection、SSD/default boxes、IoU、NMS、precision/recall/AP/mAP |
| Lec21-22 | Transformer / Attention | tokenization、embedding、positional encoding、scaled dot-product attention、multi-head attention、mask、cross-attention |
| Lec23 | Beam search / BERT / GPT | greedy vs beam search；special tokens；BERT encoder-only + MLM/NSP；GPT decoder-only + causal mask |

## 0.3 从样卷/真题反推的题型

| 题型 | 分值倾向 | 样卷/真题出现方式 | 复习重点 |
|---|---:|---|---|
| True/False | 30 | 15 个判断，每题跨一个概念陷阱 | 快速识别关键词：“always/guaranteed/only/interchangeably” 通常危险 |
| 训练曲线诊断 | 10 | underfitting / overfitting / learning rate / no issue | 看 train/val loss 的相对关系、震荡、平台值 |
| 手写小网络 | 10 | 用 2 个 ReLU hidden units 表示 `x` 或 `mx+b` | 记住 `a = ReLU(a) - ReLU(-a)` |
| CNN / Linear 输出尺寸和参数量 | 10-15 | `nn.Sequential` 逐层 shape；参数量含 bias | Conv/Pool 输出公式、Linear 参数量、Flatten 后维度 |
| 手算 pooling / depthwise conv | 10 | MaxPool2d(3,stride=2)；groups=2 depthwise conv | 窗口滑动、每组通道独立卷积 |
| K-means/GMM | 10-15 | 视觉聚类判断、参数量、E-step responsibility、目标函数 | K-means 线性 Voronoi 边界；GMM 椭圆/概率；二者都不擅长单组件同心环 |
| Attention 代码填空 | 15 | simple attention 或 multi-head attention | shape 变换、`Q @ K.T`、scale、softmax dim、`transpose/reshape` |

## 0.4 高优先级排序

按“样卷出现频率 + 易丢分程度”排序：

1. CNN shape / parameters / pooling / depthwise convolution。
2. Attention 与 multi-head attention 代码实现。
3. K-means/GMM 的 objective、responsibility、视觉边界。
4. True/False 概念陷阱：PCA、CNN filters、LSTM、BERT/GPT、SSD、GAN。
5. ReLU 小网络构造。
6. 训练曲线诊断。
7. Object detection 指标与 SSD/default boxes。
8. RNN/LSTM/GRU 公式和直觉。

---

# 1. 复习规划

你的初步计划是“先过涉及 lecture 的相关知识，再结合复习规划和笔记综合梳理”。建议按下面节奏执行，不要从 Lec14 到 Lec23 线性读完后才做题；每一组 lecture 后都立刻做对应题型。

## 1.1 第一轮：按主题过 lecture，不追求背诵

目标：建立知识地图，知道每个概念会怎么考。

### Session A：神经网络基础与 CNN 机械题

时间：2-2.5 小时。

顺序：

1. Lec14：多层线性、ReLU、MLP。
2. Lec15：CNN、卷积输出尺寸、参数量、pooling。
3. Lec16 前半：Dropout、BatchNorm、Sequential、train/eval。

完成标准：

- 能不用笔记解释“为什么多个线性层中间没有激活函数时等价于一个线性层”。
- 能手写 `ReLU(x) - ReLU(-x) = x`。
- 能给定 `Conv2d(in,out,kernel,stride,padding,bias)` 算输出 shape 和参数量。
- 能给定 MaxPool/AvgPool 手算输出。
- 能说明 Dropout 和 BatchNorm 在 train/eval 的差别。

### Session B：序列模型、PCA、聚类、GAN

时间：2.5-3 小时。

顺序：

1. Lec16 后半：RNN、LSTM、GRU。
2. Lec17：PCA。
3. Lec18：K-means 与 GMM。
4. Lec19：GAN。

完成标准：

- 能区分 vanilla RNN / LSTM / GRU 的状态和门。
- 能写出 PCA 五步：center -> covariance -> eigendecomposition -> choose top eigenvectors -> project/reconstruct。
- 能写出 K-means loss 与 GMM responsibility。
- 能解释 mode collapse、saturating loss 为什么梯度弱、non-saturating loss 为什么更常用。

### Session C：图像任务与 Transformer

时间：3-3.5 小时。

顺序：

1. Lec20：semantic segmentation、object detection、SSD、IoU/NMS/AP/mAP。
2. Lec21-22：attention、MHA、positional encoding、mask、cross-attention。
3. Lec23：beam search、special tokens、BERT/GPT/T5。
4. HW10 q1/q2/q3：IoU/segmentation、attention implementation、GAN loss。

完成标准：

- 能解释 SSD default boxes 不只在最后一层 feature map，也不是所有 scale 一样。
- 能写 simple attention 和 MHA 的 PyTorch shape 流程。
- 能说明 sinusoidal positional encoding 与 learned positional embedding 的区别。
- 能判断 BERT/GPT 的方向性、预训练任务、适用场景。

## 1.2 第二轮：按题型训练

目标：把知识变成考试动作。

建议顺序：

1. 15-20 分钟：做 True/False 陷阱清单，要求每题能改正错误表述。
2. 30 分钟：CNN shape/param/pooling/depthwise conv 手算 6-8 题。
3. 30 分钟：手写 attention/MHA 代码 2 遍，不看答案。
4. 25 分钟：K-means/GMM 视觉题 + formula 题。
5. 15 分钟：ReLU 小网络构造题。
6. 15 分钟：训练曲线诊断题。

## 1.3 第三轮：75 分钟模拟

用 sample + SP25 题型做一次限时模拟：

| 时间段 | 任务 |
|---:|---|
| 0-15 min | True/False，不纠结超过 60 秒的题，做标记 |
| 15-23 min | 训练曲线诊断 + 简短 remedy |
| 23-33 min | ReLU 小网络 |
| 33-45 min | K-means/GMM |
| 45-60 min | Attention code |
| 60-72 min | CNN/Linear/pooling/conv 手算 |
| 72-75 min | 回头检查符号、shape、softmax dim、bias 是否漏算 |

## 1.4 Cheatsheet 建议布局

cheatsheet 不要塞长句，要塞“考试动作模板”：

1. CNN shape / params / pooling / depthwise conv。
2. Attention/MHA code skeleton。
3. PCA/K-means/GMM/GAN 公式。
4. Object detection 指标与 SSD default boxes。
5. True/False traps。
6. Training curve diagnosis table。
7. ReLU identity trick。

---

# 2. Lecture 14：Deep Linear Nets、MLP、ReLU

## 2.1 多层线性层为什么不够

若没有非线性激活：

```text
f(x) = W_2(W_1 x + b_1) + b_2
     = (W_2 W_1)x + (W_2 b_1 + b_2)
```

所以多层线性层仍是一个线性层。更深并不会让决策边界从线性变成非线性。

考试陷阱：

- “Multiple linear layers back to back without activation are mathematically no different than one linear layer.” True。
- “Deep linear nets can model arbitrary nonlinear boundaries because they are deep.” False。

## 2.2 激活函数的作用

激活函数的核心目的：引入 nonlinearity。

常见函数：

| 函数 | 公式/范围 | 重点 |
|---|---|---|
| ReLU | `max(0,x)` | 常用；正半轴梯度 1，负半轴梯度 0；不是 everywhere derivative 1 |
| Sigmoid | `(0,1)` | 可解释为概率；饱和区梯度小，深层容易 vanishing gradient |
| Tanh | `(-1,1)` | 零中心；仍可能饱和 |
| Leaky ReLU | `max(ax,x)` | 减轻 dead ReLU |

样卷陷阱：

- “A goal of activation function is to introduce nonlinearity.” True。
- “The derivative of ReLU is always 1.” False。
- “Sigmoid and tanh can be used interchangeably because both are S-shaped.” False。范围、零中心性、梯度行为不同。

## 2.3 ReLU 小网络构造模板

关键恒等式：

```text
x = ReLU(x) - ReLU(-x)
```

因此对 `f(x) = w_1^T sigma(w_0 x)`，令：

```text
w_0 = [1, -1]^T
w_1 = [1, -1]^T
```

则：

```text
f(x) = ReLU(x) - ReLU(-x) = x
```

对 SP25 的更一般形式 `f(x)=mx+b`，令：

```text
w_0 = [m, -m]^T
b_0 = [b, -b]^T
w_1 = [1, -1]^T
```

因为：

```text
ReLU(mx+b) - ReLU(-(mx+b)) = mx+b
```

考试答题结构：

1. 先给出 `w_0, b_0, w_1`。
2. 展开成 `[a, -a]`，其中 `a=x` 或 `a=mx+b`。
3. 分三种情况：`a>0`、`a=0`、`a<0`，证明输出都是 `a`。

## 2.4 Linear 层 shape 与参数量

`nn.Linear(in_features, out_features, bias=True)`：

```text
输入 shape:  (B, in_features)
输出 shape:  (B, out_features)
参数量:      in_features * out_features + out_features
```

SP25 例题：

```python
nn.Linear(8, 16, bias=True)
nn.ReLU()
nn.Linear(16, 4, bias=True)
```

shape：

```text
(1,8) -> (1,16) -> (1,16) -> (1,4)
```

参数：

```text
8*16 + 16 = 144
16*4 + 4 = 68
Total = 212
```

---

# 3. Lecture 15：CNN、Convolution、Pooling

## 3.1 CNN 为什么比 MLP 适合图像

MLP 的问题：

- 展平图像，丢失二维空间结构。
- 参数量随输入尺寸急剧增加。
- 对局部平移很敏感。
- 对像素顺序没有结构性约束。

CNN 的优势：

- local connectivity：每个输出只看局部区域。
- weight sharing：同一个 kernel 在所有空间位置复用。
- translation equivariance：输入平移会导致特征图相应平移。
- 参数量与输入高宽无关，只与 `C_in, C_out, kernel_size` 有关。

重要陷阱：

- “Different filters in a convolutional layer share weights to reduce parameters.” False。正确说法是：同一个 filter 在不同空间位置共享权重；不同 filters 通常有不同权重。
- “A convolutional layer applies different kernels to different regions of the input.” False。正确说法是：同一个 kernel 滑过不同 regions；不同 output channels 对应不同 kernels。

## 3.2 Conv2d 输出尺寸

对输入 `(N, C_in, H_in, W_in)`，`Conv2d(C_in, C_out, kernel_size=K, stride=s, padding=p)` 输出：

```text
(N, C_out, H_out, W_out)
```

其中：

```text
H_out = floor((H_in + 2p - K_h) / s + 1)
W_out = floor((W_in + 2p - K_w) / s + 1)
```

若 `kernel=3, stride=1, padding=1`，则高宽不变。

若 `MaxPool2d(2,2)`，通常高宽减半。

## 3.3 Conv2d 参数量

普通卷积：

```text
参数量 = C_out * C_in * K_h * K_w + C_out     # bias=True
参数量 = C_out * C_in * K_h * K_w             # bias=False
```

注意：参数量不乘 `H_out * W_out`，因为 kernel 在空间位置共享。

样卷 CNN：

```python
model = nn.Sequential(
    nn.Conv2d(1, 4, 3, padding=1),
    nn.MaxPool2d(2,2),
    nn.Conv2d(4, 8, 3, padding=1),
    nn.MaxPool2d(2,2),
    nn.Flatten(),
    nn.Linear(8*7*7, 10)
)
```

输入 `(1,1,28,28)`：

```text
Conv1:   (1,4,28,28)
Pool1:   (1,4,14,14)
Conv2:   (1,8,14,14)
Pool2:   (1,8,7,7)
Flatten: (1,392)
Linear:  (1,10)
```

参数：

```text
Conv1: 4*1*3*3 + 4 = 40
Conv2: 8*4*3*3 + 8 = 296
Linear: 392*10 + 10 = 3930
Total = 4266
```

## 3.4 Pooling 手算

MaxPool2d 的考试动作：

1. 确定 kernel window。
2. 按 stride 滑动。
3. 每个窗口取最大值。

SP25 例题：

```text
X =
0 1 2 3 4
4 3 2 1 0
1 2 3 4 5
5 4 3 2 1
0 1 0 1 0

MaxPool2d(3, stride=2)
```

输出：

```text
4 5
5 5
```

## 3.5 Depthwise / grouped convolution

`groups=2` 且 `in_channels=2, out_channels=2` 时，每个 output channel 只连接对应的一组 input channel。也就是两个输入通道各自独立卷积，不跨通道相加。

样卷例题：

```text
X1 = [[1,2,3],
      [4,5,6],
      [7,8,9]]

K1 = [[0,1],
      [1,0]]
```

对 X1 做 valid convolution/cross-correlation：

```text
top-left: 1*0 + 2*1 + 4*1 + 5*0 = 6
top-right: 2*0 + 3*1 + 5*1 + 6*0 = 8
bottom-left: 4*0 + 5*1 + 7*1 + 8*0 = 12
bottom-right: 5*0 + 6*1 + 8*1 + 9*0 = 14
```

输出 channel 1：

```text
6  8
12 14
```

若 `K2` 全 1，对 `X2`：

```text
28 24
16 12
```

常见错法：把两个输入通道卷积结果相加。这是普通 multi-channel conv 的动作，不是 `groups=2` depthwise 的动作。

---

# 4. Lecture 16：Optimization Tricks、RNN、LSTM、GRU

## 4.1 Dropout

训练时以概率 `p` 把激活置零，并把保留的激活除以 `1-p`：

```text
Dropout(x_i) = 0               with probability p
Dropout(x_i) = x_i / (1-p)     with probability 1-p
```

直觉：

- 训练时每次使用一个随机子网络。
- 防止模型依赖某个单一 feature。
- 类似 ensemble regularization。

考试点：

- Dropout 只在 training mode 随机丢弃。
- eval mode 下不随机丢弃。
- 忘记 `model.eval()` 会导致评估不稳定。

## 4.2 Batch Normalization

BatchNorm 对 batch 统计量标准化，再用可学习参数恢复表达能力：

```text
mu_B = (1/m) sum_i x_i
sigma_B^2 = (1/m) sum_i (x_i - mu_B)^2
x_hat_i = (x_i - mu_B) / sqrt(sigma_B^2 + eps)
y_i = gamma * x_hat_i + beta
```

`BatchNorm2d(C)` 有 `2C` 个可学习参数：每个通道一个 `gamma` 和 `beta`。

训练 vs 测试：

| 模式 | Dropout | BatchNorm |
|---|---|---|
| `model.train()` | 随机置零 | 用当前 batch 均值/方差，同时更新 running stats |
| `model.eval()` | 关闭随机置零 | 用训练中积累的 running stats |

工业顺序常见为：

```text
Conv -> BatchNorm -> ReLU
```

## 4.3 RNN

RNN 处理序列的关键是 hidden state：

```text
h_t = f(x_t, h_{t-1})
```

特点：

- 同一组权重在所有时间步共享。
- `h_t` 携带历史信息。
- 常用于自然语言、时间序列、音频、视频。

Vanilla RNN 问题：

- 长序列中容易 vanishing/exploding gradient。
- 早期时间步信息难以保留到最后。

## 4.4 LSTM

LSTM 有两个状态：

- `h_t`：hidden state。
- `c_t`：cell state，长期记忆通道。

四个门：

```text
i_t = sigmoid(...)   input gate
f_t = sigmoid(...)   forget gate
g_t = tanh(...)      candidate/cell gate
o_t = sigmoid(...)   output gate
```

状态更新：

```text
c_t = f_t * c_{t-1} + i_t * g_t
h_t = o_t * tanh(c_t)
```

T/F 高频：

- “Forget gate decides what information to remove from the cell state.” True。
- “LSTM suffers from vanishing gradients more severely than standard RNNs.” False。
- LSTM 的 cell state 是减轻 vanishing gradient 的关键，不是让问题更严重。

## 4.5 GRU

GRU 是 LSTM 简化版：

| 模型 | 状态 | 门 | 参数量 | 长距离依赖 |
|---|---|---|---|---|
| Vanilla RNN | `h_t` | 无 | 少 | 弱 |
| LSTM | `h_t, c_t` | 4 个 | 多 | 强 |
| GRU | `h_t` | 2 个 | 中 | 强 |

GRU 的两个门：

- reset gate：控制忘记多少旧 hidden state。
- update gate：控制多少新候选信息写入 hidden state。

---

# 5. Lecture 17：PCA

## 5.1 PCA 是什么

PCA 是 unsupervised dimensionality reduction。它不使用 labels。

目标：

- 找到使投影后方差最大的方向。
- 等价地，在线性子空间中尽量减少重构误差。

T/F 高频：

- “PCA is supervised learning.” False。
- “Principal components are always orthogonal.” True。
- “The first principal component captures the lowest variance.” False。第一主成分捕获最大方差。

## 5.2 数学核心

假设数据已经中心化，`X` shape 为 `(N,D)`：

```text
Sigma = (1/N) X^T X
```

投影到方向 `w_i`：

```text
z_i^(n) = w_i^T x^(n)
```

投影方差：

```text
Var(z_i) = w_i^T Sigma w_i
```

在约束 `||w_i||=1` 下最大化方差，得到特征值方程：

```text
Sigma w_i = lambda_i w_i
```

结论：

- principal component direction = covariance matrix eigenvector。
- variance explained = corresponding eigenvalue。
- 选最大的 eigenvalues 对应的 eigenvectors。

## 5.3 PCA 五步

1. Center data：`X_centered = X - mean(X, axis=0)`。
2. Covariance：`Sigma = (1/N) X_centered.T @ X_centered`。
3. Eigendecomposition：`eigenvalues, eigenvectors = eig(Sigma)`。
4. Sort eigenvalues descending，取 top `M`。
5. Project：`Z = X_centered @ W`；reconstruct：`X_hat = Z @ W.T + mean`。

PyTorch：

```python
U, S, V = torch.pca_lowrank(X, q=M, center=True)
Z = X @ V
```

注意：若 `center=True`，函数内部会做中心化；手算时必须自己减均值。

---

# 6. Lecture 18：K-means 与 GMM

## 6.1 K-means

K-means 是 hard clustering。每个点只属于一个 cluster。

算法：

1. 初始化 cluster assignments 或 centroids。
2. 更新 centroids：

```text
mu_k = (1/|C_k|) sum_{i in C_k} x_i
```

3. 重新分配：

```text
assign x_i to argmin_k ||x_i - mu_k||^2
```

4. 重复直到 assignments 不再变化或 loss 收敛。

目标函数：

```text
J = sum_{k=1}^K sum_{i in C_k} ||x_i - mu_k||^2
```

重点陷阱：

- K-means 保证每次迭代不增加 objective，但不保证 global optimum。
- 对 initialization 和 outliers 敏感。
- 决策边界是 Voronoi boundary；对两个 cluster 时通常是线性分界。
- 适合球形、大小相近、方差相近的 cluster。

## 6.2 GMM

GMM 是 soft clustering。每个点对每个 component 有 responsibility。

模型：

```text
p(x) = sum_{k=1}^K pi_k N(x | mu_k, Sigma_k)
```

参数：

- `pi_k`：mixing coefficient，满足 `pi_k >= 0` 且 `sum pi_k = 1`。
- `mu_k`：mean。
- `Sigma_k`：covariance matrix。

GMM 通常比 K-means 参数更多，因为每个 component 不只学中心，还学 covariance 和 mixing coefficient。

## 6.3 EM algorithm

E-step：计算 responsibility。

```text
gamma_{ik} = pi_k N(x_i | mu_k, Sigma_k)
             / sum_j pi_j N(x_i | mu_j, Sigma_j)
```

M-step：

```text
N_k = sum_i gamma_{ik}
pi_k = N_k / N
mu_k = (sum_i gamma_{ik} x_i) / N_k
Sigma_k = (sum_i gamma_{ik} (x_i-mu_k)(x_i-mu_k)^T) / N_k
```

优化目标：

```text
log L = sum_i log( sum_k pi_k N(x_i | mu_k, Sigma_k) )
```

## 6.4 K-means vs GMM 视觉判断

考试常问：给一个 colored scatter plot，判断 assignment 是否可能由 K-means、GMM、neither、both 产生。

判断规则：

| 图形 | K-means | GMM | 原因 |
|---|---|---|---|
| 两个球形/凸 cluster，近似线性分开 | 可能 | 可能 | K-means 线性 Voronoi；GMM 也可学相近 Gaussian |
| 椭圆形或 quadratic boundary | 通常不行 | 可能 | full-covariance GMM 可以有椭圆等密度 |
| 同心圆/环状内外分割，且每类只有一个 component | 不行 | 不行 | 单个 centroid/Gaussian 不能表示非凸环 |
| 红蓝随机交错且无概率结构 | 不行 | 不行 | 两者都优化结构性 objective |
| 需要非线性弯曲边界 | 通常不行 | 可能但有限 | GMM boundary 可二次，但单组件不能任意复杂 |

样卷图形结论：

- sample：同心内外环为 Neither；另一组非线性/椭圆式可由 GMM only。
- SP25：两个可线性/椭圆分开的云为 Both；同心环为 Neither。

## 6.5 高频选择题

GMM E-step responsibility 的正确形式一定是：

```text
pi_k N(x_i | mu_k, Sigma_k) / sum_j pi_j N(x_i | mu_j, Sigma_j)
```

不是：

- `argmin ||x_i - mu_k||^2`：这是 K-means assignment。
- `sum_k ||x_i - mu_k||`：K-means 用 squared distance，不是 unsquared。
- `sum_i ||x_i - x_bar||^2`：这是总方差，不是 cluster responsibility。

---

# 7. Lecture 19：GAN

## 7.1 GAN 架构

两个网络：

| 网络 | 输入 | 输出 | 目标 |
|---|---|---|---|
| Generator `G_theta` | noise `z` | fake sample `G(z)` | 欺骗 discriminator |
| Discriminator `D_w` | real/fake sample | probability real | 区分真假 |

Discriminator loss：

```text
J_D = - E_x[log D(x)] - E_z[log(1 - D(G(z)))]
```

生成器 saturating/minimax 形式：

```text
J_G_sat = E_z[log(1 - D(G(z)))]
```

更常用 non-saturating generator loss：

```text
J_G = - E_z[log D(G(z))]
```

## 7.2 为什么 non-saturating loss 更常用

当 generator 很差时，`D(G(z)) ≈ 0`。

对于 saturating loss，`log(1-D(G(z)))` 接近 0，梯度弱，generator 学不动。

对于 non-saturating loss，`-log(D(G(z)))` 很大，能给 generator 强训练信号。

## 7.3 GAN 常见问题

| 问题 | 症状 | 可能 remedy |
|---|---|---|
| Mode collapse | 只生成少数模式 | 改 loss、正则、多样性约束、WGAN 等 |
| Discriminator too strong | generator 几乎无梯度 | 降低 D 学习率、减少 D steps、non-saturating loss |
| Training instability | loss 震荡 | 调 learning rate、Adam betas、batch size |
| Gradient saturation | generator 不学习 | non-saturating loss |

T/F 高频：

- “Mode collapse is a common challenge in GAN training.” True。
- “A strong discriminator too early makes it difficult for generator to improve.” True。

HW10 q3 重点：

- 能实现 `gan_losses(d_conf_real, d_conf_fake)`。
- 能区分 discriminator loss、saturated generator loss、non-saturated generator loss。
- 能解释随 `D(G(z))` 从 0 到 1 变化时 loss 曲线含义。

---

# 8. Lecture 20：Image Tasks、SSD、Detection Metrics

## 8.1 Semantic segmentation

图像任务粒度：

| 任务 | 输出 |
|---|---|
| Image classification | 整张图一个 label |
| Object detection | bounding boxes + classes |
| Semantic segmentation | 每个像素一个 class |
| Instance segmentation | 每个像素 class + 区分同类实例 |

Semantic segmentation 常用 encoder-decoder / FCN / U-Net。

HW10 q1 重点：

- segmentation 本质是 pixel-level classification。
- IoU：

```text
IoU = |Y ∩ Y_hat| / |Y ∪ Y_hat|
```

- mIoU：按类别或样本平均 IoU。

## 8.2 Object detection 基础

Object detection 同时做：

- localization：预测 box 坐标。
- classification：预测类别。

常用 box format：

```text
(x_min, y_min, x_max, y_max)
```

## 8.3 IoU

```text
IoU = area(intersection) / area(union)
```

若 box 为 `[x1,y1,x2,y2]`：

```python
inter_x1 = max(box1[0], box2[0])
inter_y1 = max(box1[1], box2[1])
inter_x2 = min(box1[2], box2[2])
inter_y2 = min(box1[3], box2[3])
inter_area = max(0, inter_x2-inter_x1) * max(0, inter_y2-inter_y1)
union = area1 + area2 - inter_area
iou = inter_area / union
```

## 8.4 SSD / Default boxes

SSD = Single Shot MultiBox Detector，是 single-stage detector。

核心：

- 在多个 convolutional feature maps 上设置 default boxes / anchors。
- 不同 feature map level 对应不同 scale。
- 每个 spatial location 有多个 aspect ratios。
- 网络对每个 default box 预测 class scores 和 box offsets。

True/False 陷阱：

- “SSD relies on max-pooling layers to generate multi-scale feature maps for detection.” False。多尺度来自多个 convolutional feature maps，不是靠 max-pooling 这个说法本身。
- “In SSD, default boxes are generated only at the final convolutional feature map.” False。SSD 在多个 feature map levels 上生成 default boxes。
- “Single Shot MultiBox Detection uses the same default-box scale for every feature map level.” False。不同 feature map level 使用不同 scale。

SSD loss：

```text
L(x,c,l,g) = (1/N) [ L_cls(x,c) + alpha L_loc(x,l,g) ]
```

- `L_cls`：classification loss，通常 cross entropy。
- `L_loc`：localization loss，通常 Smooth L1，用于 box offset regression。
- `N`：matched default boxes 数量。

## 8.5 NMS

Non-Maximum Suppression：

1. 按 confidence 从高到低排序。
2. 取最高分 box，保留。
3. 删除与它 IoU 大于阈值的低分 boxes。
4. 重复直到没有 box。

重点：NMS 不是训练 loss，是 inference 后处理，用于去重。

## 8.6 Precision / Recall / AP / mAP

```text
Precision = TP / (TP + FP)
Recall    = TP / (TP + FN)
```

直觉：

- precision：预测出来的里面有多少是真的。
- recall：真实存在的里面找到了多少。

AP：precision-recall curve 下的面积。

mAP：多个 class 或多个 IoU threshold 下 AP 的平均。

常见：

- `mAP@0.5`：IoU threshold = 0.5。
- `mAP@[.5:.95]`：IoU 从 0.5 到 0.95 平均，COCO 更严格。

---

# 9. Lecture 21-22：Transformer 与 Attention

## 9.1 Tokenization 与 embedding

Tokenization：

| 类型 | 优点 | 缺点 |
|---|---|---|
| character-level | vocab 小 | sequence 长，语义弱 |
| word-level | 语义直观 | vocab 大，OOV |
| subword/BPE/WordPiece | 平衡 | GPT/BERT 常用 |

Embedding：

```python
embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=d_model)
embedded.shape == (B, N, d_model)
```

embedding matrix 是可学习参数。

## 9.2 Positional encoding

Transformer 并行处理所有 token，没有 RNN 的天然顺序，所以需要 positional encoding。

Sinusoidal PE：

```text
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

重点：

- 固定 sin/cos PE 理论上可以 extrapolate 到更长 sequence。
- learned positional embeddings 通常不能自然 generalize 到训练时没见过的更长长度。

样卷 T/F：

- “Learned positional embeddings cannot generalize to sequence lengths longer than those seen in training.” True。

## 9.3 Scaled dot-product attention

公式：

```text
Attention(Q,K,V) = softmax(Q K^T / sqrt(d_k)) V
```

shape：

```text
Q: (B, N_q, d_k)
K: (B, N_k, d_k)
V: (B, N_k, d_v)
QK^T: (B, N_q, N_k)
weights: (B, N_q, N_k)
output: (B, N_q, d_v)
```

为什么除以 `sqrt(d_k)`：

- dot product 的量级随维度增大。
- 不缩放会让 softmax 进入饱和区，梯度变小。

Mask：

```text
MaskedAttention = softmax((QK^T + M)/sqrt(d_k)) V
```

未来位置设为 `-inf` 或 `-1e9`，softmax 后概率接近 0。

HW10 q2 重点函数：

```python
scores = Q @ K.T
scores = scores / math.sqrt(d_k)
scores = scores.masked_fill(mask == 0, -1e9)
weights = softmax(scores, dim=-1)
output = weights @ V
```

手写 softmax 要数值稳定：

```python
x = x - x.max(dim=dim, keepdim=True).values
exp_x = torch.exp(x)
softmax = exp_x / exp_x.sum(dim=dim, keepdim=True)
```

## 9.4 Simple attention code template

SP25 题型是不带 multi-head 的 attention：

```python
class Attention(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.wq = nn.Linear(d_model, d_model, bias=True)
        self.wk = nn.Linear(d_model, d_model, bias=True)
        self.wv = nn.Linear(d_model, d_model, bias=True)
        self.wo = nn.Linear(d_model, d_model, bias=True)
        self.scaling = d_model ** -0.5

    def forward(self, Q, K, V):
        q = self.wq(Q) * self.scaling      # B x N x d_model
        k = self.wk(K)                     # B x N x d_model
        v = self.wv(V)                     # B x N x d_model
        scores = q @ k.transpose(1, 2)     # B x N x N
        weights = softmax(scores, dim=-1)  # across keys
        out = weights @ v                  # B x N x d_model
        return self.wo(out)
```

易错点：

- `transpose(1,2)` 是把 K 从 `(B,N,d)` 变成 `(B,d,N)`。
- `softmax(dim=-1)`，因为每个 query 对所有 keys 的权重和为 1。
- scale 可以乘在 Q 上，也可以除在 scores 上。

## 9.5 Multi-head attention code template

样卷题型是 MHA：

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, h: int) -> None:
        super().__init__()
        assert d_model % h == 0
        self.d_model = d_model
        self.h = h
        self.d_head = d_model // h
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.scaling = self.d_head ** -0.5

    def forward(self, Q, K, V):
        B, N, _ = Q.shape
        q = self.wq(Q).view(B, N, self.h, self.d_head).transpose(1, 2)
        k = self.wk(K).view(B, N, self.h, self.d_head).transpose(1, 2)
        v = self.wv(V).view(B, N, self.h, self.d_head).transpose(1, 2)
        # q,k,v: B x h x N x d_head

        scores = (q @ k.transpose(-2, -1)) * self.scaling
        # scores: B x h x N x N

        weights = softmax(scores, dim=-1)
        out = weights @ v
        # out: B x h x N x d_head

        out = out.transpose(1, 2).contiguous().view(B, N, self.d_model)
        return self.wo(out)
```

若使用样卷解法，也可先 reshape 到 `(B*h, N, d_head)` 再做 batch matmul；本质一样。

MHA 参数量：

若 `d_model=512`，每个 `W_Q/W_K/W_V/W_O` 是 `512*512`。四个投影约 `4*d_model^2`，不含 bias。

## 9.6 Encoder / Decoder / Cross-attention

Encoder block：

```text
MHA self-attention -> Add & Norm -> FFN -> Add & Norm
```

Decoder block：

```text
Masked self-attention -> Cross-attention -> FFN
```

Cross-attention：

```text
Q from decoder
K,V from encoder
```

Causal mask：

- decoder self-attention 中 token 只能看自己和之前位置。
- 不能看未来 token。

样卷 T/F：

- “Self-attention compares every token to every other token in the sequence.” True。若没有 causal mask，这是 self-attention 的基本动作。
- “In decoder self-attention, a causal mask prevents tokens from attending to future positions.” True。
- “Decoder-only transformer models have no cross-attention mechanism.” True。

---

# 10. Lecture 23：Beam Search、Special Tokens、BERT/GPT

## 10.1 Greedy decoding vs Beam search

Greedy decoding：

- 每一步选当前概率最高的 token。
- 快，但局部最优不保证全局最优。

Beam search：

- 每一步保留 top-k 条候选路径。
- 每条路径分数通常是累计 log-probability。
- 更慢，但通常生成质量更好。

模板：

```text
beams = [(0.0, start_tokens)]
for each step:
    expand every beam by top-k next tokens
    score = old_log_prob + new_log_prob
    keep global top-k beams
```

## 10.2 Special tokens

| Token | 用途 |
|---|---|
| `[CLS]` | BERT 分类汇聚点；最终 hidden state 接分类头 |
| `[SEP]` | 分隔句子/段落或标记句子结束 |
| `[MASK]` | BERT MLM 预训练中被预测的 token |
| `[PAD]` | batch 内对齐不同长度序列 |
| `[BOS]` | 生成开始 |
| `[EOS]` | 生成结束 |
| `[UNK]` | 未知 token |

## 10.3 BERT

BERT = encoder-only。

特点：

- 双向 self-attention，每个 token 可看左右上下文。
- 不适合逐 token 生成。
- 输出每个 token 的 contextual embedding。
- 适合理解任务：classification、QA、NER 等。

预训练任务：

1. MLM：随机 mask 15% token。
2. NSP：判断句子 B 是否是句子 A 的下一句。

MLM 策略：

```text
15% selected tokens:
80% -> [MASK]
10% -> random token
10% -> unchanged
```

T/F 高频：

- “BERT is a left-to-right unidirectional language model.” False。
- “Masked language modeling is used to pre-train BERT by randomly masking input tokens.” True。

## 10.4 GPT

GPT = decoder-only。

特点：

- causal mask，单向/自回归。
- 每步预测 next token。
- 适合生成任务。
- 无 encoder，因此标准 decoder-only GPT 没有 cross-attention。

BERT vs GPT：

| 维度 | BERT | GPT |
|---|---|---|
| 架构 | Encoder-only | Decoder-only |
| 注意力 | 双向 | 单向 causal |
| 预训练 | MLM + NSP | autoregressive LM |
| 输出 | token embeddings / `[CLS]` 表示 | next-token distribution |
| 用途 | 理解 | 生成 |

---

# 11. 训练曲线诊断

## 11.1 判断模板

| 现象 | 诊断 | Remedy |
|---|---|---|
| train loss 低，val loss 高且差距扩大 | overfitting | 正则化、dropout、data augmentation、early stopping、减小模型 |
| train 和 val 都高，且平台高于别人 | underfitting | 增大模型、训练更久、加非线性、调 learning rate |
| loss 初期/全程大幅震荡，不稳定 | learning rate too high | 降低 learning rate，增大 batch size，gradient clipping |
| train/val 一起平稳下降到较低值 | no issue | 无明显问题 |

## 11.2 样卷与真题模式

sample 训练曲线：

- 初期 loss 大幅 spike/震荡。
- 诊断：learning rate too high。
- Remedy：reduce learning rate；若 SGD，可 increase batch size。

SP25 训练曲线：

- train/val 都平滑下降，但平台仍较高，且题干说 classmates 能达到更低 loss。
- 诊断：underfitting。
- Remedy：increase parameters；把 linear activations 换成 nonlinear ones；训练更久或调优化器。

答题注意：

- 不要只说“loss is high”。要说 train/val 的相对关系。
- 如果题干给了 “classmates lower loss”，这是 underfitting 的证据。
- 如果 train loss 下降很多但 val loss 上升，才是 overfitting。

---

# 12. True/False 高频陷阱清单

## 12.1 PCA

- PCA eigenvectors of covariance matrix are principal component directions. True。
- Eigenvalues represent variance explained. True。
- Principal components are orthogonal. True。
- PCA is supervised. False。
- First PC captures lowest variance. False。

## 12.2 K-means/GMM

- K-means guaranteed global optimum. False。
- K-means centroids update to mean of assigned points, not “move toward closest point”。False。
- K-means uses squared distances in objective. True。
- GMM has means, covariances, mixing coefficients. True。
- GMM E-step computes posterior responsibilities by Bayes rule. True。

## 12.3 CNN

- Number of filters determines output depth. True。
- Conv params depend on input image height/width. False。
- Same filter weights are shared across spatial locations. True。
- Different filters share weights with each other. False。
- Pooling reduces spatial size and can add local translation robustness. True。

## 12.4 Activations / MLP

- Activation introduces nonlinearity. True。
- Stacked linear layers without activation equal one linear layer. True。
- ReLU derivative always 1. False。
- Sigmoid can cause vanishing gradients. True。
- Sigmoid and tanh interchangeable because both S-shaped. False。

## 12.5 RNN/LSTM/GRU

- RNN maintains hidden state across time. True。
- LSTM forget gate controls information removed/retained in cell state. True。
- LSTM suffers more vanishing gradients than vanilla RNN. False。
- GRU has fewer parameters than LSTM. Usually True。

## 12.6 GAN

- Mode collapse is common. True。
- Too-strong discriminator early makes generator hard to train. True。
- Non-saturating generator loss is often used to avoid weak gradients. True。

## 12.7 SSD / Detection

- SSD default boxes only on final conv map. False。
- SSD same default-box scale at every feature map. False。
- NMS removes lower-confidence overlapping boxes. True。
- AP is area under precision-recall curve. True。

## 12.8 Transformer / BERT / GPT

- Learned positional embeddings naturally generalize beyond trained length. False。
- Sinusoidal PE is designed to extrapolate better. True。
- BERT is left-to-right unidirectional. False。
- BERT uses MLM. True。
- GPT is decoder-only and causal. True。
- Decoder-only models have no cross-attention. True。
- Causal mask prevents attention to future tokens. True。

---

# 13. 考前主动回忆清单

不用看笔记，能答出来才算过关。

## 13.1 公式

- Conv2d output shape。
- Conv2d parameter count with/without bias。
- Linear parameter count。
- PCA covariance and eigen equation。
- K-means objective。
- GMM responsibility。
- GAN `J_D`、saturating `J_G`、non-saturating `J_G`。
- IoU、precision、recall、mAP。
- Attention formula。
- Positional encoding sin/cos。
- LSTM `c_t` 和 `h_t` update。

## 13.2 代码

必须能从空白写出：

- simple attention。
- multi-head attention。
- stable softmax。
- masked_fill with `-1e9`。
- CNN shape tracing。

## 13.3 解释题

能用 1-2 句话解释：

- 为什么多层线性没有用。
- 为什么 ReLU 帮助 MLP。
- 为什么 CNN 参数少且保留空间结构。
- 为什么 LSTM 缓解 vanishing gradients。
- 为什么 PCA 选最大 eigenvalues。
- 为什么 K-means 不保证 global optimum。
- 为什么 GMM 参数更多。
- 为什么 non-saturating GAN loss 更好。
- 为什么 attention 除以 `sqrt(d_k)`。
- 为什么 decoder 需要 causal mask。
- BERT 和 GPT 的核心区别。

## 13.4 手算

至少练到不犹豫：

- `Conv2d(1,4,3,padding=1)` on `(1,1,28,28)`。
- `MaxPool2d(2,2)` 和 `MaxPool2d(3,stride=2)`。
- `Flatten` 后维度。
- `Linear` 参数。
- `groups=in_channels` depthwise conv。
- ReLU 构造 `x` 和 `mx+b`。

---

# 14. 最后一天安排

## 如果只有 3 小时

1. 45 分钟：CNN shape/params/pooling/depthwise conv。
2. 45 分钟：attention + MHA 手写代码。
3. 35 分钟：K-means/GMM/PCA/GAN 公式与概念。
4. 25 分钟：BERT/GPT/SSD/Detection True-False traps。
5. 20 分钟：训练曲线 + ReLU 小网络。
6. 10 分钟：整理 cheatsheet。

## 如果还有 6-8 小时

1. 2 小时：Lecture 14-16，边看边做 mechanical examples。
2. 1.5 小时：Lecture 17-19，公式 + True/False。
3. 2 小时：Lecture 20-23，SSD + attention code + BERT/GPT。
4. 1 小时：sample/SP25 重新做，不看 solution。
5. 30 分钟：错题回收，写进 cheatsheet。

## 考前 20 分钟

只看：

- CNN shape/param formulas。
- Attention/MHA skeleton。
- PCA/K-means/GMM/GAN formulas。
- SSD/BERT/GPT True-False traps。
- Training diagnosis table。

不要再读长篇 lecture notes；考前要切换到“提取动作”模式。


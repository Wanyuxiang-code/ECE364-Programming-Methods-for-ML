# ECE364 Midterm 2 Sample Exam 逐题讲解

> 对应文件：`midterm2/ECE364_MT2_sample_sols.pdf`
>
> 目标：不是只记答案，而是掌握每题背后的考点、判断逻辑、常见错法和可迁移的解题模板。

---

# 总体题型地图

| 题号 | 主题 | 样卷考法 | 需要掌握 |
|---|---|---|---|
| Q1 | True/False | 15 个概念判断 | PCA、K-means、GAN、CNN、activation、LSTM、Transformer、BERT、SSD |
| Q2 | Training debugging | loss 曲线诊断 | underfitting / overfitting / learning rate / no issue |
| Q3 | ReLU 小网络构造 | 用两个 hidden neurons 表示 `f(x)=x` | `x = ReLU(x) - ReLU(-x)` |
| Q4 | K-means 与 GMM | 视觉判断 + 参数量 + E-step | K-means hard clustering；GMM soft clustering；responsibility |
| Q5 | Multi-head attention | PyTorch 代码填空 | shape 变换、scale、softmax、concat heads |
| Q6 | CNN shape 与参数量 | 逐层 output shape + learnable params | Conv/Pool/Flatten/Linear |
| Q7 | Depthwise convolution | 手算 `groups=2` 卷积输出 | 每个输入通道独立卷积 |

---

# Q1. True/False 概念判断

## 1(a)

题目：In PCA, the eigenvectors of the covariance matrix correspond to the principal component directions, and the associated eigenvalues represent the amount of variance explained along those directions.

答案：True。

讲解：

PCA 的核心结论来自：

```text
Sigma w = lambda w
```

其中 `Sigma` 是 covariance matrix，`w` 是 principal component direction，`lambda` 是沿该方向的 projected variance。因此：

- eigenvectors = principal component directions。
- eigenvalues = variance explained。

常见错法：只记得 “PCA 和 eigenvalue 有关”，但不知道 eigenvalue 的含义。考试会常问 eigenvalue 是“variance explained”，不是“classification accuracy”或“cluster size”。

---

## 1(b)

题目：The K-Means algorithm is guaranteed to find the globally optimal clustering configuration for any dataset.

答案：False。

讲解：

K-means 每次迭代通常会降低或不增加 objective：

```text
J = sum_k sum_{i in C_k} ||x_i - mu_k||^2
```

但它只保证收敛到某个 local optimum，不保证 global optimum。结果依赖 initialization。

正确说法：

- K-means converges。
- K-means is sensitive to initialization。
- K-means is not guaranteed to find global optimum。

---

## 1(c)

题目：Mode collapse is a common challenge in GAN training.

答案：True。

讲解：

Mode collapse 指 generator 只生成少数几类样本，虽然这些样本可能骗过 discriminator，但覆盖不了真实数据分布的多样性。

GAN 高频问题：

- mode collapse。
- training instability。
- discriminator too strong。
- vanishing/saturating gradients for generator。

---

## 1(d)

题目：The different filters (or kernels) in a convolutional layer share weights to reduce the number of parameters.

答案：False。

讲解：

这句话的陷阱在 “different filters share weights”。

正确理解：

- 同一个 filter 在不同 spatial positions 上共享权重。
- 不同 filters 通常有不同权重，用来提取不同 feature。

所以 CNN 参数少的原因是 spatial weight sharing，不是不同 filters 之间共享。

---

## 1(e)

题目：A goal of activation function is to introduce nonlinearity.

答案：True。

讲解：

如果没有 activation：

```text
W_2(W_1x + b_1) + b_2 = (W_2W_1)x + (W_2b_1+b_2)
```

多层线性仍然是单层线性。Activation function 的关键作用就是引入 nonlinearity，使网络能表示非线性函数。

---

## 1(f)

题目：The forget gate in LSTM decides what information to remove from the cell state.

答案：True。

讲解：

LSTM cell state 更新：

```text
c_t = f_t * c_{t-1} + i_t * g_t
```

其中 `f_t` 是 forget gate，取值在 `[0,1]`：

- 接近 0：遗忘旧信息。
- 接近 1：保留旧信息。

---

## 1(g)

题目：LSTM networks suffer from vanishing gradients more severely than standard RNNs.

答案：False。

讲解：

LSTM 的设计目的之一就是缓解 vanilla RNN 的 vanishing gradient 问题。它通过 cell state 和 gates 让长期信息更容易保留。

正确说法：

- Vanilla RNN 更容易 vanishing gradient。
- LSTM/GRU 更适合长距离依赖。

---

## 1(h)

题目：Principal components are always orthogonal to each other.

答案：True。

讲解：

PCA 的 principal components 是 covariance matrix 的 eigenvectors。对实对称矩阵 `Sigma`，不同 eigenvalues 对应的 eigenvectors 可以选成 orthogonal。

考试中可记：

```text
PCA components = orthogonal directions of maximum variance
```

---

## 1(i)

题目：The number of filters in a CNN layer determines the depth of the output feature map.

答案：True。

讲解：

`Conv2d(C_in, C_out, ...)` 输出 shape 是：

```text
(N, C_out, H_out, W_out)
```

每个 filter 生成一个 output channel，因此 number of filters = output depth = `C_out`。

---

## 1(j)

题目：PCA is a supervised learning technique used for dimension reduction.

答案：False。

讲解：

PCA 是 unsupervised dimensionality reduction，不使用 label。它只看 feature covariance structure。

---

## 1(k)

题目：Learned positional embeddings cannot generalize to sequence lengths longer than those seen in training.

答案：True。

讲解：

Learned positional embeddings 通常是一个固定大小的 embedding table。若训练中最大长度是 `L`，模型没有学过 `position > L` 的 embedding。

对比：

- learned PE：长度外 extrapolation 弱。
- sinusoidal PE：由公式生成，可以自然扩展到更长位置。

---

## 1(l)

题目：BERT is a left-to-right (unidirectional) language model.

答案：False。

讲解：

BERT 是 encoder-only Transformer，使用 bidirectional self-attention。它不是 left-to-right language model。

对比：

| 模型 | 架构 | 方向 |
|---|---|---|
| BERT | Encoder-only | bidirectional |
| GPT | Decoder-only | causal / left-to-right |

---

## 1(m)

题目：SSD relies on max-pooling layers to generate its multi-scale feature maps for detection.

答案：False。

讲解：

SSD 的 multi-scale detection 来自多个 convolutional feature maps 上的 default boxes，不是“依赖 max-pooling layers”这个说法。

应该记：

- SSD 是 single-stage detector。
- 它在多个 feature map levels 上放 default boxes。
- 不同 levels 对应不同 scales。

---

## 1(n)

题目：In SSD, default boxes (anchors) are generated only at the final convolutional feature map.

答案：False。

讲解：

SSD 的 default boxes 分布在多个 feature maps 上。这样才能覆盖不同大小的物体。

常见陷阱：

- “only final feature map” 通常是错的。
- “multiple feature maps / multiple scales” 才是 SSD 的核心。

---

## 1(o)

题目：The sigmoid and tanh activation functions can be used interchangeably since they both have a “S”-curve shape.

答案：False。

讲解：

Sigmoid 和 tanh 都是 S-shaped，但不等价：

| 函数 | 输出范围 | 是否 zero-centered |
|---|---|---|
| sigmoid | `(0,1)` | 否 |
| tanh | `(-1,1)` | 是 |

它们的梯度范围和数值行为不同，不能因为形状相似就随便替换。

---

# Q2. Debugging a Training Job

## 题目核心

观察 training loss 和 validation loss 曲线，选择：

```text
Underfitting / Overfitting / Learning Rate / No issue
```

样卷答案：Learning Rate。

## 为什么是 Learning Rate

曲线特征：

- 初期 loss 大幅震荡，有明显 spike。
- training loss 和 validation loss 都不稳定。
- 后期能下降，说明模型不是完全学不了。

这通常说明 learning rate 太大。步子太大导致 optimizer 在 loss landscape 中来回跳。

## 标准解释模板

可以写：

```text
The losses fluctuate significantly during early epochs, indicating unstable optimization.
This may be caused by a learning rate that is too high.
A remedy is to reduce the learning rate.
If using SGD, increasing batch size may also reduce gradient noise.
```

## 四类训练曲线快速判断

| 曲线现象 | 诊断 | 解决 |
|---|---|---|
| train 低，val 高，gap 变大 | overfitting | dropout、regularization、data augmentation、early stopping |
| train 和 val 都高，下降后 plateau 高 | underfitting | 增大模型、加非线性、训练更久、调 optimizer |
| loss 大幅震荡甚至上升 | learning rate too high | 降 learning rate、增 batch size、gradient clipping |
| train/val 都平稳下降且数值低 | no issue | 无明显问题 |

考试注意：

- 如果题干说 classmates 能达到更低 loss，而你的 train/val 都 plateau 高，通常是 underfitting。
- 如果 train loss 很低但 validation loss 很高，才是 overfitting。
- 如果两条曲线一起剧烈波动，优先考虑 learning rate。

---

# Q3. Neural Networks for Simple Functions

## 题目

要求找：

```text
w0, w1 in R^2
f(x) = w1^T sigma(w0 x) = x, for all x in R
sigma = ReLU
```

样卷答案：

```text
w0 = [1, -1]^T
w1 = [1, -1]^T
```

## 核心技巧

记住恒等式：

```text
x = ReLU(x) - ReLU(-x)
```

因为：

- 如果 `x > 0`，`ReLU(x)=x`，`ReLU(-x)=0`。
- 如果 `x = 0`，二者都是 0。
- 如果 `x < 0`，`ReLU(x)=0`，`ReLU(-x)=-x`，所以 `0 - (-x)=x`。

## 完整证明

令：

```text
w0 = [1, -1]^T
w1 = [1, -1]^T
```

则：

```text
w0 x = [x, -x]^T
sigma(w0 x) = [ReLU(x), ReLU(-x)]^T
```

所以：

```text
f(x) = w1^T sigma(w0 x)
     = [1, -1] [ReLU(x), ReLU(-x)]^T
     = ReLU(x) - ReLU(-x)
     = x
```

## 可迁移模板

如果题目换成：

```text
f(x) = mx + b
```

就令：

```text
w0 = [m, -m]^T
b0 = [b, -b]^T
w1 = [1, -1]^T
```

因为：

```text
ReLU(mx+b) - ReLU(-(mx+b)) = mx+b
```

---

# Q4. K-means and GMM

## Q4(a) 图形判断

样卷答案：

```text
(a) Neither
(b) GMM only
```

## 判断原则

K-means：

- hard assignment。
- 每个 cluster 用一个 centroid。
- 分界面来自 Voronoi cells。
- 两个 cluster 时边界通常是线性的。
- 适合球形、凸、方差相近的 cluster。

GMM：

- soft assignment。
- 每个 component 有 `mu_k, Sigma_k, pi_k`。
- full covariance Gaussian 可以表示椭圆形 cluster。
- decision boundary 可以是 quadratic。
- 但单个 Gaussian 也不能表示任意非凸形状，例如同心圆环。

## 为什么 (a) 是 Neither

图 (a) 是内外同心环状结构。若只有两个 clusters/components：

- K-means 无法用两个 centroids 产生“内环 vs 外环”的非凸分割。
- 单个 Gaussian component 也无法形成环状分布。

所以 Neither。

## 为什么 (b) 是 GMM only

图 (b) 的 colored assignment 更像由不同 covariance/ellipse 结构产生，而不是 K-means 的线性 Voronoi 分界。

GMM 可以通过 covariance matrix 调整 component 的形状和方向，因此比 K-means 更灵活。

考试表达模板：

```text
K-means produces Voronoi-style assignments based on nearest centroids, so its boundaries are limited.
GMM can model elliptical clusters through covariance matrices, so it can produce assignments that K-means cannot.
```

---

## Q4(b) 哪个算法参数更多

题目：Which algorithm typically has more parameters to learn for the same number of clusters, and why?

答案：GMM。

讲解：

K-means 每个 cluster 只学习：

```text
mu_k
```

GMM 每个 component 学习：

```text
mu_k       mean
Sigma_k   covariance matrix
pi_k      mixing coefficient
```

因此同样 `K` 个 clusters/components，GMM 参数更多。

如果数据维度是 `D`：

- K-means 每个 cluster：`D` 个 mean 参数。
- GMM 每个 component：`D` 个 mean + covariance 参数 + mixing coefficient。
- full covariance matrix 约有 `D(D+1)/2` 个自由参数。

---

## Q4(c) GMM E-step responsibility

题目：Which expression is used to compute cluster responsibilities in the E-step of EM for GMM?

答案：B。

正确公式：

```text
gamma_{ik}
= pi_k N(x_i | mu_k, Sigma_k)
  / sum_{j=1}^K pi_j N(x_i | mu_j, Sigma_j)
```

讲解：

这是 Bayes rule：

```text
posterior responsibility
= prior * likelihood / evidence
```

每个点对每个 component 都有一个 responsibility，并且对固定的 `i`：

```text
sum_k gamma_{ik} = 1
```

错误选项辨析：

- `argmin_k ||x_i - mu_k||^2`：这是 K-means hard assignment。
- `sum_k ||x_i - mu_k||^2`：不是 responsibility。
- `sum_i ||x_i - x_bar||^2`：是总体方差相关，不是 GMM E-step。

---

# Q5. Attention is All You Need

## 题目

实现 multi-head attention。

输入：

```text
Q, K, V: B x N x d_model
h: number of heads
d_head = d_model / h
```

每个 head：

```text
Q_i = Q W_i^Q
K_i = K W_i^K
V_i = V W_i^V
```

Attention：

```text
A_i = softmax(Q_i K_i^T / sqrt(d_head)) V_i
```

最后：

```text
MultiHead(Q,K,V) = concat(A_1,...,A_h) W^O
```

## 解题思路

核心就是四步：

1. 用 linear layers 得到 projected Q/K/V。
2. reshape 成多头：`B x N x h x d_head`。
3. transpose 成：`B x h x N x d_head`。
4. 每个 head 做 attention，再拼回 `B x N x d_model`。

## 推荐答案代码

```python
import torch
import torch.nn as nn
from torch.nn.functional import softmax


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, h: int) -> None:
        super().__init__()
        assert d_model % h == 0, "d_model must be divisible by h"

        self.d_model = d_model
        self.h = h
        self.d_head = d_model // h

        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

        self.scaling = self.d_head ** -0.5

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        """
        Q, K, V: B x N x d_model
        return: B x N x d_model
        """
        B, N, _ = Q.shape

        q = self.wq(Q)  # B x N x d_model
        k = self.wk(K)  # B x N x d_model
        v = self.wv(V)  # B x N x d_model

        q = q.view(B, N, self.h, self.d_head).transpose(1, 2)
        k = k.view(B, N, self.h, self.d_head).transpose(1, 2)
        v = v.view(B, N, self.h, self.d_head).transpose(1, 2)
        # q, k, v: B x h x N x d_head

        scores = (q @ k.transpose(-2, -1)) * self.scaling
        # scores: B x h x N x N

        weights = softmax(scores, dim=-1)
        # weights: B x h x N x N

        out = weights @ v
        # out: B x h x N x d_head

        out = out.transpose(1, 2).contiguous().view(B, N, self.d_model)
        # out: B x N x d_model

        return self.wo(out)
```

## Shape 检查

| 步骤 | shape |
|---|---|
| input Q/K/V | `B x N x d_model` |
| after linear | `B x N x d_model` |
| after view | `B x N x h x d_head` |
| after transpose | `B x h x N x d_head` |
| scores | `B x h x N x N` |
| weights | `B x h x N x N` |
| attention output | `B x h x N x d_head` |
| transpose back | `B x N x h x d_head` |
| final view | `B x N x d_model` |
| output projection | `B x N x d_model` |

## 常见错误

1. 忘记 `assert d_model % h == 0`。
2. `softmax` 维度写错。应该是 `dim=-1`，表示对 keys 归一化。
3. `K` transpose 维度写错。应使用 `k.transpose(-2, -1)`。
4. reshape 回来前忘记 `transpose(1,2)`。
5. 用 `.view()` 前 tensor 不 contiguous。稳妥写法是 `.contiguous().view(...)` 或 `.reshape(...)`。
6. scale 用错维度。MHA 中每个 head 的 scale 是 `sqrt(d_head)`，不是 `sqrt(d_model)`。

## 考试写法建议

如果空间有限，可以简化成：

```python
B, N, _ = Q.shape
q = self.wq(Q).view(B, N, self.h, self.d_head).transpose(1, 2)
k = self.wk(K).view(B, N, self.h, self.d_head).transpose(1, 2)
v = self.wv(V).view(B, N, self.h, self.d_head).transpose(1, 2)
weights = softmax((q @ k.transpose(-2, -1)) / (self.d_head ** 0.5), dim=-1)
out = weights @ v
out = out.transpose(1, 2).contiguous().view(B, N, self.d_model)
return self.wo(out)
```

---

# Q6. Output and Parameter Count

## 题目模型

```python
model = nn.Sequential(
    nn.Conv2d(1, 4, 3, padding=1),
    nn.MaxPool2d(2, 2),
    nn.Conv2d(4, 8, 3, padding=1),
    nn.MaxPool2d(2, 2),
    nn.Flatten(),
    nn.Linear(8*7*7, 10)
)
```

输入：

```text
(1, 1, 28, 28)
```

## Q6(a) 输出 shape

Conv2d 输出公式：

```text
H_out = floor((H_in + 2p - K) / s + 1)
```

第一层：

```python
nn.Conv2d(1, 4, 3, padding=1)
```

`K=3, p=1, s=1`，高宽保持 28：

```text
(1,1,28,28) -> (1,4,28,28)
```

第一层 MaxPool：

```text
(1,4,28,28) -> (1,4,14,14)
```

第二层 Conv：

```text
(1,4,14,14) -> (1,8,14,14)
```

第二层 MaxPool：

```text
(1,8,14,14) -> (1,8,7,7)
```

Flatten：

```text
8*7*7 = 392
(1,8,7,7) -> (1,392)
```

Linear：

```text
(1,392) -> (1,10)
```

最终答案：

```text
After Conv1:   (1,4,28,28)
After Pool1:   (1,4,14,14)
After Conv2:   (1,8,14,14)
After Pool2:   (1,8,7,7)
After Flatten: (1,392)
After Linear:  (1,10)
```

## Q6(b) 参数量

Conv2d 参数量：

```text
C_out * C_in * K_h * K_w + C_out
```

因为默认 `bias=True`。

Conv1：

```text
4 * 1 * 3 * 3 + 4 = 36 + 4 = 40
```

Conv2：

```text
8 * 4 * 3 * 3 + 8 = 288 + 8 = 296
```

Linear：

```text
392 * 10 + 10 = 3930
```

Total：

```text
40 + 296 + 3930 = 4266
```

常见错误：

- 忘记 bias。
- Conv 参数量错误地乘上 `H_out * W_out`。
- Flatten 后把 `8*7*7` 算错。
- Pooling 层没有 learnable parameters。

---

# Q7. Layer-Output Computation：Depthwise Convolution

## 题目

输入两个 channel：

```text
X1 =
1 2 3
4 5 6
7 8 9

X2 =
9 8 7
6 5 4
3 2 1
```

kernels：

```text
K1 =
0 1
1 0

K2 =
1 1
1 1
```

层：

```text
Conv2d(in_channels=2, out_channels=2, groups=2, kernel_size=2), bias=0
```

## 关键理解

`groups=2` 且 `in_channels=2, out_channels=2`，表示 depthwise convolution：

- output channel 1 只由 input channel 1 和 `K1` 计算。
- output channel 2 只由 input channel 2 和 `K2` 计算。
- 不把两个通道结果相加。

输出 spatial size：

```text
3x3 input, 2x2 kernel, stride=1, padding=0
=> 2x2 output
```

## Channel 1 计算

```text
X1 =
1 2 3
4 5 6
7 8 9

K1 =
0 1
1 0
```

Top-left：

```text
1*0 + 2*1 + 4*1 + 5*0 = 6
```

Top-right：

```text
2*0 + 3*1 + 5*1 + 6*0 = 8
```

Bottom-left：

```text
4*0 + 5*1 + 7*1 + 8*0 = 12
```

Bottom-right：

```text
5*0 + 6*1 + 8*1 + 9*0 = 14
```

所以：

```text
Y1 =
6  8
12 14
```

## Channel 2 计算

```text
X2 =
9 8 7
6 5 4
3 2 1

K2 =
1 1
1 1
```

Top-left：

```text
9 + 8 + 6 + 5 = 28
```

Top-right：

```text
8 + 7 + 5 + 4 = 24
```

Bottom-left：

```text
6 + 5 + 3 + 2 = 16
```

Bottom-right：

```text
5 + 4 + 2 + 1 = 12
```

所以：

```text
Y2 =
28 24
16 12
```

最终输出两个 feature maps：

```text
Channel 1:
6  8
12 14

Channel 2:
28 24
16 12
```

## 普通卷积 vs depthwise 卷积

如果是普通 `groups=1`，每个 output channel 会看所有 input channels，并把跨通道结果求和。

但本题 `groups=2`，每组只有一个 input channel，所以每个 channel 独立计算。

考试时看到：

```text
in_channels = groups
out_channels = groups
```

就优先想到 depthwise。

---

# 样卷复盘：最值得背的模板

## 1. ReLU identity

```text
x = ReLU(x) - ReLU(-x)
mx+b = ReLU(mx+b) - ReLU(-(mx+b))
```

## 2. Conv shape

```text
H_out = floor((H_in + 2p - K) / s + 1)
W_out = floor((W_in + 2p - K) / s + 1)
```

## 3. Conv params

```text
C_out * C_in * K_h * K_w + C_out
```

## 4. K-means objective

```text
sum_k sum_{i in C_k} ||x_i - mu_k||^2
```

## 5. GMM responsibility

```text
gamma_{ik}
= pi_k N(x_i | mu_k, Sigma_k)
  / sum_j pi_j N(x_i | mu_j, Sigma_j)
```

## 6. Attention

```text
softmax(QK^T / sqrt(d_k)) V
```

## 7. Multi-head attention shape

```text
B x N x d_model
-> B x N x h x d_head
-> B x h x N x d_head
-> attention
-> B x N x d_model
```

## 8. Training curve diagnosis

```text
oscillation/spikes -> learning rate too high
train low, val high -> overfitting
both high plateau -> underfitting
both low and stable -> no issue
```

---

# 建议练习方式

1. 不看答案重做 Q3、Q5、Q6、Q7。
2. 对 Q1 每个 False statement，写出 corrected version。
3. 用 5 分钟口头解释 Q4 的 K-means/GMM 视觉判断规则。
4. 把 Q5 的 MHA 代码默写一次，重点检查 `softmax(dim=-1)` 和 `transpose(-2,-1)`。
5. 把 Q6 的参数量重算一次，强迫自己标出哪些层没有参数。


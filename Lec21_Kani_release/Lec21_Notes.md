# Lecture 21 — Words and Attention (The Transformer Model)
## ECE364 · Programming Methods for Machine Learning

> **Topics:** RNN 局限 · Tokenization · Positional Encoding · Self-Attention · Multi-Head Attention · Transformer 架构 · 训练与推理

---

## 🗺️ Overview

| 主题 | 关键词 |
|------|--------|
| RNN 的问题 | 梯度消失、速度慢、长程依赖 |
| 分词与嵌入 | Tokenization, Embedding Matrix |
| 位置编码 | Sinusoidal PE, 相对位置 |
| 注意力机制 | Query, Key, Value, Scaled Dot-Product |
| 多头注意力 | Multi-Head Attention, 并行注意力头 |
| Transformer 结构 | Encoder, Decoder, Cross-Attention, Masked Attention |
| 训练 | Teacher Forcing, Cross-Entropy Loss |

---

## 1. 从 RNN 到 Transformer：为什么要改变？

### 🎓 教学意图

在介绍 Transformer 之前，教授首先回顾 RNN（包括 LSTM/GRU）的局限性，这是理解"为什么需要 Transformer"的前提。

**RNN 的三大问题：**

| 问题 | 说明 |
|------|------|
| **速度慢** | RNN 必须**顺序处理**每个时间步，无法并行化 |
| **梯度消失** | 长序列中，梯度在 BPTT 中指数衰减，难以学习**长程依赖** |
| **注意力受限** | RNN 将整个句子压缩成一个固定长度的向量，信息损失严重 |

> **核心文献：** Bengio et al. (1994) 首次系统研究了梯度消失如何阻碍长期依赖的学习。

---

## 2. "Attention is All You Need"

2017年，Google Brain 的 Ashish Vaswani 等人发表了里程碑论文 **"Attention is All You Need"**，提出了完全基于注意力机制的 **Transformer 架构**，彻底革新了 NLP。

> 自此，GPT、BERT、T5 等所有大型语言模型都以 Transformer 为基础。

---

## 3. Step 1：分词与嵌入 (Tokenization & Embedding)

### 3.1 分词策略

| 策略 | 优点 | 缺点 |
|------|------|------|
| **字符级** | 词汇表小 | 序列长，语义弱 |
| **词级** | 语义直觉清晰 | 词汇表巨大，OOV问题 |
| **子词级** (BPE/WordPiece) | 平衡两者 | 最常用（GPT、BERT） |

### 3.2 词嵌入 (Word Embedding)

计算机只接受数字，因此每个 token 需要映射为一个 $d_{\text{model}}$ 维的实数向量：

$$\text{"apple"} \rightarrow \begin{bmatrix} 0.23 \\ -0.15 \\ \vdots \\ 0.67 \end{bmatrix} \in \mathbb{R}^{d_{\text{model}}}$$

**嵌入矩阵是可学习的参数！** 在训练中，词向量会被调整，使语义相近的词在向量空间中距离更近。

```python
import torch.nn as nn

# 词汇表大小 10000，嵌入维度 512
embedding = nn.Embedding(num_embeddings=10000, embedding_dim=512)

# 一个批次的输入（句子中每个 token 的索引）
token_ids = torch.tensor([[1, 423, 8901, 45, 2]])
embedded = embedding(token_ids)  # 形状: (1, 5, 512)
```

---

## 4. Step 2：位置编码 (Positional Encoding)

### 🎓 教学意图

Transformer 与 RNN 不同——它**同时处理所有 token**（并行），因此天然丢失了词序信息。位置编码就是为了向模型注入位置信息。

### 4.1 设计需求

好的位置编码应该满足：
- 每个位置有**唯一**的编码
- 相邻位置的编码**相似**
- 可以**泛化**到训练时未见过的更长序列
- 模型可以**学习**利用这些编码

### 4.2 正弦位置编码（Vaswani et al., 2017）

$$\text{PE}_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$

$$\text{PE}_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$

- $pos$：序列中的位置（0, 1, 2, ...）
- $i$：嵌入维度的索引
- $d_{\text{model}}$：嵌入维度大小（如 512）
- 偶数维度用 $\sin$，奇数维度用 $\cos$

**为什么用正弦/余弦？**

利用三角恒等式：
$$\sin(a + b) = \sin(a)\cos(b) + \cos(a)\sin(b)$$

位置 $pos + k$ 的编码可以表示为位置 $pos$ 编码的**线性变换**，这使模型能够轻松学习相对位置关系。

### 4.3 代码实现

```python
import numpy as np
import matplotlib.pyplot as plt

def get_sinusoidal_encoding(seq_len, d_model):
    pos = np.arange(seq_len)[:, None]        # (seq_len, 1)
    i = np.arange(d_model)[None, :]          # (1, d_model)
    angle_rates = 1 / np.power(10000, (2 * (i // 2)) / d_model)
    angle_rads = pos * angle_rates            # (seq_len, d_model)
    
    pos_encoding = np.zeros(angle_rads.shape)
    pos_encoding[:, 0::2] = np.sin(angle_rads[:, 0::2])  # 偶数维 → sin
    pos_encoding[:, 1::2] = np.cos(angle_rads[:, 1::2])  # 奇数维 → cos
    
    return pos_encoding
```

**最终输入 = 词嵌入向量 + 位置编码向量（逐元素相加）**

---

## 5. Step 3：自注意力机制 (Self-Attention)

### 🎓 教学意图

这是 Transformer 的核心。注意力机制允许**序列中每个词同时关注其他任意位置的词**，"The animal didn't cross the street because it was too tired" 中的 "it" 指代什么？注意力帮助模型做出这种关联。

### 5.1 Query、Key、Value

核心思想来自信息检索：
- **Query (Q)**：当前词"想要查询"的信息
- **Key (K)**：其他词"对外展示"的索引信息
- **Value (V)**：其他词实际包含的信息内容

通过 Q 和 K 的相似度决定"从哪些词获取多少 V"：

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

| 步骤 | 操作 | 说明 |
|------|------|------|
| 1 | $QK^\top$ | 计算所有词对之间的相似度分数 |
| 2 | $/ \sqrt{d_k}$ | **缩放**（防止点积过大导致 softmax 梯度消失） |
| 3 | $\text{softmax}(\cdot)$ | 转化为注意力权重（概率分布） |
| 4 | $\times V$ | 加权求和得到输出 |

> **为什么除以 $\sqrt{d_k}$？**  
> 当 $d_k$ 很大时，点积量级随 $d_k$ 增大，进入 softmax 的极端区域，梯度接近零。除以 $\sqrt{d_k}$ 保持方差稳定。

### 5.2 Q、K、V 是如何得到的？

通过三个独立的线性变换：

$$Q = XW^Q, \quad K = XW^K, \quad V = XW^V$$

其中 $X$ 是输入（词嵌入 + 位置编码），$W^Q, W^K, W^V$ 是**可学习的权重矩阵**。

---

## 6. Step 3（续）：多头注意力 (Multi-Head Attention)

### 🎓 教学意图

单一注意力头只能关注一种类型的关系（如语法、语义、指代）。多头注意力让**不同的"头"并行关注不同类型的关系**。

### 6.1 工作原理

1. 将 Q、K、V 通过不同的线性变换投影到多个子空间
2. 在每个子空间**独立**计算注意力
3. **拼接**所有头的输出
4. 通过一个线性层**融合**

$$\text{head}_i = \text{Attention}(QW_i^Q,\ KW_i^K,\ VW_i^V)$$

$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h) W^O$$

### 6.2 为什么不用一个更大的单头？

> **课堂问题：** 拆成多个头然后拼接，与直接用大矩阵做一次注意力有何区别？

**答：** 多头注意力迫使每个头在**低维子空间**中独立学习，从而捕捉到不同的特征关系（如短程语法、长程语义）。单个大矩阵的注意力容易平均化所有关系，缺乏专业化分工。

---

## 7. Step 4：Add & Norm + 前馈网络 (FFN)

### 7.1 残差连接 + 层归一化

在多头注意力之后，Transformer 应用：

$$\text{Output} = \text{LayerNorm}(\text{Input} + \text{AttentionOutput})$$

**残差连接 (Residual Connection)：** 直接将输入加到注意力输出上，防止梯度消失，允许训练很深的网络（如 GPT-4 有数百层）。

**层归一化 (Layer Normalization)：** 与 Batch Norm 类似，但在**特征维度**（而非 batch 维度）上归一化，更适合 NLP 场景（序列长度不固定）。

### 7.2 位置前馈网络 (FFN)

$$\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$$

- 对序列中每个位置**独立**应用相同的 MLP（共享权重）
- 引入非线性，增强表达能力
- 通常将维度扩展再压缩：$d_{\text{model}} \to 4d_{\text{model}} \to d_{\text{model}}$

**每个 Transformer 块 = 多头注意力 + Add&Norm + FFN + Add&Norm**

---

## 8. Decoder：掩码注意力与交叉注意力

### 8.1 掩码多头注意力 (Masked Multi-Head Attention)

在解码器中，自回归生成时模型**不能看到未来的 token**（否则等于作弊）。

**实现：** 在计算注意力分数时，将未来位置的分数设为 $-\infty$：

$$\text{MaskedAttention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top + M}{\sqrt{d_k}}\right)V$$

掩码矩阵 $M$：
- 允许访问当前及更早的位置：$M_{ij} = 0$（$j \leq i$）
- 屏蔽未来位置：$M_{ij} = -\infty$（$j > i$）

经过 softmax 后，$e^{-\infty} = 0$，未来位置的注意力权重变为 0。

```python
# 生成掩码（下三角矩阵）
seq_len = 5
mask = torch.tril(torch.ones(seq_len, seq_len))
# mask:
# 1 0 0 0 0
# 1 1 0 0 0
# 1 1 1 0 0
# 1 1 1 1 0
# 1 1 1 1 1

# 将 0 替换为 -inf
mask = mask.masked_fill(mask == 0, float('-inf'))
```

### 8.2 交叉注意力 (Cross-Attention)

连接编码器和解码器的关键机制：

- **Q（Queries）**：来自**解码器**的前一层输出
- **K（Keys）和 V（Values）**：来自**编码器**的输出（固定）

$$\text{CrossAttention}(Q_{\text{decoder}},\ K_{\text{encoder}},\ V_{\text{encoder}})$$

**作用：** 让解码器在生成每个词时，都能动态地"查阅"整个输入序列，找到最相关的信息。

---

## 9. 完整 Transformer 架构

```
输入序列
    ↓
Token Embedding + Positional Encoding
    ↓
╔══════════════════════════════╗
║       ENCODER (×N)           ║
║  ┌──────────────────────┐    ║
║  │  Multi-Head Attention│    ║
║  │  + Add & Norm        │    ║
║  ├──────────────────────┤    ║
║  │  Feed-Forward Network│    ║
║  │  + Add & Norm        │    ║
║  └──────────────────────┘    ║
╚══════════════════════════════╝
    ↓  Encoder Outputs (K, V)
╔══════════════════════════════╗
║       DECODER (×N)           ║
║  ┌──────────────────────┐    ║
║  │ Masked Multi-Head    │    ║
║  │ Attention + Add&Norm │    ║
║  ├──────────────────────┤    ║
║  │ Cross-Attention      │    ║ ← 使用 Encoder K, V
║  │ + Add & Norm         │    ║
║  ├──────────────────────┤    ║
║  │ Feed-Forward Network │    ║
║  │ + Add & Norm         │    ║
║  └──────────────────────┘    ║
╚══════════════════════════════╝
    ↓
Linear + Softmax
    ↓
输出概率分布（下一个 token）
```

---

## 10. 训练与推理

### 10.1 训练（Teacher Forcing）

```
输入序列:  ["The", "cat", "sat"]  → Encoder
目标序列:  ["The", "cat", "sat", "on", "the", "mat"]

Decoder 输入（shifted right）: [<SOS>, "The", "cat", "sat", "on", "the"]
Decoder 目标:                  ["The", "cat", "sat", "on", "the", "mat"]
```

损失函数：**交叉熵损失**（每个位置）

$$\mathcal{L} = -\sum_{t=1}^{T} \log p(\text{target}_t \mid \text{previous tokens, context})$$

**Teacher Forcing：** 训练时将**真实目标序列**（而非上一步预测）作为解码器输入，加速收敛。

### 10.2 推理（自回归生成）

```python
# 推理时的自回归生成
generated = [SOS_TOKEN]
while True:
    output = model(src, torch.tensor(generated))
    next_token = output[-1].argmax()   # 贪婪解码
    generated.append(next_token)
    if next_token == EOS_TOKEN:        # 何时停止？遇到终止符
        break
```

**停止条件：**
- 遇到特殊的结束 token（`<EOS>`）
- 达到最大生成长度

---

## 11. 🚀 深化与扩展

### 参数量计算

一个 Transformer 层（$d_{\text{model}} = 512$，$h = 8$ 头）的参数：
- W^Q, W^K, W^V 各 $512 \times 512 = 262144$ 参数
- W^O：同上
- FFN：$512 \times 2048 + 2048 \times 512 = 2097152$ 参数

> 这就是为什么 GPT 有数百亿参数——它有数百层，每层如此多参数。

### Encoder-only vs Decoder-only vs Encoder-Decoder

| 架构 | 代表模型 | 适用场景 |
|------|---------|----------|
| **Encoder-only** | BERT | 文本分类、问答、理解任务 |
| **Decoder-only** | GPT | 文本生成、语言建模 |
| **Enc-Dec** | T5, original Transformer | 翻译、摘要、seq2seq |

### 🧪 实验建议

1. **注意力可视化**：使用 [BertViz](https://github.com/jessevig/bertviz) 可视化 BERT 的注意力头，观察不同头关注什么
2. **位置编码实验**：运行课程代码，绘制位置编码热图，观察不同频率的周期性模式
3. **修改头数**：将 `num_heads` 从 8 改为 2 或 16，观察对模型能力的影响

---

## 12. 总结

```
Transformer 关键组件
│
├── 输入处理
│   ├── Tokenization (字符/词/子词)
│   ├── Token Embedding (可学习)
│   └── Positional Encoding (sin/cos，固定或可学习)
│
├── 注意力机制
│   ├── Self-Attention: Attention(Q,K,V) = softmax(QK^T/√d_k)V
│   ├── Multi-Head Attention: 多个头并行，捕捉不同关系
│   └── Masked Attention: 解码器用，防止看到未来
│
├── Encoder 块 (×N)
│   ├── Multi-Head Self-Attention
│   ├── Add & Norm (残差 + LayerNorm)
│   ├── FFN (两层 MLP)
│   └── Add & Norm
│
├── Decoder 块 (×N)
│   ├── Masked Multi-Head Self-Attention
│   ├── Cross-Attention (Q←Decoder, K/V←Encoder)
│   ├── FFN
│   └── Add & Norm
│
└── 训练/推理
    ├── 训练: Teacher Forcing + CrossEntropyLoss
    └── 推理: 自回归生成（直到 <EOS>）
```

---

## 参考文献

- [1] Bengio, Yoshua, et al. "Learning long-term dependencies with gradient descent is difficult." IEEE Transactions on Neural Networks 5.2 (1994).
- [2] Vaswani, Ashish, et al. "Attention is all you need." NeurIPS 30 (2017). — **必读经典**
- [3] Umar Jamil, "Attention is all you need (Transformer) - Model explanation" - https://www.youtube.com/watch?v=bCz4OMemCcA
- [4] 3Blue1Brown, "Attention in transformers, step-by-step | DL6" - https://www.youtube.com/watch?v=eMlx5fFNoYc — **强烈推荐**

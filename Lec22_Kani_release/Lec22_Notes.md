# Lecture 22 — Transformers I：实战篇
## ECE364 · Programming Methods for Machine Learning

> **Topics:** Tokenization 实战 · Greedy 文本生成 · Logits 解读 · 词嵌入 (GloVe) · 位置编码可视化 · 自注意力可视化 · Multi-Head Attention · Encoder/Decoder 结构 · 训练流程

---

## 🗺️ Overview

| 主题 | 关键词 |
|------|--------|
| 从 RNN 到 Transformer | 速度、梯度消失、无法并行 |
| 分词实操 | `distilgpt2`, BPE, `Ġ` 特殊标记 |
| 推理与文本生成 | Logits, Softmax, Greedy Decoding |
| 词嵌入实操 | GloVe, 词向量类比, 余弦相似度 |
| 位置编码 | Sinusoidal PE, 频率类比, 旋转矩阵 |
| 自注意力可视化 | Q/K/V, 热力图, 注意力矩阵 |
| Multi-Head Attention | 多头并行, 拼接, 参数化 |
| Encoder & Decoder | 残差连接, LayerNorm, FFN, Masked Attention, Cross-Attention |
| 训练 | Teacher Forcing, Cross-Entropy Loss |

---

## 1. 从 RNN 到 Transformer：为什么要改变？

### 🎓 教学意图

课程从 RNN 在语言建模中的局限出发，引出 Transformer 的动机。

**RNN 的三大问题：**

| 问题 | 说明 |
|------|------|
| **速度慢** | 必须顺序处理时间步，无法并行 |
| **梯度消失** | 长序列中 BPTT 梯度指数衰减，难以学习长程依赖 |
| **注意力受限** | 将整个句子压缩为固定向量，信息损失严重 |

> 2017 年，Vaswani 等人在 Google Brain 发表 **"Attention is All You Need"**，提出完全基于注意力机制的 Transformer 架构，彻底取代了 RNN 在序列建模中的主导地位。

---

## 2. 分词（Tokenization）实战

### 🎓 教学意图

分词是 Transformer 的第一步。本讲通过 `distilgpt2` 的实际代码展示了**子词分词 (Subword Tokenization)** 的工作原理。

### 2.1 分词策略回顾

| 策略 | 优点 | 缺点 |
|------|------|------|
| **字符级** | 词汇表极小 | 序列过长、语义薄弱 |
| **词级** | 语义直观 | OOV 问题、词汇表巨大 |
| **子词级** (BPE/WordPiece) | 两者平衡 | 最主流（GPT-2/BERT）|

### 2.2 代码实操

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("distilgpt2")

text = "The quick brown fox"
input_ids = tokenizer.encode(text)        # [464, 2068, 7586, 21831]
tokens = tokenizer.tokenize(text)          # ['The', 'Ġquick', 'Ġbrown', 'Ġfox']
words = [tokenizer.decode([id]) for id in input_ids]  # ['The', ' quick', ' brown', ' fox']
```

**关键观察：**

| 概念 | 说明 |
|------|------|
| Token ≠ Word | 罕见/复杂的词会被拆成多个 token |
| `Ġ` 标记 | GPT-2 用 `Ġ` 表示 token 前的空格（BPE 的特性） |
| 词汇表大小 | `distilgpt2` 的词汇表有 **50257** 个 token |

---

## 3. 推理：从 Logits 到文本生成

### 🎓 教学意图

这一部分手动实现了文本生成的过程，让学生理解"GPT 如何一个字一个字地生成文本"。

### 3.1 Logits 的含义

将 token 序列送入模型后，得到的 logits 形状为 `[batch_size, sequence_length, vocab_size]`：

```python
input_ids = tokenizer.encode("The quick brown fox", return_tensors='pt')
with torch.no_grad():
    outputs = model(input_ids)
    logits = outputs.logits  # shape: (1, 4, 50257)
```

**每个位置 `logits[:, i, :]` 表示：在已知前 $i+1$ 个 token 的条件下，模型对下一个 token 的预测分数。**

> 生成下一个 token 时，我们只关心**最后一个位置** `logits[:, -1, :]` —— 它基于完整上下文做出预测。

### 3.2 贪婪解码 (Greedy Decoding)

```python
def generate_step(model, tokenizer, input_text, device='cpu'):
    input_ids = tokenizer.encode(input_text, return_tensors='pt').to(device)
    with torch.no_grad():
        outputs = model(input_ids)
        logits = outputs.logits
    next_token_logits = logits[:, -1, :].squeeze(0)
    probs = torch.softmax(next_token_logits, dim=-1)

    # Top-k candidates
    top_probs, top_indices = torch.topk(probs, 10)
    top_tokens = [tokenizer.decode(idx.item()) for idx in top_indices]

    # 贪婪选择：选概率最高的
    next_token_id = top_indices[0].unsqueeze(0)
    next_token = tokenizer.decode(next_token_id)
    updated_text = input_text + next_token

    return updated_text, list(zip(top_tokens, top_probs.tolist()))
```

**生成过程示例：**

```
"The meaning of life is" 
→ "to"  (p=0.1513)
→ "be"  (p=0.2613)
→ "understood" (p=0.0404)
→ "as"  (p=0.2249)
→ "a"   (p=0.2281)
```

> **关键洞察：** 贪婪解码每一步都选概率最高的 token。简单直接，但可能错过全局最优序列（这正是 Lec23 Beam Search 要解决的问题）。

### 3.3 多步生成

```python
start_text = "The meaning of life is to"
final_text = generate_n_tokens(model, tokenizer, start_text, n_tokens=20, verbose=False)
# 输出: "The meaning of life is to be understood as a whole, and to be understood as a whole, and to be understood as a"
```

> **注意重复问题：** 小模型（如 distilgpt2）在贪婪解码下容易陷入重复循环。这是 temperature sampling、top-k/top-p 采样等技术的动机。

---

## 4. 词嵌入 (Word Embeddings)

### 🎓 教学意图

通过 GloVe 嵌入的实际代码，展示"词向量"这个核心概念——计算机如何理解"国王"和"王后"的关系。

### 4.1 什么是嵌入？

- **PCA 与 MNIST 类比：** 将 28×28 的图像"嵌入"为二维平面上的点
- **Encoder-Decoder 类比：** 编码器将大图像压缩为小矩阵，本质就是"嵌入"
- **词嵌入：** 将一个词（符号）映射为一个 $d$ 维向量，向量方向编码语义信息

### 4.2 GloVe 嵌入实操

```python
import gensim.downloader
model = gensim.downloader.load("glove-wiki-gigaword-50")  # 50维 GloVe

# 1. 词向量查找
vector = model["tower"]  # 50维向量

# 2. 词向量类比: king - man + woman ≈ queen
result_vector = model["king"] - model["man"] + model["woman"]
similar_words = model.similar_by_vector(result_vector, topn=5)
# [('king', 0.886), ('queen', 0.861), ('daughter', 0.768), ...]

# 3. 余弦相似度
from sklearn.metrics.pairwise import cosine_similarity
# cosine_sim("king", "queen") = 0.784
# cosine_sim("tower", "building") = 0.787
```

> **核心思想：** 好的嵌入使语义相近的词在向量空间中距离更近。更妙的是，**词向量之间的相对关系（如"男性→女性"方向）也具有一致的语义**。

### 4.3 Transformer 中的嵌入矩阵

在 Transformer 中，嵌入矩阵 $E \in \mathbb{R}^{|V| \times d_{\text{model}}}$ 将每个 token ID 映射为一个向量：

$$\text{token\_id} = 42 \quad \Rightarrow \quad \mathbf{e}_{42} = E[42, :] \in \mathbb{R}^{d_{\text{model}}}$$

> 这个嵌入矩阵是**可训练的参数**，在大规模数据上反复优化后，自然学到有意义的语义表示。

---

## 5. 位置编码 (Positional Encoding)

### 🎓 教学意图

Transformer 并行处理所有 token，丢失了词序信息。位置编码是向模型注入位置信息的唯一方式。

### 5.1 设计需求

- 每个位置有**唯一编码**
- 相邻位置的编码**相似**
- 可泛化到训练时未见过的更长序列
- 模型可以**学习利用**这些编码

### 5.2 正弦位置编码

$$\text{PE}_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$

$$\text{PE}_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$

### 5.3 为什么用 sin/cos？——二进制类比

课程用**二进制计数器**来类比：

| | Bit 3 | Bit 2 | Bit 1 | Bit 0 |
|:-:|:----:|:----:|:----:|:----:|
| 0 | 0 | 0 | 0 | 0 |
| 1 | 0 | 0 | 0 | 1 |
| 2 | 0 | 0 | 1 | 0 |
| 3 | 0 | 0 | 1 | 1 |

每个 bit 位以不同的频率翻转。正弦/余弦位置编码本质上做的是同样的事——**每个维度用不同频率的波**来编码位置，从而保证每个位置有唯一的"指纹"。

### 5.4 相对位置的优雅性

利用三角恒等式，可以构造一个**不依赖绝对位置**的线性变换矩阵：

$$M_{\phi, k} = \begin{bmatrix} \cos(\omega_k \phi) & \sin(\omega_k \phi) \\ -\sin(\omega_k \phi) & \cos(\omega_k \phi) \end{bmatrix}$$

使得：

$$M \cdot \begin{bmatrix} \sin(\omega_k t) \\ \cos(\omega_k t) \end{bmatrix} = \begin{bmatrix} \sin(\omega_k (t + \phi)) \\ \cos(\omega_k (t + \phi)) \end{bmatrix}$$

> **关键点：** 位置 $pos + \phi$ 的编码可以由位置 $pos$ 的编码经过一个**确定性线性变换**得到，使模型能轻松学习相对位置关系。这也是为什么同时需要 sin 和 cos 的原因——只有一种三角函数无法构造这样简洁的线性变换。

### 5.5 最终输入

$$\text{模型输入} = \text{Embedding}(x) + \text{PE}(pos)$$

---

## 6. 自注意力 (Self-Attention) 可视化

### 🎓 教学意图

通过实际模型的注意力热力图，直观理解"哪个词在关注哪个词"。

### 6.1 Scaled Dot-Product Attention

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

| 步骤 | 操作 | 说明 |
|------|------|------|
| 1 | $QK^\top$ | 计算所有词对之间的相似度 |
| 2 | $/ \sqrt{d_k}$ | 缩放，防止 softmax 梯度消失 |
| 3 | $\text{softmax}$ | 转化为注意力权重（概率分布） |
| 4 | $\times V$ | 加权求和得到输出 |

### 6.2 注意力可视化代码

```python
from transformers import AutoTokenizer, AutoModel
import torch
import seaborn as sns

tokenizer = AutoTokenizer.from_pretrained("nreimers/MiniLM-L6-H384-uncased")
model = AutoModel.from_pretrained("nreimers/MiniLM-L6-H384-uncased",
                                   output_attentions=True)

text = "The studious student graduated with honors."
inputs = tokenizer(text, return_tensors="pt")
outputs = model(**inputs, output_attentions=True)

# 选择第 0 层、第 0 个头
attention_matrix = outputs.attentions[0][0, 0].detach().cpu().numpy()
tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
# 绘制热力图...
```

**注意力矩阵的关键观察：**
- 对角线值通常最大（每个词最关注自己）
- `[CLS]` 和 `[SEP]` 是特殊 token（详见 Lec23）
- 不同的头关注不同的关系模式

---

## 7. 多头注意力 (Multi-Head Attention)

### 🎓 教学意图

解释为什么需要多个注意力头，而不是一个更大的单头。

### 7.1 公式

$$\text{head}_i = \text{Attention}(QW_i^Q,\ KW_i^K,\ VW_i^V)$$

$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h) W^O$$

### 7.2 为什么不用单个大矩阵？

> **课堂思考题：** 拆成多头再拼接，和直接用大矩阵做一次注意力有什么区别？

**答：** 多头机制迫使每个头在**低维子空间**中独立学习，从而专业化捕捉不同关系（如短程语法、长程语义、指代关系等）。单个大矩阵容易将所有关系平均化，丧失多样性。

**示例（来自原论文）：** 在 "The animal didn't cross the street because it was too tired" 中，不同的头会分别关注：
- "it" ↔ "animal"（指代关系）
- "cross" ↔ "street"（动宾关系）
- 相邻词之间的局部关系

---

## 8. Encoder 完整结构：Add & Norm + FFN

### 8.1 残差连接 + 层归一化

$$\text{Output} = \text{LayerNorm}(\text{Input} + \text{MultiHeadAttention(Input)})$$

**残差连接：** 直接将输入加到注意力输出上，解决深层网络的梯度消失问题。

**层归一化：** 在特征维度上归一化（与 BatchNorm 不同），更适合变长序列。

### 8.2 位置前馈网络 (FFN)

$$\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$$

- 对每个位置**独立**应用（共享权重）
- 维度变化：$d_{\text{model}} \to 4d_{\text{model}} \to d_{\text{model}}$（先扩展后压缩）
- 引入非线性，增强表达能力

**一个 Encoder 块 = 多头注意力 → Add&Norm → FFN → Add&Norm**

---

## 9. Decoder：掩码注意力与交叉注意力

### 9.1 掩码多头注意力 (Masked Multi-Head Attention)

**目的：** 在自回归生成中，模型**不能看到未来的 token**（否则是作弊）。

$$\text{MaskedAttention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top + M}{\sqrt{d_k}}\right)V$$

掩码矩阵 $M$：允许位置 $M_{ij} = 0$（$j \leq i$），屏蔽未来 $M_{ij} = -\infty$（$j > i$）。

```python
# 可视化 GPT-2 的 causal attention
model = AutoModelForCausalLM.from_pretrained("distilgpt2", output_attentions=True)
text = "The studious student graduated with honors."
inputs = tokenizer(text, return_tensors="pt")
outputs = model(**inputs, output_attentions=True)
# attention_matrix 是一个下三角矩阵：未来位置权重为 0
```

**观察：** 在 GPT-2 的注意力热力图中，上三角区域全部为 0，这就是 causal mask 的效果。

### 9.2 交叉注意力 (Cross-Attention)

连接 Encoder 和 Decoder 的桥梁：

- **Q** ← Decoder 的输出
- **K, V** ← Encoder 的输出（固定不变）

$$\text{CrossAttention}(Q_{\text{dec}},\ K_{\text{enc}},\ V_{\text{enc}})$$

> **作用：** 让 Decoder 在生成每个词时，都能查阅完整的输入序列，找到最相关的信息。例如在翻译任务中，生成"猫"时会关注源句中的"cat"。

---

## 10. 训练流程

### 10.1 核心步骤

| 步骤 | 操作 | 说明 |
|------|------|------|
| 1 | **输入准备** | Encoder 接收源序列，Decoder 接收右移的目标序列（Teacher Forcing） |
| 2 | **前向传播** | Encoder → 隐藏状态；Decoder → 逐 token 预测 |
| 3 | **损失计算** | 对每个位置计算 Cross-Entropy Loss |
| 4 | **反向传播** | 计算所有参数的梯度 |
| 5 | **参数更新** | 使用 Adam 优化器更新权重 |

$$\mathcal{L} = -\sum_{t=1}^{T} \log p(\text{target}_t \mid \text{context})$$

### 10.2 Teacher Forcing

训练时，Decoder 的输入是**真实的目标序列**（而非自己上一步的预测）：

```
Decoder 输入: [<SOS>, "The", "cat", "sat", "on", "the"]
Decoder 目标: ["The", "cat", "sat", "on", "the", "mat"]
```

> **好处：** 训练更稳定、收敛更快。**坏处：** 训练和推理时的分布不一致（exposure bias）。

---

## 11. 完整架构回顾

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
║  │ Cross-Attention      │    ║ ← K, V 来自 Encoder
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

## 12. 🚀 深化与扩展

### 🧠 深入思考

1. **Greedy vs 全局最优：** 贪婪解码每步选最优，但可能错过全局最优序列。Lec23 将介绍 Beam Search 解决这个问题。
2. **模型规模：** `distilgpt2` 只有 6 层、768 维嵌入。GPT-4 有数百层、数千维嵌入，参数量差异达数千倍。
3. **词嵌入的上下文性：** GloVe 是**静态嵌入**（同一词永远同一向量），而 Transformer 的嵌入是**上下文相关的**（同一词在不同句子中向量不同）。

### 🧪 实验建议

1. **修改 prompt：** 试试不同的起始文本（如 "Once upon a time"），观察 distilgpt2 的生成风格
2. **词向量实验：** 在 GloVe 中尝试其他类比关系，如 `Paris - France + Japan ≈ Tokyo`
3. **注意力头对比：** 可视化不同层、不同头的注意力矩阵，观察它们关注模式的差异

---

## 参考文献

- [1] Bengio, Yoshua, et al. "Learning long-term dependencies with gradient descent is difficult." IEEE Transactions on Neural Networks 5.2 (1994).
- [2] Vaswani, Ashish, et al. "Attention is all you need." NeurIPS 30 (2017). — **必读经典**
- [3] Umar Jamil, "Attention is all you need (Transformer) - Model explanation" - https://www.youtube.com/watch?v=bCz4OMemCcA
- [4] 3Blue1Brown, "Attention in transformers, step-by-step | DL6" - https://www.youtube.com/watch?v=eMlx5fFNoYc — **强烈推荐**

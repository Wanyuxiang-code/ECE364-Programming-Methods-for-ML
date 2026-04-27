# Lecture 23 — Transformers II：Beam Search, 特殊 Token 与 BERT/GPT
## ECE364 · Programming Methods for Machine Learning

> **Topics:** Beam Search · 特殊 Token · 双向性 · 多层 Transformer · BERT（MLM + NSP） · GPT（Decoder-Only） · 模型架构对比

---

## 🗺️ Overview

| 主题 | 关键词 |
|------|--------|
| Beam Search | 树搜索、Top-k 保留、全局最优 |
| 特殊 Token | `[CLS]`, `[SEP]`, `[MASK]`, `[PAD]`, `[BOS]`, `[EOS]` |
| 多层 Transformer | 层堆叠、类比 Stacked RNN |
| 双向性 | 编码器双向注意力、解码器因果掩码 |
| BERT | Encoder-Only, MLM, NSP, 双向上下文 |
| GPT | Decoder-Only, Causal Masking, 自回归生成 |
| 模型对比 | BERT vs GPT vs T5 |

---

## 1. 语言生成进阶：Beam Search

### 🎓 教学意图

上一讲中，我们用**贪婪解码 (Greedy Decoding)** 生成文本——每步只选概率最高的 token。但贪婪不一定全局最优。Beam Search 通过在每步保留多个候选路径，大幅提升生成质量。

### 1.1 贪婪解码的问题

想象文本生成是一棵搜索树：

```
        [根]
       / | \
      A   B   C      (step 1: 每个 token 是一个分支)
     /|\ /|\ /|\
    ...  ...  ...     (step 2: 继续展开)
```

贪婪解码在每一步只保留一条路径（概率最高的），但全局概率最高的路径可能经过某一步的"第二优"token。

> **类比：** 下棋时只看一步的最优走法，往往不是整盘棋的最优策略。

### 1.2 Beam Search 原理

**核心思想：** 在每一步保留 **top-$k$** 个最优候选（$k$ 称为 beam width），展开所有候选后再取 top-$k$。

| 步骤 | 操作 |
|------|------|
| 初始化 | 从根节点出发，beam = [(0.0, 输入序列)] |
| 每一步 | 对当前 beam 中的**每个**候选，计算下一步所有 token 的 log-probability |
| 扩展 | 将旧 log-prob + 新 log-prob 作为候选分数 |
| 筛选 | 从所有候选中保留分数最高的 $k$ 个 |
| 终止 | 重复直到达到最大长度 |

### 1.3 手动实现

```python
import torch
import heapq

def beam_search_generate(model, tokenizer, input_text, beam_width=3, max_length=20):
    model.eval()
    input_ids = tokenizer.encode(input_text, return_tensors='pt')
    beams = [(0.0, input_ids)]  # (累积 log-prob, token序列)

    for step in range(max_length):
        new_beams = []
        for log_prob_sum, beam_ids in beams:
            with torch.no_grad():
                outputs = model(beam_ids)
                logits = outputs.logits
            next_token_logits = logits[:, -1, :]
            probs = torch.log_softmax(next_token_logits, dim=-1)
            topk_log_probs, topk_indices = torch.topk(probs, beam_width)

            for i in range(beam_width):
                new_token_id = topk_indices[0, i].unsqueeze(0).unsqueeze(0)
                new_log_prob = topk_log_probs[0, i].item()
                new_beam_ids = torch.cat([beam_ids, new_token_id], dim=1)
                new_beams.append((log_prob_sum + new_log_prob, new_beam_ids))

        # 只保留 top-k
        beams = heapq.nlargest(beam_width, new_beams, key=lambda x: x[0])

    return [(tokenizer.decode(ids[0], skip_special_tokens=True), score)
            for score, ids in beams]
```

### 1.4 生成效果对比

```
输入: "The meaning of life is to"

Beam Search (beam_width=3):
  Beam 1: "...to be able to live in harmony with the..." (log_prob=-12.88)
  Beam 2: "...to be able to be able to live..."           (log_prob=-13.20)
  Beam 3: "...to be able to live in a world..."            (log_prob=-13.34)
```

对比贪婪解码的结果（"...to be understood as a whole, and to be understood as a whole..."），Beam Search 生成了**更自然、更多样**的文本。

### 1.5 使用 HuggingFace 内置接口

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
model = AutoModelForCausalLM.from_pretrained("distilgpt2")

input_ids = tokenizer.encode("The meaning of life is to", return_tensors="pt")
beam_output = model.generate(
    input_ids,
    max_length=10,
    num_beams=3,
    early_stopping=True,
    num_return_sequences=3
)

for i, output in enumerate(beam_output):
    text = tokenizer.decode(output, skip_special_tokens=True)
    print(f"Beam {i+1}: {text!r}")
```

输出：
```
Beam 1: 'The meaning of life is to be able to be'
Beam 2: 'The meaning of life is to be able to live'
Beam 3: 'The meaning of life is to be understood as a'
```

> **实践建议：** 实际工程中直接使用 `model.generate()` 即可，它已经封装了 beam search、top-k sampling、temperature 等多种策略。

---

## 2. 特殊 Token (Special Tokens)

### 🎓 教学意图

理解 `[CLS]`、`[SEP]` 等特殊 token 的意义——它们不是文字内容，而是模型架构的"控制信号"。

### 2.1 BERT 的特殊 Token

```python
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("nreimers/MiniLM-L6-H384-uncased")

text = "The studious student graduated with honors."
inputs = tokenizer(text, add_special_tokens=True)
tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"])
# ['[CLS]', 'the', 'studio', '##us', 'student', 'graduated', 'with', 'honors', '.', '[SEP]']
```

### 2.2 `[CLS]` 和 `[SEP]` 详解

| Token | 全称 | 含义 |
|-------|------|------|
| `[CLS]` | **Classification** | 添加在序列**开头**，其最终隐藏状态用作**整个句子的表示** |
| `[SEP]` | **Separator** | 用于**分隔**不同段落/句子，也标记单个句子的**结束** |

**为什么 `[CLS]` 总在开头但仍需要显式存在？**

| 原因 | 说明 |
|------|------|
| **训练灵活性** | `[CLS]` 有自己的 embedding，参与所有层的计算，不是"硬编码" |
| **汇聚层** | `[CLS]` 的最终隐藏状态被送入分类头（MLP/线性层） |
| **注意力参与** | `[CLS]` 参与自注意力，能"关注"所有其他 token，成为信息的**汇聚点** |
| **多段输入** | `[CLS] SentA [SEP] SentB [SEP]` 格式需要 `[CLS]` 来明确汇聚位置 |
| **预训练/微调** | 统一的 `[CLS]` 接口使同一模型可灵活适配不同下游任务 |

> **本质：** `[CLS]` 有自己的 embedding → 产生自己的隐藏状态 → 通过注意力动态与所有词交互 → 模型**学会**让它成为"摘要向量"。

### 2.3 不同模型的特殊 Token

| 模型 | 特殊 Token |
|------|-----------|
| **BERT** | `[CLS]`, `[SEP]`, `[PAD]`, `[MASK]`, `[UNK]` |
| **RoBERTa** | `<s>`, `</s>`, `<pad>`, `<mask>`, `<unk>` |
| **GPT-2** | 默认无显式特殊 token（可用 `<\|bos\|>`, `<\|eos\|>`, `<\|pad\|>`） |
| **T5** | `<pad>`, `<extra_id_N>` 掩码 token |

### 2.4 完整特殊 Token 一览

| Token | 含义 | 用途 |
|-------|------|------|
| `[CLS]` | 分类 token | 汇聚句子表示，用于分类任务 |
| `[SEP]` | 分隔 token | 分隔句子对或标记句子结束 |
| `[PAD]` | 填充 token | 将 batch 中不同长度的序列对齐 |
| `[MASK]` | 掩码 token | BERT 训练时隐藏 token 以预测 |
| `[BOS]` | 句子开始 | 解码器模型（如 GPT）标记生成起点 |
| `[EOS]` | 句子结束 | 标记序列终止 |
| `[UNK]` | 未知 token | 遇到词汇表外的词时使用 |

> **核心理解：** 特殊 token **赋予模型多任务训练的能力**——同一架构通过不同特殊 token 的组合，可以完成分类、翻译、问答等各种任务。

---

## 3. Transformer 的层堆叠

### 🎓 教学意图

类比 Stacked RNN，Transformer 也可以堆叠多层。每一层的输出成为下一层的输入，逐渐提取更高级的语义特征。

### 3.1 从 Stacked RNN 到多层 Transformer

**Stacked RNN：**
```
Input → RNN Layer 1 → RNN Layer 2 → ... → RNN Layer N → Output
```

**多层 Transformer：**
```
Input → [MHA + FFN] × 1 → [MHA + FFN] × 2 → ... → [MHA + FFN] × N → Output
```

| 层级 | 关注的特征 |
|------|-----------|
| 浅层 | 局部语法、词形关系 |
| 中层 | 短语结构、句法关系 |
| 深层 | 长程语义、抽象概念 |

> **示例：** `distilgpt2` 有 6 层、12 个注意力头。BERT-base 有 12 层。GPT-3 有 96 层。

```python
print(f"层数: {len(model.transformer.h)}")        # 6
print(f"每层注意力头数: {model.config.n_head}")     # 12
```

---

## 4. 双向性 (Bidirectionality)

### 🎓 教学意图

区分"所有 Transformer 都是双向的吗？"——答案取决于是否使用因果掩码。

### 4.1 编码器 vs 解码器的注意力方向

| 架构 | 注意力方向 | 说明 |
|------|-----------|------|
| **Encoder** (BERT) | **双向** | 每个 token 可以同时关注左边和右边的所有 token |
| **Decoder** (GPT) | **单向（因果）** | 每个 token 只能关注自己和前面的 token |

> **关键区分：** 原始 Transformer 架构中，编码器确实使用双向注意力。但 GPT 这类 Decoder-Only 模型通过 **causal mask** 限制了注意力方向，使其变成单向。

### 4.2 双向注意力的优势

回忆 Bidirectional RNN：前向和后向各走一遍，拼接输出。

Transformer 的编码器天然实现了"双向"——**自注意力本身就允许每个位置关注序列中任意其他位置**（包括前后），不需要额外的"反向"通道。

> **这就是 BERT 名字中 "Bidirectional" 的含义——编码器的每个 token 都能看到完整的上下文。**

---

## 5. BERT：双向编码表示

### 🎓 教学意图

BERT 是 Encoder-Only 架构的代表，通过两个预训练任务（MLM + NSP）学习深度双向语言表示，是理解"预训练-微调"范式的关键。

### 5.1 架构特点

| 特性 | 说明 |
|------|------|
| **Encoder-Only** | 没有 Decoder，一次性处理整个序列 |
| **双向注意力** | 每个 token 同时关注左右上下文 |
| **不生成文本** | 不能像 GPT 那样逐 token 生成 |
| **输出** | 为每个 token 生成上下文相关的嵌入向量 |

### 5.2 预训练任务一：掩码语言建模 (Masked Language Modeling, MLM)

**目标：** 利用**双向上下文**预测被遮蔽的 token。

**策略：** 随机选择 15% 的 token：
- 80% → 替换为 `[MASK]`
- 10% → 替换为**随机 token**
- 10% → **保持不变**

```
输入:  "The quick brown [MASK] jumps over the lazy dog."
目标:  "fox"
```

**损失函数：** 仅对被掩码位置计算 Cross-Entropy Loss。

> **为什么 10% 用随机词、10% 不变？** 纯 `[MASK]` 会造成训练与微调的分布不一致（微调时没有 `[MASK]`）。混合策略让模型学会"不确定哪些词被修改了"，增强鲁棒性。

```python
from transformers import BertTokenizer, BertForPreTraining, DataCollatorForLanguageModeling

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertForPreTraining.from_pretrained("bert-base-uncased")

# MLM 策略
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=True,
    mlm_probability=0.15  # 15% 的 token 被遮蔽
)
```

### 5.3 预训练任务二：下一句预测 (Next Sentence Prediction, NSP)

**目标：** 判断句子 B 是否是句子 A 的真正下一句。

| 情况 | 标签 | 概率 |
|------|------|------|
| B 是 A 的真实下一句 | `IsNext` | 50% |
| B 是随机采样的句子 | `NotNext` | 50% |

```
Sentence A: "He went to the store."
Sentence B: "He bought milk."         → IsNext
Sentence B: "The Eiffel Tower is in Paris." → NotNext
```

**输入格式：**
```
[CLS] Sentence A [SEP] Sentence B [SEP]
```

**损失函数：** 对 `[CLS]` 的隐藏状态做二分类（Binary Cross-Entropy）。

> **NSP 的争议：** 后续研究（如 RoBERTa）发现 NSP 对下游任务帮助有限，甚至可能有害。RoBERTa 直接取消了 NSP，只保留 MLM。

### 5.4 BERT 的输入组成

BERT 的输入 = **Token Embedding** + **Segment Embedding** + **Position Embedding**

| 组件 | 说明 |
|------|------|
| **Token Embedding** | 词/子词的嵌入向量 |
| **Segment Embedding** | 区分句子 A 和句子 B（只有两种取值） |
| **Position Embedding** | 位置信息（BERT 使用**可学习的**位置嵌入，而非正弦编码） |

---

## 6. GPT：通用生成预训练

### 🎓 教学意图

GPT 是 Decoder-Only 架构的代表，与 BERT 形成鲜明对比——一个擅长理解，一个擅长生成。

### 6.1 架构特点

| 特性 | 说明 |
|------|------|
| **Decoder-Only** | 只使用 Transformer 的解码器部分 |
| **因果掩码** | 不能关注未来 token，只能看到过去和当前 |
| **自回归** | 逐 token 生成，每步基于之前所有 token |
| **无编码器** | 不适合分类或句子对任务 |

### 6.2 GPT vs BERT 的根本区别

```
BERT（双向编码器）:
  "The [MASK] brown fox" → 同时利用左右上下文预测 "quick"
  
GPT（因果解码器）:
  "The" → "quick" → "brown" → "fox" → ...
  每一步只能看到前面的词
```

> **直觉：** BERT 像做完形填空——看到整篇文章后填空。GPT 像写作文——只能基于已写内容继续写。

### 6.3 为什么 GPT 仍然强大？

虽然 GPT 无法利用双向上下文，但：
- 足够大的模型 + 足够多的数据 = 能力涌现 (Emergence)
- 自回归是最自然的生成方式
- 通过 prompt engineering 可以解决许多理解任务

---

## 7. 模型架构全景对比

| 模型 | Encoder | Decoder | 适用场景 |
|------|---------|---------|----------|
| **BERT** | ✅ | ❌ | 理解任务：分类、问答、NER |
| **GPT** | ❌ | ✅ | 生成任务：文本生成、对话、代码 |
| **T5** | ✅ | ✅ | Seq2Seq：翻译、摘要、问答 |

### 更详细的对比

| 维度 | BERT | GPT |
|------|------|-----|
| **注意力** | 双向（全可见） | 单向（因果掩码） |
| **预训练** | MLM + NSP | 自回归语言建模 |
| **输出** | 每个 token 的上下文嵌入 | 下一个 token 的概率分布 |
| **微调方式** | 在 `[CLS]` 输出上加分类头 | Few-shot / prompt / 微调 |
| **典型用途** | 情感分析、实体识别、问答 | 文本续写、对话、代码生成 |

---

## 8. 🚀 深化与扩展

### 🧠 深入思考

1. **Beam Search 的 beam width 权衡：** beam width 越大，搜索越接近穷举，生成质量越高，但计算量指数增长。实践中 3-10 是常见范围。

2. **MLM 的 80-10-10 策略：** 这个看似随意的比例经过精心设计——80% 的 `[MASK]` 提供足够的训练信号；10% 随机替换防止模型只学"修复 [MASK]"；10% 不变让模型学会"已有的词也可能需要理解"。

3. **Encoder-Only vs Decoder-Only 之争：** 近年来，Decoder-Only 模型（GPT 系列）凭借 scaling law 在各种任务上赶超了 Encoder-Only 模型。但在特定下游任务（如语义相似度、序列标注）上，BERT 系仍有优势。

4. **特殊 Token 的灵活性：** T5 将所有任务统一为 "text-to-text" 格式，用特殊前缀（如 "translate English to French:"）替代传统特殊 token，是一种优雅的范式简化。

### 🧪 实验建议

1. **Beam Search 探索：** 修改 `beam_width` 为 1, 3, 5, 10，对比生成文本的质量和多样性
2. **MLM 实验：** 用 `pipeline('fill-mask', model='bert-base-uncased')` 手动测试 `[MASK]` 预测，观察 BERT 如何利用双向上下文
3. **注意力可视化对比：** 分别可视化 BERT 和 GPT-2 的注意力矩阵，观察双向 vs 单向的差异

```python
from transformers import pipeline

# BERT 完形填空
unmasker = pipeline('fill-mask', model='bert-base-uncased')
results = unmasker("The capital of France is [MASK].")
# [{'token_str': 'paris', 'score': 0.98}, ...]
```

---

## 9. 总结

```
Transformers II 关键概念
│
├── 解码策略
│   ├── Greedy Decoding: 每步选概率最高的 token（简单但非最优）
│   └── Beam Search: 每步保留 top-k 候选（更优但更慢）
│
├── 特殊 Token
│   ├── [CLS]: 句子分类的汇聚点
│   ├── [SEP]: 分隔多段输入
│   ├── [MASK]: BERT 预训练的核心
│   └── [PAD], [BOS], [EOS], [UNK]: 控制/对齐
│
├── 模型架构
│   ├── Encoder-Only (BERT)
│   │   ├── 双向注意力
│   │   ├── 预训练: MLM + NSP
│   │   └── 适合: 理解任务
│   │
│   ├── Decoder-Only (GPT)
│   │   ├── 因果掩码（单向）
│   │   ├── 预训练: 自回归语言建模
│   │   └── 适合: 生成任务
│   │
│   └── Encoder-Decoder (T5)
│       ├── 编码器双向 + 解码器单向
│       └── 适合: 翻译、摘要等 Seq2Seq 任务
│
└── 关键洞察
    ├── 双向性: 编码器天然双向，解码器通过 causal mask 限制为单向
    ├── 层堆叠: 浅层→语法, 深层→语义
    └── 特殊 Token: 赋予同一架构多任务能力
```

---

## 参考文献

- [1] Alammar, J. "The Illustrated BERT, ELMo, and co." - https://jalammar.github.io/illustrated-bert/ — **强烈推荐**
- [2] Devlin, Jacob, et al. "BERT: Pre-training of deep bidirectional transformers for language understanding." NAACL 2019.
- [3] Wolfe, C. "Decoder-Only Transformers: The Workhorse of Generative LLMs" - https://cameronrwolfe.substack.com/p/decoder-only-transformers-the-workhorse
- [4] Elhage, N. et al. "A Mathematical Framework for Transformer Circuits" - https://transformer-circuits.pub/2021/framework/index.html
- [5] Alammar, J. "The Illustrated Transformer" - https://jalammar.github.io/illustrated-transformer/

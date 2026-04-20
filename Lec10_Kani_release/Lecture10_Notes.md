# Lecture 10 - 多分类逻辑回归

> **ECE364 - Programming Methods for Machine Learning**  
> **讲师**: Nickvash Kani

---

## 📋 本节概要

| 主题 | 核心内容 |
|------|----------|
| **二元损失函数回顾** | 线性回归、逻辑回归 + MSE、逻辑回归 + 交叉熵 |
| **交叉熵损失深入** | 为什么交叉熵比平方误差更适合分类 |
| **多分类问题引入** | 从二元到多类——现实世界的需求 |
| **One-vs-Rest 策略** | 用二元分类器解决多分类问题 |
| **Softmax 回归** | Softmax 函数与多分类概率建模 |
| **多分类交叉熵损失** | 负对数似然的多分类推广 |
| **PyTorch 代码演进** | 从手动实现到 `torch.nn.Module` 的逐步重构 |

---

## 1. 二元损失（代价）函数回顾

### 🎓 教学目标
系统对比三种用于二元分类的损失函数组合，理解各自的优劣，为引入多分类做铺垫。

### 1.1 符号约定

- 数据集 $\mathcal{D} = \{(x^{(i)}, y^{(i)})\}$
- 标签 $t^{(i)} \in \{0, 1, \dots, C-1\}$
- 对于二元分类：$t^{(i)} \in \{0, 1\}$

### 1.2 方案一：线性回归 + 平方误差

$$
y = \mathbf{w}^T \mathbf{x} + b
$$

$$
\mathcal{L}_{SE}(y, t) = \frac{1}{2}(y - t)^2
$$

**做法**：直接用线性回归来拟合 $\{0, 1\}$ 标签，然后在 $y = 0.5$ 处做阈值判定。

**问题**：线性回归**惩罚高置信度的正确预测**！当模型非常确定一个正样本是正类（$y \gg 1$）时，$(y - 1)^2$ 反而产生很大的损失。这与分类的目标完全矛盾。

> ⚠️ **反直觉陷阱**：线性回归"讨厌"高置信度的正确预测——它希望所有预测值都尽量靠近 0 或 1，而不是"越确定越好"。

### 1.3 方案二：逻辑函数 + 平方误差

用 Sigmoid 函数将线性输出压缩到 $[0, 1]$：

$$
z = \mathbf{w}^T \mathbf{x} + b
$$

$$
y = \sigma(z) = \frac{1}{1 + e^{-z}}
$$

$$
\mathcal{L}_{SE}(y, t) = \frac{1}{2}(y - t)^2
$$

**改进**：输出现在是概率范围 $[0, 1]$。

**但仍有问题**：**梯度信号消失 (vanishing gradient signal)**。

$$
\frac{d\mathcal{L}}{dz} = (y - t) \cdot \sigma(z) \cdot (1 - \sigma(z))
$$

当预测严重错误时（例如 $t = 1$ 但 $z \ll 0$）：
- $(y - t) \approx -1$（误差大）
- $\sigma(z) \approx 0$（Sigmoid 饱和区）
- $\sigma(z)(1 - \sigma(z)) \approx 0$（Sigmoid 导数趋近 0）

> 🧠 **关键问题**：梯度下降中，小梯度意味着小步长。但如果预测**严重错误**，难道不应该迈大步纠正吗？Sigmoid 的饱和特性导致梯度信号在最需要的时候反而消失了！

### 1.4 方案三：逻辑函数 + 交叉熵损失 ✅

**交叉熵损失** (Cross-Entropy Loss) 完美解决了上述问题：

$$
z = \mathbf{w}^T \mathbf{x} + b, \quad y = \sigma(z)
$$

$$
\mathcal{L}_{CE}(y, t) = \begin{cases}
-\log y, & \text{if } t = 1 \\
-\log(1 - y), & \text{if } t = 0
\end{cases}
$$

统一写法：

$$
\boxed{\mathcal{L}_{CE}(y, t) = -t \log y - (1 - t) \log(1 - y)}
$$

**为什么交叉熵更好？**

| 场景 | 平方误差梯度 | 交叉熵梯度 |
|------|-------------|-----------|
| 预测正确且置信高 | 小（✅ 合理） | 小（✅ 合理） |
| 预测错误且置信高 | **小**（❌ 不合理！） | **大**（✅ 合理！） |
| 预测接近决策边界 | 中等 | 中等 |

> 💡 **直觉理解**：交叉熵损失有一种"惩罚胡说八道"的性质——如果你声称 99% 是正类但实际是负类，你会受到极大惩罚。这与概率论中的信息论观点一致。

> 🚀 **现实类比**：如同 2016 年美国大选预测——声称 99% 信心的预测者比 90% 信心的预测者，在预测错误时应该受到更大的惩罚。交叉熵捕捉了这种直觉。

### 1.5 交叉熵的代码实现

```python
import numpy as np
import matplotlib.pyplot as plt

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# 交叉熵损失
def cross_entropy_loss(z, t):
    s = sigmoid(z)
    epsilon = 1e-15  # 防止 log(0)
    s = np.clip(s, epsilon, 1 - epsilon)
    return -(t * np.log(s) + (1 - t) * np.log(1 - s))

z_values = np.linspace(-6, 6, 400)
L_pos = cross_entropy_loss(z_values, t=1)  # 当 t=1 时
L_neg = cross_entropy_loss(z_values, t=0)  # 当 t=0 时

plt.plot(z_values, L_pos, 'b', label='CE (t=1)')
plt.plot(z_values, L_neg, 'r', label='CE (t=0)')
```

> 🧠 **代码要点**：`np.clip(s, epsilon, 1-epsilon)` 是一个常见的数值稳定性技巧，防止 $\log(0)$ 产生 `-inf`。

---

## 2. 多分类问题

### 🎓 教学目标
理解为什么需要从二元分类扩展到多分类，掌握两种基本策略：One-vs-Rest 和 Softmax 回归。

### 2.1 动机：现实世界的分类

二元分类（$t \in \{0, 1\}$）很有用，但现实中大量分类问题有**多个类别**：

- 🐱🐶🐰 动物种类识别
- 🚗🚌🏍️ 车辆类型分类
- A/B/C/D/F 成绩等级预测
- 0-9 手写数字识别

当 $C > 2$ 时，二元分类器怎么办？

---

## 3. One-vs-Rest (OvR) 策略

### 🎓 教学目标
理解用多个二元分类器解决多分类问题的基本策略及其局限性。

### 3.1 核心思想

对每个类别 $k$，训练一个二元分类器 $f_k(x; w)$：
- **正类**：属于类 $k$ 的样本
- **负类**：**不属于**类 $k$ 的所有其他样本

最终预测：

$$
\hat{y} = \arg\max_k f_k(x; w)
$$

### 3.2 示例：三类问题

| 分类器 | 正类 | 负类 |
|--------|------|------|
| $f_1(x)$ | 三角形 ▲ | 叉号 ✕ 和 圆圈 ○ |
| $f_2(x)$ | 叉号 ✕ | 三角形 ▲ 和 圆圈 ○ |
| $f_3(x)$ | 圆圈 ○ | 三角形 ▲ 和 叉号 ✕ |

### 3.3 代码实现

```python
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import make_classification

# 生成三分类合成数据
X, y = make_classification(n_samples=300, n_features=2,
                           n_classes=3, n_clusters_per_class=1,
                           n_redundant=0, random_state=42)

X_train_tensor = torch.tensor(X, dtype=torch.float32)
y_train_tensor = torch.tensor(y, dtype=torch.long)

# 定义二元分类器
class BinaryClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 1)
    def forward(self, x):
        return torch.sigmoid(self.linear(x))

# 训练三个 One-vs-Rest 分类器
models = []
for class_idx in range(3):
    model = BinaryClassifier()
    criterion = nn.BCELoss()
    optimizer = optim.SGD(model.parameters(), lr=0.1)
    
    # 将当前类设为正类，其余为负类
    y_binary = (y_train_tensor == class_idx).float().unsqueeze(1)
    
    for epoch in range(1000):
        optimizer.zero_grad()
        outputs = model(X_train_tensor)
        loss = criterion(outputs, y_binary)
        loss.backward()
        optimizer.step()
    
    models.append(model)

# 预测：选择概率最高的分类器
predictions = np.zeros((len(X), 3))
for k, model in enumerate(models):
    predictions[:, k] = model(X_train_tensor).detach().numpy().ravel()
final_pred = np.argmax(predictions, axis=1)
```

### 3.4 OvR 的局限性

❌ **扩展性差**：如果有 1000 个类别，需要训练 1000 个独立分类器！

❌ **概率不一致**：三个分类器的输出概率**不保证加和为 1**，甚至可能出现所有分类器都输出低概率的"无人区"。

❌ **训练不平衡**：每个分类器都面临严重的类别不平衡（1 类 vs. 其余所有类）。

> 🧠 **核心问题**：OvR 是一种"凑合"方案——用旧工具（二元分类器）解决新问题。我们需要一个**原生支持多分类**的模型。

---

## 4. Softmax 回归（多分类逻辑回归）

### 🎓 教学目标
掌握 Softmax 函数的定义与性质，理解它如何将逻辑回归自然推广到多分类场景。

### 4.1 从 Sigmoid 到 Softmax

回顾二元逻辑回归的 Sigmoid：

$$
\sigma(z) = \frac{e^z}{1 + e^z} = \frac{1}{1 + e^{-z}}
$$

在二元情况下，我们只需要**一个**概率，因为 $P(y=1|x) + P(y=0|x) = 1$。

对于**多分类**（$C$ 个类别），我们需要满足：

1. **非负性**：$p(Y = y | x) \geq 0, \quad \forall y \in \{0, \dots, C-1\}$
2. **归一化**：$\sum_{y=0}^{C-1} p(Y = y | x) = 1$

### 4.2 Softmax 函数

Softmax 将 $C$ 个实数值**逻辑值 (logits)** 转化为一个合法的概率分布：

$$
\boxed{\text{softmax}(\mathbf{v})_c = \frac{e^{v_c}}{\sum_{j=0}^{C-1} e^{v_j}}, \quad c = 0, 1, \dots, C-1}
$$

写成向量形式：

$$
\text{softmax}(\mathbf{v}) = \frac{1}{\sum_{c=0}^{C-1} e^{v_c}} \begin{bmatrix} e^{v_0} \\ e^{v_1} \\ \vdots \\ e^{v_{C-1}} \end{bmatrix}
$$

> 💡 **Softmax 的名字**：它是 $\max$ 函数的"平滑版本"——最大的 logit 对应最大的概率，但不是硬性的 0/1，而是"软"的概率分配。

### 4.3 多分类概率模型

每个类别 $c$ 都有自己的权重向量 $w_c$：

$$
\boxed{p(Y = t | x) = \frac{\exp(w_t^T x)}{\sum_{c=0}^{C-1} \exp(w_c^T x)}}
$$

输入 $w_c^T x$ 称为 **logits（逻辑值）**。

> 🧠 **注意**：与二元逻辑回归只有一个权重向量不同，多分类逻辑回归的每个类别都有独立的权重向量。

### 4.4 Softmax 与 Sigmoid 的关系

当 $C = 2$ 时，Softmax 退化为 Sigmoid：

$$
\frac{e^{w_1^T x}}{e^{w_0^T x} + e^{w_1^T x}} = \frac{1}{1 + e^{-(w_1 - w_0)^T x}} = \sigma((w_1 - w_0)^T x)
$$

所以 Sigmoid 只是 Softmax 的**特例**！

---

## 5. 多分类交叉熵损失

### 🎓 教学目标
推导多分类场景下的负对数似然损失函数，并理解其数学结构如何引导高效的矩阵实现。

### 5.1 从极大似然到损失函数

沿用极大似然的思路：

$$
\text{loss}(x, t; w) = \min_w \sum_{(x^{(i)}, t^{(i)}) \in \mathcal{D}} -\log p(t | x)
$$

### 5.2 代入 Softmax 模型

$$
\begin{aligned}
\mathcal{L} &= \sum_{i} -\log \frac{\exp(w_{t^{(i)}}^T x)}{\sum_{c=0}^{C-1} \exp(w_c^T x)} \\
&= \sum_{i} -\left[\log \exp(w_{t^{(i)}}^T x) - \log \sum_{c=0}^{C-1} \exp(w_c^T x)\right] \\
&= \sum_{i} \left[\underbrace{-w_{t^{(i)}}^T x}_{\text{正确类别的得分（越大越好）}} + \underbrace{\log \sum_{c=0}^{C-1} \exp(w_c^T x)}_{\text{所有类别得分的 LogSumExp}}\right]
\end{aligned}
$$

### 5.3 损失函数的直觉

$$
\boxed{\mathcal{L} = \sum_{i} \left(-w_{t^{(i)}}^T x^{(i)} + \text{LogSumExp}(w_0^T x^{(i)}, \dots, w_{C-1}^T x^{(i)})\right)}
$$

这个损失函数做的两件事：

1. **第一项** $-w_{t^{(i)}}^T x$：鼓励正确类别的 logit 变大
2. **第二项** $\text{LogSumExp}$：惩罚所有类别的 logit 都大（相当于一种正则化）

> 🧠 **LogSumExp 是 max 的平滑近似**：$\text{LogSumExp}(v_0, \dots, v_{C-1}) \approx \max(v_0, \dots, v_{C-1})$。所以损失函数大致在鼓励：正确类别的得分应该远比最大的错误类别得分高。

### 5.4 矩阵形式

将所有类别的权重向量排成矩阵：

$$
W = \begin{bmatrix} | & & | \\ w_0 & \dots & w_{C-1} \\ | & & | \end{bmatrix} \in \mathbb{R}^{D \times C}
$$

则所有样本的 logits 可以通过矩阵乘法一次计算：

$$
\text{logits} = W^T X \in \mathbb{R}^{C \times N}
$$

---

## 6. 代码实现：从手动到 PyTorch

### 🎓 教学目标
通过逐步重构的过程，理解 PyTorch 的 `nn.Module`、`CrossEntropyLoss`、`torch.optim` 的设计理念和使用方式。

### 6.1 数据准备

```python
import torch

# 生成三类一维数据
x0 = torch.cat([
    torch.randn((100,)) - 1,   # 类别 0，中心在 -1
    torch.randn((100,)) + 1,   # 类别 1，中心在 +1
    torch.randn((100,)) + 3    # 类别 2，中心在 +3
], dim=0)

y = torch.cat([
    torch.zeros((100,), dtype=torch.int8),   # 类别 0
    torch.ones((100,), dtype=torch.int8),    # 类别 1
    2 * torch.ones((100,), dtype=torch.int8) # 类别 2
], dim=0)
```

### 6.2 版本 1：完全手动实现

```python
W0 = torch.randn((2, 3))  # 2维输入（含bias）× 3类

# 构造输入矩阵（含1列偏置）
X = torch.cat([x0.unsqueeze(0),
               torch.ones_like(x0).unsqueeze(0)], dim=0)

def objfun(X, y, W):
    logits = W.t() @ X  # shape: [C, N]
    # 第一项：取正确类别的 logit
    firstterm = -torch.gather(logits, dim=0,
                              index=y.view(1, -1).to(torch.int64))
    # 第二项：LogSumExp
    secondterm = torch.logsumexp(logits, dim=0, keepdim=True)
    return torch.mean(firstterm + secondterm)

# 训练
w = W0.clone()
w.requires_grad = True
alpha = 1.0
optimizer = torch.optim.SGD([w], lr=alpha)

for iter in range(200):
    optimizer.zero_grad()
    f = objfun(X, y, w)
    f.backward()
    optimizer.step()
```

> 🧠 **代码解析**：
> - `torch.gather` 从 logits 矩阵中提取正确类别对应的值——实现 $w_{t^{(i)}}^T x$
> - `torch.logsumexp` 以数值稳定的方式计算 $\log \sum \exp(\cdot)$——避免溢出或下溢
> - 最终损失是两项之和的**均值**

### 6.3 版本 2：使用 `torch.nn.CrossEntropyLoss`

```python
def LinearNetFun(X, W):
    logits = W.t() @ X
    return logits.t()  # 转置为 [N, C] 格式

w = W0.clone()
w.requires_grad = True
loss_fn = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.SGD([w], lr=1.0)

for iter in range(200):
    optimizer.zero_grad()
    f = loss_fn(LinearNetFun(X, w), y.to(torch.long))
    f.backward()
    optimizer.step()
```

> 💡 **PyTorch 的 `CrossEntropyLoss`** 内部做了三件事：
> 1. 计算 Softmax
> 2. 取对数
> 3. 计算负对数似然
>
> 它的输入是 **logits**（未经 Softmax 的原始得分），而不是概率！这是一个常见的混淆点。

$$
\text{CrossEntropyLoss}(x, \text{class}) = -\log \frac{\exp(x[\text{class}])}{\sum_j \exp(x[j])}
$$

### 6.4 版本 3：使用 `torch.nn.Module`（无 bias）

```python
class OurNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(2, 3, bias=False)
    
    def forward(self, x):
        return self.fc1(x.t())

net1 = OurNet()
net1.fc1.weight.data = W0.t().data.clone()

optimizer = torch.optim.SGD(net1.parameters(), lr=1.0)
loss_fn = torch.nn.CrossEntropyLoss()

for iter in range(200):
    optimizer.zero_grad()
    f = loss_fn(net1(X), y.to(torch.long))
    f.backward()
    optimizer.step()
```

> 🧠 **为什么用 `nn.Module`？**
> - 自动管理所有参数（不用手动跟踪）
> - `net.parameters()` 自动收集所有可学习参数
> - 为构建更复杂的网络（多层、多分支）奠定基础

### 6.5 版本 4：使用 `torch.nn.Module`（含 bias） ✅

```python
class OurNet2(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(1, 3, bias=True)
    
    def forward(self, x):
        return self.fc1(x)

net2 = OurNet2()
```

**关键改进**：不再需要手动在输入中添加一列 1！`nn.Linear(1, 3, bias=True)` 自动处理偏置项。

> 💡 **代码演进总结**：
> | 版本 | 特点 | 代码量 |
> |------|------|--------|
> | V1 | 完全手写损失函数 | 多 |
> | V2 | 用 `CrossEntropyLoss` | 中 |
> | V3 | 用 `nn.Module` 管理参数 | 少 |
> | V4 | 用 `bias=True` 替代手动 1 | 最少 |

### 6.6 可视化 Softmax 概率

```python
xaxis = torch.linspace(-5, 5, 100)
Xxaxis = torch.cat([xaxis.unsqueeze(0),
                    torch.ones_like(xaxis).unsqueeze(0)], dim=0)
logits = w.detach().t() @ Xxaxis
probs = torch.nn.functional.softmax(logits, dim=0)

plt.plot(xaxis, probs.t())
plt.xlabel('x_0')
plt.ylabel('p(y|x)')
plt.legend(['C = 0', 'C = 1', 'C = 2'])
```

可视化结果显示三条概率曲线：
- 在 $x \approx -1$ 处，$p(C=0|x)$ 最高
- 在 $x \approx 1$ 处，$p(C=1|x)$ 最高
- 在 $x \approx 3$ 处，$p(C=2|x)$ 最高
- 三条曲线在任意 $x$ 处的概率**加和为 1**

> 🧠 **验证 Softmax 的正确性**：概率曲线的形状与数据分布一致——三个高斯分布的中心分别在 $-1, 1, 3$，模型学到的决策边界合理。

---

## 7. 四个版本的对比与收敛验证

### 7.1 结果一致性

四个版本都收敛到**相同的权重**，验证了代码的正确性。这说明 PyTorch 的高级 API（`CrossEntropyLoss`、`nn.Module`）与手动实现在数学上完全等价。

### 7.2 为什么要重构？

| 关注点 | 手动实现 | PyTorch API |
|--------|---------|-------------|
| **正确性** | 容易出错 | 经过验证 |
| **可读性** | 公式即代码 | 更简洁 |
| **扩展性** | 难以扩展到深层网络 | 容易堆叠层 |
| **数值稳定性** | 需要自己处理 | 内部已优化 |
| **GPU 支持** | 需要手动迁移 | `.to(device)` |

> 🚀 **工业实践**：在生产中几乎没有人手动实现 Softmax 交叉熵损失。`torch.nn.CrossEntropyLoss` 内部使用了 LogSumExp 技巧来保证数值稳定性，这比朴素实现要安全得多。

---

## 8. 总结与展望

### ✅ 本讲要点

1. **三种二元损失对比**：线性 MSE（有缺陷）→ Logistic MSE（梯度消失）→ Logistic 交叉熵（✅ 最佳）
2. **交叉熵损失**对错误的高置信度预测施加更强的惩罚
3. **One-vs-Rest** 可以用二元分类器解决多分类，但扩展性差
4. **Softmax 函数**将 logits 转化为归一化概率分布
5. **多分类交叉熵** = 负对数似然，是 Softmax 回归的标准损失
6. **PyTorch `nn.Module`** 极大简化了模型定义和参数管理
7. **`CrossEntropyLoss`** 接受 logits 作为输入，内部处理 Softmax

### 🔮 预告

> 下一讲将深入介绍 PyTorch 的 `nn` 模块和优化器，学习如何更规范地构建训练循环！

### 🧪 建议实验

1. 修改数据集中类别的数量（从 3 变为 5），观察权重矩阵和概率曲线的变化
2. 比较手动实现和 `CrossEntropyLoss` 在数值不稳定情况下的表现（尝试极端的 logit 值）
3. 将 1D 问题扩展为 2D，绘制决策边界的等高线图
4. **挑战**：尝试用 `nn.Module` 实现一个带 Softmax 输出的两层神经网络

---

## 📚 关键术语表

| 英文 | 中文 | 定义 |
|------|------|------|
| Cross-Entropy Loss | 交叉熵损失 | $-t\log y - (1-t)\log(1-y)$，分类的标准损失 |
| Gradient Signal | 梯度信号 | 梯度的大小，决定了参数更新的幅度 |
| Vanishing Gradient | 梯度消失 | 梯度趋近 0，导致训练停滞 |
| One-vs-Rest (OvR) | 一对剩余 | 用多个二元分类器解决多分类的策略 |
| Softmax | Softmax 函数 | 将 logits 映射为概率分布的函数 |
| Logits | 逻辑值 | Softmax 之前的原始得分值 |
| LogSumExp | 对数和指数 | $\log\sum\exp(\cdot)$，数值稳定的计算技巧 |
| nn.Module | 神经网络模块 | PyTorch 中模型的基类 |
| nn.Linear | 线性层 | 实现 $y = xW^T + b$ 的层 |
| CrossEntropyLoss | 交叉熵损失函数 | PyTorch 中的多分类损失（含 Softmax） |
| torch.gather | 张量索引 | 按索引从张量中提取特定元素 |

## 📖 参考资料

1. Roger Grosse CSC321 lectures - https://www.cs.toronto.edu/~rgrosse/courses/csc321_2018/
2. Shuiwang Ji Notes, "Logistic Regression: From Binary to Multi-class" - https://people.tamu.edu/~sji/classes/LR.pdf

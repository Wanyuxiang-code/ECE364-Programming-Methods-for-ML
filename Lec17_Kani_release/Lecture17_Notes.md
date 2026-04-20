# Lecture 17 - 主成分分析 (Principal Component Analysis)

> **ECE364 - Programming Methods for Machine Learning**  
> **讲师**: Nickvash Kani

---

## 📋 本节概要

| 主题 | 核心内容 |
|------|----------|
| **降维的动机** | 维度灾难、过拟合、计算效率、噪声去除、可视化 |
| **投影直觉** | 好的投影向量 vs 坏的投影向量 |
| **数学预备知识** | 矩阵微积分、特征值/特征向量、拉格朗日乘子法 |
| **PCA 推导** | 从方差最大化到特征值分解 |
| **PCA 完整流程** | 5 步操作：规范化→协方差矩阵→特征分解→选取→投影 |
| **PyTorch 实现** | `torch.pca_lowrank` 函数 |
| **PCA 应用** | MNIST 可视化、特征向量可视化 |

---

## 1. 为什么需要降维？

### 🎓 教学目标
理解降维的五大动机——从理论到实践，认识到高维数据带来的挑战。

### 1.1 五大动机

| 动机 | 解释 | 例子 |
|------|------|------|
| **1. 维度灾难** | 维度增加 → 数据变稀疏 → 距离度量失效 | 高维空间中"最近邻"可能其实很远 |
| **2. 避免过拟合** | 维度太多 → 模型容易拟合噪声 | 100 个样本、10000 个特征 |
| **3. 计算效率** | 维度降低 → 训练更快 | One-hot编码17万英语单词 → 17万维向量！ |
| **4. 噪声去除** | 只保留重要维度 → 过滤掉噪声 | 传感器数据中的随机噪声 |
| **5. 可视化** | 人类只能看2D/3D → 需要降到低维 | t-SNE、PCA 可视化 CNN 特征 |

> 🧠 **上一节的联系**：回忆 Lecture 16 中的 one-hot 编码——仅仅英文字母就有 57 维。如果换成英语单词（约 17 万个在使用中的词），one-hot 向量将是 170,000 维！降维变得至关重要。

### 1.2 Karpathy 的 CNN 嵌入可视化

Andrej Karpathy 曾将 CNN 学到的图像特征（高维嵌入向量）用降维方法投影到 2D 平面，令人惊讶的是：**视觉上相似的图像在 2D 平面上也聚集在一起**。这说明 CNN 确实学到了有意义的特征表示，而降维让我们能够"看到"这些高维表示。

---

## 2. 投影的直觉

### 🎓 教学目标
通过可视化实验建立直觉——**好的投影保留数据的关键结构特征，坏的投影丢失信息**。

### 2.1 实验设置

生成两个 2D 高斯分布的数据簇：

```python
import numpy as np

np.random.seed(42)
mean1 = [-2.0, -2.0]
mean2 = [2.0, 2.0]
cov = [[1, 0.8], [0.8, 1]]  # 注意正相关

X1 = np.random.multivariate_normal(mean1, cov, 40)
X2 = np.random.multivariate_normal(mean2, cov, 40)
X = np.vstack((X1, X2))  # 共 80 个样本
```

数据有两个特点：
1. 两个簇沿 $(1,1)$ 方向分离
2. 数据在 $(1,1)$ 方向上有高相关性（协方差矩阵的非对角元素 $= 0.8$）

### 2.2 好的投影 vs 坏的投影

**好的投影向量** $(1, 1)$：

- 投影到该方向后，两个簇的数据点**清晰分开**
- 投影后的方差**大** → 保留了数据的主要变化特征

**坏的投影向量** $(1, -1)$：

- 投影到该方向后，两个簇的数据点**混在一起**
- 投影后的方差**小** → 丢失了关键的区分信息

> 💡 **核心发现**：投影的质量可以用**投影后数据的方差**来衡量。方差越大 → 保留的信息越多 → 越好的投影。

### 2.3 两种等价的视角

观察投影的好坏，可以从两个角度理解：

1. **最大化方差 (Max Variance)**：好的投影面向数据方差最大的方向
2. **最小化重构误差 (Min Reconstruction Error)**：好的投影使得从低维表示重构原始数据的误差最小

> 🧠 **关键定理**：这两个目标是**等价的**——它们推导出完全相同的降维方法，即 PCA。

---

## 3. 数学预备知识

### 🎓 教学目标
回顾 PCA 推导所需的三个数学工具：矩阵微积分、特征值/特征向量、拉格朗日乘子法。

### 3.1 矩阵微积分回顾

两个重要的矩阵微积分结果：

**1. 二次型的导数**：

$$
\frac{\partial x^T x}{\partial x} = 2x
$$

**2. 向量求和的导数**：

$$
y = \text{sum}(x) = \sum_{i=1}^n x_i
$$

$$
\frac{\partial y}{\partial x} = \left[\frac{\partial y}{\partial x_1}, \frac{\partial y}{\partial x_2}, \ldots, \frac{\partial y}{\partial x_n}\right] = [1, 1, \ldots, 1] = \vec{1}^T
$$

### 3.2 特征值与特征向量

对于方阵 $A$，如果存在非零向量 $v$ 和标量 $\lambda$ 使得：

$$
\boxed{Av = \lambda v}
$$

则 $v$ 是**特征向量 (eigenvector)**，$\lambda$ 是对应的**特征值 (eigenvalue)**。

**几何直觉**：矩阵 $A$ 作用于特征向量 $v$ 时，只改变其**长度**（缩放 $\lambda$ 倍），不改变其**方向**。

**求解步骤**：
1. 从 $Av = \lambda v$ 得到 $(A - \lambda I)v = 0$
2. 非平凡解要求 $\det(A - \lambda I) = 0$ → 解出特征值 $\lambda$
3. 将每个 $\lambda$ 代入 $(A - \lambda I)v = 0$ → 解出特征向量 $v$

```python
# NumPy 一行搞定
eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
```

### 3.3 拉格朗日乘子法 (Lagrange Multipliers)

**目的**：在**等式约束**条件下求函数的极值。

**方法**：
- 目标函数 $f(x, y, \ldots)$，约束 $g(x, y, \ldots) = 0$
- 构造**拉格朗日函数**：

$$
L(x, y, \ldots, \lambda) = f(x, y, \ldots) - \lambda \cdot g(x, y, \ldots)
$$

- 对所有变量（包括 $\lambda$）的偏导数置零：

$$
\frac{\partial L}{\partial x} = 0, \quad \frac{\partial L}{\partial y} = 0, \quad \frac{\partial L}{\partial \lambda} = 0
$$

**几何直觉**：在最优点处，目标函数和约束函数的梯度**平行**：$\nabla f = \lambda \nabla g$

**例子**：最小化 $f(x,y) = x^2 + y^2$，约束 $x + y = 1$

$$
L(x, y, \lambda) = x^2 + y^2 - \lambda(x + y - 1)
$$

---

## 4. PCA 推导：从方差最大化到特征值分解

### 🎓 教学目标
通过严格的数学推导，理解 PCA 的核心结论——**最优投影方向就是协方差矩阵的特征向量**。

### 4.1 投影的数学描述

**设定**：
- 数据点 $x^{(n)} \in \mathbb{R}^D$（$D$ 维）
- 目标：投影到 $M$ 维（$M < D$）
- 投影向量 $w_1, w_2, \ldots, w_M \in \mathbb{R}^D$，需满足：
  - **单位长度**：$\|w_m\| = 1$
  - **正交**：$w_i^T w_j = 0, \quad \forall i \neq j$

每个数据点投影到第 $m$ 个维度：

$$
z_m^{(n)} = w_m^T x^{(n)}
$$

投影到所有 $M$ 个维度：

$$
z^{(n)} = W^T x^{(n)}
$$

其中投影矩阵为：

$$
W = \begin{bmatrix}
\vdots & \vdots & & \vdots \\
w_1 & w_2 & \cdots & w_M \\
\vdots & \vdots & & \vdots
\end{bmatrix}_{D \times M}
$$

### 4.2 重构

从低维表示 $z^{(n)} \in \mathbb{R}^M$ 可以近似重构原始数据：

$$
\hat{x}^{(n)} = W z^{(n)}
$$

当 $M = D$ 时，重构是精确的；当 $M < D$ 时，存在信息损失。

### 4.3 方差最大化推导 ⭐

**目标**：找到投影方向 $w_i$ 使得投影后的方差最大。

**假设**：数据已零均值化（$\bar{x} = 0$）→ 投影后的均值也为零（$\bar{z}_i = 0$）。

**Step 1**：投影后的方差：

$$
\begin{aligned}
\hat{\sigma}_{z_i}^2 &= \frac{1}{N}\sum_{n=1}^N (z_i^{(n)} - \bar{z}_i)^2 \\
&= \frac{1}{N}\sum_{n=1}^N (w_i^T x^{(n)})^2 \\
&= \frac{1}{N}\sum_{n=1}^N (w_i^T x^{(n)})(w_i^T x^{(n)})^T \\
&= w_i^T \underbrace{\left[\frac{1}{N}\sum_{n=1}^N x^{(n)}(x^{(n)})^T\right]}_{\text{协方差矩阵 } \Sigma} w_i \\
&= w_i^T \Sigma w_i
\end{aligned}
$$

> 🧠 **关键步骤**：因为数据已经零均值化，方括号内正好就是**协方差矩阵** $\Sigma$。

**Step 2**：加入约束 $\|w_i\|^2 = 1$，使用拉格朗日乘子法：

$$
J(w_i, \lambda) = -w_i^T \Sigma w_i + \lambda(w_i^T w_i - 1)
$$

**Step 3**：对 $w_i$ 求导并令其为零：

$$
\frac{\partial J}{\partial w_i} = -2\Sigma w_i + 2\lambda w_i = 0
$$

$$
\boxed{\Sigma w_i = \lambda w_i}
$$

> 🎉 **这就是特征值方程！** $w_i$ 是协方差矩阵 $\Sigma$ 的**特征向量**，$\lambda$ 是对应的**特征值**。

**Step 4**：方差等于特征值：

$$
\hat{\sigma}_{z_i}^2 = w_i^T \Sigma w_i = w_i^T (\lambda w_i) = \lambda w_i^T w_i = \lambda
$$

> 💡 **核心结论**：
> - 最优投影方向 = 协方差矩阵的**特征向量**
> - 投影后的方差 = 对应的**特征值**
> - 因此，选择**最大特征值**对应的特征向量，就能得到**方差最大**的投影方向

---

## 5. PCA 完整流程

### 🎓 教学目标
掌握 PCA 的五步操作流程——从原始数据到降维结果。

### 5.1 Step 1：数据零均值化

确保数据均值为零：

$$
\tilde{X} = \begin{bmatrix}
| & & | \\
x^{(1)} - \mu & \cdots & x^{(N)} - \mu \\
| & & |
\end{bmatrix}
\quad \text{其中} \quad \mu = \frac{1}{N}\sum_{i=1}^N x^{(i)}
$$

```python
mean = np.mean(X, axis=0)    # 计算每个特征的均值
X_norm = X - mean             # 减去均值
```

> 💡 **与 Batch Normalization 的联系**：这一步和上一节讲的 BatchNorm 中的 $Z_c - \mu_c$ 是同样的思想——将数据中心化。

### 5.2 Step 2：计算协方差矩阵

$$
\Sigma = \frac{1}{N}\sum_{n=1}^N x^{(n)}(x^{(n)})^T = \frac{1}{N}X^T X
$$

```python
# 手动计算
cov_matrix_manual = (1.0 / N) * X_norm.T @ X_norm

# 或使用 NumPy
cov_matrix = np.cov(X_norm, rowvar=False)
```

> 🧠 **矩阵形状**：如果数据 $X \in \mathbb{R}^{N \times D}$，则协方差矩阵 $\Sigma \in \mathbb{R}^{D \times D}$。对于 MNIST（$D = 784$），这是一个 $784 \times 784$ 的矩阵。

### 5.3 Step 3：计算特征值和特征向量

$$
\Sigma v = \lambda v
$$

```python
eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)

for idx, ev in enumerate(eigenvalues):
    print(f"λ = {ev}: v = {eigenvectors[:, idx]}")
```

### 5.4 Step 4：选择前 $M$ 个最大特征值对应的特征向量

```python
# 找到最大特征值的索引
max_index = np.argmax(eigenvalues)
principal_component = eigenvectors[:, max_index]

print(f"选择 λ = {eigenvalues[max_index]}, 对应 v = {eigenvectors[:, max_index]}")
```

> 💡 **选择多少个成分？**  
> - 常用方法：选择累计方差贡献率达到 95% 的前 $M$ 个成分  
> - 公式：$\frac{\sum_{i=1}^M \lambda_i}{\sum_{i=1}^D \lambda_i} \geq 0.95$

### 5.5 Step 5：投影到低维空间

$$
z^{(n)} = W^T x^{(n)}
$$

```python
# 投影到主成分方向
projected_data = X_norm @ principal_component  # (N,) 如果只选1个成分
```

### 5.6 完整流程图

```mermaid
graph LR
    A["原始数据<br>X ∈ R^(N×D)"] --> B["Step 1<br>零均值化"]
    B --> C["Step 2<br>协方差矩阵 Σ"]
    C --> D["Step 3<br>特征值分解"]
    D --> E["Step 4<br>选前 M 个"]
    E --> F["Step 5<br>投影 z = W^T x"]
    F --> G["降维数据<br>Z ∈ R^(N×M)"]
```

---

## 6. PyTorch 实现

### 🎓 教学目标
学会使用 PyTorch 的 `torch.pca_lowrank` 函数快速执行 PCA，无需手动计算。

### 6.1 `torch.pca_lowrank` 函数

```python
import torch

U, S, V = torch.pca_lowrank(torch.tensor(X), q=1, center=True)
```

**参数**：
- `X`：输入数据张量
- `q`：要提取的主成分数量
- `center=True`：自动进行零均值化

**返回值**（来自 SVD 分解）：
- `U`：左奇异向量矩阵
- `S`：奇异值向量
- `V`：右奇异向量矩阵 → **列向量就是主成分方向**

```python
# 提取第一个主成分
principal_component = V[:, 0]

# 投影数据
X_projected = X @ V  # 投影到所有 q 个主成分
```

### 6.2 PCA 与 SVD 的关系

`torch.pca_lowrank` 内部使用**奇异值分解 (SVD)** 来计算 PCA。

对于零均值化的数据矩阵 $\tilde{X} \in \mathbb{R}^{N \times D}$：

$$
\tilde{X} = U S V^T
$$

协方差矩阵：

$$
\Sigma = \frac{1}{N}\tilde{X}^T\tilde{X} = \frac{1}{N}V S^2 V^T
$$

因此 $V$ 的列向量就是 $\Sigma$ 的特征向量，$\frac{S^2}{N}$ 就是对应的特征值。

> 💡 **为什么用 SVD 而不是直接特征值分解？** SVD 在数值上更稳定，尤其是对于大规模和高维数据。

---

## 7. PCA 应用：MNIST 可视化

### 🎓 教学目标
通过 MNIST 手写数字数据集的实例，直观看到 PCA 降维的威力和特征向量的几何含义。

### 7.1 MNIST 数据投影到 2D

将 784 维（$28 \times 28$）的手写数字图像降到 2 维：

```python
import torch
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

# 加载 MNIST 数据
transform = transforms.Compose([transforms.ToTensor()])
train_dataset = torchvision.datasets.MNIST(root='./data', train=True,
                                            download=True, transform=transform)

# 每个数字类别取 50 个样本
num_samples_per_class = 50
selected_images = []
selected_labels = []
count = {i: 0 for i in range(10)}

for img, label in train_dataset:
    if count[label] < num_samples_per_class:
        selected_images.append(img)
        selected_labels.append(label)
        count[label] += 1
    if all(c >= num_samples_per_class for c in count.values()):
        break

# 展平为 784 维向量
X = torch.stack([img.view(-1) for img in selected_images])  # (500, 784)
y = torch.tensor(selected_labels)

# PCA 降到 2 维
U, S, V = torch.pca_lowrank(X, q=2)
X_pca = X @ V  # (500, 2)

# 可视化
plt.figure(figsize=(8, 6))
cmap = plt.cm.get_cmap('tab10', 10)
for digit in range(10):
    idx = (y.numpy() == digit)
    plt.scatter(X_pca[idx, 0].numpy(), X_pca[idx, 1].numpy(),
                c=[cmap(digit)], alpha=0.7, label=str(digit))
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("MNIST PCA Projection (50 Samples per Digit)")
plt.legend(title="Digit")
plt.show()
```

> 🧠 **观察结果**：
> - 784 维 → 2 维，损失了大量信息，但**不同数字的簇仍然基本可区分**！
> - 某些数字（如 0 和 1）分得很开，因为它们形状差异大
> - 某些数字（如 4 和 9）有重叠，因为它们形状相似

### 7.2 特征向量的可视化

特征向量本身也是 784 维的向量——可以 reshape 成 $28 \times 28$ 的图像来可视化！

#### 7.2.1 按类别的特征向量

对每个数字类别分别做 PCA，提取前 5 个主成分并可视化：

```python
from matplotlib.colors import LinearSegmentedColormap

# 自定义颜色映射：黄色(负) → 白色(零) → 蓝色(正)
custom_cmap = LinearSegmentedColormap.from_list(
    "custom_cmap", ["yellow", "white", "blue"]
)

classes = [4, 5, 8]  # 选择几个有趣的类别

for c in classes:
    # 提取该类的所有图像
    images = data_by_class[c]  # (N, 28, 28)
    X = images.view(N, -1)     # (N, 784)

    # PCA → 前 5 个主成分
    U, S, V = torch.pca_lowrank(X, q=5, center=True)
    eigvec_images = [v.reshape(28, 28) for v in V.t()]

    # 可视化
    # 第1列：均值图像（灰度）
    # 第2-6列：前5个特征向量（黄-白-蓝颜色映射）
```

> 💡 **特征向量的含义**：
> - **均值图像**：该类数字的"平均外观"
> - **第1个特征向量**：捕捉了该类**变化最大的方向**——比如数字 "4" 的横杠角度变化
> - **后续特征向量**：捕捉逐渐变小的变化模式
> - 蓝色区域 = 正权重，黄色区域 = 负权重 → 表示在该方向上，哪些像素增加、哪些减少

#### 7.2.2 全局特征向量

对整个 MNIST 训练集（60,000 张图像）做 PCA，提取前 24 个主成分：

```python
# 使用全部训练数据
global_images = mnist.data.float() / 255.0  # (60000, 28, 28)
X_global = global_images.view(60000, -1)     # (60000, 784)

# 提取前 24 个主成分
U, S, V = torch.pca_lowrank(X_global, q=24, center=True)
eigvec_images = [v.reshape(28, 28) for v in V.t()]

# 在 4×6 网格中可视化 24 个特征向量
```

> 🧠 **观察**：
> - 前几个特征向量看起来像"笔画的变化模式"
> - 越往后的特征向量越"嘈杂"，因为它们捕捉的方差越来越小
> - 这些特征向量构成了手写数字的一组**正交"基"**——任何数字图像都可以用这些基的线性组合来近似

---

## 8. 总结

### ✅ 核心知识点

```mermaid
graph TD
    A["降维的需求<br>维度灾难/效率/噪声"] --> B["投影直觉<br>方差最大化 ≡ 误差最小化"]
    B --> C["PCA 推导"]
    C --> C1["协方差矩阵 Σ"]
    C --> C2["特征值分解<br>Σw = λw"]
    C --> C3["结论: 特征向量<br>= 最优投影方向"]
    C --> D["PCA 5步流程"]
    D --> D1["1. 零均值化"]
    D --> D2["2. 协方差矩阵"]
    D --> D3["3. 特征分解"]
    D --> D4["4. 选前M个"]
    D --> D5["5. 投影 z = W^T x"]
    D --> E["PyTorch<br>torch.pca_lowrank"]
    E --> F["应用: MNIST<br>降维可视化"]
```

### 📝 关键公式

| 公式 | 含义 | 用途 |
|------|------|------|
| $z_m^{(n)} = w_m^T x^{(n)}$ | 投影到第 $m$ 个主成分 | 降维 |
| $\hat{x}^{(n)} = W z^{(n)}$ | 从低维重构 | 重构 |
| $\hat{\sigma}_{z_i}^2 = w_i^T \Sigma w_i$ | 投影后的方差 | 方差计算 |
| $\Sigma w_i = \lambda w_i$ | 特征值方程 | PCA 核心 |
| $\hat{\sigma}_{z_i}^2 = \lambda$ | 方差 = 特征值 | 选择成分 |
| $\Sigma = \frac{1}{N}X^TX$ | 协方差矩阵 | 数据统计 |

### 📘 PCA 各步骤对应的 Python 代码

| 步骤 | NumPy 方法 | PyTorch 方法 |
|------|-----------|-------------|
| 零均值化 | `X - np.mean(X, axis=0)` | `center=True` 参数自动处理 |
| 协方差矩阵 | `np.cov(X, rowvar=False)` | 内部由 SVD 处理 |
| 特征分解 | `np.linalg.eig(cov)` | `torch.pca_lowrank(X, q=M)` |
| 选择成分 | `np.argmax(eigenvalues)` | 自动按大小排序 |
| 投影 | `X @ eigvecs[:, :M]` | `X @ V` |

### 📖 关键术语速查表

| 英文 | 中文 | 要点 |
|------|------|------|
| Dimensionality Reduction | 降维 | 从 $D$ 维降到 $M$ 维 ($M < D$) |
| Principal Component Analysis (PCA) | 主成分分析 | 基于特征值的线性降维 |
| Principal Component | 主成分 | 协方差矩阵的特征向量 |
| Covariance Matrix ($\Sigma$) | 协方差矩阵 | 描述特征间的线性相关性 |
| Eigenvalue ($\lambda$) | 特征值 | 投影后方差的大小 |
| Eigenvector ($v$) | 特征向量 | 最优投影方向 |
| Singular Value Decomposition (SVD) | 奇异值分解 | PCA 的数值稳定实现方法 |
| Projection | 投影 | 高维点到低维空间的映射 |
| Reconstruction | 重构 | 从低维表示恢复高维数据 |
| Lagrange Multiplier | 拉格朗日乘子 | 带约束优化的数学工具 |
| Curse of Dimensionality | 维度灾难 | 高维空间中数据稀疏、距离失效 |
| Variance | 方差 | PCA 最大化的目标 |
| Zero Mean / Centering | 零均值化 | PCA 的第一步 |
| `torch.pca_lowrank` | PyTorch PCA 函数 | 基于 SVD 的快速低秩 PCA |
| Unsupervised Learning | 无监督学习 | PCA 不需要标签 |

### 🔗 与其他 Lecture 的联系

| 知识点 | 来源 Lecture |
|--------|-------------|
| 零均值化 ↔ Batch Normalization | Lecture 16 |
| One-Hot 编码的维度爆炸 | Lecture 16 (RNN) |
| 权重矩阵 ↔ 特征向量 | Lecture 10-11 |
| 协方差矩阵 ↔ 数据统计 | Lecture 02-03 |
| CNN 嵌入可视化 ↔ PCA 降维 | Lecture 15-16 |

### 📚 参考资料

1. Kashnitsky, Yury (mlcourse.ai) "Unsupervised learning: PCA and clustering" - https://www.kaggle.com/code/kashnitsky/topic-7-unsupervised-learning-pca-and-clustering
2. Erdem, Kemel "t-SNE clearly explained" - https://medium.com/data-science/t-sne-clearly-explained-d84c537f53a
3. Herman Kamper "Data414 - Lectures" - https://www.kamperh.com/data414/
4. Wikipedia "Singular value decomposition" - https://en.wikipedia.org/wiki/Singular_value_decomposition
5. 3Blue1Brown "Eigenvectors and Eigenvalues" - https://www.youtube.com/watch?v=PFDu9oVAE-g
6. Kamper, Herman "PCA 6 - Relationship to SVD" - https://www.youtube.com/watch?v=DQ_BkPHIl-g

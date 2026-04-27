# Lecture 18 — K-means Clustering & Gaussian Mixture Models
## ECE364 · Programming Methods for Machine Learning

> **Topics:** Unsupervised Learning · K-means · GMM · EM Algorithm

---

## 🗺️ Overview

| 主题 | 关键词 |
|------|--------|
| 无监督学习 | Clustering, Dimensionality Reduction |
| K-means | Centroid, Hard Assignment, Loss Function |
| GMM | Soft Assignment, Mixing Coefficients, Gaussian PDF |
| EM Algorithm | E-Step, M-Step, Log-Likelihood, Convergence |

---

## 1. 无监督学习 (Unsupervised Learning)

### 🎓 教学意图

前面课程都在讨论**有监督学习**（Supervised Learning）—— 数据带有标签。无监督学习则面对的是**没有标签的数据**，模型必须自行发现数据中的结构。

> **核心区别：**
> - **Supervised**: $(x^{(i)}, y^{(i)})$ 数据-标签对
> - **Unsupervised**: 只有 $x^{(i)}$，没有标签

### 常见的无监督任务

| 任务 | 说明 |
|------|------|
| **聚类 (Clustering)** | 将"相似"的数据分组在一起 |
| **降维 (Dimensionality Reduction)** | PCA、t-SNE（上一讲谈过） |
| **可视化 (Visualization)** | 将高维数据映射到2D/3D空间 |
| **压缩 (Compression)** | 用低维表示高维数据 |

---

## 2. K-means 聚类

### 🎓 教学意图

K-means 是最经典的聚类算法，理解它需要掌握：
1. **初始化的随机性**（会导致不同的结果）
2. **迭代优化的思想**（类似 EM 算法的前驱）
3. **簇中心** 如何驱动数据分配

### 2.1 算法思想（直觉）

**初始化：** 将每个数据点随机分配到 $k$ 个簇之一。

**每次迭代：**
1. **计算簇中心：** 对每个簇 $k$，计算所有属于该簇的数据点的均值作为新的簇中心 $\mu_k$
2. **重新分配数据点：** 将每个数据点分配到距离最近的簇中心所对应的簇

**终止条件：** 数据点的归属不再改变。

### 2.2 技术符号

- $C_k$：被分配到第 $k$ 个簇的数据点**索引集合**，例如 $C_4 = \{205, 12, 303\}$
- $|C_k|$：簇 $k$ 中数据点的数量

#### Step 1：计算簇中心

$$\mu_k = \frac{1}{|C_k|} \sum_{i \in C_k} x^{(i)}$$

#### Step 2：重新分配数据点

$$\text{assign } x^{(n)} \text{ to } \underset{k}{\arg\min} \left\| x^{(n)} - \mu_k \right\|^2$$

### 2.3 损失函数 (Objective Function)

K-means 最小化**簇内方差**之和 (Within-cluster Sum of Squares, WCSS)：

$$J(C_1, \ldots, C_K,\ \mu_1, \ldots, \mu_K) = \sum_{k=1}^{K} \sum_{i \in C_k} \left\| x^{(i)} - \mu_k \right\|^2$$

> **⚠️ 注意：** K-means 保证收敛，但**不保证找到全局最优解**，结果依赖于初始化。

### 2.4 代码实现

```python
import numpy as np
import matplotlib.pyplot as plt

# 生成数据
def generate_data(centers, k=3, n=20, seed=42):
    np.random.seed(seed)
    data = []
    for cx, cy in centers[:k]:
        cluster = np.random.randn(n, 2) + np.array([cx, cy])
        data.append(cluster)
    return np.vstack(data)

# 随机初始化簇分配
def initialize_clusters(data, k):
    return np.random.randint(0, k, size=len(data))

# 计算簇中心
def calculate_centroids(data, assignments, k):
    centroids = np.array([
        data[assignments == i].mean(axis=0)
        if np.any(assignments == i)
        else np.random.randn(2)
        for i in range(k)
    ])
    return centroids

# 更新分配（找最近的簇中心）
def update_assignments(data, centroids):
    # data[:, np.newaxis] 形状: (N, 1, 2)
    # centroids 形状: (k, 2)
    # 广播相减后: (N, k, 2)
    distances = np.linalg.norm(data[:, np.newaxis] - centroids, axis=2)
    return np.argmin(distances, axis=1)
```

#### 🧠 代码解析重点

`data[:, np.newaxis] - centroids` 利用了 NumPy 广播机制：
- `data[:, np.newaxis]` 形状变为 `(N, 1, 2)`
- `centroids` 形状为 `(k, 2)`
- 广播后得到 `(N, k, 2)`，即每个数据点到每个簇中心的差向量

#### 完整迭代流程

```python
k = 3
centers = [(0, 0), (5, 5), (0, 5)]
data = generate_data(n=20, k=k, centers=centers)
cluster_assignments = initialize_clusters(data, k)
centroids = calculate_centroids(data, cluster_assignments, k)

change_flag = True
while change_flag:
    change_flag = False
    cluster_assignments_new = update_assignments(data, centroids)
    if any(a != b for a, b in zip(cluster_assignments_new, cluster_assignments)):
        change_flag = True
    cluster_assignments = cluster_assignments_new
    centroids = calculate_centroids(data, cluster_assignments, k)
```

### 2.5 初始化问题

> **🔑 关键洞察：** 不同的随机初始化会导致 K-means 收敛到不同的局部最优解！

**解决方案（工业实践）：**
- 运行多次 K-means，取损失最低的结果
- 使用 **K-means++** 初始化策略（sklearn 默认）：选择彼此距离更远的初始中心点，减少陷入劣质局部最优的概率

```python
from sklearn.cluster import KMeans
# sklearn 默认使用 K-means++ 初始化
kmeans = KMeans(n_clusters=3, init='k-means++', n_init=10)
kmeans.fit(data)
```

---

## 3. 高斯混合模型 (Gaussian Mixture Model, GMM)

### 🎓 教学意图

K-means 是一种 **"硬" 聚类**（Hard Clustering）—— 每个数据点只属于一个簇。  
GMM 是一种 **"软" 聚类**（Soft Clustering）—— 每个数据点对每个簇都有一个**概率归属**。

| 对比 | K-means | GMM |
|------|---------|-----|
| 分配方式 | 硬分配（非此即彼） | 软分配（概率归属） |
| 参数 | 簇中心 $\mu_k$ | $\mu_k, \Sigma_k, \pi_k$ |
| 适用场景 | 球形、等大小的簇 | 任意形状、大小的椭圆形簇 |

### 3.1 GMM 概率模型

GMM 将数据的概率密度函数建模为 $K$ 个高斯分布的加权和：

$$p(x) = \sum_{k=1}^{K} \pi_k \, \mathcal{N}(x \mid \mu_k, \Sigma_k)$$

其中：
- $\mathcal{N}(x \mid \mu_k, \Sigma_k)$：第 $k$ 个分量的高斯密度函数
- $\pi_k$：混合系数（**先验概率**，表示从第 $k$ 个分量抽取数据点的概率）
- $K$：分量（簇）总数

**混合系数的约束：**
$$\pi_k \geq 0, \quad \sum_{k=1}^{K} \pi_k = 1$$

### 3.2 EM 算法（Expectation-Maximization）

由于 GMM 中存在**隐变量**（每个数据点所属的具体分量），直接最大化似然函数很困难，因此使用 EM 算法迭代求解。

#### E-Step（期望步）：计算"责任"

计算每个数据点 $x^{(i)}$ 由第 $k$ 个高斯分量生成的**后验概率**（责任值）：

$$\gamma(z_k^{(i)}) = \frac{\pi_k \, \mathcal{N}(x^{(i)} \mid \mu_k, \Sigma_k)}{\sum_{j=1}^{K} \pi_j \, \mathcal{N}(x^{(i)} \mid \mu_j, \Sigma_j)}$$

> **直觉：** 这是贝叶斯公式。分子是"来自第 $k$ 个分量的概率 × 该分量产生 $x^{(i)}$ 的概率"，分母是归一化常数。

#### M-Step（最大化步）：更新参数

利用 E-step 得到的责任值，更新所有参数：

**1. 更新混合系数：**
$$\pi_k = \frac{1}{N} \sum_{i=1}^{N} \gamma(z_k^{(i)})$$

**2. 更新均值：**
$$\mu_k = \frac{\sum_{i=1}^{N} \gamma(z_k^{(i)}) \, x^{(i)}}{\sum_{i=1}^{N} \gamma(z_k^{(i)})}$$

**3. 更新协方差矩阵：**
$$\Sigma_k = \frac{\sum_{i=1}^{N} \gamma(z_k^{(i)}) \, (x^{(i)} - \mu_k)(x^{(i)} - \mu_k)^\top}{\sum_{i=1}^{N} \gamma(z_k^{(i)})}$$

> **💡 注意：** 所有公式的分母都是 $N_k = \sum_{i=1}^{N} \gamma(z_k^{(i)})$，代表"有效地分配到第 $k$ 个分量的数据点数量"。

#### 收敛判断

最大化**对数似然函数** (Log-Likelihood)：

$$\log \mathcal{L} = \sum_{i=1}^{N} \log \left( \sum_{k=1}^{K} \pi_k \, \mathcal{N}(x^{(i)} \mid \mu_k, \Sigma_k) \right)$$

当 $\log \mathcal{L}$ 的变化量低于阈值，或参数变化足够小时停止迭代。

### 3.3 GMM 从零实现

```python
import numpy as np
from matplotlib.patches import Ellipse

def gaussian_pdf(x, mean, cov):
    """多元高斯概率密度函数"""
    d = x.shape[0]
    norm_const = 1.0 / (np.power((2 * np.pi), d / 2) * np.sqrt(np.linalg.det(cov)))
    diff = (x - mean).reshape(-1, 1)
    exponent = -0.5 * (diff.T @ np.linalg.inv(cov) @ diff)[0, 0]
    return norm_const * np.exp(exponent)

def gmm_em_step(X, weights, means, covs):
    """执行一次 EM 迭代"""
    n_samples, n_components = X.shape[0], len(weights)
    
    # E-Step: 计算责任值
    responsibilities = np.zeros((n_samples, n_components))
    for i in range(n_samples):
        for k in range(n_components):
            responsibilities[i, k] = weights[k] * gaussian_pdf(X[i], means[k], covs[k])
        responsibilities[i, :] /= np.sum(responsibilities[i, :])  # 归一化
    
    # M-Step: 更新参数
    new_weights, new_means, new_covs = [], [], []
    for k in range(n_components):
        Nk = np.sum(responsibilities[:, k])
        new_weights.append(Nk / n_samples)
        new_mean = np.sum(responsibilities[:, k].reshape(-1, 1) * X, axis=0) / Nk
        new_means.append(new_mean)
        diff = X - new_mean
        new_cov = np.dot((responsibilities[:, k].reshape(-1, 1) * diff).T, diff) / Nk
        new_covs.append(new_cov)
    
    return np.array(new_weights), np.array(new_means), new_covs, responsibilities
```

---

## 4. 🚀 深化与扩展

### K-means vs GMM 选择
| 场景 | 推荐 |
|------|------|
| 簇形状接近球形，方差相似 | K-means（计算更快） |
| 簇有不同形状、大小 | GMM（更灵活） |
| 需要"软"的归属概率 | GMM |
| 大数据集，计算资源有限 | K-means |

### 工业实践
- **sklearn** 提供了 `KMeans` 和 `GaussianMixture` 的高效实现
- GMM 对初始化同样敏感，通常先用 K-means 的结果初始化 GMM
- **BIC/AIC 信息准则** 可帮助自动选择最佳的 $K$ 值

### 🧪 实验建议

1. **改变 K 值**：将 `k=3` 改为 `k=2` 或 `k=5`，观察聚类结果如何变化
2. **不同初始化**：去掉 `seed=42` 随机种子，多次运行 K-means，观察结果差异
3. **GMM 迭代观察**：在每次 EM 迭代后绘图（椭圆代表协方差矩阵），观察高斯分量如何逐步"锁定"真实分布

---

## 5. 总结

```
无监督学习
├── 聚类
│   ├── K-means（硬聚类）
│   │   ├── 算法：初始化 → 计算中心 → 重分配 → 重复
│   │   ├── 损失：J = Σ Σ ||x - μ_k||²
│   │   └── 问题：对初始化敏感，陷入局部最优
│   └── GMM（软聚类）
│       ├── 模型：p(x) = Σ π_k N(x|μ_k, Σ_k)
│       ├── EM算法：E-Step(计算γ) → M-Step(更新π,μ,Σ)
│       └── 优化目标：最大化对数似然
└── 降维（Lec17 PCA）
```

---

## 参考文献

- [1] Kamper, Herman "K-means clustering [lectures]" - https://youtu.be/_Tf1Vi4s7Ec
- [2] Carrasco, Oscar "Gaussian Mixture Model Explained" - https://builtin.com/articles/gaussian-mixture-model

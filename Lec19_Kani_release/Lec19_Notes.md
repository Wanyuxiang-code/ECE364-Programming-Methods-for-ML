# Lecture 19 — Generative Adversarial Networks (GANs)
## ECE364 · Programming Methods for Machine Learning

> **Topics:** Implicit Generative Models · GAN Architecture · Minimax Loss · PyTorch GAN · GPU Training

---

## 🗺️ Overview

| 主题 | 关键词 |
|------|--------|
| 生成模型动机 | Implicit Generative Model, Latent Code |
| GAN 架构 | Generator, Discriminator, Adversarial Training |
| 损失函数 | Minimax, Saturation Problem, BCE Loss |
| 实现 | MNIST GAN, GPU Training |
| 应用 | CycleGAN, StackGAN, Celebrity Faces |

---

## 1. 生成任务：无监督学习的新维度

### 🎓 教学意图

K-means 和 GMM 实现了**数据的归类和理解**，但还有另一类无监督任务：**"生成"**。

> **核心问题：** 如何训练一个模型，让它能够创造出**从未见过的、但看起来像来自真实数据集**的新样本？

经典的无监督任务（聚类、压缩、可视化）都是在**分析**已有数据，而**生成模型**则要从数据的分布中**采样**出新数据。

### 1.1 隐式生成模型 (Implicit Generative Models)

**思路：**
1. 从一个简单的固定分布（如标准正态分布 $z \sim \mathcal{N}(0, I)$）采样一个**隐编码向量**（latent code）
2. 将该向量输入一个**生成网络** $G_\theta(z)$，映射到数据空间

$$z \sim p(z) \quad \xrightarrow{G_\theta} \quad \hat{x} = G_\theta(z) \in \text{data space}$$

**问题：** 如果只是让网络把随机向量映射到数据集中的图像，网络只会学习记忆数据集。我们需要一个机制来评判生成的图像是否"看起来真实"。

---

## 2. 生成对抗网络 (GAN)

### 🎓 教学意图

GAN 的天才之处在于用**第二个网络来替代人类评判**——让一个"鉴别器"网络来判断图像的真假，从而为生成器提供训练信号。

### 2.1 GAN 的核心架构

GAN 由两个网络组成，**相互博弈（adversarial）**：

| 网络 | 角色 | 输入 | 输出 | 目标 |
|------|------|------|------|------|
| **Generator** $G_\theta$ | 伪造者 | 随机噪声 $z$ | 假图像 $\hat{x}$ | 欺骗判别器 |
| **Discriminator** $D_w$ | 鉴别者 | 图像（真或假） | 概率 $\in [0, 1]$ | 分辨真假图像 |

**训练过程：**
- 生成器不断尝试让判别器认为生成的图像是真实的
- 判别器不断提高区分真假图像的能力
- 两者在博弈中**共同进步**

### 2.2 GAN 损失函数

#### 判别器的损失

$$\mathcal{J}_D = -\sum_{x} \log D_w(x) - \sum_{z} \log\left(1 - D_w(G_\theta(z))\right)$$

- **第一项**：对真实图像 $x$，最大化 $D_w(x)$（判为真的概率）
- **第二项**：对生成图像 $G_\theta(z)$，最大化 $1 - D_w(G_\theta(z))$（判为假的概率）
- 目标：**最小化** $\mathcal{J}_D$

#### 生成器的损失

原始（零和博弈）公式：
$$\mathcal{J}_G = -\mathcal{J}_D = \text{const} - \sum_{z} \log\left(1 - D_w(G_\theta(z))\right)$$

目标：**最大化** $\mathcal{J}_G$（让判别器无法正确判断假图像为假）

#### Minimax 公式

$$\max_\theta \min_w \mathcal{J}_D = \max_\theta \min_w \left[ -\sum_x \log D_w(x) - \sum_z \log\left(1 - D_w(G_\theta(z))\right) \right]$$

### 2.3 梯度饱和问题与改进

**问题：**  
当生成器很差（$D_w(G_\theta(z)) \approx 0$），$\log(1 - D_w(G_\theta(z))) \approx 0$，梯度接近 0，生成器**学习停滞**。这与逻辑回归中的饱和问题相同。

> **回忆：** 在逻辑回归中，当模型自信地错误时，梯度很小，为此我们用 Binary Cross-Entropy Loss。GAN 面临同样的问题。

**解决方案：非饱和生成器损失**

将生成器的目标从"欺骗判别器"改为"让判别器认为生成图像是真的"：

$$\mathcal{J}_G^{\text{改进}} = \min_\theta - \sum_z \log\left(D_w(G_\theta(z))\right)$$

这样，即使判别器很强（$D_w(G_\theta(z)) \approx 0$），$-\log(D_w(G_\theta(z)))$ 的梯度仍然很大，保证了有效的学习信号。

---

## 3. GAN 实现：MNIST 数字生成

### 3.1 生成器架构

```python
import torch
import torch.nn as nn

class Generator(nn.Module):
    def __init__(self, latent_dim):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 256),
            nn.BatchNorm1d(256, 0.8),      # 批归一化稳定训练
            nn.ReLU(inplace=True),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512, 0.8),
            nn.ReLU(inplace=True),
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024, 0.8),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 28 * 28),
            nn.Tanh()                       # 输出范围 [-1, 1]，与归一化图像匹配
        )
    
    def forward(self, z):
        img = self.model(z)
        return img.view(img.size(0), 1, 28, 28)  # 重塑为图像形状
```

### 3.2 判别器架构

```python
class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 512),
            nn.LeakyReLU(0.2, inplace=True),  # LeakyReLU 防止"死神经元"
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1),
            nn.Sigmoid()                        # 输出概率
        )
    
    def forward(self, img):
        return self.model(img)
```

> **🧠 为什么判别器用 LeakyReLU？**  
> 标准 ReLU 对负值输出 0（死神经元问题），LeakyReLU 允许一个小的负斜率（通常 0.2），在判别器中有助于梯度更好地流动。

### 3.3 训练设置

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
latent_dim = 100
batch_size = 64
epochs = 300

generator = Generator(latent_dim).to(device)
discriminator = Discriminator().to(device)

optimizer_G = torch.optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
adversarial_loss = nn.BCELoss()  # Binary Cross-Entropy
```

> **🔑 为什么用 Adam(betas=(0.5, 0.999))?**  
> 原始 GAN 论文使用 `beta1=0.5`（而非默认的 0.9），降低动量，使训练更稳定，防止生成器和判别器之间的振荡。

### 3.4 训练循环（关键设计）

```python
for epoch in range(epochs):
    for i, (imgs, _) in enumerate(dataloader):
        imgs = imgs.to(device)
        valid = torch.ones((imgs.size(0), 1), device=device)   # 真实标签
        fake = torch.zeros((imgs.size(0), 1), device=device)   # 虚假标签

        # ===== 训练生成器 =====
        optimizer_G.zero_grad()
        z = torch.randn(imgs.size(0), latent_dim, device=device)
        gen_imgs = generator(z)
        # 目标：让判别器认为生成图像是真的（label=1）
        g_loss = adversarial_loss(discriminator(gen_imgs), valid)
        g_loss.backward()
        optimizer_G.step()

        # ===== 训练判别器 =====
        optimizer_D.zero_grad()
        real_loss = adversarial_loss(discriminator(imgs), valid)
        # 注意 detach()！不让梯度流回生成器
        fake_loss = adversarial_loss(discriminator(gen_imgs.detach()), fake)
        d_loss = (real_loss + fake_loss) / 2
        d_loss.backward()
        optimizer_D.step()
```

#### ⚠️ 关键细节：`.detach()` 的作用

当训练判别器时，我们对 `gen_imgs` 调用 `.detach()`：
- **如果不 detach**：判别器的梯度会通过生成图像流回生成器，更新生成器的参数——这不是我们想要的
- **detach 之后**：将生成图像视为常量张量，只更新判别器的参数

---

## 4. GPU 训练最佳实践

```python
# 1. 选择设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. 模型移到 GPU
generator = Generator(latent_dim).to(device)
discriminator = Discriminator().to(device)

# 3. 数据按 batch 移到 GPU（不是整个数据集！）
for batch_idx, (inputs, targets) in enumerate(dataloader):
    inputs = inputs.to(device)   # 当前 batch 移到 GPU
    targets = targets.to(device)
    # 前向传播...
```

> **为什么不把整个 Dataset 移到 GPU？**  
> GPU 显存（VRAM）有限（通常 8-24GB），而完整训练数据集可能几百 GB。只在处理当前 batch 时才将数据移到 GPU，处理完后释放显存。DataLoader 的工作就是高效地管理这个过程。

---

## 5. GAN 的多元应用

### 5.1 人脸生成（Progressive GAN）

Karras et al. (2017) "Progressive Growing of GANs"：先生成低分辨率图像，逐步增加分辨率，训练出超高质量的人脸图像。

### 5.2 风格迁移（CycleGAN）

**CycleGAN** 实现无配对图像的风格迁移（如马↔斑马、夏天↔冬天）。使用两对 Generator 和 Discriminator，加上 **Cycle Consistency Loss**：

$$\mathcal{L}_{cyc}(G, F) = \|F(G(x)) - x\|_1 + \|G(F(y)) - y\|_1$$

### 5.3 文字生成图像（StackGAN）

**StackGAN** 分两个阶段生成图像：
- Stage-I：生成低分辨率（64×64）草图
- Stage-II：根据 Stage-I 结果和文字描述精炼为高分辨率图像

### 5.4 更多变种

| 变种 | 应用 |
|------|------|
| DCGAN | 使用卷积层的 GAN |
| WGAN | 使用 Wasserstein 距离，训练更稳定 |
| StyleGAN | 控制生成图像风格 |
| Pix2Pix | 配对图像间的翻译 |

更多实现：https://github.com/sw-song/PyTorch-GAN

---

## 6. 🚀 深化与扩展

### GAN 训练的常见问题

| 问题 | 症状 | 解决方案 |
|------|------|----------|
| **模式崩溃** (Mode Collapse) | 生成器只生成几种图像 | WGAN, 多样性损失 |
| **训练不稳定** | 损失剧烈震荡 | 调整学习率、beta参数 |
| **梯度饱和** | 生成器不学习 | 非饱和损失函数 |
| **判别器过强** | 生成器无法进步 | 降低判别器学习率 |

### 🧪 实验建议

1. **改变 latent_dim**：从 100 改为 10 或 1000，观察生成质量变化
2. **观察损失曲线**：理想情况下判别器损失和生成器损失应保持大致平衡
3. **可视化不同 epoch 的生成图像**：观察生成质量随训练进步的演化

---

## 7. 总结

```
GAN 核心思路
├── Generator: z ~ N(0,I) → 假图像
├── Discriminator: 图像 → 真/假概率
│
├── 损失函数
│   ├── J_D = -E[log D(x)] - E[log(1-D(G(z)))]  (判别器最小化)
│   └── J_G = -E[log D(G(z))]  (生成器最小化，改进版)
│
├── 训练技巧
│   ├── .detach() 分离梯度
│   ├── Adam(betas=(0.5, 0.999))
│   ├── BCELoss 作为对抗损失
│   └── GPU: 按 batch 移数据
│
└── 应用: CycleGAN / StackGAN / StyleGAN / ...
```

---

## 参考文献

- [1] OpenAI "Generative models" - https://openai.com/index/generative-models/
- [2] Goodfellow, Ian J., et al. "Generative adversarial nets." NeurIPS 27 (2014).
- [3] Karras et al., 2017. Progressive growing of GANs
- [4] Zhu, Jun-Yan, et al. "Unpaired image-to-image translation using cycle-consistent adversarial networks." ICCV 2017.
- [5] Zhang, Han, et al. "StackGAN: Text to photo-realistic image synthesis." ICCV 2017.
- [6] PyTorch GAN Collection: https://github.com/sw-song/PyTorch-GAN

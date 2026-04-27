# Lecture 20 — Deep Learning & Image Tasks
## ECE364 · Programming Methods for Machine Learning

> **Topics:** Batch Normalization · Semantic Segmentation · Object Detection · IoU · NMS · mAP · Encoder-Decoder · Transfer Learning

---

## 🗺️ Overview

| 主题 | 关键词 |
|------|--------|
| 深度学习技巧 | Batch Normalization, ResNet |
| 语义分割 | Pixel-wise Classification, FCN |
| 目标检测 | Bounding Box, Anchor Box, YOLO |
| 评估指标 | IoU, NMS, Precision/Recall, AP, mAP |
| 迁移学习 | Encoder-Decoder, Pre-trained Models |

---

## 1. 深度学习技巧：批归一化 (Batch Normalization)

### 🎓 教学意图

训练深度神经网络时，随着参数更新，每层输入的分布会不断改变（**Internal Covariate Shift**），导致训练缓慢且依赖精心设计的初始化。Batch Normalization（批归一化）通过对每层的输入进行标准化来解决这个问题。

### 1.1 BatchNorm 算法

对一个 mini-batch $\mathcal{B} = \{x_1, \ldots, x_m\}$：

$$\mu_{\mathcal{B}} \leftarrow \frac{1}{m} \sum_{i=1}^{m} x_i \qquad \text{（mini-batch 均值）}$$

$$\sigma^2_{\mathcal{B}} \leftarrow \frac{1}{m} \sum_{i=1}^{m} (x_i - \mu_{\mathcal{B}})^2 \qquad \text{（mini-batch 方差）}$$

$$\hat{x}_i \leftarrow \frac{x_i - \mu_{\mathcal{B}}}{\sqrt{\sigma^2_{\mathcal{B}} + \epsilon}} \qquad \text{（归一化）}$$

$$y_i \leftarrow \gamma \hat{x}_i + \beta \equiv \text{BN}_{\gamma, \beta}(x_i) \qquad \text{（缩放与平移）}$$

> **关键：** $\gamma$（缩放）和 $\beta$（偏移）是**可学习的参数**！  
> 这允许网络在需要时"撤销"归一化，给予网络足够的表达能力。加入 $\epsilon$（很小的正数）防止除以零。

### 1.2 代码示例

```python
import numpy as np

# 模拟一批激活值（高方差、非零均值）
raw_activations = np.random.randn(1000) * 5 + 10

# 手动执行 Batch Normalization
mean = np.mean(raw_activations)
std = np.std(raw_activations)
normalized = (raw_activations - mean) / std  # 均值≈0，标准差≈1

# 仿射变换（γ=1, β=0 相当于保持归一化不变）
gamma, beta = 1.0, 0.0
batchnorm_output = gamma * normalized + beta
```

### 1.3 BatchNorm 在 ResNet-18 中的应用

```python
class ResNet(nn.Module):
    def __init__(self, img_channels, num_layers, block, num_classes=1000):
        super(ResNet, self).__init__()
        self.conv1 = nn.Conv2d(img_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)   # ← BN 紧跟在 Conv 之后
        self.relu = nn.ReLU(inplace=True)
        # ...
```

> **工业实践：** 标准 CNN 架构（ResNet、VGG 等）都遵循 **Conv → BN → ReLU** 的顺序。  
> BatchNorm 的好处：允许使用更大的学习率、减少对初始化的依赖、有一定正则化效果。

### 1.4 BatchNorm 的效果

| 方面 | 没有 BN | 有 BN |
|------|---------|-------|
| 训练速度 | 慢，需要小学习率 | 快，可用更大学习率 |
| 对初始化的依赖 | 高 | 低 |
| 是否需要 Dropout | 通常需要 | 通常不需要 |
| 梯度问题 | 易梯度爆炸/消失 | 更稳定 |

---

## 2. 语义分割 (Semantic Segmentation)

### 🎓 教学意图

语义分割是像素级别的分类任务——为图像中每个像素分配一个类别标签，而非对整张图像分类。

### 2.1 分割任务谱系

| 任务 | 输出 | 详细程度 |
|------|------|----------|
| **图像分类** | 一个类别标签 | 最粗粒度 |
| **目标检测** | 边界框 + 类别 | 中等 |
| **语义分割** | 像素级类别 | 精细 |
| **实例分割** | 像素级类别 + 区分同类实例 | 最精细 |

### 2.2 全卷积网络 (FCN)

将传统 CNN 后的全连接层替换为卷积层，使网络可以接受任意尺寸的输入并输出相同大小的分割图：

```
输入图像 → 编码器（下采样提取特征）→ 解码器（上采样恢复分辨率）→ 像素分类图
```

**U-Net** 是其经典变体，通过跳跃连接（Skip Connections）保留细节信息。

---

## 3. 目标检测 (Object Detection)

### 🎓 教学意图

目标检测需要同时回答两个问题：
1. **在哪里**（Localization）：物体的边界框坐标
2. **是什么**（Classification）：物体的类别

### 3.1 核心概念：锚框 (Anchor Box)

现代目标检测器将图像划分为网格，在每个格子预定义多个不同比例的**锚框**。网络为每个锚框预测：
- 位置偏移量（相对于锚框的调整）
- 类别概率
- 置信度分数

### 3.2 交并比 (IoU — Intersection over Union)

衡量预测边界框与真实边界框重叠程度的核心指标：

$$\text{IoU} = \frac{\text{Area of Intersection}}{\text{Area of Union}}$$

| IoU 值 | 含义 |
|--------|------|
| 1.0 | 完美匹配 |
| ≥ 0.5 | 通常视为检测正确（TP） |
| < 0.5 | 通常视为错误检测（FP） |
| 0 | 无重叠 |

```python
def compute_iou(box1, box2):
    """
    box = [x1, y1, x2, y2]
    """
    # 计算交集区域
    inter_x1 = max(box1[0], box2[0])
    inter_y1 = max(box1[1], box2[1])
    inter_x2 = min(box1[2], box2[2])
    inter_y2 = min(box1[3], box2[3])
    
    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    
    # 计算各自面积
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    
    union_area = area1 + area2 - inter_area
    return inter_area / union_area if union_area > 0 else 0
```

### 3.3 非极大值抑制 (NMS — Non-Maximum Suppression)

目标检测器通常对同一物体输出多个重叠的边界框，NMS 保留最优预测框：

**NMS 算法：**
1. 按置信度分数从高到低排序所有预测框
2. 从最高分的框开始，保留该框
3. 删除与保留框 IoU > 阈值（通常 0.5）的**所有其他框**（重叠太多，认为在检测同一物体）
4. 从剩余框中选下一个最高分的框，重复步骤 3

```python
def non_max_suppression(boxes, scores, iou_thresh=0.5):
    """boxes: list of [x1,y1,x2,y2], scores: confidence list"""
    # 按得分降序排序
    sorted_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    keep = []
    
    while sorted_indices:
        current = sorted_indices.pop(0)  # 取最高分的框
        keep.append(current)
        
        # 删除与 current 重叠过多的框
        sorted_indices = [
            i for i in sorted_indices
            if compute_iou(boxes[current], boxes[i]) < iou_thresh
        ]
    
    return keep
```

### 3.4 评估指标：AP 和 mAP

#### 精确率与召回率

对检测结果中每个预测框的分类：
- **True Positive (TP)**: 与真实框 IoU ≥ 阈值，且类别正确
- **False Positive (FP)**: IoU < 阈值，或类别错误
- **False Negative (FN)**: 没有预测框与该真实框匹配

$$\text{Precision} = \frac{TP}{TP+FP} \in [0, 1]$$

$$\text{Recall} = \frac{TP}{TP+FN} \in [0, 1]$$

> **直觉：**
> - **精确率** = 模型预测"是"时，有多少比例确实"是"（精确性）
> - **召回率** = 所有真实的正例中，模型找到了多少比例（覆盖率）

#### 精确率-召回率曲线 (Precision-Recall Curve)

随着置信度阈值从 1 降至 0：
- 召回率通常**上升**（找到更多目标）
- 精确率通常**下降**（更多误报）

**平均精确率 (AP)** = PR 曲线下的面积 (AUPRC)

#### 示例（来自课程）

数据集中共 5 个苹果：

| 排名 | 预测是否正确 | Precision | Recall |
|------|------------|-----------|--------|
| 1 | ✅ True | 1.00 | 0.2 |
| 2 | ✅ True | 1.00 | 0.4 |
| 3 | ❌ False | 0.67 | 0.4 |
| 4 | ❌ False | 0.50 | 0.4 |
| 5 | ❌ False | 0.40 | 0.4 |
| 6 | ✅ True | 0.50 | 0.6 |
| 7 | ✅ True | 0.57 | 0.8 |

AP = PR 曲线下的面积

#### mAP（平均平均精确率）

$$\text{mAP} = \frac{1}{N_{\text{class}}} \sum_{\text{class}} AP_{\text{class}}$$

| 标准 | 说明 |
|------|------|
| **mAP@0.5** | 在 IoU=0.5 下计算（PASCAL VOC 风格） |
| **mAP@[.5:.95]** | IoU 从 0.5 到 0.95，步长 0.05，取平均（COCO 风格，更严格） |
| **mAP per Class** | 分别计算各类别 AP 再取平均 |

### 3.5 多尺度检测

传统固定网格检测对**不同尺寸的物体**效果差。现代模型（如 YOLOv3）使用**多尺度特征金字塔**输出：

```
输入图像
    ↓
骨干网络（Backbone）
    ├── 大感受野特征（检测大物体）
    ├── 中感受野特征（检测中等物体）
    └── 小感受野特征（检测小物体）
```

---

## 4. 编码器-解码器架构与迁移学习

### 4.1 编码器-解码器框架

许多视觉任务共享一个统一的架构思路：

```
输入 → [编码器 (Encoder)] → 特征表示 → [解码器 (Decoder)] → 特定任务输出
         (特征提取)            (Latent)       (任务头)
```

| 任务 | 编码器 | 解码器输出 |
|------|--------|----------|
| 图像分类 | CNN | 类别概率向量 |
| 目标检测 | CNN | 边界框 + 类别 |
| 语义分割 | CNN | 像素分类图 |
| 图像生成 | ... | 像素值 |

### 4.2 迁移学习 (Transfer Learning)

> **迁移学习：** 利用在一个任务/数据集上学到的知识，来改善在另一个相关任务/数据集上的模型性能。

**核心思想：** 在大规模数据集（如 ImageNet，120万张图像，1000类）上预训练的编码器学习到了通用视觉特征，可以直接用于其他视觉任务。

**YOLO 迁移学习示例：**
- 同一个骨干 (backbone) 网络可以被多个任务头共享
- 不同任务头 (task head) 负责：检测、分割、关键点估计等

```python
# torchvision 提供大量预训练模型
import torchvision.models as models

# 加载 ImageNet 预训练的 ResNet-50
backbone = models.resnet50(pretrained=True)

# 替换最后一层以适应新任务（如10分类而非1000分类）
backbone.fc = nn.Linear(2048, 10)

# 只训练新的分类头，冻结骨干网络
for param in backbone.parameters():
    param.requires_grad = False
backbone.fc.requires_grad = True
```

### 4.3 可用预训练模型

torchvision 提供了大量预训练模型：https://pytorch.org/vision/main/models.html

| 模型家族 | 特点 |
|---------|------|
| ResNet | 残差连接，深层网络基准 |
| EfficientNet | 效率/精度平衡优化 |
| Vision Transformer (ViT) | 基于 Attention 的视觉模型 |
| YOLO | 实时目标检测多任务 |

---

## 5. 🚀 深化与扩展

### AP 的多种变体总结

| 类型 | IoU 阈值 | 应用场景 |
|------|---------|----------|
| AP@0.5 | 0.5 | PASCAL VOC，早期基准 |
| AP@[.5:.95] | 0.5~0.95 | COCO，现代基准 |
| AP_s/m/l | 按目标大小 | COCO 大/中/小目标 |
| mAP@N | top-N 预测 | 信息检索场景 |

### 🧪 实验建议

1. **改变 NMS 阈值**：将 `iou_thresh` 从 0.5 改为 0.3 或 0.7，观察保留框数量的变化
2. **BatchNorm 消融**：在简单 CNN 中去掉 BN 层，对比有无 BN 的训练曲线差异
3. **迁移学习对比**：用预训练权重 vs 随机初始化训练同一模型，比较收敛速度和最终精度

---

## 6. 总结

```
图像任务层次
├── 图像分类（全图一个标签）
├── 目标检测（边界框 + 类别）
│   ├── IoU: 预测框与真实框的重叠度
│   ├── NMS: 去除冗余框
│   └── mAP: 综合评估指标
├── 语义分割（像素级分类）
│
├── 关键技术
│   ├── Batch Normalization: 稳定训练
│   ├── 多尺度检测: FPN/金字塔特征
│   └── Encoder-Decoder: 通用框架
│
└── 迁移学习
    ├── 预训练骨干网络
    ├── 替换任务头
    └── 微调 (Fine-tuning)
```

---

## 参考文献

- [1] Ioffe et al., "Batch Normalization: Accelerating Deep Network Training." 2015.
- [2] Redmon et al., "You Only Look Once." YOLO paper series.
- [3] Jonathan Hui, "mAP for Object Detection" - https://jonathan-hui.medium.com/map-mean-average-precision-for-object-detection-45c121a31173
- [4] COCO Evaluation Metrics - https://cocodataset.org/#detection-eval
- [5] Debugger Cafe, "Implementing ResNet18 in PyTorch from Scratch" - https://debuggercafe.com

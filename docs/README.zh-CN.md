<p align="center">
  <img src="figures/header.svg" width="100%" alt="APP · ACM TOMM 2026">
</p>

<h1 align="center">面向跨域少样本医学图像分割的对抗式原型扰动</h1>

<p align="center">
  <a href="https://yazhouzhu19.github.io/"><strong>Yazhou&nbsp;Zhu</strong></a> · Shidong&nbsp;Wang · Tong&nbsp;Xin · Haofeng&nbsp;Zhang<br>
  <em>ACM Transactions on Multimedia Computing, Communications, and Applications</em> · 2026 年第 22 卷第 8 期，文章 234
</p>

<p align="center">
  <a href="https://doi.org/10.1145/3832315"><img src="figures/paper.svg" alt="论文" height="28"></a>
  &nbsp;<a href="https://dl.acm.org/doi/pdf/10.1145/3832315"><img src="figures/pdf.svg" alt="论文 PDF" height="28"></a>
  &nbsp;<a href="../README.md#citation"><img src="figures/cite.svg" alt="BibTeX 引用" height="28"></a>
</p>

<p align="center">
  <a href="../README.md">English</a> &nbsp;·&nbsp;
  <a href="../data/README.md">数据准备</a> &nbsp;·&nbsp;
  <a href="../checkpoints/README.md">模型权重</a> &nbsp;·&nbsp;
  <a href="experiments.md">实验说明</a>
</p>

**在 CT 上训练的模型，能否只借助一例带标注的 MRI，就分割出其他 MRI 中的目标器官？**

在少样本分割中，模型将支持图像中目标区域的特征汇聚成一个向量，称为该类别的原型。以肝脏为例，成像模态改变后，同一器官的特征可能相距更远，前景与背景也可能更难区分。APP 在训练时主动扰动原型，模拟这两种变化，让模型学习在分布偏移下仍能识别目标的特征。

<p align="center">
  <a href="figures/app.svg"><img src="figures/app.svg" width="100%" alt="APP 方法图。左侧为训练阶段的信号构造与两阶段原型攻击，右侧为目标域推理。"></a><br>
  <em>图 2 · 左侧为源域训练，右侧为目标域推理。</em>
  <a href="https://yazhouzhu19.github.io/images/publications/app-2026-model-2.svg">查看高清图 ↗</a>
</p>

## 方法

共享的 ResNet-50 编码器提取支持图像和查询图像的特征。模型用已知掩码计算支持原型，再用支持原型生成查询图像的初始分割概率图，据此估计查询原型。

| 模块 | 训练时的作用 |
| :--- | :--- |
| **对抗信号构造（ASF）** | 用均方误差度量两个前景原型的差异，用 InfoNCE 区分前景和五个背景原型。结合两项损失的梯度符号，确定扰动方向。 |
| **交互式原型攻击（IPA）** | 第一阶段分别扰动支持原型与查询原型。第二阶段从融合原型中抽取不同数量的通道，再次扰动采样结果，并反馈给两条分支。 |
| **局部不平衡感知白化损失** | 比较扰动前后通道之间的关系，将变化幅度聚类，对变化最大的一组通道对施加约束。 |

**推理时关闭对抗扰动**，保留原型交互、通道采样和注意力机制。模型根据查询特征与融合原型之间的余弦相似度及学习得到的阈值，为每个像素计算前景概率。具体实现见 [FewShotSeg](../models/cdfs.py)。

## 快速验证

在仓库根目录运行以下命令。示例使用随机初始化的模型与合成输入，无需医学影像或预训练权重。CPU 测试环境为 Python 3.9.19。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.4.0 torchvision==0.19.0 numpy==1.26.4
python -m tests.smoke
```

成功时会输出 `CPU inference passed. Output shape (1, 2, 64, 64)`。两个通道依次对应背景和前景。[测试](../tests/smoke.py)会检查输出尺寸、数值范围和每个像素的概率和。

## 从腹部 CT 到 MRI

先运行 `python -m pip install -r requirements.txt`，再按[数据目录说明](../data/README.md)准备 SABS CT、超体素和 CHAOS T2 MRI，并按[权重说明](../checkpoints/README.md)准备编码器参数。以下命令训练第 0 折，再用该折首次训练保存的第 45,000 步权重评测。实际运行时，请核对日志中的运行编号和权重文件名。

```bash
bash scripts/train_ct2mr.sh 0
bash scripts/test_ct2mr.sh 0 exps_train_on_ABDOMEN_CT/CDFS_train_ABDOMEN_CT_cv0/1/snapshots/45000.pth
```

- **训练** 使用相邻 CT 切片和超体素伪标签。加载器还会读取解剖标注，筛除同时包含脾脏和肝脏的切片。
- **评测** 每折选择一例 MRI 作为支持病例。对每个器官抽取三张支持切片，分别匹配其余四例 MRI 中的三个切片区间。每次前向计算使用一张支持切片和一张查询切片。
- **结果** 分别统计肝脏、右肾、左肾和脾脏的 Dice 与 IoU。`results.txt` 记录最近一次评测的四类平均 Dice。每次运行的日志与预测掩码保存在 `results/` 下。

> [!IMPORTANT]
> 评测会根据真实标注筛选含有目标器官的查询切片。分数只覆盖这些切片，导出的掩码也没有保留完整体积的空间信息。各折之间存在重叠病例，详见[划分表](../data/README.md#fold-membership)。

仓库不含数据集、预处理产物和训练完成的 APP 权重。当前验证使用合成数据，覆盖 CPU 前向推理、单步训练、权重重载与评测导出。真实数据上的结果请参阅[正式论文](https://doi.org/10.1145/3832315)。缺失的数据增强模块参考 [RPT](https://github.com/YazhouZhu19/RPT) 补齐，具体说明见[实现与验证记录](experiments.md#verification-and-provenance)。

[引用本文](../README.md#citation) · [作者主页](https://yazhouzhu19.github.io/) · [返回英文首页](../README.md)

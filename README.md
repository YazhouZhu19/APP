<p align="center">
  <img src="docs/figures/header.svg" width="100%" alt="APP · ACM TOMM 2026">
</p>

<h1 align="center">Adversarial Prototypical Perturbation for<br>Cross-domain Few-shot Medical Image Segmentation</h1>

<p align="center">
  <a href="https://yazhouzhu19.github.io/"><strong>Yazhou&nbsp;Zhu</strong></a> · Shidong&nbsp;Wang · Tong&nbsp;Xin · Haofeng&nbsp;Zhang<br>
  <em>ACM Transactions on Multimedia Computing, Communications, and Applications</em> &nbsp;·&nbsp; Article 234
</p>

<p align="center">
  <a href="https://doi.org/10.1145/3832315"><img src="docs/figures/paper.svg" alt="Paper on ACM Digital Library" height="28"></a>
  &nbsp;<a href="https://dl.acm.org/doi/pdf/10.1145/3832315"><img src="docs/figures/pdf.svg" alt="Read the PDF" height="28"></a>
  &nbsp;<a href="#citation"><img src="docs/figures/cite.svg" alt="BibTeX citation" height="28"></a>
</p>

<p align="center">
  <a href="#method">Method</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#ct-to-mri">CT to MRI</a> &nbsp;·&nbsp;
  <a href="docs/README.zh-CN.md">中文说明</a>
</p>

**Can a model trained on CT segment new MRI scans given just one annotated MRI volume?**

A prototype summarizes how the organ looks in the support image. A change in
modality can move that prototype away from the same organ in a new scan, or
closer to the background. **APP** simulates both shifts during training.
At inference, the model refines the support and query prototypes together
without introducing adversarial perturbations.

<p align="center">
  <a href="docs/figures/app.svg"><img src="docs/figures/app.svg" width="100%" alt="APP architecture. Training derives two gradient signals and perturbs support and query prototypes in two stages. Inference uses the shared encoder and prototype interaction to predict the query mask."></a>
  <br>
  <em>Figure 2 · Source-domain training (left) and target-domain inference (right).</em>
  <a href="https://yazhouzhu19.github.io/images/publications/app-2026-model-2.svg">Full resolution ↗</a>
</p>

## Method

A shared ResNet-50 encoder maps both images to a common feature space.
Masked average pooling gives the support prototype. Its first match against
the query produces a soft mask, which in turn supplies a query prototype.

| Component | Role in training |
| :--- | :--- |
| **Adversarial Signal Formulation (ASF)** | Measures support–query disagreement with mean squared error and contrasts the query foreground with five background prototypes using InfoNCE. The signs of the two gradients determine the perturbation direction. |
| **Interactive Prototypical Attack (IPA)** | Perturbs the support and query prototypes, then fuses them with channel attention. A second perturbation acts on sampled channel subsets before they feed back into both branches. |
| **Local-imbalance aware whitening** | Compares channel interactions before and after perturbation. At each stage the loss concentrates on the group of channel pairs that changed the most. |

During **inference**, the model retains channel sampling and attention. It
compares the refined prototype with each query location using cosine
similarity and a learned threshold to produce a foreground probability map.

<details>
<summary><strong>From the perturbation rule to the PyTorch code</strong></summary>

For a prototype $p$, the [released implementation](models/cdfs.py) applies

```math
p_{\mathrm{adv}} = p + \frac{16}{255}\mathbf{1}
+ \boldsymbol{\epsilon} \odot \left(\operatorname{sign}(g_{\mathrm{intra}}) + \operatorname{sign}(g_{\mathrm{inter}})\right).
```

Both gradients are taken with respect to copies of the support foreground
prototype. The step size is sampled independently for each of its 512 channels.
When the two signs disagree, their contributions cancel and only the fixed
offset remains.

- `FewShotSeg.forward` constructs prototypes, samples 256, 128 and 64 channels, and separates training from inference.
- `infoNCE` and `fgsm_attack` compute the contrastive term and apply the signed update.
- `Whitening` groups changes in channel outer products into five clusters and selects the one with the largest centroid.

The [training objective](train.py) combines weighted query negative
log-likelihood with four whitening terms, one per branch at each stage.
The model also returns alignment and prototype MSE losses, which this
training script leaves out of the objective.

</details>

## Quick start

From the repository root, run one CPU inference episode with random weights and synthetic tensors.
It requires no medical images or downloaded weights.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.4.0 torchvision==0.19.0 numpy==1.26.4
python -m tests.smoke
```

```text
CPU inference passed. Output shape (1, 2, 64, 64)
```

The [test](tests/smoke.py) checks that background and foreground probabilities
are finite and sum to one at each pixel. It was run with Python 3.9.19 on CPU.
For training and evaluation, install the remaining dependencies with
`python -m pip install -r requirements.txt`.

## CT to MRI

The included experiment trains on **abdominal CT** and evaluates on **CHAOS
T2-weighted MRI**. The [data guide](data/README.md) describes the required
NIfTI files, label maps and folds. The [checkpoint guide](checkpoints/README.md)
links to the encoder initialization and explains how to select an APP snapshot.

| Stage | Data and supervision | Settings in the scripts |
| :--- | :--- | :--- |
| [Train](scripts/train_ct2mr.sh) | CT slices paired through a shared supervoxel | 1-way, 1-shot · 45,000 updates · SGD |
| [Evaluate](scripts/test_ct2mr.sh) | One annotated MRI support volume per fold | Three support slices per organ · four query volumes |
| [Score](utils.py) | Liver, right kidney, left kidney and spleen | Mean Dice and IoU per organ · macro-average Dice |

After preparing the data and encoder weights, run fold 0 from the repository root.
The example uses the last snapshot from Sacred run `1`. Substitute your run ID
and selected checkpoint when they differ.

```bash
bash scripts/train_ct2mr.sh 0
bash scripts/test_ct2mr.sh 0 exps_train_on_ABDOMEN_CT/CDFS_train_ABDOMEN_CT_cv0/1/snapshots/45000.pth
```

> [!IMPORTANT]
> The benchmark uses ground-truth labels to select query slices that contain
> each organ. Scores apply to those slices. The saved masks omit the other
> slices and the original physical image geometry.

The repository contains the model and experiment code. Datasets, preprocessing
outputs and trained APP weights are external. CPU checks used synthetic inputs.
See the [published article](https://doi.org/10.1145/3832315) for benchmark
results and the [experiment notes](docs/experiments.md) for implementation
details, output paths and verification limits.

## Citation

```bibtex
@article{zhu2026app,
  author     = {Zhu, Yazhou and Wang, Shidong and Xin, Tong and Zhang, Haofeng},
  title      = {Adversarial Prototypical Perturbation for Cross-domain Few-shot Medical Image Segmentation},
  journal    = {ACM Transactions on Multimedia Computing, Communications, and Applications},
  year       = {2026},
  volume     = {22},
  number     = {8},
  articleno  = {234},
  numpages   = {27},
  doi        = {10.1145/3832315},
  url        = {https://doi.org/10.1145/3832315}
}
```

The training and evaluation scripts build on ADNet by Hansen et al.
The [augmentation code](dataloaders/image_transforms.py) adapts the transforms
credited to Ouyang et al. in [RPT](https://github.com/YazhouZhu19/RPT).
The architecture diagram comes from [Yazhou Zhu’s research homepage](https://yazhouzhu19.github.io/).

---

<p align="center">
  <strong>Related work</strong> &nbsp;·&nbsp;
  <a href="https://github.com/YazhouZhu19/RPT">RPT · MICCAI 2023</a> &nbsp;·&nbsp;
  <a href="https://github.com/YazhouZhu19/DSM">DSM · IEEE TIP 2025</a> &nbsp;·&nbsp;
  <a href="https://github.com/YazhouZhu19/MAUP">MAUP · MICCAI 2025</a>
</p>

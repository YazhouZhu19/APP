# Experiment notes

[APP](../README.md) · [Data and folds](../data/README.md) · [Checkpoints](../checkpoints/README.md)

## Run a fold

Use the [reference dependencies](../requirements.txt) and start in the
repository root. The scripts select CUDA when available and otherwise use
CPU. A GPU is recommended for full training. Set `CUDA_VISIBLE_DEVICES` to
choose a GPU and `NUM_WORKERS` to change the default of zero data-loader
workers. Training preloads the selected volumes into memory.

```bash
python -m pip install -r requirements.txt
bash scripts/train_ct2mr.sh 0
bash scripts/test_ct2mr.sh 0 exps_train_on_ABDOMEN_CT/CDFS_train_ABDOMEN_CT_cv0/1/snapshots/45000.pth
```

The training launcher accepts a list of folds such as `0 2 4`. With no
arguments, it runs 0 through 4 in sequence. Evaluate each fold separately
with its own checkpoint. The path above assumes the first Sacred run.
Choose the checkpoint selection rule before scoring the target set.

### Inspect the configuration

These commands print the Sacred settings without loading images or weights.

```bash
python train.py print_config with dataset=ABDOMEN_CT eval_fold=0 \
  'exclude_label=[1,6]' use_gt=False n_steps=45000 max_iters_per_load=3000 \
  seed=2021 save_snapshot_every=1000 lr_step_gamma=0.98 path.log_dir=./exps_train_on_ABDOMEN_CT
python test.py print_config with mode=test dataset=ABDOMEN_MR eval_fold=0 \
  supp_idx=2 n_part=3 'test_label=[1,2,3,4]' seed=2025 path.log_dir=./results
```

### Training

The [CT launcher](../scripts/train_ct2mr.sh) uses one support and one query
slice per episode, batch size 1, and 15 blocks of 3,000 updates. SGD starts
at 0.001 with momentum 0.9 and weight decay 0.0005. The learning rate is
multiplied by 0.98 at block boundaries. For a short custom run, set
`n_steps` and `max_iters_per_load` together. The [training loop](../train.py)
only executes complete blocks.

### Evaluation

The [MRI launcher](../scripts/test_ct2mr.sh) uses one labeled support volume
per fold. For each organ it samples three support slices near the centers of
equal intervals along the organ's extent. It splits each query's organ-positive
slices into three consecutive groups and pairs each group with its corresponding
support slice. Each forward pass receives one support slice and one query
slice. The mask of the query is used for slice selection and scoring only.

The [model](../models/cdfs.py) uses random channel permutations even during
inference. Record the seed, checkpoint, ordered input filenames, fold and
support index alongside any reported score.

| Output | Interpretation |
| :--- | :--- |
| `exps_train_on_ABDOMEN_CT/CDFS_train_ABDOMEN_CT_cv<fold>/<run>/` | Sacred configuration, log and snapshots |
| `results/CDFS_test_ABDOMEN_MR_cv<fold>/<run>/` | Evaluation log and per-organ masks in `interm_preds/` |
| `results.txt` | Latest unweighted mean of the four class Dice scores |
| `loss_values.txt` | Latest training run's query loss at each step |

The two text files at the repository root are overwritten on the next run
of the corresponding script. Preserve the individual Sacred logs.

Dice and IoU are computed per query volume and then averaged within each
organ. The [distance function](../utils.py) takes the larger of the two
directed Hausdorff distances between foreground voxel coordinates. It uses
the filtered slice stack, ignores physical spacing and returns zero when
either mask is empty. Treat this distance with care. It is unsuitable for
comparisons with HD95 in millimeters.

## Verification and provenance

- The [CPU check](../tests/smoke.py) exercises inference with a random
  encoder. A separate synthetic NIfTI run exercised a single optimizer
  step, checkpoint reload and 16 prediction exports across four organs
  and four query cases. It used a synthetic initialization fixture.
- The missing [joint augmentation module](../dataloaders/image_transforms.py)
  was reconstructed from the corresponding [RPT transforms](https://github.com/YazhouZhu19/RPT/blob/main/dataloaders/image_transforms.py).
  Seeded checks matched the local RPT implementation for square slices and
  isotropic zoom. Equivalence to the original APP training environment
  remains unverified.
- Full training on medical data, CUDA execution and reproduction of the
  [published scores](https://doi.org/10.1145/3832315) remain unverified.
  The [archived figures](figures/archive/) preserve the original assets.
  The two radar charts differ in several values and lack a common protocol
  description, so they are excluded from benchmark reporting.

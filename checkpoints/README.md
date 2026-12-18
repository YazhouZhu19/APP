# Model weights

[APP](../README.md) · [Data](../data/README.md) · [Experiments](../docs/experiments.md)

## Encoder initialization for training

Download the [DeepLabV3 ResNet-50 weights](https://download.pytorch.org/models/deeplabv3_resnet50_coco-cd0a2569.pth)
used by torchvision. From the repository root, this command verifies the
SHA-256 prefix in the filename and places the file in `checkpoints/`.

```bash
python -c "from torch.hub import load_state_dict_from_url as load; load('https://download.pytorch.org/models/deeplabv3_resnet50_coco-cd0a2569.pth', model_dir='checkpoints', check_hash=True, map_location='cpu', weights_only=True)"
```

If the weights are already on disk, set `APP_ENCODER_WEIGHTS` to the file path
before starting training. The [encoder](../models/encoder.py) uses matching
parameter names from this state dictionary. The DeepLabV3 checkpoint only
initializes the backbone.

## APP snapshots for evaluation

Training writes full `FewShotSeg` state dictionaries every 1,000 steps to
`exps_train_on_ABDOMEN_CT/CDFS_train_ABDOMEN_CT_cv<fold>/<run>/snapshots/<step>.pth`.

Pass the matching fold and a full APP snapshot to the test script. For example,
to evaluate step 45,000 from run 1 of fold 0, use

```bash
bash scripts/test_ct2mr.sh 0 exps_train_on_ABDOMEN_CT/CDFS_train_ABDOMEN_CT_cv0/1/snapshots/45000.pth
```

Evaluation loads the complete snapshot directly. It does not require a second
copy of the encoder weights. No trained APP snapshot is distributed here.
For a weight-free check, run `python -m tests.smoke`.

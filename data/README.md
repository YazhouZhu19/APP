# Abdominal CT and MRI data

[APP](../README.md) · [Experiments](../docs/experiments.md) · [Weights](../checkpoints/README.md)

The launchers expect prepared **SABS abdominal CT** and **CHAOS T2 MRI** volumes.
Obtain the scans under their respective data access terms. For examples of
preprocessing and supervoxel generation, see the related [RPT project](https://github.com/YazhouZhu19/RPT).
APP does not include the raw data, preprocessing scripts or a manifest of the
cases used in the paper.

## Directory layout

Use a numeric case ID for `<id>` and keep the same ID across an image, its
mask and its supervoxel map. All three volumes must share the same voxel grid.

```text
data/ABD/
├── ABDOMEN_CT/
│   ├── sabs_CT_normalized/
│   │   ├── image_<id>.nii.gz
│   │   └── label_<id>.nii.gz
│   └── supervoxels_5000/
│       └── supervoxel_<id>.nii.gz
└── ABDOMEN_MR/
    └── chaos_MR_T2_normalized/
        ├── image_<id>.nii.gz
        └── label_<id>.nii.gz
```

The [loader](../dataloaders/datasets.py) sorts each file list by the integer
after the final underscore. Verify that the CT image, label and supervoxel
lists contain exactly the same IDs. Files are paired by position. The loader
accepts supervoxel filenames beginning with `super`. It standardizes each
volume by its own mean and standard deviation, then repeats each grayscale
slice across three channels. Use nonconstant volumes and square slices.

## Labels and sampling

| Organ | CT label | MRI label |
| :--- | ---: | ---: |
| Liver | 6 | 1 |
| Right kidney | 2 | 2 |
| Left kidney | 3 | 3 |
| Spleen | 1 | 4 |

- Training uses supervoxel IDs as pseudo-labels. The CT anatomical labels are
  still read. With `exclude_label=[1,6]`, the current intersection rule removes
  slices containing **both** spleen and liver.
- Each training volume needs an eligible foreground supervoxel on consecutive
  slices. The default size test requires at least 200 pixels on one of the
  two slices. Ineligible volumes can stall the sampler.
- Evaluation uses one MRI support volume per fold. Each organ must occur in
  the support and query volumes. The evaluator retains only slices containing
  that organ.

## Fold membership

The [fold definitions](../dataloaders/dataset_specifics.py) refer to zero-based
positions in the numerically sorted file lists. Both modalities use the
following indices. The CT loader excludes these positions and the MRI loader
selects them. Every MRI fold uses position 2 **within the selected list** as
support, then evaluates the other four volumes.

| Fold | Sorted positions | MRI support position in the full list |
| ---: | :--- | ---: |
| 0 | 0, 1, 2, 3, 4 | 2 |
| 1 | 4, 5, 6, 7, 8 | 6 |
| 2 | 8, 9, 10, 11, 12 | 10 |
| 3 | 12, 13, 14, 15, 16 | 14 |
| 4 | 0, 16, 17, 18, 19 | 17 |

Adjacent folds share boundary cases. A five-fold summary can therefore
include a case more than once. Keep the ordered case lists with your run logs.

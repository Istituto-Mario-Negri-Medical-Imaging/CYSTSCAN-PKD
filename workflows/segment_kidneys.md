# Workflow: kidney and cyst segmentation, then cyst counting

## Objective

Segment the kidney and the cysts in a µCT scan of an excised rat kidney with a
pre-trained nnU-Net v2 model, then count the cysts with the published
parameters.

The models were trained on µCT scans of excised PCK and Sprague-Dawley rat
kidneys (Dataset 1) and tested on scans from a second scanner (Dataset 2).
Scans of other species, in vivo scans or scans at a very different resolution
are outside what they were validated on.

## Prerequisites

- Python 3.10 or later, preferably in a dedicated virtual environment.
- An NVIDIA GPU with CUDA for practical run times.
- The package with its segmentation extra, installed from the repository root
  (this installs nnU-Net v2, PyTorch, SimpleITK, requests and tqdm):

```bash
pip install -e ".[segmentation]"
```

---

## Inputs

| Item | Description |
|------|-------------|
| `scan.nii.gz` | µCT scan of one excised kidney, 3-D NIfTI. A trailing `_0000` (nnU-Net channel suffix) is accepted. |
| Model name | `n5`, `n10`, `n15`, `n20` (µCT + Sobel input) or `n5_1C` (µCT only) |

> **Which model?** Use `n20` (trained on 20 scans). On the external test set it
> gave the best cyst segmentation (Table 3 of the paper). `n5`, `n10` and `n15`
> reproduce the paper's training-set-size comparison; `n5_1C` is the
> single-channel baseline used to assess the Sobel channel.

---

## Step 1: segment

```bash
cystscan segment \
    --input  path/to/scan.nii.gz \
    --model  n20 \
    --output path/to/masks/ \
    --models-dir ./models/
```

At the first run the model weights (about 1.2 GB) are downloaded from Zenodo
([10.5281/zenodo.19097241](https://doi.org/10.5281/zenodo.19097241)) into
`--models-dir` and checked against the md5 listed in the record. Later runs
reuse them.

**Output:** one mask per scan in `path/to/masks/`, named after the case id
(`KRATS_024_0000.nii.gz` gives `KRATS_024.nii.gz`), with labels `0`
background, `1` kidney, `2` cysts.

---

## Step 2: count

```bash
cystscan count \
    --input-dir path/to/masks/ \
    --output    path/to/cyst_counts.csv
```

The counting applies the published parameters
(`cystscan/data/published_params.json`) to every `.nii.gz` mask in the folder.

**Output:** counts printed per case and, with `--output`, a CSV with columns
`case_id, cyst_count`.

---

## Both steps in sequence

```bash
OUT=results/my_case

cystscan segment --input scan.nii.gz --model n20 \
    --output $OUT/masks/ --models-dir ./models/

cystscan count --input-dir $OUT/masks/ --output $OUT/cyst_counts.csv
```

The older module commands (`python -m segmentation.run_inference`,
`python -m segmentation.count_cysts`) take the same options and still work.

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `checksum mismatch for <model>` | The download was corrupt and has been deleted; run the command again. |
| `Unknown model` | Use one of `n5`, `n10`, `n15`, `n20`, `n5_1C`. |
| `nnUNetv2_predict` not found | nnU-Net is not installed in the Python environment that runs `cystscan`: run `pip install -e ".[segmentation]"` in that environment. |
| Out of GPU memory | nnU-Net falls back to CPU arrays and finishes, more slowly. Free the GPU, or use a GPU with more memory. |
| Counts far from what you expect | Check that cysts carry label `2` and that the scan resolution is close to the paper's (about 27-30 µm isotropic): the counting works in voxels and ignores the spacing in the header. Counts on automatic masks can also differ from counts on manually corrected masks, because the peak-based count reacts to small boundary differences. |

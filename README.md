# DeepDP-TGMM

### Amortized Non-Parametric Clustering for Hyperspherical Self-Supervised Representations

**Cyril Kana Tepakbong, Kévin Bouchard, Julien Maitre**  
CVPR 2026 Findings · Université du Québec à Chicoutimi (UQAC)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Cyrilkt/DeepDP-TGMM/blob/v1.0.0/notebooks/DeepDP_TGMM_Colab.ipynb)

Try DeepDP-TGMM directly in Colab using a T4 GPU. The notebook installs the dependencies, downloads the embeddings and runs the selected paper benchmark. The default lightweight example uses MoCo v3 on imbalanced ImageNet-10.

## Overview

DeepDP-TGMM is a plug-and-play non-parametric clustering method for fixed self-supervised representations. It combines tangent-space Gaussian mixtures with amortized Bayesian EM and geometry-aware split–merge refinement. The number of clusters adapts during training rather than being specified in advance.

- **Hyperspherical modeling:** tangent-space Gaussians capture anisotropic clusters on the unit sphere.
- **Amortized inference:** neural networks estimate cluster and subcluster responsibilities.
- **Adaptive clustering:** Dirichlet-process split–merge refinement learns the number of clusters from the data.
- **Fixed embeddings:** compatible with precomputed representations from different SSL encoders.

## Installation

Use Python 3.9 with PyTorch 1.11 and PyTorch Lightning 1.2.10. The following commands install the Linux/NVIDIA CUDA 11.3 configuration.

```bash
git clone https://github.com/Cyrilkt/DeepDP-TGMM.git
cd DeepDP-TGMM
conda env create -f environment.yml
conda activate deepdp-tgmm
python -m pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
python -m pip install -r requirements.txt
python -m pip check
```

For CPU-only usage, install the corresponding `+cpu` PyTorch and torchvision wheels instead. Use `pip<24.1` for compatibility with Lightning 1.2.10. Optional remote logging and FAISS dependencies are listed in `requirements-optional.txt`.

## Pretrained embeddings

The data package covers 12 balanced and imbalanced benchmark configurations from the paper:

| SSL encoder | Dataset | Embedding dimension | Variants |
|---|---|---:|---|
| BYOL | CIFAR-10 | 128 | Balanced / Imbalanced |
| SimSiam | CIFAR-20 | 128 | Balanced / Imbalanced |
| SimSiam | ImageNet-10 | 128 | Balanced / Imbalanced |
| MoCo v1 | CIFAR-10 | 64 | Balanced / Imbalanced |
| MoCo v1 | CIFAR-20 | 128 | Balanced / Imbalanced |
| MoCo v3 | ImageNet-10 | 128 | Balanced / Imbalanced |

Download the [complete embeddings archive](https://github.com/Cyrilkt/DeepDP-TGMM/releases/download/v1.0.0/DeepDP_TGMM_PAPER_EMBEDDINGS_12.zip) (~206 MiB) or the [lightweight ImageNet-10 IMB example](https://github.com/Cyrilkt/DeepDP-TGMM/releases/download/v1.0.0/DeepDP_TGMM_ImageNet10_IMB.zip) (~9 MiB) from the [release](https://github.com/Cyrilkt/DeepDP-TGMM/releases/tag/v1.0.0). For the complete archive, prepare the embeddings from the repository root:

```bash
python reproduction/paper_benchmark.py prepare --repo . \
  --zip /path/to/DeepDP_TGMM_PAPER_EMBEDDINGS_12.zip
```

The files are verified against SHA-256 checksums and placed in `pretrained_embeddings/paper_v1/<encoder>/<dataset>/<variant>/`.

For the lightweight archive, add `--case mocov3/imagenet10/imbalanced` to the preparation command and use the example archive path instead.

## Quick start

For example, run DeepDP-TGMM on MoCo v3 embeddings of imbalanced ImageNet-10:

```bash
python reproduction/paper_benchmark.py run --repo . \
  --case mocov3/imagenet10/imbalanced --seed 20 --gpu 0 \
  --workers 0 --logs outputs/paper_runs
```

This command uses the experimental hyperparameters listed in the paper configuration manifest. Results include clustering accuracy (ACC), normalized mutual information (NMI), adjusted Rand index (ARI), and the number of inferred clusters (K). The paper evaluates ImageNet-10 on its training split and CIFAR on its validation/test split. A single run with a new seed need not equal the reported mean.

To list the other configurations and options:

```bash
python reproduction/paper_benchmark.py run --help
python DeepDP_TGMM.py --help
```

The [experiment manifest](reproduction/paper_embeddings_manifest.json) provides all 12 configurations, hyperparameters, reference metrics, evaluation splits and file checksums.

## Use your own embeddings

Prepare a directory with tensors or NumPy arrays serialized using `torch.save`:

```text
my_embeddings/
├── train_data.pt       # [N, D] feature matrix (required)
├── train_labels.pt     # [N] class IDs (optional, for evaluation)
├── test_data.pt        # [M, D] feature matrix (optional)
└── test_labels.pt      # [M] class IDs (optional, for evaluation)
```

Example without ground-truth labels:

```bash
python DeepDP_TGMM.py --dataset custom --dir ./my_embeddings \
  --offline --gpus 0 --init_k 3 --max_epochs 200 --lr 0.002 \
  --batch-size 128 --transform_input_data None --prior_kappa 0.005 \
  --alpha 10 --prior_sigma_choice isotropic --prior_sigma_scale 0.3 \
  --n_sub 2 --freeze_mus_submus_after_splitmerge 2 --compute_params_every 1 \
  --n_merge 4 --how_to_init_mu kmeans --how_to_init_mu_sub kmeans \
  --split_merge_every_n_epochs 20 --seed 20 --num-workers 0
```

Add `--use_labels_for_eval` if ground-truth labels are provided (including test labels if a test set is supplied). Labels are used for evaluation, not as training targets. Use finite, nonzero embeddings and load only trusted serialized files. `--transform_input_data None` leaves external preprocessing unchanged; the model applies its internal L2 normalization.

`--init_k` specifies an initial cluster count, not a fixed target. Adapt the prior scale and degrees of freedom to your embedding distribution and dimension. By default, `NIW_prior_nu` is set to D+2. Use one visible GPU (`--gpus 0`) or omit `--gpus` for CPU execution. See the command-line help for additional options.

## Citation

If you use DeepDP-TGMM in your research, please cite:

```bibtex
@inproceedings{KanaTepakbong2026DeepDPTGMM,
  title={DeepDP-TGMM: Amortized Non-Parametric Clustering for Hyperspherical Self-Supervised Representations},
  author={Kana Tepakbong, Cyril and Bouchard, K{\'e}vin and Maitre, Julien},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Findings},
  year={2026}
}
```

## Acknowledgments and license

DeepDP-TGMM builds on the [DeepDPM](https://github.com/BGU-CS-VIL/DeepDPM) framework (Ronen, Finder and Freifeld, CVPR 2022) and the geometric foundations of DP-TGMM (Straub et al., AISTATS 2015). See `LICENSE`, `LICENSE-DeepDPM` and the attribution notices in the relevant source files.

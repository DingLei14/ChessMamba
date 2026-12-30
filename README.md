# ChessMamba

<p align="center">
  <b>ChessMamba: Structure-Aware Interleaving of State Spaces for Change Detection in Remote Sensing Images</b>
</p>

<p align="center">
  Lei Ding, Tong Liu, Xuanguang Liu, Xiangyun Liu, Haitao Guo, Yuxin Hu
</p>

<p align="center">
  <a href="https://www.sciencedirect.com/science/article/pii/S0924271626006507">ISPRS Journal of Photogrammetry and Remote Sensing, 2027</a>
  ·
  <a href="https://doi.org/10.1016/j.isprsjprs.2026.12.024">DOI: 10.1016/j.isprsjprs.2026.12.024</a>
</p>

<p align="center">
  Reference implementation for binary, semantic, and multimodal multiclass change detection.
</p>

ChessMamba couples a Spatial-Mamba encoder with a lightweight cross-source decoder. Homogeneous optical pairs share one encoder; heterogeneous optical-SAR pairs use two unshared encoders. LEVIR-CD, SECOND, BRIGHT, and Delta-SN6 share the same evaluation protocol, with SECOND using its own training recipe.

<p align="center">
  <img src="assets/fig1_overview.png" alt="Overview of ChessMamba" width="920"/>
</p>

<p align="center">
  <i>Figure 1. Overview of ChessMamba. ChessMamba blocks perform cross-temporal interaction inside state-space propagation.</i>
</p>

## Highlights

- **Chessboard Shuffle** interleaves bi-temporal tokens and applies snake scanning, so cross-phase neighbors sit at sequence distance one.
- **Chess-aware state fusion** keeps the same-color neighborhood of the Spatial-Mamba fusion kernel. BCD and MCD apply it in the encoder; SCD keeps the original Spatial-Mamba encoder and applies Chessboard Shuffle in the change decoder.
- Shared Spatial-Mamba weights are used for BCD and SCD. SCD uses a UPer semantic decoder on the encoder pyramid. BRIGHT and Delta-SN6 use unshared dual encoders.
- Task heads cover LEVIR-CD, SECOND, BRIGHT, and Delta-SN6. SECOND uses a separate training recipe.

<p align="center">
  <img src="assets/fig2_chessmamba_block.png" alt="ChessMamba block" width="900"/>
</p>

<p align="center">
  <i>Figure 2. Computation inside one ChessMamba block: chessboard interleaving followed by a row-wise snake scan.</i>
</p>

<table>
  <tr>
    <td align="center" width="42%">
      <img src="assets/fig3_mono_context.png" alt="Mono-context aggregation" width="360"/>
      <br/>
      <i>Figure 3. Chess-aware mono-context aggregation on the Spatial-Mamba fusion neighborhood.</i>
    </td>
    <td align="center" width="58%">
      <img src="assets/fig4_task_variants.png" alt="Task-specific ChessMamba variants" width="460"/>
      <br/>
      <i>Figure 4. BCD, SCD, and MCD variants of ChessMamba.</i>
    </td>
  </tr>
</table>

## Results

Numbers below are the paper results on the official test splits.

### LEVIR-CD (BCD)

| Method | OA | Precision | Recall | F<sub>1</sub> | IoU |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ChessMamba | 99.20 | 93.37 | 90.68 | 92.01 | **85.20** |

### SECOND (SCD)

| Method | OA | mIoU | SeK | F<sub>scd</sub> |
| :--- | ---: | ---: | ---: | ---: |
| ChessMamba | **90.08** | 73.62 | **24.80** | **65.32** |

### BRIGHT (MCD / BDA)

| Method | OA | mIoU | F<sub>1</sub><sup>clf</sup> | F<sub>1</sub><sup>loc</sup> |
| :--- | ---: | ---: | ---: | ---: |
| ChessMamba | 96.39 | **68.40** | **71.42** | 90.92 |

### Delta-SN6 (MCD)

| Method | OA | mIoU | F<sub>1</sub><sup>clf</sup> | F<sub>1</sub><sup>loc</sup> |
| :--- | ---: | ---: | ---: | ---: |
| ChessMamba | 99.68 | **93.40** | **95.96** | 96.37 |

## Installation

ChessMamba needs a CUDA GPU, PyTorch, and the Spatial-Mamba selective-scan kernel.

```bash
conda create -n chessmamba python=3.10 -y
conda activate chessmamba
pip install -r requirements.txt
bash scripts/build_kernels.sh
```

`scripts/build_kernels.sh` compiles `selective_scan_cuda_oflex_rh`. The compile is memory-heavy; `MAX_JOBS=1` is the default. The optional `dwconv2d` kernel is used when available; otherwise state fusion falls back to grouped convolution.

## Pretrained weights

Training starts from the ADE20K Spatial-Mamba tiny checkpoint:

```text
models/spatial_mamba/pretrained/upernet_spatialmamba_4xb4-160k_ade20k-512x512_tiny_iter_144000.pth
```

The file is about 671 MB and is hosted on the GitHub Release, not in the Git tree.

Download the asset from the release page:

```bash
gh release download v1.0 \
  --repo DingLei14/ChessMamba \
  --pattern "*.pth" \
  --dir models/spatial_mamba/pretrained
```

Release page: [ChessMamba v1.0](https://github.com/DingLei14/ChessMamba/releases/tag/v1.0)

The same checkpoint is also published by [Spatial-Mamba](https://github.com/EdwardChasel/Spatial-Mamba): [Google Drive](https://drive.google.com/file/d/1ngRweMh6vLjfZ43fb_o_ZyHs6psxb6Ix/view?usp=drive_link).

## Datasets

Set `--data-root` to the dataset directory.

| Dataset | Task | Sensors | Layout |
| :--- | :--- | :--- | :--- |
| LEVIR-CD | BCD | optical | `train\|val\|test/{A,B,label}` |
| SECOND | SCD | optical | `train\|train_pool/{im1,im2,label1,label2}` and `test/{im1,im2,label1,label2}` |
| BRIGHT | MCD | optical + SAR | `pre-event/`, `post-event/`, `target/`, `splitname/standard_ML/` |
| Delta-SN6 | MCD | optical + SAR | `train\|val\|test/{opt,sar,label}` |

**LEVIR-CD**

```text
LEVIR-CD/
  train|val|test/
    A/
    B/
    label/
```

**SECOND**

```text
SECOND/
  train/ or train_pool/
    im1/
    im2/
    label1/
    label2/
  test/
    im1/
    im2/
    label1/
    label2/
```

The official SECOND release provides 2968 train pairs and 1694 test pairs. ChessMamba reads the 4:1 train/val split from `datasets/second_split.yaml` (2375 train / 593 val), matching the lists published with Bi-SRNet and SCanNet. Pre-split `train/` and `val/` folders are also accepted. SECOND labels may be RGB palette maps or single-channel index maps. The seven classes are unchanged, water, ground, low vegetation, tree, building, and playground.

**BRIGHT**

```text
BRIGHT/
  pre-event/
  post-event/
  target/
  splitname/standard_ML/{train,val,test}_set.txt
```

**Delta-SN6**

We also release Delta-SN6, a multiclass optical-SAR change detection dataset built from SpaceNet 6 over Rotterdam. It provides co-registered 0.5 m optical and fully polarimetric SAR images from 2007 and 2019, cropped into 900 × 900 tiles, with 2,818 annotated change instances. The labels cover directed building, road, and water changes. The dataset is split into 50% training, 20% validation, and 30% testing.

<p align="center">
  <img src="assets/delta_sn6_overview.jpg" alt="Delta-SN6 dataset overview" width="920"/>
</p>

<p align="center">
  <i>Delta-SN6 provides multimodal and multi-temporal remote sensing images with ground-truth change labels.</i>
</p>

- Download: [Baidu Netdisk](https://pan.baidu.com/s/1xnZo_1lnuusBY2LtmflQbQ), extraction code `uwaa`
- Paper: [Prior-guided Fusion of Multimodal Features for Change Detection in Optical-SAR Images](https://arxiv.org/abs/2604.05527)
- Code: [liuxuanguang/FSTS-Net](https://github.com/liuxuanguang/FSTS-Net)

```text
Delta-SN6/
  train|val|test/
    opt/
    sar/
    label/
```

Delta-SN6 labels are index maps with classes `BG`, `AB`, `AR`, `AW`, `DB`, `DR`, and `DW`.

## Training

| Item | Setting |
| :--- | :--- |
| Epochs | 50 |
| Batch size | 6 for LEVIR-CD / BRIGHT / Delta-SN6; 4 for SECOND |
| Optimizer | AdamW, lr = 5 × 10<sup>−4</sup>, weight decay = 5 × 10<sup>−4</sup> |
| Schedule | polynomial decay (1 − t / T)<sup>1.5</sup> |
| Crop | 512 |
| Augmentation | eight dihedral transforms; SECOND also uses independent color jitter |
| Model selection | best validation IoU (BCD), F<sub>scd</sub> (SECOND), or mIoU (MCD), without TTA |

```bash
python train.py --config configs/levir_bcd.yaml --data-root /path/to/LEVIR-CD
python train.py --config configs/second_scd.yaml --data-root /path/to/SECOND
python train.py --config configs/bright_mcd.yaml --data-root /path/to/BRIGHT
python train.py --config configs/delta_sn6_mcd.yaml --data-root /path/to/Delta-SN6
```

Use `--allow-no-pretrain` only when you intentionally want to train without the Spatial-Mamba initialization.

Checkpoints are written to `outputs/<experiment>/best.pth`.

## Evaluation

Test images are covered by 512 windows at the original resolution. Overlapping logits are averaged, then four-way flip TTA is applied.

```bash
python test.py --config configs/levir_bcd.yaml --data-root /path/to/LEVIR-CD --checkpoint outputs/levir_bcd/best.pth
python test.py --config configs/second_scd.yaml --data-root /path/to/SECOND --checkpoint outputs/second_scd/best.pth
python test.py --config configs/bright_mcd.yaml --data-root /path/to/BRIGHT --checkpoint outputs/bright_mcd/best.pth
python test.py --config configs/delta_sn6_mcd.yaml --data-root /path/to/Delta-SN6 --checkpoint outputs/delta_sn6_mcd/best.pth
```

SECOND images are already 512 and are evaluated without tiling. Use `--no-tta` to disable flip ensembling.

## Repository layout

```text
ChessMamba/
  assets/                    # paper figures and the Delta-SN6 overview
  configs/                   # paper-protocol experiment configs
  datasets/                  # LEVIR-CD, SECOND, BRIGHT, Delta-SN6 loaders and the SECOND split
  models/
    chessmamba.py            # Chessboard Shuffle, decoder, and task heads
    pretrained.py            # Spatial-Mamba checkpoint lookup
    dysample.py
    spatial_mamba/           # Spatial-Mamba encoder and kernels
  utils/                     # losses, metrics, sliding-window evaluation
  scripts/build_kernels.sh
  train.py
  test.py
```

## Related SCD work

Listed from newest to oldest:

- [GSTM-SCD](https://github.com/liuxuanguang/GSTM-SCD)
- [SCanNet](https://github.com/DingLei14/SCanNet)
- [Bi-SRNet](https://github.com/DingLei14/Bi-SRNet)

## Citation

If you use ChessMamba, please cite the published paper:

Ding, L., Liu, T., Liu, X., Liu, X., Guo, H., Hu, Y., 2027. ChessMamba: Structure-aware interleaving of state spaces for change detection in remote sensing images. *ISPRS Journal of Photogrammetry and Remote Sensing* 244, 996–1008. [https://doi.org/10.1016/j.isprsjprs.2026.12.024](https://doi.org/10.1016/j.isprsjprs.2026.12.024)

Official version: [https://www.sciencedirect.com/science/article/pii/S0924271626006507](https://www.sciencedirect.com/science/article/pii/S0924271626006507)

```bibtex
@article{ding2027chessmamba,
  title   = {ChessMamba: Structure-aware interleaving of state spaces for change detection in remote sensing images},
  author  = {Ding, Lei and Liu, Tong and Liu, Xuanguang and Liu, Xiangyun and Guo, Haitao and Hu, Yuxin},
  journal = {ISPRS Journal of Photogrammetry and Remote Sensing},
  volume  = {244},
  pages   = {996--1008},
  year    = {2027},
  doi     = {10.1016/j.isprsjprs.2026.12.024},
  url     = {https://www.sciencedirect.com/science/article/pii/S0924271626006507}
}
```

## Acknowledgements

The encoder and CUDA kernels are adapted from [Spatial-Mamba](https://github.com/EdwardChasel/Spatial-Mamba). See `models/spatial_mamba/LICENSE` for the Spatial-Mamba license.

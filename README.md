# ChessMamba

**ChessMamba: Structure-Aware Interleaving of State Spaces for Change Detection in Remote Sensing Images**

Lei Ding, Tong Liu, Xuanguang Liu, Xiangyun Liu, Haitao Guo, Yuxin Hu

This repository is the reference implementation of ChessMamba. The model couples a Spatial-Mamba encoder with a lightweight cross-source decoder for binary change detection (BCD), semantic change detection (SCD), and multimodal multiclass change detection (MCD).

The accompanying paper is [`ChessMamba_ISPRS_Revised.pdf`](ChessMamba_ISPRS_Revised.pdf).

## Highlights

- **Chessboard Shuffle** interleaves bi-temporal tokens and applies snake scanning so cross-phase neighbors sit at sequence distance one.
- **MCA-SSM / MCA-SF** refine the emitted state with mono-context dilated fusion at rates `{1, 2, 4}`.
- A shared Spatial-Mamba encoder is used for homogeneous optical pairs (BCD, SCD). Heterogeneous optical-SAR pairs (BRIGHT, Delta-SN6) use two unshared encoders.
- Task heads cover LEVIR-CD, SECOND, BRIGHT, and Delta-SN6 under one training and evaluation protocol.

## Results

Numbers below are the paper results on the official test splits.

| Dataset | Task | Metrics |
| --- | --- | --- |
| LEVIR-CD | BCD | IoU 85.20 / F1 92.01 / OA 99.20 |
| SECOND | SCD | OA 90.08 / mIoU 73.62 / SeK 24.80 / Fscd 65.32 |
| BRIGHT | MCD | mIoU 68.40 / F_clf 71.42 / F_loc 90.92 / OA 96.39 |
| Delta-SN6 | MCD | mIoU 93.40 / F_clf 95.96 / F_loc 96.37 / OA 99.68 |

## Installation

ChessMamba needs a CUDA GPU, PyTorch, and the Spatial-Mamba selective-scan kernel.

```bash
conda create -n chessmamba python=3.10 -y
conda activate chessmamba
pip install -r requirements.txt
bash scripts/build_kernels.sh
```

`scripts/build_kernels.sh` compiles `selective_scan_cuda_oflex_rh`. The compile is memory-heavy; `MAX_JOBS=1` is the default. The optional `dwconv2d` kernel is used when available; otherwise MCA-SF falls back to grouped convolution. Runtime inference and training require a CUDA GPU.

Download the ADE20K Spatial-Mamba tiny checkpoint from the [Spatial-Mamba](https://github.com/EdwardChasel/Spatial-Mamba) release table and place it at:

```text
models/spatial_mamba/pretrained/upernet_spatialmamba_4xb4-160k_ade20k-512x512_tiny_iter_144000.pth
```

The checkpoint is about 671 MB, so it is not stored in this GitHub repository.

## Datasets

Set `--data-root` to the dataset directory. The loaders expect the following layouts.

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
  train|val|test/
    im1/
    im2/
    label1/
    label2/
```

SECOND labels may be RGB palette maps or single-channel index maps. The seven classes are unchanged, water, ground, low vegetation, tree, building, and playground.

**BRIGHT**

```text
BRIGHT/
  pre-event/
  post-event/
  target/
  splitname/standard_ML/{train,val,test}_set.txt
```

**Delta-SN6**

```text
Delta-SN6/
  train|val|test/
    opt/
    sar/
    label/
```

Delta-SN6 labels are index maps with classes `BG, AB, AR, AW, DB, DR, DW`.

## Training

All configs follow the paper protocol: 50 epochs, batch size 6, AdamW (`lr=5e-4`, `weight_decay=5e-4`), polynomial decay `(1 - t/T)^1.5`, 512 crops, and eight dihedral transforms. The checkpoint with the best validation IoU (BCD) or mIoU (SCD/MCD) is kept. Validation for model selection does not use test-time augmentation.

```bash
python train.py --config configs/levir_bcd.yaml --data-root /path/to/LEVIR-CD
python train.py --config configs/second_scd.yaml --data-root /path/to/SECOND
python train.py --config configs/bright_mcd.yaml --data-root /path/to/BRIGHT
python train.py --config configs/delta_sn6_mcd.yaml --data-root /path/to/Delta-SN6
```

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
  configs/                 # paper-protocol experiment configs
  datasets/                # LEVIR-CD, SECOND, BRIGHT, Delta-SN6 loaders
  models/
    chessmamba.py          # Chessboard Shuffle, MCA-SSM, decoder, task heads
    dysample.py
    spatial_mamba/         # Spatial-Mamba encoder, kernels, ADE20K weights
  utils/                   # losses, metrics, sliding-window evaluation
  scripts/build_kernels.sh
  train.py
  test.py
```

## Citation

```bibtex
@article{ding2026chessmamba,
  title   = {ChessMamba: Structure-Aware Interleaving of State Spaces for Change Detection in Remote Sensing Images},
  author  = {Ding, Lei and Liu, Tong and Liu, Xuanguang and Liu, Xiangyun and Guo, Haitao and Hu, Yuxin},
  journal = {ISPRS Journal of Photogrammetry and Remote Sensing}
}
```

## Acknowledgements

The encoder and CUDA kernels are adapted from [Spatial-Mamba](https://github.com/EdwardChasel/Spatial-Mamba). See `models/spatial_mamba/LICENSE` for the Spatial-Mamba license.

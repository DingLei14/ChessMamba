# ChessMamba

<p align="center">
  <b>ChessMamba: Structure-Aware Interleaving of State Spaces for Change Detection in Remote Sensing Images</b>
</p>

<p align="center">
  Lei Ding, Tong Liu, Xuanguang Liu, Xiangyun Liu, Haitao Guo, Yuxin Hu
</p>

<p align="center">
  <a href="https://www.sciencedirect.com/science/article/pii/S0924271626006507">Paper</a>
  ·
  <a href="https://doi.org/10.1016/j.isprsjprs.2026.12.024">DOI</a>
  ·
  <a href="https://github.com/DingLei14/ChessMamba/releases/tag/v1.0">Weights</a>
</p>

<p align="center">
  Reference implementation for binary, semantic, and multimodal multiclass change detection.
</p>

ChessMamba couples a Spatial-Mamba encoder with a lightweight cross-source decoder for change detection in remote sensing images.

<p align="center">
  <img src="assets/fig1_overview.png" alt="Overview of ChessMamba" width="920"/>
</p>

## Highlights

- **Chessboard Shuffle** interleaves bi-temporal tokens and applies snake scanning, so cross-phase neighbors sit at sequence distance one.
- **MCA-SSM / MCA-SF** refine the emitted state with mono-context dilated fusion at rates `{1, 2, 4}`.
- One framework covers LEVIR-CD, SECOND, BRIGHT, and Delta-SN6.

<p align="center">
  <img src="assets/fig2_chessmamba_block.png" alt="ChessMamba block" width="860"/>
</p>

<table>
  <tr>
    <td align="center" width="42%">
      <img src="assets/fig3_mono_context.png" alt="Mono-context aggregation" width="340"/>
    </td>
    <td align="center" width="58%">
      <img src="assets/fig4_task_variants.png" alt="Task-specific ChessMamba variants" width="460"/>
    </td>
  </tr>
</table>

## Results

| Dataset | Task | OA | Main metric |
| :--- | :--- | ---: | :--- |
| LEVIR-CD | BCD | 99.20 | IoU **85.20** |
| SECOND | SCD | **90.08** | SeK **24.80** / F<sub>scd</sub> **65.32** |
| BRIGHT | MCD | 96.39 | mIoU **68.40** |
| Delta-SN6 | MCD | 99.68 | mIoU **93.40** |

## Getting started

```bash
conda create -n chessmamba python=3.10 -y
conda activate chessmamba
pip install -r requirements.txt
bash scripts/build_kernels.sh
```

Download the Spatial-Mamba initialization weights to `models/spatial_mamba/pretrained/`:

```bash
gh release download v1.0 \
  --repo DingLei14/ChessMamba \
  --pattern "*.pth" \
  --dir models/spatial_mamba/pretrained
```

The same checkpoint is also available from [Spatial-Mamba](https://github.com/EdwardChasel/Spatial-Mamba).

### Train

```bash
python train.py --config configs/levir_bcd.yaml --data-root /path/to/LEVIR-CD
python train.py --config configs/second_scd.yaml --data-root /path/to/SECOND
python train.py --config configs/bright_mcd.yaml --data-root /path/to/BRIGHT
python train.py --config configs/delta_sn6_mcd.yaml --data-root /path/to/Delta-SN6
```

### Test

```bash
python test.py --config configs/levir_bcd.yaml --data-root /path/to/LEVIR-CD --checkpoint outputs/levir_bcd/best.pth
python test.py --config configs/second_scd.yaml --data-root /path/to/SECOND --checkpoint outputs/second_scd/best.pth
python test.py --config configs/bright_mcd.yaml --data-root /path/to/BRIGHT --checkpoint outputs/bright_mcd/best.pth
python test.py --config configs/delta_sn6_mcd.yaml --data-root /path/to/Delta-SN6 --checkpoint outputs/delta_sn6_mcd/best.pth
```

## Datasets

| Dataset | Task | Sensors | Layout |
| :--- | :--- | :--- | :--- |
| LEVIR-CD | BCD | optical | `train\|val\|test/{A,B,label}` |
| SECOND | SCD | optical | `train\|train_pool/{im1,im2,label1,label2}` and `test/{im1,im2,label1,label2}` |
| BRIGHT | MCD | optical + SAR | `pre-event/`, `post-event/`, `target/`, `splitname/standard_ML/` |
| Delta-SN6 | MCD | optical + SAR | `train\|val\|test/{opt,sar,label}` |

We also release Delta-SN6, a multiclass optical-SAR change detection dataset built from SpaceNet 6 over Rotterdam. It provides co-registered 0.5 m optical and fully polarimetric SAR images from 2007 and 2019, with directed building, road, and water changes.

<p align="center">
  <img src="assets/delta_sn6_overview.jpg" alt="Delta-SN6 dataset overview" width="920"/>
</p>

- Download: [Baidu Netdisk](https://pan.baidu.com/s/1xnZo_1lnuusBY2LtmflQbQ), extraction code `uwaa`
- Paper: [arXiv:2604.05527](https://arxiv.org/abs/2604.05527)
- Code: [liuxuanguang/FSTS-Net](https://github.com/liuxuanguang/FSTS-Net)

## Related SCD work

- [GSTM-SCD](https://github.com/liuxuanguang/GSTM-SCD)
- [SCanNet](https://github.com/DingLei14/SCanNet)
- [Bi-SRNet](https://github.com/DingLei14/Bi-SRNet)

## Citation

If you use ChessMamba, please cite:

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

The encoder and CUDA kernels are adapted from [Spatial-Mamba](https://github.com/EdwardChasel/Spatial-Mamba).

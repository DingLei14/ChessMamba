"""ChessMamba: Chessboard Shuffle and cross-temporal state-space decoding."""

from __future__ import annotations

import pickle
import sys
import warnings
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dysample import DySample
from .pretrained import resolve_pretrained_path

_SPATIAL_ROOT = Path(__file__).resolve().parent / "spatial_mamba"
_DWCONV_ROOT = _SPATIAL_ROOT / "kernels" / "dwconv2d"
if str(_DWCONV_ROOT) not in sys.path:
    sys.path.insert(0, str(_DWCONV_ROOT))

from .spatial_mamba.classification.models.spatialmamba import (  # noqa: E402
    Backbone_SpatialMamba,
    StructureAwareSSM,
)

try:
    from Dwconv.dwconv_layer import DepthwiseFunction
except Exception:
    DepthwiseFunction = None

# ADE20K Spatial-Mamba tiny uses depths [2, 4, 8, 4]. SpatialMamba defaults to [2, 2, 9, 2].
TINY_DEPTHS = (2, 4, 8, 4)
TINY_DIMS = (64, 128, 256, 512)


class _MmMeta(type):
    def __getattr__(cls, name):
        def _call(*args, **kwargs):
            return cls()

        return _call


class _MmDummy(metaclass=_MmMeta):
    """Stand-in so ADE20K checkpoints can unpickle without installing mmengine."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


class _MmUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith(("mmengine", "mmcv", "mmdet", "mmseg", "mmpretrain")):
            return _MmDummy
        return super().find_class(module, name)


def _torch_load_ignoring_mm(path):
    import types

    pm = types.ModuleType("checkpoint_pickle")
    pm.Unpickler = _MmUnpickler
    pm.load = pickle.load
    try:
        return torch.load(path, map_location="cpu", weights_only=False, pickle_module=pm, mmap=True)
    except TypeError:
        return torch.load(path, map_location="cpu", weights_only=False, pickle_module=pm)


def to_snake(x_cl: torch.Tensor) -> torch.Tensor:
    """Row-wise zigzag scan on channels-last maps."""
    if x_cl.dim() != 4:
        return x_cl
    _, h, w, _ = x_cl.shape
    if w <= 1 or h <= 1:
        return x_cl
    x_snake = x_cl.clone()
    x_snake[:, 1::2] = torch.flip(x_snake[:, 1::2], dims=[2])
    return x_snake


class ChessboardShuffle(nn.Module):
    """Interleave bi-temporal tokens and apply snake scanning."""

    def forward(self, feat_t1: torch.Tensor, feat_t2: torch.Tensor) -> torch.Tensor:
        x1 = feat_t1.permute(0, 2, 3, 1).contiguous()
        x2 = feat_t2.permute(0, 2, 3, 1).contiguous()
        x_pair = torch.stack([x1, x2], dim=3)
        b, h, w, _, c = x_pair.shape
        return to_snake(x_pair.reshape(b, h, w * 2, c))

    @staticmethod
    def restore(x_int: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_int = to_snake(x_int)
        b, h, w2, c = x_int.shape
        w = w2 // 2
        y_pair = x_int.reshape(b, h, w, 2, c)
        y1 = y_pair[:, :, :, 0, :].permute(0, 3, 1, 2).contiguous()
        y2 = y_pair[:, :, :, 1, :].permute(0, 3, 1, 2).contiguous()
        return y1, y2


class MonoContextFusion(nn.Module):
    """Spatial-Mamba state fusion with optional chessboard sampling at dilation 1.

    Dilations follow Spatial-Mamba: {1, 3, 5}. Chess-aware fusion keeps the
    center and four corners of the dilation-1 kernel, matching the original
    BCD/MCD encoder patch.
    """

    def __init__(self, dim: int, chessboard: bool = False):
        super().__init__()
        self.dim = dim
        self.chessboard = bool(chessboard)
        self.kernel_3 = nn.Parameter(torch.ones(dim, 1, 3, 3))
        self.kernel_3_1 = nn.Parameter(torch.ones(dim, 1, 3, 3))
        self.kernel_3_2 = nn.Parameter(torch.ones(dim, 1, 3, 3))
        self.alpha = nn.Parameter(torch.ones(3), requires_grad=True)
        mask = torch.tensor(
            [[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 1.0]], dtype=torch.float32
        ).view(1, 1, 3, 3)
        self.register_buffer("mask3", mask)
        self._merge_weight = None

    @staticmethod
    def padding(input_tensor, padding):
        return F.pad(input_tensor, padding, mode="replicate")

    def train(self, mode: bool = True):
        super().train(mode)
        self._merge_weight = None
        return self

    def _kernel_d1(self) -> torch.Tensor:
        return self.kernel_3 * self.mask3 if self.chessboard else self.kernel_3

    def _build_merge_weight(self, h: torch.Tensor) -> torch.Tensor:
        weight = torch.zeros((self.dim, 1, 11, 11), device=h.device, dtype=h.dtype)
        k1 = self._kernel_d1()
        weight[:, :, 5:6, 5:6] = self.alpha[0] * k1[:, :, 1:2, 1:2]
        weight[:, :, 4:5, 4:5] = self.alpha[0] * k1[:, :, 0:1, 0:1]
        weight[:, :, 4:5, 5:6] = self.alpha[0] * k1[:, :, 0:1, 1:2]
        weight[:, :, 4:5, 6:7] = self.alpha[0] * k1[:, :, 0:1, 2:3]
        weight[:, :, 5:6, 4:5] = self.alpha[0] * k1[:, :, 1:2, 0:1]
        weight[:, :, 5:6, 6:7] = self.alpha[0] * k1[:, :, 1:2, 2:3]
        weight[:, :, 6:7, 4:5] = self.alpha[0] * k1[:, :, 2:3, 0:1]
        weight[:, :, 6:7, 5:6] = self.alpha[0] * k1[:, :, 2:3, 1:2]
        weight[:, :, 6:7, 6:7] = self.alpha[0] * k1[:, :, 2:3, 2:3]

        weight[:, :, 2:3, 2:3] = self.alpha[1] * self.kernel_3_1[:, :, 0:1, 0:1]
        weight[:, :, 2:3, 5:6] = self.alpha[1] * self.kernel_3_1[:, :, 0:1, 1:2]
        weight[:, :, 2:3, 8:9] = self.alpha[1] * self.kernel_3_1[:, :, 0:1, 2:3]
        weight[:, :, 5:6, 2:3] = self.alpha[1] * self.kernel_3_1[:, :, 1:2, 0:1]
        weight[:, :, 5:6, 5:6] += self.alpha[1] * self.kernel_3_1[:, :, 1:2, 1:2]
        weight[:, :, 5:6, 8:9] = self.alpha[1] * self.kernel_3_1[:, :, 1:2, 2:3]
        weight[:, :, 8:9, 2:3] = self.alpha[1] * self.kernel_3_1[:, :, 2:3, 0:1]
        weight[:, :, 8:9, 5:6] = self.alpha[1] * self.kernel_3_1[:, :, 2:3, 1:2]
        weight[:, :, 8:9, 8:9] = self.alpha[1] * self.kernel_3_1[:, :, 2:3, 2:3]

        weight[:, :, 0:1, 0:1] = self.alpha[2] * self.kernel_3_2[:, :, 0:1, 0:1]
        weight[:, :, 0:1, 5:6] = self.alpha[2] * self.kernel_3_2[:, :, 0:1, 1:2]
        weight[:, :, 0:1, 10:11] = self.alpha[2] * self.kernel_3_2[:, :, 0:1, 2:3]
        weight[:, :, 5:6, 0:1] = self.alpha[2] * self.kernel_3_2[:, :, 1:2, 0:1]
        weight[:, :, 5:6, 5:6] += self.alpha[2] * self.kernel_3_2[:, :, 1:2, 1:2]
        weight[:, :, 5:6, 10:11] = self.alpha[2] * self.kernel_3_2[:, :, 1:2, 2:3]
        weight[:, :, 10:11, 0:1] = self.alpha[2] * self.kernel_3_2[:, :, 2:3, 0:1]
        weight[:, :, 10:11, 5:6] = self.alpha[2] * self.kernel_3_2[:, :, 2:3, 1:2]
        weight[:, :, 10:11, 10:11] = self.alpha[2] * self.kernel_3_2[:, :, 2:3, 2:3]
        return weight

    def forward(self, h: torch.Tensor):
        if self.training:
            h1 = F.conv2d(self.padding(h, (1, 1, 1, 1)), self._kernel_d1(), padding=0, dilation=1, groups=self.dim)
            h2 = F.conv2d(self.padding(h, (3, 3, 3, 3)), self.kernel_3_1, padding=0, dilation=3, groups=self.dim)
            h3 = F.conv2d(self.padding(h, (5, 5, 5, 5)), self.kernel_3_2, padding=0, dilation=5, groups=self.dim)
            return self.alpha[0] * h1 + self.alpha[1] * h2 + self.alpha[2] * h3

        merge_weight = self._build_merge_weight(h)
        self._merge_weight = merge_weight
        if DepthwiseFunction is not None and h.is_cuda:
            return DepthwiseFunction.apply(h, merge_weight, None, 5, 5, False)
        return F.conv2d(h, merge_weight, padding=5, groups=self.dim)


def _copy_fusion_weights(dst: MonoContextFusion, src: nn.Module) -> None:
    with torch.no_grad():
        dst.kernel_3.copy_(src.kernel_3)
        if hasattr(src, "kernel_3_1"):
            dst.kernel_3_1.copy_(src.kernel_3_1)
        if hasattr(src, "kernel_3_2"):
            dst.kernel_3_2.copy_(src.kernel_3_2)
        if hasattr(src, "alpha") and src.alpha.numel() == 3:
            dst.alpha.copy_(src.alpha)


def patch_state_fusion(module: nn.Module, chessboard: bool) -> None:
    """Replace Spatial-Mamba state fusion with a cache-safe mono-context fusion."""
    layers = getattr(module, "layers", None)
    if layers is None:
        return
    for layer in layers:
        for blk in layer.blocks:
            sf = getattr(blk.self_attention, "state_fusion", None)
            if sf is None:
                continue
            new_sf = MonoContextFusion(sf.dim, chessboard=chessboard).to(next(blk.parameters()).device)
            _copy_fusion_weights(new_sf, sf)
            blk.self_attention.state_fusion = new_sf


class ChessNeighborhood(nn.Module):
    """Same-color 3x3 aggregation used by the original SCD change block."""

    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        self.kernel_3 = nn.Parameter(torch.ones(channels, 1, 3, 3))
        mask = torch.tensor(
            [[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 1.0]], dtype=torch.float32
        ).view(1, 1, 3, 3)
        self.register_buffer("mask3", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel = self.kernel_3 * self.mask3
        return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), kernel, padding=0, groups=self.channels)


class ChessMambaBlock(nn.Module):
    """Chessboard Shuffle + Structure-Aware SSM + de-interleave."""

    def __init__(self, channels: int, d_state: int = 1, neighborhood: bool = False):
        super().__init__()
        self.neighborhood = ChessNeighborhood(channels) if neighborhood else None
        self.shuffle = ChessboardShuffle()
        self.ssm = StructureAwareSSM(d_model=channels, d_state=d_state)
        fusion = MonoContextFusion(self.ssm.d_inner, chessboard=False)
        _copy_fusion_weights(fusion, self.ssm.state_fusion)
        self.ssm.state_fusion = fusion

    def forward(self, feat_t1: torch.Tensor, feat_t2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.neighborhood is not None:
            feat_t1 = self.neighborhood(feat_t1)
            feat_t2 = self.neighborhood(feat_t2)
        x_int = self.shuffle(feat_t1, feat_t2)
        y_int = self.ssm(x_int)
        return self.shuffle.restore(y_int)


class GroupFusion(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(2 * channels, channels, kernel_size=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, feat_t1: torch.Tensor, feat_t2: torch.Tensor) -> torch.Tensor:
        return self.fuse(torch.cat([feat_t1, feat_t2], dim=1))


class ChessMambaStage(nn.Module):
    """Per-scale ChessMamba interaction, fusion, and channel reduction."""

    def __init__(
        self,
        channels: int,
        fpn_channels: int,
        num_layers: int = 1,
        d_state: int = 1,
        neighborhood: bool = False,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                ChessMambaBlock(channels, d_state=d_state, neighborhood=neighborhood)
                for _ in range(max(1, num_layers))
            ]
        )
        self.fusion = GroupFusion(channels)
        self.reduce = nn.Sequential(
            nn.Conv2d(channels, fpn_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(fpn_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, feat_t1: torch.Tensor, feat_t2: torch.Tensor) -> torch.Tensor:
        x1, x2 = feat_t1, feat_t2
        for layer in self.layers:
            x1, x2 = layer(x1, x2)
        return self.reduce(self.fusion(x1, x2))


class PyramidPoolingModule(nn.Module):
    def __init__(self, in_channels, pool_scales, inner_channels, norm_layer, align_corners):
        super().__init__()
        self.pool_scales = pool_scales
        self.align_corners = align_corners
        self.stages = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(output_size=(scale, scale)),
                    nn.Conv2d(in_channels, inner_channels, kernel_size=1, bias=False),
                )
                for scale in pool_scales
            ]
        )
        self.bottleneck = nn.Sequential(
            nn.Conv2d(
                in_channels + len(pool_scales) * inner_channels,
                inner_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            norm_layer(inner_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        h, w = x.shape[2:]
        priors = [x] + [
            F.interpolate(stage(x), size=(h, w), mode="bilinear", align_corners=self.align_corners)
            for stage in self.stages
        ]
        return self.bottleneck(torch.cat(priors, 1))


class UPerFeatureHead(nn.Module):
    """Multi-scale semantic decoder used by the original SECOND model."""

    def __init__(
        self,
        in_channels,
        fpn_channels=256,
        pool_scales=(1, 2, 3, 6),
        norm_layer=nn.BatchNorm2d,
        align_corners=False,
    ):
        super().__init__()
        self.align_corners = align_corners
        self.psp_module = PyramidPoolingModule(
            in_channels[-1], pool_scales, fpn_channels, norm_layer, align_corners
        )
        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()
        self.upsample_topdown = nn.ModuleList()
        self.align_upsample = DySample(fpn_channels, scale=2, style="lp", groups=4, dyscope=False)
        for in_channel in in_channels[:-1]:
            self.lateral_convs.append(
                nn.Sequential(
                    nn.Conv2d(in_channel, fpn_channels, kernel_size=1, bias=False),
                    norm_layer(fpn_channels),
                    nn.ReLU(inplace=True),
                )
            )
            self.fpn_convs.append(
                nn.Sequential(
                    nn.Conv2d(fpn_channels, fpn_channels, kernel_size=3, padding=1, bias=False),
                    norm_layer(fpn_channels),
                    nn.ReLU(inplace=True),
                )
            )
            self.upsample_topdown.append(DySample(fpn_channels, scale=2, style="lp", groups=4, dyscope=False))
        self.fpn_bottleneck = nn.Sequential(
            nn.Conv2d(len(in_channels) * fpn_channels, fpn_channels, kernel_size=3, padding=1, bias=False),
            norm_layer(fpn_channels),
            nn.ReLU(inplace=True),
        )
        self.dropout = nn.Dropout2d(0.1)

    def _upsample_to(self, x: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
        h, w = x.shape[2], x.shape[3]
        th, tw = target_hw
        while (h < th) or (w < tw):
            x = self.align_upsample(x)
            h, w = x.shape[2], x.shape[3]
            if h >= th and w >= tw:
                break
        if (h, w) != (th, tw):
            x = F.interpolate(x, size=target_hw, mode="bilinear", align_corners=self.align_corners)
        return x

    def forward(self, features):
        f = self.psp_module(features[-1])
        fpn_features = [f]
        step = 0
        for i in reversed(range(len(features) - 1)):
            feature = self.lateral_convs[i](features[i])
            f = self.upsample_topdown[step](f)
            if f.shape[2:] != feature.shape[2:]:
                f = F.interpolate(f, size=feature.shape[2:], mode="bilinear", align_corners=self.align_corners)
            f = feature + f
            fpn_features.append(self.fpn_convs[i](f))
            step += 1
        fpn_features.reverse()
        for i in range(1, len(fpn_features)):
            fpn_features[i] = self._upsample_to(fpn_features[i], fpn_features[0].shape[2:])
        return self.dropout(self.fpn_bottleneck(torch.cat(fpn_features, dim=1)))


class ChessMambaDecoder(nn.Module):
    """Multi-scale ChessMamba decoder with DySample alignment and concat-refine."""

    class ReduceRefine(nn.Module):
        def __init__(self, in_channels: int, out_channels: int):
            super().__init__()
            self.reduce = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
            self.refine = nn.Sequential(
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.refine(self.reduce(x))

    def __init__(
        self,
        dims: list | tuple,
        fpn_channels: int = 256,
        d_state: int = 1,
        neighborhood: bool = False,
    ):
        super().__init__()
        self.fpn_channels = fpn_channels
        self.num_scales = len(dims)
        self.top_block = ChessMambaStage(
            channels=dims[-1], fpn_channels=fpn_channels, d_state=d_state, neighborhood=neighborhood
        )
        self.per_level = nn.ModuleList(
            [
                ChessMambaStage(
                    channels=c, fpn_channels=fpn_channels, d_state=d_state, neighborhood=neighborhood
                )
                for c in dims[:-1]
            ]
        )
        self.align_upsample = DySample(in_channels=fpn_channels, scale=2, style="lp", groups=4, dyscope=False)
        self.concat_refine = self.ReduceRefine(in_channels=fpn_channels * self.num_scales, out_channels=fpn_channels)

    def _upsample_to(self, x: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
        h, w = x.shape[2], x.shape[3]
        th, tw = target_hw
        while (h < th) or (w < tw):
            x = self.align_upsample(x)
            h, w = x.shape[2], x.shape[3]
            if h >= th and w >= tw:
                break
        if (h, w) != (th, tw):
            x = F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)
        return x

    def forward(self, feats_t1: list[torch.Tensor], feats_t2: list[torch.Tensor]) -> torch.Tensor:
        fused_list = [self.per_level[i](feats_t1[i], feats_t2[i]) for i in range(self.num_scales - 1)]
        fused_list.append(self.top_block(feats_t1[-1], feats_t2[-1]))
        target_hw = feats_t1[0].shape[2:]
        fused_resized = [self._upsample_to(f, target_hw) if f.shape[2:] != target_hw else f for f in fused_list]
        return self.concat_refine(torch.cat(fused_resized, dim=1))


class SharedSpatialMambaEncoder(nn.Module):
    """Weight-sharing Spatial-Mamba encoder with Chessboard Shuffle across stages."""

    def __init__(self, dims, out_indices, drop_path_rate=0.1, depths=TINY_DEPTHS):
        super().__init__()
        self.base = Backbone_SpatialMamba(
            dims=dims, depths=depths, out_indices=out_indices, drop_path_rate=drop_path_rate
        )
        self.out_indices = out_indices
        self.temb_t1 = nn.Parameter(torch.zeros(1, 1, 1, 1))
        self.temb_t2 = nn.Parameter(torch.zeros(1, 1, 1, 1))
        patch_state_fusion(self.base, chessboard=True)

    def forward(self, img_t1: torch.Tensor, img_t2: torch.Tensor):
        x1 = self.base.patch_embed(img_t1)
        x2 = self.base.patch_embed(img_t2)
        outs1, outs2 = [], []
        x1_cur, x2_cur = x1, x2
        for i, layer in enumerate(self.base.layers):
            if i == 0:
                x1_cur = x1_cur + self.temb_t1
                x2_cur = x2_cur + self.temb_t2

            b, h, w, c = x1_cur.shape
            x_pair = torch.stack([x1_cur, x2_cur], dim=3)
            x_int = to_snake(x_pair.reshape(b, h, w * 2, c))
            o_int, _ = layer(x_int)
            o_int = to_snake(o_int)
            o_pair = o_int.reshape(b, h, w, 2, c)
            o1 = o_pair[:, :, :, 0, :]
            o2 = o_pair[:, :, :, 1, :]

            if getattr(layer, "downsample", None) is not None:
                x1_cur = layer.downsample(o1)
                x2_cur = layer.downsample(o2)
            else:
                x1_cur, x2_cur = o1, o2

            if i in self.out_indices:
                norm_layer = getattr(self.base, f"outnorm{i}")
                out1 = norm_layer(o1)
                out2 = norm_layer(o2)
                if not self.base.channel_first:
                    out1 = out1.permute(0, 3, 1, 2).contiguous()
                    out2 = out2.permute(0, 3, 1, 2).contiguous()
                outs1.append(out1)
                outs2.append(out2)
        return outs1, outs2


class SharedIndependentSpatialMambaEncoder(nn.Module):
    """Shared Spatial-Mamba weights with independent bi-temporal forwards."""

    def __init__(self, dims, out_indices, drop_path_rate=0.1, depths=TINY_DEPTHS):
        super().__init__()
        self.base = Backbone_SpatialMamba(
            dims=dims, depths=depths, out_indices=out_indices, drop_path_rate=drop_path_rate
        )
        self.out_indices = out_indices

    def forward(self, img_t1: torch.Tensor, img_t2: torch.Tensor):
        return self.base(img_t1), self.base(img_t2)


class DualSpatialMambaEncoder(nn.Module):
    """Independent Spatial-Mamba encoders for heterogeneous optical-SAR inputs."""

    def __init__(self, dims, out_indices, drop_path_rate=0.1, depths=TINY_DEPTHS):
        super().__init__()
        self.base1 = Backbone_SpatialMamba(
            dims=dims, depths=depths, out_indices=out_indices, drop_path_rate=drop_path_rate
        )
        self.base2 = Backbone_SpatialMamba(
            dims=dims, depths=depths, out_indices=out_indices, drop_path_rate=drop_path_rate
        )
        self.out_indices = out_indices
        patch_state_fusion(self.base1, chessboard=True)
        patch_state_fusion(self.base2, chessboard=True)

    @staticmethod
    def _forward_single(base_model: nn.Module, img: torch.Tensor):
        x = base_model.patch_embed(img)
        outs = []
        x_cur = x
        for i, layer in enumerate(base_model.layers):
            o, _ = layer(x_cur)
            if getattr(layer, "downsample", None) is not None:
                x_cur = layer.downsample(o)
            else:
                x_cur = o
            if i in base_model.out_indices:
                norm_layer = getattr(base_model, f"outnorm{i}")
                out = norm_layer(o)
                if not base_model.channel_first:
                    out = out.permute(0, 3, 1, 2).contiguous()
                outs.append(out)
        return outs

    def forward(self, img_t1: torch.Tensor, img_t2: torch.Tensor):
        return self._forward_single(self.base1, img_t1), self._forward_single(self.base2, img_t2)


def _strip_prefix(key: str, prefix: str) -> str:
    return key[len(prefix) :] if prefix and key.startswith(prefix) else key


def _backbone_state_from_checkpoint(state_dict: dict, model_keys: set[str]) -> dict:
    candidates = []
    for prefix in ("backbone.", "model.backbone.", "module.backbone.", ""):
        extracted = {}
        for key, value in state_dict.items():
            if prefix:
                if not key.startswith(prefix):
                    continue
                mapped = _strip_prefix(key, prefix)
            else:
                mapped = key
            if mapped in model_keys:
                extracted[mapped] = value
        if extracted:
            candidates.append(extracted)
    if not candidates:
        return {}
    return max(candidates, key=len)


def load_spatial_mamba_weights(encoder: nn.Module, pretrained_path: str | None = None) -> bool:
    ckpt_path = resolve_pretrained_path(pretrained_path)
    if ckpt_path is None:
        raise FileNotFoundError("Spatial-Mamba pretrained weights file not found")

    checkpoint = _torch_load_ignoring_mm(ckpt_path)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict):
        state_dict = checkpoint
    else:
        raise ValueError(f"Unexpected checkpoint format: {type(checkpoint)}")

    targets = [encoder.base] if hasattr(encoder, "base") else [encoder.base1, encoder.base2]
    any_loaded = False
    for idx, target in enumerate(targets):
        model_state = target.state_dict()
        backbone_state = _backbone_state_from_checkpoint(state_dict, set(model_state.keys()))
        matched = {}
        shape_mismatch = []
        for key, value in backbone_state.items():
            if tuple(value.shape) != tuple(model_state[key].shape):
                shape_mismatch.append(key)
                continue
            matched[key] = value
        if not matched:
            warnings.warn(f"Could not load backbone weights for target {idx}")
            continue
        missing, unexpected = target.load_state_dict(matched, strict=False)
        missing_params = [k for k in missing if not k.endswith("mask3")]
        tag = "base" if len(targets) == 1 else f"base{idx + 1}"
        print(
            f"[ChessMamba] {tag} weights loaded from {ckpt_path} "
            f"(matched={len(matched)}, missing={len(missing)}, unexpected={len(unexpected)}, "
            f"shape_mismatch={len(shape_mismatch)})"
        )
        if missing_params or unexpected or shape_mismatch:
            warnings.warn(
                f"{tag} pretrained load is incomplete: "
                f"missing_params={len(missing_params)}, unexpected={len(unexpected)}, "
                f"shape_mismatch={len(shape_mismatch)}"
            )
        any_loaded = True
    if not any_loaded:
        warnings.warn("Could not load any backbone weights from pretrained file")
    return any_loaded


class _ChessMambaBase(nn.Module):
    def __init__(
        self,
        dims=TINY_DIMS,
        depths=TINY_DEPTHS,
        out_indices=(0, 1, 2, 3),
        decoder_out_channels=256,
        d_state=1,
        heterogeneous=False,
        chessboard_encoder=True,
        decoder_neighborhood=False,
        drop_path_rate=0.1,
        pretrained=True,
        pretrained_path=None,
    ):
        super().__init__()
        if isinstance(dims, list):
            dims = tuple(dims)
        if isinstance(depths, list):
            depths = tuple(depths)
        if isinstance(out_indices, list):
            out_indices = tuple(out_indices)
        self.dims = dims
        self.depths = depths
        self.heterogeneous = bool(heterogeneous)
        self.chessboard_encoder = bool(chessboard_encoder)
        encoder_kwargs = dict(
            dims=dims, depths=depths, out_indices=out_indices, drop_path_rate=drop_path_rate
        )
        if self.heterogeneous:
            self.encoder = DualSpatialMambaEncoder(**encoder_kwargs)
        elif self.chessboard_encoder:
            self.encoder = SharedSpatialMambaEncoder(**encoder_kwargs)
        else:
            self.encoder = SharedIndependentSpatialMambaEncoder(**encoder_kwargs)
        self.decoder = ChessMambaDecoder(
            dims=dims,
            fpn_channels=decoder_out_channels,
            d_state=d_state,
            neighborhood=decoder_neighborhood,
        )
        self.pretrained_loaded = False
        if pretrained:
            try:
                self.pretrained_loaded = bool(load_spatial_mamba_weights(self.encoder, pretrained_path))
            except Exception as exc:
                warnings.warn(f"Backbone pretrained weights not loaded: {exc}")
                self.pretrained_loaded = False


class ChessMambaBCD(_ChessMambaBase):
    """Binary change detection variant."""

    def __init__(self, num_classes: int = 2, **kwargs):
        kwargs.setdefault("heterogeneous", False)
        kwargs.setdefault("decoder_neighborhood", False)
        super().__init__(**kwargs)
        self.num_classes = int(num_classes)
        self.change_head = nn.Sequential(
            nn.Conv2d(self.decoder.fpn_channels, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),
        )

    def forward(self, img_t1: torch.Tensor, img_t2: torch.Tensor):
        input_hw = img_t1.shape[-2:]
        feats_t1, feats_t2 = self.encoder(img_t1, img_t2)
        change_feat = self.decoder(feats_t1, feats_t2)
        change_logits = self.change_head(change_feat)
        return F.interpolate(change_logits, size=input_hw, mode="bilinear", align_corners=False)


class ChessMambaSCD(_ChessMambaBase):
    """Semantic change detection variant with a shared UPer decoder."""

    def __init__(self, num_classes: int = 7, **kwargs):
        kwargs.setdefault("heterogeneous", False)
        kwargs.setdefault("chessboard_encoder", False)
        kwargs.setdefault("decoder_neighborhood", True)
        super().__init__(**kwargs)
        self.num_classes = int(num_classes)
        decoder_out_channels = self.decoder.fpn_channels
        self.semantic_decoder = UPerFeatureHead(in_channels=self.dims, fpn_channels=decoder_out_channels)
        self.seg_head_t1 = nn.Conv2d(decoder_out_channels, self.num_classes, kernel_size=1)
        self.seg_head_t2 = nn.Conv2d(decoder_out_channels, self.num_classes, kernel_size=1)
        self.change_head = nn.Sequential(
            nn.Conv2d(decoder_out_channels, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),
        )

    def forward(self, img_t1: torch.Tensor, img_t2: torch.Tensor):
        input_hw = img_t1.shape[-2:]
        feats_t1, feats_t2 = self.encoder(img_t1, img_t2)
        change_feat = self.decoder(feats_t1, feats_t2)
        sem_t1 = self.seg_head_t1(self.semantic_decoder(feats_t1))
        sem_t2 = self.seg_head_t2(self.semantic_decoder(feats_t2))
        sem_t1 = F.interpolate(sem_t1, size=input_hw, mode="bilinear", align_corners=False)
        sem_t2 = F.interpolate(sem_t2, size=input_hw, mode="bilinear", align_corners=False)
        change_logits = F.interpolate(self.change_head(change_feat), size=input_hw, mode="bilinear", align_corners=False)
        return sem_t1, sem_t2, change_logits


class ChessMambaMCD(_ChessMambaBase):
    """Multiclass / building-damage change detection variant."""

    def __init__(self, num_classes: int = 4, **kwargs):
        kwargs.setdefault("heterogeneous", True)
        kwargs.setdefault("decoder_neighborhood", False)
        super().__init__(**kwargs)
        self.num_classes = int(num_classes)
        self.change_head = nn.Sequential(
            nn.Conv2d(self.decoder.fpn_channels, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, self.num_classes, kernel_size=1),
        )

    def forward(self, img_t1: torch.Tensor, img_t2: torch.Tensor):
        input_hw = img_t1.shape[-2:]
        feats_t1, feats_t2 = self.encoder(img_t1, img_t2)
        change_feat = self.decoder(feats_t1, feats_t2)
        change_logits = self.change_head(change_feat)
        return F.interpolate(change_logits, size=input_hw, mode="bilinear", align_corners=False)


def build_model(task: str, **kwargs):
    task = task.lower()
    if task in {"bcd", "binary"}:
        return ChessMambaBCD(**kwargs)
    if task in {"scd", "semantic"}:
        return ChessMambaSCD(**kwargs)
    if task in {"mcd", "multiclass", "bda"}:
        return ChessMambaMCD(**kwargs)
    raise ValueError(f"Unknown task '{task}'")

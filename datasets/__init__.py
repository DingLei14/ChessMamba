from .levir_cd import LevirCD
from .second import SECOND
from .bright import BRIGHT
from .delta_sn6 import DeltaSN6

DATASETS = {
    "levir_cd": LevirCD,
    "second": SECOND,
    "bright": BRIGHT,
    "delta_sn6": DeltaSN6,
}


def build_dataset(name, root, split, crop_size=512, training=False, **kwargs):
    key = name.lower().replace("-", "_")
    if key not in DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Available: {sorted(DATASETS)}")
    return DATASETS[key](root=root, split=split, crop_size=crop_size, training=training, **kwargs)


def dataset_kwargs_from_config(cfg):
    key = str(cfg.get("dataset", "")).lower().replace("-", "_")
    extra = {}
    if key == "second":
        if cfg.get("norm") is not None:
            extra["norm"] = cfg["norm"]
        if cfg.get("augment") is not None:
            extra["augment"] = cfg["augment"]
        if cfg.get("split_file") is not None:
            extra["split_file"] = cfg["split_file"]
    return extra


__all__ = ["LevirCD", "SECOND", "BRIGHT", "DeltaSN6", "build_dataset", "dataset_kwargs_from_config"]

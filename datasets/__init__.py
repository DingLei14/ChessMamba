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


__all__ = ["LevirCD", "SECOND", "BRIGHT", "DeltaSN6", "build_dataset"]

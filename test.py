import argparse
import os

import torch
from torch.utils.data import DataLoader

from datasets import build_dataset, dataset_kwargs_from_config
from utils.engine import ensure_dir, evaluate_loader, load_config, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate ChessMamba")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--save-dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--no-tta", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(
        args.config,
        {"data_root": args.data_root, "save_dir": args.save_dir, "num_workers": args.num_workers},
    )
    set_seed(int(cfg.get("seed", 0)))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    from models import build_model

    model_kwargs = dict(
        num_classes=cfg["num_classes"],
        heterogeneous=cfg.get("heterogeneous", False),
        drop_path_rate=cfg.get("drop_path_rate", 0.1),
        depths=cfg.get("depths", (2, 4, 8, 4)),
        pretrained=False,
    )
    if cfg["task"] in {"scd", "semantic"} and cfg.get("semantic_head") is not None:
        model_kwargs["semantic_head"] = cfg["semantic_head"]
    model = build_model(cfg["task"], **model_kwargs).to(device)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)

    dataset = build_dataset(
        cfg["dataset"],
        cfg["data_root"],
        args.split,
        crop_size=cfg["crop_size"],
        training=False,
        **dataset_kwargs_from_config(cfg),
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg.get("val_batch_size", 1),
        shuffle=False,
        num_workers=int(cfg.get("num_workers", 2)),
        pin_memory=torch.cuda.is_available(),
    )
    metrics = evaluate_loader(model, loader, cfg, device, tta=cfg.get("tta", True) and not args.no_tta)
    print(metrics)
    if cfg.get("save_dir"):
        ensure_dir(cfg["save_dir"])
        out_path = os.path.join(cfg["save_dir"], f"{args.split}_metrics.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(str(metrics) + "\n")
        print("wrote", out_path)


if __name__ == "__main__":
    main()

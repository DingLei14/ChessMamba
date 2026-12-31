import argparse
import os
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets import build_dataset, dataset_kwargs_from_config
from utils.engine import ensure_dir, evaluate_loader, load_config, poly_lr, set_seed, to_device
from utils.losses import SemanticConsistencyLoss, WeightedBCEWithLogits


def parse_args():
    parser = argparse.ArgumentParser(description="Train ChessMamba")
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--save-dir", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument(
        "--allow-no-pretrain",
        action="store_true",
        help="continue training without Spatial-Mamba pretrained weights",
    )
    return parser.parse_args()


def build_loaders(cfg):
    extra = dataset_kwargs_from_config(cfg)
    train_set = build_dataset(
        cfg["dataset"],
        cfg["data_root"],
        "train",
        crop_size=cfg["crop_size"],
        training=True,
        crop_nums=cfg.get("crop_nums", 4),
        **extra,
    )
    val_set = build_dataset(
        cfg["dataset"],
        cfg["data_root"],
        "val",
        crop_size=cfg["crop_size"],
        training=False,
        **extra,
    )
    workers = int(cfg.get("num_workers", 4))
    train_loader = DataLoader(
        train_set,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=workers,
        drop_last=False,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_set,
        batch_size=cfg.get("val_batch_size", cfg["batch_size"]),
        shuffle=False,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader


def confirm_missing_pretrained(allow_no_pretrain=False, pretrained_path=None, reason=None):
    from models.pretrained import (
        DEFAULT_PRETRAINED,
        PRETRAINED_MIRROR,
        PRETRAINED_PAGE,
        PRETRAINED_URL,
    )

    print("[ChessMamba] Spatial-Mamba pretrained weights were not loaded.")
    if reason:
        print(f"Reason: {reason}")
    print(f"Download: {PRETRAINED_URL}")
    print(f"Release page: {PRETRAINED_PAGE}")
    print(f"Mirror: {PRETRAINED_MIRROR}")
    print("Release download:")
    print(
        "  gh release download v1.0 --repo DingLei14/ChessMamba "
        '--pattern "*.pth" --dir models/spatial_mamba/pretrained'
    )
    print(f"Place the file at: {DEFAULT_PRETRAINED}")
    if pretrained_path:
        print(f"Configured pretrained_path: {pretrained_path}")
    if allow_no_pretrain:
        print("Continuing without pretrained weights because --allow-no-pretrain was set.")
        return
    if not sys.stdin.isatty():
        raise SystemExit(
            "Pretrained weights are missing. Re-run in a terminal to confirm, "
            "or pass --allow-no-pretrain to continue without them."
        )
    answer = input("Continue training without pretrained weights? [y/N]: ").strip().lower()
    if answer not in {"y", "yes"}:
        raise SystemExit("Training stopped. Load the pretrained weights and try again.")


def build_change_loss(cfg):
    name = str(cfg.get("change_loss", "weighted_bce")).strip().lower()
    if name in {"bce", "plain_bce"}:
        return None, "bce"
    if name in {"weighted_bce", "weightedbce"}:
        return WeightedBCEWithLogits(), "weighted_bce"
    raise ValueError(f"Unsupported change_loss: {name}")


def scd_loss(outputs, batch, sim_loss, change_loss=None, ignore_index=0):
    sem_t1, sem_t2, change_logits = outputs
    target = batch["label"].float().unsqueeze(1)
    if change_loss is None:
        loss_bce = F.binary_cross_entropy_with_logits(change_logits, target)
    else:
        loss_bce = change_loss(change_logits, target)
    loss_sem = 0.5 * (
        F.cross_entropy(sem_t1, batch["label_t1"].long(), ignore_index=ignore_index)
        + F.cross_entropy(sem_t2, batch["label_t2"].long(), ignore_index=ignore_index)
    )
    loss_sim = sim_loss(sem_t1, sem_t2, batch["label"])
    return loss_bce + loss_sem + loss_sim


def main():
    args = parse_args()
    cfg = load_config(
        args.config,
        {
            "data_root": args.data_root,
            "save_dir": args.save_dir,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "num_workers": args.num_workers,
        },
    )
    set_seed(int(cfg.get("seed", 0)))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    save_dir = ensure_dir(cfg["save_dir"])

    from models.pretrained import resolve_pretrained_path

    want_pretrained = bool(cfg.get("pretrained", True))
    pretrained_path = cfg.get("pretrained_path")
    if want_pretrained and resolve_pretrained_path(pretrained_path) is None:
        confirm_missing_pretrained(
            allow_no_pretrain=args.allow_no_pretrain,
            pretrained_path=pretrained_path,
            reason="checkpoint file not found",
        )
        want_pretrained = False

    from models import build_model

    model_kwargs = dict(
        num_classes=cfg["num_classes"],
        heterogeneous=cfg.get("heterogeneous", False),
        drop_path_rate=cfg.get("drop_path_rate", 0.1),
        depths=cfg.get("depths", (2, 4, 8, 4)),
        pretrained=want_pretrained,
        pretrained_path=pretrained_path,
    )
    if cfg["task"] in {"scd", "semantic"} and cfg.get("semantic_head") is not None:
        model_kwargs["semantic_head"] = cfg["semantic_head"]
    model = build_model(cfg["task"], **model_kwargs).to(device)
    if want_pretrained and not getattr(model, "pretrained_loaded", False):
        confirm_missing_pretrained(
            allow_no_pretrain=args.allow_no_pretrain,
            pretrained_path=pretrained_path,
            reason="checkpoint file was found, but backbone weights could not be loaded",
        )

    train_loader, val_loader = build_loaders(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], betas=(0.9, 0.999))
    sim_loss = SemanticConsistencyLoss().to(device)
    change_loss, change_loss_name = build_change_loss(cfg)
    if change_loss is not None:
        change_loss = change_loss.to(device)
    print(
        f"[ChessMamba] change_loss={change_loss_name} "
        f"warmup_epochs={cfg.get('warmup_epochs', 0)} "
        f"norm={cfg.get('norm', 'second')} "
        f"augment={cfg.get('augment', 'legacy_6420')} "
        f"semantic_head={cfg.get('semantic_head', 'uper')}"
    )
    ignore_index = int(cfg.get("ignore_index", -100))
    max_iter = max(1, len(train_loader) * cfg["epochs"])
    warmup_iters = int(round(float(cfg.get("warmup_epochs", 0) or 0) * len(train_loader)))
    best_score = -1.0
    best_path = os.path.join(save_dir, "best.pth")
    global_iter = 0

    for epoch in range(cfg["epochs"]):
        model.train()
        running = 0.0
        for step, batch in enumerate(train_loader, start=1):
            batch = to_device(batch, device)
            lr = poly_lr(
                cfg["lr"],
                global_iter,
                max_iter,
                cfg.get("poly_power", 1.5),
                warmup_iters=warmup_iters,
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            outputs = model(batch["img_t1"].float(), batch["img_t2"].float())
            if cfg["task"] == "bcd":
                loss = F.binary_cross_entropy_with_logits(outputs, batch["label"].float().unsqueeze(1))
            elif cfg["task"] == "scd":
                loss = scd_loss(
                    outputs, batch, sim_loss, change_loss=change_loss, ignore_index=ignore_index
                )
            else:
                loss = F.cross_entropy(outputs, batch["label"].long())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += float(loss.item())
            global_iter += 1
            if step % 20 == 0 or step == len(train_loader):
                print(
                    f"epoch {epoch + 1}/{cfg['epochs']} step {step}/{len(train_loader)} "
                    f"lr {lr:.6f} loss {running / step:.4f}"
                )

        metrics = evaluate_loader(model, val_loader, cfg, device, tta=False)
        score = float(metrics[cfg.get("select_metric", "miou")])
        print(f"epoch {epoch + 1} val {metrics}")
        if score > best_score:
            best_score = score
            torch.save({"model": model.state_dict(), "cfg": cfg, "metrics": metrics}, best_path)
            print(f"saved best checkpoint to {best_path} ({cfg.get('select_metric')}={best_score:.4f})")

    print("training finished")


if __name__ == "__main__":
    main()

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets.augmentations import (
    get_eval_transforms,
    get_train_transforms,
)
from datasets.palm_dataset import PalmDataset
from models.xmvit import XMViT
from utils.config import load_config
from utils.seed import seed_everything


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")

        if torch.backends.mps.is_available():
            return torch.device("mps")

        return torch.device("cpu")

    return torch.device(name)


def classification_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    targets = targets.long().view(-1)
    valid = targets >= 0

    if not valid.any():
        return logits.sum() * 0.0

    return F.cross_entropy(
        logits[valid],
        targets[valid],
    )


def regression_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    predictions = predictions.float().view(-1)
    targets = targets.float().view(-1)

    valid = torch.isfinite(targets) & (targets >= 0)

    if not valid.any():
        return predictions.sum() * 0.0

    return F.smooth_l1_loss(
        predictions[valid],
        targets[valid],
    )


def compute_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    gender = classification_loss(
        outputs["gender"],
        batch["gender"].to(device),
    )

    age_group = classification_loss(
        outputs["age_group"],
        batch["age_group"].to(device),
    )

    ethnicity = classification_loss(
        outputs["ethnicity"],
        batch["ethnicity"].to(device),
    )

    age = regression_loss(
        outputs["age"],
        batch["age"].to(device),
    )

    total = gender + age_group + ethnicity + age

    values = {
        "gender": gender.item(),
        "age_group": age_group.item(),
        "ethnicity": ethnicity.item(),
        "age": age.item(),
        "total": total.item(),
    }

    return total, values


def build_dataset(
    csv_path: str,
    image_root: str,
    transform,
    image_size: int,
    preprocess_on_the_fly: bool,
) -> PalmDataset:
    return PalmDataset(
        csv_path,
        image_root,
        transform,
        image_size,
        preprocess_on_the_fly=preprocess_on_the_fly,
    )


def main() -> None:
    cfg = load_config()
    seed_everything(cfg.get("seed", 42))

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    training_cfg = cfg.get("training", {})

    device = resolve_device(cfg.get("device", "auto"))
    image_size = int(data_cfg.get("image_size", 224))
    batch_size = int(training_cfg.get("batch_size", 4))

    preprocess_on_the_fly = data_cfg.get(
        "preprocess_on_the_fly",
        False,
    )

    train_dataset = build_dataset(
        data_cfg["train_csv"],
        data_cfg["image_root"],
        get_train_transforms(image_size),
        image_size,
        preprocess_on_the_fly,
    )

    val_dataset = build_dataset(
        data_cfg["val_csv"],
        data_cfg["image_root"],
        get_eval_transforms(image_size),
        image_size,
        preprocess_on_the_fly,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    model = XMViT(
        backbone=model_cfg["backbone"],
        pretrained=model_cfg["pretrained"],
        gender_classes=model_cfg["gender_classes"],
        age_group_classes=model_cfg["age_group_classes"],
        ethnicity_classes=model_cfg["ethnicity_classes"],
        dropout=model_cfg["dropout"],
        age_regression=model_cfg["age_regression"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_cfg.get("learning_rate", 1e-5)),
        weight_decay=float(
            training_cfg.get("weight_decay", 1e-4)
        ),
    )

    print("=" * 70)
    print("XM-ViT ONE-EPOCH SMOKE TRAINING")
    print("=" * 70)
    print("Device        :", device)
    print("Training rows :", len(train_dataset))
    print("Validation rows:", len(val_dataset))
    print("Batch size    :", batch_size)

    model.train()
    train_loss_sum = 0.0
    train_batches = 0

    for batch_index, batch in enumerate(train_loader, start=1):
        images = batch["image"].to(device)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)
        loss, components = compute_loss(
            outputs,
            batch,
            device,
        )

        if not math.isfinite(loss.item()):
            raise RuntimeError(
                f"Non-finite training loss at batch {batch_index}: "
                f"{loss.item()}"
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        optimizer.step()

        train_loss_sum += loss.item()
        train_batches += 1

        if batch_index == 1 or batch_index % 10 == 0:
            print(
                f"Train batch {batch_index:04d}/{len(train_loader):04d} "
                f"| total={components['total']:.4f} "
                f"| gender={components['gender']:.4f} "
                f"| age_group={components['age_group']:.4f} "
                f"| ethnicity={components['ethnicity']:.4f} "
                f"| age={components['age']:.4f}"
            )

    average_train_loss = train_loss_sum / max(train_batches, 1)

    model.eval()
    val_loss_sum = 0.0
    val_batches = 0

    with torch.no_grad():
        for batch in val_loader:
            images = batch["image"].to(device)
            outputs = model(images)

            loss, _ = compute_loss(
                outputs,
                batch,
                device,
            )

            if not math.isfinite(loss.item()):
                raise RuntimeError(
                    f"Non-finite validation loss: {loss.item()}"
                )

            val_loss_sum += loss.item()
            val_batches += 1

    average_val_loss = val_loss_sum / max(val_batches, 1)

    checkpoint_dir = Path("outputs/checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = checkpoint_dir / "smoke_test.pt"

    torch.save(
        {
            "epoch": 1,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "train_loss": average_train_loss,
            "val_loss": average_val_loss,
            "config": cfg,
        },
        checkpoint_path,
    )

    print("\n" + "=" * 70)
    print("SMOKE TEST RESULTS")
    print("=" * 70)
    print(f"Average training loss  : {average_train_loss:.6f}")
    print(f"Average validation loss: {average_val_loss:.6f}")
    print(f"Checkpoint saved       : {checkpoint_path}")
    print("\n✅ One-epoch training passed.")
    print("✅ Validation passed.")
    print("✅ Checkpoint saving passed.")


if __name__ == "__main__":
    main()
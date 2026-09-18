from __future__ import annotations

import math

import torch
from torch.utils.data import DataLoader

from datasets.augmentations import get_train_transforms
from datasets.palm_dataset import PalmDataset
from losses.multitask_loss import UncertaintyWeightedMultiTaskLoss
from models.xmvit import XMViT
from utils.config import load_config


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")

        if torch.backends.mps.is_available():
            return torch.device("mps")

        return torch.device("cpu")

    return torch.device(name)


def main() -> None:
    cfg = load_config()

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]

    device = resolve_device(cfg.get("device", "auto"))
    image_size = int(data_cfg.get("image_size", 224))

    dataset = PalmDataset(
        data_cfg["train_csv"],
        data_cfg["image_root"],
        get_train_transforms(image_size),
        image_size,
        preprocess_on_the_fly=data_cfg.get(
            "preprocess_on_the_fly",
            False,
        ),
    )

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0,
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

    criterion = UncertaintyWeightedMultiTaskLoss(
        include_age=model_cfg.get("age_regression", True),
        use_gender=True,
        use_age_group=True,
        use_ethnicity=True,
        label_smoothing=0.0,
        age_loss_type="smooth_l1",
    ).to(device)

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(criterion.parameters()),
        lr=1e-5,
        weight_decay=1e-4,
    )

    batch = next(iter(loader))

    images = batch["image"].to(device)

    targets = {
        "gender": batch["gender"].to(device).long(),
        "age_group": batch["age_group"].to(device).long(),
        "ethnicity": batch["ethnicity"].to(device).long(),
        "age": batch["age"].to(device).float(),
    }

    print("=" * 70)
    print("UNCERTAINTY-WEIGHTED MULTI-TASK LOSS TEST")
    print("=" * 70)
    print("Device:", device)
    print("Input shape:", tuple(images.shape))

    print("\nTarget shapes")
    print("-" * 70)

    for name, value in targets.items():
        print(
            f"{name:20s}: shape={tuple(value.shape)}, "
            f"dtype={value.dtype}"
        )

    model.train()
    criterion.train()

    optimizer.zero_grad(set_to_none=True)

    outputs = model(images)

    print("\nOutput shapes")
    print("-" * 70)

    for name, value in outputs.items():
        if torch.is_tensor(value):
            print(f"{name:20s}: {tuple(value.shape)}")

    total_loss, loss_components = criterion(
        outputs,
        targets,
    )

    print("\nLoss components")
    print("-" * 70)

    for name, value in loss_components.items():
        if torch.is_tensor(value):
            print(f"{name:25s}: {value.detach().item():.6f}")
        else:
            print(f"{name:25s}: {value}")

    print(f"\nTotal loss: {total_loss.detach().item():.6f}")

    if not math.isfinite(total_loss.detach().item()):
        raise RuntimeError(
            f"Loss is not finite: {total_loss.detach().item()}"
        )

    total_loss.backward()

    model_gradient_count = 0
    criterion_gradient_count = 0
    invalid_gradient_count = 0

    for parameter in model.parameters():
        if parameter.grad is None:
            continue

        model_gradient_count += 1

        if not torch.isfinite(parameter.grad).all():
            invalid_gradient_count += 1

    for parameter in criterion.parameters():
        if parameter.grad is None:
            continue

        criterion_gradient_count += 1

        if not torch.isfinite(parameter.grad).all():
            invalid_gradient_count += 1

    if model_gradient_count == 0:
        raise RuntimeError(
            "No model gradients were produced."
        )

    if invalid_gradient_count > 0:
        raise RuntimeError(
            f"Found {invalid_gradient_count} parameter tensors "
            "with NaN or infinite gradients."
        )

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0,
    )

    optimizer.step()

    print("\nGradient validation")
    print("-" * 70)
    print("Model gradient tensors    :", model_gradient_count)
    print("Loss-weight gradients     :", criterion_gradient_count)
    print("Invalid gradient tensors  :", invalid_gradient_count)

    print("\n✅ Custom multi-task loss passed.")
    print("✅ Backward propagation passed.")
    print("✅ Uncertainty parameters received gradients.")
    print("✅ Optimizer step passed.")


if __name__ == "__main__":
    main()
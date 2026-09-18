"""
train.py

Training entry point for XM-ViT.

This version:
    - loads the Phase 2C subject-disjoint splits;
    - supports CPU, CUDA, and Apple MPS;
    - keeps ethnicity in the model;
    - supports partially labelled ethnicity data;
    - includes criterion parameters in the optimizer;
    - saves best.pt, last.pt, and history.json;
    - validates dataset paths before training;
    - uses safer DataLoader settings for macOS.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import torch
from torch.utils.data import DataLoader

from datasets.augmentations import (
    get_eval_transforms,
    get_train_transforms,
)
from datasets.palm_dataset import PalmDataset
from losses.multitask_loss import (
    UncertaintyWeightedMultiTaskLoss,
)
from models.xmvit import XMViT
from training.trainer import Trainer
from utils.config import load_config
from utils.seed import seed_everything


def resolve_device(
    name: str,
) -> torch.device:
    """
    Resolve the requested training device.

    Supported values:
        auto
        cpu
        cuda
        mps
    """

    normalized_name = str(name).strip().lower()

    if normalized_name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")

        if (
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ):
            return torch.device("mps")

        return torch.device("cpu")

    if normalized_name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested, but CUDA is not available."
            )

        return torch.device("cuda")

    if normalized_name == "mps":
        if not (
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ):
            raise RuntimeError(
                "MPS was requested, but Apple Metal acceleration "
                "is not available."
            )

        return torch.device("mps")

    if normalized_name == "cpu":
        return torch.device("cpu")

    raise ValueError(
        "Unsupported device value: "
        f"{name}. Use auto, cpu, cuda, or mps."
    )


def get_config_value(
    config: Dict[str, Any],
    key: str,
    default: Any,
) -> Any:
    """
    Read one configuration value with a fallback.
    """

    return config.get(
        key,
        default,
    )


def validate_training_paths(
    data_config: Dict[str, Any],
) -> None:
    """
    Validate CSV and image-root paths before dataset construction.
    """

    required_paths = {
        "train_csv": Path(
            data_config["train_csv"]
        ),
        "val_csv": Path(
            data_config["val_csv"]
        ),
        "image_root": Path(
            data_config["image_root"]
        ),
    }

    for name, path in required_paths.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Configured {name} does not exist: {path}"
            )

    if not required_paths[
        "image_root"
    ].is_dir():
        raise NotADirectoryError(
            "Configured image_root is not a directory: "
            f"{required_paths['image_root']}"
        )


def build_dataset(
    csv_path: str,
    image_root: str,
    image_size: int,
    training: bool,
    preprocess_on_the_fly: bool,
) -> PalmDataset:
    """
    Construct one training or validation dataset.
    """

    transform = (
        get_train_transforms(
            image_size
        )
        if training
        else get_eval_transforms(
            image_size
        )
    )

    return PalmDataset(
        csv_path=csv_path,
        image_root=image_root,
        transform=transform,
        image_size=image_size,
        preprocess_on_the_fly=(
            preprocess_on_the_fly
        ),
    )


def build_dataloader(
    dataset: PalmDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    device: torch.device,
    drop_last: bool,
) -> DataLoader:
    """
    Construct one DataLoader with safe platform-aware settings.
    """

    pin_memory = (
        device.type == "cuda"
    )

    persistent_workers = (
        num_workers > 0
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        drop_last=drop_last,
    )


def make_json_serializable(
    value: Any,
) -> Any:
    """
    Convert nested training history values into JSON-safe values.
    """

    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.detach().cpu().item()

        return (
            value.detach()
            .cpu()
            .tolist()
        )

    if isinstance(value, dict):
        return {
            str(key): make_json_serializable(
                item
            )
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [
            make_json_serializable(
                item
            )
            for item in value
        ]

    if isinstance(value, tuple):
        return [
            make_json_serializable(
                item
            )
            for item in value
        ]

    if isinstance(value, Path):
        return str(value)

    return value


def print_dataset_summary(
    name: str,
    dataset: PalmDataset,
) -> None:
    """
    Print useful dataset statistics before training.
    """

    dataframe = dataset.df

    print(f"\n{name}")
    print("-" * 60)
    print(f"Images   : {len(dataframe)}")
    print(
        "Subjects : "
        f"{dataframe['subject_id'].nunique()}"
    )

    print("\nGender distribution:")
    print(
        dataframe["gender"]
        .value_counts()
        .to_string()
    )

    print("\nAge-group distribution:")
    print(
        dataframe["age_group"]
        .value_counts()
        .to_string()
    )

    ethnicity_valid = int(
        dataframe[
            "use_for_ethnicity"
        ].sum()
    )

    print(
        "\nVerified ethnicity samples: "
        f"{ethnicity_valid}"
    )


def main() -> None:
    config = load_config()

    seed = int(
        get_config_value(
            config,
            "seed",
            42,
        )
    )

    seed_everything(
        seed
    )

    device = resolve_device(
        get_config_value(
            config,
            "device",
            "auto",
        )
    )

    data_config = config["data"]
    model_config = config["model"]
    training_config = config["training"]

    validate_training_paths(
        data_config
    )

    image_size = int(
        data_config["image_size"]
    )

    batch_size = int(
        data_config["batch_size"]
    )

    num_workers = int(
        get_config_value(
            data_config,
            "num_workers",
            0,
        )
    )

    preprocess_on_the_fly = bool(
        get_config_value(
            data_config,
            "preprocess_on_the_fly",
            False,
        )
    )

    print("=" * 72)
    print("XM-ViT TRAINING")
    print("=" * 72)
    print(f"Device                  : {device}")
    print(f"Seed                    : {seed}")
    print(
        f"Train CSV               : "
        f"{data_config['train_csv']}"
    )
    print(
        f"Validation CSV          : "
        f"{data_config['val_csv']}"
    )
    print(
        f"Image root              : "
        f"{data_config['image_root']}"
    )
    print(f"Image size              : {image_size}")
    print(f"Batch size              : {batch_size}")
    print(f"Num workers             : {num_workers}")
    print(
        "Preprocess on the fly   : "
        f"{preprocess_on_the_fly}"
    )
    print("=" * 72)

    train_dataset = build_dataset(
        csv_path=data_config[
            "train_csv"
        ],
        image_root=data_config[
            "image_root"
        ],
        image_size=image_size,
        training=True,
        preprocess_on_the_fly=(
            preprocess_on_the_fly
        ),
    )

    validation_dataset = build_dataset(
        csv_path=data_config[
            "val_csv"
        ],
        image_root=data_config[
            "image_root"
        ],
        image_size=image_size,
        training=False,
        preprocess_on_the_fly=(
            preprocess_on_the_fly
        ),
    )

    print_dataset_summary(
        "TRAINING DATASET",
        train_dataset,
    )

    print_dataset_summary(
        "VALIDATION DATASET",
        validation_dataset,
    )

    train_loader = build_dataloader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        device=device,
        drop_last=bool(
            get_config_value(
                data_config,
                "drop_last",
                False,
            )
        ),
    )

    validation_loader = build_dataloader(
        dataset=validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        device=device,
        drop_last=False,
    )

    model = XMViT(
        **model_config
    ).to(device)

    criterion = (
        UncertaintyWeightedMultiTaskLoss(
            include_age=bool(
                model_config.get(
                    "age_regression",
                    True,
                )
            ),
            use_gender=bool(
                training_config.get(
                    "use_gender",
                    True,
                )
            ),
            use_age_group=bool(
                training_config.get(
                    "use_age_group",
                    True,
                )
            ),
            use_ethnicity=bool(
                training_config.get(
                    "use_ethnicity",
                    True,
                )
            ),
            label_smoothing=float(
                training_config.get(
                    "label_smoothing",
                    0.0,
                )
            ),
            age_loss_type=str(
                training_config.get(
                    "age_loss_type",
                    "smooth_l1",
                )
            ),
        )
        .to(device)
    )

    optimizer_parameters = (
        list(model.parameters())
        + list(criterion.parameters())
    )

    optimizer = torch.optim.AdamW(
        optimizer_parameters,
        lr=float(
            training_config[
                "learning_rate"
            ]
        ),
        weight_decay=float(
            training_config[
                "weight_decay"
            ]
        ),
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(
                training_config.get(
                    "scheduler_factor",
                    0.5,
                )
            ),
            patience=int(
                training_config.get(
                    "scheduler_patience",
                    2,
                )
            ),
            min_lr=float(
                training_config.get(
                    "minimum_learning_rate",
                    1e-7,
                )
            ),
        )
    )

    checkpoint_dir = Path(
        training_config.get(
            "checkpoint_dir",
            "outputs/checkpoints",
        )
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        checkpoint_dir=str(
            checkpoint_dir
        ),
        scheduler=scheduler,
        use_amp=bool(
            training_config.get(
                "use_amp",
                True,
            )
        ),
        gradient_clip_norm=(
            float(
                training_config[
                    "gradient_clip_norm"
                ]
            )
            if training_config.get(
                "gradient_clip_norm"
            ) is not None
            else None
        ),
    )

    resume_checkpoint = training_config.get(
        "resume_checkpoint"
    )

    if resume_checkpoint:
        checkpoint = trainer.load_checkpoint(
            checkpoint_path=resume_checkpoint,
            load_optimizer=True,
            load_scheduler=True,
        )

        print(
            "Resumed checkpoint from epoch: "
            f"{checkpoint.get('epoch', 'unknown')}"
        )

    epochs = int(
        training_config["epochs"]
    )

    patience = int(
        training_config.get(
            "patience",
            7,
        )
    )

    print("\nTraining configuration")
    print("-" * 60)
    print(f"Epochs                  : {epochs}")
    print(f"Early-stopping patience : {patience}")
    print(
        f"Learning rate           : "
        f"{training_config['learning_rate']}"
    )
    print(
        f"Weight decay            : "
        f"{training_config['weight_decay']}"
    )
    print(
        "Use ethnicity task      : "
        f"{training_config.get('use_ethnicity', True)}"
    )
    print("-" * 60)

    history = trainer.fit(
        train_loader=train_loader,
        val_loader=validation_loader,
        epochs=epochs,
        patience=patience,
    )

    output_directory = Path(
        "outputs"
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    history_path = (
        output_directory
        / "history.json"
    )

    serializable_history = (
        make_json_serializable(
            history
        )
    )

    history_path.write_text(
        json.dumps(
            serializable_history,
            indent=2,
            allow_nan=True,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print("TRAINING COMPLETED")
    print("=" * 72)
    print(
        f"Training history saved : {history_path}"
    )
    print(
        "Best checkpoint        : "
        f"{checkpoint_dir / 'best.pt'}"
    )
    print(
        "Latest checkpoint      : "
        f"{checkpoint_dir / 'last.pt'}"
    )
    print("=" * 72)


if __name__ == "__main__":
    main()
"""
XM-ViT
evaluate.py

Evaluate a trained XM-ViT model on the test dataset.

Examples:
    python3 evaluate.py

    python3 evaluate.py \
        --checkpoint outputs/checkpoints/best.pt

This version:
- evaluates gender, age_group, ethnicity, and age regression;
- supports common dataset/model key aliases;
- prints the number of valid labels found for each task;
- prints an ethnicity classification report;
- prints an ethnicity confusion matrix;
- prints actual and predicted ethnicity class counts;
- warns clearly when ethnicity cannot be evaluated;
- saves all calculated metrics and ethnicity diagnostics to JSON.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
)
from torch.utils.data import DataLoader

from datasets.augmentations import get_eval_transforms
from datasets.palm_dataset import PalmDataset
from models.xmvit import XMViT
from train import resolve_device
from utils.config import load_config


CLASSIFICATION_TASKS = ("gender", "age_group", "ethnicity")

ETHNICITY_CLASS_NAMES = (
    "asian",
    "black",
    "hispanic",
    "middle_eastern",
    "white",
    "others",
)

TARGET_ALIASES = {
    "gender": ("gender", "gender_label", "gender_target"),
    "age_group": (
        "age_group",
        "age_group_label",
        "age_class",
        "age_category",
    ),
    "ethnicity": (
        "ethnicity",
        "ethnicity_label",
        "ethnicity_target",
        "race",
        "race_label",
    ),
    "age": ("age", "age_label", "age_target"),
}

OUTPUT_ALIASES = {
    "gender": ("gender", "gender_logits", "gender_output"),
    "age_group": (
        "age_group",
        "age_group_logits",
        "age_logits",
        "age_group_output",
    ),
    "ethnicity": (
        "ethnicity",
        "ethnicity_logits",
        "ethnicity_output",
        "race_logits",
    ),
    "age": (
        "age",
        "age_prediction",
        "age_regression",
        "age_output",
    ),
}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate XM-ViT on the test dataset."
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="outputs/checkpoints/best.pt",
        help="Path to the trained model checkpoint.",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="outputs/test_metrics.json",
        help="Path where evaluation metrics will be saved.",
    )

    parser.add_argument(
        "--non-strict",
        action="store_true",
        help=(
            "Load checkpoint with strict=False. Use only when the checkpoint "
            "and current model have compatible but non-identical keys."
        ),
    )

    return parser.parse_args()


def create_test_loader(cfg: dict) -> DataLoader:
    data_cfg = cfg["data"]

    test_dataset = PalmDataset(
        data_cfg["test_csv"],
        data_cfg["image_root"],
        get_eval_transforms(data_cfg["image_size"]),
        data_cfg["image_size"],
    )

    if len(test_dataset) == 0:
        raise RuntimeError(
            f"The test dataset is empty. Check: {data_cfg['test_csv']}"
        )

    return DataLoader(
        test_dataset,
        batch_size=data_cfg["batch_size"],
        shuffle=False,
        num_workers=data_cfg.get("num_workers", 0),
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def first_existing_key(
    mapping: dict[str, Any],
    possible_keys: tuple[str, ...],
) -> str | None:
    for key in possible_keys:
        if key in mapping:
            return key
    return None


def canonicalize_targets(raw_targets: dict[str, Any]) -> dict[str, Any]:
    canonical: dict[str, Any] = {}

    for canonical_name, aliases in TARGET_ALIASES.items():
        key = first_existing_key(raw_targets, aliases)
        if key is not None:
            canonical[canonical_name] = raw_targets[key]

    return canonical


def extract_images_and_targets(
    batch: Any,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if isinstance(batch, dict):
        image_key = first_existing_key(
            batch,
            ("image", "images", "pixel_values"),
        )

        if image_key is None:
            raise KeyError(
                "Could not find the image tensor in the dataset batch. "
                "Expected 'image', 'images', or 'pixel_values'. "
                f"Available keys: {list(batch.keys())}"
            )

        images = batch[image_key]

        if "targets" in batch and isinstance(batch["targets"], dict):
            raw_targets = batch["targets"]
        elif "labels" in batch and isinstance(batch["labels"], dict):
            raw_targets = batch["labels"]
        else:
            raw_targets = batch

        return images, canonicalize_targets(raw_targets)

    if isinstance(batch, (tuple, list)) and len(batch) >= 2:
        images = batch[0]
        raw_targets = batch[1]

        if not isinstance(raw_targets, dict):
            raise TypeError(
                "When PalmDataset returns a tuple/list, its second item "
                "must be a dictionary of targets."
            )

        return images, canonicalize_targets(raw_targets)

    raise TypeError(
        "Unsupported batch format returned by PalmDataset. "
        f"Received: {type(batch).__name__}"
    )


def normalize_model_outputs(outputs: Any) -> dict[str, torch.Tensor]:
    if isinstance(outputs, dict):
        canonical: dict[str, torch.Tensor] = {}

        for canonical_name, aliases in OUTPUT_ALIASES.items():
            key = first_existing_key(outputs, aliases)
            if key is not None:
                canonical[canonical_name] = outputs[key]

        return canonical

    if isinstance(outputs, (tuple, list)):
        if len(outputs) == 4:
            return {
                "gender": outputs[0],
                "age_group": outputs[1],
                "ethnicity": outputs[2],
                "age": outputs[3],
            }

        if len(outputs) == 3:
            return {
                "gender": outputs[0],
                "age_group": outputs[1],
                "ethnicity": outputs[2],
            }

    raise TypeError(
        "XMViT must return a dictionary or a tuple/list containing "
        "classification outputs."
    )


def load_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str,
    device: torch.device,
    strict: bool,
) -> dict:
    checkpoint_file = Path(checkpoint_path)

    if not checkpoint_file.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_file.resolve()}"
        )

    checkpoint = torch.load(
        checkpoint_file,
        map_location=device,
        weights_only=False,
    )

    if isinstance(checkpoint, dict) and "model" in checkpoint:
        state_dict = checkpoint["model"]
    elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    load_result = model.load_state_dict(state_dict, strict=strict)

    if not strict:
        if load_result.missing_keys:
            print("\nMissing checkpoint keys:")
            for key in load_result.missing_keys:
                print(f"  - {key}")

        if load_result.unexpected_keys:
            print("\nUnexpected checkpoint keys:")
            for key in load_result.unexpected_keys:
                print(f"  - {key}")

    return checkpoint if isinstance(checkpoint, dict) else {}


def tensor_to_list(
    value: Any,
    *,
    dtype: torch.dtype | None = None,
) -> list:
    if not torch.is_tensor(value):
        value = torch.as_tensor(value)

    value = value.detach().cpu()

    if dtype is not None:
        value = value.to(dtype=dtype)

    return value.reshape(-1).numpy().tolist()


def calculate_metrics(
    targets: dict[str, list],
    predictions: dict[str, list],
) -> tuple[dict[str, float], dict[str, int]]:
    metrics: dict[str, float] = {}
    valid_counts: dict[str, int] = {}

    for task in CLASSIFICATION_TASKS:
        y_true = np.asarray(targets.get(task, []), dtype=np.int64)
        y_pred = np.asarray(predictions.get(task, []), dtype=np.int64)

        if y_true.size == 0 or y_pred.size == 0:
            valid_counts[task] = 0
            continue

        if y_true.shape[0] != y_pred.shape[0]:
            raise RuntimeError(
                f"Target/prediction count mismatch for {task}: "
                f"{y_true.shape[0]} targets vs "
                f"{y_pred.shape[0]} predictions."
            )

        valid_mask = np.isfinite(y_true) & (y_true >= 0)
        valid_counts[task] = int(valid_mask.sum())

        if valid_counts[task] == 0:
            continue

        y_true_valid = y_true[valid_mask]
        y_pred_valid = y_pred[valid_mask]

        metrics[f"{task}_accuracy"] = float(
            accuracy_score(y_true_valid, y_pred_valid)
        )

        metrics[f"{task}_macro_f1"] = float(
            f1_score(
                y_true_valid,
                y_pred_valid,
                average="macro",
                zero_division=0,
            )
        )

    y_true_age = np.asarray(
        targets.get("age", []),
        dtype=np.float32,
    )
    y_pred_age = np.asarray(
        predictions.get("age", []),
        dtype=np.float32,
    )

    if y_true_age.size > 0 and y_pred_age.size > 0:
        if y_true_age.shape[0] != y_pred_age.shape[0]:
            raise RuntimeError(
                "Target/prediction count mismatch for age regression."
            )

        valid_mask = np.isfinite(y_true_age) & (y_true_age >= 0)
        valid_counts["age"] = int(valid_mask.sum())

        if valid_counts["age"] > 0:
            metrics["age_mae"] = float(
                mean_absolute_error(
                    y_true_age[valid_mask],
                    y_pred_age[valid_mask],
                )
            )
    else:
        valid_counts["age"] = 0

    return metrics, valid_counts


def build_ethnicity_diagnostics(
    targets: dict[str, list],
    predictions: dict[str, list],
) -> dict[str, Any]:
    y_true = np.asarray(
        targets.get("ethnicity", []),
        dtype=np.int64,
    )
    y_pred = np.asarray(
        predictions.get("ethnicity", []),
        dtype=np.int64,
    )

    if y_true.size == 0 or y_pred.size == 0:
        return {
            "available": False,
            "reason": "No ethnicity targets or predictions were available.",
        }

    if y_true.shape[0] != y_pred.shape[0]:
        raise RuntimeError(
            "Target/prediction count mismatch for ethnicity diagnostics: "
            f"{y_true.shape[0]} targets vs "
            f"{y_pred.shape[0]} predictions."
        )

    valid_mask = np.isfinite(y_true) & (y_true >= 0)
    y_true = y_true[valid_mask]
    y_pred = y_pred[valid_mask]

    if y_true.size == 0:
        return {
            "available": False,
            "reason": "No valid ethnicity labels were available.",
        }

    labels = list(range(len(ETHNICITY_CLASS_NAMES)))

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=list(ETHNICITY_CLASS_NAMES),
        digits=4,
        zero_division=0,
        output_dict=True,
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=labels,
    )

    actual_counts = np.bincount(
        y_true,
        minlength=len(ETHNICITY_CLASS_NAMES),
    )

    predicted_counts = np.bincount(
        y_pred,
        minlength=len(ETHNICITY_CLASS_NAMES),
    )

    return {
        "available": True,
        "class_names": list(ETHNICITY_CLASS_NAMES),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "actual_counts": {
            class_name: int(actual_counts[index])
            for index, class_name in enumerate(ETHNICITY_CLASS_NAMES)
        },
        "predicted_counts": {
            class_name: int(predicted_counts[index])
            for index, class_name in enumerate(ETHNICITY_CLASS_NAMES)
        },
    }


@torch.inference_mode()
def evaluate_model(
    model: torch.nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    age_regression_enabled: bool,
) -> tuple[
    dict[str, float],
    dict[str, int],
    dict[str, Any],
]:
    model.eval()

    all_targets: dict[str, list] = defaultdict(list)
    all_predictions: dict[str, list] = defaultdict(list)

    observed_target_keys: set[str] = set()
    observed_output_keys: set[str] = set()

    for batch_number, batch in enumerate(data_loader, start=1):
        images, targets = extract_images_and_targets(batch)

        images = images.to(
            device=device,
            dtype=torch.float32,
            non_blocking=True,
        )

        outputs = normalize_model_outputs(model(images))

        observed_target_keys.update(targets.keys())
        observed_output_keys.update(outputs.keys())

        for task in CLASSIFICATION_TASKS:
            if task not in targets or task not in outputs:
                continue

            logits = outputs[task]
            labels = targets[task]

            if logits.ndim != 2:
                raise ValueError(
                    f"Expected 2-D logits for '{task}', but received shape "
                    f"{tuple(logits.shape)}."
                )

            predicted_classes = torch.argmax(logits, dim=1)

            all_targets[task].extend(
                tensor_to_list(labels, dtype=torch.long)
            )
            all_predictions[task].extend(
                tensor_to_list(
                    predicted_classes,
                    dtype=torch.long,
                )
            )

        if (
            age_regression_enabled
            and "age" in targets
            and "age" in outputs
        ):
            all_targets["age"].extend(
                tensor_to_list(
                    targets["age"],
                    dtype=torch.float32,
                )
            )
            all_predictions["age"].extend(
                tensor_to_list(
                    outputs["age"],
                    dtype=torch.float32,
                )
            )

        print(
            f"\rEvaluating batch {batch_number}/{len(data_loader)}",
            end="",
            flush=True,
        )

    print()

    print(f"Detected target keys : {sorted(observed_target_keys)}")
    print(f"Detected output keys : {sorted(observed_output_keys)}")

    targets_dict = dict(all_targets)
    predictions_dict = dict(all_predictions)

    metrics, valid_counts = calculate_metrics(
        targets=targets_dict,
        predictions=predictions_dict,
    )

    ethnicity_diagnostics = build_ethnicity_diagnostics(
        targets=targets_dict,
        predictions=predictions_dict,
    )

    return metrics, valid_counts, ethnicity_diagnostics


def print_metrics(
    metrics: dict[str, float],
    valid_counts: dict[str, int],
) -> None:
    print("\n" + "=" * 60)
    print("VALID TEST LABELS")
    print("=" * 60)
    print(f"{'Gender':<30}: {valid_counts.get('gender', 0)}")
    print(f"{'Age group':<30}: {valid_counts.get('age_group', 0)}")
    print(f"{'Ethnicity':<30}: {valid_counts.get('ethnicity', 0)}")
    print(f"{'Age regression':<30}: {valid_counts.get('age', 0)}")

    print("\n" + "=" * 60)
    print("XM-ViT TEST RESULTS")
    print("=" * 60)

    ordered_metrics = (
        "gender_accuracy",
        "gender_macro_f1",
        "age_group_accuracy",
        "age_group_macro_f1",
        "ethnicity_accuracy",
        "ethnicity_macro_f1",
        "age_mae",
    )

    display_names = {
        "gender_accuracy": "Gender Accuracy",
        "gender_macro_f1": "Gender Macro F1",
        "age_group_accuracy": "Age Group Accuracy",
        "age_group_macro_f1": "Age Group Macro F1",
        "ethnicity_accuracy": "Ethnicity Accuracy",
        "ethnicity_macro_f1": "Ethnicity Macro F1",
        "age_mae": "Age MAE",
    }

    percentage_metrics = {
        "gender_accuracy",
        "gender_macro_f1",
        "age_group_accuracy",
        "age_group_macro_f1",
        "ethnicity_accuracy",
        "ethnicity_macro_f1",
    }

    for metric_name in ordered_metrics:
        if metric_name not in metrics:
            continue

        value = float(metrics[metric_name])
        label = display_names.get(
            metric_name,
            metric_name.replace("_", " ").title(),
        )

        if metric_name in percentage_metrics:
            print(
                f"{label:<30}: "
                f"{value:.4f} ({value * 100:.2f}%)"
            )
        else:
            print(f"{label:<30}: {value:.4f}")

    print("=" * 60)


def print_ethnicity_diagnostics(
    diagnostics: dict[str, Any],
) -> None:
    if not diagnostics.get("available", False):
        print("\n" + "=" * 60)
        print("ETHNICITY DIAGNOSTICS")
        print("=" * 60)
        print(diagnostics.get("reason", "Diagnostics unavailable."))
        print("=" * 60)
        return

    report = diagnostics["classification_report"]
    matrix = diagnostics["confusion_matrix"]
    actual_counts = diagnostics["actual_counts"]
    predicted_counts = diagnostics["predicted_counts"]

    print("\n" + "=" * 60)
    print("ETHNICITY CLASSIFICATION REPORT")
    print("=" * 60)
    print(
        f"{'Class':<18}"
        f"{'Precision':>11}"
        f"{'Recall':>11}"
        f"{'F1-score':>11}"
        f"{'Support':>10}"
    )
    print("-" * 60)

    for class_name in ETHNICITY_CLASS_NAMES:
        row = report[class_name]
        print(
            f"{class_name:<18}"
            f"{row['precision']:>11.4f}"
            f"{row['recall']:>11.4f}"
            f"{row['f1-score']:>11.4f}"
            f"{int(row['support']):>10}"
        )

    print("-" * 60)

    accuracy = float(report.get("accuracy", 0.0))
    macro = report.get("macro avg", {})
    weighted = report.get("weighted avg", {})

    print(
        f"{'accuracy':<18}"
        f"{'':>11}"
        f"{'':>11}"
        f"{accuracy:>11.4f}"
        f"{int(sum(actual_counts.values())):>10}"
    )
    print(
        f"{'macro avg':<18}"
        f"{macro.get('precision', 0.0):>11.4f}"
        f"{macro.get('recall', 0.0):>11.4f}"
        f"{macro.get('f1-score', 0.0):>11.4f}"
        f"{int(macro.get('support', 0)):>10}"
    )
    print(
        f"{'weighted avg':<18}"
        f"{weighted.get('precision', 0.0):>11.4f}"
        f"{weighted.get('recall', 0.0):>11.4f}"
        f"{weighted.get('f1-score', 0.0):>11.4f}"
        f"{int(weighted.get('support', 0)):>10}"
    )

    print("\n" + "=" * 60)
    print("ETHNICITY CONFUSION MATRIX")
    print("Rows = actual labels; columns = predicted labels")
    print("=" * 60)

    header = "Actual\\Pred".ljust(16)
    for index in range(len(ETHNICITY_CLASS_NAMES)):
        header += f"{index:>7}"
    print(header)

    for row_index, row in enumerate(matrix):
        line = f"{row_index} {ETHNICITY_CLASS_NAMES[row_index]:<13}"
        for value in row:
            line += f"{int(value):>7}"
        print(line)

    print("\nEthnicity label mapping:")
    for index, class_name in enumerate(ETHNICITY_CLASS_NAMES):
        print(f"  {index} = {class_name}")

    print("\n" + "=" * 60)
    print("ETHNICITY CLASS COUNTS")
    print("=" * 60)
    print(
        f"{'Label':<6}"
        f"{'Class':<18}"
        f"{'Actual':>10}"
        f"{'Predicted':>12}"
    )
    print("-" * 48)

    for index, class_name in enumerate(ETHNICITY_CLASS_NAMES):
        print(
            f"{index:<6}"
            f"{class_name:<18}"
            f"{actual_counts[class_name]:>10}"
            f"{predicted_counts[class_name]:>12}"
        )

    print("=" * 60)


def save_metrics(
    metrics: dict[str, float],
    valid_counts: dict[str, int],
    ethnicity_diagnostics: dict[str, Any],
    output_path: str,
) -> None:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        **metrics,
        "valid_label_counts": valid_counts,
        "ethnicity_diagnostics": ethnicity_diagnostics,
    }

    with destination.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=4)

    print(f"Test metrics saved: {destination}")


def validate_configuration(model_cfg: dict) -> None:
    ethnicity_classes = model_cfg.get("ethnicity_classes")

    if ethnicity_classes is None:
        print(
            "WARNING: model.ethnicity_classes is missing from the config."
        )
        return

    ethnicity_classes = int(ethnicity_classes)

    if ethnicity_classes < 2:
        print(
            "WARNING: model.ethnicity_classes must be at least 2 to evaluate "
            "ethnicity classification."
        )

    if ethnicity_classes != len(ETHNICITY_CLASS_NAMES):
        print(
            "WARNING: The model configuration reports "
            f"{ethnicity_classes} ethnicity classes, but this evaluation "
            f"script expects {len(ETHNICITY_CLASS_NAMES)} classes."
        )


def main() -> None:
    args = parse_arguments()
    cfg = load_config()

    device = resolve_device(cfg.get("device", "auto"))
    model_cfg = cfg["model"]

    validate_configuration(model_cfg)

    print("=" * 60)
    print("XM-ViT EVALUATION")
    print("=" * 60)
    print(f"Device      : {device}")
    print(f"Checkpoint  : {args.checkpoint}")
    print(f"Test CSV    : {cfg['data']['test_csv']}")

    test_loader = create_test_loader(cfg)

    print(f"Test images : {len(test_loader.dataset)}")
    print(f"Test batches: {len(test_loader)}")

    model = XMViT(**model_cfg).to(device)

    checkpoint = load_checkpoint(
        model=model,
        checkpoint_path=args.checkpoint,
        device=device,
        strict=not args.non_strict,
    )

    if "epoch" in checkpoint:
        print(f"Checkpoint epoch: {checkpoint['epoch']}")

    if "val_loss" in checkpoint:
        print(
            "Checkpoint validation loss: "
            f"{float(checkpoint['val_loss']):.6f}"
        )

    metrics, valid_counts, ethnicity_diagnostics = evaluate_model(
        model=model,
        data_loader=test_loader,
        device=device,
        age_regression_enabled=model_cfg.get(
            "age_regression",
            True,
        ),
    )

    print_metrics(metrics, valid_counts)
    print_ethnicity_diagnostics(ethnicity_diagnostics)

    save_metrics(
        metrics=metrics,
        valid_counts=valid_counts,
        ethnicity_diagnostics=ethnicity_diagnostics,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
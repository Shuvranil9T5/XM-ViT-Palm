"""
training/metrics.py

Metrics for XM-ViT multi-task validation.

Classification tasks:
    - gender
    - age_group
    - ethnicity

Regression task:
    - age
"""

from __future__ import annotations

from typing import Dict, Iterable

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)


def _to_numpy(
    values: Iterable,
) -> np.ndarray:
    """
    Convert a list or array-like object to a one-dimensional NumPy array.
    """

    return np.asarray(
        list(values)
    ).reshape(-1)


def _classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task: str,
) -> Dict[str, float]:
    """
    Calculate classification metrics for one task.
    """

    if y_true.shape[0] != y_pred.shape[0]:
        raise ValueError(
            f"Target and prediction lengths differ for '{task}': "
            f"{y_true.shape[0]} versus {y_pred.shape[0]}."
        )

    if y_true.size == 0:
        return {}

    return {
        f"{task}_accuracy": float(
            accuracy_score(
                y_true,
                y_pred,
            )
        ),
        f"{task}_macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        f"{task}_macro_precision": float(
            precision_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        f"{task}_macro_recall": float(
            recall_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
    }


def compute_metrics(
    targets: Dict[str, Iterable],
    predictions: Dict[str, Iterable],
) -> Dict[str, float]:
    """
    Compute all available XM-ViT validation metrics.

    Missing tasks are skipped safely.
    """

    metrics: Dict[str, float] = {}

    classification_tasks = (
        "gender",
        "age_group",
        "ethnicity",
    )

    for task in classification_tasks:
        if (
            task not in targets
            or task not in predictions
        ):
            continue

        y_true = _to_numpy(
            targets[task]
        )

        y_pred = _to_numpy(
            predictions[task]
        )

        if y_true.size == 0:
            continue

        metrics.update(
            _classification_metrics(
                y_true=y_true,
                y_pred=y_pred,
                task=task,
            )
        )

    if (
        "age" in targets
        and "age" in predictions
    ):
        age_true = _to_numpy(
            targets["age"]
        ).astype(np.float64)

        age_pred = _to_numpy(
            predictions["age"]
        ).astype(np.float64)

        if age_true.shape[0] != age_pred.shape[0]:
            raise ValueError(
                "Age target and prediction lengths differ: "
                f"{age_true.shape[0]} versus "
                f"{age_pred.shape[0]}."
            )

        if age_true.size > 0:
            finite_mask = (
                np.isfinite(age_true)
                & np.isfinite(age_pred)
            )

            age_true = age_true[
                finite_mask
            ]

            age_pred = age_pred[
                finite_mask
            ]

            if age_true.size > 0:
                mae = mean_absolute_error(
                    age_true,
                    age_pred,
                )

                mse = mean_squared_error(
                    age_true,
                    age_pred,
                )

                metrics["age_mae"] = float(
                    mae
                )

                metrics["age_rmse"] = float(
                    np.sqrt(mse)
                )

    return metrics
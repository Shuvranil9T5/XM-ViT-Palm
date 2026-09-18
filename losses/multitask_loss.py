"""
losses/multitask_loss.py

Weighted uncertainty-based multi-task loss for XM-ViT.

Tasks:
    1. Gender classification
    2. Age-group classification
    3. Ethnicity classification
    4. Optional age regression

Ethnicity mapping:
    0 = asian
    1 = black
    2 = hispanic
    3 = middle_eastern
    4 = white
    5 = others

The ethnicity loss uses inverse-frequency class weights calculated from
the current training split:

    asian             420
    black             562
    hispanic          765
    middle_eastern    435
    white             525
    others            328

Missing labels may be represented by a negative value. Ethnicity may
also use ethnicity_mask=False and ignore index -100.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class UncertaintyWeightedMultiTaskLoss(nn.Module):
    """
    Combine task losses using learnable homoscedastic uncertainty.

    Parameters
    ----------
    include_age:
        Include the continuous age-regression task.

    use_gender:
        Include gender classification.

    use_age_group:
        Include age-group classification.

    use_ethnicity:
        Include ethnicity classification.

    label_smoothing:
        Label smoothing used for classification losses.

    age_loss_type:
        Either "smooth_l1", "l1", or "mse".

    ethnicity_loss_weight:
        Extra fixed multiplier applied before uncertainty weighting.
        A value of 2.0 gives the weak ethnicity branch stronger gradients.

    ethnicity_class_weights:
        Optional six-element class-weight sequence. When omitted, weights
        are computed from the current training distribution.

    ethnicity_ignore_index:
        Label value ignored by ethnicity cross-entropy.
    """

    DEFAULT_ETHNICITY_COUNTS = (
        420.0,  # asian
        562.0,  # black
        765.0,  # hispanic
        435.0,  # middle_eastern
        525.0,  # white
        328.0,  # others
    )

    def __init__(
        self,
        include_age: bool = True,
        use_gender: bool = True,
        use_age_group: bool = True,
        use_ethnicity: bool = True,
        label_smoothing: float = 0.0,
        age_loss_type: str = "smooth_l1",
        ethnicity_loss_weight: float = 2.0,
        ethnicity_class_weights: list[float] | tuple[float, ...] | None = None,
        ethnicity_ignore_index: int = -100,
    ) -> None:
        super().__init__()

        self.include_age = bool(include_age)
        self.use_gender = bool(use_gender)
        self.use_age_group = bool(use_age_group)
        self.use_ethnicity = bool(use_ethnicity)

        self.label_smoothing = float(label_smoothing)
        self.age_loss_type = str(age_loss_type).strip().lower()
        self.ethnicity_loss_weight = float(ethnicity_loss_weight)
        self.ethnicity_ignore_index = int(ethnicity_ignore_index)

        if not 0.0 <= self.label_smoothing < 1.0:
            raise ValueError("label_smoothing must be in the range [0, 1).")

        if self.ethnicity_loss_weight <= 0:
            raise ValueError("ethnicity_loss_weight must be greater than 0.")

        if self.age_loss_type not in {"smooth_l1", "l1", "mse"}:
            raise ValueError(
                "age_loss_type must be 'smooth_l1', 'l1', or 'mse'."
            )

        if ethnicity_class_weights is None:
            class_weights = self._balanced_class_weights(
                self.DEFAULT_ETHNICITY_COUNTS
            )
        else:
            if len(ethnicity_class_weights) != 6:
                raise ValueError(
                    "ethnicity_class_weights must contain exactly 6 values."
                )
            class_weights = torch.tensor(
                ethnicity_class_weights,
                dtype=torch.float32,
            )

        self.register_buffer(
            "ethnicity_class_weights",
            class_weights,
            persistent=True,
        )

        self.task_names: list[str] = []

        if self.use_gender:
            self.task_names.append("gender")

        if self.use_age_group:
            self.task_names.append("age_group")

        if self.use_ethnicity:
            self.task_names.append("ethnicity")

        if self.include_age:
            self.task_names.append("age")

        if not self.task_names:
            raise ValueError("At least one task must be enabled.")

        # One learnable log variance per enabled task.
        self.log_vars = nn.ParameterDict(
            {
                task_name: nn.Parameter(torch.zeros((), dtype=torch.float32))
                for task_name in self.task_names
            }
        )

    @staticmethod
    def _balanced_class_weights(
        class_counts: tuple[float, ...],
    ) -> torch.Tensor:
        """
        Compute sklearn-style balanced class weights:

            total_samples / (number_of_classes * class_count)
        """
        counts = torch.tensor(class_counts, dtype=torch.float32)

        if torch.any(counts <= 0):
            raise ValueError("All ethnicity class counts must be positive.")

        total = counts.sum()
        number_of_classes = float(counts.numel())

        return total / (number_of_classes * counts)

    @staticmethod
    def _first_tensor(
        mapping: dict[str, Any],
        keys: tuple[str, ...],
        *,
        required: bool = True,
    ) -> torch.Tensor | None:
        for key in keys:
            if key in mapping:
                value = mapping[key]

                if not isinstance(value, torch.Tensor):
                    value = torch.as_tensor(value)

                return value

        if required:
            raise KeyError(
                f"None of the required keys were found: {keys}. "
                f"Available keys: {list(mapping.keys())}"
            )

        return None

    @staticmethod
    def _valid_classification_mask(
        targets: torch.Tensor,
        extra_mask: torch.Tensor | None = None,
        ignore_index: int | None = None,
    ) -> torch.Tensor:
        targets = targets.reshape(-1)

        valid = torch.isfinite(targets.float()) & targets.ge(0)

        if ignore_index is not None:
            valid = valid & targets.ne(ignore_index)

        if extra_mask is not None:
            extra_mask = extra_mask.reshape(-1).bool()

            if extra_mask.numel() != targets.numel():
                raise ValueError(
                    "Classification mask and target lengths do not match."
                )

            valid = valid & extra_mask

        return valid

    @staticmethod
    def _valid_regression_mask(
        predictions: torch.Tensor,
        targets: torch.Tensor,
        extra_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        predictions = predictions.reshape(-1)
        targets = targets.reshape(-1)

        if predictions.numel() != targets.numel():
            raise ValueError(
                "Age prediction and target lengths do not match."
            )

        valid = (
            torch.isfinite(predictions)
            & torch.isfinite(targets)
            & targets.ge(0)
        )

        if extra_mask is not None:
            extra_mask = extra_mask.reshape(-1).bool()

            if extra_mask.numel() != targets.numel():
                raise ValueError(
                    "Age mask and target lengths do not match."
                )

            valid = valid & extra_mask

        return valid

    def _classification_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        class_weights: torch.Tensor | None = None,
        ignore_index: int | None = None,
    ) -> tuple[torch.Tensor | None, int]:
        if logits.ndim != 2:
            raise ValueError(
                "Classification logits must have shape [batch, classes]. "
                f"Received: {tuple(logits.shape)}"
            )

        targets = targets.reshape(-1).long()

        if logits.size(0) != targets.numel():
            raise ValueError(
                "Classification output/target batch mismatch: "
                f"{logits.size(0)} predictions versus "
                f"{targets.numel()} targets."
            )

        valid = self._valid_classification_mask(
            targets=targets,
            extra_mask=mask,
            ignore_index=ignore_index,
        )

        valid_count = int(valid.sum().item())

        if valid_count == 0:
            return None, 0

        valid_logits = logits[valid]
        valid_targets = targets[valid]

        loss = F.cross_entropy(
            valid_logits,
            valid_targets,
            weight=class_weights,
            label_smoothing=self.label_smoothing,
        )

        return loss, valid_count

    def _age_regression_loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, int]:
        predictions = predictions.reshape(-1).float()
        targets = targets.reshape(-1).float()

        valid = self._valid_regression_mask(
            predictions=predictions,
            targets=targets,
            extra_mask=mask,
        )

        valid_count = int(valid.sum().item())

        if valid_count == 0:
            return None, 0

        predictions = predictions[valid]
        targets = targets[valid]

        if self.age_loss_type == "smooth_l1":
            loss = F.smooth_l1_loss(predictions, targets)
        elif self.age_loss_type == "l1":
            loss = F.l1_loss(predictions, targets)
        else:
            loss = F.mse_loss(predictions, targets)

        return loss, valid_count

    def _uncertainty_weighted_loss(
        self,
        task_name: str,
        raw_loss: torch.Tensor,
    ) -> torch.Tensor:
        """
        Kendall-style homoscedastic uncertainty weighting:

            exp(-s) * L + s

        where s is the learnable log variance.
        """
        log_var = self.log_vars[task_name]
        return torch.exp(-log_var) * raw_loss + log_var

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        batch: dict[str, Any],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if not isinstance(outputs, dict):
            raise TypeError("outputs must be a dictionary.")

        if not isinstance(batch, dict):
            raise TypeError("batch must be a dictionary.")

        weighted_losses: list[torch.Tensor] = []
        metrics: dict[str, float] = {}

        if self.use_gender:
            gender_logits = self._first_tensor(
                outputs,
                ("gender", "gender_logits", "gender_output"),
            )
            gender_targets = self._first_tensor(
                batch,
                ("gender", "gender_label", "gender_target"),
            )
            gender_mask = self._first_tensor(
                batch,
                ("gender_mask",),
                required=False,
            )

            gender_loss, gender_count = self._classification_loss(
                logits=gender_logits,
                targets=gender_targets,
                mask=gender_mask,
            )

            metrics["valid_gender_samples"] = float(gender_count)

            if gender_loss is not None:
                weighted_losses.append(
                    self._uncertainty_weighted_loss(
                        "gender",
                        gender_loss,
                    )
                )
                metrics["gender_loss"] = float(
                    gender_loss.detach().cpu().item()
                )

        if self.use_age_group:
            age_group_logits = self._first_tensor(
                outputs,
                (
                    "age_group",
                    "age_group_logits",
                    "age_logits",
                    "age_group_output",
                ),
            )
            age_group_targets = self._first_tensor(
                batch,
                (
                    "age_group",
                    "age_group_label",
                    "age_class",
                    "age_category",
                ),
            )
            age_group_mask = self._first_tensor(
                batch,
                ("age_group_mask",),
                required=False,
            )

            age_group_loss, age_group_count = self._classification_loss(
                logits=age_group_logits,
                targets=age_group_targets,
                mask=age_group_mask,
            )

            metrics["valid_age_group_samples"] = float(age_group_count)

            if age_group_loss is not None:
                weighted_losses.append(
                    self._uncertainty_weighted_loss(
                        "age_group",
                        age_group_loss,
                    )
                )
                metrics["age_group_loss"] = float(
                    age_group_loss.detach().cpu().item()
                )

        if self.use_ethnicity:
            ethnicity_logits = self._first_tensor(
                outputs,
                (
                    "ethnicity",
                    "ethnicity_logits",
                    "ethnicity_output",
                    "race_logits",
                ),
            )
            ethnicity_targets = self._first_tensor(
                batch,
                (
                    "ethnicity",
                    "ethnicity_label",
                    "ethnicity_target",
                    "race",
                    "race_label",
                ),
            )
            ethnicity_mask = self._first_tensor(
                batch,
                ("ethnicity_mask",),
                required=False,
            )

            if ethnicity_logits.size(1) != 6:
                raise ValueError(
                    "The ethnicity head must output 6 logits. "
                    f"Received shape: {tuple(ethnicity_logits.shape)}"
                )

            class_weights = self.ethnicity_class_weights.to(
                device=ethnicity_logits.device,
                dtype=ethnicity_logits.dtype,
            )

            ethnicity_loss, ethnicity_count = self._classification_loss(
                logits=ethnicity_logits,
                targets=ethnicity_targets,
                mask=ethnicity_mask,
                class_weights=class_weights,
                ignore_index=self.ethnicity_ignore_index,
            )

            metrics["valid_ethnicity_samples"] = float(ethnicity_count)

            if ethnicity_loss is not None:
                boosted_ethnicity_loss = (
                    self.ethnicity_loss_weight * ethnicity_loss
                )

                weighted_losses.append(
                    self._uncertainty_weighted_loss(
                        "ethnicity",
                        boosted_ethnicity_loss,
                    )
                )

                metrics["ethnicity_loss"] = float(
                    ethnicity_loss.detach().cpu().item()
                )
                metrics["weighted_ethnicity_loss"] = float(
                    boosted_ethnicity_loss.detach().cpu().item()
                )

        if self.include_age:
            age_predictions = self._first_tensor(
                outputs,
                (
                    "age",
                    "age_prediction",
                    "age_regression",
                    "age_output",
                ),
            )
            age_targets = self._first_tensor(
                batch,
                ("age", "age_label", "age_target"),
            )
            age_mask = self._first_tensor(
                batch,
                ("age_mask",),
                required=False,
            )

            age_loss, age_count = self._age_regression_loss(
                predictions=age_predictions,
                targets=age_targets,
                mask=age_mask,
            )

            metrics["valid_age_samples"] = float(age_count)

            if age_loss is not None:
                weighted_losses.append(
                    self._uncertainty_weighted_loss(
                        "age",
                        age_loss,
                    )
                )
                metrics["age_loss"] = float(
                    age_loss.detach().cpu().item()
                )

        if not weighted_losses:
            raise RuntimeError(
                "No valid task losses were produced for this batch."
            )

        total_loss = torch.stack(weighted_losses).sum()

        metrics["total_loss"] = float(
            total_loss.detach().cpu().item()
        )

        for task_name in self.task_names:
            metrics[f"{task_name}_log_var"] = float(
                self.log_vars[task_name].detach().cpu().item()
            )

        return total_loss, metrics
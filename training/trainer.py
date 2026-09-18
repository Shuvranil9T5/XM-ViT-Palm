"""
training/trainer.py

Complete trainer for XM-ViT.

Supports:
    - CPU, CUDA, and Apple MPS
    - Automatic mixed precision on CUDA
    - Multi-task classification and age regression
    - Missing-label masks
    - Gradient clipping
    - Learning-rate scheduler
    - Early stopping
    - best.pt and last.pt checkpoints
    - Resume training
    - Complete metric collection
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from training.metrics import compute_metrics


class Trainer:
    """
    XM-ViT multi-task model trainer.
    """

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        checkpoint_dir: str = "outputs/checkpoints",
        scheduler: Optional[Any] = None,
        use_amp: bool = True,
        gradient_clip_norm: Optional[float] = None,
    ) -> None:
        """
        Initialize the trainer.

        Parameters
        ----------
        model:
            XM-ViT model.

        criterion:
            Multi-task loss function.

        optimizer:
            PyTorch optimizer.

        device:
            CPU, CUDA, or MPS device.

        checkpoint_dir:
            Folder where best.pt and last.pt are saved.

        scheduler:
            Optional learning-rate scheduler.

        use_amp:
            Enable automatic mixed precision on CUDA.

        gradient_clip_norm:
            Maximum gradient norm. None disables clipping.
        """

        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.scheduler = scheduler

        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.gradient_clip_norm = gradient_clip_norm

        # CUDA AMP is only enabled when CUDA is actually used.
        self.use_amp = bool(
            use_amp
            and self.device.type == "cuda"
        )

        self.scaler = torch.amp.GradScaler(
            device="cuda",
            enabled=self.use_amp,
        )

        self.best_validation_loss = float("inf")
        self.start_epoch = 0

    # ------------------------------------------------------------------
    # Batch helpers
    # ------------------------------------------------------------------

    def _move_tensor(
        self,
        value: Any,
        dtype: Optional[torch.dtype] = None,
    ) -> Any:
        """
        Move a tensor to the configured device.
        """

        if not isinstance(value, torch.Tensor):
            return value

        if dtype is not None:
            value = value.to(dtype=dtype)

        return value.to(
            self.device,
            non_blocking=self.device.type == "cuda",
        )

    def _prepare_batch(
        self,
        batch: Dict[str, Any],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Move images, labels, and optional masks to the device.
        """

        if "image" not in batch:
            raise KeyError(
                "Dataset batch does not contain the 'image' key."
            )

        images = self._move_tensor(
            batch["image"],
            dtype=torch.float32,
        )

        targets: Dict[str, torch.Tensor] = {}

        classification_tasks = (
            "gender",
            "age_group",
            "ethnicity",
        )

        for task in classification_tasks:
            if task in batch:
                targets[task] = self._move_tensor(
                    batch[task],
                    dtype=torch.long,
                )

        if "age" in batch:
            targets["age"] = self._move_tensor(
                batch["age"],
                dtype=torch.float32,
            )

        # Missing-label masks supported by the loss function.
        mask_keys = (
            "gender_mask",
            "age_group_mask",
            "ethnicity_mask",
            "age_mask",
            "use_for_gender",
            "use_for_age_group",
            "use_for_ethnicity",
            "use_for_age",
        )

        for key in mask_keys:
            if key in batch:
                targets[key] = self._move_tensor(
                    batch[key]
                )

        return images, targets

    @staticmethod
    def _extract_loss(
        criterion_result: Any,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Normalize different criterion return formats.

        Supported formats:
            loss
            loss, loss_dict
            {"loss": loss, ...}
        """

        if isinstance(criterion_result, torch.Tensor):
            return criterion_result, {}

        if isinstance(criterion_result, tuple):
            if len(criterion_result) == 0:
                raise ValueError(
                    "Criterion returned an empty tuple."
                )

            loss = criterion_result[0]

            if not isinstance(loss, torch.Tensor):
                raise TypeError(
                    "The first criterion tuple item must be a tensor."
                )

            raw_loss_dict = (
                criterion_result[1]
                if len(criterion_result) > 1
                and isinstance(criterion_result[1], dict)
                else {}
            )

            loss_dict = Trainer._convert_loss_dict(
                raw_loss_dict
            )

            return loss, loss_dict

        if isinstance(criterion_result, dict):
            if "loss" not in criterion_result:
                raise KeyError(
                    "Criterion dictionary output must contain 'loss'."
                )

            loss = criterion_result["loss"]

            if not isinstance(loss, torch.Tensor):
                raise TypeError(
                    "criterion_result['loss'] must be a tensor."
                )

            loss_dict = Trainer._convert_loss_dict(
                {
                    key: value
                    for key, value in criterion_result.items()
                    if key != "loss"
                }
            )

            return loss, loss_dict

        raise TypeError(
            "Unsupported criterion output type: "
            f"{type(criterion_result).__name__}"
        )

    @staticmethod
    def _convert_loss_dict(
        loss_dict: Dict[str, Any],
    ) -> Dict[str, float]:
        """
        Convert component losses to regular Python floats.
        """

        converted: Dict[str, float] = {}

        for key, value in loss_dict.items():
            if isinstance(value, torch.Tensor):
                if value.numel() == 1:
                    converted[str(key)] = float(
                        value.detach().cpu().item()
                    )
            elif isinstance(
                value,
                (int, float, np.number),
            ):
                converted[str(key)] = float(value)

        return converted

    # ------------------------------------------------------------------
    # Missing-label mask helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _find_task_mask(
        targets: Dict[str, torch.Tensor],
        task: str,
    ) -> Optional[torch.Tensor]:
        """
        Find the validity mask for a task.
        """

        possible_keys = (
            f"{task}_mask",
            f"use_for_{task}",
        )

        for key in possible_keys:
            if key in targets:
                mask = targets[key]

                if not isinstance(mask, torch.Tensor):
                    continue

                return mask.reshape(-1).bool()

        return None

    @staticmethod
    def _valid_classification_mask(
        target: torch.Tensor,
        explicit_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        Build a mask that removes invalid classification labels.
        """

        target = target.reshape(-1)

        valid = target >= 0

        if explicit_mask is not None:
            explicit_mask = explicit_mask.reshape(-1)

            if explicit_mask.numel() != target.numel():
                raise ValueError(
                    "Classification mask length does not match "
                    "the target length."
                )

            valid = valid & explicit_mask.bool()

        return valid

    @staticmethod
    def _valid_regression_mask(
        target: torch.Tensor,
        explicit_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        Build a mask that removes NaN or infinite regression labels.
        """

        target = target.reshape(-1)

        valid = torch.isfinite(target)

        if explicit_mask is not None:
            explicit_mask = explicit_mask.reshape(-1)

            if explicit_mask.numel() != target.numel():
                raise ValueError(
                    "Regression mask length does not match "
                    "the target length."
                )

            valid = valid & explicit_mask.bool()

        return valid

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train_one_epoch(
        self,
        loader: DataLoader,
        epoch: Optional[int] = None,
    ) -> Dict[str, float]:
        """
        Train the model for one epoch.
        """

        if len(loader) == 0:
            raise ValueError(
                "The training DataLoader contains zero batches."
            )

        self.model.train()
        self.criterion.train()

        total_loss = 0.0
        processed_batches = 0
        component_loss_totals: Dict[str, float] = defaultdict(
            float
        )

        description = (
            f"Train {epoch}"
            if epoch is not None
            else "Training"
        )

        progress_bar = tqdm(
            loader,
            desc=description,
            leave=False,
        )

        for batch in progress_bar:
            images, targets = self._prepare_batch(batch)

            self.optimizer.zero_grad(
                set_to_none=True
            )

            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=self.use_amp,
            ):
                outputs = self.model(images)

                criterion_result = self.criterion(
                    outputs,
                    targets,
                )

                loss, loss_dict = self._extract_loss(
                    criterion_result
                )

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    "A non-finite training loss was detected: "
                    f"{loss.detach().cpu().item()}"
                )

            if self.use_amp:
                self.scaler.scale(loss).backward()

                if self.gradient_clip_norm is not None:
                    self.scaler.unscale_(
                        self.optimizer
                    )

                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        max_norm=self.gradient_clip_norm,
                    )

                self.scaler.step(
                    self.optimizer
                )

                self.scaler.update()

            else:
                loss.backward()

                if self.gradient_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        max_norm=self.gradient_clip_norm,
                    )

                self.optimizer.step()

            batch_loss = float(
                loss.detach().cpu().item()
            )

            total_loss += batch_loss
            processed_batches += 1

            for key, value in loss_dict.items():
                component_loss_totals[key] += value

            progress_bar.set_postfix(
                loss=f"{batch_loss:.4f}"
            )

        epoch_metrics: Dict[str, float] = {
            "loss": total_loss / processed_batches
        }

        for key, total in component_loss_totals.items():
            epoch_metrics[f"component_{key}"] = (
                total / processed_batches
            )

        return epoch_metrics

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def validate(
        self,
        loader: DataLoader,
        epoch: Optional[int] = None,
    ) -> Dict[str, float]:
        """
        Validate the model and compute task metrics.
        """

        if len(loader) == 0:
            raise ValueError(
                "The validation DataLoader contains zero batches."
            )

        self.model.eval()
        self.criterion.eval()

        total_loss = 0.0
        processed_batches = 0

        component_loss_totals: Dict[str, float] = defaultdict(
            float
        )

        collected_targets: Dict[str, list] = defaultdict(
            list
        )

        collected_predictions: Dict[str, list] = defaultdict(
            list
        )

        description = (
            f"Validate {epoch}"
            if epoch is not None
            else "Validation"
        )

        progress_bar = tqdm(
            loader,
            desc=description,
            leave=False,
        )

        for batch in progress_bar:
            images, targets = self._prepare_batch(batch)

            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=self.use_amp,
            ):
                outputs = self.model(images)

                criterion_result = self.criterion(
                    outputs,
                    targets,
                )

                loss, loss_dict = self._extract_loss(
                    criterion_result
                )

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    "A non-finite validation loss was detected: "
                    f"{loss.detach().cpu().item()}"
                )

            batch_loss = float(
                loss.detach().cpu().item()
            )

            total_loss += batch_loss
            processed_batches += 1

            for key, value in loss_dict.items():
                component_loss_totals[key] += value

            self._collect_predictions(
                outputs=outputs,
                targets=targets,
                collected_targets=collected_targets,
                collected_predictions=collected_predictions,
            )

            progress_bar.set_postfix(
                loss=f"{batch_loss:.4f}"
            )

        metrics = compute_metrics(
            targets=dict(collected_targets),
            predictions=dict(collected_predictions),
        )

        metrics["loss"] = (
            total_loss / processed_batches
        )

        for key, total in component_loss_totals.items():
            metrics[f"component_{key}"] = (
                total / processed_batches
            )

        return metrics

    def _collect_predictions(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        collected_targets: Dict[str, list],
        collected_predictions: Dict[str, list],
    ) -> None:
        """
        Collect valid targets and predictions for metrics.
        """

        classification_tasks = (
            "gender",
            "age_group",
            "ethnicity",
        )

        for task in classification_tasks:
            if task not in outputs or task not in targets:
                continue

            target = targets[task].reshape(-1)

            explicit_mask = self._find_task_mask(
                targets,
                task,
            )

            valid_mask = self._valid_classification_mask(
                target,
                explicit_mask,
            )

            if not torch.any(valid_mask):
                continue

            logits = outputs[task]

            if logits.ndim != 2:
                raise ValueError(
                    f"Output '{task}' must have shape "
                    "[batch_size, number_of_classes], "
                    f"but received {tuple(logits.shape)}."
                )

            predictions = torch.argmax(
                logits,
                dim=1,
            )

            if predictions.numel() != target.numel():
                raise ValueError(
                    f"Prediction count for '{task}' does not "
                    "match target count."
                )

            collected_targets[task].extend(
                target[valid_mask]
                .detach()
                .cpu()
                .tolist()
            )

            collected_predictions[task].extend(
                predictions[valid_mask]
                .detach()
                .cpu()
                .tolist()
            )

        if "age" in outputs and "age" in targets:
            target_age = targets["age"].reshape(-1)

            explicit_mask = self._find_task_mask(
                targets,
                "age",
            )

            valid_mask = self._valid_regression_mask(
                target_age,
                explicit_mask,
            )

            if torch.any(valid_mask):
                predicted_age = outputs["age"].reshape(-1)

                if predicted_age.numel() != target_age.numel():
                    raise ValueError(
                        "Age prediction count does not match "
                        "age target count."
                    )

                collected_targets["age"].extend(
                    target_age[valid_mask]
                    .detach()
                    .cpu()
                    .tolist()
                )

                collected_predictions["age"].extend(
                    predicted_age[valid_mask]
                    .detach()
                    .cpu()
                    .tolist()
                )

    # ------------------------------------------------------------------
    # Fit and early stopping
    # ------------------------------------------------------------------

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int,
        patience: int = 7,
    ) -> list:
        """
        Train for multiple epochs with checkpointing and early stopping.
        """

        if epochs <= 0:
            raise ValueError(
                "epochs must be greater than zero."
            )

        if patience < 0:
            raise ValueError(
                "patience cannot be negative."
            )

        history = []
        epochs_without_improvement = 0

        for epoch_index in range(
            self.start_epoch,
            epochs,
        ):
            epoch_number = epoch_index + 1

            print("\n" + "=" * 72)
            print(
                f"EPOCH {epoch_number}/{epochs}"
            )
            print("=" * 72)

            train_metrics = self.train_one_epoch(
                train_loader,
                epoch=epoch_number,
            )

            validation_metrics = self.validate(
                val_loader,
                epoch=epoch_number,
            )

            validation_loss = float(
                validation_metrics["loss"]
            )

            if self.scheduler is not None:
                if isinstance(
                    self.scheduler,
                    torch.optim.lr_scheduler.ReduceLROnPlateau,
                ):
                    self.scheduler.step(
                        validation_loss
                    )
                else:
                    self.scheduler.step()

            current_learning_rate = float(
                self.optimizer.param_groups[0]["lr"]
            )

            epoch_record = {
                "epoch": epoch_number,
                "learning_rate": current_learning_rate,
                "train": train_metrics,
                "validation": validation_metrics,
            }

            history.append(epoch_record)

            self._print_epoch_summary(
                epoch_number=epoch_number,
                train_metrics=train_metrics,
                validation_metrics=validation_metrics,
                learning_rate=current_learning_rate,
            )

            improved = (
                validation_loss
                < self.best_validation_loss
            )

            if improved:
                self.best_validation_loss = validation_loss
                epochs_without_improvement = 0

                self.save_checkpoint(
                    checkpoint_path=(
                        self.checkpoint_dir
                        / "best.pt"
                    ),
                    epoch=epoch_number,
                    validation_loss=validation_loss,
                    history=history,
                )

                print(
                    "\nBest checkpoint updated: "
                    f"{self.checkpoint_dir / 'best.pt'}"
                )

            else:
                epochs_without_improvement += 1

            self.save_checkpoint(
                checkpoint_path=(
                    self.checkpoint_dir
                    / "last.pt"
                ),
                epoch=epoch_number,
                validation_loss=validation_loss,
                history=history,
            )

            print(
                "Latest checkpoint saved: "
                f"{self.checkpoint_dir / 'last.pt'}"
            )

            if (
                patience > 0
                and epochs_without_improvement >= patience
            ):
                print(
                    "\nEarly stopping activated after "
                    f"{epochs_without_improvement} epoch(s) "
                    "without validation-loss improvement."
                )
                break

        return history

    @staticmethod
    def _print_epoch_summary(
        epoch_number: int,
        train_metrics: Dict[str, float],
        validation_metrics: Dict[str, float],
        learning_rate: float,
    ) -> None:
        """
        Print epoch results.
        """

        print("\nEpoch summary")
        print("-" * 72)
        print(f"Epoch                 : {epoch_number}")
        print(
            f"Learning rate         : {learning_rate:.8f}"
        )
        print(
            f"Training loss         : "
            f"{train_metrics['loss']:.6f}"
        )
        print(
            f"Validation loss       : "
            f"{validation_metrics['loss']:.6f}"
        )

        for key, value in validation_metrics.items():
            if key == "loss":
                continue

            if isinstance(
                value,
                (int, float, np.number),
            ):
                print(
                    f"{key:22s}: {float(value):.6f}"
                )

        print("-" * 72)

    # ------------------------------------------------------------------
    # Checkpoints
    # ------------------------------------------------------------------

    def save_checkpoint(
        self,
        checkpoint_path: Path | str,
        epoch: int,
        validation_loss: float,
        history: Optional[list] = None,
    ) -> None:
        """
        Save the complete training state.
        """

        checkpoint_path = Path(
            checkpoint_path
        )

        checkpoint_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        checkpoint = {
            "epoch": int(epoch),
            "model": self.model.state_dict(),
            "criterion": self.criterion.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": (
                self.scheduler.state_dict()
                if self.scheduler is not None
                else None
            ),
            "scaler": (
                self.scaler.state_dict()
                if self.use_amp
                else None
            ),
            "val_loss": float(validation_loss),
            "best_val_loss": float(
                self.best_validation_loss
            ),
            "history": history or [],
        }

        torch.save(
            checkpoint,
            checkpoint_path,
        )

    def load_checkpoint(
        self,
        checkpoint_path: str | Path,
        load_optimizer: bool = True,
        load_scheduler: bool = True,
    ) -> Dict[str, Any]:
        """
        Restore model and optional optimizer/scheduler state.
        """

        checkpoint_path = Path(
            checkpoint_path
        )

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=False,
        )

        model_state = checkpoint.get(
            "model",
            checkpoint.get(
                "model_state_dict"
            ),
        )

        if model_state is None:
            raise KeyError(
                "Checkpoint does not contain a model state."
            )

        self.model.load_state_dict(
            model_state
        )

        criterion_state = checkpoint.get(
            "criterion"
        )

        if criterion_state is not None:
            self.criterion.load_state_dict(
                criterion_state
            )

        if load_optimizer:
            optimizer_state = checkpoint.get(
                "optimizer",
                checkpoint.get(
                    "optimizer_state_dict"
                ),
            )

            if optimizer_state is not None:
                self.optimizer.load_state_dict(
                    optimizer_state
                )

        if (
            load_scheduler
            and self.scheduler is not None
        ):
            scheduler_state = checkpoint.get(
                "scheduler"
            )

            if scheduler_state is not None:
                self.scheduler.load_state_dict(
                    scheduler_state
                )

        scaler_state = checkpoint.get(
            "scaler"
        )

        if (
            self.use_amp
            and scaler_state is not None
        ):
            self.scaler.load_state_dict(
                scaler_state
            )

        loaded_epoch = int(
            checkpoint.get(
                "epoch",
                0,
            )
        )

        self.start_epoch = loaded_epoch

        self.best_validation_loss = float(
            checkpoint.get(
                "best_val_loss",
                checkpoint.get(
                    "val_loss",
                    float("inf"),
                ),
            )
        )

        print(
            f"Checkpoint loaded: {checkpoint_path}"
        )
        print(
            f"Resume epoch     : {self.start_epoch + 1}"
        )
        print(
            "Best val loss    : "
            f"{self.best_validation_loss:.6f}"
        )

        return checkpoint
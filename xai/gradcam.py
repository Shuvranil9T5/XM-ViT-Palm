"""
Gradient-based Class Activation Mapping for XM-ViT.

This implementation supports:

1. Vision Transformer token features:
       [batch, tokens, embedding_dimension]

2. CNN-style spatial feature maps:
       [batch, channels, height, width]

Supported classification tasks:

    gender
    age_group
    ethnicity

Example:

python3 xai/vit_gradcam.py \
    --image data/raw/sample.jpg \
    --checkpoint outputs/checkpoints/best.pt \
    --task gender \
    --output outputs/xai/gender_gradcam.jpg
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F


# -------------------------------------------------------------------------
# Project imports
# -------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from datasets.augmentations import get_eval_transforms
from models.xmvit import XMViT
from train import resolve_device
from utils.config import load_config


# -------------------------------------------------------------------------
# Constants
# -------------------------------------------------------------------------

SUPPORTED_TASKS = (
    "gender",
    "age_group",
    "ethnicity",
)

TASK_OUTPUT_KEYS = {
    "gender": (
        "gender",
        "gender_logits",
        "gender_output",
        "gender_pred",
    ),
    "age_group": (
        "age_group",
        "age_group_logits",
        "age_group_output",
        "age_group_pred",
    ),
    "ethnicity": (
        "ethnicity",
        "ethnicity_logits",
        "ethnicity_output",
        "ethnicity_pred",
    ),
}

TASK_TUPLE_INDEX = {
    "gender": 0,
    "age_group": 1,
    "ethnicity": 2,
}


# -------------------------------------------------------------------------
# Grad-CAM implementation
# -------------------------------------------------------------------------

class ViTGradCAM:
    """
    Grad-CAM generator for Vision Transformer and CNN feature layers.

    Parameters
    ----------
    model:
        Trained XM-ViT model.

    target_layer:
        Layer whose activations and gradients will be used.

        For timm ViT models, a suitable target is usually:

            model.backbone.vit.blocks[-1].norm1

        or:

            model.backbone.blocks[-1].norm1

    patch_grid:
        Optional patch-grid size.

        For ViT-B/16 with 224x224 input:

            224 / 16 = 14

        Therefore:

            patch_grid = 14

        If omitted, the grid is inferred automatically.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        target_layer: torch.nn.Module,
        patch_grid: Optional[int] = None,
    ) -> None:
        self.model = model
        self.target_layer = target_layer
        self.patch_grid = patch_grid

        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None

        self.forward_handle = target_layer.register_forward_hook(
            self._save_activations
        )

        self.backward_handle = target_layer.register_full_backward_hook(
            self._save_gradients
        )

    def _save_activations(
        self,
        module: torch.nn.Module,
        inputs: Tuple[Any, ...],
        output: Any,
    ) -> None:
        """
        Save target-layer activations during the forward pass.
        """

        tensor = self._extract_tensor(output)

        # Do not detach here because Grad-CAM needs the computation graph
        # during the backward pass.
        self.activations = tensor

    def _save_gradients(
        self,
        module: torch.nn.Module,
        grad_input: Tuple[Any, ...],
        grad_output: Tuple[Any, ...],
    ) -> None:
        """
        Save gradients flowing out of the target layer.
        """

        tensor = self._extract_tensor(grad_output)
        self.gradients = tensor

    @staticmethod
    def _extract_tensor(value: Any) -> torch.Tensor:
        """
        Extract the first tensor from a tensor, sequence, or mapping.
        """

        if isinstance(value, torch.Tensor):
            return value

        if isinstance(value, Mapping):
            for item in value.values():
                if isinstance(item, torch.Tensor):
                    return item

        if isinstance(value, (tuple, list)):
            for item in value:
                if isinstance(item, torch.Tensor):
                    return item

        raise TypeError(
            "Could not extract a tensor from the hooked layer output. "
            f"Received type: {type(value).__name__}"
        )

    @staticmethod
    def _select_task_logits(
        outputs: Any,
        task: str,
    ) -> torch.Tensor:
        """
        Extract classification logits for one task.

        Supports dictionary outputs such as:

            {
                "gender": ...,
                "age_group": ...,
                "ethnicity": ...,
                "age": ...
            }

        and tuple/list outputs such as:

            (
                gender_logits,
                age_group_logits,
                ethnicity_logits,
                age_prediction
            )
        """

        if task not in SUPPORTED_TASKS:
            raise ValueError(
                f"Unsupported task '{task}'. "
                f"Choose from: {', '.join(SUPPORTED_TASKS)}"
            )

        if isinstance(outputs, Mapping):
            for key in TASK_OUTPUT_KEYS[task]:
                if key in outputs:
                    logits = outputs[key]

                    if not isinstance(logits, torch.Tensor):
                        raise TypeError(
                            f"Output '{key}' is not a tensor."
                        )

                    return logits

            raise KeyError(
                f"Could not locate output for task '{task}'. "
                f"Available output keys: {list(outputs.keys())}"
            )

        if isinstance(outputs, (tuple, list)):
            index = TASK_TUPLE_INDEX[task]

            if index >= len(outputs):
                raise IndexError(
                    f"Model returned {len(outputs)} outputs, but task "
                    f"'{task}' expects output index {index}."
                )

            logits = outputs[index]

            if not isinstance(logits, torch.Tensor):
                raise TypeError(
                    f"Tuple output at index {index} is not a tensor."
                )

            return logits

        raise TypeError(
            "XMViT output must be a dictionary, tuple, or list. "
            f"Received: {type(outputs).__name__}"
        )

    def _resolve_patch_grid(
        self,
        token_count: int,
    ) -> Tuple[int, bool]:
        """
        Determine the patch-grid size.

        Returns
        -------
        grid_size:
            Spatial height/width of patch tokens.

        remove_cls:
            Whether the first token should be removed as the CLS token.
        """

        if self.patch_grid is not None:
            expected_without_cls = self.patch_grid * self.patch_grid
            expected_with_cls = expected_without_cls + 1

            if token_count == expected_with_cls:
                return self.patch_grid, True

            if token_count == expected_without_cls:
                return self.patch_grid, False

            raise ValueError(
                f"Configured patch_grid={self.patch_grid}, but target layer "
                f"returned {token_count} tokens. Expected "
                f"{expected_without_cls} or {expected_with_cls} tokens."
            )

        grid_without_cls = int(math.sqrt(token_count))

        if grid_without_cls * grid_without_cls == token_count:
            return grid_without_cls, False

        if token_count > 1:
            patch_count = token_count - 1
            grid_with_cls = int(math.sqrt(patch_count))

            if grid_with_cls * grid_with_cls == patch_count:
                return grid_with_cls, True

        raise ValueError(
            f"Token count {token_count} cannot be converted into a square "
            "patch grid. Specify --patch-grid manually."
        )

    def _token_cam(
        self,
        activations: torch.Tensor,
        gradients: torch.Tensor,
    ) -> torch.Tensor:
        """
        Generate Grad-CAM from transformer tokens.

        Expected shapes:

            activations: [B, N, C]
            gradients:   [B, N, C]
        """

        if activations.shape != gradients.shape:
            raise ValueError(
                "Activation and gradient shapes do not match: "
                f"{tuple(activations.shape)} vs {tuple(gradients.shape)}"
            )

        batch_size, token_count, embedding_dimension = activations.shape

        grid_size, remove_cls = self._resolve_patch_grid(token_count)

        if remove_cls:
            activations = activations[:, 1:, :]
            gradients = gradients[:, 1:, :]

        patch_count = activations.shape[1]

        if patch_count != grid_size * grid_size:
            raise ValueError(
                f"Patch-token count {patch_count} does not match "
                f"grid {grid_size}x{grid_size}."
            )

        # Convert token layout:
        #
        # [B, N, C] -> [B, C, H, W]
        activation_map = (
            activations
            .reshape(
                batch_size,
                grid_size,
                grid_size,
                embedding_dimension,
            )
            .permute(0, 3, 1, 2)
            .contiguous()
        )

        gradient_map = (
            gradients
            .reshape(
                batch_size,
                grid_size,
                grid_size,
                embedding_dimension,
            )
            .permute(0, 3, 1, 2)
            .contiguous()
        )

        # Global-average-pool gradients spatially.
        weights = gradient_map.mean(
            dim=(2, 3),
            keepdim=True,
        )

        cam = (
            weights * activation_map
        ).sum(
            dim=1,
            keepdim=True,
        )

        return cam

    @staticmethod
    def _cnn_cam(
        activations: torch.Tensor,
        gradients: torch.Tensor,
    ) -> torch.Tensor:
        """
        Generate Grad-CAM from convolutional feature maps.

        Expected shapes:

            activations: [B, C, H, W]
            gradients:   [B, C, H, W]
        """

        if activations.shape != gradients.shape:
            raise ValueError(
                "Activation and gradient shapes do not match: "
                f"{tuple(activations.shape)} vs {tuple(gradients.shape)}"
            )

        weights = gradients.mean(
            dim=(2, 3),
            keepdim=True,
        )

        cam = (
            weights * activations
        ).sum(
            dim=1,
            keepdim=True,
        )

        return cam

    def generate(
        self,
        input_tensor: torch.Tensor,
        task: str = "gender",
        class_index: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, float]:
        """
        Generate a normalized Grad-CAM heatmap.

        Parameters
        ----------
        input_tensor:
            Model input with shape:

                [1, channels, height, width]

        task:
            One of:

                gender
                age_group
                ethnicity

        class_index:
            Optional class to explain.

            When omitted, the model's predicted class is used.

        Returns
        -------
        heatmap:
            Float NumPy array in the range [0, 1].

        class_index:
            Explained class index.

        confidence:
            Softmax confidence for that class.
        """

        if input_tensor.ndim != 4:
            raise ValueError(
                "input_tensor must have four dimensions: "
                "[batch, channels, height, width]. "
                f"Received shape: {tuple(input_tensor.shape)}"
            )

        if input_tensor.shape[0] != 1:
            raise ValueError(
                "Grad-CAM currently expects a single image with batch size 1."
            )

        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        self.activations = None
        self.gradients = None

        # Forward pass must not use torch.no_grad().
        outputs = self.model(input_tensor)

        logits = self._select_task_logits(
            outputs=outputs,
            task=task,
        )

        if logits.ndim != 2:
            raise ValueError(
                f"Task '{task}' must produce logits shaped [B, C]. "
                f"Received: {tuple(logits.shape)}"
            )

        if logits.shape[0] != 1:
            raise ValueError(
                "Grad-CAM currently supports one image at a time."
            )

        probabilities = F.softmax(
            logits,
            dim=1,
        )

        number_of_classes = logits.shape[1]

        if class_index is None:
            class_index = int(
                probabilities.argmax(dim=1).item()
            )

        if not 0 <= class_index < number_of_classes:
            raise ValueError(
                f"class_index={class_index} is invalid for task '{task}', "
                f"which has {number_of_classes} classes."
            )

        selected_score = logits[
            0,
            class_index,
        ]

        selected_score.backward()

        if self.activations is None:
            raise RuntimeError(
                "No activations were captured. "
                "The selected target layer may not have been used "
                "during the forward pass."
            )

        if self.gradients is None:
            raise RuntimeError(
                "No gradients were captured. "
                "Choose a target layer that contributes to the task output."
            )

        activations = self.activations
        gradients = self.gradients

        if activations.ndim == 3:
            cam = self._token_cam(
                activations=activations,
                gradients=gradients,
            )

        elif activations.ndim == 4:
            cam = self._cnn_cam(
                activations=activations,
                gradients=gradients,
            )

        else:
            raise ValueError(
                "Unsupported target-layer output shape: "
                f"{tuple(activations.shape)}. "
                "Expected [B, N, C] or [B, C, H, W]."
            )

        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=input_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        cam = cam[0, 0]

        cam_min = cam.min()
        cam_max = cam.max()

        denominator = cam_max - cam_min

        if float(denominator.detach().cpu()) <= 1e-12:
            cam = torch.zeros_like(cam)
        else:
            cam = (
                cam - cam_min
            ) / (
                denominator + 1e-8
            )

        confidence = float(
            probabilities[
                0,
                class_index,
            ].detach().cpu().item()
        )

        heatmap = cam.detach().cpu().numpy()

        return (
            heatmap,
            class_index,
            confidence,
        )

    def close(self) -> None:
        """
        Remove forward and backward hooks.
        """

        if self.forward_handle is not None:
            self.forward_handle.remove()
            self.forward_handle = None

        if self.backward_handle is not None:
            self.backward_handle.remove()
            self.backward_handle = None

    def __enter__(self) -> "ViTGradCAM":
        return self

    def __exit__(
        self,
        exc_type: Any,
        exc_value: Any,
        traceback: Any,
    ) -> None:
        self.close()


# -------------------------------------------------------------------------
# Target-layer resolution
# -------------------------------------------------------------------------

def find_target_layer(
    model: torch.nn.Module,
) -> Tuple[str, torch.nn.Module]:
    """
    Locate a suitable final Vision Transformer layer.

    Preference order:

    1. Last block norm1
    2. Last block norm2
    3. Last complete transformer block
    """

    direct_candidates = [
        (
            "backbone.vit.blocks[-1].norm1",
            lambda current_model:
            current_model.backbone.vit.blocks[-1].norm1,
        ),
        (
            "backbone.blocks[-1].norm1",
            lambda current_model:
            current_model.backbone.blocks[-1].norm1,
        ),
        (
            "vit.blocks[-1].norm1",
            lambda current_model:
            current_model.vit.blocks[-1].norm1,
        ),
        (
            "blocks[-1].norm1",
            lambda current_model:
            current_model.blocks[-1].norm1,
        ),
        (
            "backbone.vit.blocks[-1].norm2",
            lambda current_model:
            current_model.backbone.vit.blocks[-1].norm2,
        ),
        (
            "backbone.blocks[-1].norm2",
            lambda current_model:
            current_model.backbone.blocks[-1].norm2,
        ),
        (
            "vit.blocks[-1].norm2",
            lambda current_model:
            current_model.vit.blocks[-1].norm2,
        ),
        (
            "blocks[-1].norm2",
            lambda current_model:
            current_model.blocks[-1].norm2,
        ),
    ]

    for layer_name, getter in direct_candidates:
        try:
            layer = getter(model)

            if isinstance(layer, torch.nn.Module):
                print(
                    f"Grad-CAM target layer: {layer_name}"
                )

                return layer_name, layer

        except (AttributeError, IndexError, TypeError):
            continue

    # Fallback: look for norm1 layers inside transformer blocks.
    named_modules = dict(model.named_modules())

    norm1_candidates: List[Tuple[str, torch.nn.Module]] = []

    for name, module in named_modules.items():
        lowered = name.lower()

        is_transformer_norm = (
            lowered.endswith(".norm1")
            and (
                ".blocks." in lowered
                or ".encoder.layers." in lowered
                or ".transformer.layers." in lowered
            )
        )

        if is_transformer_norm:
            norm1_candidates.append(
                (name, module)
            )

    if norm1_candidates:
        layer_name, layer = norm1_candidates[-1]

        print(
            f"Grad-CAM target layer: {layer_name}"
        )

        return layer_name, layer

    # Final fallback: full transformer blocks.
    block_candidates: List[Tuple[str, torch.nn.Module]] = []

    for name, module in named_modules.items():
        lowered = name.lower()

        if (
            ".blocks." in lowered
            or ".encoder.layers." in lowered
            or ".transformer.layers." in lowered
        ):
            # Avoid choosing submodules such as dropout or MLP layers.
            final_component = lowered.split(".")[-1]

            if final_component.isdigit():
                block_candidates.append(
                    (name, module)
                )

    if block_candidates:
        layer_name, layer = block_candidates[-1]

        print(
            f"Grad-CAM target layer: {layer_name}"
        )

        return layer_name, layer

    raise RuntimeError(
        "Could not automatically locate a suitable transformer layer.\n\n"
        "Inspect your model layers with:\n\n"
        "python3 -c \"from models.xmvit import XMViT; "
        "from utils.config import load_config; "
        "cfg=load_config(); "
        "m=XMViT(**cfg['model']); "
        "[print(n, type(x).__name__) for n,x in m.named_modules()]\""
    )


# -------------------------------------------------------------------------
# Image visualization
# -------------------------------------------------------------------------

def overlay_heatmap(
    image_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """
    Overlay a Grad-CAM heatmap on an RGB image.

    Returns
    -------
    overlay_bgr:
        OpenCV-compatible BGR image.
    """

    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(
            "image_rgb must have shape [height, width, 3]."
        )

    if heatmap.ndim != 2:
        raise ValueError(
            "heatmap must be a two-dimensional array."
        )

    if not 0.0 <= alpha <= 1.0:
        raise ValueError(
            "alpha must be between 0 and 1."
        )

    height, width = image_rgb.shape[:2]

    resized_heatmap = cv2.resize(
        heatmap.astype(np.float32),
        (width, height),
        interpolation=cv2.INTER_LINEAR,
    )

    resized_heatmap = np.clip(
        resized_heatmap,
        0.0,
        1.0,
    )

    heatmap_uint8 = np.uint8(
        resized_heatmap * 255.0
    )

    colored_heatmap_bgr = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET,
    )

    image_bgr = cv2.cvtColor(
        image_rgb,
        cv2.COLOR_RGB2BGR,
    )

    overlay_bgr = cv2.addWeighted(
        image_bgr,
        1.0 - alpha,
        colored_heatmap_bgr,
        alpha,
        0.0,
    )

    return overlay_bgr


def create_three_panel_visualization(
    image_rgb: np.ndarray,
    heatmap: np.ndarray,
    overlay_bgr: np.ndarray,
) -> np.ndarray:
    """
    Create:

        original | heatmap | Grad-CAM overlay
    """

    height, width = image_rgb.shape[:2]

    original_bgr = cv2.cvtColor(
        image_rgb,
        cv2.COLOR_RGB2BGR,
    )

    resized_heatmap = cv2.resize(
        heatmap.astype(np.float32),
        (width, height),
        interpolation=cv2.INTER_LINEAR,
    )

    resized_heatmap = np.clip(
        resized_heatmap,
        0.0,
        1.0,
    )

    colored_heatmap = cv2.applyColorMap(
        np.uint8(resized_heatmap * 255.0),
        cv2.COLORMAP_JET,
    )

    panel = np.concatenate(
        [
            original_bgr,
            colored_heatmap,
            overlay_bgr,
        ],
        axis=1,
    )

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(
        0.5,
        width / 900.0,
    )
    thickness = max(
        1,
        int(width / 350),
    )

    titles = [
        ("Original Palmprint", 10),
        ("Grad-CAM Heatmap", width + 10),
        ("Heatmap Overlay", 2 * width + 10),
    ]

    for title, x_position in titles:
        cv2.putText(
            panel,
            title,
            (x_position, 28),
            font,
            font_scale,
            (255, 255, 255),
            thickness + 2,
            cv2.LINE_AA,
        )

        cv2.putText(
            panel,
            title,
            (x_position, 28),
            font,
            font_scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA,
        )

    return panel


# -------------------------------------------------------------------------
# Image loading and preprocessing
# -------------------------------------------------------------------------

def transform_image(
    image_rgb: np.ndarray,
    transform: Any,
) -> torch.Tensor:
    """
    Apply either an Albumentations or torchvision-style transform.
    """

    # First try Albumentations.
    try:
        transformed = transform(
            image=image_rgb
        )

        if isinstance(transformed, Mapping):
            if "image" not in transformed:
                raise KeyError(
                    "Transform output dictionary does not contain 'image'."
                )

            tensor = transformed["image"]

        else:
            tensor = transformed

    except (TypeError, KeyError):
        # Fallback for torchvision/PIL transforms.
        from PIL import Image

        pil_image = Image.fromarray(
            image_rgb
        )

        tensor = transform(
            pil_image
        )

    if isinstance(tensor, np.ndarray):
        tensor = torch.from_numpy(
            tensor
        )

    if not isinstance(tensor, torch.Tensor):
        raise TypeError(
            "Evaluation transform must return a torch.Tensor or NumPy array. "
            f"Received: {type(tensor).__name__}"
        )

    # Convert HWC to CHW when required.
    if tensor.ndim == 3:
        if tensor.shape[0] not in (1, 3, 4):
            tensor = tensor.permute(
                2,
                0,
                1,
            )

    if tensor.ndim != 3:
        raise ValueError(
            "Transformed image must have shape [C, H, W]. "
            f"Received shape: {tuple(tensor.shape)}"
        )

    # Remove alpha channel if present.
    if tensor.shape[0] == 4:
        tensor = tensor[:3]

    # Convert grayscale to RGB when required by ViT.
    if tensor.shape[0] == 1:
        tensor = tensor.repeat(
            3,
            1,
            1,
        )

    tensor = tensor.float()

    # Normalize raw uint8-style tensors if transform did not normalize them.
    if tensor.max().item() > 1.5:
        tensor = tensor / 255.0

    return tensor


def load_image(
    image_path: str,
    image_size: int,
    transform: Any,
    device: torch.device,
) -> Tuple[np.ndarray, torch.Tensor]:
    """
    Load a palmprint image and prepare it for XM-ViT.
    """

    image_file = Path(
        image_path
    )

    if not image_file.exists():
        raise FileNotFoundError(
            f"Image does not exist: {image_file}"
        )

    image_bgr = cv2.imread(
        str(image_file),
        cv2.IMREAD_COLOR,
    )

    if image_bgr is None:
        raise FileNotFoundError(
            f"OpenCV could not read image: {image_file}"
        )

    image_rgb = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB,
    )

    resized_rgb = cv2.resize(
        image_rgb,
        (image_size, image_size),
        interpolation=cv2.INTER_AREA,
    )

    tensor = transform_image(
        image_rgb=resized_rgb,
        transform=transform,
    )

    input_tensor = tensor.unsqueeze(
        0
    ).to(
        device=device,
        dtype=torch.float32,
    )

    return (
        resized_rgb,
        input_tensor,
    )


# -------------------------------------------------------------------------
# Model creation and checkpoint loading
# -------------------------------------------------------------------------

def build_model(
    model_config: Dict[str, Any],
) -> torch.nn.Module:
    """
    Build XMViT while supporting common constructor styles.
    """

    constructor_attempts = [
        lambda: XMViT(
            **model_config
        ),
        lambda: XMViT(
            model_config
        ),
        lambda: XMViT(),
    ]

    errors: List[str] = []

    for constructor in constructor_attempts:
        try:
            return constructor()

        except TypeError as error:
            errors.append(
                str(error)
            )

    raise TypeError(
        "Could not construct XMViT using the available constructor styles.\n"
        "Errors:\n- "
        + "\n- ".join(errors)
    )


def extract_model_state_dict(
    checkpoint: Any,
) -> Dict[str, torch.Tensor]:
    """
    Extract model weights from common checkpoint structures.
    """

    if isinstance(checkpoint, Mapping):
        candidate_keys = (
            "model",
            "model_state_dict",
            "state_dict",
            "network",
            "weights",
        )

        for key in candidate_keys:
            value = checkpoint.get(key)

            if isinstance(value, Mapping):
                return dict(value)

        # Checkpoint may itself be a state dictionary.
        if checkpoint and all(
            isinstance(value, torch.Tensor)
            for value in checkpoint.values()
        ):
            return dict(checkpoint)

    raise ValueError(
        "Could not find model weights in the checkpoint. "
        "Expected one of these keys: model, model_state_dict, "
        "state_dict, network, or weights."
    )


def clean_state_dict_keys(
    state_dict: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """
    Remove prefixes added by DataParallel or torch.compile.
    """

    prefixes = (
        "module.",
        "_orig_mod.",
    )

    cleaned_state_dict: Dict[str, torch.Tensor] = {}

    for key, value in state_dict.items():
        cleaned_key = key

        prefix_removed = True

        while prefix_removed:
            prefix_removed = False

            for prefix in prefixes:
                if cleaned_key.startswith(prefix):
                    cleaned_key = cleaned_key[
                        len(prefix):
                    ]

                    prefix_removed = True

        cleaned_state_dict[
            cleaned_key
        ] = value

    return cleaned_state_dict


def load_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str,
    device: torch.device,
    strict: bool = True,
) -> None:
    """
    Load trained weights into the model.
    """

    checkpoint_file = Path(
        checkpoint_path
    )

    if not checkpoint_file.exists():
        raise FileNotFoundError(
            f"Checkpoint does not exist: {checkpoint_file}"
        )

    try:
        checkpoint = torch.load(
            str(checkpoint_file),
            map_location=device,
            weights_only=False,
        )

    except TypeError:
        # Compatibility with older PyTorch versions.
        checkpoint = torch.load(
            str(checkpoint_file),
            map_location=device,
        )

    state_dict = extract_model_state_dict(
        checkpoint
    )

    state_dict = clean_state_dict_keys(
        state_dict
    )

    if strict:
        model.load_state_dict(
            state_dict,
            strict=True,
        )

    else:
        missing_keys, unexpected_keys = model.load_state_dict(
            state_dict,
            strict=False,
        )

        if missing_keys:
            print(
                "\nWarning: Missing checkpoint keys"
            )

            for key in missing_keys:
                print(
                    f"  - {key}"
                )

        if unexpected_keys:
            print(
                "\nWarning: Unexpected checkpoint keys"
            )

            for key in unexpected_keys:
                print(
                    f"  - {key}"
                )


# -------------------------------------------------------------------------
# Command-line program
# -------------------------------------------------------------------------

def parse_arguments() -> argparse.Namespace:
    """
    Parse command-line arguments.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Generate Grad-CAM visualization for an XM-ViT "
            "palmprint classification task."
        )
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to the palmprint image.",
    )

    parser.add_argument(
        "--checkpoint",
        default="outputs/checkpoints/best.pt",
        help="Path to the trained checkpoint.",
    )

    parser.add_argument(
        "--task",
        choices=list(SUPPORTED_TASKS),
        default="gender",
        help="Classification task to explain.",
    )

    parser.add_argument(
        "--class-index",
        type=int,
        default=None,
        help=(
            "Optional class index to explain. "
            "The predicted class is used when omitted."
        ),
    )

    parser.add_argument(
        "--output",
        default="outputs/xai/grad_cam.jpg",
        help="Path for saving the Grad-CAM overlay.",
    )

    parser.add_argument(
        "--heatmap-output",
        default=None,
        help="Optional path for saving the raw colored heatmap.",
    )

    parser.add_argument(
        "--panel-output",
        default=None,
        help=(
            "Optional path for saving the original, heatmap, "
            "and overlay as one panel."
        ),
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=0.45,
        help="Heatmap opacity between 0 and 1.",
    )

    parser.add_argument(
        "--patch-grid",
        type=int,
        default=None,
        help=(
            "Optional ViT patch-grid size. "
            "For ViT-B/16 with 224x224 input, use 14."
        ),
    )

    parser.add_argument(
        "--non-strict",
        action="store_true",
        help=(
            "Allow missing or unexpected checkpoint keys. "
            "Use only when necessary."
        ),
    )

    return parser.parse_args()


def main() -> None:
    """
    Run XM-ViT Grad-CAM generation.
    """

    args = parse_arguments()

    if not 0.0 <= args.alpha <= 1.0:
        raise ValueError(
            "--alpha must be between 0 and 1."
        )

    config = load_config()

    if "model" not in config:
        raise KeyError(
            "Configuration does not contain a 'model' section."
        )

    if "data" not in config:
        raise KeyError(
            "Configuration does not contain a 'data' section."
        )

    device_name = config.get(
        "device",
        "auto",
    )

    device = resolve_device(
        device_name
    )

    print(
        f"Device: {device}"
    )

    model = build_model(
        model_config=config["model"]
    )

    model = model.to(
        device
    )

    load_checkpoint(
        model=model,
        checkpoint_path=args.checkpoint,
        device=device,
        strict=not args.non_strict,
    )

    model.eval()

    image_size = int(
        config["data"].get(
            "image_size",
            224,
        )
    )

    transform = get_eval_transforms(
        image_size
    )

    image_rgb, input_tensor = load_image(
        image_path=args.image,
        image_size=image_size,
        transform=transform,
        device=device,
    )

    target_layer_name, target_layer = find_target_layer(
        model
    )

    with ViTGradCAM(
        model=model,
        target_layer=target_layer,
        patch_grid=args.patch_grid,
    ) as grad_cam:

        heatmap, class_index, confidence = grad_cam.generate(
            input_tensor=input_tensor,
            task=args.task,
            class_index=args.class_index,
        )

    overlay = overlay_heatmap(
        image_rgb=image_rgb,
        heatmap=heatmap,
        alpha=args.alpha,
    )

    output_path = Path(
        args.output
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    saved = cv2.imwrite(
        str(output_path),
        overlay,
    )

    if not saved:
        raise IOError(
            f"Could not save Grad-CAM image to: {output_path}"
        )

    if args.heatmap_output is not None:
        heatmap_output_path = Path(
            args.heatmap_output
        )

        heatmap_output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        colored_heatmap = cv2.applyColorMap(
            np.uint8(
                np.clip(
                    heatmap,
                    0.0,
                    1.0,
                ) * 255.0
            ),
            cv2.COLORMAP_JET,
        )

        saved = cv2.imwrite(
            str(heatmap_output_path),
            colored_heatmap,
        )

        if not saved:
            raise IOError(
                f"Could not save heatmap to: {heatmap_output_path}"
            )

    if args.panel_output is not None:
        panel_output_path = Path(
            args.panel_output
        )

        panel_output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        panel = create_three_panel_visualization(
            image_rgb=image_rgb,
            heatmap=heatmap,
            overlay_bgr=overlay,
        )

        saved = cv2.imwrite(
            str(panel_output_path),
            panel,
        )

        if not saved:
            raise IOError(
                f"Could not save panel to: {panel_output_path}"
            )

    print()
    print("=" * 60)
    print("XM-ViT GRAD-CAM RESULT")
    print("=" * 60)
    print(
        f"Task             : {args.task}"
    )
    print(
        f"Class index      : {class_index}"
    )
    print(
        f"Confidence       : {confidence:.4f} "
        f"({confidence * 100:.2f}%)"
    )
    print(
        f"Target layer     : {target_layer_name}"
    )
    print(
        f"Overlay saved    : {output_path}"
    )

    if args.heatmap_output is not None:
        print(
            f"Heatmap saved    : {args.heatmap_output}"
        )

    if args.panel_output is not None:
        print(
            f"Panel saved      : {args.panel_output}"
        )

    print("=" * 60)


if __name__ == "__main__":
    main()
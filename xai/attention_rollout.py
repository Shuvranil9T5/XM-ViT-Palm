"""
Attention Rollout for XM-ViT.

Attention rollout combines self-attention matrices from multiple
transformer layers to estimate how image patches influence the CLS token.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.augmentations import get_eval_transforms
from models.xmvit import XMViT
from train import resolve_device
from utils.config import load_config


class AttentionRollout:
    """
    Collect and combine transformer attention matrices.

    For timm models, fused attention is disabled because attention-dropout
    hooks otherwise may not receive the attention probability matrix.
    """

    def __init__(
        self,
        model: nn.Module,
        head_fusion: str = "mean",
        discard_ratio: float = 0.0,
    ) -> None:
        if head_fusion not in {
            "mean",
            "max",
            "min",
        }:
            raise ValueError(
                "head_fusion must be mean, max or min."
            )

        if not 0.0 <= discard_ratio < 1.0:
            raise ValueError(
                "discard_ratio must be in [0, 1)."
            )

        self.model = model
        self.head_fusion = head_fusion
        self.discard_ratio = discard_ratio

        self.attention_maps: List[
            torch.Tensor
        ] = []

        self.hooks: List[Any] = []

        self._disable_fused_attention()
        self._register_hooks()

    def _disable_fused_attention(
        self,
    ) -> None:
        """
        Disable timm fused scaled-dot-product attention where available.
        """

        for module in self.model.modules():
            if hasattr(
                module,
                "fused_attn",
            ):
                module.fused_attn = False

    def _register_hooks(
        self,
    ) -> None:
        """
        Hook attention dropout layers.

        In standard timm ViT attention:
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
        """

        for name, module in self.model.named_modules():
            if name.endswith(
                "attn.attn_drop"
            ):
                handle = module.register_forward_hook(
                    self._capture_attention
                )

                self.hooks.append(
                    handle
                )

                print(
                    f"Registered attention hook: {name}"
                )

        if not self.hooks:
            raise RuntimeError(
                "No attention-dropout layers were found. "
                "The model may use a different transformer implementation."
            )

    def _capture_attention(
        self,
        module: nn.Module,
        inputs: Tuple[Any, ...],
        output: Any,
    ) -> None:
        if isinstance(output, torch.Tensor):
            self.attention_maps.append(
                output.detach()
            )

    def _fuse_heads(
        self,
        attention: torch.Tensor,
    ) -> torch.Tensor:
        """
        Input:
            [batch, heads, tokens, tokens]

        Output:
            [batch, tokens, tokens]
        """

        if self.head_fusion == "mean":
            return attention.mean(
                dim=1
            )

        if self.head_fusion == "max":
            return attention.max(
                dim=1
            ).values

        return attention.min(
            dim=1
        ).values

    def _discard_low_attention(
        self,
        attention: torch.Tensor,
    ) -> torch.Tensor:
        """Remove a fraction of the lowest attention values."""

        if self.discard_ratio <= 0:
            return attention

        batch_size = attention.shape[0]

        flattened = attention.reshape(
            batch_size,
            -1,
        )

        number_to_discard = int(
            flattened.shape[1]
            * self.discard_ratio
        )

        if number_to_discard <= 0:
            return attention

        _, indices = flattened.topk(
            number_to_discard,
            dim=1,
            largest=False,
        )

        flattened = flattened.clone()

        flattened.scatter_(
            dim=1,
            index=indices,
            value=0.0,
        )

        return flattened.reshape_as(
            attention
        )

    def generate(
        self,
        input_tensor: torch.Tensor,
    ) -> np.ndarray:
        """Generate normalized attention rollout mask."""

        self.model.eval()
        self.attention_maps.clear()

        with torch.inference_mode():
            _ = self.model(
                input_tensor
            )

        if not self.attention_maps:
            raise RuntimeError(
                "No attention maps were captured."
            )

        result: Optional[
            torch.Tensor
        ] = None

        for attention in self.attention_maps:
            if attention.ndim != 4:
                continue

            fused_attention = self._fuse_heads(
                attention
            )

            fused_attention = self._discard_low_attention(
                fused_attention
            )

            number_of_tokens = (
                fused_attention.shape[-1]
            )

            identity = torch.eye(
                number_of_tokens,
                device=fused_attention.device,
                dtype=fused_attention.dtype,
            ).unsqueeze(0)

            augmented_attention = (
                fused_attention + identity
            )

            augmented_attention = (
                augmented_attention
                / augmented_attention.sum(
                    dim=-1,
                    keepdim=True,
                ).clamp_min(1e-8)
            )

            if result is None:
                result = augmented_attention
            else:
                result = torch.bmm(
                    augmented_attention,
                    result,
                )

        if result is None:
            raise RuntimeError(
                "Captured attention tensors had unsupported shapes."
            )

        # CLS token attention to all patch tokens.
        cls_attention = result[
            0,
            0,
            1:,
        ]

        number_of_patches = (
            cls_attention.shape[0]
        )

        grid_size = int(
            math.sqrt(number_of_patches)
        )

        if (
            grid_size * grid_size
            != number_of_patches
        ):
            raise ValueError(
                f"Patch count {number_of_patches} does not form "
                "a square grid."
            )

        mask = cls_attention.reshape(
            1,
            1,
            grid_size,
            grid_size,
        )

        mask = F.interpolate(
            mask,
            size=input_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        mask = mask[0, 0]

        mask = (
            mask - mask.min()
        ) / (
            mask.max() - mask.min() + 1e-8
        )

        return mask.cpu().numpy()

    def close(
        self,
    ) -> None:
        for hook in self.hooks:
            hook.remove()

        self.hooks.clear()


def load_image(
    image_path: str,
    image_size: int,
    transform: Any,
    device: torch.device,
) -> tuple[np.ndarray, torch.Tensor]:
    image_bgr = cv2.imread(
        image_path
    )

    if image_bgr is None:
        raise FileNotFoundError(
            f"Could not read image: {image_path}"
        )

    image_rgb = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB,
    )

    resized_rgb = cv2.resize(
        image_rgb,
        (image_size, image_size),
    )

    transformed = transform(
        image=resized_rgb
    )

    image_tensor = transformed["image"]

    if not isinstance(
        image_tensor,
        torch.Tensor,
    ):
        image_tensor = torch.from_numpy(
            image_tensor
        ).permute(
            2,
            0,
            1,
        ).float()

    return (
        resized_rgb,
        image_tensor.unsqueeze(0).to(device),
    )


def overlay_attention(
    image_rgb: np.ndarray,
    attention_mask: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Overlay attention mask on the source image."""

    height, width = image_rgb.shape[:2]

    resized_mask = cv2.resize(
        attention_mask,
        (width, height),
    )

    heatmap = cv2.applyColorMap(
        np.uint8(
            resized_mask * 255
        ),
        cv2.COLORMAP_JET,
    )

    image_bgr = cv2.cvtColor(
        image_rgb,
        cv2.COLOR_RGB2BGR,
    )

    return cv2.addWeighted(
        image_bgr,
        1.0 - alpha,
        heatmap,
        alpha,
        0,
    )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        required=True,
    )

    parser.add_argument(
        "--checkpoint",
        default="outputs/checkpoints/best.pt",
    )

    parser.add_argument(
        "--output",
        default="outputs/xai/attention_rollout.jpg",
    )

    parser.add_argument(
        "--head-fusion",
        choices=[
            "mean",
            "max",
            "min",
        ],
        default="mean",
    )

    parser.add_argument(
        "--discard-ratio",
        type=float,
        default=0.0,
    )

    args = parser.parse_args()

    config = load_config()

    device = resolve_device(
        config["device"]
    )

    model = XMViT(
        **config["model"]
    ).to(device)

    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
    )

    model.load_state_dict(
        checkpoint["model"]
    )

    model.eval()

    image_size = config["data"]["image_size"]

    transform = get_eval_transforms(
        image_size
    )

    image_rgb, input_tensor = load_image(
        args.image,
        image_size,
        transform,
        device,
    )

    rollout = AttentionRollout(
        model=model,
        head_fusion=args.head_fusion,
        discard_ratio=args.discard_ratio,
    )

    try:
        mask = rollout.generate(
            input_tensor
        )
    finally:
        rollout.close()

    overlay = overlay_attention(
        image_rgb,
        mask,
    )

    output_path = Path(
        args.output
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    cv2.imwrite(
        str(output_path),
        overlay,
    )

    print(
        f"Saved attention rollout: {output_path}"
    )


if __name__ == "__main__":
    main()
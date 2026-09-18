from __future__ import annotations
import torch
import torch.nn as nn
import timm

class TaskHead(nn.Module):
    def __init__(self, dim: int, output_dim: int, dropout: float):
        super().__init__()
        hidden = max(128, dim // 2)
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, output_dim),
        )

    def forward(self, x):
        return self.net(x)

class XMViT(nn.Module):
    def __init__(
        self,
        backbone: str = "vit_base_patch16_224",
        pretrained: bool = True,
        gender_classes: int = 2,
        age_group_classes: int = 3,
        ethnicity_classes: int = 4,
        dropout: float = 0.25,
        age_regression: bool = True,
    ):
        super().__init__()
        self.backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=0,
            global_pool="token",
        )
        # Required for attention extraction in recent timm releases.
        for block in getattr(self.backbone, "blocks", []):
            if hasattr(block.attn, "fused_attn"):
                block.attn.fused_attn = False

        dim = self.backbone.num_features
        self.gender_head = TaskHead(dim, gender_classes, dropout)
        self.age_group_head = TaskHead(dim, age_group_classes, dropout)
        self.ethnicity_head = TaskHead(dim, ethnicity_classes, dropout)
        self.age_head = TaskHead(dim, 1, dropout) if age_regression else None

    def forward_features(self, x):
        return self.backbone(x)

    def forward(self, x):
        features = self.forward_features(x)
        output = {
            "features": features,
            "gender": self.gender_head(features),
            "age_group": self.age_group_head(features),
            "ethnicity": self.ethnicity_head(features),
        }
        if self.age_head is not None:
            output["age"] = self.age_head(features).squeeze(1)
        return output

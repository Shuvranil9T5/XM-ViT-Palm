from __future__ import annotations
import argparse
import json
import cv2
import torch
import torch.nn.functional as F
from datasets.preprocessing import PalmPreprocessor
from datasets.augmentations import get_eval_transforms
from models.xmvit import XMViT
from utils.config import load_config
from train import resolve_device

def load_model(checkpoint, cfg, device):
    model = XMViT(**cfg["model"]).to(device)
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state["model"])
    model.eval()
    return model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", default="outputs/checkpoints/best.pt")
    parser.add_argument("--save-roi", default="outputs/predictions/roi.jpg")
    args = parser.parse_args()

    cfg = load_config()
    device = resolve_device(cfg["device"])
    size = cfg["data"]["image_size"]
    pre = PalmPreprocessor(size)
    result = pre.process(args.image)
    tensor = get_eval_transforms(size)(image=result.roi)["image"].unsqueeze(0).to(device)
    model = load_model(args.checkpoint, cfg, device)

    with torch.no_grad():
        out = model(tensor)

    answer = {
        "gender_class": int(out["gender"].argmax(1).item()),
        "gender_confidence": float(F.softmax(out["gender"], 1).max().item()),
        "age_group_class": int(out["age_group"].argmax(1).item()),
        "age_group_confidence": float(F.softmax(out["age_group"], 1).max().item()),
        "ethnicity_class": int(out["ethnicity"].argmax(1).item()),
        "ethnicity_confidence": float(F.softmax(out["ethnicity"], 1).max().item()),
        "image_quality": result.quality_score,
    }
    if "age" in out:
        answer["predicted_age"] = float(out["age"].item())

    cv2.imwrite(args.save_roi, cv2.cvtColor(result.roi, cv2.COLOR_RGB2BGR))
    print(json.dumps(answer, indent=2))

if __name__ == "__main__":
    main()

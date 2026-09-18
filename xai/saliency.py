from __future__ import annotations
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
from datasets.preprocessing import PalmPreprocessor
from datasets.augmentations import get_eval_transforms
from inference.predict import load_model
from utils.config import load_config
from train import resolve_device

def saliency_map(model, tensor, task: str):
    tensor = tensor.clone().detach().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    output = model(tensor)[task]
    score = output.max(dim=1).values.sum()
    score.backward()
    saliency = tensor.grad.detach().abs().max(dim=1).values[0]
    saliency = saliency.cpu().numpy()
    saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)
    return saliency

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", default="outputs/checkpoints/best.pt")
    parser.add_argument("--task", choices=["gender", "age_group", "ethnicity"], default="gender")
    parser.add_argument("--output", default="outputs/figures/saliency.jpg")
    args = parser.parse_args()

    cfg = load_config()
    device = resolve_device(cfg["device"])
    size = cfg["data"]["image_size"]
    pre = PalmPreprocessor(size)
    result = pre.process(args.image)
    tensor = get_eval_transforms(size)(image=result.roi)["image"].unsqueeze(0).to(device)
    model = load_model(args.checkpoint, cfg, device)

    saliency = saliency_map(model, tensor, args.task)
    heat = cv2.applyColorMap(np.uint8(255 * saliency), cv2.COLORMAP_JET)
    base = cv2.cvtColor(result.roi, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(base, 0.55, heat, 0.45, 0)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.output, overlay)
    print(f"Saved {args.output}")

if __name__ == "__main__":
    main()

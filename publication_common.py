"""Shared helpers for the supplied XM-ViT project (run from project root)."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

TASKS = ("gender", "age_group", "ethnicity")
TITLES = {"gender": "Gender", "age_group": "Age group", "ethnicity": "Ethnicity"}
EXPECTED_REFERENCE = "outputs/test_metrics_verified.json"

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

def plotting_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.linewidth": 0.65, "figure.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.facecolor": "white",
    })
    return plt

def save_figure(fig, outdir, name):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "png", "tiff"]:
        args = {"dpi": 600, "bbox_inches": "tight", "pad_inches": 0.08}
        if ext == "tiff":
            args["pil_kwargs"] = {"compression": "tiff_lzw"}
        filename = outdir / f"{name}.{ext}"
        fig.savefig(filename, **args)
        print(f"Saved: {filename}")

def display_label(name):
    return str(name).replace("_", " ").title().replace("–", "-")

def label_names(cfg, task):
    mapping = cfg["labels"][task]
    names = [str(name) for name, _ in sorted(mapping.items(), key=lambda x: int(x[1]))]
    if sorted(int(v) for v in mapping.values()) != list(range(len(names))):
        raise ValueError(f"Non-contiguous class label mapping for {task}")
    return names

def load_project(args):
    # Import lazily so the verified-ethnicity-only plot works without PyTorch.
    import torch
    from utils.config import load_config
    from train import resolve_device
    from evaluate import create_test_loader, load_checkpoint
    from models.xmvit import XMViT
    from datasets.palm_dataset import PalmDataset

    cfg = load_config(args.config)
    if args.image_root:
        cfg["data"]["image_root"] = args.image_root
    if args.test_csv:
        cfg["data"]["test_csv"] = args.test_csv
    if getattr(args, "batch_size", None):
        cfg["data"]["batch_size"] = args.batch_size
    cfg["data"]["num_workers"] = 0
    device = resolve_device(args.device)
    maps = {"gender": PalmDataset.GENDER_MAP,
            "age_group": PalmDataset.AGE_GROUP_MAP,
            "ethnicity": PalmDataset.ETHNICITY_MAP}
    for task in TASKS:
        if cfg["labels"][task] != maps[task]:
            raise ValueError(f"Config and PalmDataset class mappings disagree for {task}.")
        if int(cfg["model"][f"{task}_classes"]) != len(maps[task]):
            raise ValueError(f"Wrong number of model classes for {task}.")
    loader = create_test_loader(cfg)
    # Avoid downloading pretrained ImageNet weights: the complete trained
    # state is strictly restored from the user's own trusted checkpoint.
    model = XMViT(**{**cfg["model"], "pretrained": False})
    checkpoint = load_checkpoint(model, args.checkpoint, torch.device("cpu"), strict=True)
    model = model.to(device).eval()
    print(f"Device: {device}; Test images: {len(loader.dataset)}")
    print(f"Checkpoint: {args.checkpoint}; Epoch: {checkpoint.get('epoch', 'not recorded')}")
    provenance = {
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "test_csv_sha256": sha256_file(cfg["data"]["test_csv"]),
        "config_sha256": sha256_file(args.config),
        "image_root": str(Path(cfg["data"]["image_root"]).resolve()),
        "test_csv": str(Path(cfg["data"]["test_csv"]).resolve()),
        "checkpoint_epoch": int(checkpoint["epoch"]) if "epoch" in checkpoint else None,
        "device": str(device),
        "evaluation_protocol": "evaluate.py:create_test_loader (direct image load, evaluation transforms)",
        "class_names": {task: label_names(cfg, task) for task in TASKS},
    }
    return cfg, loader, model, device, provenance

def add_project_args(parser, default_device):
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--checkpoint", default="outputs/checkpoints/best.pt")
    parser.add_argument("--test-csv", default=None)
    parser.add_argument("--image-root", default=None,
                        help="Override config only if this was your original evaluation image root.")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default=default_device)
    parser.add_argument("--outdir", default="outputs/publication_figures")
    parser.add_argument("--reference", default=EXPECTED_REFERENCE)

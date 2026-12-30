"""Figure 7: reproducible task-specific Grad-CAM on distinct held-out subjects."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from publication_common import (
    TASKS, TITLES, add_project_args, load_project, read_json, write_json,
    plotting_setup, save_figure, display_label,
)

def select_samples(dataset, n, seed):
    """Select test subjects uniformly, then one image per subject, before inspecting predictions."""
    groups = {}
    for idx, subject in enumerate(dataset.df["subject_id"].astype(str)):
        groups.setdefault(subject, []).append(idx)
    keys = sorted(groups)
    if not 1 <= n <= len(keys):
        raise ValueError(f"Choose 1 to {len(keys)} samples.")
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(keys), n, replace=False)
    return [int(rng.choice(groups[keys[int(i)]])) for i in selected]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_project_args(parser, "cpu")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    outdir = Path(args.outdir)
    report_path = outdir / "verified_figure6_evaluation.json"
    if not report_path.exists():
        raise SystemExit("First run generate_confusion_matrices.py successfully to verify the checkpoint and test partition.")
    report = read_json(report_path)
    if not report.get("matches_verified_reference"):
        raise SystemExit("Figure 6 evaluation was not verified.")

    import torch
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    from datasets.augmentations import IMAGENET_MEAN, IMAGENET_STD
    from xai.gradcam import ViTGradCAM, find_target_layer
    cfg, loader, model, device, provenance = load_project(args)
    earlier = report["provenance"]
    for key in ("checkpoint_sha256", "test_csv_sha256", "config_sha256",
                "image_root", "class_names"):
        if earlier[key] != provenance[key]:
            raise SystemExit(f"Figure 7 provenance mismatch: {key}. Use the exact Figure 6 inputs.")
    dataset = loader.dataset
    indices = select_samples(dataset, args.samples, args.seed)
    layer_name, layer = find_target_layer(model)
    # Backpropagate to the input and chosen internal layer, not model parameters.
    # This conserves memory on the MacBook; model weights are never changed.
    model.requires_grad_(False)
    plt = plotting_setup()
    fig, axes = plt.subplots(len(indices), 4, figsize=(7.2, 1.84*len(indices)+.6),
                             squeeze=False, layout="constrained")
    cmap = plt.get_cmap("inferno")
    names = provenance["class_names"]
    metadata = []
    mean = np.asarray(IMAGENET_MEAN)[None, None, :]
    std = np.asarray(IMAGENET_STD)[None, None, :]

    with ViTGradCAM(model, layer, patch_grid=14) as gradcam:
        for row, idx in enumerate(indices):
            item = dataset[idx]
            image = item["image"].detach().cpu().permute(1, 2, 0).numpy()
            rgb = np.clip(image * std + mean, 0, 1)
            axes[row, 0].imshow(rgb)
            axes[row, 0].set_ylabel(f"Sample {row+1}", fontsize=9, fontweight="bold")
            for ax in axes[row]:
                ax.set_xticks([]); ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
            info = {"sample": row+1, "test_row_index": idx,
                    "subject_id": item["subject_id"], "image_name": item["image_name"], "tasks": {}}
            for col, task in enumerate(TASKS, 1):
                inp = item["image"].unsqueeze(0).to(device=device, dtype=torch.float32).detach().requires_grad_(True)
                with torch.enable_grad():
                    heatmap, pred_idx, confidence = gradcam.generate(inp, task=task)
                if not np.isfinite(heatmap).all():
                    raise RuntimeError(f"Nonfinite CAM for sample {row+1}, task {task}.")
                heatmap = np.clip(heatmap, 0, 1)
                degenerate = float(np.ptp(heatmap)) < 1e-8
                pred_name = names[task][pred_idx]
                true_idx = int(item[task].item())
                true_name = names[task][true_idx] if 0 <= true_idx < len(names[task]) else "unavailable"
                ax = axes[row, col]
                ax.imshow(rgb)
                # Variable alpha keeps the original palm visible; zero CAM
                # leaves the input unchanged, with no fabricated hot region.
                ax.imshow(heatmap, cmap=cmap, vmin=0, vmax=1, alpha=0.60*heatmap, interpolation="bilinear")
                label = f"True: {display_label(true_name)}\nPred: {display_label(pred_name)}"
                if degenerate:
                    label += "\nNo varying CAM"
                ax.set_xlabel(label, fontsize=7.2, labelpad=3)
                info["tasks"][task] = {"true_class": true_name, "predicted_class": pred_name,
                                       "softmax_score": float(confidence), "constant_cam": degenerate}
                print(f"Sample {row+1}/{len(indices)} | {task} | predicted {pred_name}")
                # Release graph references between tasks.
                gradcam.activations = None
                gradcam.gradients = None
                del inp, heatmap
            metadata.append(info)
    headings = ["(a) Model input", "(b) Gender", "(c) Age group", "(d) Ethnicity"]
    for ax, title in zip(axes[0], headings):
        ax.set_title(title, fontsize=9, fontweight="bold", pad=7)
    sm = ScalarMappable(norm=Normalize(0,1), cmap=cmap)
    cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), orientation="horizontal",
                         fraction=.035, pad=.04, shrink=.47, ticks=[0,.5,1])
    cbar.set_label("Normalized positive Grad-CAM activation (per image and task)")
    save_figure(fig, outdir, "xmvit_gradcam_analysis")
    plt.close(fig)
    write_json(outdir / "figure7_provenance_PRIVATE.json", {
        "seed": args.seed, "selection": "Uniform distinct test subjects; one image each; sampled before predictions.",
        "target_layer": layer_name, "target": "Predicted-class logit",
        "normalization": "ReLU, bilinear interpolation, per-map min-max normalization.",
        "overlay_opacity": "0.60 times normalized activation",
        "provenance": provenance, "samples": metadata,
    })
    print("Figure 7 saved. Keep figure7_provenance_PRIVATE.json local; it contains subject IDs and filenames.")
    print("Review image reuse permissions before submitting any palm images to the journal.")

if __name__ == "__main__":
    main()

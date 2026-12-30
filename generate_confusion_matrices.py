"""Figure 6: regenerate actual confusion matrices and verify against saved evidence."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from publication_common import (
    TASKS, TITLES, add_project_args, load_project, read_json, write_json,
    plotting_setup, save_figure, display_label,
)

def draw_matrices(matrices, names, outdir, basename, tasks=TASKS):
    plt = plotting_setup()
    from matplotlib.colors import Normalize
    # Use one common row-normalized colour scale for comparison between tasks.
    single = len(tasks) == 1
    if single:
        fig, ax = plt.subplots(figsize=(4.8, 4.4), layout="constrained")
        axes = [ax]
    else:
        # Two-row layout retains legibility when fitted to a journal page.
        fig = plt.figure(figsize=(7.2, 7.5), layout="constrained")
        gs = fig.add_gridspec(2, 4)
        axes = [fig.add_subplot(gs[0, :2]), fig.add_subplot(gs[0, 2:]),
                fig.add_subplot(gs[1, 1:3])]
    norm = Normalize(vmin=0, vmax=100)
    for panel, (ax, task) in enumerate(zip(axes, tasks)):
        counts = np.asarray(matrices[task], dtype=int)
        n = counts.sum(axis=1, keepdims=True)
        rates = np.divide(100.0 * counts, n, out=np.zeros_like(counts, dtype=float), where=n != 0)
        masked = np.ma.masked_where(np.broadcast_to(n == 0, counts.shape), rates)
        cmap = plt.get_cmap("Blues").copy()
        cmap.set_bad("#eeeeee")
        im = ax.imshow(masked, cmap=cmap, norm=norm, interpolation="none", aspect="equal")
        for i in range(len(counts)):
            for j in range(len(counts)):
                label = "–" if n[i, 0] == 0 else f"{counts[i,j]:d}"
                ax.text(j, i, label, ha="center", va="center",
                        fontsize=8.2 if len(counts) > 2 else 11,
                        color="white" if rates[i,j] >= 60 else "#182533")
        labels = [display_label(x) for x in names[task]]
        labels = ["Middle\nEastern" if x == "Middle Eastern" else x for x in labels]
        ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Actual class")
        prefix = "" if single else f"({chr(97+panel)}) "
        ax.set_title(f"{prefix}{TITLES[task]} (n = {counts.sum():,})", loc="left", fontweight="bold", pad=8)
        ax.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.7)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.tick_params(which="major", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    cbar = fig.colorbar(im, ax=list(axes), shrink=.77 if single else .55,
                        pad=.025, ticks=[0,25,50,75,100],
                        orientation="vertical" if single else "horizontal")
    cbar.set_label("Percentage within actual class (%)")
    save_figure(fig, outdir, basename)
    plt.close(fig)

def reference_ethnicity(ref):
    d = ref["ethnicity_diagnostics"]
    if not d["available"]:
        raise ValueError("Verified ethnicity matrix is unavailable.")
    matrix = np.asarray(d["confusion_matrix"], dtype=int)
    names = d["class_names"]
    if matrix.shape != (len(names), len(names)) or matrix.sum() != ref["valid_label_counts"]["ethnicity"]:
        raise ValueError("Saved ethnicity matrix does not match verified test count.")
    if not np.isclose(np.trace(matrix) / matrix.sum(), ref["ethnicity_accuracy"], atol=1e-10):
        raise ValueError("Saved ethnicity matrix does not match verified accuracy.")
    return matrix, names

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_project_args(parser, "auto")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--ethnicity-only", action="store_true",
                        help="Plot the existing verified ethnicity matrix; no model or test images required.")
    args = parser.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    ref = read_json(args.reference)
    ref_matrix, ref_names = reference_ethnicity(ref)
    if args.ethnicity_only:
        draw_matrices({"ethnicity": ref_matrix}, {"ethnicity": ref_names},
                      outdir, "xmvit_verified_ethnicity_matrix", tasks=("ethnicity",))
        return

    import torch
    from sklearn.metrics import confusion_matrix
    from evaluate import extract_images_and_targets, normalize_model_outputs, calculate_metrics
    cfg, loader, model, device, provenance = load_project(args)
    actual = {k: [] for k in (*TASKS, "age")}
    predicted = {k: [] for k in (*TASKS, "age")}
    with torch.inference_mode():
        for i, batch in enumerate(loader, 1):
            images, targets = extract_images_and_targets(batch)
            outputs = normalize_model_outputs(model(images.to(device=device, dtype=torch.float32)))
            for task in (*TASKS, "age"):
                if task not in targets or task not in outputs:
                    raise RuntimeError(f"Missing task {task} in the original evaluation batch.")
                prediction = outputs[task] if task == "age" else outputs[task].argmax(dim=1)
                actual[task].extend(targets[task].detach().cpu().reshape(-1).tolist())
                predicted[task].extend(prediction.detach().cpu().reshape(-1).tolist())
            print(f"\rEvaluating batch {i}/{len(loader)}", end="", flush=True)
    print()
    metrics, valid_counts = calculate_metrics(actual, predicted)
    names = provenance["class_names"]
    matrices = {}
    for task in TASKS:
        y = np.asarray(actual[task], dtype=int)
        p = np.asarray(predicted[task], dtype=int)
        keep = y >= 0  # Exactly the valid-label convention used by evaluate.py.
        k = len(names[task])
        if not np.any(keep) or np.any(y[keep] >= k) or np.any((p[keep] < 0) | (p[keep] >= k)):
            raise RuntimeError(f"Invalid class indices for {task}.")
        matrices[task] = confusion_matrix(y[keep], p[keep], labels=range(k)).tolist()
    mismatches = []
    for key, expected in ref["valid_label_counts"].items():
        if valid_counts.get(key) != expected:
            mismatches.append(f"{key} count: {valid_counts.get(key)} vs {expected}")
    for key, value in metrics.items():
        expected = ref.get(key)
        if expected is None:
            mismatches.append(f"Missing reference metric: {key}")
            continue
        factor = 1 if key == "age_mae" else 100
        print(f"{key}: {factor*value:.2f} (verified reference: {factor*expected:.2f})")
        if f"{factor*value:.2f}" != f"{factor*expected:.2f}":
            mismatches.append(f"{key}: current {value} vs reference {expected}")
    if set(metrics) != {f"{t}_{m}" for t in TASKS for m in ("accuracy","macro_f1")} | {"age_mae"}:
        mismatches.append("Missing or unexpected task metrics.")
    if names["ethnicity"] != ref_names or not np.array_equal(matrices["ethnicity"], ref_matrix):
        mismatches.append("Ethnicity matrix differs from the verified reference.")
    report = {"matches_verified_reference": not mismatches, "mismatches": mismatches,
              "metrics": metrics, "valid_label_counts": valid_counts, "confusion_matrices": matrices,
              "provenance": provenance}
    if mismatches:
        write_json(outdir / "evaluation_mismatch.json", report)
        raise SystemExit("Recomputed outputs do not match the manuscript reference. "
                         "No new publication figures exported. Check evaluation_mismatch.json:\n"
                         + "\n".join(mismatches))
    draw_matrices(matrices, names, outdir, "xmvit_confusion_matrices")
    write_json(outdir / "verified_figure6_evaluation.json", report)
    print("Figure 6 generated from real predictions; all published metrics and saved ethnicity matrix match.")

if __name__ == "__main__":
    main()

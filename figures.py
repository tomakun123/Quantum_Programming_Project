import json
import os

import matplotlib
matplotlib.use("Agg")  # save to files, no window
import matplotlib.pyplot as plt
import numpy as np

from QSVM import feature_map, exact_kernel, draw_smallest_circuit
from preprocessing import load_split, sample_training_subset, preprocess

'''
 Purpose of this file (PHASE 4):
    One function, make_figures(), that saves every figure for the slides and report into figures/.
    It only reads the saved results (results/*.json) and uses the exact kernel for the heatmaps,
    so it takes a few seconds and never reruns the experiments.
'''

# same colors for the same model in every figure
colors = {"qsvm_shots": "#257de0", "qsvm_exact": "#f47230", "rbf": "#00b894"}
names = {"qsvm_shots": "QSVM (1024 shots)", "qsvm_exact": "QSVM (exact kernel)", "rbf": "RBF SVM"}
markers = {"qsvm_shots": "o", "qsvm_exact": "s", "rbf": "^"}


def make_figures(out="figures"):
    os.makedirs(out, exist_ok=True)
    sweep = json.load(open("results/sweep.json"))
    shots = json.load(open("results/shots.json"))
    noise = json.load(open("results/noise.json"))

    # 1. Accuracy vs training size: mean ± std over the 10 training subsets, one panel per qubit count
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, n in zip(axes, (2, 4)):
        sizes = [int(key.split("q_")[1]) for key in sweep if key.startswith(f"{n}q_")]
        for model in colors:
            acc = [np.array([run[model] for run in sweep[f"{n}q_{m}"]]) for m in sizes]
            ax.errorbar(sizes, [a.mean() for a in acc], yerr=[a.std(ddof=1) for a in acc],
                        color=colors[model], marker=markers[model], capsize=3, lw=2, label=names[model])
        ax.axhline(0.632, color="gray", ls="--", lw=1, label="Majority class (63.2%)")
        ax.set(title=f"{n} qubits", xlabel="Training samples", xscale="log", xticks=sizes, xticklabels=sizes)
        ax.minorticks_off()
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Test accuracy")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))  # leave room for the legend below the panels
    fig.savefig(f"{out}/accuracy_vs_training_size.png", dpi=200)

    # 2. Kernel heatmaps: 4 qubits, 50 training samples, Phase 3 scaling (s = 1) vs tuned scaling (s = 0.05)
    #    patients sorted by class so the block structure (or lack of it) is visible
    X_pool, X_test_raw, y_pool, _ = load_split()
    X_raw, y = sample_training_subset(X_pool, y_pool, 50, 0)
    order = np.argsort(y)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, s in zip(axes, (1.0, 0.05)):
        X, _, _ = preprocess(X_raw, X_test_raw, 4, s)
        K = exact_kernel(feature_map(4), X[order])
        im = ax.imshow(K, cmap="Blues", vmin=0, vmax=1)
        ax.set(title=f"s = {s}: mean off-diagonal K = {K[~np.eye(50, dtype=bool)].mean():.2f}",
               xlabel="Patient (malignant first, then benign)", ylabel="Patient")
    fig.colorbar(im, ax=axes, label="K(x, x')")
    fig.savefig(f"{out}/kernel_heatmaps_4q.png", dpi=200, bbox_inches="tight")

    # 3. Circuit drawing (2 qubits), same function as Phase 3
    draw_smallest_circuit(f"{out}/kernel_circuit_2q.png")

    # 4. Shots and noise: test accuracy mean ± std over the training subsets
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    shot_counts = [int(k) for k in shots[0] if k != "exact"]
    acc = [np.array([run[str(k)] for run in shots]) for k in shot_counts]
    ax1.errorbar(shot_counts, [a.mean() for a in acc], yerr=[a.std(ddof=1) for a in acc],
                 color=colors["qsvm_shots"], marker="o", capsize=3, lw=2, label="QSVM with shots")
    ax1.axhline(np.mean([run["exact"] for run in shots]), color=colors["qsvm_exact"], ls="--", lw=2, label="QSVM exact kernel")
    ax1.set(title="Shots (2 qubits, 50 training samples)", xlabel="Shots per kernel entry", ylabel="Test accuracy",
            xscale="log", xticks=shot_counts, xticklabels=shot_counts)
    ax1.minorticks_off()
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    for case, color, marker in (("2q", "#f2a600", "D"), ("4q", "#ee7fac", "v")):  # new colors: these are qubit counts, not models
        levels = list(noise[case][0])
        acc = [np.array([run[p]["test_acc"] for run in noise[case]]) for p in levels]
        ax2.errorbar([float(p) for p in levels], [a.mean() for a in acc], yerr=[a.std(ddof=1) for a in acc],
                     color=color, marker=marker, capsize=3, lw=2, label=f"{case[0]} qubits")
    ax2.set(title="Noise (20 training samples, 1024 shots)", xlabel="Depolarizing error per CNOT", ylabel="Test accuracy")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{out}/shots_and_noise.png", dpi=200)

    plt.close("all")
    print(f"\nFigures saved to {out}/")

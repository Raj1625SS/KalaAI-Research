# ================================================================
# src/utils/plots.py — All Chart Generation
# ================================================================
# This file contains functions for generating all research plots:
#   1. Accuracy curve    — val accuracy over epochs
#   2. Loss curve        — train loss over epochs
#   3. Confusion matrix  — which classes are confused with each other
#   4. Comparison chart  — all models side by side
#
# Why separate plots into their own file?
#   - Training code stays clean (no matplotlib mixed in)
#   - Easy to call any plot from anywhere in the project
#   - Easy to modify chart styles without touching training logic
# ================================================================

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import ConfusionMatrixDisplay


def plot_accuracy_curve(
    val_accs:  list,
    model_name: str,
    save_dir:  str
) -> None:
    """
    Plots validation accuracy over training epochs.

    Args:
        val_accs:   list of validation accuracy values — one per epoch
                    e.g. [0.40, 0.60, 0.75, 0.85, 0.90, ...]
        model_name: name of the model — used in title and filename
        save_dir:   folder where the chart PNG is saved
    """
    os.makedirs(save_dir, exist_ok=True)

    epochs = range(1, len(val_accs) + 1)  # x-axis: 1, 2, 3, ... n

    fig, ax = plt.subplots(figsize=(8, 5))

    # Plot validation accuracy line
    ax.plot(epochs, val_accs, color="#7B3FA0", linewidth=2,
            marker="o", markersize=4, label="Val Accuracy")

    # Mark the best epoch with a red star
    best_epoch = val_accs.index(max(val_accs)) + 1  # +1 because epochs start at 1
    best_acc   = max(val_accs)
    ax.scatter(best_epoch, best_acc, color="red", s=100,
               zorder=5, label=f"Best: {best_acc*100:.2f}% (epoch {best_epoch})")

    # Formatting
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Validation Accuracy", fontsize=12)
    ax.set_title(f"{model_name} — Validation Accuracy Curve", fontsize=13)
    ax.legend()
    ax.grid(True, alpha=0.3)      # light grid lines for readability
    ax.set_ylim(0, 1.05)          # y-axis from 0 to 1 (0% to 100%)

    plt.tight_layout()
    save_path = os.path.join(save_dir, "accuracy_curve.png")
    plt.savefig(save_path, dpi=150)
    plt.close()  # close figure to free memory — important in loops
    print(f"  Saved accuracy curve → {save_path}")


def plot_loss_curve(
    train_losses: list,
    model_name:   str,
    save_dir:     str
) -> None:
    """
    Plots training loss over epochs.

    Args:
        train_losses: list of training loss values — one per epoch
                      Lower loss = model is learning better
        model_name:   name of the model
        save_dir:     folder where the chart PNG is saved
    """
    os.makedirs(save_dir, exist_ok=True)

    epochs = range(1, len(train_losses) + 1)

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(epochs, train_losses, color="#C8860A", linewidth=2,
            marker="o", markersize=4, label="Train Loss")

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.set_title(f"{model_name} — Training Loss Curve", fontsize=13)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(save_dir, "loss_curve.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved loss curve     → {save_path}")


def plot_confusion_matrix(
    cm:          np.ndarray,
    class_names: list,
    model_name:  str,
    save_dir:    str
) -> None:
    """
    Plots a confusion matrix heatmap.

    What is a confusion matrix?
      Rows = actual class, Columns = predicted class
      Diagonal = correct predictions (we want these high)
      Off-diagonal = mistakes (we want these low)

    Example for 4 classes:
              Mughal  Sanganeri  Kalamkari  Gamthi
    Mughal  [  21       0          2         1   ]
    Sanganeri[ 0       9          1         0   ]
    ...

    Args:
        cm:          numpy array of shape [num_classes, num_classes]
        class_names: list of class labels e.g. ['gamthi', 'kalamkari', ...]
        model_name:  name of the model
        save_dir:    folder where the chart PNG is saved
    """
    os.makedirs(save_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 6))

    # ConfusionMatrixDisplay from scikit-learn handles the heatmap rendering
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )
    disp.plot(
        ax=ax,
        cmap="Blues",          # blue color scheme — darker = more predictions
        colorbar=False,        # remove colorbar for cleaner look
        xticks_rotation=30     # rotate x labels so they don't overlap
    )

    ax.set_title(f"{model_name} — Confusion Matrix", fontsize=13)
    plt.tight_layout()

    save_path = os.path.join(save_dir, "confusion_matrix.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved confusion matrix → {save_path}")


def plot_comparison_chart(
    results:  list,
    save_dir: str
) -> None:
    """
    Plots a bar chart comparing test accuracy across all models.
    Purple bars = Transformers, Orange bars = CNNs

    Args:
        results:  list of result dictionaries — one per model
                  each dict must have: Model, Family, Test_Acc
        save_dir: folder where the chart PNG is saved
    """
    os.makedirs(save_dir, exist_ok=True)

    # Sort by test accuracy — best model on left
    results_sorted = sorted(results, key=lambda x: x["Test_Acc"], reverse=True)

    models   = [r["Model"]    for r in results_sorted]
    test_acc = [r["Test_Acc"] for r in results_sorted]

    # Color by model family
    colors = [
        "#7B3FA0" if r["Family"] == "Transformer" else "#C8860A"
        for r in results_sorted
    ]

    x = range(len(models))
    fig, ax = plt.subplots(figsize=(12, 6))

    bars = ax.bar(
        x, test_acc,
        color=colors,
        width=0.6
    )

    # X-axis labels
    ax.set_xticks(list(x))
    ax.set_xticklabels(models, rotation=30, ha="right", fontsize=10)
    ax.set_ylabel("Test Accuracy (%)", fontsize=12)
    ax.set_title(
        "KalaAI — Vision Transformers vs CNNs\n"
        "Indian Block Print Textile Classification",
        fontsize=13, fontweight="bold"
    )
    ax.set_ylim(0, 110)

    # Value labels on top of each bar
    for bar, val in zip(bars, test_acc):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.0,
            f"{val}%",
            ha="center", va="bottom",
            fontsize=9, fontweight="bold"
        )

    # Legend
    transformer_patch = mpatches.Patch(color="#7B3FA0", label="Transformer")
    cnn_patch         = mpatches.Patch(color="#C8860A", label="CNN")
    ax.legend(handles=[transformer_patch, cnn_patch], loc="lower right")

    plt.tight_layout()
    save_path = os.path.join(save_dir, "model_comparison.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"\nComparison chart saved → {save_path}")

# ================================================================
# src/engine/metrics.py — Classification Metrics
# ================================================================
# This file computes all evaluation metrics used in research papers:
#   - Accuracy          (most common metric)
#   - Precision         (how many predicted positives are correct)
#   - Recall            (how many actual positives were found)
#   - F1-Score          (harmonic mean of precision and recall)
#   - Confusion Matrix  (full breakdown of predictions vs actuals)
#   - Classification Report (precision/recall/F1 per class)
#
# Why not just use accuracy?
#   Accuracy can be misleading with imbalanced datasets.
#   Example: if 90% of images are class A, a model that always
#   predicts class A gets 90% accuracy but is useless.
#   F1-Score captures this — it would be low in that case.
# ================================================================

import json
import os
import numpy as np
from sklearn.metrics import (
    confusion_matrix,           # matrix of actual vs predicted
    classification_report,      # precision/recall/F1 per class
    precision_score,            # precision metric
    recall_score,               # recall metric
    f1_score,                   # F1 metric
)


def compute_metrics(
    all_preds:   list,
    all_labels:  list,
    class_names: list,
    model_name:  str,
    save_dir:    str,
    logger=None
) -> dict:
    """
    Computes all classification metrics and saves them to a JSON file.

    Args:
        all_preds:   list of predicted class indices (from evaluate.py)
        all_labels:  list of true class indices (from evaluate.py)
        class_names: list of class names e.g. ['gamthi', 'kalamkari', ...]
        model_name:  name of the model being evaluated
        save_dir:    folder where metrics JSON is saved
        logger:      custom logger (optional)

    Returns:
        metrics dict containing all computed values
        Also saves metrics to save_dir/metrics.json

    Metric definitions:
        Precision = TP / (TP + FP)
            "Of all images predicted as Mughal, what % were actually Mughal?"
            High precision = few false positives

        Recall = TP / (TP + FN)
            "Of all actual Mughal images, what % did we correctly find?"
            High recall = few false negatives

        F1-Score = 2 * (Precision * Recall) / (Precision + Recall)
            Harmonic mean — balances precision and recall
            Better metric than accuracy for imbalanced datasets

        Macro average: average F1 across all classes (equal weight)
        Weighted average: average F1 weighted by class size
    """

    os.makedirs(save_dir, exist_ok=True)

    # ── Confusion Matrix ─────────────────────────────────────────
    # Returns numpy array of shape [num_classes, num_classes]
    # cm[i][j] = number of images with true class i predicted as class j
    # Perfect model: all values on diagonal, zeros elsewhere
    cm = confusion_matrix(all_labels, all_preds)

    # ── Per-class metrics ────────────────────────────────────────
    # average='macro': treats all classes equally (good for our balanced dataset)
    # zero_division=0: returns 0 instead of error when a class has no predictions
    precision_macro = precision_score(all_labels, all_preds,
                                      average="macro", zero_division=0)
    recall_macro    = recall_score(all_labels, all_preds,
                                   average="macro", zero_division=0)
    f1_macro        = f1_score(all_labels, all_preds,
                               average="macro", zero_division=0)

    # Weighted average — useful when classes have different sizes
    f1_weighted     = f1_score(all_labels, all_preds,
                               average="weighted", zero_division=0)

    # ── Full classification report ───────────────────────────────
    # Returns string with precision/recall/F1 for EACH class
    # This is what you paste into your research paper table
    report = classification_report(
        all_labels, all_preds,
        target_names=class_names,
        zero_division=0
    )

    # ── Overall accuracy ─────────────────────────────────────────
    accuracy = sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)

    # ── Bundle all metrics into a dictionary ─────────────────────
    metrics = {
        "model_name"      : model_name,
        "accuracy"        : round(accuracy * 100, 2),
        "precision_macro" : round(precision_macro * 100, 2),
        "recall_macro"    : round(recall_macro * 100, 2),
        "f1_macro"        : round(f1_macro * 100, 2),
        "f1_weighted"     : round(f1_weighted * 100, 2),
        "confusion_matrix": cm.tolist(),  # convert numpy array to list for JSON
        "class_names"     : class_names,
        "classification_report": report,
    }

    # ── Save to JSON ─────────────────────────────────────────────
    # JSON format is human-readable and can be loaded programmatically
    json_path = os.path.join(save_dir, "metrics.json")
    with open(json_path, "w") as f:
        # Save everything except the full report string (save separately)
        json_safe = {k: v for k, v in metrics.items()
                     if k != "classification_report"}
        json.dump(json_safe, f, indent=4)

    # Save classification report as separate text file
    report_path = os.path.join(save_dir, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write(f"Model: {model_name}\n")
        f.write("="*60 + "\n")
        f.write(report)

    # Print summary
    print(f"\n  {'─'*45}")
    print(f"  Model         : {model_name}")
    print(f"  Accuracy      : {metrics['accuracy']}%")
    print(f"  Precision     : {metrics['precision_macro']}%")
    print(f"  Recall        : {metrics['recall_macro']}%")
    print(f"  F1 (macro)    : {metrics['f1_macro']}%")
    print(f"  F1 (weighted) : {metrics['f1_weighted']}%")
    print(f"  {'─'*45}")
    print(f"\n{report}")

    if logger:
        logger.info(f"Metrics — Acc: {metrics['accuracy']}% | "
                    f"F1: {metrics['f1_macro']}%")

    return metrics, cm

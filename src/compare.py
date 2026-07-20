# ================================================================
# src/compare.py — Main Comparison Orchestrator
# ================================================================
# This is the brain of the research project.
# It ties together all modules and runs the full comparison:
#
#   For each model in config:
#     1. Load pretrained model
#     2. PHASE 1: Train classification head only (frozen backbone)
#     3. PHASE 2: Unfreeze and fine-tune the entire model
#     4. Evaluate on validation set each epoch
#     5. Save best checkpoint
#     6. Evaluate best model on test set
#     7. Compute all metrics (F1, confusion matrix, etc.)
#     8. Generate all plots
#     9. Log to TensorBoard
#
# Results saved to:
#   checkpoints/{model_name}_best.pth
#   results/{model_name}/
#     metrics.json
#     classification_report.txt
#     confusion_matrix.png
#     accuracy_curve.png
#     loss_curve.png
#   results/
#     model_comparison.csv
#     model_comparison.png
# ================================================================

import os
import sys
import io
import csv
import json
import torch
import torch.nn as nn
import torch.optim as optim
import time
import yaml

from torch.utils.tensorboard import SummaryWriter

from src.models          import get_model
from src.data.loaders    import get_dataloaders
from src.engine.train    import train_one_epoch
from src.engine.evaluate import evaluate
from src.engine.metrics  import compute_metrics
from src.utils.logger    import get_logger
from src.utils.plots     import (
    plot_accuracy_curve,
    plot_loss_curve,
    plot_confusion_matrix,
    plot_comparison_chart,
)
from src.utils.seed import set_seed

# ── Two-phase training config ───────────────────────────────────
# Why two phases?
#   Phase 1: backbone frozen, only the classification head trains.
#            This lets the new head adapt without large gradients
#            destroying the pretrained ImageNet weights.
#   Phase 2: entire model unfrozen, fine-tuned end-to-end.
#            This is where most of the accuracy gain happens.
# This mirrors the strategy used in KalaAI's original training,
# which achieved 94.12% test accuracy on DeiT-Small.
FREEZE_EPOCHS = 5


def run_comparison(config_path: str = "configs/default.yaml") -> None:
    """
    Runs the full model comparison study with two-phase training.

    Args:
        config_path: path to YAML config file
    """

    # Load config from YAML file
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    # Fix — set UTF-8 encoding for Windows terminal
    # Prevents UnicodeEncodeError when printing special characters
    # like checkmarks or arrows on Windows (cp1252 default encoding)
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")

    # Set seed for reproducibility — must happen before any model/data loading
    set_seed(cfg["seed"])

    # Use GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create output directories
    paths = cfg["paths"]
    os.makedirs(paths["checkpoints"], exist_ok=True)
    os.makedirs(paths["results"],     exist_ok=True)
    os.makedirs(paths["runs"],        exist_ok=True)

    # Load data once — reused for ALL models (fair comparison)
    print("\nLoading dataset...")
    train_loader, val_loader, test_loader, class_names = get_dataloaders(cfg)
    num_classes = len(class_names)

    print(f"Device      : {device}")
    print(f"Classes     : {class_names}")
    print(f"Num classes : {num_classes}")
    print(f"Train size  : {len(train_loader.dataset)}")
    print(f"Val size    : {len(val_loader.dataset)}")
    print(f"Test size   : {len(test_loader.dataset)}\n")

    epochs    = cfg["training"]["epochs"]
    lr        = cfg["training"]["lr"]
    wd        = cfg["training"]["weight_decay"]
    criterion = nn.CrossEntropyLoss()

    all_results = []

    for model_cfg in cfg["models"]:
        model_name = model_cfg["name"]
        print("\n" + "="*60)
        print(f"  Model  : {model_name}  ({model_cfg['family']})")
        print(f"  Paper  : {model_cfg['paper']}")
        print("="*60)

        model_result_dir = os.path.join(
            paths["results"], model_name.replace("-", "_")
        )
        os.makedirs(model_result_dir, exist_ok=True)
        logger = get_logger(model_name, log_dir=model_result_dir)

        tb_log_dir = os.path.join(paths["runs"], model_name.replace("-", "_"))
        writer     = SummaryWriter(log_dir=tb_log_dir)

        try:
            model = get_model(model_name, num_classes=num_classes)
        except Exception as e:
            logger.error(f"Failed to load {model_name}: {e}")
            continue

        model = model.to(device)

        # ── PHASE 1 SETUP: Freeze backbone, keep only head trainable ──
        # Different architectures name their final layer differently:
        #   DeiT/ViT      -> "head"
        #   ResNet        -> "fc"
        #   EfficientNet  -> "classifier"
        # We freeze everything EXCEPT layers containing these names.
        for name, param in model.named_parameters():
            if not any(k in name for k in ["head", "fc", "classifier"]):
                param.requires_grad = False

        trainable_params = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ) / 1e6
        total_params = sum(p.numel() for p in model.parameters()) / 1e6
        logger.info(
            f"Phase 1 (frozen) - Trainable: {trainable_params:.2f}M / "
            f"Total: {total_params:.1f}M"
        )

        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs
        )

        best_val_acc    = 0.0
        best_epoch      = 0
        val_accs        = []
        train_losses    = []
        start_time      = time.time()

        checkpoint_path = os.path.join(
            paths["checkpoints"],
            f"{model_name.replace('-', '_')}_best.pth"
        )

        for epoch in range(1, epochs + 1):

            # ── PHASE 2: Unfreeze full model after FREEZE_EPOCHS ────
            if epoch == FREEZE_EPOCHS + 1:
                logger.info(f"Unfreezing full model at epoch {epoch}")
                print(f"\n  >> Unfreezing full model at epoch {epoch}\n")

                for param in model.parameters():
                    param.requires_grad = True

                # Rebuild optimizer — AdamW only tracks params that
                # existed when it was created. Newly unfrozen params
                # need to be registered with a fresh optimizer.
                optimizer = optim.AdamW(
                    model.parameters(), lr=lr, weight_decay=wd
                )
                # Remaining epochs get their own cosine schedule
                scheduler = optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=max(epochs - FREEZE_EPOCHS, 1)
                )

                trainable_params = sum(
                    p.numel() for p in model.parameters()
                    if p.requires_grad
                ) / 1e6
                logger.info(
                    f"Phase 2 (unfrozen) - Trainable: {trainable_params:.1f}M"
                )

            train_loss, train_acc = train_one_epoch(
                model, train_loader, optimizer, criterion,
                device, epoch, writer, logger
            )

            val_acc, _, _ = evaluate(
                model, val_loader, device,
                epoch, writer, "val", logger
            )

            scheduler.step()

            current_lr = optimizer.param_groups[0]["lr"]
            writer.add_scalar("LR", current_lr, epoch)

            val_accs.append(val_acc)
            train_losses.append(train_loss)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch   = epoch
                torch.save(model.state_dict(), checkpoint_path)
                # ASCII-only message — avoids Windows cp1252 encode errors
                logger.info(f"Epoch {epoch:02d} SAVED (val: {val_acc:.4f})")
                saved_marker = " [SAVED]"
            else:
                logger.info(
                    f"Epoch {epoch:02d} | "
                    f"train: {train_acc:.3f} | val: {val_acc:.3f}"
                )
                saved_marker = ""

            phase_tag = "P1" if epoch <= FREEZE_EPOCHS else "P2"
            print(
                f"  [{phase_tag}] Epoch {epoch:02d}/{epochs} | "
                f"Loss {train_loss:.4f} | "
                f"Train {train_acc:.3f} | "
                f"Val {val_acc:.3f}"
                + saved_marker
            )

        # Load best checkpoint for final test evaluation
        model.load_state_dict(
            torch.load(checkpoint_path, map_location=device)
        )

        test_acc, all_preds, all_labels = evaluate(
            model, test_loader, device,
            split="test", logger=logger
        )

        elapsed = time.time() - start_time
        logger.info(
            f"Training complete | "
            f"best val: {best_val_acc:.4f} (epoch {best_epoch}) | "
            f"test: {test_acc:.4f} | "
            f"time: {elapsed:.1f}s"
        )

        metrics, cm = compute_metrics(
            all_preds, all_labels, class_names,
            model_name, model_result_dir, logger
        )

        plot_accuracy_curve  (val_accs,     model_name, model_result_dir)
        plot_loss_curve      (train_losses, model_name, model_result_dir)
        plot_confusion_matrix(cm, class_names, model_name, model_result_dir)

        history_path = os.path.join(model_result_dir, "history.csv")
        with open(history_path, "w", newline="") as f:
            writer_csv = csv.DictWriter(
                f, fieldnames=["epoch", "train_loss", "val_acc"]
            )
            writer_csv.writeheader()
            for i, (loss, acc) in enumerate(zip(train_losses, val_accs), 1):
                writer_csv.writerow({
                    "epoch"     : i,
                    "train_loss": round(loss, 4),
                    "val_acc"   : round(acc, 4)
                })

        all_results.append({
            "Model"        : model_name,
            "Family"       : model_cfg["family"],
            "Paper"        : model_cfg["paper"],
            "Params_M"     : round(total_params, 1),
            "Best_Val_Acc" : round(best_val_acc * 100, 2),
            "Best_Epoch"   : best_epoch,
            "Test_Acc"     : round(test_acc * 100, 2),
            "F1_Macro"     : metrics["f1_macro"],
            "Precision"    : metrics["precision_macro"],
            "Recall"       : metrics["recall_macro"],
            "Train_Time_s" : round(elapsed, 1),
        })

        writer.close()
        del model
        torch.cuda.empty_cache()

    # Save final comparison CSV
    csv_path   = os.path.join(paths["results"], "model_comparison.csv")
    fieldnames = [
        "Model", "Family", "Paper", "Params_M",
        "Best_Val_Acc", "Best_Epoch", "Test_Acc",
        "F1_Macro", "Precision", "Recall", "Train_Time_s"
    ]
    with open(csv_path, "w", newline="") as f:
        writer_csv = csv.DictWriter(f, fieldnames=fieldnames)
        writer_csv.writeheader()
        writer_csv.writerows(all_results)

    print(f"\nComparison CSV saved -> {csv_path}")

    # Print final leaderboard — ASCII only
    results_sorted = sorted(
        all_results, key=lambda x: x["Test_Acc"], reverse=True
    )

    print("\n" + "="*75)
    print(f"  {'RANK':<5} {'MODEL':<18} {'FAMILY':<13} "
          f"{'VAL%':<8} {'TEST%':<8} {'F1%':<8} {'PARAMS'}")
    print("="*75)
    for rank, r in enumerate(results_sorted, 1):
        marker = " <- OUR MODEL" if r["Model"] == "DeiT-Small" else ""
        print(
            f"  {rank:<5} {r['Model']:<18} {r['Family']:<13} "
            f"{r['Best_Val_Acc']:<8} {r['Test_Acc']:<8} "
            f"{r['F1_Macro']:<8} {r['Params_M']}M{marker}"
        )
    print("="*75)

    plot_comparison_chart(all_results, paths["results"])

    print("\nComparison complete!")
    print(f"  Results     -> {paths['results']}/")
    print(f"  Checkpoints -> {paths['checkpoints']}/")
    print(f"  TensorBoard -> run: tensorboard --logdir {paths['runs']}")

# ================================================================
# train.py — Main Entry Point with Command-Line Arguments
# ================================================================
# This is the file you run from PowerShell.
# It supports two modes:
#
#   1. Compare ALL models (default):
#      python train.py
#
#   2. Train ONE specific model:
#      python train.py --model DeiT-Small
#      python train.py --model ResNet-50 --epochs 20 --lr 0.0005
#
# Why command-line arguments?
#   - No need to edit code to change settings
#   - Easy to run quick experiments
#   - Professional research workflow
#   - Arguments override YAML config (flexible)
# ================================================================

import argparse  # Python's built-in command-line argument parser
import yaml      # reads YAML config file
import torch
import torch.nn as nn
import torch.optim as optim
import os
import time

from torch.utils.tensorboard import SummaryWriter

from src.models          import get_model, list_models
from src.data.loaders    import get_dataloaders
from src.engine.train    import train_one_epoch
from src.engine.evaluate import evaluate
from src.engine.metrics  import compute_metrics
from src.utils.logger    import get_logger
from src.utils.seed      import set_seed
from src.utils.plots     import (
    plot_accuracy_curve,
    plot_loss_curve,
    plot_confusion_matrix,
)
from src.compare import run_comparison


def parse_args():
    """
    Defines and parses command-line arguments.

    argparse reads arguments passed after `python train.py`
    For example: python train.py --model DeiT-Small --epochs 20

    Returns:
        args: Namespace object with all argument values
              Access as: args.model, args.epochs, etc.
    """

    parser = argparse.ArgumentParser(
        description="KalaAI Research — Train and compare models",
        formatter_class=argparse.RawTextHelpFormatter
    )

    # --model: which model to train (optional)
    # If not provided, runs full comparison of all models
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            "Model name to train. Options:\n"
            "  DeiT-Small, ViT-Small, Swin-Tiny\n"
            "  ResNet-50, EfficientNet-B0\n"
            "If not specified, runs full comparison."
        )
    )

    # --config: path to YAML config file
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML config file (default: configs/default.yaml)"
    )

    # --epochs: override epochs from config
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of training epochs (overrides config)"
    )

    # --lr: override learning rate from config
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate (overrides config)"
    )

    # --batch-size: override batch size
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size (overrides config)"
    )

    # --list: just show available models and exit
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all available models and exit"
    )

    return parser.parse_args()


def train_single_model(model_name: str, cfg: dict) -> None:
    """
    Trains and evaluates a single model.
    Used when --model argument is provided.
    """

    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    paths      = cfg["paths"]
    result_dir = os.path.join(paths["results"], model_name.replace("-", "_"))
    os.makedirs(result_dir,           exist_ok=True)
    os.makedirs(paths["checkpoints"], exist_ok=True)

    logger = get_logger(model_name, log_dir=result_dir)
    logger.info(f"Training: {model_name} | Device: {device}")

    train_loader, val_loader, test_loader, class_names = get_dataloaders(cfg)
    num_classes = len(class_names)

    model = get_model(model_name, num_classes=num_classes).to(device)
    param_count = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    ) / 1e6
    logger.info(f"Parameters: {param_count:.1f}M")

    epochs    = cfg["training"]["epochs"]
    lr        = cfg["training"]["lr"]
    wd        = cfg["training"]["weight_decay"]

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    tb_dir    = os.path.join(paths["runs"], model_name.replace("-", "_"))
    writer    = SummaryWriter(log_dir=tb_dir)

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
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion,
            device, epoch, writer, logger
        )
        val_acc, _, _ = evaluate(
            model, val_loader, device, epoch, writer, "val", logger
        )
        scheduler.step()
        val_accs.append(val_acc)
        train_losses.append(train_loss)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch   = epoch
            torch.save(model.state_dict(), checkpoint_path)

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Loss {train_loss:.4f} | "
            f"Train {train_acc:.3f} | "
            f"Val {val_acc:.3f}"
            + (" ✓" if val_acc == best_val_acc else "")
        )

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    test_acc, all_preds, all_labels = evaluate(
        model, test_loader, device, split="test", logger=logger
    )
    elapsed = time.time() - start_time
    logger.info(f"Done — test: {test_acc:.4f} | time: {elapsed:.1f}s")

    metrics, cm = compute_metrics(
        all_preds, all_labels, class_names,
        model_name, result_dir, logger
    )
    plot_accuracy_curve  (val_accs,     model_name, result_dir)
    plot_loss_curve      (train_losses, model_name, result_dir)
    plot_confusion_matrix(cm, class_names, model_name, result_dir)

    writer.close()
    print(f"\n✓ Done! Results saved to {result_dir}/")


# ── Main ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    args = parse_args()

    if args.list:
        print("\nAvailable models:")
        for m in list_models():
            print(f"  - {m}")
        exit(0)

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    # CLI arguments override YAML config
    if args.epochs     is not None: cfg["training"]["epochs"]     = args.epochs
    if args.lr         is not None: cfg["training"]["lr"]         = args.lr
    if args.batch_size is not None: cfg["training"]["batch_size"] = args.batch_size

    print(f"\nConfig : {args.config}")
    print(f"Epochs : {cfg['training']['epochs']} | "
          f"LR : {cfg['training']['lr']} | "
          f"Batch : {cfg['training']['batch_size']}")

    if args.model:
        train_single_model(args.model, cfg)
    else:
        run_comparison(config_path=args.config)

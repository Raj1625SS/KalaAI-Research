# ================================================================
# src/engine/evaluate.py — Evaluation Function
# ================================================================
# This file handles model evaluation on val/test sets.
# Returns accuracy AND collects all predictions for metrics.
#
# Key difference from training:
#   - No gradient computation (faster, less memory)
#   - No weight updates
#   - Collects all predictions for confusion matrix later
# ================================================================

import torch


def evaluate(
    model,
    loader,
    device,
    epoch:  int  = 0,
    writer       = None,  # TensorBoard SummaryWriter
    split:  str  = "val", # "val" or "test" — for TensorBoard label
    logger       = None
) -> tuple:
    """
    Evaluates model on a dataset without updating weights.

    Args:
        model:  neural network to evaluate
        loader: DataLoader for val or test set
        device: "cuda" or "cpu"
        epoch:  current epoch number (for TensorBoard)
        writer: TensorBoard writer (optional)
        split:  "val" or "test" — used in TensorBoard tag names
        logger: custom logger (optional)

    Returns:
        tuple of (accuracy, all_preds, all_labels)
        - accuracy:   fraction correct (0.0 to 1.0)
        - all_preds:  list of predicted class indices for every image
        - all_labels: list of true class indices for every image
        
        all_preds and all_labels are used to compute:
        confusion matrix, precision, recall, F1 in metrics.py
    """

    # Set model to EVALUATION mode
    # This disables:
    #   - Dropout (use all neurons — no randomness during eval)
    #   - BatchNorm uses running statistics (not batch statistics)
    # Always call model.eval() before evaluating
    model.eval()

    correct    = 0
    total      = 0
    all_preds  = []   # stores predicted class index for each image
    all_labels = []   # stores true class index for each image

    # torch.no_grad() context manager:
    # Disables gradient tracking during forward pass
    # Why? We don't need gradients for evaluation
    # Benefits: ~2x faster, uses ~50% less GPU memory
    with torch.no_grad():
        for imgs, labels in loader:
            imgs   = imgs.to(device)
            labels = labels.to(device)

            # Forward pass only — no backward pass
            outputs = model(imgs)  # shape: [batch_size, num_classes]

            # Get predicted class: index of highest score
            preds = outputs.argmax(dim=1)  # shape: [batch_size]

            # Count correct predictions
            correct += (preds == labels).sum().item()
            total   += labels.size(0)

            # Collect predictions and labels for metrics
            # .cpu() moves tensor from GPU to CPU
            # .tolist() converts tensor to Python list
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    accuracy = correct / total  # 0.0 to 1.0

    # Log to TensorBoard
    if writer is not None:
        writer.add_scalar(f"Accuracy/{split}", accuracy, epoch)

    if logger:
        logger.debug(f"Epoch {epoch} {split} — acc: {accuracy:.4f}")

    return accuracy, all_preds, all_labels

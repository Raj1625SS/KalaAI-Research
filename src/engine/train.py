# ================================================================
# src/engine/train.py — Training Loop
# ================================================================
# This file contains the core training logic:
#   - One epoch of training (forward pass, loss, backward pass)
#   - TensorBoard logging for live visualization
#
# Why separate this from compare.py?
#   The training loop is the same for ALL models.
#   Keeping it here means compare.py stays clean and readable.
#   If you want to change training logic, you only change this file.
# ================================================================

import torch
import torch.nn as nn


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    epoch:    int,
    writer=None,   # TensorBoard SummaryWriter (optional)
    logger=None    # our custom logger (optional)
) -> tuple:
    """
    Runs one complete pass through all training images.

    What happens in one epoch:
        For each batch of images:
        1. Move images and labels to GPU
        2. Zero out old gradients
        3. Forward pass: model predicts class probabilities
        4. Calculate loss: how wrong were predictions?
        5. Backward pass: calculate gradients
        6. Optimizer step: update weights to reduce loss
        7. Track statistics

    Args:
        model:     the neural network being trained
        loader:    DataLoader serving batches of training images
        optimizer: AdamW — updates model weights based on gradients
        criterion: CrossEntropyLoss — measures prediction error
        device:    "cuda" or "cpu"
        epoch:     current epoch number (for TensorBoard logging)
        writer:    TensorBoard writer for live visualization (optional)
        logger:    custom logger for file+terminal output (optional)

    Returns:
        tuple of (avg_loss, accuracy) for this epoch
        - avg_loss: average CrossEntropy loss across all batches
        - accuracy: fraction of correctly classified images (0.0–1.0)
    """

    # Set model to TRAINING mode
    # This enables:
    #   - Dropout layers (randomly zeros neurons for regularization)
    #   - BatchNorm uses batch statistics (not running statistics)
    # Must call this before training — model starts in eval mode
    model.train()

    total_loss = 0.0   # accumulate loss across all batches
    correct    = 0     # count correctly classified images
    total      = 0     # count total images processed

    for batch_idx, (imgs, labels) in enumerate(loader):
        # ── Move data to GPU ────────────────────────────────────
        # Tensors must be on the same device as the model
        # .to(device) moves from CPU RAM to GPU VRAM
        imgs   = imgs.to(device)    # shape: [batch_size, 3, 224, 224]
        labels = labels.to(device)  # shape: [batch_size]

        # ── Zero gradients ──────────────────────────────────────
        # PyTorch ACCUMULATES gradients by default (adds to existing)
        # We must reset to zero before each batch
        # Otherwise gradients from previous batch affect current batch
        optimizer.zero_grad()

        # ── Forward pass ────────────────────────────────────────
        # Feed images through the entire network
        # Returns raw scores (logits) for each class
        # e.g. [2.1, -0.5, 5.8, 0.3] for 4 classes
        outputs = model(imgs)  # shape: [batch_size, num_classes]

        # ── Calculate loss ──────────────────────────────────────
        # CrossEntropyLoss internally:
        #   1. Applies softmax to convert logits → probabilities
        #   2. Takes negative log of the correct class probability
        #   3. Averages across the batch
        # Lower loss = predictions are more correct
        loss = criterion(outputs, labels)

        # ── Backward pass ───────────────────────────────────────
        # Computes gradients using chain rule (backpropagation)
        # Each parameter gets a gradient: how to change it to reduce loss
        loss.backward()

        # ── Update weights ──────────────────────────────────────
        # AdamW uses gradients to update each parameter
        # Moves parameters in direction that reduces loss
        # Step size controlled by learning rate (lr)
        optimizer.step()

        # ── Track statistics ─────────────────────────────────────
        # loss.item() extracts scalar value from tensor
        # Multiply by batch size for weighted average later
        total_loss += loss.item() * imgs.size(0)

        # outputs.argmax(1): find index of highest score per image
        # Compare with true labels to count correct predictions
        correct += (outputs.argmax(1) == labels).sum().item()
        total   += imgs.size(0)

    # Calculate averages over entire epoch
    avg_loss = total_loss / total   # weighted average loss
    accuracy = correct / total      # fraction correct (0.0 to 1.0)

    # ── TensorBoard Logging ──────────────────────────────────────
    # writer is a SummaryWriter — logs data to TensorBoard
    # Run `tensorboard --logdir runs` to see live graphs
    if writer is not None:
        # global_step = epoch — x-axis in TensorBoard graphs
        writer.add_scalar("Loss/train",     avg_loss, epoch)
        writer.add_scalar("Accuracy/train", accuracy, epoch)

    if logger:
        logger.debug(f"Epoch {epoch} train — loss: {avg_loss:.4f}, acc: {accuracy:.4f}")

    return avg_loss, accuracy

# ================================================================
# src/models/__init__.py — Model Registry
# ================================================================
# This file acts as a single entry point for all models.
# Instead of importing from 5 different files, any other module
# can just do:
#
#   from src.models import get_model
#   model = get_model("DeiT-Small", num_classes=4)
#
# Why use a registry pattern?
#   - Adding a new model = just add one entry to MODEL_REGISTRY
#   - No need to change any other file in the project
#   - Easy to list all available models programmatically
#   - Clean and professional code structure
# ================================================================

import timm  # library with 700+ pretrained vision models


# Registry maps model name → timm model ID
# timm_id is the exact string timm uses to download and load the model
MODEL_REGISTRY = {
    # ── Vision Transformers ──────────────────────────────────────
    "DeiT-Small": "deit_small_patch16_224",
    # DeiT = Data-efficient Image Transformer
    # patch16 = each image patch is 16x16 pixels
    # 224 = input image size 224x224

    "ViT-Small" : "vit_small_patch16_224",
    # ViT = original Vision Transformer (no knowledge distillation)

    "Swin-Tiny" : "swin_tiny_patch4_window7_224",
    # Swin = Shifted Window Transformer
    # patch4 = 4x4 pixel patches, window7 = 7x7 attention windows

    # ── CNNs ────────────────────────────────────────────────────
    "ResNet-50"       : "resnet50",
    "EfficientNet-B0" : "efficientnet_b0",
}


def get_model(name: str, num_classes: int) -> object:
    """
    Loads a pretrained model by name and replaces the final
    classification layer with one matching our number of classes.

    Args:
        name:        model name — must be a key in MODEL_REGISTRY
                     e.g. "DeiT-Small", "ResNet-50"
        num_classes: number of output classes — 4 for KalaAI
                     (gamthi, kalamkari, mughal, sanganeri)

    Returns:
        model: PyTorch model ready for fine-tuning

    Raises:
        ValueError: if model name is not in MODEL_REGISTRY

    How transfer learning works here:
        pretrained=True downloads ImageNet weights (1000 classes)
        num_classes=4 replaces the final layer:
          Original: Linear(hidden_dim → 1000)
          New:      Linear(hidden_dim → 4)
        All other layers keep their ImageNet weights.
        We fine-tune the entire model on our textile dataset.
    """

    if name not in MODEL_REGISTRY:
        available = list(MODEL_REGISTRY.keys())
        raise ValueError(
            f"Unknown model '{name}'.\n"
            f"Available models: {available}"
        )

    timm_id = MODEL_REGISTRY[name]

    # timm.create_model does everything:
    #   1. Downloads pretrained weights from HuggingFace Hub (cached after first download)
    #   2. Builds the model architecture
    #   3. Loads the weights
    #   4. Replaces the classification head with num_classes outputs
    model = timm.create_model(
        timm_id,
        pretrained=True,       # use ImageNet pretrained weights
        num_classes=num_classes  # replace final layer for our task
    )

    return model


def list_models() -> list:
    """Returns list of all available model names."""
    return list(MODEL_REGISTRY.keys())

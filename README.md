# KalaAI Research — Vision Transformers vs CNNs for Indian Block Print Classification

> **A comparative evaluation of Vision Transformers and CNNs for automated Indian block print textile classification**

---

# Abstract

Traditional Indian block print textiles are an important part of India's cultural heritage, yet identifying different regional printing traditions remains a challenging task due to subtle visual similarities and limited labeled datasets.

This research presents a comparative evaluation of **Vision Transformer (ViT)** and **Convolutional Neural Network (CNN)** architectures for automated classification of four Indian block print traditions:

- Mughal
- Sanganeri
- Kalamkari
- Gamthi

Five representative deep learning models were trained under identical experimental settings using transfer learning on a custom dataset.

Experimental results demonstrate that **ViT-Small** achieves the highest **test accuracy of 92.16%** with a **macro F1-score of 91.37%**, outperforming CNN baselines as well as other transformer variants.

These findings indicate that Vision Transformers are highly effective for fine-grained cultural heritage recognition, even when trained on relatively small datasets.

---

# Research Questions

- Do Vision Transformers outperform CNNs on small cultural heritage datasets?
- Which Vision Transformer provides the best accuracy–efficiency trade-off?
- Which architecture generalizes best on unseen textile images?
- How does model complexity affect performance on Indian textile classification?

---

# Dataset

| Property | Value |
|-----------|-------|
| Domain | Indian Block Print Textiles |
| Classes | 4 |
| Raw Images | ~560 |
| Training Images (after augmentation) | ~800 |
| Split | 75% Train / 15% Validation / 10% Test |
| Image Size | 224×224 |
| Source | Custom collected dataset |

---

# Classes

| Class | Region | Raw Images | Heritage Status |
|--------|---------|-----------|----------------|
| Mughal | North India | 176 | Stable |
| Sanganeri | Rajasthan | 75 | ⚠️ At Risk |
| Kalamkari | Andhra Pradesh | 57 | Stable |
| Gamthi | Gujarat | 49 | ⚠️ At Risk |

---

# Models Evaluated

## Vision Transformers

| Model | Parameters | Reference |
|--------|-----------|-----------|
| ViT-Small ⭐ | 21.7M | Dosovitskiy et al. (2020) |
| DeiT-Small | 21.7M | Touvron et al. (2021) |
| Swin-Tiny | 27.5M | Liu et al. (2021) |

---

## CNN Baselines

| Model | Parameters | Reference |
|--------|-----------|-----------|
| ResNet-50 | 23.5M | He et al. (2016) |
| EfficientNet-B0 | 4.0M | Tan & Le (2019) |

⭐ **Best Performing Model**

---

# Training Protocol

To ensure a fair comparison, every architecture was trained under identical experimental settings.

| Hyperparameter | Value |
|---------------|-------|
| Epochs | 15 |
| Batch Size | 32 |
| Optimizer | AdamW |
| Learning Rate | 1e-4 |
| Weight Decay | 1e-4 |
| Learning Rate Scheduler | Cosine Annealing |
| Image Size | 224×224 |
| Transfer Learning | ImageNet Pretrained |
| Device | NVIDIA RTX 2050 |

---

# Data Augmentation

The same augmentation pipeline was applied to every model.

- Random Horizontal Flip
- Random Vertical Flip
- Random Rotation (±15°)
- Color Jitter
- ImageNet Normalization

---

# Experimental Results

| Rank | Model | Family | Validation Accuracy | Test Accuracy | Macro F1 | Parameters |
|------|--------|---------|--------------------|--------------|----------|-----------|
| 🥇 | **ViT-Small ⭐** | Transformer | 88.57% | **92.16%** | **91.37%** | 21.7M |
| 🥈 | Swin-Tiny | Transformer | **94.29%** | 90.20% | 88.19% | 27.5M |
| 🥉 | DeiT-Small | Transformer | 91.43% | 84.31% | 81.53% | 21.7M |
| 4 | EfficientNet-B0 | CNN | 65.71% | 68.63% | 67.79% | 4.0M |
| 5 | ResNet-50 | CNN | 50.00% | 45.10% | 15.54% | 23.5M |

---

# Performance Comparison

| Metric | Best Model |
|---------|------------|
| Highest Test Accuracy | **ViT-Small (92.16%)** |
| Highest Macro F1 | **ViT-Small (91.37%)** |
| Highest Validation Accuracy | Swin-Tiny (94.29%) |
| Best CNN | EfficientNet-B0 |
| Best Overall | ⭐ ViT-Small |

---

# Key Findings

- **ViT-Small achieved the best overall performance**, reaching **92.16% test accuracy** and **91.37% macro F1-score**.
- Although **Swin-Tiny obtained the highest validation accuracy (94.29%)**, ViT-Small generalized better on the unseen test set.
- Vision Transformers consistently outperformed CNN architectures on this cultural heritage dataset.
- Transfer learning from ImageNet enabled transformer models to learn discriminative textile patterns using fewer than 1,000 training images.
- EfficientNet-B0 was the strongest CNN baseline but remained significantly behind transformer-based approaches.
- ResNet-50 struggled to generalize under identical training conditions, indicating that deeper CNNs are not always advantageous for limited fine-grained datasets.

---

# Project Structure

```
KalaAI-Research/
│
├── compare_models.py
├── train.py
├── configs/
│   └── default.yaml
│
├── data/
│   ├── train/
│   ├── val/
│   └── test/
│
├── models/
│
├── checkpoints/
│
├── results/
│   ├── model_comparison.csv
│   ├── model_comparison.png
│   ├── ViT_Small/
│   ├── DeiT_Small/
│   ├── Swin_Tiny/
│   ├── EfficientNet_B0/
│   └── ResNet_50/
│
├── runs/
│
├── requirements.txt
│
└── README.md
```

---

# Installation

```bash
git clone https://github.com/Raj7754SS/KalaAI-Research.git

cd KalaAI-Research

python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
```

---

# Usage

Train a single model

```bash
python train.py
```

Run the comparative benchmark

```bash
python compare_models.py
```

---

# Output

The following files are generated automatically:

```
results/

├── model_comparison.csv
├── model_comparison.png

├── ViT_Small/
│   ├── accuracy_curve.png
│   ├── loss_curve.png
│   ├── confusion_matrix.png
│   └── best_model.pth

├── DeiT_Small/
├── Swin_Tiny/
├── EfficientNet_B0/
└── ResNet_50/
```

TensorBoard logs

```
runs/
```

Launch TensorBoard

```bash
tensorboard --logdir runs
```

---

# Research Contributions

- Comparative benchmark of Vision Transformers and CNNs for Indian textile recognition.
- Custom dataset containing four Indian block print traditions.
- Fair experimental protocol with identical hyperparameters across all models.
- Analysis of transformer architectures on a small cultural heritage dataset.
- Open-source benchmark for future research in AI-assisted cultural heritage preservation.

---

# Related Work

This repository contains the research experiments conducted for **KalaAI**, an AI-powered cultural heritage platform for Indian block print recognition.

The production KalaAI application is built upon the findings reported in this comparative study, where **ViT-Small** was identified as the most effective architecture.

---

## KalaAI Ecosystem

🌐 Live Demo

https://kalaai.vercel.app

📦 Production Repository

https://github.com/Raj7754SS/KalaAI

🤗 Backend API

https://sayan77-kalaai-backend.hf.space

---

# References

Dosovitskiy, A., et al. (2020). *An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale.* ICLR 2021.

Touvron, H., et al. (2021). *Training Data-Efficient Image Transformers & Distillation Through Attention.* ICML 2021.

Liu, Z., et al. (2021). *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows.* ICCV 2021.

He, K., et al. (2016). *Deep Residual Learning for Image Recognition.* CVPR 2016.

Tan, M., & Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML 2019.

---

# Citation

```bibtex
@misc{kalaai_research_2026,
  author = {Sayan Sahoo},
  title = {KalaAI Research: Comparative Evaluation of Vision Transformers and CNNs for Indian Block Print Classification},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/Raj7754SS/KalaAI-Research}
}
```

---

# License

This project is licensed under the **MIT License**.

---

# Author

## Sayan Sahoo

Computer Science Engineering (IoT)

University of Engineering & Management, Kolkata

### Research Interests

- Vision Transformers
- Computer Vision
- Deep Learning
- Fine-Grained Image Classification
- Cultural Heritage AI
- Indian Textile Recognition

---

## ⭐ If you find this project useful, consider giving it a Star on GitHub!
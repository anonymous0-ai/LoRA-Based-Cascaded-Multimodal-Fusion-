# Cascaded Low-Rank Adaptation Multimodal Fusion for Sequential Activity Recognition

This repository contains the official implementation for the paper **"Cascaded Low-Rank Adaptation Multimodal Fusion for Sequential Activity Recognition"**, which introduces a novel framework for modular and scalable multimodal fusion. The work explores lightweight and efficient integration of skeleton, acceleration, and positional modalities using LoRA fine-tuning and cascaded fusion techniques, with evaluations on the [Nurse Care Activity Recognition Challenge Dataset (NCRC)](https://ieee-dataport.org/competitions/nurse-care-activity-recognition-challenge).

---

# Introduction

The proposed framework introduces a **Cascaded Low-Rank Adaptation (LoRA) Multimodal Fusion** architecture that supports sequential modality integration, eliminating the need for retraining when new modalities are added. The framework combines skeleton data, acceleration sensor readings, and positional data (Meditag) in two fusion stages:

1. **Stage 1 Fusion:** Combines skeleton and acceleration data.
2. **Stage 2 Fusion:** Adds positional data to the fusion from Stage 1.

The framework demonstrates significant improvements over existing approaches, providing scalable and efficient fusion while maintaining high accuracy. Below are the single-modality models and their fusion stages:

| <img src="https://via.placeholder.com/700x400.png?text=Proposed+Method+Stages" width="700"/> |
|:--:|
| *Single Modality Models and Cascaded Fusion Stages* |

---

# Results and Checkpoints

The following table summarizes the performance of single-modality models and the proposed fusion stages:

| Model                     | Accuracy | Checkpoint |
|---------------------------|:--------:|-----------:|
| Skeleton Model (Modality 1)   | 71.0\%  | [SkeletonModel.pth](https://drive.google.com/file/d/1vUMj_7Xjkc5IurVi6FS66IXj5dfJSnAq/view?usp=sharing) |
| Acceleration Model (Modality 2) | 38.0\%  | [AccelerationModel.pth](https://drive.google.com/file/d/16ROhR6_thVaj-1dqSN-hKJSH5fRAYkVL/view?usp=sharing) |
| Positional Model (Modality 3)   | 30.0\%  | [PositionalModel.pth](https://drive.google.com/file/d/1SWQ3EbLvH_hauJE22eqrYatsqv2e4rAO/view?usp=sharing) |
| Stage 1 Fusion (Modality 1 + Modality 2) | 75.9\%  | [Stage1Fusion.pth](https://drive.google.com/file/d/1HNYp4HAU3mpUzikxkf_uSkcyz7kwLQK4/view?usp=sharing) |
| Stage 2 Fusion (Stage 1 + Modality 3) | **79.3\%** | [Stage2Fusion.pth](https://drive.google.com/file/d/1vUMj_7Xjkc5IurVi6FS66IXj5dfJSnAq/view?usp=sharing) |

---

# Comparison with State-of-the-Art

The proposed cascaded fusion framework outperforms the state-of-the-art (SOTA) Multi-Modal Nurse Training Transformer (MNT), which achieves 75.8\% accuracy using cross-modal fusion techniques. By leveraging the flexibility and efficiency of LoRA, the proposed method achieves superior results:

| Sensors Used                          | Method                                   | Validation Accuracy |
|---------------------------------------|-----------------------------------------|---------------------:|
| **Skeleton + Acceleration + Position (Ours)** | **Cascaded LoRA Fusion**                 | **79.3\%**           |
| Skeleton + Acceleration               | Multi-Modal Nurse Training Transformer (MNT) | 75.8\%             |
| Skeleton + Acceleration +position     | Simple late fusion                         | 73.0\%              |
| Skeleton                              | Single Modality                                     | 71.0\%              |

---

# Usage

## Requirements

Create a conda environment and install dependencies from the provided requirements file:
```bash
conda create --name cascaded_lora python=3.8
conda activate cascaded_lora
pip install -r requirements.txt

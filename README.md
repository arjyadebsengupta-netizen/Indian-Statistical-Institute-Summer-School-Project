# Indian-Statistical-Institute-Summer-School-Project
Scientific Machine Learning For Computational Physics Neural Operator Benchmarking on Darcy Flow Resolution Generalization

## code1.py

This file contains the complete implementation of the **Dual-Embedding Multi-Particle Neural Operator Transformer (Dual-MPNOT)** for the Darcy Flow benchmark.

### Features

* Automatic download and preprocessing of the Darcy Flow dataset.
* Bilinear downsampling and normalization pipeline.
* Construction of custom PyTorch datasets and dataloaders.
* Dual-embedding architecture that independently encodes physical field values and spatial coordinates.
* Multi-Particle Attention mechanism with learnable diffusion-based spatial decay.
* Hyperparameter sweep over multiple learning rates and training epochs.
* Automated model selection using the lowest Relative L2 error.
* Performance evaluation using Mean Squared Error (MSE), Relative L2 Error, training time, and inference time.
* Visualization of learning curves, prediction fields, error maps, scatter plots, and error histograms.
* Zero-shot evaluation on higher-resolution spatial grids to investigate resolution generalization.

The implementation is designed as an end-to-end experimental pipeline, covering data preparation, model training, evaluation, visualization, and performance analysis within a single executable script.

# Code 2: Neural Operator Benchmark Suite

This code provides a unified PyTorch implementation of four transformer-based neural operator architectures for solving the Darcy Flow benchmark:

- **CATO (Charted Axial Transformer Operator)**
- **LinearNO (Kernelized Linear Attention Neural Operator)**
- **Transolver (Physics Slice-Attention Neural Operator)**
- **FactFormer (Axial Factorized Transformer Operator)**

The entire benchmarking pipeline is contained within a single script, enabling direct comparison of the four architectures under identical preprocessing, training, and evaluation settings.

## Features

- Automatic download and extraction of the Darcy Flow benchmark dataset.
- Data preprocessing including bilinear downsampling and z-score normalization.
- Unified training pipeline for all four neural operator architectures.
- Hyperparameter sweep over multiple learning rates and training epochs.
- Automatic selection of the best-performing model based on Relative L2 Error.
- Performance evaluation using:
  - Mean Squared Error (MSE)
  - Relative L2 Error
  - Training Time
  - Inference Time
- Comprehensive visualization of:
  - Training and validation loss curves
  - Relative L2 convergence
  - Training and inference time
  - Ground truth fields
  - Predicted fields
  - Absolute error maps
  - Prediction vs. Ground Truth scatter plots
  - Error histograms
- Cross-resolution (zero-shot) evaluation for investigating spatial generalization.

## Implemented Architectures

### CATO
Charted Axial Transformer Operator utilizing learned chart coordinates together with axial attention to efficiently model spatial dependencies on structured grids.

### LinearNO
Kernelized linear attention neural operator that replaces quadratic self-attention with linear attention for improved computational efficiency on large spatial domains.

### Transolver
Physics Slice-Attention Neural Operator employing learnable slice representations to reduce computational complexity while preserving long-range interactions.

### FactFormer
Axial Factorized Transformer Operator performing attention independently along the height and width dimensions to efficiently model two-dimensional spatial dependencies.

## Dataset

- Darcy Flow Benchmark Dataset
- Automatic download from Zenodo
- Configurable spatial resolution
- Configurable train/test sample sizes

## Technologies

- Python
- PyTorch
- NumPy
- Pandas
- Matplotlib

## Purpose

This implementation serves as a unified benchmarking framework for comparing multiple state-of-the-art transformer-based neural operator architectures on the Darcy Flow PDE benchmark under a consistent experimental setup.
# Code 3 – Geometric Neural Operator (GNOT) for Darcy Flow

This repository contains a from-scratch implementation of the **Geometric Neural Operator (GNOT)** in **PyTorch** for solving the Darcy Flow benchmark. The model combines **multi-head self-attention** with a **coordinate-aware Mixture-of-Experts (MoE) feed-forward network**, enabling spatially adaptive operator learning. The project includes automated data preprocessing, hyperparameter sweeps, extensive runtime sanity checks, performance evaluation, and zero-shot resolution generalization.

## Features

- From-scratch implementation of the Geometric Neural Operator (GNOT)
- Automatic download and preprocessing of the Darcy Flow dataset
- Bilinear interpolation for configurable working resolutions
- Z-score normalization using training-set statistics
- Coordinate-aware geometric gating with a Mixture-of-Experts (MoE) module
- Multi-head self-attention with residual connections and Layer Normalization
- Hyperparameter sweep across multiple learning rates and epoch configurations
- Automatic best-model selection based on Relative L2 Error
- Evaluation using MSE, Relative L2 Error, training time, and inference time
- Zero-shot resolution transfer from **8×8** training to **16×16** inference
- Automatic generation of performance plots and prediction visualizations

## Model Architecture

The GNOT architecture consists of:

- **Lifting Layer** – Projects scalar input values into a latent feature space.
- **Heterogeneous Normalized Attention** – Captures long-range interactions using multi-head self-attention.
- **Geometric Gated Feed-Forward Network** – Uses spatial coordinates to generate gating weights for a Mixture-of-Experts module.
- **Residual Connections & Layer Normalization** – Improve optimization stability and feature propagation.
- **Projection Layer** – Maps latent representations back to the predicted solution field.

## Dataset

- **Darcy Flow Benchmark**
- Original Resolution: **64 × 64**
- Training Resolution: **8 × 8**
- Zero-Shot Evaluation Resolution: **16 × 16**

## Training Pipeline

1. Download the Darcy Flow dataset automatically.
2. Verify dataset integrity using built-in sanity checks.
3. Downsample fields using bilinear interpolation.
4. Normalize inputs and targets with z-score normalization.
5. Construct spatial coordinate grids.
6. Train GNOT across multiple hyperparameter configurations.
7. Select the best-performing model based on Relative L2 Error.
8. Evaluate performance on the test dataset.
9. Assess zero-shot generalization on a higher spatial resolution.

## Evaluation Metrics

- Mean Squared Error (MSE)
- Relative L2 Error
- Training Loss
- Test Loss
- Training Time
- Inference Time

## Generated Outputs

The implementation automatically saves:

- `GNOT_All_Plots.png`
- `GNOT_Resolution_16_Plots.png`

These figures include:

- Training loss curves
- Test loss curves
- Relative L2 error curves
- Training time analysis
- Inference time analysis
- Ground truth field visualization
- Predicted field visualization
- Absolute error map
- Prediction vs. Ground Truth scatter plot
- Error histogram

## Requirements

- Python 3
- PyTorch
- NumPy
- Pandas
- Matplotlib
- tqdm

This implementation serves as a research-oriented baseline for studying **Geometric Neural Operators**, attention-based operator learning, coordinate-aware Mixture-of-Experts architectures, and zero-shot resolution generalization on PDE surrogate modeling tasks.
# Code 4: Multi-Particle Neural Operator Transformer (MPNOT) for Darcy Flow

## Overview

**Code 4** implements a Multi-Particle Neural Operator Transformer (MPNOT) for learning solution operators of the two-dimensional Darcy Flow equation. The implementation includes automatic dataset acquisition, preprocessing, hyperparameter optimization, training, evaluation, visualization, and zero-shot resolution generalization experiments.

The workflow includes:

- Automatic download of the Darcy Flow benchmark dataset
- Data preprocessing and normalization
- Bilinear downsampling to an 8×8 working resolution
- MPNOT architecture implementation
- Hyperparameter sweep over learning rates and epochs
- Training and evaluation
- Performance visualization
- Zero-shot evaluation at 16×16 and 64×64 resolutions

---

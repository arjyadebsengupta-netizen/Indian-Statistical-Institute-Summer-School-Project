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

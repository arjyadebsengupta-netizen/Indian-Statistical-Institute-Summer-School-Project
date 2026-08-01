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

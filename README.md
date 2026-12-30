# PROMISE (Protein Reconstruction via Omics and Morphology in Spatial Experiments)

## Introduction

PROMISE (Protein Reconstruction via Omics and Morphology in Spatial Experiments) is a flexible multimodal deep learning framework that integrates histology image tiles, spatial transcriptomics, and spatial proteomics into a shared latent space. PROMISE uniquely accommodates both bimodal (paired RNA and protein) and trimodal inputs during training, enabling it to leverage broad single-cell CITE-seq references. Across six datasets from distinct human tissues and three spatial platforms, PROMISE substantially outperforms state-of-the-art translation methods in spatial proteome imputation accuracy, faithfully recovers fine histological structures, and achieves high zero-shot cross-platform performance when deployed as a multi-tissue foundation model.

![general architecture](img/fig1.png)

## Dependencies and Tutorials

Required dependencies are documented in [requirements.txt](requirements.txt).

The data and trained models for tutorial notebooks can be downloaded from [https://doi.org/10.5281/zenodo.24762258](https://doi.org/10.5281/zenodo.24762258).

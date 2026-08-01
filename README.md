# Machine Learning Pipeline Library

This project is a library designed to facilitate the development of machine learning pipelines. It includes modules for event-driven sampling, labeling techniques, sample weight calculations, and fractional differentiation methods.

## Features

- **Event-Driven Sampling**: Implements various sampling methods such as tick bars, volume bars, and cusum filters.
- **Labeling Techniques**: Provides implementations for labeling strategies including the triple barrier method and meta labeling.
- **Sample Weights**: Contains functionalities for calculating sample weights based on criteria like label uniqueness and time decay factors.
- **Fractional Differentiation**: Implements techniques for applying fractional differentiation to time series data.

## Modelling

- **Purged K-Fold Cross-Validation**: Implements purged K-fold cross-validation to prevent data leakage in time series by respecting temporal dependencies and embargo periods.
- **Feature Importance**: Provides multiple feature importance methods including Mean Decrease Impurity (MDI), Mean Decrease Accuracy (MDA), and Single Feature Importance (SFI) for robust feature selection.
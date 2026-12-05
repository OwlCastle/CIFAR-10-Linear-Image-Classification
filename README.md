# CIFAR-10 Linear Image Classification

## Overview

This project implements Logistic Regression and Softmax Regression from scratch using NumPy for image classification on the CIFAR-10 dataset.

The implementation covers forward propagation, cross-entropy loss, gradient computation, and mini-batch stochastic gradient descent (SGD) with momentum, without relying on deep learning frameworks such as PyTorch or TensorFlow.

Additional experiments investigate the effects of bias, momentum, batch size, and the number of parameter updates on model performance and convergence.

## Dataset

The project uses the CIFAR-10 dataset, which contains 60,000 RGB images across 10 classes.

- Training samples: 50,000
- Test samples: 10,000
- Image dimensions: 32 × 32 × 3
- Input dimensions: 3,072

Images are flattened into feature vectors and normalized to the range [0, 1].

Two classification tasks are considered:

- **Binary classification:** Airplane vs. Automobile using Logistic Regression.
- **Multiclass classification:** All 10 CIFAR-10 classes using Softmax Regression.

Dataset sources:

- [Official CIFAR-10 Dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
- [CIFAR-10 on Hugging Face](https://huggingface.co/datasets/uoft-cs/cifar10)

## Implementation

- Logistic Regression with sigmoid activation
- Softmax Regression for multiclass classification
- Binary and categorical cross-entropy loss
- Analytical gradient computation
- Mini-batch stochastic gradient descent
- Momentum-based optimization
- Training and test loss visualization
- Classification accuracy evaluation

All model computations and parameter updates are implemented using NumPy.

## Experiments

The experiments examine four aspects of model training:

1. Classification performance with and without bias.
2. Convergence behavior with and without momentum.
3. The effect of batch sizes of 50, 100, and 200.
4. Batch size comparisons under a fixed number of 500 parameter updates per epoch.

The fixed-step experiment controls the number of optimization steps to distinguish its influence from that of batch size. The total number of sample evaluations, however, varies across batch sizes.

## Results

### Effect of Bias

| Model | Without Bias | With Bias |
|---|---:|---:|
| Logistic Regression | 81.05% | 81.30% |
| Softmax Regression | 39.20% | 39.46% |

### Effect of Momentum

| Model | Without Momentum | With Momentum |
|---|---:|---:|
| Logistic Regression | 77.90% | 81.30% |
| Softmax Regression | 36.06% | 38.51% |

### Effect of Batch Size

| Batch Size | Standard Training | Fixed-Step Training |
|---:|---:|---:|
| 50 | 39.22% | 39.24% |
| 100 | 38.51% | 38.51% |
| 200 | 39.07% | 40.08% |

All reported values represent test classification accuracy from the recorded experiments.

### Key Findings

- Bias provides a small improvement in classification accuracy.
- Momentum improves convergence and classification performance within the same training duration measured in epochs.
- Batch size comparisons are influenced by the number of parameter updates.
- Under the fixed-step setting, a batch size of 200 achieves the highest observed multiclass test accuracy of 40.08%.
- Linear classifiers remain limited in their ability to capture spatial structures and complex visual features.

## Repository Structure

```text
CIFAR-10-Linear-Image-Classification/
├── logistic_regression.ipynb
├── softmax_regression.ipynb
├── logistic_regression_experiments.ipynb
├── softmax_regression_experiments.ipynb
└── README.md
```

## Requirements

- Python 3
- NumPy
- Matplotlib
- tqdm
- Jupyter Notebook

Install the required packages:

```bash
pip install numpy matplotlib tqdm notebook
```

## Usage

1. Download the CIFAR-10 Python dataset from the official website.
2. Package the `cifar-10-batches-py` directory as `cifar-10-python.zip`.
3. Place the ZIP file in the same directory as the notebooks.
4. Open the desired notebook and execute all cells.

The notebooks include training procedures, evaluation metrics, and visualizations.

## Technologies

Python · NumPy · Matplotlib · Jupyter Notebook · Machine Learning · Computer Vision

## Acknowledgments

This project was developed as part of a deep learning course using the provided notebook framework. The CIFAR-10 dataset was introduced by Alex Krizhevsky, Vinod Nair, and Geoffrey Hinton.

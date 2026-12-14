# XOR Neural Network from Scratch

A clean, self-contained implementation of a 2-layer Multi-Layer Perceptron (MLP) built from scratch using **NumPy** to solve the classic non-linear **XOR classification problem**, complete with training loss tracking and 2D decision boundary visualizations via **Matplotlib**.

---

## 📋 Overview

The XOR (Exclusive OR) logic gate is a foundational benchmark in machine learning because its truth table is **not linearly separable**—a single-layer perceptron cannot solve it. This project demonstrates how introducing a hidden layer with non-linear activation functions allows a neural network to warp the input space and learn a non-linear decision boundary.

### Key Highlights
* **Zero Deep Learning Frameworks:** Built purely with `NumPy` matrix operations to clearly illustrate forward propagation, loss computation, and manual backpropagation.
* **Fast Convergence:** Achieves near-zero Mean Squared Error (`~0.00011`) within 10,000 epochs using standard gradient descent.
* **Visual Diagnostics:** Generates side-by-side plots of the logarithmic training loss curve and the learned 2D probability contour map.

---

## 🧠 Network Architecture

The network follows a simple **`2 - 4 - 1`** feedforward topology:

* **Input Layer (`2` units):** Accepts binary coordinate pairs $(x_1, x_2) \in \{0, 1\}^2$.
* **Hidden Layer (`4` units):** Fully connected layer initialized with scaled Gaussian weights ($W_1 \sim \mathcal{N}(0, 0.5^2)$) and zero biases ($b_1 = \mathbf{0}$), followed by a **Sigmoid** activation function.
* **Output Layer (`1` unit):** Fully connected layer ($W_2 \sim \mathcal{N}(0, 0.5^2)$, $b_2 = 0$) with a **Sigmoid** activation function producing continuous predictions $\hat{y} \in (0, 1)$.

### Mathematical Formulation

1. **Activation Function (Sigmoid):**
   $$\sigma(z) = \frac{1}{1 + e^{-z}}, \qquad \sigma'(a) = a(1 - a)$$

2. **Forward Pass:**
   $$H = \sigma(X W_1 + b_1)$$
   $$\hat{y} = \sigma(H W_2 + b_2)$$

3. **Loss Function (Mean Squared Error):**
   $$\mathcal{L} = \frac{1}{N} \sum_{i=1}^{N} (\hat{y}_i - y_i)^2$$

4. **Backward Pass (Gradients):**
   $$\delta_{\text{out}} = (\hat{y} - y) \odot \sigma'(\hat{y})$$
   $$\nabla_{W_2} = H^\top \delta_{\text{out}}, \qquad \nabla_{b_2} = \sum \delta_{\text{out}}$$
   $$\delta_{\text{hidden}} = (\delta_{\text{out}} W_2^\top) \odot \sigma'(H)$$
   $$\nabla_{W_1} = X^\top \delta_{\text{hidden}}, \qquad \nabla_{b_1} = \sum \delta_{\text{hidden}}$$

---

## ⚙️ Hyperparameters

| Parameter | Value | Description |
| :--- | :--- | :--- |
| **Random Seed** | `42` | Ensures reproducible weight initialization |
| **Hidden Neurons** | `4` | Number of units in the hidden layer |
| **Activation** | `Sigmoid` | Applied to both hidden and output layers |
| **Loss Function** | `MSE` | Mean Squared Error |
| **Learning Rate** | `1.0` | Step size for batch gradient descent |
| **Epochs** | `10,000` | Total full-batch training iterations |

---

## 🚀 Getting Started

### Prerequisites
Ensure you have Python 3.7+ installed along with the required scientific libraries:

```bash
pip install numpy matplotlib jupyter
```

### Running the Notebook
1. Clone or download this repository containing `XOR_based_NN.ipynb`.
2. Launch Jupyter Notebook or open the file in VS Code / Google Colab:
   ```bash
   jupyter notebook XOR_based_NN.ipynb
   ```
3. Run all cells (`Kernel -> Restart & Run All`) to train the model and render the plots.

---

## 📊 Results & Visualizations

### Training Convergence
With a learning rate of `1.0` and seed `42`, the Mean Squared Error drops steadily across epochs:

```text
epoch     0  loss 0.25568
epoch  2000  loss 0.00101
epoch  4000  loss 0.00035
epoch  6000  loss 0.00021
epoch  8000  loss 0.00015
epoch 10000  loss 0.00011
```

### Final Truth Table Predictions
| Input $(x_1, x_2)$ | Target $(y)$ | Predicted $(\hat{y})$ | Rounded Class |
| :---: | :---: | :---: | :---: |
| `[0, 0]` | `0` | `0.012` | `0` |
| `[0, 1]` | `1` | `0.990` | `1` |
| `[1, 0]` | `1` | `0.990` | `1` |
| `[1, 1]` | `0` | `0.010` | `0` |

### Generated Plots
Running the notebook produces a two-panel figure:
1. **Training Loss (Left):** A log-scale curve illustrating smooth, monotonic error decay over 10,000 epochs.
2. **Learned Decision Boundary (Right):** A `200 × 200` meshgrid contour plot (`RdBu_r` colormap) showing how the network carves a diagonal band across the 2D plane (`p = 0.5` contour line in black) to separate `[0, 1]` and `[1, 0]` from `[0, 0]` and `[1, 1]`.

---

## 🛠️ Possible Extensions
* Swap **Mean Squared Error (MSE)** for **Binary Cross-Entropy (BCE)** loss to observe faster gradient convergence near saturated sigmoid regions.
* Experiment with **ReLU** or **Tanh** activations in the hidden layer.
* Generalize the script to solve other 2D non-linear datasets (e.g., concentric circles or two moons).
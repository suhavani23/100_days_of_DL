# 🧠 100 Days of Deep Learning

Welcome to **100 Days of Deep Learning**! This repository documents a structured, hands-on journey through Deep Learning fundamentals, mathematical derivations, custom implementations from scratch, real-world neural network architectures, and deep neural network regularization techniques backed by seminal research literature.
A structured, hands-on journey through Deep Learning fundamentals, from-scratch mathematical implementations, applied neural network models, and training/regularization diagnostics.

---

## 📌 Repository Roadmap
## 📌 Repository Structure

The repository is organized progressively—from fundamental computational units (Perceptrons) to deep multi-layer networks, backpropagation calculus from scratch, applied real-world models, and systematic solutions to classic neural network challenges (feature scaling, vanishing gradients, early stopping, and dropout).

```
100_days_of_DL/
│
├── 📂 Perceptron/                            # Foundations of Perceptrons & Single-Layer Units
│   ├── perceptron-demo.ipynb                 # Scikit-Learn Perceptron demo & decision boundary visualization
│   ├── perceptron-trick.ipynb                # Geometric Perceptron Trick implemented from scratch
│   ├── hinge-loss-perceptron.ipynb           # Perceptron loss function (Hinge loss) & gradient descent
│   ├── Problem_with_perceptron.ipynb         # Non-linear separability (XOR problem) & limitations
│   └── placement.csv                         # 2D classification dataset (CGPA, IQ, Placement)
├── 📂 Perceptron/                                  # Single-layer perceptron fundamentals
│   ├── perceptron-demo.ipynb                       # Scikit-Learn Perceptron & decision boundary plot
│   ├── perceptron-trick.ipynb                      # Perceptron update rule from scratch (NumPy)
│   ├── hinge-loss-perceptron.ipynb                 # Hinge loss formulation & gradient descent
│   ├── Problem_with_perceptron.ipynb               # Non-linear separability limits (XOR, circles)
│   └── placement.csv                               # 2D placement classification dataset
│
├── 📂 Solving Problems with NN/              # Regularization, Optimization & Training Diagnostics
│   ├── feature_scaling.ipynb                 # Impact of feature scaling on loss surfaces & gradient convergence
│   ├── vanishing_gradient.ipynb              # Visualizing & analyzing vanishing/exploding gradients in deep networks
│   ├── early_stopping.ipynb                  # Regularization via EarlyStopping & decision boundary analysis
│   ├── Social_Network_Ads.csv                # Dataset for feature scaling experimentation
│   └── 📂 Dropout/                           # Dropout regularization studies & visual experiments
│       ├── dropout_classification_example.ipynb # Classification decision boundary smoothing with Dropout
│       └── dropout_regression_notebook.ipynb    # Reducing overfitting in high-capacity regression networks
├── 📂 Solving Problems with NN/                    # Optimization, initialization & regularization
│   ├── feature_scaling.ipynb                       # Feature scaling impact on gradient convergence
│   ├── vanishing_gradient.ipynb                    # Vanishing/exploding gradients in deep networks
│   ├── early_stopping.ipynb                        # Overfitting prevention via EarlyStopping
│   ├── regularization_application.ipynb            # L1 kernel regularization & weight distribution analysis
│   ├── Social_Network_Ads.csv                      # Dataset for feature scaling experiments
│   ├── 📂 Dropout/
│   │   ├── dropout_classification_example.ipynb    # Decision boundary smoothing with Dropout
│   │   └── dropout_regression_notebook.ipynb       # Reducing overfitting in regression with Dropout
│   └── 📂 Weight initialisation/
│       ├── zero_initialization_relu.ipynb          # Constant (non-zero) initialization & symmetry issues
│       └── zero_initialization_sigmoid.ipynb       # Zero initialization & dead/symmetric neuron trap
│
├── 📂 models/                                # Applied Deep Learning & Neural Network Projects
│   ├── Churn_rate_prediction.ipynb           # Customer churn binary classification using Keras Sequential ANN
│   ├── Grad_pred_ANN.ipynb                   # Graduate university admission regression using ANN
│   ├── mnist_classification.ipynb            # Multi-class handwritten digit recognition on MNIST dataset
│   ├── Admission_Predict_Ver1.1.csv          # University admission dataset
│   └── Churn_Modelling.csv                   # Bank customer churn dataset
├── 📂 models/                                      # Applied Keras ANN projects
│   ├── Churn_rate_prediction.ipynb                 # Bank customer churn binary classification
│   ├── Grad_pred_ANN.ipynb                         # Graduate admission probability regression
│   ├── mnist_classification.ipynb                  # MNIST handwritten digit multi-class classification
│   ├── Admission_Predict_Ver1.1.csv                # Graduate admission dataset
│   └── Churn_Modelling.csv                         # Bank customer churn dataset
│
├── 📓 MLP_Notation.ipynb                     # Mathematical notations, dimensions & forward propagation theory
├── 📓 backpropagation_classification.ipynb   # Complete L-layer backpropagation for classification from scratch
├── 📓 backpropagation_regression.ipynb       # Complete L-layer backpropagation for regression from scratch
├── 📄 .gitignore                             # Git ignore rules for checkpoints & virtual environments
└── 📄 README.md                              # Repository documentation & research guide
├── 📓 MLP_Notation.ipynb                           # MLP math notation, matrix dimensions & depth vs. width
├── 📓 backpropagation_classification.ipynb         # L-layer backprop for binary classification (NumPy)
├── 📓 backpropagation_regression.ipynb             # L-layer backprop for regression (NumPy)
├── 📓 batch_norm_example.ipynb                     # Batch Normalization on concentric circles dataset
├── 📄 concertriccir2.csv                           # Concentric circles dataset for BatchNorm demo
├── 📄 .gitignore                                   # Git ignore rules
└── 📄 README.md                                    # Repository guide
```

---

## 🔬 Topics & Modules Covered
## 🔬 Topics Covered

### 1. Perceptron & Foundations of Neural Units (`/Perceptron`)
* **Perceptron Demo (`perceptron-demo.ipynb`)**:
  * Using `sklearn.linear_model.Perceptron` on campus placement data.
  * Plotting linear decision boundaries separating classes based on CGPA and test scores.
* **The Perceptron Trick (`perceptron-trick.ipynb`)**:
  * Pure Python/NumPy implementation of the perceptron update rule without black-box libraries.
  * Geometric intuition of shifting and rotating the decision boundary hyperplane using:
    $$W_{new} = W_{old} + \eta \cdot (y_i - \hat{y}_i) \cdot X_i$$
    $$b_{new} = b_{old} + \eta \cdot (y_i - \hat{y}_i)$$
* **Hinge Loss & Loss-based Formulation (`hinge-loss-perceptron.ipynb`)**:
  * Why step functions are non-differentiable and unsuitable for gradient-based optimization.
  * Formulating the Perceptron loss function:
    $$L(w, b) = -\sum_{i \in \mathcal{M}} y_i (w \cdot x_i + b)$$
  * Minimizing the loss via Batch and Stochastic Gradient Descent.
* **Limitations of Single-Layer Perceptrons (`Problem_with_perceptron.ipynb`)**:
  * Linear separability constraints: why single-layer perceptrons fail on non-linear datasets (e.g., XOR gate, concentric circles).
  * The necessity of Multi-Layer Perceptrons (MLP) and non-linear activation functions.
### 1. Perceptron Foundations (`/Perceptron`)
* **`perceptron-demo.ipynb`**: `sklearn.linear_model.Perceptron` on placement data with linear decision boundary visualization.
* **`perceptron-trick.ipynb`**: Pure NumPy implementation of the geometric perceptron update rule.
* **`hinge-loss-perceptron.ipynb`**: Differentiable Hinge loss formulation optimized via gradient descent.
* **`Problem_with_perceptron.ipynb`**: Why single-layer perceptrons fail on non-linear data (XOR/concentric patterns), motivating MLPs.

---
### 2. MLP & Backpropagation from Scratch
* **`MLP_Notation.ipynb`**: Layer indexing, weight/bias matrix dimensions, vectorized forward pass, and architecture trade-offs.
* **`backpropagation_classification.ipynb`**: Manual NumPy forward/backward pass with Binary Cross-Entropy loss.
* **`backpropagation_regression.ipynb`**: Manual NumPy forward/backward pass with linear output and MSE loss.

### 2. Multi-Layer Perceptron (MLP) Architecture (`MLP_Notation.ipynb`)
* **Standard Mathematical Notation**:
  * Layer indexing: $l \in \{1, 2, \dots, L\}$.
  * Weight matrices $W^{[l]}$ and bias vectors $b^{[l]}$.
  * Pre-activation linear combination: $Z^{[l]} = W^{[l]} A^{[l-1]} + b^{[l]}$.
  * Post-activation non-linear output: $A^{[l]} = \sigma(Z^{[l]})$.
* **Matrix Dimension Conventions**:
  * Rigorous dimensional consistency checks for batch vectorized computations:
    $$\text{dim}(W^{[l]}) = (n^{[l]}, n^{[l-1]}), \quad \text{dim}(b^{[l]}) = (n^{[l]}, 1)$$
* **Architectural Trade-offs**:
  * Network depth vs. width: capacity, representational power, and the Universal Approximation Theorem.
### 3. Solving Problems with Neural Networks (`/Solving Problems with NN` & Root)
* **`feature_scaling.ipynb`**: Standardizing inputs (`StandardScaler`) on `Social_Network_Ads.csv` to eliminate elongated loss contours and stabilize convergence.
* **`vanishing_gradient.ipynb`**: Diagnosing saturating activations (Sigmoid/Tanh) causing shrinking early-layer gradients, and fixes like ReLU and proper weight initialization.
* **`Weight initialisation/`**: Demonstrating why zero (`zero_initialization_sigmoid.ipynb`) and uniform constant (`zero_initialization_relu.ipynb`) initializations prevent symmetry breaking and stall learning.
* **`early_stopping.ipynb`**: Using `EarlyStopping` (`patience=20`, `restore_best_weights=True`) on `make_circles` to stop training before memorizing noise.
* **`regularization_application.ipynb`**: Applying L1 regularization (`kernel_regularizer=l1(0.001)`) on `make_moons` and comparing weight distributions and decision boundaries.
* **`Dropout/`**: Applying `Dropout` in classification (`Dropout(0.5)`) and regression (`Dropout(0.2)`) to smooth decision boundaries and reduce test error.
* **`batch_norm_example.ipynb`**: Comparing standard vs. `BatchNormalization` layers on `concertriccir2.csv`, showing faster, higher validation accuracy.

---
### 4. Applied ANN Projects (`/models`)
* **`Churn_rate_prediction.ipynb`**: Binary classification on `Churn_Modelling.csv` with One-Hot Encoding, `StandardScaler`, and a Keras `Sequential` ANN.
* **`Grad_pred_ANN.ipynb`**: Regression on `Admission_Predict_Ver1.1.csv` using `MinMaxScaler` and a multi-layer ANN.
* **`mnist_classification.ipynb`**: Multi-class image classification on MNIST (`Flatten`, ReLU `Dense` layers, Softmax, `sparse_categorical_crossentropy`).

### 3. Backpropagation from Scratch
Full manual implementation of forward propagation, loss computation, and backpropagation via the chain rule using only **NumPy**:
* **Binary Classification (`backpropagation_classification.ipynb`)**:
  * Forward pass with arbitrary layer dimensions.
  * Binary Cross-Entropy (Log Loss) computation:
    $$\mathcal{L} = -\frac{1}{m} \sum_{i=1}^{m} \left[ y^{(i)} \log(a^{[L](i)}) + (1 - y^{(i)}) \log(1 - a^{[L](i)}) \right]$$
  * Backward pass calculating gradients $dW^{[l]}$, $db^{[l]}$, and $dA^{[l-1]}$ layer-by-layer.
* **Regression (`backpropagation_regression.ipynb`)**:
  * Linear activation in the final layer for continuous value estimation.
  * Mean Squared Error (MSE) loss and derivative propagation through hidden layers.
  * Gradient descent parameter updates with variable learning rates.

---

### 4. Solving Problems with Neural Networks (`/Solving Problems with NN`)
Practical investigations into failure modes, optimization roadblocks, and regularization techniques in modern deep learning:
## 📄 Papers Referred

* **Feature Scaling (`feature_scaling.ipynb`)**:
  * **Dataset**: `Social_Network_Ads.csv` (features: `Age` vs. `EstimatedSalary` spanning vastly different numeric scales).
  * **Loss Surface Dynamics**: Unscaled inputs create highly eccentric, elongated elliptical contours causing gradient descent to oscillate wildly and converge slowly.
  * **Standardization**: Applying `StandardScaler` yields spherical loss contours, enabling faster, smoother, and more stable convergence.
* [**Dropout: A Simple Way to Prevent Neural Networks from Overfitting**](https://jmlr.org/papers/volume15/srivastava14a/srivastava14a.pdf) *(Srivastava et al., JMLR 2014)* — Introduces randomly dropping units during training to break neuron co-adaptation and approximate an exponential ensemble of thinned networks.

* **Vanishing & Exploding Gradients (`vanishing_gradient.ipynb`)**:
  * Understanding why deep neural networks fail to train when using saturating activation functions (Sigmoid, Tanh).
  * Mathematical derivation of how repeated multiplications of derivatives $< 1$ cause early layer gradients to shrink exponentially:
    $$\frac{\partial \mathcal{L}}{\partial W^{[1]}} = \frac{\partial \mathcal{L}}{\partial A^{[L]}} \cdot \prod_{k=2}^{L} \left( \frac{\partial A^{[k]}}{\partial Z^{[k]}} W^{[k]} \right) \cdot \frac{\partial Z^{[1]}}{\partial W^{[1]}}$$
  * Layer-by-layer weight tracking and gradient inspection across training epochs.
  * Solutions: Modern non-saturating activations (ReLU, Leaky ReLU) and proper weight initialization strategies (He, Xavier/Glorot).

* **Early Stopping (`early_stopping.ipynb`)**:
  * Overfitting diagnostics on non-linear synthetic data (`make_circles`).
  * Utilizing `tf.keras.callbacks.EarlyStopping` with `monitor='val_loss'`, `patience=20`, and `restore_best_weights=True`.
  * Visualizing decision boundaries with `mlxtend`: showing how early stopping prevents the network from learning convoluted, high-variance decision boundaries that memorize training noise.

* **Dropout Regularization (`/Dropout`)**:
  * **Classification (`dropout_classification_example.ipynb`)**:
    * Comparing baseline overfitted models against models regularized with `Dropout(0.5)`.
    * Visualizing decision boundary smoothing via `mlxtend.plotting.plot_decision_regions`.
  * **Regression (`dropout_regression_notebook.ipynb`)**:
    * Demonstrating how `Dropout(0.2)` dampens overfitting on noisy continuous functions, significantly lowering test MSE.

---

### 5. Applied Projects & Framework Architectures (`/models`)
* **Bank Customer Churn Prediction (`Churn_rate_prediction.ipynb`)**:
  * **Dataset**: `Churn_Modelling.csv` (10,000 customer records).
  * **Preprocessing Pipeline**: Handling high-cardinality categorical features (One-Hot Encoding `Geography`, Label Encoding `Gender`), feature scaling with `StandardScaler`.
  * **Model Architecture**: Deep Artificial Neural Network built with `tensorflow.keras.Sequential` and `Dense` layers.
  * **Evaluation**: Accuracy, ROC-AUC, and loss curves analysis across epochs.
* **Graduate Admissions Prediction (`Grad_pred_ANN.ipynb`)**:
  * **Dataset**: `Admission_Predict_Ver1.1.csv`.
  * **Task**: Regression predicting continuous university admission probability from GRE score, TOEFL score, university rating, SOP, LOR, CGPA, and research experience.
  * **Pipeline**: Feature normalization with `MinMaxScaler`, multi-layer regression ANN, and performance tracking (MSE/MAE).
* **Handwritten Digit Classification (`mnist_classification.ipynb`)**:
  * **Dataset**: Classic MNIST handwritten digits (70,000 $28 \times 28$ grayscale images).
  * **Architecture**: Input `Flatten` layer followed by hidden `Dense` layers with ReLU activations, and output `Dense` layer with Softmax.
  * **Optimization**: `sparse_categorical_crossentropy` loss with Adam optimizer, validation monitoring, and interactive test prediction visualizations.
## 🛠️ Tech Stack & Setup

---
* **Stack**: Python 3.10+, TensorFlow / Keras, NumPy, Pandas, Scikit-Learn, Matplotlib, Seaborn, `mlxtend`

## 📄 Key Research Literature & References

### 📖 Dropout: A Simple Way to Prevent Neural Networks from Overfitting
* **Authors**: Nitish Srivastava, Geoffrey Hinton, Alex Krizhevsky, Ilya Sutskever, Ruslan Salakhutdinov
* **Published in**: *Journal of Machine Learning Research (JMLR)*, 15(56):1929−1958, 2014
* **Paper Link**: [https://jmlr.org/papers/volume15/srivastava14a/srivastava14a.pdf](https://jmlr.org/papers/volume15/srivastava14a/srivastava14a.pdf)

#### Key Insights & Theoretical Foundations from the Paper:
1. **The Problem of Co-adaptation**:
   * In standard feedforward networks, gradient descent often makes hidden units develop complex mutual dependencies ("co-adaptations") where one unit learns to correct the errors of others.
   * These brittle co-adaptations do not generalize to unseen test data, leading to severe overfitting.
2. **The Biological Analogy (Sexual Reproduction)**:
   * Sexual reproduction creates robust organisms by shuffling genes, preventing genes from depending too closely on other specific genes. Dropout mimics this by forcing each hidden unit to learn useful representations independently and in combination with random subsets of other units.
3. **Extreme Ensemble Interpretation**:
   * Applying dropout to a network with $n$ units is equivalent to sampling from an ensemble of $2^n$ distinct thinned subnetworks with extensively shared parameters.
   * At test time, instead of averaging predictions from $2^n$ models, we use a single un-thinned network with scaled weights—which efficiently approximates the geometric mean of the ensemble predictions.
4. **Inverted Dropout Formulation**:
   * While the original paper scaled weights at test time ($W_{\text{test}} = p \cdot W$), modern deep learning frameworks (TensorFlow/Keras, PyTorch) employ **Inverted Dropout** during training:
     $$\widetilde{h} = \frac{h \odot r}{1 - p}, \quad r \sim \text{Bernoulli}(1 - p)$$
     where $p$ is the dropout rate and $r$ is a binary mask. Scaling by $\frac{1}{1 - p}$ during training ensures the expected value $\mathbb{E}[\widetilde{h}] = h$, requiring **zero computational overhead or weight adjustment during inference**.

---

## 🛠️ Tech Stack & Tools

* **Core Language**: Python 3.10+
* **Deep Learning Frameworks**: TensorFlow 2.x, Keras
* **Scientific Computing & Data**: NumPy, Pandas, Scikit-Learn
* **Visualization & Diagnostics**: Matplotlib, Seaborn, `mlxtend` (decision regions)
* **Interactive Environment**: Jupyter Notebooks / VS Code

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/suhavani23/100_days_of_DL.git
cd 100_days_of_DL
```

### 2. Set Up a Virtual Environment
```bash
# On Windows
python -m venv venv
.\venv\Scripts\activate

# On macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow mlxtend jupyter
```

### 4. Launch Jupyter Notebook
```bash
jupyter notebook
```

---

## 📈 Learning Highlights & Key Takeaways

1. **Math First, Code Second**: Deriving backpropagation, gradient calculations, and loss formulations by hand deepens understanding before leveraging high-level `keras` abstractions.
2. **Input Hygiene Matters**: Features spanning different scales distort optimization landscapes; standardization is non-negotiable for stable gradient descent.
3. **Regularization Over Capacity Reduction**: Large, high-capacity networks regularized with **Dropout** and **Early Stopping** generalize significantly better than artificially restricted small networks.
4. **The Power of Theory**: Reading foundational papers (such as Srivastava et al., 2014) illuminates *why* techniques like dropout function as implicit model ensembling rather than just heuristic tricks.

---

## 👤 Author

* **Suhavani** - [GitHub (@suhavani23)](https://github.com/suhavani23)

⭐ If you find this repository helpful in your Deep Learning journey, feel free to star the repo!
* **Suhavani** — [GitHub (@suhavani23)](https://github.com/suhavani23)

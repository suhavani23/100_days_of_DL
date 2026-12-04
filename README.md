# 🧠 100 Days of Deep Learning

A structured, hands-on journey through Deep Learning fundamentals, from-scratch mathematical implementations, applied neural network models, and training/regularization diagnostics.

---

## 📌 Repository Structure

```
100_days_of_DL/
│
├── 📂 Perceptron/                                  # Single-layer perceptron fundamentals
│   ├── perceptron-demo.ipynb                       # Scikit-Learn Perceptron & decision boundary plot
│   ├── perceptron-trick.ipynb                      # Perceptron update rule from scratch (NumPy)
│   ├── hinge-loss-perceptron.ipynb                 # Hinge loss formulation & gradient descent
│   ├── Problem_with_perceptron.ipynb               # Non-linear separability limits (XOR, circles)
│   └── placement.csv                               # 2D placement classification dataset
│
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
├── 📂 models/                                      # Applied Keras ANN projects
│   ├── Churn_rate_prediction.ipynb                 # Bank customer churn binary classification
│   ├── Grad_pred_ANN.ipynb                         # Graduate admission probability regression
│   ├── mnist_classification.ipynb                  # MNIST handwritten digit multi-class classification
│   ├── Admission_Predict_Ver1.1.csv                # Graduate admission dataset
│   └── Churn_Modelling.csv                         # Bank customer churn dataset
│
├── 📓 MLP_Notation.ipynb                           # MLP math notation, matrix dimensions & depth vs. width
├── 📓 backpropagation_classification.ipynb         # L-layer backprop for binary classification (NumPy)
├── 📓 backpropagation_regression.ipynb             # L-layer backprop for regression (NumPy)
├── 📓 batch_norm_example.ipynb                     # Batch Normalization on concentric circles dataset
├── 📄 concertriccir2.csv                           # Concentric circles dataset for BatchNorm demo
├── 📄 .gitignore                                   # Git ignore rules
└── 📄 README.md                                    # Repository guide
```

---

## 🔬 Topics Covered

### 1. Perceptron Foundations (`/Perceptron`)
* **`perceptron-demo.ipynb`**: `sklearn.linear_model.Perceptron` on placement data with linear decision boundary visualization.
* **`perceptron-trick.ipynb`**: Pure NumPy implementation of the geometric perceptron update rule.
* **`hinge-loss-perceptron.ipynb`**: Differentiable Hinge loss formulation optimized via gradient descent.
* **`Problem_with_perceptron.ipynb`**: Why single-layer perceptrons fail on non-linear data (XOR/concentric patterns), motivating MLPs.

### 2. MLP & Backpropagation from Scratch
* **`MLP_Notation.ipynb`**: Layer indexing, weight/bias matrix dimensions, vectorized forward pass, and architecture trade-offs.
* **`backpropagation_classification.ipynb`**: Manual NumPy forward/backward pass with Binary Cross-Entropy loss.
* **`backpropagation_regression.ipynb`**: Manual NumPy forward/backward pass with linear output and MSE loss.

### 3. Solving Problems with Neural Networks (`/Solving Problems with NN` & Root)
* **`feature_scaling.ipynb`**: Standardizing inputs (`StandardScaler`) on `Social_Network_Ads.csv` to eliminate elongated loss contours and stabilize convergence.
* **`vanishing_gradient.ipynb`**: Diagnosing saturating activations (Sigmoid/Tanh) causing shrinking early-layer gradients, and fixes like ReLU and proper weight initialization.
* **`Weight initialisation/`**: Demonstrating why zero (`zero_initialization_sigmoid.ipynb`) and uniform constant (`zero_initialization_relu.ipynb`) initializations prevent symmetry breaking and stall learning.
* **`early_stopping.ipynb`**: Using `EarlyStopping` (`patience=20`, `restore_best_weights=True`) on `make_circles` to stop training before memorizing noise.
* **`regularization_application.ipynb`**: Applying L1 regularization (`kernel_regularizer=l1(0.001)`) on `make_moons` and comparing weight distributions and decision boundaries.
* **`Dropout/`**: Applying `Dropout` in classification (`Dropout(0.5)`) and regression (`Dropout(0.2)`) to smooth decision boundaries and reduce test error.
* **`batch_norm_example.ipynb`**: Comparing standard vs. `BatchNormalization` layers on `concertriccir2.csv`, showing faster, higher validation accuracy.

### 4. Applied ANN Projects (`/models`)
* **`Churn_rate_prediction.ipynb`**: Binary classification on `Churn_Modelling.csv` with One-Hot Encoding, `StandardScaler`, and a Keras `Sequential` ANN.
* **`Grad_pred_ANN.ipynb`**: Regression on `Admission_Predict_Ver1.1.csv` using `MinMaxScaler` and a multi-layer ANN.
* **`mnist_classification.ipynb`**: Multi-class image classification on MNIST (`Flatten`, ReLU `Dense` layers, Softmax, `sparse_categorical_crossentropy`).

---

## 📄 Papers Referred

* [**Dropout: A Simple Way to Prevent Neural Networks from Overfitting**](https://jmlr.org/papers/volume15/srivastava14a/srivastava14a.pdf) *(Srivastava et al., JMLR 2014)* — Introduces randomly dropping units during training to break neuron co-adaptation and approximate an exponential ensemble of thinned networks.

---

## 🛠️ Tech Stack & Setup

* **Stack**: Python 3.10+, TensorFlow / Keras, NumPy, Pandas, Scikit-Learn, Matplotlib, Seaborn, `mlxtend`

```bash
git clone https://github.com/suhavani23/100_days_of_DL.git
cd 100_days_of_DL
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow mlxtend jupyter
jupyter notebook
```

---

## 👤 Author

* **Suhavani** — [GitHub (@suhavani23)](https://github.com/suhavani23)

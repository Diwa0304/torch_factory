# torch_factory

A repository with custom code and understanding of different DL architectures using pytorch, enabling reproducibility.


## Feed Forward Neural Networks (FNN)

### 🔹 Architectural Components

| **Component** | **Description** |
|----------|-------------|
| Input Layer | Receives raw feature vectors. |
| Hidden Layers | One or more fully connected layers. |
| Output Layer | Produces final predictions. |
| Weights & Biases | Trainable parameters of the network. |
| Initialization | Xavier, He — prevents vanishing/exploding gradients. |
| Pre‑activation | Affine transform \(z = Wx + b\). |
| Activation  | Introduces nonlinearity. |
| Connections | Dense or sparse connectivity. |
| Dropout | Drop weights to preent overfitting. |

---

### 🔹 Training Components

| **Aspect** | **Description** |
|--------|-------------|
| Loss + Backprop | Defines objective and computes gradients. |
| Regularization | Dropout, weight decay — reduces overfitting. |
| Batch size & data shuffling | mini-batches, shuffling for training |
| epochs | number of training loops |
| Learning Rate | Controls step size during optimization. |
| Optimizer | Updates parameters using gradients. |
| Normalization | BatchNorm, LayerNorm — stabilizes gradients. |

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

## Recurrent Neural Networks (RNN)

### 🔹 Architectural Components

RNN includes every architectural components necessary for a FNN, and has a few extra components with it.
The new components needed for RNN are given below.

| **Component** | **Description** |
|----------|-------------|
| recurrency layers | The layers where recurrent connection to be added |
| recurrent_weight_initialization | The initialization for the weights in recurrent connections |
| return all states | We can opt to return only the last state or return all states. |
| pre-activation | Uses different pre-activation for recurrence layers. \(z = U*Xt + W*ht-1 + B\) |


* Xavier or orthogonal initialization is recommended for the recurrent connection weights.
* Tanh, ReLU and Leaky ReLU activations are recommended.


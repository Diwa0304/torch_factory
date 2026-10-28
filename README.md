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

### Bi-directional RNN

Same architecture and training components as a RNN. Bidirectional RNN processes sequential data using
both past and future context. 

The structure consists of 2 RNNs where one RNN handles data in past to future order, and the other RNN handles
data in future to past order

The output from both the RNNs are then taken  and concatenated at each time step and returned. The function allows user to choose
either to concatenate and return the output or return the added matrices.

## Long-short term memory (LSTM)

**Accepts dictionary of arguments for construction of the FNN.**

LSTM is an improved version of a RNN designed to capture long-term dependencies in sequential data. 
RNN struggles to learn long term memories due to the problems of vanishing or exploding gradients. LSTM 
handles that problem by introducing new components called gates.

### Gates in LSTM
1. Input Gate: Decides which new information should be added to the memory cell
2. Forget Gate: Determines which information should be removed from the memory cell
3. Output Gate: Controls which information from the memory cell is passed to the next hidden state and output

### bi-directional LSTM

Implementation same as the bi-directional RNN. Here the data is sent into a forward LSTM and the reversed data through 
the backward LSTM. 

The output can be returned either concatenated for user analysis or added and returned.

### Stacked LSTM

LSTMs stacked up, the inputs are passed layer by layer, each layer's output acts as the input for the next layers.

**A new optional argument *bidirectional : bool* for deciding the direction of the input**

If bidirectional = True alternating layers act in opposite direction (from time step t to 1)

## Gated Recurrent Units (GRU)

GRU is a type of RNN, and a simplified version of the LSTM.
- It reduces the complexity of the LSTM, and has 25% lesser parameters than LSTM making it efficient.
- It consists of two gates - reset gate and update gate.
- update gate - decides how much information from the previous hidden state to be retained for the next time step.
- reset gate - determine how much of the past hidden states to be forgotten.

The class uses same arguments as the LSTM for both constructor and the forward methods. 

The GRU can also be implemented in bidirectional and stacked layers like LSTM. It takes same arguments 
as the bidirectioanl LSTM and stacked LSTM.

The code for Bidirectional GRU and Stacked GRU is also implemented.
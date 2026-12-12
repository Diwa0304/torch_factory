import torch
from fnn import CustomFNN
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from utils import InitializationMap, generate_sparse_mask


class CustomRNN(CustomFNN):
    """
    A customizable feedforward neural network for tabular data.

        Parameters:
        ----------
        inherits all parameters from CustomFNN and adds the following:
        ----------

        recurrency_layers : List[int] | Set[int]
            List or set of layer indices where recurrent connections should be applied.indexing starts
            from  0 for 1st layer and goes up to total_layers - 2 for the last hidden layer. Recurrence
            cannot be applied to the output layer.

        recurrent_weight_initialization : str | None, optional
            Name of the weight initialization method to be used for the recurrent connections.
            If None, default PyTorch initialization will be used. You can specify initialization methods
            by their names (e.g., "orthogonal", "xavier_uniform", "xavier_normal")

    """

    def __init__(
        self,
        recurrency_layers: list[int] | set[int],
        total_layers: int,
        layer_dimensions: list[int],
        activations: list[str | nn.Module],
        recurrent_weight_initialization: str | None = None,
        dropout: list[float] | None = None,
        sparsity: list[float] | None = None,
        initialization: str | None = None,
    ):
        super().__init__(
            total_layers=total_layers,
            layer_dimensions=layer_dimensions,
            activations=activations,
            dropout=dropout,
            sparsity=sparsity,
            initialization=initialization,
        )

        self.input_dim = layer_dimensions[0]
        self.output_dim = layer_dimensions[-1]

        if not recurrency_layers:
            raise ValueError("At least one recurrent layer must be specified.")

        if not all(isinstance(i, int) and 0 <= i < self.num_blocks - 1 for i in recurrency_layers):
            raise ValueError("Invalid recurrent layer indices.")

        assert max(recurrency_layers) < self.num_blocks - 1, (
            "recurrency layers must be less than the num_blocks - 1"
        )
        assert min(recurrency_layers) >= 0, "recurrency layers must be greater than or equal to 0."

        self.recurrency_layers = set(recurrency_layers)

        assert all(0 <= i < self.num_blocks - 1 for i in self.recurrency_layers), (
            "Recurrency can only be applied to hidden layers."
        )

        self.recurrent_init_fn = (
            InitializationMap.get(recurrent_weight_initialization)
            if recurrent_weight_initialization
            else None
        )

        self.recurrency_projections = nn.ModuleList([None] * self.num_blocks)

        for i in self.recurrency_layers:
            recurrent_layer = nn.Linear(
                self.layer_dimensions[i + 1], self.layer_dimensions[i], bias=True
            )
            if self.recurrent_init_fn:
                self.recurrent_init_fn(recurrent_layer.weight)
                if recurrent_layer.bias is not None:
                    nn.init.zeros_(recurrent_layer.bias)

            self.recurrency_projections[i] = recurrent_layer

            if sparsity is not None and sparsity[i] > 0:
                recurrence_mask = generate_sparse_mask(
                    layer_dimensions[i + 1], layer_dimensions[i], sparsity[i]
                )
                self.register_buffer(f"recurrence_mask_{i}", recurrence_mask)
            else:
                setattr(self, f"recurrence_mask_{i}", None)

    def _compute_recurrent_projection(self, i: int, h_prev: dict[int, torch.Tensor]):
        recurrency_proj = self.recurrency_projections[i]
        recurrence_mask = getattr(self, f"recurrence_mask_{i}", None)

        h_prev_i = h_prev[i]

        if recurrence_mask is not None:
            w_h_proj = recurrency_proj.weight * recurrence_mask

            return nn.functional.linear(h_prev_i, w_h_proj, recurrency_proj.bias)

        return recurrency_proj(h_prev_i)

    def _compute_block_feedforward(self, i, x_t: torch.Tensor, h_proj: torch.Tensor | None):

        if h_proj is not None:
            x_t = x_t + h_proj

        mask = getattr(self, f"mask_{i}", None)

        if mask is not None:
            w = self.layers[i].weight * mask
            return nn.functional.linear(x_t, w, self.layers[i].bias)

        return self.layers[i](x_t)

    def _forward_single_step(self, x_t: torch.Tensor, h_prev: dict[int, torch.Tensor]):

        new_states = {}

        for i in range(self.num_blocks):
            h_proj = None

            if i in self.recurrency_layers:
                h_proj = self._compute_recurrent_projection(i, h_prev)

            x_t = self._compute_block_feedforward(i, x_t, h_proj)

            x_t = self.activations[i](x_t)
            x_t = self.dropouts[i](x_t)

            if i in self.recurrency_layers:
                new_states[i] = x_t

        return x_t, new_states

    def forward(self, x: torch.Tensor, states: dict[int, torch.Tensor] | None = None):

        batch_size, seq_len, _ = x.shape

        if states is None:
            h_prev = {
                i: x.new_zeros(batch_size, self.layer_dimensions[i + 1])
                for i in self.recurrency_layers
            }
        else:
            expected_keys = self.recurrency_layers

            assert set(states.keys()) == expected_keys, (
                f"Expected state keys {expected_keys}, received {set(states.keys())}"
            )

            h_prev = {}

            for i in self.recurrency_layers:
                state = states[i]

                expected_shape = (batch_size, self.layer_dimensions[i + 1])

                assert state.shape == expected_shape, (
                    f"State for layer {i} must have shape {expected_shape}, got {state.shape}"
                )

                h_prev[i] = state.to(device=x.device, dtype=x.dtype)

        outputs = []

        for t in range(seq_len):
            x_t = x[:, t, :]

            current_output, new_states = self._forward_single_step(x_t, h_prev)
            h_prev = new_states

            outputs.append(current_output)

        return torch.stack(outputs, dim=1), h_prev

    @property
    def input_dimension(self) -> int:
        return self.input_dim

    @property
    def output_dimension(self) -> int:
        return self.output_dim


####################################################################################################################################################################
# ------------------------------------------------------------------------------------------------------------------------------------------------------------------
# TRAINING AND EVALUATION FUNCTIONS
# ------------------------------------------------------------------------------------------------------------------------------------------------------------------
####################################################################################################################################################################


def train_custom_rnn(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    running_loss = 0.0

    for x_batch, y_batch in dataloader:
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)

        optimizer.zero_grad()

        outputs = model(x_batch)

        if outputs.dim() == 3 and y_batch.dim() == 2:
            y_batch_expanded = y_batch.unsqueeze(1).expand_as(outputs)
            loss = criterion(outputs, y_batch_expanded)
        else:
            loss = criterion(outputs, y_batch)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        if hasattr(model, "enforce_sparsity"):
            model.enforce_sparsity()

        running_loss += loss.item() * x_batch.size(0)

    epoch_loss = running_loss / len(dataloader.dataset)
    return epoch_loss


@torch.no_grad()
def evaluate_custom_rnn(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    running_loss = 0.0

    for x_batch, y_batch in dataloader:
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)

        outputs = model(x_batch)

        if outputs.dim() == 3 and y_batch.dim() == 2:
            y_batch_expanded = y_batch.unsqueeze(1).expand_as(outputs)
            loss = criterion(outputs, y_batch_expanded)
        else:
            loss = criterion(outputs, y_batch)

        running_loss += loss.item() * x_batch.size(0)

    eval_loss = running_loss / len(dataloader.dataset)
    return eval_loss


def fit_custom_rnn(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    epochs: int,
    device: torch.device | None = None,
) -> tuple[list[float], list[float | None]]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)

    train_losses = []
    val_losses = []

    for epoch in range(epochs):
        train_loss = train_custom_rnn(model, train_loader, criterion, optimizer, device)
        val_loss = (
            evaluate_custom_rnn(model, val_loader, criterion, device)
            if val_loader is not None
            else None
        )

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        val_str = f", Val Loss: {val_loss:.4f}" if val_loss is not None else ""
        print(f"Epoch [{epoch + 1}/{epochs}], Train Loss: {train_loss:.4f}{val_str}")

    return train_losses, val_losses


if __name__ == "__main__":
    num_samples = 200
    seq_len = 5
    input_dim = 10

    X = torch.randn(num_samples, seq_len, input_dim)
    y = torch.randint(0, 2, (num_samples, 1)).float()

    dataset = TensorDataset(X, y)
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True)

    rnn = CustomRNN(
        recurrency_layers=[0],
        total_layers=3,
        layer_dimensions=[10, 16, 1],
        activations=["relu", "identity"],
        recurrent_weight_initialization="orthogonal",
        dropout=[0.1, 0.0],
        sparsity=[0.5, 0.0],
        initialization="kaiming_uniform",
    )

    opt = torch.optim.Adam(rnn.parameters(), lr=0.01)
    crit = nn.BCEWithLogitsLoss()

    print("Testing CustomRNN training execution...")

    history = fit_custom_rnn(
        rnn, train_loader, val_loader=None, criterion=crit, optimizer=opt, epochs=5
    )

    print("Training finished successfully! Loss history:", history[0])


###########################################################################################################################################################################
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------
# RNN Using Pytorch
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------
###########################################################################################################################################################################

rnn = nn.RNN(
    input_size=10,
    hidden_size=16,
    num_layers=4,
    nonlinearity="tanh",
    bias=True,  # is batch the first dimension of the data? (batch, seq_len, feature)
    dropout=0.0,  # can be set to enable dropout
    bidirectional=False,  # if you need a bidirectional RNN, set this to True - if set true, the total layers will be doubled, and the output will be concatenated from both directions
    # device = "cuda" if torch.cuda.is_available() else "cpu", # set to any device you need
    # dtype = torch.float32 # necessary to set desired precision
)

## below is referenced from pytorch official website

params = dict(rnn.named_parameters())


def forward(x, hx=None, batch_first=False):
    if batch_first:
        x = x.transpose(0, 1)
    seq_len, batch_size, _ = x.size()
    if hx is None:
        hx = torch.zeros(rnn.num_layers, batch_size, rnn.hidden_size)
    h_t_minus_1 = hx.clone()
    h_t = hx.clone()
    output = []
    for t in range(seq_len):
        for layer in range(rnn.num_layers):
            input_t = x[t] if layer == 0 else h_t[layer - 1]
            h_t[layer] = torch.tanh(
                input_t @ params[f"weight_ih_l{layer}"].T
                + h_t_minus_1[layer] @ params[f"weight_hh_l{layer}"].T
                + params[f"bias_hh_l{layer}"]
                + params[f"bias_ih_l{layer}"]
            )
        output.append(h_t[-1].clone())
        h_t_minus_1 = h_t.clone()
    output = torch.stack(output)
    if batch_first:
        output = output.transpose(0, 1)
    return output, h_t

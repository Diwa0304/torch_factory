import copy
import logging

import torch
import torch.nn.functional as F
from fnn import CustomFNN
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


class CustomGRU(nn.Module):
    def __init__(self, input_dim: int, fnn_kwargs: dict, hidden_state_dim: int | None = None):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = fnn_kwargs["layer_dimensions"][-1]

        compulsory = ["total_layers", "layer_dimensions", "activations"]
        if not all(k in fnn_kwargs for k in compulsory):
            raise ValueError(f"fnn_kwargs must contain the following keys: {compulsory}")

        assert input_dim == fnn_kwargs["layer_dimensions"][0], (
            "input_dim must be equal to the first element of layer_dimensions"
        )

        if hidden_state_dim is None:
            logger.warning(
                "hidden state dimension is not provided. Using output dimension as the hidden state dimension."
            )

        self.hidden_state_dim = (
            hidden_state_dim if hidden_state_dim is not None else fnn_kwargs["layer_dimensions"][-1]
        )

        assert (
            self.hidden_state_dim == fnn_kwargs["layer_dimensions"][-1]
        ), """The output dimension must be same as the hidden state dimension. Please ensure that the 
            last element of the layer_dimensions is equal to the desirable hidden state dimension"""

        x_kwargs = copy.deepcopy(fnn_kwargs)
        h_kwargs = copy.deepcopy(fnn_kwargs)
        h_kwargs["layer_dimensions"][0] = self.hidden_state_dim

        self.gates = ["reset", "update_gate", "candidate"]

        self.xt_fnn = nn.ModuleDict({gate: CustomFNN(**x_kwargs) for gate in self.gates})

        self.ht_fnn = nn.ModuleDict({gate: CustomFNN(**h_kwargs) for gate in self.gates})

    def forward(self, x_seq: torch.Tensor, states=None):
        if x_seq.ndim == 1:
            raise ValueError("Expecting data dimension - (Batch size, Seq len, input dimension)")

        if x_seq.ndim == 2:
            x_seq = x_seq.unsqueeze(1)

        batch_size, seq_len, _ = x_seq.size()

        if states is None:
            h_prev = torch.zeros(batch_size, self.hidden_state_dim, device=x_seq.device)
        else:
            h_prev = states

        layer_outputs = []

        for t in range(seq_len):
            x_t = x_seq[:, t, :]

            xt_r = self.xt_fnn["reset"](x_t)
            ht_r = self.ht_fnn["reset"](h_prev)
            r_t = F.sigmoid(xt_r + ht_r)

            xt_z = self.xt_fnn["update_gate"](x_t)
            ht_z = self.ht_fnn["update_gate"](h_prev)
            z_t = F.sigmoid(xt_z + ht_z)

            xt_c = self.xt_fnn["candidate"](x_t)
            ht_c = self.ht_fnn["candidate"](r_t * h_prev)
            c_t = F.tanh(xt_c + ht_c)

            h_next = (1 - z_t) * h_prev + z_t * c_t

            layer_outputs.append(h_next.unsqueeze(1))

            h_prev = h_next

        output_seq = torch.cat(layer_outputs, dim=1)

        return output_seq, h_next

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


def train_custom_gru(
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

        outputs, _ = model(x_batch)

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
def evaluate_custom_gru(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    running_loss = 0.0

    for x_batch, y_batch in dataloader:
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)

        outputs, _ = model(x_batch)

        if outputs.dim() == 3 and y_batch.dim() == 2:
            y_batch_expanded = y_batch.unsqueeze(1).expand_as(outputs)
            loss = criterion(outputs, y_batch_expanded)
        else:
            loss = criterion(outputs, y_batch)

        running_loss += loss.item() * x_batch.size(0)

    eval_loss = running_loss / len(dataloader.dataset)
    return eval_loss


def fit_custom_gru(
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
        train_loss = train_custom_gru(model, train_loader, criterion, optimizer, device)
        val_loss = (
            evaluate_custom_gru(model, val_loader, criterion, device)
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
    input_dim = 8

    X = torch.randn(num_samples, seq_len, input_dim)
    y = torch.randint(0, 2, (num_samples, 1)).float()

    dataset = TensorDataset(X, y)
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True)

    gru = CustomGRU(
        input_dim=8,
        fnn_kwargs={
            "total_layers": 4,
            "layer_dimensions": [8, 10, 12, 10],
            "activations": ["relu", "tanh", "relu"],
        },
        hidden_state_dim=10,
    )

    opt = torch.optim.Adam(gru.parameters(), lr=0.01)
    crit = nn.BCEWithLogitsLoss()

    print("Testing CustomGRU training execution...")

    history = fit_custom_gru(
        gru, train_loader, val_loader=None, criterion=crit, optimizer=opt, epochs=5
    )

    print("Training finished successfully! Loss history:", history[0])

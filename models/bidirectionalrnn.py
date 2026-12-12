import torch
from rnn import CustomRNN
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class BiDirectionalRNN(nn.Module):
    def __init__(self, forward_rnn: CustomRNN, backward_rnn: CustomRNN, merge_mode: str = "concat"):
        super().__init__()

        if not isinstance(forward_rnn, CustomRNN) or not isinstance(backward_rnn, CustomRNN):
            raise TypeError("Both forward_rnn and backward_rnn must be instances of CustomRNN")

        self.forward_rnn = forward_rnn
        self.backward_rnn = backward_rnn
        self.merge_mode = merge_mode

        self.forward_rnn.return_all_states = True
        self.backward_rnn.return_all_states = True

        if merge_mode not in {"concat", "sum"}:
            raise ValueError("merge_mode must be 'concat' or 'sum'")

        if merge_mode == "sum" and forward_rnn.output_dim != backward_rnn.output_dim:
            raise ValueError(
                "Forward and backward RNN output dimensions must match when merge_mode='sum'."
            )

    def forward(self, x: torch.Tensor):
        out_fwd, h_fwd = self.forward_rnn(x)

        x_reverse = torch.flip(x, dims=[1])

        out_bwd, h_bwd = self.backward_rnn(x_reverse)

        out_bwd = torch.flip(out_bwd, dims=[1])

        if self.merge_mode == "concat":
            merged_out=  torch.cat([out_fwd, out_bwd], dim=-1)
        elif self.merge_mode == "sum":
            merged_out = out_fwd + out_bwd
        else:
            raise ValueError(
                f"Invalid merge_mode: {self.merge_mode}. Supported modes are 'concat' and 'sum'."
            )
        return merged_out, (h_fwd, h_bwd)

    @property
    def input_dimension(self) -> int:
        return self.forward_rnn.input_dim

    @property
    def output_dimension(self) -> int:
        base = self.forward_rnn.output_dim
        return 2 * base if self.merge_mode == "concat" else base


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
        return_all_states=False,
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

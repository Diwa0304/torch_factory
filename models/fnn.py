import torch
from torch import nn
from torch.utils.data import DataLoader

from .utils import ActivationMap, InitializationMap, generate_sparse_mask


class CustomFNN(nn.Module):
    """
    A customizable feedforward neural network for tabular data.

        Parameters:
        ----------
        total_layers : int
            Total number of layers in the network (including input and output layers) - for simple
            debugging and safety purpose

        layer_dimensions : List[int]
            List of integers specifying the number of neurons in each layer. The length of this list
            should be equal to total_layers.

        activations : List[Union[str, nn.Module]]
            List of activation functions for each layer (except the output layer). The length of this
            list should be equal to total_layers - 1.
            You can specify activation functions by their names (e.g., "relu", "sigmoid") or by
            passing the actual nn.Module instances (e.g., nn.ReLU(), nn.Sigmoid())

        dropout : List[float] | None, optional
            List of dropout rates for each layer weights. The length of this list
            should be equal to total_layers - 1. If None, no dropout will be applied.

        sparsity : List[float] | None, optional
            List of sparsity levels for each layer weights. The length of this list
            should be equal to total_layers - 1. If None, no sparsity will be applied.
            Sparsity is the fraction of weights that should be zero. For example, if sparsity=0.8,
            then 80% of the weights will be zero - which transforms to sparse connections between neurons.

        initialization : str | None, optional
            Name of the weight initialization method to be used for the layers.
            If None, default PyTorch initialization will be used. You can specify initialization methods
            by their names (e.g., "xavier_uniform", "xavier_normal")
    """

    def __init__(
        self,
        total_layers: int,
        layer_dimensions: list[int],
        activations: list[str | nn.Module],
        dropout: list[float] | None = None,
        sparsity: list[float] | None = None,
        initialization: str | None = None,
    ):
        super().__init__()

        assert total_layers == len(layer_dimensions), (
            "total_layers must be equal to len(layer_dimensions)"
        )
        assert len(activations) == total_layers - 1, (
            "len(activations) must be equal to total_layers - 1"
        )
        assert dropout is None or len(dropout) == total_layers - 1, (
            "len(dropout) must be equal to total_layers - 1"
        )
        assert sparsity is None or len(sparsity) == total_layers - 1, (
            "len(sparsity) must be equal to total_layers - 1"
        )

        self.layer_dimensions = layer_dimensions
        self.num_blocks = total_layers - 1
        self.layers = nn.ModuleList()
        self.activations = nn.ModuleList([ActivationMap.get(a) for a in activations])
        self.dropouts = nn.ModuleList(
            [
                nn.Dropout(p) if (dropout and p and p > 0) else nn.Identity()
                for p in (dropout or [0.0] * self.num_blocks)
            ]
        )

        init_fn = InitializationMap.get(initialization) if initialization else None

        for i in range(self.num_blocks):
            layer = nn.Linear(layer_dimensions[i], layer_dimensions[i + 1])

            if init_fn:
                init_fn(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
            self.layers.append(layer)

            if sparsity is not None and sparsity[i] > 0:
                mask = generate_sparse_mask(
                    layer_dimensions[i], layer_dimensions[i + 1], sparsity[i]
                )
                self.register_buffer(f"mask_{i}", mask)
            else:
                setattr(self, f"mask_{i}", None)

    def forward(self, x: torch.Tensor):
        for i in range(self.num_blocks):
            mask = getattr(self, f"mask_{i}")
            if mask is not None:
                w = self.layers[i].weight * mask
                x = nn.functional.linear(x, w, self.layers[i].bias)
            else:
                x = self.layers[i](x)

            x = self.activations[i](x)
            x = self.dropouts[i](x)

        return x

    def enforce_sparsity(self):
        with torch.no_grad():
            for i in range(self.num_blocks):
                mask = getattr(self, f"mask_{i}")
                if mask is not None:
                    self.layers[i].weight.data *= mask


####################################################################################################################################################################
# ------------------------------------------------------------------------------------------------------------------------------------------------------------------
# TRAINING AND EVALUATION FUNCTIONS
# ------------------------------------------------------------------------------------------------------------------------------------------------------------------
####################################################################################################################################################################


def train_custom_fnn(
    model: CustomFNN | nn.Module,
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
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()

        model.enforce_sparsity()

        running_loss += loss.item() * x_batch.size(0)

    epoch_loss = running_loss / len(dataloader.dataset)
    return epoch_loss


@torch.no_grad()
def evaluate_custom_fnn(
    model: CustomFNN | nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:

    model.eval()

    running_loss = 0.0

    for x_batch, y_batch in dataloader:
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)

        outputs = model(x_batch)
        loss = criterion(outputs, y_batch)

        running_loss += loss.item() * x_batch.size(0)

    eval_loss = running_loss / len(dataloader.dataset)
    return eval_loss


def fit_custom_fnn(
    model: CustomFNN | nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    epochs: int,
    device: torch.device | None = None,
) -> tuple[list[float], list[float]]:

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)

    train_losses = []
    val_losses = []

    for epoch in range(epochs):
        train_loss = train_custom_fnn(model, train_loader, criterion, optimizer, device)
        val_loss = (
            evaluate_custom_fnn(model, val_loader, criterion, device)
            if val_loader is not None
            else None
        )

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        val_str = f", Val Loss: {val_loss:.4f}" if val_loader is not None else ""
        print(f"Epoch [{epoch + 1}/{epochs}], Train Loss: {train_loss:.4f}, Val Loss: {val_str}")

    return train_losses, val_losses


if __name__ == "__main__":
    from torch.utils.data import DataLoader, TensorDataset

    X = torch.randn(200, 10)
    y = torch.randint(0, 2, (200, 1)).float()

    dataset = TensorDataset(X, y)
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True)

    fnn = CustomFNN(
        total_layers=3,
        layer_dimensions=[10, 16, 1],
        activations=["relu", "sigmoid"],
        dropout=[
            0.1,
            0.0,
        ],
        sparsity=[0.5, 0.0],
        initialization="kaiming_uniform",
    )

    opt = torch.optim.Adam(fnn.parameters(), lr=0.01)
    crit = nn.BCELoss()

    print("Testing CustomFNN training execution...")

    history = fit_custom_fnn(
        fnn, train_loader, val_loader=None, criterion=crit, optimizer=opt, epochs=5
    )

    print("Training test finished successfully!, Loss history:", history)

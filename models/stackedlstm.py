import torch
from lstm import CustomLSTM
from torch import nn


class StackedLSTM(nn.Module):
    def __init__(self, lstm_layers: list[CustomLSTM], bidirectional: bool = False):
        super().__init__()

        if len(lstm_layers) == 0:
            raise ValueError("lstm_layers must contain at least one CustomLSTM layer.")

        self.layers = nn.ModuleList(lstm_layers)
        self.bidirectional = bidirectional

        for i in range(len(self.layers) - 1):
            if self.layers[i].output_dim != self.layers[i + 1].input_dim:
                raise ValueError(f"Dimension mismatch between recurrent layers {i} and {i + 1}")

        if self.bidirectional and len(self.layers) % 2 != 0:
            raise ValueError(
                "For bidirectional StackedLSTM, layer count must be even (pairs of forward/backward layers)."
            )

    def forward(self, x: torch.Tensor, states=None):

        next_states = []

        for i, layer in enumerate(self.layers):
            layer_state = states[i] if states is not None else None

            if not self.bidirectional:
                x, final_state = layer(x, states=layer_state)

            else:
                if i % 2 == 0:
                    x, final_state = layer(x, states=layer_state)
                else:
                    x_rev = torch.flip(x, dims=[1])
                    x_rev_out, final_state = layer(x_rev, states=layer_state)
                    x = torch.flip(x_rev_out, dims=[1])

            next_states.append(final_state)

        return x, next_states

    @property
    def input_dimension(self) -> int:
        return self.layers[0].input_dim

    @property
    def output_dimension(self) -> int:
        return self.layers[-1].output_dim

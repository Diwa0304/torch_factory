import torch
from lstm import CustomLSTM
from torch import nn


class StackedLSTM(nn.Module):
    def __init__(self, lstm_layers: list[CustomLSTM], bidirectional: bool = False):
        super().__init__()

        self.layers = nn.ModuleList(lstm_layers)
        self.bidirectional = bidirectional

        if self.bidirectional and len(self.layers) % 2 != 0:
            raise ValueError(
                "For bidirectional StackedLSTM, layer count must be even (pairs of forward/backward layers)."
            )

    def forward(self, x: torch.Tensor, states=None, bidirectional: bool = False):

        next_states = []

        for i, layer in enumerate(self.layers):
            layer_state = states[i] if states is not None else None

            if not self.bidirectional:
                x, final_state = layer(x, states=layer_state)

            else:
                if i % 2 == 0:
                    x, final_state = layer(x, state=layer_state)
                else:
                    x_rev = torch.flip(x, dims=[1])
                    x_rev_out, final_state = layer(x_rev, state=layer_state)
                    x = torch.flip(x_rev_out, dims=[1])

            next_states.append(final_state)

        return x, next_states

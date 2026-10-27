import torch
from lstm import CustomLSTM
from torch import nn


class BiDirectionalLSTM(nn.Module):
    def __init__(
        self, forward_lstm: CustomLSTM, backward_lstm: CustomLSTM, merge_mode: str = "concat"
    ):
        super().__init__()

        if not isinstance(forward_lstm, CustomLSTM) or not isinstance(backward_lstm, CustomLSTM):
            raise TypeError("Both forward_lstm and backward_lstm must be instances of CustomLSTM")

        self.forward_lstm = forward_lstm
        self.backward_lstm = backward_lstm
        self.merge_mode = merge_mode

    def forward(self, x: torch.Tensor, states=None):
        out_fwd, final_fwd_state = self.forward_lstm(x, states=states)

        x_reverse = torch.flip(x, dims=[1])

        out_bwd_reverse, final_bwd_state = self.backward_lstm(x_reverse, states=states)

        out_bwd = torch.flip(out_bwd_reverse, dims=[1])

        if self.merge_mode == "concat":
            merged_out = torch.cat([out_fwd, out_bwd], dim=-1)
        elif self.merge_mode == "sum":
            merged_out = out_fwd + out_bwd
        else:
            raise ValueError(
                f"Invalid merge_mode: {self.merge_mode}. Supported modes are 'concat' and 'sum'."
            )

        return merged_out, (final_fwd_state, final_bwd_state)

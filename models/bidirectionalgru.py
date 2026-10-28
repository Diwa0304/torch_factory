import torch
from gru import CustomGRU
from torch import nn


class BiDirectionalGRU(nn.Module):
    def __init__(self, forward_gru: CustomGRU, backward_gru: CustomGRU, merge_mode: str = "concat"):
        super().__init__()

        if not isinstance(forward_gru, CustomGRU) or not isinstance(backward_gru, CustomGRU):
            raise TypeError("Both forward_gru and backward_gru must be instances of CustomGRU")

        self.forward_gru = forward_gru
        self.backward_gru = backward_gru
        self.merge_mode = merge_mode

    def forward(self, x: torch.Tensor, states=None):
        out_fwd, final_fwd_state = self.forward_gru(x, states=states)

        x_reverse = torch.flip(x, dims=[1])

        out_bwd_reverse, final_bwd_state = self.backward_gru(x_reverse, states=states)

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

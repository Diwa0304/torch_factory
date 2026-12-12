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

        if merge_mode not in {"concat", "sum"}:
            raise ValueError("merge_mode must be 'concat' or 'sum'")

        if merge_mode == "sum" and forward_gru.output_dim != backward_gru.output_dim:
            raise ValueError(
                "Forward and backward GRU output dimensions must match when merge_mode='sum'."
            )

    def forward(self, x: torch.Tensor, states=None):

        if states is None:
            forward_state = backward_state = None

        else:
            forward_state, backward_state = states

        out_fwd, final_fwd_state = self.forward_gru(x, states=forward_state)

        x_reverse = torch.flip(x, dims=[1])

        out_bwd_reverse, final_bwd_state = self.backward_gru(x_reverse, states=backward_state)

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

    @property
    def input_dimension(self) -> int:
        return self.forward_gru.input_dim

    @property
    def output_dimension(self) -> int:
        base = self.forward_gru.output_dim
        return 2 * base if self.merge_mode == "concat" else base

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

        if merge_mode == "sum" and forward_lstm.output_dim != backward_lstm.output_dim:
            raise ValueError(
                "Forward and backward LSTM output dimensions must match when merge_mode='sum'."
            )

    def forward(self, x: torch.Tensor, states=None):

        if states is None:
            forward_h = None
            forward_c = None
            backward_h = None
            backward_c = None

        else:
            forward_states, backward_states = states
            forward_h, forward_c = forward_states
            backward_h, backward_c = backward_states

        out_fwd, final_fwd_state = self.forward_lstm(x, states=(forward_h, forward_c))

        x_reverse = torch.flip(x, dims=[1])

        out_bwd_reverse, final_bwd_state = self.backward_lstm(
            x_reverse, states=(backward_h, backward_c)
        )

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
        return self.forward_lstm.input_dim

    @property
    def output_dimension(self) -> int:
        base = self.forward_lstm.output_dim
        return 2 * base if self.merge_mode == "concat" else base

import torch


def ensure_3d_batch_first(
    x: torch.Tensor, expected_dim: int, batch_first: bool = True, is_sequence: bool = True
) -> tuple[torch.Tensor, bool]:

    if not isinstance(x, torch.Tensor):
        raise TypeError(f"Expected input to be a torch.Tensor, but got {type(x)} instead.")

    if not isinstance(expected_dim, int) or isinstance(expected_dim, bool) or expected_dim <= 0:
        raise ValueError("expected_dim must be a positive integer.")

    if not isinstance(batch_first, bool) or not isinstance(is_sequence, bool):
        raise TypeError("batch_first and is_sequence must be boolean.")

    if x.dim() < 1 or x.dim() > 3:
        raise ValueError(f"Expected 1D, 2D or 3D tensor, got {x.dim()}D tensor instead.")

    if x.shape[-1] != expected_dim:
        raise ValueError(
            f"Expected last dimension to be {expected_dim}, but got {x.shape[-1]} instead."
        )

    is_unbatched = x.dim() == 1 or (x.dim() == 2 and is_sequence)

    if x.dim() == 1:
        x = x.view(1, 1, -1)

    elif x.dim() == 2:
        x = x.unsqueeze(0) if is_sequence else x.unsqueeze(1)

    elif not batch_first:
        x = x.transpose(0, 1).contiguous()

    if x.size(0) == 0:
        raise ValueError("Batch size cannot be 0")

    if x.size(1) == 0 and is_sequence:
        raise ValueError("Sequence length cannot be 0")

    return x, is_unbatched

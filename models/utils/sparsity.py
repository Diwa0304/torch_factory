import torch


def generate_sparse_mask(in_features: int, out_features: int, sparsity: float) -> torch.Tensor:
    """
    here, sparsity is the fraction of weights that should be zero. For example, if sparsity=0.8, then 80% of the weights will be zero.
    """
    min_edges = max(in_features, out_features)
    total_edges = in_features * out_features

    edges_needed = max(int(total_edges - (total_edges * sparsity)), min_edges)

    mask = torch.zeros(out_features, in_features)

    for output_neuron in range(out_features):
        input_neuron = torch.randint(0, in_features, ())
        mask[output_neuron, input_neuron] = 1

    for input_neuron in range(in_features):
        output_neuron = torch.randint(0, out_features, ())
        mask[output_neuron, input_neuron] = 1

    remaining = edges_needed - int(mask.sum().item())

    if remaining > 0:
        # flatten the mask and randomly select remaining indices to set to 1
        flat_mask = mask.flatten()
        zero_indices = (flat_mask == 0).nonzero().flatten()
        chosen_indices = zero_indices[torch.randperm(len(zero_indices))[:remaining]]
        flat_mask[chosen_indices] = 1
        mask = flat_mask.reshape(out_features, in_features)

    return mask

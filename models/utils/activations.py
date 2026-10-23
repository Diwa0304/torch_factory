from torch import nn


class ActivationMap:
    relu = nn.ReLU()
    gelu = nn.GELU()
    silu = nn.SiLU()
    tanh = nn.Tanh()
    leakyrelu = nn.LeakyReLU()
    sigmoid = nn.Sigmoid()
    identity = nn.Identity()

    @classmethod
    def get(cls, name: str | nn.Module) -> nn.Module:
        if isinstance(name, nn.Module):
            return name
        name_str = name.lower()
        if hasattr(cls, name_str):
            return getattr(cls, name_str)
        raise ValueError(
            f"Activation '{name}' not found in ActivationMap. Use one of the supported names or pass the activation function/module directly."
        )

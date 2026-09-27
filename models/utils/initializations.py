from collections.abc import Callable

from torch import nn


class InitializationMap:
    xavier_uniform = nn.init.xavier_uniform_
    xavier_normal = nn.init.xavier_normal_
    kaiming_uniform = nn.init.kaiming_uniform_
    kaiming_normal = nn.init.kaiming_normal_
    orthogonal = nn.init.orthogonal_
    uniform = nn.init.uniform_
    normal = nn.init.normal_

    @classmethod
    def get(cls, name: str | Callable) -> Callable:
        name_str = name.lower()
        if hasattr(cls, name_str):
            return getattr(cls, name_str)
        raise ValueError(
            f"Initialization '{name}' not found in InitializationMap. Use one of the supported names or pass the initialization function directly."
        )

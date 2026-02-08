from dataclasses import dataclass

@dataclass
class InfixConfig:
    num_virtual_tokens: int
    hidden_dim: int

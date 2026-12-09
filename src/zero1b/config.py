from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 16000
    context_length: int = 2048
    hidden_size: int = 2048
    num_layers: int = 20
    num_attention_heads: int = 16
    intermediate_size: int = 8192
    dropout: float = 0.0
    tie_embeddings: bool = True
    bias: bool = False
    initializer_range: float = 0.02
    position_embedding_type: str = "learned"
    norm_type: str = "layernorm"
    mlp_type: str = "gelu"

    def __post_init__(self) -> None:
        for name in ("vocab_size", "context_length", "hidden_size", "num_layers",
                     "num_attention_heads", "intermediate_size"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.position_embedding_type != "learned":
            raise ValueError("Baseline currently implements learned positions only")
        if self.norm_type != "layernorm" or self.mlp_type != "gelu":
            raise ValueError("Baseline currently implements LayerNorm + GELU only")

    @classmethod
    def from_json(cls, path: str | Path) -> ModelConfig:
        payload: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
        unknown = sorted(set(payload) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f"Unknown model config keys: {', '.join(unknown)}")
        return cls(**payload)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

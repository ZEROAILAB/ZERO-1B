"""Model configuration and exact parameter-count accounting."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    block_size: int
    n_layer: int
    n_head: int
    n_embd: int
    n_ffn: int | None = None
    dropout: float = 0.0
    bias: bool = True
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        for name in ("vocab_size", "block_size", "n_layer", "n_head", "n_embd"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        if self.n_ffn is not None and self.n_ffn <= 0:
            raise ValueError("n_ffn must be positive when supplied")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    @classmethod
    def from_dict(cls, values: dict[str, object]) -> ModelConfig:
        return cls(**values)

    def to_dict(self) -> dict[str, int | float | bool | None]:
        return asdict(self)

    def parameter_count(self) -> int:
        """Count parameters from this architecture without allocating tensors."""
        d = self.n_embd
        f = self.n_ffn or 4 * d
        embedding_count = self.vocab_size * d + self.block_size * d
        if not self.tie_embeddings:
            embedding_count += self.vocab_size * d

        # QKV and attention output projections, then two feed-forward projections.
        per_layer = 4 * d * d + 2 * d * f
        if self.bias:
            per_layer += 3 * d + d + f + d
        # Two LayerNorms per block, with scale and offset each.
        per_layer += 4 * d if self.bias else 2 * d
        # Final LayerNorm.
        final_norm = 2 * d if self.bias else d
        return embedding_count + self.n_layer * per_layer + final_norm

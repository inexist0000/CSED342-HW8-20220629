# Problem 3 (OPTIONAL): edit or extend this configuration.
# Keep block_size=128, vocab_size=512 and at most 5M parameters.
import os
from dataclasses import dataclass, field

@dataclass
class GPTConfig:
    vocab_size: int = 512
    block_size: int = 128
    n_layer: int = 6
    n_head: int = 8
    n_embd: int = 256
    dropout: float = 0.1
    # New runs default to the selected architecture. Each saved checkpoint
    # supplies its own variant when the evaluator reconstructs the model.
    variant: str = field(default_factory=lambda: os.getenv("HW8_VARIANT", "swiglu"))

    def __post_init__(self):
        if self.variant not in ("post", "pre", "rope", "swiglu"):
            raise ValueError(f"Unknown HW8_VARIANT: {self.variant}")
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        if self.rotary and (self.n_embd // self.n_head) % 2:
            raise ValueError("Rotary attention needs even head dimensions")

    @property
    def pre_norm(self):
        return self.variant != "post"

    @property
    def rotary(self):
        return self.variant in ("rope", "swiglu")

    @property
    def gated(self):
        return self.variant == "swiglu"

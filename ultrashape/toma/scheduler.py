from dataclasses import dataclass, field
from typing import Dict, Set, Any


@dataclass
class TomaState:
    """
    Shared state for ToMA, attached to a DiT module.

    - `step` increments once per DiT.forward() call (one denoising step).
    - `block_cache[layer_idx]` stores per-block A_bar / A_inv / gathered RoPE.
    - `should_recompute_this_step` is set by the patched DiT.forward at the
      start of every step, then read by every block within that step.
    """

    ratio: float = 0.5
    num_stripes: int = 32
    attention_scale: float = 1000.0
    recompute_every: int = 3
    merge_layers: Set[int] = field(default_factory=set)

    step: int = 0
    num_cond_tokens: int = 1
    should_recompute_this_step: bool = True
    block_cache: Dict[int, Dict[str, Any]] = field(default_factory=dict)

    def reset(self):
        self.step = 0
        self.should_recompute_this_step = True
        self.block_cache.clear()

    def begin_step(self, num_cond_tokens: int):
        self.step += 1
        self.num_cond_tokens = num_cond_tokens
        self.should_recompute_this_step = (
            self.step == 1 or (self.step % self.recompute_every == 0)
        )

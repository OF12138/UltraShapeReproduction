"""
ToMA Core Code — Self-Contained Reference
==========================================
This file contains the essential ToMA algorithms extracted from the full codebase,
with all Flux-specific dependencies removed. Suitable for porting to any model.

Sections:
  A. Facility Location (token selection)
  B. Merge Matrix Construction
  C. Tile-wise helpers
  D. FluxScheduler-equivalent caching pattern
  E. Full integration example
"""

import torch
import torch.nn.functional as F
from typing import Callable, Optional, Tuple


# ═══════════════════════════════════════════════════════════════════════════════
# A. FACILITY LOCATION — Token Selection
# ═══════════════════════════════════════════════════════════════════════════════

def batched_facility_location(x: torch.Tensor, r: int) -> torch.Tensor:
    """
    Greedy facility location: selects r maximally diverse/representative tokens.

    Args:
        x: (B, N, C) — input token embeddings (will be L2-normalized internally)
        r: number of destination tokens to select (must be < N)

    Returns:
        (B, r) — indices of selected destination tokens
    """
    B, N, C = x.shape
    assert 0 < r <= N
    device = x.device

    x = F.normalize(x.float(), p=2, dim=-1)
    sim = x @ x.transpose(-1, -2)   # (B, N, N) cosine similarity

    # Initialize with most central token (max sum of similarities)
    init_v = sim.sum(dim=2).argmax(dim=1)   # (B,)
    m = torch.gather(sim, 1,
                     init_v.view(B, 1, 1).expand(B, 1, N)).squeeze(1)  # (B, N)

    reps = torch.zeros(B, r, dtype=torch.long, device=device)
    reps[:, 0] = init_v

    for i in range(1, r):
        # Marginal gain: how much each token improves coverage beyond current max
        gain = F.relu(sim - m.unsqueeze(1).expand(B, N, N)).sum(dim=2)  # (B, N)
        next_v = gain.argmax(dim=1)   # (B,)
        reps[:, i] = next_v
        new_sim = sim[torch.arange(B, device=device), next_v]   # (B, N)
        m = torch.max(m, new_sim)

    return reps


def local_tile_wise_facility(
    x: torch.Tensor, r: int, num_tiles: int
) -> torch.Tensor:
    """
    Tile-wise facility location for 2D image token grids.
    Assumes x represents a square image: N = H*W.

    Args:
        x: (1, N, C) — batch of 1 (first item used, result broadcast)
        r: total number of destination tokens to select
        num_tiles: number of spatial tiles (must be a perfect square, e.g. 64, 256)

    Returns:
        (1, num_tiles, r_per_tile) — per-tile indices (local coordinates within tile)
    """
    B, HW, C = x.shape
    H = W = int(HW ** 0.5)
    r_per_tile = r // num_tiles
    patch_side = H // int(num_tiles ** 0.5)

    x = x[0].unsqueeze(0)   # use first batch item
    x = x.view(1, H, W, C).permute(0, 3, 1, 2)   # (1, C, H, W)

    # Extract non-overlapping square patches
    patches = x.unfold(2, patch_side, patch_side).unfold(3, patch_side, patch_side)
    # patches: (1, C, n_ph, n_pw, patch_side, patch_side)
    stacked = (patches.contiguous()
               .view(1, C, -1, patch_side * patch_side)
               .permute(0, 2, 3, 1))   # (1, num_tiles, patch_side^2, C)

    # Run facility location on each tile in parallel (batch = num_tiles)
    tile_reps = batched_facility_location(
        stacked.reshape(num_tiles, patch_side ** 2, C), r_per_tile
    ).reshape(1, num_tiles, r_per_tile)   # (1, num_tiles, r_per_tile)

    return tile_reps


# ═══════════════════════════════════════════════════════════════════════════════
# B. MERGE MATRIX CONSTRUCTION
# ═══════════════════════════════════════════════════════════════════════════════

def global_attention_merge(
    x: torch.Tensor,
    dst_idx: torch.Tensor,
    attention_scale: float = 1000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Builds A_bar (merge) and A_inv (unmerge) matrices for global (non-tiled) merging.

    Args:
        x: (B, N, C) normalized input tokens
        dst_idx: (B, D) destination token indices
        attention_scale: softmax temperature multiplier (higher = sharper)

    Returns:
        A_bar: (B, D, N) — merge matrix (row-normalized column-softmax attention)
        A_inv: (B, N, D) — unmerge matrix (transpose of column-softmax attention)
    """
    B, N, C = x.shape
    D = dst_idx.shape[1]

    x_dst = torch.gather(x, 1, dst_idx.unsqueeze(-1).expand(B, D, C))  # (B, D, C)
    A_raw = x_dst @ x.transpose(-1, -2)               # (B, D, N)
    A = torch.softmax(A_raw * attention_scale, dim=-2)  # column-softmax
    A_bar = A / A.sum(dim=-1, keepdim=True).clamp(1e-8)  # row-normalize
    A_inv = A.transpose(-1, -2)                         # (B, N, D)

    return A_bar, A_inv


def tile_attention_merge(
    x: torch.Tensor,
    dst_idx: torch.Tensor,   # (B, num_tiles, r_per_tile) — local tile indices
    num_tiles: int,
    attention_scale: float = 1000.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Builds A_bar and A_inv for tile-wise merging.

    Returns:
        A_bar: (B*num_tiles, r_per_tile, tile_size)
        A_inv: (B*num_tiles, tile_size, r_per_tile)
        flatten_idx: index tensor for unfolding back to (B, N, C)
    """
    B, N, C = x.shape
    tile_size = N // num_tiles

    # Reshape x into tiles
    x_tiled = x.view(B * num_tiles, tile_size, C)   # (B*T, tile_size, C)

    # Gather destination embeddings (dst_idx is local within each tile)
    dst_idx_flat = dst_idx.view(B * num_tiles, -1)   # (B*T, r_per_tile)
    x_dst = torch.gather(x_tiled, 1,
                         dst_idx_flat.unsqueeze(-1).expand(-1, -1, C))  # (B*T, r, C)

    A_raw = x_dst @ x_tiled.transpose(-1, -2)         # (B*T, r, tile_size)
    A = torch.softmax(A_raw * attention_scale, dim=-2)  # column-softmax
    A_bar = A / A.sum(dim=-1, keepdim=True).clamp(1e-8)
    A_inv = A.transpose(-1, -2)

    return A_bar, A_inv


# ═══════════════════════════════════════════════════════════════════════════════
# C. MERGE / UNMERGE OPERATIONS
# ═══════════════════════════════════════════════════════════════════════════════

def merge_tokens(x: torch.Tensor, A_bar: torch.Tensor) -> torch.Tensor:
    """
    x: (B, N, d)     A_bar: (B, D, N)
    → (B, D, d)
    """
    return A_bar @ x


def unmerge_tokens(x_reduced: torch.Tensor, A_inv: torch.Tensor) -> torch.Tensor:
    """
    x_reduced: (B, D, d)    A_inv: (B, N, D)
    → (B, N, d)
    """
    return A_inv @ x_reduced


# ═══════════════════════════════════════════════════════════════════════════════
# D. SIMPLE CACHING PATTERN (FluxScheduler-equivalent, simplified)
# ═══════════════════════════════════════════════════════════════════════════════

class ToMACache:
    """
    Minimal caching layer. Stores dst_idx, A_bar, A_inv per named block.
    Recomputes when `should_recompute=True`, otherwise returns cache.
    """

    def __init__(self):
        self._cache = {}

    def get_or_compute(
        self,
        block_name: str,
        compute_fn: Optional[Callable],
        should_recompute: bool,
    ):
        if should_recompute and compute_fn is not None:
            result = compute_fn()
            self._cache[block_name] = result
        return self._cache.get(block_name)

    def clear(self):
        self._cache.clear()


# ═══════════════════════════════════════════════════════════════════════════════
# E. FULL INTEGRATION EXAMPLE
# ═══════════════════════════════════════════════════════════════════════════════

class ToMATransformerBlock(torch.nn.Module):
    """
    Example wrapper showing how to inject ToMA into an existing transformer block.
    Replace `inner_block` with your actual attention+MLP block.
    """

    def __init__(self, inner_block: torch.nn.Module, ratio: float = 0.5,
                 num_tiles: int = 64, attention_scale: float = 1000.0):
        super().__init__()
        self.inner = inner_block
        self.ratio = ratio
        self.num_tiles = num_tiles
        self.scale = attention_scale
        self.cache = ToMACache()
        self._step = 0
        self._recompute_every = 3   # recompute dst_idx every N denoising steps

    def forward(self, x: torch.Tensor, **kwargs):
        B, N, d = x.shape
        num_dst = int(N * (1 - self.ratio))
        should_recompute = (self._step % self._recompute_every == 0)
        self._step += 1

        x_norm = F.normalize(x, dim=-1)

        # ── Token Selection ────────────────────────────────────────────────
        def compute_dst():
            dst = batched_facility_location(x_norm, num_dst)   # (B, D)
            A_bar, A_inv = global_attention_merge(x_norm, dst, self.scale)
            return dst, A_bar, A_inv

        cached = self.cache.get_or_compute(
            "main", compute_dst if should_recompute else None, should_recompute
        )
        dst_idx, A_bar, A_inv = cached

        # ── Merge ──────────────────────────────────────────────────────────
        x_merged = merge_tokens(x, A_bar)        # (B, D, d)

        # ── Your transformer computation ───────────────────────────────────
        x_out = self.inner(x_merged, **kwargs)   # (B, D, d)

        # ── Unmerge ────────────────────────────────────────────────────────
        x_restored = unmerge_tokens(x_out, A_inv)   # (B, N, d)

        return x_restored


# ═══════════════════════════════════════════════════════════════════════════════
# F. QUICK SMOKE TEST
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    torch.manual_seed(42)
    B, N, d = 2, 1024, 256
    ratio = 0.5
    num_dst = int(N * (1 - ratio))

    x = torch.randn(B, N, d)
    x_norm = F.normalize(x, dim=-1)

    print(f"Input: {x.shape}, merging {N}→{num_dst} tokens (ratio={ratio})")

    # Test global merge
    dst_idx = batched_facility_location(x_norm, num_dst)
    assert dst_idx.shape == (B, num_dst), f"Bad shape: {dst_idx.shape}"

    A_bar, A_inv = global_attention_merge(x_norm, dst_idx)
    assert A_bar.shape == (B, num_dst, N)
    assert A_inv.shape == (B, N, num_dst)

    x_merged = merge_tokens(x, A_bar)
    assert x_merged.shape == (B, num_dst, d)

    x_restored = unmerge_tokens(x_merged, A_inv)
    assert x_restored.shape == (B, N, d)

    cos_sim = F.cosine_similarity(
        x.view(-1, d), x_restored.view(-1, d)
    ).mean().item()
    print(f"Cosine similarity after merge-unmerge: {cos_sim:.4f}  (expect ≥0.90)")

    # Tile-wise
    x_sq = torch.randn(1, 1024, d)   # 32×32 image
    tile_dst = local_tile_wise_facility(F.normalize(x_sq, dim=-1), num_dst, num_tiles=64)
    assert tile_dst.shape == (1, 64, num_dst // 64), f"Bad tile shape: {tile_dst.shape}"

    print("All checks passed.")

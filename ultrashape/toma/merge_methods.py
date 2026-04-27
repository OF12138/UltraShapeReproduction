import torch
import torch.nn.functional as F

from .facility_location import batched_facility_location


def stripe_facility_and_merge(
    x: torch.Tensor,
    ratio: float,
    num_stripes: int,
    attention_scale: float = 1000.0,
):
    """
    Run per-stripe facility location, then build per-stripe merge/unmerge matrices.

    Args:
        x: (B, N, d) — token embeddings (latents only; no prefix tokens)
        ratio: fraction of tokens to remove (0 < ratio < 1)
        num_stripes: number of contiguous 1D stripes to split N into
        attention_scale: softmax temperature multiplier

    Returns:
        A_bar: (B*num_stripes, r_per_stripe, stripe_size) — row-normalized merge matrix
        A_inv: (B*num_stripes, stripe_size, r_per_stripe) — unmerge matrix (transpose)
        global_dst_idx: (B, D) absolute indices into N (for RoPE gather)
        D: int — total number of destination tokens (= num_stripes * r_per_stripe)
    """
    B, N, d = x.shape
    assert N % num_stripes == 0, f"N={N} must be divisible by num_stripes={num_stripes}"
    stripe_size = N // num_stripes
    D_target = int(N * (1 - ratio))
    r_per_stripe = max(1, D_target // num_stripes)
    assert r_per_stripe < stripe_size, (
        f"r_per_stripe={r_per_stripe} must be < stripe_size={stripe_size}; "
        f"reduce ratio or num_stripes"
    )
    D = r_per_stripe * num_stripes

    x_norm = F.normalize(x.float(), p=2, dim=-1)
    x_stripe = x_norm.view(B * num_stripes, stripe_size, d)

    local_idx = batched_facility_location(x_stripe, r_per_stripe)  # (B*num_stripes, r)

    x_dst = torch.gather(x_stripe, 1, local_idx.unsqueeze(-1).expand(-1, -1, d))

    A_raw = x_dst @ x_stripe.transpose(-1, -2)  # (B*S, r, stripe_size)
    A = torch.softmax(A_raw * attention_scale, dim=-2)  # column-softmax
    A_bar = A / A.sum(dim=-1, keepdim=True).clamp(1e-8)
    A_inv = A.transpose(-1, -2)

    # local indices → global indices (within B)
    stripe_offsets = torch.arange(num_stripes, device=x.device) * stripe_size
    local_idx_unflat = local_idx.view(B, num_stripes, r_per_stripe)
    global_idx = local_idx_unflat + stripe_offsets.view(1, num_stripes, 1)
    global_dst_idx = global_idx.view(B, D)

    # Cast back to input dtype to keep downstream matmul cheap
    A_bar = A_bar.to(x.dtype)
    A_inv = A_inv.to(x.dtype)

    return A_bar, A_inv, global_dst_idx, D


def stripe_merge(x: torch.Tensor, A_bar: torch.Tensor, num_stripes: int) -> torch.Tensor:
    """
    Apply per-stripe merge.
    x: (B, N, d), A_bar: (B*num_stripes, r_per_stripe, stripe_size)
    -> (B, num_stripes * r_per_stripe, d)
    """
    B, N, d = x.shape
    stripe_size = N // num_stripes
    x_stripe = x.reshape(B * num_stripes, stripe_size, d)
    merged_stripe = A_bar @ x_stripe  # (B*S, r, d)
    r_per_stripe = merged_stripe.shape[1]
    return merged_stripe.reshape(B, num_stripes * r_per_stripe, d)


def stripe_unmerge(
    x_merged: torch.Tensor,
    A_inv: torch.Tensor,
    num_stripes: int,
    original_N: int,
) -> torch.Tensor:
    """
    Apply per-stripe unmerge.
    x_merged: (B, D, d), A_inv: (B*num_stripes, stripe_size, r_per_stripe)
    -> (B, original_N, d)
    """
    B, D, d = x_merged.shape
    r_per_stripe = D // num_stripes
    x_stripe = x_merged.reshape(B * num_stripes, r_per_stripe, d)
    unmerged_stripe = A_inv @ x_stripe  # (B*S, stripe_size, d)
    return unmerged_stripe.reshape(B, original_N, d)

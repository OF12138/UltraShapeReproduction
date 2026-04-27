import torch
import torch.nn.functional as F


def batched_facility_location(x: torch.Tensor, r: int) -> torch.Tensor:
    """
    Greedy facility location: selects r maximally diverse/representative tokens.

    Args:
        x: (B, N, C) — input token embeddings (will be L2-normalized internally)
        r: number of destination tokens to select (must be <= N)

    Returns:
        (B, r) — indices of selected destination tokens
    """
    B, N, C = x.shape
    assert 0 < r <= N, f"r={r} must be in (0, N={N}]"
    device = x.device

    x = F.normalize(x.float(), p=2, dim=-1)
    sim = x @ x.transpose(-1, -2)  # (B, N, N) cosine similarity

    init_v = sim.sum(dim=2).argmax(dim=1)  # (B,) most central token
    m = torch.gather(sim, 1, init_v.view(B, 1, 1).expand(B, 1, N)).squeeze(1)  # (B, N)

    reps = torch.zeros(B, r, dtype=torch.long, device=device)
    reps[:, 0] = init_v

    arange_B = torch.arange(B, device=device)
    for i in range(1, r):
        gain = F.relu(sim - m.unsqueeze(1).expand(B, N, N)).sum(dim=2)  # (B, N)
        next_v = gain.argmax(dim=1)  # (B,)
        reps[:, i] = next_v
        new_sim = sim[arange_B, next_v]  # (B, N)
        m = torch.max(m, new_sim)

    return reps

# ToMA: Porting Guide for a New Project

This guide explains everything needed to apply the ToMA mechanism to a new diffusion model / transformer architecture. Read `02_math.md` first for the mathematical foundation.

---

## What You Need to Port

The ToMA mechanism has **4 separable components**. You can reuse them directly or reimplement to match your architecture:

| Component | File | Reusable as-is? |
|-----------|------|----------------|
| Facility location (token selection) | `toma/facility_location.py` | ✅ Yes — architecture-agnostic |
| Merge matrix construction | `toma/merge_methods.py` | ✅ Yes — pure PyTorch |
| Scheduler (caching) | `toma/flux_scheduler.py` | ⚠️ Flux-specific config; adapt the storage logic |
| Block wrapping / patching | `toma/patch.py` | ❌ Flux-specific; must rewrite for your model |

---

## Minimal Implementation (from scratch)

If you want the core ToMA loop without any Flux-specific code:

```python
import torch
import torch.nn.functional as F

# ── Step 1: Token Selection ────────────────────────────────────────────────

def facility_location(x: torch.Tensor, num_dst: int) -> torch.Tensor:
    """
    x: (N, d) normalized token embeddings
    returns: (num_dst,) indices of selected destination tokens
    """
    x = F.normalize(x, dim=-1)
    sim = x @ x.T                          # (N, N) cosine similarity
    m = sim[sim.sum(1).argmax()]           # (N,) init with most central token
    dst = [m.argmax().item()]

    for _ in range(1, num_dst):
        gain = F.relu(sim - m.unsqueeze(0)).sum(dim=1)
        v = gain.argmax().item()
        dst.append(v)
        m = torch.max(m, sim[v])

    return torch.tensor(dst, dtype=torch.long, device=x.device)


# ── Step 2: Build Merge Matrix ─────────────────────────────────────────────

def build_merge_matrices(x: torch.Tensor, dst_idx: torch.Tensor,
                         scale: float = 1000.0):
    """
    x: (B, N, d) input tokens (L2-normalized)
    dst_idx: (B, D) destination token indices
    returns: A (B, D, N), A_inv (B, N, D)
    """
    B, N, d = x.shape
    D = dst_idx.shape[1]

    # Gather destination embeddings
    x_dst = torch.gather(x, 1, dst_idx.unsqueeze(-1).expand(-1, -1, d))  # (B, D, d)

    # Column-softmax attention: each SOURCE sums to ~1 across destinations
    A_raw = x_dst @ x.transpose(-1, -2)           # (B, D, N)
    A = torch.softmax(A_raw * scale, dim=-2)       # column-wise softmax

    # Row-normalize for use as merge weights
    A_bar = A / A.sum(dim=-1, keepdim=True).clamp(1e-8)   # (B, D, N)
    A_inv = A.transpose(-1, -2)                             # (B, N, D) — unmerge

    return A_bar, A_inv


# ── Step 3: Merge / Unmerge ────────────────────────────────────────────────

def merge(x, A_bar):
    return A_bar @ x          # (B, D, N) @ (B, N, d) = (B, D, d)

def unmerge(x_reduced, A_inv):
    return A_inv @ x_reduced  # (B, N, D) @ (B, D, d) = (B, N, d)


# ── Usage in a transformer block ───────────────────────────────────────────

def toma_transformer_block(hidden_states, ratio=0.5, cached_A=None, cached_A_inv=None,
                            cached_dst_idx=None):
    B, N, d = hidden_states.shape
    num_dst = int(N * (1 - ratio))

    x_norm = F.normalize(hidden_states, dim=-1)

    if cached_dst_idx is None:
        dst_idx = facility_location(x_norm[0], num_dst).unsqueeze(0).expand(B, -1)
        A_bar, A_inv = build_merge_matrices(x_norm, dst_idx)
    else:
        dst_idx, A_bar, A_inv = cached_dst_idx, cached_A, cached_A_inv

    # Merge before attention
    merged = merge(hidden_states, A_bar)

    # Your transformer computation (attention, MLP, etc.)
    output = your_attention_and_mlp(merged)

    # Unmerge after attention
    restored = unmerge(output, A_inv)

    return restored, A_bar, A_inv, dst_idx
```

---

## Decisions You Must Make

### 1. Which blocks to merge?
Not all blocks benefit equally. In Flux, only the later single-stream blocks merge. For other models, consider:
- Skip the first few blocks (early structure formation is fragile)
- Skip the last few blocks (fine detail refinement)
- Start with middle blocks and expand

### 2. Global vs. local merging?
- **Global** (all N tokens at once): simpler but O(N²) cost for facility location
- **Tile-wise** (split into k spatial tiles): O(N²/k) cost, preserves local structure, **recommended for images**
- **Stripe-wise** (split into k 1D stripes): O(N²/k) cost, simpler implementation, slightly lower quality

For tile-wise: N must be a perfect square (or close). Each tile must have enough tokens for meaningful selection (patch_side_len ≥ 4).

### 3. What ratio to use?
- 0.25: conservative, nearly transparent
- 0.50: good balance (default in paper)
- 0.75: aggressive, visible quality loss at high resolution
- Start at 0.5, tune from there.

### 4. How often to recompute?
- `dst_idx`: safe to reuse for 5–10 denoising steps
- `A, A_inv`: safe to reuse for 3–5 steps
- At minimum, always recompute at the first step

### 5. How to handle positional embeddings (RoPE/ALiBi)?
If your model uses position embeddings tied to token positions, you **must** subsample them to match the merged token count:
```python
# For RoPE indexed by position:
merged_rope = rope_emb[dst_idx]   # gather only dst positions
```
If you use learned absolute position embeddings (BERT-style), the merge matrix A automatically handles the weighted combination — no special treatment needed.

### 6. Text + image joint attention?
In Flux, text tokens (512) are concatenated with image tokens before attention. Only image tokens are merged — text tokens pass through unchanged. The RoPE for text is also untouched.

If your model has a similar joint attention, split before merge and re-concatenate:
```python
text, image = hidden_states[:, :text_len], hidden_states[:, text_len:]
image_merged, A_bar, A_inv, dst_idx = toma_transformer_block(image, ...)
hidden_merged = torch.cat([text, image_merged], dim=1)
# ... attention ...
image_out = unmerge(hidden_out[:, text_len:], A_inv)
```

---

## Common Pitfalls

**Pitfall 1: Wrong softmax axis**
```python
# WRONG (row softmax — each dst "owns" 100% of sources)
A = torch.softmax(A_raw, dim=-1)

# CORRECT (column softmax — each source assigns ≤100% total)
A = torch.softmax(A_raw, dim=-2)
```

**Pitfall 2: Forgetting to normalize x before facility location**
```python
x = F.normalize(x, dim=-1)   # MUST normalize before cosine similarity
```

**Pitfall 3: Shape mismatch on unmerge**
```python
# merge:   (B, D, N) @ (B, N, d) = (B, D, d)
# unmerge: (B, N, D) @ (B, D, d) = (B, N, d)
# A_inv = A.transpose(-1, -2)   ← A_inv has shape (B, N, D), NOT (B, D, N)
```

**Pitfall 4: Temperature too low**
The approximation `Āᵀ ≈ Ā⁺` only holds when softmax is sharp. Use `scale=1000.0` (or higher). Low temperature makes the merge soft/uniform → unmerge quality degrades.

**Pitfall 5: Ratio too high for small N**
If `num_dst < num_tiles`, the assert in `batched_facility_location` will fire. Ensure `ratio ≤ (N - num_tiles) / N`.

---

## Minimal Test Checklist

Before integrating into your model, verify the math independently:

```python
B, N, d = 1, 1024, 512
ratio = 0.5
num_dst = int(N * (1 - ratio))

x = torch.randn(B, N, d)
x_norm = F.normalize(x, dim=-1)

dst_idx = facility_location(x_norm[0], num_dst).unsqueeze(0)
A_bar, A_inv = build_merge_matrices(x_norm, dst_idx)

# Check shapes
assert A_bar.shape == (B, num_dst, N)
assert A_inv.shape == (B, N, num_dst)

# Merge then unmerge identity test (approximate)
x_merged = merge(x, A_bar)           # (B, num_dst, d)
x_restored = unmerge(x_merged, A_inv) # (B, N, d)

# Should be close (not identical) — information is lost by design
cosine_sim = F.cosine_similarity(x.view(-1, d), x_restored.view(-1, d)).mean()
print(f"Cosine similarity after merge-unmerge: {cosine_sim:.4f}")  # expect ~0.95+
```

# ToMA: Token Merge with Attention — Overview

**Paper**: ICML 2025 | NYU Computer Science  
**TL;DR**: A training-free, plug-and-play token compression method for diffusion model transformers. Achieves 23–28% real wall-clock speedup on Flux.1-dev and SDXL-base with negligible quality loss (DINO Δ < 0.07).

---

## Why ToMA Exists

Prior token-merging methods (ToMeSD, ToFu) rely on GPU-unfriendly operations: sorted matching, scatter writes, per-token conditional branching. When paired with FlashAttention (the modern default), the overhead of these operations **exceeds** the time saved by processing fewer tokens. They slow things down instead of speeding them up.

ToMA's core insight: **reformulate all merge/unmerge operations as matrix multiplications** — the one primitive that GPUs are maximally optimized for. This makes the overhead negligible and the speedup real.

---

## Three Core Contributions

### 1. Submodular Token Selection (Facility Location)
Instead of heuristic nearest-neighbor matching, ToMA selects destination tokens by maximizing the **Facility Location** function:

```
f_FL(D) = Σ_{v_i ∈ V}  max_{v_j ∈ D}  cos(v_i, v_j)
```

This is a submodular function — greedy maximization gives a provable (1 - 1/e) approximation to the optimal subset. The selected tokens D are maximally diverse and representative.

**Key property**: all operations (cosine similarity, argmax, cache update) are batched matrix ops — GPU-friendly by design.

### 2. Attention-Based Merge / Unmerge (Linear Transforms)
Merging is a **matrix multiplication**:
```
X_merged = Ā @ X        shape: (B, D, d) = (B, D, N) @ (B, N, d)
```

Unmerging is its **transpose**:
```
X_unmerged = Āᵀ @ X'   shape: (B, N, d) = (B, N, D) @ (B, D, d)
```

Where `Ā` is a column-softmax attention matrix (see `02_math.md` for derivation). Both operations are pure `torch.bmm` / `torch.matmul` calls.

### 3. Caching (Temporal + Spatial Reuse)
- **Temporal**: `dst_idx` and `A/A_inv` are reused across consecutive denoising steps (they change slowly).
- **Spatial**: operations are parallelized within local tiles/stripes rather than globally, giving O(1/k²) complexity reduction.

---

## What Gets Merged and When

In Flux.1-dev: only the **33 FluxSingleTransformerBlock** blocks participate in merging. The earlier double-stream blocks (FluxTransformerBlock) do not merge — only the image token stream merges, never the text tokens.

Merging happens **before** attention and MLP, unmerging happens **after**. The transformer sees fewer tokens and runs faster; the output is then reconstructed to the original sequence length.

---

## Measured Results

| Model | Ratio | Speedup | DINO Δ |
|-------|-------|---------|--------|
| SDXL | 0.50 | 17.0% | 0.068 |
| SDXL | 0.75 | 28.5% | 0.098 |
| Flux.1-dev | 0.50 | 11.6–13.1% | 0.032–0.051 |
| Flux.1-dev | 0.75 | 15.9–23.4% | 0.045–0.064 |

---

## Design Variants

| Variant | Token Selection | Merge Scope | Notes |
|---------|----------------|-------------|-------|
| ToMA (default) | tile-wise facility | global | Best balance |
| ToMA_tile | tile-wise facility | tile-local | Best quality, slightly slower |
| ToMA_stripe | stripe-wise facility | stripe-local | Fastest, lower quality |
| ToMA_once | tile-wise | whole block | Max speed, worst quality |

# ToMA: Mathematical Derivation

---

## Notation

| Symbol | Shape | Meaning |
|--------|-------|---------|
| X | (B, N, d) | Input token matrix |
| D | scalar | Number of destination tokens = N - r |
| r | scalar | Number of tokens to remove (merge ratio × N) |
| Ā | (B, D, N) | Merge weight matrix (column-softmax attention) |
| Āᵀ | (B, N, D) | Unmerge weight matrix (transpose of Ā) |
| X_dst | (B, D, d) | Destination token embeddings |

---

## Step 1: Token Selection via Facility Location

Goal: select D tokens from N such that every token in N has a close representative in D.

**Objective function** (submodular — Facility Location):
```
f_FL(D) = Σ_{i ∈ N}  max_{j ∈ D}  cos(X_i, X_j)
```

**Greedy algorithm** (provably (1-1/e)-optimal):
```
Initialize: D = {argmax_i Σ_j cos(X_i, X_j)}   # most central token
Cache: m_j = max_{k ∈ D} cos(X_j, X_k)          # per-token max similarity

For i = 1 to D-1:
    marginal_gain(v) = Σ_j max(0, cos(X_v, X_j) - m_j)
    v* = argmax_v marginal_gain(v)
    D = D ∪ {v*}
    m_j = max(m_j, cos(X_{v*}, X_j))   # incremental update
```

**GPU-efficient form** (all matrix ops):
```python
sim = x_norm @ x_norm.T                    # (N, N) cosine similarity
m = sim[init_v]                            # (N,) initial max-sim cache
for i in range(1, r):
    gain = torch.relu(sim - m.unsqueeze(0)).sum(dim=1)
    next_v = gain.argmax()
    m = torch.max(m, sim[next_v])
```

---

## Step 2: Building the Merge Matrix Ā

Given destination indices `dst_idx ⊆ {0,...,N-1}` of size D:

```
X_dst = X[dst_idx]         # (B, D, d)  — gather destination embeddings

Raw attention (column-softmax, NOT row-softmax):
A_raw = X_dst @ Xᵀ         # (B, D, N)  — similarity of each dst to each src
A = softmax(A_raw * τ, dim=-2)   # column-wise: each source sums to ~1 across dsts
```

**Why column-softmax?** Each source token should contribute ≤100% total across all destinations. Row-softmax would make each destination "see" 100% of all tokens, which incorrectly distributes mass.

**Row-normalize for merge**:
```
Ā_ij = A_ji / Σ_k A_jk     # (B, D, N): row i sums to 1
```

**Merge**:
```
X_merged = Ā @ X            # (B, D, N) @ (B, N, d) = (B, D, d)
```

---

## Step 3: Unmerge via Transpose

After the transformer block processes X_merged → X':

**Exact unmerge** would require Moore-Penrose pseudoinverse:
```
X_unmerged = Ā⁺ X' = Āᵀ (Ā Āᵀ)⁻¹ X'
```

This requires SVD — expensive. ToMA uses the approximation:

```
X_unmerged ≈ Āᵀ X'          # (B, N, D) @ (B, D, d) = (B, N, d)
```

**Why this works**: Facility location selects tokens whose coverage sets are approximately disjoint → Ā rows are approximately orthonormal → `Ā Āᵀ ≈ I_D` → `Ā⁺ ≈ Āᵀ`. The high attention temperature τ (1000.0 in code) further sharpens the distribution, making each row close to a one-hot vector.

---

## Step 4: Locality Optimization

Instead of global N tokens, split into k local tiles of size N/k each.

**Complexity reduction**:
- Token selection: O(N²) → O(k × (N/k)²) = O(N²/k)  → **k× faster**
- Merge matrix: O(D × N) → O(k × (D/k) × (N/k)) = O(D×N/k²) → **k² faster**

For k=256 tiles (used in Flux), this is a massive reduction.

**Tile-wise indexing**: the returned `dst_idx` has shape `(B, num_tiles, r_per_tile)` instead of `(B, D)`. The merge/unmerge uses `fold_with_indices` to reshape tokens into tile-grouped batches before matrix multiply.

---

## Step 5: Caching

The matrices A and A_inv are cached in `FluxScheduler.block_storage` per block name. On non-recompute steps, `do_nothing` is passed as the compute function and the cached result is returned directly. This amortizes the facility location cost over multiple denoising steps.

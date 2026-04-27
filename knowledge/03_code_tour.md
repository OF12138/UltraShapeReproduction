# ToMA: Code Architecture Tour

All production code lives in `toma/`. The entry point is `apply_patch()`.

---

## File Map

```
toma/
├── patch.py                  — apply_patch() and remove_patch(); wraps transformer blocks
├── flux_attention_processor.py — compute_merge(); adaptive ratio logic
├── merge.py                  — merge_helper(); orchestrates full pipeline per forward pass
├── facility_location.py      — token selection algorithms
├── merge_methods.py          — builds A and A_inv matrices
├── flux_scheduler.py         — FluxScheduler; caches dst_idx, A, A_inv across steps
└── utils.py                  — fold/unfold helpers for tile reshaping
```

---

## Data Flow (per transformer block forward pass)

```
hidden_states (B, N+512, d)
        │
        ├─── text tokens [:512]  ──────────────────────────────────────┐
        │                                                               │
        └─── image tokens [512:] ─→ compute_merge() ──────────────────┤
                                         │                             │
                                   merge_helper()                      │
                                         │                             │
                              ┌──────────┴──────────┐                 │
                         facility_location     merge_methods           │
                         (select dst_idx)    (build A, A_inv)         │
                              └──────────┬──────────┘                 │
                                         │                             │
                              image_hidden = A @ image_tokens          │
                              image_rotary_emb = gathered RoPE         │
                                         │                             │
                    concat [text | image_merged] → self.attn() → proj_out
                                         │
                    split: text_out | image_out_merged
                                         │
                    image_out = A_inv @ image_out_merged  (unmerge)
                                         │
                    concat [text_out | image_out] ─────────────────────┘
                                         │
                              residual + gate * hidden_states
```

---

## Key Functions

### `apply_patch(pipeline, ratio, dst_selection, num_tiles, merge_method, merge_scheduler, k_segments)`
`toma/patch.py`

Replaces each `FluxSingleTransformerBlock` with a `TomaBlock` subclass that injects merge/unmerge into its `forward()`. Stores all hyperparameters in `module._toma_info["args"]`.

```python
apply_patch(pipeline, ratio=0.5, dst_selection="local_tile_wise_facility",
            num_tiles=256, merge_method="attention", merge_scheduler=scheduler)
remove_patch(pipeline)   # restores original classes
```

### `compute_merge(x, key_word, rope_emb, toma_info)`
`toma/flux_attention_processor.py`

Called once per block per forward pass. Computes the effective ratio (with adaptive scaling on the `adaptive` branch), then delegates to `merge_helper()`. Returns `(merge_fn, unmerge_fn)`.

**Adaptive ratio** (branch `adaptive` only):
```python
t_factor:   asymmetric curve — ramp up (t<0.3), plateau (0.3-0.7), sharp drop (t>0.7)
layer_mod:  0.7 + 0.6 * (layer_depth / total_layers)
adaptive_ratio = base_ratio * (0.3 + 1.2 * t_factor) * layer_mod
```
Toggle with env var `TOMA_ADAPTIVE_RATIO=1` (default on adaptive branch).

### `merge_helper(x, r, num_of_tiles, dst_selection, merge_scheduler, key_word, rope_emb, attention_scale, k_segments)`
`toma/merge.py`

The main orchestrator. Returns `(merge_fn, unmerge_fn)` closures. 

Logic:
1. Calls `merge_scheduler.step_for_image()` to check if this step should merge and/or recompute.
2. If recompute: runs facility location + builds A/A_inv + stores in scheduler cache.
3. If not recompute: retrieves cached dst_idx, A, A_inv from scheduler.
4. Returns closures that apply A and A_inv via matmul.

### `batched_facility_location(x, r)`
`toma/facility_location.py`

Pure greedy facility location. Input: `(B, N, C)` normalized tokens. Output: `(B, r)` indices of selected destinations.

### `local_tile_wise_facility(x, r, num_patches)`
`toma/facility_location.py`

Splits image into `num_patches` 2D tiles, runs `batched_facility_location` on each tile in parallel. Returns `(B, num_patches, r_per_patch)` indices.

Includes optional random spatial roll to prevent fixed-boundary artifacts (enabled when `TOMA_ADAPTIVE_RATIO=1`).

### `tile_attention_merge(x, dst_idx, num_tiles, attention_scale)`
`toma/merge_methods.py`

Builds A and A_inv for tile-wise merging.
- `fold_with_indices(x, num_tiles)` reshapes `(B, N, C)` → `(B*num_tiles, N/num_tiles, C)`
- Computes `A = softmax(K @ Qᵀ * scale, dim=-2)` within each tile
- Returns `avg_A` (B, num_tiles, r_per_tile, N/tile), `A_inv` (transpose), `flatten_idx`

### `stripe_attention_merge(x, stripe_idx, num_of_tiles, attention_scale)`
`toma/merge_methods.py`

Same as tile but with 1D stripe grouping (simpler, no fold/unfold needed).

---

## FluxScheduler
`toma/flux_scheduler.py`

Tracks state across denoising steps and transformer blocks.

```python
scheduler = FluxScheduler(
    timesteps=35,
    dst_recompute_timesteps=list(range(35)),   # recompute dst_idx every step
    attn_recompute_timesteps=list(range(35)),  # recompute A every step
    merge_step=list(range(0, 35, 3)),          # only merge every 3rd step
    config_path="config/flux.yaml",
)
```

`block_storage[block_name]` caches:
- `"dst_idx_image"` — selected destination indices
- `"A_image"`, `"A_inv_image"` — merge/unmerge matrices
- `"rope_emb_image"` — gathered rotary embeddings for dst tokens
- `"seg_labels_image"` — (segment branch only) k-means cluster labels

Key methods:
- `step_for_image()` → `(if_recompute_attn, if_not_merge)`
- `get_dst_idx_general(fn, key_word)` → runs fn or returns cache
- `get_A_general(fn, key_word, is_tile, *args)` → runs fn or returns cache
- `get_rope_emb_general(emb, key_word)` → stores/retrieves rope emb

---

## RoPE Handling

Flux uses Rotary Position Embeddings of shape `(2, N_total, d)` where N_total = 512 (text) + N_image.

After merging, only `D = N_image - r` image tokens remain, so RoPE must also be subsampled:

```python
# tile-wise: use fold+gather
rope_emb, _ = fold_with_indices(rope_emb, num_of_tiles)
image_rotary_emb = torch.gather(rope_emb, dim=2, index=dst_idx...)

# stripe/segment: simple index select
image_rotary_emb = rope_emb[:, dst_idx[0], :]   # (2, D, d)
```

The text RoPE (first 512 positions) is never touched.

---

## Config: `config/flux.yaml`

Defines which block types exist and how many. The scheduler uses this to:
- Know `block_cnt` (total number of mergeable blocks)
- Assign a `current_block_idx` for adaptive layer-depth scaling
- Group same-type blocks to share cached matrices

Only `FluxSingleTransformerBlock_2` (33 blocks) participates in merging.

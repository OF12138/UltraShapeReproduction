from typing import Iterable, Optional

import torch

from .merge_methods import stripe_facility_and_merge, stripe_merge, stripe_unmerge
from .scheduler import TomaState


def _toma_block_forward(
    block,
    x,
    c,
    text_states,
    skip_value,
    rotary_cos,
    rotary_sin,
    state: TomaState,
    layer_idx: int,
):
    """Wrap a single DiTBlock call with merge before / unmerge after."""
    K = state.num_cond_tokens

    # Split prefix (cond tokens) from latent tokens
    x_prefix, x_latent = x[:, :K], x[:, K:]
    cos_prefix, cos_latent = rotary_cos[:, :K], rotary_cos[:, K:]
    sin_prefix, sin_latent = rotary_sin[:, :K], rotary_sin[:, K:]

    if skip_value is not None:
        skip_prefix, skip_latent = skip_value[:, :K], skip_value[:, K:]
    else:
        skip_prefix, skip_latent = None, None

    # Acquire (or reuse) merge matrices and gathered RoPE
    cache = state.block_cache.get(layer_idx)
    need_recompute = (cache is None) or state.should_recompute_this_step
    if need_recompute:
        A_bar, A_inv, global_dst_idx, _ = stripe_facility_and_merge(
            x_latent,
            ratio=state.ratio,
            num_stripes=state.num_stripes,
            attention_scale=state.attention_scale,
        )
        head_dim = cos_latent.shape[-1]
        dst_idx_exp = global_dst_idx.unsqueeze(-1).expand(-1, -1, head_dim)
        cos_dst = torch.gather(cos_latent, 1, dst_idx_exp)
        sin_dst = torch.gather(sin_latent, 1, dst_idx_exp)
        cache = {
            "A_bar": A_bar,
            "A_inv": A_inv,
            "cos_dst": cos_dst,
            "sin_dst": sin_dst,
        }
        state.block_cache[layer_idx] = cache

    A_bar, A_inv = cache["A_bar"], cache["A_inv"]
    cos_dst, sin_dst = cache["cos_dst"], cache["sin_dst"]

    # Merge latent tokens (and skip latent if present)
    x_lat_merged = stripe_merge(x_latent, A_bar, state.num_stripes)
    if skip_latent is not None:
        skip_lat_merged = stripe_merge(skip_latent, A_bar, state.num_stripes)
        skip_merged = torch.cat([skip_prefix, skip_lat_merged], dim=1)
    else:
        skip_merged = None

    x_merged = torch.cat([x_prefix, x_lat_merged], dim=1)
    cos_merged = torch.cat([cos_prefix, cos_dst], dim=1)
    sin_merged = torch.cat([sin_prefix, sin_dst], dim=1)

    # Run the original block on the reduced sequence
    out_merged = block(
        x_merged,
        c,
        text_states,
        rotary_cos=cos_merged,
        rotary_sin=sin_merged,
        skip_value=skip_merged,
    )

    # Unmerge back to full latent length
    out_prefix = out_merged[:, :K]
    out_lat_merged = out_merged[:, K:]
    latent_N = x_latent.shape[1]
    out_lat = stripe_unmerge(out_lat_merged, A_inv, state.num_stripes, latent_N)

    return torch.cat([out_prefix, out_lat], dim=1)


def _make_patched_dit_forward(dit_cls):
    """
    Build a replacement for RefineDiT.forward that mirrors the original logic
    but routes selected blocks through `_toma_block_forward`.

    NOTE: this re-implements RefineDiT.forward; if the upstream forward changes
    (RoPE, skip-connection schedule, ...), this wrapper must be updated.
    """
    # Lazy import to avoid circular dependency at module load
    from ..models.denoisers.dit_mask import precompute_freqs_cis_3d_interpolated

    def patched_forward(self, x, t, contexts, **kwargs):
        state: TomaState = self._toma_state
        cond = contexts["main"]

        t_emb = self.t_embedder(t, condition=kwargs.get("guidance_cond"))
        x = self.x_embedder(x)
        c = t_emb

        head_dim = self.blocks[0].attn1.head_dim
        num_cond_tokens = c.shape[1] if c.dim() == 3 else 1
        device = x.device

        cond_cos = torch.ones(x.shape[0], num_cond_tokens, head_dim, device=device)
        cond_sin = torch.zeros(x.shape[0], num_cond_tokens, head_dim, device=device)

        voxel_cond = kwargs.get("voxel_cond")
        rotary_cos_vox, rotary_sin_vox = precompute_freqs_cis_3d_interpolated(
            head_dim, voxel_cond, current_res=self.voxel_query_res
        )

        rotary_cos = torch.cat([cond_cos, rotary_cos_vox], dim=1)
        rotary_sin = torch.cat([cond_sin, rotary_sin_vox], dim=1)

        x = torch.cat([c, x], dim=1)

        # Per-step bookkeeping for ToMA (cond_tokens = c shape, recompute decision)
        state.begin_step(num_cond_tokens)

        skip_value_list = []
        for layer, block in enumerate(self.blocks):
            skip_value = None if layer <= self.depth // 2 else skip_value_list.pop()
            if layer in state.merge_layers:
                x = _toma_block_forward(
                    block, x, c, cond, skip_value,
                    rotary_cos, rotary_sin, state, layer,
                )
            else:
                x = block(
                    x, c, cond,
                    rotary_cos=rotary_cos, rotary_sin=rotary_sin,
                    skip_value=skip_value,
                )
            if layer < self.depth // 2:
                skip_value_list.append(x)

        x = self.final_layer(x)
        return x

    return patched_forward


def apply_toma(
    dit,
    ratio: float = 0.5,
    num_stripes: int = 32,
    recompute_every: int = 3,
    attention_scale: float = 1000.0,
    merge_layers: Optional[Iterable[int]] = None,
):
    """
    Patch a RefineDiT instance in place to use ToMA in selected blocks.

    Args:
        dit: a RefineDiT module already loaded with weights.
        ratio: fraction of latent tokens to remove per merged block.
        num_stripes: number of 1D stripes for per-stripe facility location.
        recompute_every: recompute facility location and A every N denoising steps.
        attention_scale: softmax temperature for the merge matrix.
        merge_layers: iterable of block indices to wrap. If None, defaults to
            all blocks except the first 3 and last 3.

    Returns:
        The TomaState attached to the DiT (for inspection / manual reset).
    """
    if hasattr(dit, "_toma_state"):
        raise RuntimeError("apply_toma() was already called on this DiT")

    depth = dit.depth
    if merge_layers is None:
        merge_layers = set(range(3, depth - 3))
    else:
        merge_layers = set(int(i) for i in merge_layers)

    state = TomaState(
        ratio=ratio,
        num_stripes=num_stripes,
        attention_scale=attention_scale,
        recompute_every=recompute_every,
        merge_layers=merge_layers,
    )

    dit._toma_state = state
    dit._toma_original_forward = dit.forward

    patched = _make_patched_dit_forward(type(dit))
    # Bind to instance so `self` is `dit`
    import types
    dit.forward = types.MethodType(patched, dit)

    return state


def remove_toma(dit):
    """Restore the original DiT forward and discard ToMA state."""
    if not hasattr(dit, "_toma_state"):
        return
    dit.forward = dit._toma_original_forward
    del dit._toma_original_forward
    del dit._toma_state


def reset_toma_state(dit):
    """Reset step counter and clear cache. Call before a new inference run."""
    if hasattr(dit, "_toma_state"):
        dit._toma_state.reset()

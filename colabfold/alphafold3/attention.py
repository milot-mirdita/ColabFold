"""
alphafold3's attention, computed by ColabFold's kernels.

alphafold3 hands q/k/v as (..., seq, heads, dim) with bias (..., heads, q, k);
ColabFold's kernels are heads-major [batch, heads, seq, dim]. Reached through
:mod:`colabfold.alphafold3.tokamax_shim`.
"""
import logging

import numpy as np

logger = logging.getLogger(__name__)

NEG = -1e9


def _to_heads_major(x):
    """(..., seq, heads, dim) -> [batch, heads, seq, dim], with the batch flattened."""
    import jax.numpy as jnp

    lead = tuple(x.shape[:-3])
    seq, heads, dim = x.shape[-3:]
    x = jnp.reshape(x, (int(np.prod(lead)) if lead else 1, seq, heads, dim))
    return jnp.swapaxes(x, 1, 2), lead


def _mask_bias(mask, batch: int, keys: int, dtype):
    """alphafold3's boolean mask -> ColabFold's additive [batch, 1, 1, S_kv]."""
    import jax.numpy as jnp

    if mask is None:
        return jnp.zeros((batch, 1, 1, keys), dtype)
    mask = jnp.asarray(mask)
    flat = jnp.reshape(mask, (-1, mask.shape[-1]))
    if flat.shape[0] not in (1, batch):
        flat = flat[:1]
    flat = jnp.broadcast_to(flat, (batch, mask.shape[-1]))
    if flat.shape[-1] != keys:
        flat = jnp.broadcast_to(flat[..., :1], (batch, keys))
    return jnp.where(flat, 0.0, NEG).astype(dtype)[:, None, None, :]


def _nonbatched_bias(bias, heads: int, queries: int, keys: int, dtype):
    """alphafold3's (..., heads, q, k) bias -> ColabFold's shared [heads, q, k]."""
    import jax.numpy as jnp

    if bias is None:
        return None
    bias = jnp.asarray(bias)
    if bias.ndim > 3:
        lead = int(np.prod(bias.shape[:-3]))
        if lead != 1:
            return None  # per-row bias: the kernel only takes a shared one
        bias = jnp.reshape(bias, bias.shape[-3:])
    bias = jnp.broadcast_to(bias, (heads, queries, keys))
    return bias.astype(dtype)


def colabfold_attention(q, k, v, *, mask=None, bias=None, implementation=None, scale=None,
                        kernel=None):
    """alphafold3's attention signature, computed by ColabFold's kernel."""
    import jax.numpy as jnp

    if kernel is None:
        from alphafold.model.tri_flash import pallas_attention as kernel

    qh, lead = _to_heads_major(q)
    kh, _ = _to_heads_major(k)
    vh, _ = _to_heads_major(v)
    batch, heads, queries, dim = qh.shape
    keys = kh.shape[2]

    nonbatched = _nonbatched_bias(bias, heads, queries, keys, qh.dtype)
    if nonbatched is None and bias is not None:
        return None  # caller falls back
    if scale is None:
        scale = dim ** -0.5

    out = kernel(qh, kh, vh, _mask_bias(mask, batch, keys, qh.dtype), nonbatched, scale)
    out = jnp.swapaxes(out, 1, 2)
    return jnp.reshape(out, lead + (queries, heads, dim))


def can_run_here() -> bool:
    """tri_flash needs Ampere or newer; below that alphafold3 keeps its own path.

    The pre-Ampere win would come from the sm_70/75 CUDA kernels instead, which take
    float16 and a -1e4 mask rather than bfloat16 and -1e9, so they are not wired here.
    """
    try:
        import jax

        cc = str(jax.devices()[0].compute_capability)
        cc = int(round(float(cc) * 10)) if "." in cc else int(cc)
    except Exception:
        return True
    return cc >= 80

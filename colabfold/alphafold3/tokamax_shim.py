"""
Stand in for tokamax, so alphafold3 runs on ColabFold's kernels or on plain XLA.

alphafold3 uses three names from tokamax: ``dot_product_attention``,
``gated_linear_unit`` and the ``DotProductAttentionImplementation`` annotation.
:func:`install` puts this module in their place before alphafold3 imports it.
"""
import logging
import sys

logger = logging.getLogger(__name__)

DotProductAttentionImplementation = str  # alphafold3 only uses it as an annotation


def dot_product_attention(q, k, v, *, mask=None, bias=None, implementation=None,
                          scale=None, **kwargs):
    if kwargs:
        raise TypeError(f"the tokamax shim does not implement {sorted(kwargs)}")
    from colabfold.alphafold3.attention import colabfold_attention

    try:
        out = colabfold_attention(q, k, v, mask=mask, bias=bias, scale=scale)
        if out is not None:
            return out
    except Exception as e:
        logger.warning(f"colabfold kernels declined, falling back to XLA: {e}")
    return xla_attention(q, k, v, mask=mask, bias=bias, scale=scale)


def xla_attention(q, k, v, *, mask=None, bias=None, scale=None):
    import jax
    import jax.numpy as jnp

    if scale is None:
        scale = q.shape[-1] ** -0.5
    logits = jnp.einsum("...qhd,...khd->...hqk", q, k) * scale
    if bias is not None:
        logits = logits + bias
    if mask is not None:
        logits = jnp.where(mask, logits, jnp.finfo(logits.dtype).min)
    weights = jax.nn.softmax(logits.astype(jnp.float32), axis=-1).astype(q.dtype)
    return jnp.einsum("...hqk,...khd->...qhd", weights, v)


def gated_linear_unit(x, weights, activation=None, precision=None, **kwargs):
    """``activation(x @ weights[:, 0]) * (x @ weights[:, 1])``, as tokamax defines it."""
    if kwargs:
        raise TypeError(f"the tokamax shim does not implement {sorted(kwargs)}")
    import jax.numpy as jnp

    gate = jnp.einsum("...k,kp->...p", x, weights[:, 0, :])
    projection = jnp.einsum("...k,kp->...p", x, weights[:, 1, :])
    return (activation(gate) if activation is not None else gate) * projection


def install(force: bool = False) -> str:
    """Stand in unless the real tokamax is there. Returns what will run."""
    if "alphafold3.model.model_config" in sys.modules:
        logger.warning("alphafold3 already imported tokamax; the shim will not take effect")
    if not force:
        try:
            import tokamax  # noqa: F401

            return "tokamax"
        except ImportError:
            pass
    sys.modules["tokamax"] = sys.modules[__name__]
    return "colabfold"

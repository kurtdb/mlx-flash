"""
Regression tests for StreamingProxy.__call__'s name-based mask/cache
binding (mlx-flash#7).

The old code guessed mask/cache by fixed position (args[0]/args[1]),
which silently took Ministral3/Devstral's `attn_scale` for `mask` and the
real `mask` for `cache`, dropping the real cache object. The fix binds by
the wrapped layer's own parameter names via
`inspect.signature(...).bind_partial(...)`.

Verified live against a real Devstral/Ministral3 model at the time (see
PR #7), but the PR's test plan left one box unchecked: re-confirming the
fix doesn't regress the *other* shape, `(x, mask, cache)` -- the one
Llama, Nemotron-H and Qwen3-MoE's layers all use, with mask/cache as the
1st/2nd extra positional args and nothing in between. These tests close
that gap directly, against the proxy's own binding logic in isolation
(no real model weights needed) for both shapes, plus the positional
fallback path.
"""

import mlx.core as mx
import mlx.nn as nn

from mlx_flash.engine.engine import StreamingProxy


class _FakeRegistry:
    def dispatch(self, *args, **kwargs):
        pass


class _FakeEngine:
    """Minimal stand-in for FlashEngine: StreamingProxy.__call__ only
    touches registry.dispatch, layer_strategies, and default_strategy."""
    def __init__(self):
        self.registry = _FakeRegistry()
        self.layer_strategies = {}
        from mlx_flash.engine.strategies import StandardStrategy
        self.default_strategy = StandardStrategy()


class _LlamaShapedLayer(nn.Module):
    """__call__(x, mask, cache) -- Llama/Nemotron-H/Qwen3-MoE's shape:
    mask and cache are the 1st/2nd extra positional args, nothing
    between them and x."""
    def __init__(self):
        super().__init__()
        self.seen_mask = "not called"
        self.seen_cache = "not called"

    def __call__(self, x, mask=None, cache=None):
        self.seen_mask = mask
        self.seen_cache = cache
        return x


class _DevstralShapedLayer(nn.Module):
    """__call__(x, attn_scale, mask, cache) -- Ministral3/Devstral's
    shape: attn_scale is inserted before mask, which is what broke the
    old fixed-position guess."""
    def __init__(self):
        super().__init__()
        self.seen_attn_scale = "not called"
        self.seen_mask = "not called"
        self.seen_cache = "not called"

    def __call__(self, x, attn_scale=None, mask=None, cache=None):
        self.seen_attn_scale = attn_scale
        self.seen_mask = mask
        self.seen_cache = cache
        return x


class _FakeCache:
    """Standing in for a real cache object: distinct identity from mask,
    and deliberately has no attributes a mask array/string would have,
    so a mask/cache mixup is trivially detectable by identity."""
    pass


def test_streaming_proxy_binds_mask_cache_by_name_for_llama_shaped_layer():
    """(x, mask, cache)-shaped layers (Llama/Nemotron-H/Qwen3-MoE) must
    keep getting mask and cache correctly, called either positionally or
    by keyword -- this is the shape the old fixed-position code handled
    correctly by coincidence, and the one the PR's fix must not regress."""
    mask = mx.array([1.0, 2.0])
    cache = _FakeCache()
    x = mx.array([[1.0, 2.0, 3.0]])

    layer = _LlamaShapedLayer()
    proxy = StreamingProxy(layer, layer_idx=0, engine=_FakeEngine())
    proxy(x, mask, cache)  # positional, matching how Llama-style models call their layers
    assert layer.seen_mask is mask
    assert layer.seen_cache is cache

    layer2 = _LlamaShapedLayer()
    proxy2 = StreamingProxy(layer2, layer_idx=0, engine=_FakeEngine())
    proxy2(x, mask=mask, cache=cache)  # keyword form
    assert layer2.seen_mask is mask
    assert layer2.seen_cache is cache


def test_streaming_proxy_binds_mask_cache_by_name_for_devstral_shaped_layer():
    """(x, attn_scale, mask, cache)-shaped layers (Ministral3/Devstral):
    the bug this PR fixes. Before the fix, attn_scale was silently taken
    as mask and the real mask as cache."""
    attn_scale = 0.125
    mask = mx.array([1.0, 2.0])
    cache = _FakeCache()
    x = mx.array([[1.0, 2.0, 3.0]])

    layer = _DevstralShapedLayer()
    proxy = StreamingProxy(layer, layer_idx=0, engine=_FakeEngine())
    proxy(x, attn_scale, mask, cache)

    assert layer.seen_mask is mask
    assert layer.seen_cache is cache
    assert layer.seen_mask is not attn_scale  # the exact mixup the old code had


def test_streaming_proxy_falls_back_to_positional_guess_when_signature_unbindable():
    """When inspect.signature/bind_partial itself raises (the case the
    except clause exists for -- e.g. a layer callable CPython can't
    introspect), the proxy must fall back to the old args[0]/args[1]
    positional guess rather than propagate the exception. Forced via a
    patch rather than hunting for a real object that triggers this,
    since real nn.Module layers are always introspectable -- this path
    is a safety net for the unexpected, not something any current model
    architecture hits."""
    from unittest.mock import patch

    mask = mx.array([1.0])
    cache = _FakeCache()
    x = mx.array([[1.0]])

    layer = _LlamaShapedLayer()
    proxy = StreamingProxy(layer, layer_idx=0, engine=_FakeEngine())

    with patch("inspect.signature", side_effect=TypeError("not introspectable")):
        proxy(x, mask, cache)  # must not raise

    assert layer.seen_mask is mask
    assert layer.seen_cache is cache

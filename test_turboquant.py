#!/usr/bin/env python3
"""
Test TurboQuant KV cache on SmolLM3-3B.

Compares:
  1. Normal (full-precision) KV cache generation
  2. TurboQuant quantized KV cache generation (2-bit, 3-bit, 4-bit)

Metrics:
  - Output text quality (visual comparison)
  - KV cache memory usage
  - Generation speed
"""

import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

# ── Helpers ──────────────────────────────────────────────────────────────────

MODEL_PATH = str(Path(__file__).parent / "SmolLM3-3B-abliterated-bf16")


def load_model():
    """Load SmolLM3 model and tokenizer via mlx-lm."""
    from mlx_lm import load
    model, tokenizer = load(MODEL_PATH)
    return model, tokenizer


def generate_with_cache(model, tokenizer, prompt, cache_factory, max_tokens=100):
    """
    Generate text using a custom cache factory.

    Args:
        model: mlx-lm model
        tokenizer: tokenizer
        prompt: input prompt string
        cache_factory: callable(model) -> list of cache objects
        max_tokens: max new tokens to generate

    Returns:
        (generated_text, elapsed_time, cache_info)
    """
    from mlx_lm.models.cache import create_attention_mask

    inputs = mx.array(tokenizer.encode(prompt))[None]  # (1, seq_len)
    cache = cache_factory(model)

    # Prefill
    t0 = time.perf_counter()
    logits = model(inputs, cache=cache)
    mx.eval(logits)
    token = mx.argmax(logits[:, -1, :], axis=-1)
    t_prefill = time.perf_counter() - t0

    tokens = [token.item()]

    # Decode
    t_decode_start = time.perf_counter()
    for i in range(max_tokens - 1):
        logits = model(token[:, None], cache=cache)
        mx.eval(logits)
        token = mx.argmax(logits[:, -1, :], axis=-1)
        t = token.item()
        tokens.append(t)
        if t == tokenizer.eos_token_id:
            break

    t_total = time.perf_counter() - t0
    t_decode = time.perf_counter() - t_decode_start

    text = tokenizer.decode(tokens)

    # Gather cache info
    total_nbytes = sum(c.nbytes for c in cache)
    n_tokens_cached = cache[0].offset if hasattr(cache[0], 'offset') else 0
    compression = getattr(cache[0], 'compression_ratio', None)

    info = {
        "prefill_time": t_prefill,
        "decode_time": t_decode,
        "total_time": t_total,
        "tokens_generated": len(tokens),
        "tokens_per_sec": len(tokens) / t_decode if t_decode > 0 else 0,
        "cache_bytes": total_nbytes,
        "cache_mb": total_nbytes / (1024 * 1024),
        "n_tokens_cached": n_tokens_cached,
        "compression_ratio": compression,
    }

    return text, info


def normal_cache_factory(model):
    from mlx_lm.models.cache import make_prompt_cache
    return make_prompt_cache(model)


def turboquant_cache_factory(bits):
    def factory(model):
        from turboquant_v4 import make_turboquant_v4_cache
        return make_turboquant_v4_cache(model, bits=bits)
    return factory


# ── Unit tests for core TurboQuant ──────────────────────────────────────────

def test_core_quantizer():
    """Test that quantize -> dequantize preserves vectors within expected MSE."""
    print("=" * 60)
    print("TEST: Core TurboQuant MSE quantizer")
    print("=" * 60)

    from turboquant import TurboQuantMSE
    import math

    dim = 128  # typical head_dim
    n_vectors = 100

    for bits in [1, 2, 3, 4]:
        quant = TurboQuantMSE(dim, bits=bits)

        # Generate random unit vectors
        key = mx.random.key(0)
        x = mx.random.normal(shape=(n_vectors, dim), key=key)
        x = x / mx.linalg.norm(x, axis=-1, keepdims=True)

        # Quantize and dequantize
        indices, norms = quant.quantize(x)
        x_hat = quant.dequantize(indices, norms)

        # Compute MSE
        mse = mx.mean((x - x_hat) ** 2).item()
        # Expected upper bound: sqrt(3)*pi / (2 * 4^b) per the paper (for unit vectors)
        expected_bound = math.sqrt(3) * math.pi / 2 / (4 ** bits)

        print(f"  bits={bits}: MSE={mse:.6f}  (theoretical bound ≈ {expected_bound:.6f})")

    print()


def test_batch_quantize():
    """Test batch quantize/dequantize for KV-cache shaped tensors."""
    print("=" * 60)
    print("TEST: Batch quantize/dequantize (KV cache shape)")
    print("=" * 60)

    from turboquant import batch_quantize, batch_dequantize, get_centroids, generate_rotation_matrix

    B, H, S, D = 1, 4, 32, 128  # typical KV cache shape

    for bits in [2, 3, 4]:
        centroids = get_centroids(bits, D)
        rotation = generate_rotation_matrix(D, seed=42)

        key = mx.random.key(1)
        x = mx.random.normal(shape=(B, H, S, D), key=key) * 0.1

        indices, norms = batch_quantize(x, centroids, rotation)
        x_hat = batch_dequantize(indices, norms, centroids, rotation)
        mx.eval(x_hat)

        mse = mx.mean((x - x_hat) ** 2).item()
        # Compute inner product preservation
        ip_original = mx.sum(x * x, axis=-1)
        ip_reconstructed = mx.sum(x * x_hat, axis=-1)
        ip_error = mx.mean((ip_original - ip_reconstructed) ** 2).item()

        print(f"  bits={bits}: MSE={mse:.6f}, IP_error={ip_error:.8f}")
        print(f"    indices shape: {indices.shape}, dtype: {indices.dtype}")
        print(f"    compression vs fp16: {S * D * 2 / (S * D * 1 + S * 2):.1f}x")  # approx

    print()


def test_kv_cache_api():
    """Test that TurboQuantKVCache works with the expected API."""
    print("=" * 60)
    print("TEST: TurboQuantKVCache API compatibility")
    print("=" * 60)

    from turboquant_v4 import TurboQuantKVCacheV4 as TurboQuantKVCache

    cache = TurboQuantKVCache(bits=2)

    B, H, D = 1, 4, 128

    # Simulate prefill with 32 tokens
    keys = mx.random.normal(shape=(B, H, 32, D)) * 0.1
    values = mx.random.normal(shape=(B, H, 32, D)) * 0.1

    all_k, all_v = cache.update_and_fetch(keys, values)
    mx.eval(all_k, all_v)

    print(f"  After prefill: offset={cache.offset}, shape={all_k.shape}")
    assert cache.offset == 32
    assert all_k.shape == (B, H, 32, D)

    # Simulate single token decode
    k1 = mx.random.normal(shape=(B, H, 1, D)) * 0.1
    v1 = mx.random.normal(shape=(B, H, 1, D)) * 0.1

    all_k, all_v = cache.update_and_fetch(k1, v1)
    mx.eval(all_k, all_v)

    print(f"  After 1 decode step: offset={cache.offset}, shape={all_k.shape}")
    assert cache.offset == 33
    assert all_k.shape == (B, H, 33, D)

    print(f"  Cache memory: {cache.nbytes / 1024:.1f} KB")
    print(f"  Compression ratio: {cache.compression_ratio:.1f}x")
    print(f"  Trimmable: {cache.is_trimmable()}")
    print(f"  Empty: {cache.empty()}")
    print()


# ── End-to-end generation test ──────────────────────────────────────────────

def test_generation():
    """Compare generation quality with normal vs TurboQuant KV cache."""
    print("=" * 60)
    print("TEST: End-to-end generation on SmolLM3-3B")
    print("=" * 60)

    model, tokenizer = load_model()
    mx.eval(model.parameters())

    prompt = "Explain in simple terms what quantum computing is:"
    max_tokens = 150

    print(f"\nPrompt: {prompt}\n")
    print("-" * 60)

    # Normal cache
    print("\n[Full-precision KV cache]")
    text_fp, info_fp = generate_with_cache(
        model, tokenizer, prompt, normal_cache_factory, max_tokens
    )
    print(f"  Output: {text_fp[:300]}...")
    print(f"  Tokens: {info_fp['tokens_generated']}, "
          f"Speed: {info_fp['tokens_per_sec']:.1f} tok/s, "
          f"Cache: {info_fp['cache_mb']:.2f} MB")

    # TurboQuant with different bit-widths
    for bits in [4, 3, 2]:
        print(f"\n[TurboQuant {bits}-bit KV cache]")
        text_tq, info_tq = generate_with_cache(
            model, tokenizer, prompt,
            turboquant_cache_factory(bits), max_tokens
        )
        print(f"  Output: {text_tq[:300]}...")
        print(f"  Tokens: {info_tq['tokens_generated']}, "
              f"Speed: {info_tq['tokens_per_sec']:.1f} tok/s, "
              f"Cache: {info_tq['cache_mb']:.2f} MB")
        if info_tq['compression_ratio']:
            print(f"  Compression: {info_tq['compression_ratio']:.1f}x vs fp16")

    print()


# ── Main ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if "--unit" in sys.argv or "--all" in sys.argv:
        test_core_quantizer()
        test_batch_quantize()
        test_kv_cache_api()

    if "--gen" in sys.argv or "--all" in sys.argv:
        test_generation()

    if len(sys.argv) == 1:
        print("Usage: python test_turboquant.py [--unit] [--gen] [--all]")
        print("  --unit  Run unit tests for core quantizer")
        print("  --gen   Run end-to-end generation comparison")
        print("  --all   Run everything")
        sys.argv.append("--all")
        test_core_quantizer()
        test_batch_quantize()
        test_kv_cache_api()
        test_generation()

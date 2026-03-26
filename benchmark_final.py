#!/usr/bin/env python3
"""Benchmark final : FP16 / MLX Quant / TurboQuant Fused."""

import time
from pathlib import Path
import mlx.core as mx

MODEL_PATH = str(Path(__file__).parent / "SmolLM3-3B-abliterated-bf16")

def load_model():
    from mlx_lm import load
    return load(MODEL_PATH)

def generate(model, tokenizer, prompt, cache_factory, max_tokens=200):
    inputs = mx.array(tokenizer.encode(prompt))[None]
    cache = cache_factory(model)
    prompt_len = inputs.shape[1]

    t0 = time.perf_counter()
    logits = model(inputs, cache=cache)
    mx.eval(logits)
    token = mx.argmax(logits[:, -1, :], axis=-1)
    t_prefill = time.perf_counter() - t0

    tokens = [token.item()]
    t_dec0 = time.perf_counter()
    for _ in range(max_tokens - 1):
        logits = model(token[:, None], cache=cache)
        mx.eval(logits)
        token = mx.argmax(logits[:, -1, :], axis=-1)
        t = token.item()
        tokens.append(t)
        if t == tokenizer.eos_token_id:
            break
    t_decode = time.perf_counter() - t_dec0

    text = tokenizer.decode(tokens)
    try:
        cache_bytes = sum(c.nbytes for c in cache)
    except Exception:
        cache_bytes = 0

    return {
        "text": text,
        "n_gen": len(tokens),
        "prefill_tps": prompt_len / t_prefill,
        "decode_tps": len(tokens) / t_decode,
        "cache_mb": cache_bytes / (1024**2),
    }

# --- Factories ---
def fp16(model):
    from mlx_lm.models.cache import make_prompt_cache
    return make_prompt_cache(model)

def mlx_quant(bits):
    def f(model):
        from mlx_lm.models.cache import QuantizedKVCache
        return [QuantizedKVCache(group_size=64, bits=bits) for _ in range(len(model.layers))]
    return f

def tq_fused(bits):
    def f(model):
        from turboquant_v4 import make_turboquant_v4_cache
        return make_turboquant_v4_cache(model, bits=bits)
    return f


if __name__ == "__main__":
    model, tokenizer = load_model()
    mx.eval(model.parameters())

    prompts = [
        "Explain in simple terms what quantum computing is:",
        "Write a Python function that computes the Fibonacci sequence efficiently:",
        "What are the main differences between TCP and UDP protocols?",
    ]

    configs = [
        ("FP16 (baseline)",            fp16),
        ("MLX Quant 8-bit",            mlx_quant(8)),
        ("MLX Quant 4-bit",            mlx_quant(4)),
        ("TurboQuant 4-bit (fused)",   tq_fused(4)),
        ("TurboQuant 3-bit (fused)",   tq_fused(3)),
        ("TurboQuant 2-bit (fused)",   tq_fused(2)),
    ]

    max_tokens = 200
    results = {}

    # Warmup
    generate(model, tokenizer, prompts[0], fp16, 10)

    for name, factory in configs:
        print(f"  {name} ...", end=" ", flush=True)
        runs = []
        for p in prompts:
            r = generate(model, tokenizer, p, factory, max_tokens)
            runs.append(r)

        avg_dec = sum(r['decode_tps'] for r in runs) / len(runs)
        avg_pre = sum(r['prefill_tps'] for r in runs) / len(runs)
        avg_cache = sum(r['cache_mb'] for r in runs) / len(runs)
        results[name] = {
            "decode_tps": avg_dec, "prefill_tps": avg_pre,
            "cache_mb": avg_cache, "sample": runs[0]["text"][:300],
        }
        print(f"{avg_dec:.1f} tok/s")

    ref = results["FP16 (baseline)"]["decode_tps"]

    print(f"\n{'='*100}")
    print(f"  SmolLM3-3B-abliterated-bf16 — {max_tokens} tokens — Apple Silicon (MLX)")
    print(f"{'='*100}")
    hdr = f"{'Méthode':<30} {'Décode (tok/s)':>15} {'Prefill (tok/s)':>16} {'Cache (MB)':>12} {'vs FP16':>8}"
    print(hdr)
    print("-" * len(hdr))
    for name, r in results.items():
        ratio = r['decode_tps'] / ref
        cache_str = f"{r['cache_mb']:.2f}" if r['cache_mb'] > 0 else "n/a"
        print(f"{name:<30} {r['decode_tps']:>15.1f} {r['prefill_tps']:>16.1f} {cache_str:>12} {ratio:>7.2f}x")

    print(f"\n--- Échantillons (prompt 1) ---")
    for name, r in results.items():
        print(f"\n[{name}]")
        print(r["sample"][:250])

# TurboQuant MLX

MLX implementation of [TurboQuant](https://arxiv.org/abs/2504.19874) (Zandieh et al., 2025) — online vector quantization of the KV cache with near-optimal distortion rate.

TurboQuant compresses the KV cache of LLMs via a random rotation followed by optimal scalar quantization (Lloyd-Max). The codebook centroids are **universal** (optimal for N(0,1), model-independent) and the algorithm is **data-oblivious** (no calibration needed).

**Drop-in replacement** for the mlx-lm KV cache — no modifications to mlx or mlx-lm required.

## Results

Tested on **SmolLM3-3B** on Apple Silicon (MLX):

### Speed

| Method | Decode (tok/s) | vs FP16 |
|---|---:|---:|
| FP16 (baseline) | 47.9 | 1.00x |
| MLX Quant 8-bit (native) | 42.4 | 0.89x |
| MLX Quant 4-bit (native) | 41.5 | 0.87x |
| TurboQuant 4-bit | 38.3 | 0.80x |
| TurboQuant 3-bit | 36.7 | 0.77x |
| TurboQuant 2-bit | 36.8 | 0.77x |

### KV Cache Compression

| Method | Storage | Bits/element | Compression |
|---|---:|---:|---:|
| FP16 | 14.7 MB | 16.0 | 1.0x |
| MLX Quant 4-bit (native) | 4.1 MB | 4.5 | 3.6x |
| TurboQuant 4-bit | 3.8 MB | 4.1 | 3.9x |
| TurboQuant 3-bit | 3.1 MB | 3.4 | 4.7x |
| **TurboQuant 2-bit** | **2.0 MB** | **2.1** | **7.5x** |

### Long-Context Projections

| Context length | FP16 | MLX Quant 4-bit | TurboQuant 2-bit |
|---|---:|---:|---:|
| 4k tokens | 1.1 GB | 0.3 GB | 0.15 GB |
| 32k tokens | 9.0 GB | 2.5 GB | 1.2 GB |
| 128k tokens | 36 GB | 10 GB | 4.8 GB |

## Installation

```bash
# Prerequisites
pip install mlx mlx-lm

# Clone
git clone https://github.com/votre-user/turboquantmlx.git
cd turboquantmlx
```

No additional dependencies — the code only uses `mlx` and `numpy`.

For Lloyd-Max centroids beyond 4 bits (optional):

```bash
pip install scipy
```

## Usage

### With mlx-lm

```python
from mlx_lm import load
from turboquant_v4 import make_turboquant_v4_cache

# Load any model
model, tokenizer = load("your-model")

# Create a TurboQuant cache (drop-in replacement)
cache = make_turboquant_v4_cache(model, bits=2)  # 2, 3, or 4 bits

# Use as usual
import mlx.core as mx

inputs = mx.array(tokenizer.encode("Hello"))[None]
logits = model(inputs, cache=cache)
```

### Choosing a bit-width

| Bits | Compression | Quality | Recommended use |
|---|---:|---|---|
| 4 | 3.9x | Excellent | Default, best trade-off |
| 3 | 4.7x | Very good | Long contexts (32k+) |
| 2 | 7.5x | Acceptable | Very long contexts / limited memory |

### Advanced memory management

```python
from turboquant_v4 import TurboQuantKVCacheV4

cache = [TurboQuantKVCacheV4(bits=2) for _ in range(num_layers)]

# ... after prefill, free the dequantized buffer
for c in cache:
    c.evict_buffer()  # frees ~14.7 MB, keeps packed storage (~2 MB)

# ... reconstruct on demand
for c in cache:
    c.restore_buffer()  # rebuilds from packed storage
```

## How It Works

The TurboQuant algorithm in 4 steps:

1. **Random rotation** — Multiply the KV vector by an orthogonal matrix (QR of a Gaussian matrix). After rotation, each coordinate follows a Beta distribution that converges to N(0, 1/d) in high dimensions.

2. **Optimal scalar quantization** — Each coordinate is independently quantized to the nearest Lloyd-Max centroid. The centroids are universal (precomputed for N(0,1), scaled by 1/√d).

3. **Bit-packing** — The b-bit indices are packed into uint32 (e.g. 16 two-bit values per uint32).

4. **Dequantization** — Centroid lookup + inverse rotation + rescaling by the original norm.

### Why it's optimal

TurboQuant provides formal guarantees that scalar quantizers (like `mx.quantize`) do not:

- **MSE**: distortion ≤ (√3·π/2) · 4⁻ᵇ — within a ~2.7 factor of the Shannon lower bound
- **Inner product**: unbiased estimator (`prod` variant) — critical for attention
- **Data-oblivious**: works on any distribution, no calibration needed

## Tests

```bash
# Unit tests (core quantizer + cache API)
python test_turboquant.py --unit

# End-to-end generation comparison (requires a model)
python test_turboquant.py --gen

# Full benchmark
python benchmark_final.py
```

## Project Structure

```
turboquant.py          Core algorithm (rotation, Lloyd-Max, quantize/dequantize)
turboquant_v4.py       Recommended KV cache — fused native ops + bit-packed storage
turboquant_metal.py    Custom Metal kernels (experimental, see RESULTS.md)
test_turboquant.py     Unit tests and generation tests
benchmark_final.py     Comparative benchmark
RESULTS.md             Detailed results and analysis
```

## References

- [TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate](https://arxiv.org/abs/2504.19874) — Zandieh, Daliri, Hadian, Mirrokni (2025)
- [MLX](https://github.com/ml-explore/mlx) — Apple Machine Learning Framework
- [mlx-lm](https://github.com/ml-explore/mlx-lm) — Language Models on MLX

## License

MIT

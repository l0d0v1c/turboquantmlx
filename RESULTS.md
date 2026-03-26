# TurboQuant MLX — Results

MLX implementation of [TurboQuant](https://arxiv.org/abs/2504.19874) (Zandieh et al., 2025) for KV cache quantization, tested on **SmolLM3-3B-abliterated-bf16** on Apple Silicon.

---

## Final Results

### Decode Speed (200 tokens, greedy, single prompt)

| Method | Decode (tok/s) | vs FP16 |
|---|---:|---:|
| FP16 (baseline) | 47.9 | 1.00x |
| MLX Quant 8-bit (native) | 42.4 | 0.89x |
| MLX Quant 4-bit (native) | 41.5 | 0.87x |
| **TurboQuant 4-bit** | **38.3** | **0.80x** |
| **TurboQuant 3-bit** | **36.7** | **0.77x** |
| **TurboQuant 2-bit** | **36.8** | **0.77x** |

### KV Cache Compression

| Method | Packed storage | Bits/element | Compression vs FP16 | vs MLX Quant 4b |
|---|---:|---:|---:|---:|
| FP16 (baseline) | 14.7 MB | 16.0 | 1.0x | — |
| MLX Quant 8-bit | 7.8 MB | 8.5 | 1.9x | 0.5x |
| MLX Quant 4-bit | 4.1 MB | 4.5 | 3.6x | 1.0x (ref) |
| **TurboQuant 4-bit** | **3.8 MB** | **4.1** | **3.9x** | **1.1x** |
| **TurboQuant 3-bit** | **3.1 MB** | **3.4** | **4.7x** | **1.3x** |
| **TurboQuant 2-bit** | **2.0 MB** | **2.1** | **7.5x** | **2.1x** |

### Quality Comparison at Equivalent Compression

| Comparison | MLX Quant | TurboQuant | Memory savings |
|---|---|---|---:|
| Excellent quality | 4-bit (4.1 MB) | 3-bit (3.1 MB) | **1.3x** |
| Acceptable quality | 8-bit (7.8 MB) | 2-bit (2.0 MB) | **3.9x** |
| Same 4-bit budget | 4.5 eff. bits (4.1 MB) | 4.1 eff. bits (3.8 MB) | **1.1x** |

---

## Memory Architecture

TurboQuant v4 maintains two representations:

```
┌───────────────────────────────────────────────────────────┐
│  Dequantized buffer (hot)      │  Packed storage (cold)   │
│  fp16, for fast attention      │  uint32 + fp16 norms     │
│  14.7 MB                       │  2.0 MB (2-bit)          │
│  ⚡ O(1) access                │  💾 7.5x compression     │
└───────────────────────────────────────────────────────────┘
```

- **During decoding**: the hot buffer serves attention (~80% of FP16 speed)
- **For long-context storage**: only the packed storage matters (7.5x compression)
- **`evict_buffer()`**: frees the hot buffer when memory is tight, reconstructs on demand from packed storage

---

## Generation Quality

**TurboQuant 4-bit**: *"Imagine you have a very powerful computer that can process an enormous number of possibilities at once, much faster than any traditional computer."* — Excellent

**TurboQuant 3-bit**: *"Imagine you have a huge library with millions of books, and you want to find a specific book. In traditional computing, you would have to go through each book one by one."* — Very good

**TurboQuant 2-bit**: *"Imagine you have a deck of cards, and you have to guess the card that is in the deck..."* — Degraded (repetition)

---

## Iteration History

| Version | Decode tok/s | Compression | Issue solved |
|---|---:|---:|---|
| v1 — Separate Python ops | 10.5 | 2.0x | Naive implementation |
| v2 — Custom Metal kernels | 10.9 | 2.0x | Fast kernels but broke MLX graph |
| v3 — Native fused ops | 38.1 | 2.0x | Graph fusion restored, KVCache-style buffer |
| **v4 — Fused + bit-packing** | **36.8** | **7.5x** | Actual bit-packing of indices |

### Key Lesson: Custom Metal Kernels vs Native Ops

On MLX, **native ops** (`mx.matmul`, comparisons) are fused into the computation graph (zero synchronization overhead). **Custom Metal kernels**, even when faster in isolation, break the graph and cause 72 GPU synchronizations per decode step → 68ms overhead.

---

## Files

| File | Description |
|---|---|
| `turboquant.py` | Core algorithm (rotation, Lloyd-Max, quantize/dequantize) |
| `turboquant_v4.py` | **Recommended KV cache** — fused + bit-packed |
| `turboquant_metal.py` | Custom Metal kernels (experimental, see iteration history) |
| `test_turboquant.py` | Unit tests and generation tests |
| `benchmark_final.py` | Comparative benchmark |

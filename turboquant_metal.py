"""
TurboQuant Metal Kernels — Fused rotation + quantization on Apple Silicon GPU.

Two custom Metal kernels:
  1. turboquant_encode: normalize → rotate → quantize  (single GPU dispatch)
  2. turboquant_decode: lookup → inverse-rotate → rescale (single GPU dispatch)

These replace 3-4 separate MLX ops with a single GPU dispatch each,
eliminating intermediate memory allocations.

NOTE: While faster in isolation (1.6x vs Python ops), custom Metal kernels
break the MLX computation graph fusion. When called 72 times per decode step
(36 layers × K+V), this causes ~68ms of GPU synchronization overhead.
For production use, prefer the native-ops implementation in turboquant_v4.py.
Kept here as reference and for potential future MLX improvements.
"""

import math
import mlx.core as mx


# ---------------------------------------------------------------------------
# Metal kernel source: FUSED QUANTIZE
#
# Each threadgroup handles one vector (D elements).
# Step 1: compute L2 norm (parallel reduction via shared memory)
# Step 2: normalize
# Step 3: rotate (matrix-vector multiply via shared memory)
# Step 4: quantize via boundary comparison
# ---------------------------------------------------------------------------

_QUANTIZE_SOURCE = """
    // Thread identifies which vector and which element
    uint vec_id  = thread_position_in_grid.y;   // which vector
    uint elem_id = thread_position_in_grid.x;   // which element in vector [0..D)
    uint local_id = thread_index_in_threadgroup;

    if (vec_id >= n_vectors || elem_id >= D) return;

    // --- Step 1: compute L2 norm of this vector ---
    float val = static_cast<float>(x[vec_id * D + elem_id]);
    float sq = val * val;

    // Use threadgroup shared memory for tree reduction
    threadgroup float shared_sq[MAX_D];
    shared_sq[local_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = D / 2; stride > 0; stride >>= 1) {
        if (local_id < stride) {
            shared_sq[local_id] += shared_sq[local_id + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float norm = sqrt(shared_sq[0]);
    float safe_norm = max(norm, 1e-8f);

    // Write norm (only one thread per vector)
    if (elem_id == 0) {
        norms[vec_id] = static_cast<T>(norm);
    }

    // --- Step 2: normalize ---
    float x_normed = val / safe_norm;

    // --- Step 3: rotate (mat-vec via shared memory) ---
    threadgroup float shared_x[MAX_D];
    shared_x[elem_id] = x_normed;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float y_val = 0.0;
    for (uint j = 0; j < D; j++) {
        y_val += static_cast<float>(rotation[elem_id * D + j]) * shared_x[j];
    }

    // --- Step 4: quantize via boundary comparison ---
    uint idx = 0;
    for (uint b = 0; b < n_boundaries; b++) {
        if (y_val > static_cast<float>(boundaries[b])) {
            idx++;
        }
    }
    indices[vec_id * D + elem_id] = static_cast<uint8_t>(idx);
"""


# ---------------------------------------------------------------------------
# Metal kernel source: FUSED DEQUANTIZE
#
# Step 1: load centroid values into shared memory
# Step 2: inverse-rotate (multiply by rotation^T via shared memory)
# Step 3: rescale by norm
# ---------------------------------------------------------------------------

_DEQUANTIZE_SOURCE = """
    uint vec_id  = thread_position_in_grid.y;
    uint elem_id = thread_position_in_grid.x;

    if (vec_id >= n_vectors || elem_id >= D) return;

    // --- Step 1: load centroid values into shared memory ---
    threadgroup float shared_c[MAX_D];
    uint my_idx = static_cast<uint>(indices[vec_id * D + elem_id]);
    shared_c[elem_id] = static_cast<float>(centroids[my_idx]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // --- Step 2: inverse rotate: x_hat[elem_id] = sum_j rotation[j, elem_id] * c[j] ---
    float x_val = 0.0;
    for (uint j = 0; j < D; j++) {
        x_val += static_cast<float>(rotation[j * D + elem_id]) * shared_c[j];
    }

    // --- Step 3: rescale by norm ---
    float norm = static_cast<float>(norms[vec_id]);
    x_val *= norm;

    out[vec_id * D + elem_id] = static_cast<T>(x_val);
"""


# ---------------------------------------------------------------------------
# Python wrappers
# ---------------------------------------------------------------------------

_quantize_kernel = None
_dequantize_kernel = None


def _get_quantize_kernel():
    global _quantize_kernel
    if _quantize_kernel is None:
        _quantize_kernel = mx.fast.metal_kernel(
            name="turboquant_encode",
            input_names=["x", "rotation", "boundaries"],
            output_names=["indices", "norms"],
            source=_QUANTIZE_SOURCE,
        )
    return _quantize_kernel


def _get_dequantize_kernel():
    global _dequantize_kernel
    if _dequantize_kernel is None:
        _dequantize_kernel = mx.fast.metal_kernel(
            name="turboquant_decode",
            input_names=["indices", "norms", "centroids", "rotation"],
            output_names=["out"],
            source=_DEQUANTIZE_SOURCE,
        )
    return _dequantize_kernel


def metal_quantize(x, rotation, boundaries, centroids):
    """
    Fused TurboQuant quantization via Metal kernel.

    Args:
        x: (B, H, S, D) or (N, D) input tensor
        rotation: (D, D) orthogonal rotation matrix
        boundaries: (L-1,) decision boundaries
        centroids: (L,) centroid values (unused, for API compat)

    Returns:
        indices: same shape as x, uint8
        norms: x.shape[:-1], float32
    """
    original_shape = x.shape
    D = original_shape[-1]
    x_flat = x.reshape(-1, D).astype(mx.float32)
    N = x_flat.shape[0]
    n_boundaries = boundaries.shape[0]

    kernel = _get_quantize_kernel()
    tg_x = min(D, 256)

    indices, norms = kernel(
        inputs=[x_flat, rotation.astype(mx.float32), boundaries.astype(mx.float32)],
        template=[
            ("T", mx.float32),
            ("D", D),
            ("MAX_D", D),
            ("n_boundaries", n_boundaries),
            ("n_vectors", N),
        ],
        grid=(D, N, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(N, D), (N,)],
        output_dtypes=[mx.uint8, mx.float32],
    )

    return indices.reshape(original_shape), norms.reshape(original_shape[:-1])


def metal_dequantize(indices, norms, centroids, rotation, dtype=mx.float32):
    """
    Fused TurboQuant dequantization via Metal kernel.

    Args:
        indices: (..., D) uint8
        norms: (...,) per-vector norms
        centroids: (L,) centroid values
        rotation: (D, D) orthogonal rotation matrix

    Returns:
        Reconstructed tensor, same shape as indices
    """
    original_shape = indices.shape
    D = original_shape[-1]
    N = indices.reshape(-1, D).shape[0]

    kernel = _get_dequantize_kernel()
    tg_x = min(D, 256)

    out = kernel(
        inputs=[indices.reshape(N, D), norms.reshape(N).astype(mx.float32),
                centroids.astype(mx.float32), rotation.astype(mx.float32)],
        template=[
            ("T", mx.float32),
            ("D", D),
            ("MAX_D", D),
            ("n_vectors", N),
        ],
        grid=(D, N, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(N, D)],
        output_dtypes=[mx.float32],
    )[0]

    if dtype != mx.float32:
        out = out.astype(dtype)
    return out.reshape(original_shape)


def compute_boundaries(centroids):
    """Midpoints between consecutive sorted centroids."""
    return (centroids[:-1] + centroids[1:]) / 2.0

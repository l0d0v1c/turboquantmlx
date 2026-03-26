"""
TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate

MLX implementation of the TurboQuant algorithm from:
"TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate"
(Zandieh et al., 2025)

Two variants:
  - TurboQuant_mse: optimized for MSE (Algorithm 1)
  - TurboQuant_prod: optimized for inner product (Algorithm 2)
"""

import math
from typing import Tuple

import mlx.core as mx
import numpy as np


# ---------------------------------------------------------------------------
# Pre-computed optimal Lloyd-Max centroids for N(0,1).
# In high dimensions d, each coordinate of a randomly rotated unit vector
# follows approximately N(0, 1/d). We store centroids for N(0,1) and scale
# by 1/sqrt(d) at usage time.
# ---------------------------------------------------------------------------

def _lloyd_max_gaussian(bits: int, num_iters: int = 300) -> np.ndarray:
    """Compute optimal Lloyd-Max centroids for N(0,1) with given bit-width."""
    from scipy import stats
    n_levels = 2 ** bits
    # Initialize with uniform quantile spacing
    quantiles = np.linspace(0, 1, n_levels + 1)[1:-1]
    boundaries = stats.norm.ppf(quantiles)
    boundaries = np.concatenate([[-1e10], boundaries, [1e10]])

    centroids = np.zeros(n_levels)
    for _ in range(num_iters):
        for i in range(n_levels):
            lo, hi = boundaries[i], boundaries[i + 1]
            num = stats.norm.pdf(lo) - stats.norm.pdf(hi)
            den = stats.norm.cdf(hi) - stats.norm.cdf(lo)
            if den > 1e-15:
                centroids[i] = num / den
            else:
                centroids[i] = (lo + hi) / 2.0

        boundaries = np.concatenate([
            [-1e10],
            (centroids[:-1] + centroids[1:]) / 2.0,
            [1e10],
        ])

    return np.sort(centroids)


# Pre-compute centroids for bits 1-4 at import time (fast, no scipy needed for these)
# These are the well-known optimal Lloyd-Max centroids for N(0,1):
CENTROIDS = {
    1: np.array([-0.79788456, 0.79788456]),
    2: np.array([-1.51041761, -0.45278003, 0.45278003, 1.51041761]),
    3: np.array([-2.1519457, -1.34390928, -0.75600528, -0.24509418,
                  0.24509418,  0.75600528,  1.34390928,  2.1519457]),
    4: np.array([-2.73257582, -2.06900169, -1.61803054, -1.25621626,
                 -0.94232753, -0.65674915, -0.38804201, -0.12839288,
                  0.12839288,  0.38804201,  0.65674915,  0.94232753,
                  1.25621626,  1.61803054,  2.06900169,  2.73257582]),
}


def get_centroids(bits: int, dim: int) -> mx.array:
    """
    Get optimal centroids for b-bit quantization, scaled by 1/sqrt(d).
    """
    if bits <= 0:
        raise ValueError("bits must be >= 1")

    if bits in CENTROIDS:
        c = CENTROIDS[bits]
    else:
        c = _lloyd_max_gaussian(bits)

    return mx.array(c / math.sqrt(dim), dtype=mx.float32)


def generate_rotation_matrix(d: int, seed: int = 42) -> mx.array:
    """
    Generate a random orthogonal rotation matrix via QR decomposition.
    Shape: (d, d). QR runs on CPU (not yet supported on GPU in MLX).
    """
    key = mx.random.key(seed)
    G = mx.random.normal(shape=(d, d), key=key)
    mx.eval(G)
    # QR must run on CPU in MLX
    Q, R = mx.linalg.qr(G, stream=mx.cpu)
    mx.eval(Q, R)
    # Ensure proper rotation (correct sign convention)
    signs = mx.sign(mx.diag(R))
    signs = mx.where(signs == 0, 1.0, signs)
    Q = Q * signs[None, :]
    mx.eval(Q)
    return Q


def generate_projection_matrix(d: int, seed: int = 123) -> mx.array:
    """Generate random Gaussian projection matrix S for QJL. Shape: (d, d)."""
    key = mx.random.key(seed)
    return mx.random.normal(shape=(d, d), key=key)


# ---------------------------------------------------------------------------
# TurboQuant MSE (Algorithm 1)
# ---------------------------------------------------------------------------

class TurboQuantMSE:
    """
    TurboQuant optimized for MSE (Algorithm 1).

    Steps:
      1. Rotate input: y = Pi @ x
      2. Quantize each coordinate to nearest centroid -> index
      3. Dequantize: look up centroids, rotate back: x_hat = Pi^T @ y_hat
    """

    def __init__(self, dim: int, bits: int = 2, seed: int = 42):
        self.dim = dim
        self.bits = bits
        self.n_levels = 2 ** bits
        self.centroids = get_centroids(bits, dim)
        self.rotation = generate_rotation_matrix(dim, seed=seed)

    def quantize(self, x: mx.array) -> Tuple[mx.array, mx.array]:
        """
        Quantize vectors x of shape (..., d).
        Returns (indices, norms) with indices as uint8.
        """
        shape = x.shape
        d = shape[-1]
        x_flat = x.reshape(-1, d)

        norms = mx.linalg.norm(x_flat, axis=-1, keepdims=True)
        safe_norms = mx.maximum(norms, 1e-8)
        x_normalized = x_flat / safe_norms

        # Rotate
        y = x_normalized @ self.rotation.T

        # Scalar quantize: find nearest centroid per coordinate
        diffs = mx.abs(y[..., None] - self.centroids[None, None, :])
        indices = mx.argmin(diffs, axis=-1).astype(mx.uint8)

        return indices.reshape(shape), norms.squeeze(-1).reshape(shape[:-1])

    def dequantize(self, indices: mx.array, norms: mx.array) -> mx.array:
        """Dequantize from indices and norms."""
        shape = indices.shape
        d = shape[-1]
        idx_flat = indices.reshape(-1, d).astype(mx.int32)
        norms_flat = norms.reshape(-1, 1)

        y_hat = self.centroids[idx_flat]
        x_hat = y_hat @ self.rotation
        x_hat = x_hat * norms_flat

        return x_hat.reshape(shape)


# ---------------------------------------------------------------------------
# TurboQuant Prod (Algorithm 2) - with QJL correction
# ---------------------------------------------------------------------------

class TurboQuantProd:
    """
    TurboQuant optimized for inner product (Algorithm 2).
    Uses TurboQuant_mse with (b-1) bits + QJL on residual.
    """

    def __init__(self, dim: int, bits: int = 2, seed: int = 42):
        if bits < 2:
            raise ValueError("TurboQuantProd requires bits >= 2")
        self.dim = dim
        self.bits = bits
        self.mse_quant = TurboQuantMSE(dim, bits=bits - 1, seed=seed)
        self.proj_matrix = generate_projection_matrix(dim, seed=seed + 1000)

    def quantize(self, x: mx.array) -> Tuple[mx.array, mx.array, mx.array, mx.array]:
        """Returns: (mse_indices, norms, qjl_signs, residual_norms)"""
        indices, norms = self.mse_quant.quantize(x)
        x_hat = self.mse_quant.dequantize(indices, norms)

        r = x - x_hat
        r_flat = r.reshape(-1, self.dim)
        r_norms = mx.linalg.norm(r_flat, axis=-1).reshape(x.shape[:-1])

        qjl = mx.sign(r_flat @ self.proj_matrix.T).reshape(x.shape)

        return indices, norms, qjl, r_norms

    def dequantize(self, indices, norms, qjl, r_norms) -> mx.array:
        x_mse = self.mse_quant.dequantize(indices, norms)

        d = self.dim
        qjl_flat = qjl.reshape(-1, d)
        r_norms_flat = r_norms.reshape(-1, 1)

        x_qjl = math.sqrt(math.pi / 2) / d * r_norms_flat * (qjl_flat @ self.proj_matrix)
        x_qjl = x_qjl.reshape(x_mse.shape)

        return x_mse + x_qjl


# ---------------------------------------------------------------------------
# Batch quantize/dequantize for KV cache tensors
# Shape: (B, n_heads, seq_len, head_dim)
# ---------------------------------------------------------------------------

def _compute_boundaries(centroids: mx.array) -> mx.array:
    """Compute decision boundaries (midpoints between consecutive centroids)."""
    return (centroids[:-1] + centroids[1:]) / 2.0


def batch_quantize(x: mx.array, centroids: mx.array, rotation: mx.array,
                   boundaries: mx.array = None):
    """
    Quantize a KV cache tensor.

    Args:
        x: (B, n_heads, S, head_dim)
        centroids: (n_levels,) scaled centroids (sorted)
        rotation: (head_dim, head_dim) orthogonal matrix
        boundaries: precomputed decision boundaries (optional)

    Returns:
        indices: (B, n_heads, S, head_dim) uint8
        norms: (B, n_heads, S) float
    """
    norms = mx.linalg.norm(x, axis=-1)  # (B, H, S)
    safe_norms = mx.maximum(norms, 1e-8)
    x_norm = x / safe_norms[..., None]

    # Rotate last dim
    y = x_norm @ rotation.T  # (B, H, S, D)

    # Use boundary-based assignment (faster than argmin for sorted centroids)
    if boundaries is None:
        boundaries = _compute_boundaries(centroids)

    # For each value, count how many boundaries it exceeds
    # boundaries shape: (L-1,), y shape: (B,H,S,D)
    # Result: index = number of boundaries exceeded
    indices = mx.zeros(y.shape, dtype=mx.uint8)
    for i in range(boundaries.shape[0]):
        indices = indices + (y > boundaries[i]).astype(mx.uint8)

    return indices, norms


def batch_dequantize(indices: mx.array, norms: mx.array,
                     centroids: mx.array, rotation: mx.array) -> mx.array:
    """
    Dequantize a KV cache tensor.

    Args:
        indices: (B, n_heads, S, head_dim) uint8
        norms: (B, n_heads, S) float
        centroids: (n_levels,) scaled centroids
        rotation: (head_dim, head_dim) orthogonal matrix

    Returns:
        x_hat: (B, n_heads, S, head_dim) float
    """
    y_hat = centroids[indices.astype(mx.int32)]
    x_hat = y_hat @ rotation
    x_hat = x_hat * norms[..., None]
    return x_hat

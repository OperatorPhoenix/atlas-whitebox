"""Decode the stored Inkling 2 Mini expert matrices.

The default uses the Transformers v5.24.0 converter's float32 stores.
Float64 is a separate evaluation of the stored-weight formula. Expert
activation quantization belongs to the consuming kernel.
"""
import numpy as np
_E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)

def _byte_words(words, name):
    words = np.asarray(words)
    if words.dtype != np.dtype(np.uint8):
        raise ValueError(f'{name} must contain unsigned byte words')
    return words

def _compute_dtype(dtype):
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError('Inkling coefficient arithmetic must be float32 or float64')
    return dtype

def _e4m3fn(words, dtype):
    magnitude = words & 127
    if np.any(magnitude == 127):
        raise ValueError('E4M3FN NaN is outside the finite weight domain')
    exponent = (magnitude >> 3).astype(np.int16)
    fraction = magnitude & 7
    significand = np.where(exponent == 0, fraction, 8 + fraction)
    decoded = np.ldexp(significand.astype(dtype), np.maximum(exponent, 1) - 10)
    return np.where(words & 128, -decoded, decoded)

def _layout(weight, scales, bytes_per_block):
    if weight.ndim != 3 or scales.ndim != 3:
        raise ValueError('Inkling expert arrays must have expert, row and column axes')
    if min(weight.shape) <= 0 or scales.shape[:2] != weight.shape[:2] or scales.shape[-1] * bytes_per_block != weight.shape[-1]:
        raise ValueError('Inkling block scales do not align with the weight array')

def _finite(decoded):
    if not np.isfinite(decoded).all():
        raise ValueError('Decoded Inkling weights must be finite')
    return decoded

def decode_nvfp4(packed, block_scales, amax, denominator, *, dtype=np.float32):
    """Decode E2M1 bytes, E4M3FN blocks and the per-expert outer factor."""
    dtype = _compute_dtype(dtype)
    packed = _byte_words(packed, 'NVFP4 weight')
    block_scales = _byte_words(block_scales, 'NVFP4 scale')
    _layout(packed, block_scales, bytes_per_block=8)
    amax = np.asarray(amax)
    denominator = np.asarray(denominator)
    if amax.dtype != np.dtype(np.float32) or amax.shape != (packed.shape[0],) or denominator.dtype != np.dtype(np.float32) or (denominator.shape != (1,)) or (not np.isfinite(amax).all()) or np.any(amax < 0) or (not np.isfinite(denominator).all()) or (denominator[0] <= 0):
        raise ValueError('NVFP4 requires finite nonnegative expert amax and a positive FP32 denominator')
    block_scales = _e4m3fn(block_scales, dtype)
    nibbles = np.stack((packed & 15, packed >> 4), axis=-1)
    values = _E2M1[nibbles].astype(dtype, copy=False).reshape(*block_scales.shape, 16)
    with np.errstate(over='ignore', invalid='ignore'):
        factor = amax.astype(dtype) / denominator.astype(dtype)
        values *= block_scales[..., None]
        values *= factor[:, None, None, None]
    return _finite(values.reshape(*packed.shape[:2], packed.shape[-1] * 2))

def decode_mxfp8(weight, block_scales, *, dtype=np.float32):
    """Decode finite E4M3FN words and the corresponding UE8M0 block scales."""
    dtype = _compute_dtype(dtype)
    weight = _byte_words(weight, 'MXFP8 weight')
    block_scales = _byte_words(block_scales, 'MXFP8 scale')
    _layout(weight, block_scales, bytes_per_block=32)
    if np.any(block_scales == 255):
        raise ValueError('UE8M0 NaN is outside the finite scale domain')
    values = _e4m3fn(weight, dtype).reshape(*block_scales.shape, 32)
    with np.errstate(over='ignore', invalid='ignore'):
        decoded = np.ldexp(values, (block_scales.astype(np.int16) - 127)[..., None])
    return _finite(decoded.reshape(weight.shape))

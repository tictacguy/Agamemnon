"""aga_format.py — writer for the agamemnon on-disk weight container.

Mirrors engine/include/aga/weights_format.hpp exactly. A weight file is a flat
sequence of 128-byte tensor headers, each followed by data [+ scales [+ zeros]].
"""
import struct
import numpy as np

# DType enum — must match aga::DType in engine/include/aga/dtype.hpp
DT_F32 = 0
DT_F16 = 1
DT_BF16 = 2
DT_F8_E4M3 = 3
DT_I8 = 4
DT_I4 = 5
DT_NF4 = 6

MAGIC = b"AGTN"
HEADER_SIZE = 128
MAX_DIMS = 6
FLAG_HAS_SCALES = 1 << 0
FLAG_HAS_ZEROS = 1 << 1

# '<' little-endian: magic(4s) name(32s) dtype/group/flags/ndim(4I) dims(6Q)
#   data/scales/zeros(3Q) reserved(4x) -> 4+32+16+48+24+4 = 128
_HDR = struct.Struct("<4s32sIIII6QQQQ4x")
assert _HDR.size == HEADER_SIZE, _HDR.size


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Round-to-nearest-even truncation of float32 -> bfloat16 (uint16)."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u = a.view(np.uint32)
    # round-to-nearest-even
    rounding_bias = ((u >> 16) & 1) + np.uint32(0x7FFF)
    u = (u.astype(np.uint64) + rounding_bias).astype(np.uint32)
    bf16 = (u >> 16).astype(np.uint16)
    return bf16.tobytes()


def _pack_header(name, dtype, group_size, flags, dims, data_bytes, scales_bytes, zeros_bytes):
    if len(name) > 32:
        raise ValueError(f"tensor name too long: {name}")
    d = list(dims) + [0] * (MAX_DIMS - len(dims))
    return _HDR.pack(
        MAGIC, name.encode("utf-8"),
        dtype, group_size, flags, len(dims),
        d[0], d[1], d[2], d[3], d[4], d[5],
        data_bytes, scales_bytes, zeros_bytes,
    )


class TensorFileWriter:
    """Accumulates named tensors then writes them to one .bin file."""

    def __init__(self):
        self._buf = bytearray()

    def add(self, name, array, dtype=DT_F32, group_size=0, scales=None, zeros=None):
        array = np.asarray(array)
        dims = list(array.shape)

        if dtype == DT_F32:
            data = np.ascontiguousarray(array, dtype=np.float32).tobytes()
        elif dtype == DT_F16:
            data = np.ascontiguousarray(array, dtype=np.float16).tobytes()
        elif dtype == DT_BF16:
            data = f32_to_bf16_bytes(array)
        elif dtype == DT_I8:
            data = np.ascontiguousarray(array, dtype=np.int8).tobytes()
        elif dtype in (DT_I4, DT_NF4):
            # array already holds 4-bit codes (uint8 in [0,15]); pack two per byte.
            codes = np.ascontiguousarray(array, dtype=np.uint8).reshape(-1)
            if codes.size % 2 == 1:
                codes = np.append(codes, np.uint8(0))
            packed = (codes[0::2] | (codes[1::2] << 4)).astype(np.uint8)
            data = packed.tobytes()
        else:
            raise ValueError(f"unsupported dtype {dtype}")

        flags = 0
        scales_bytes = zeros_bytes = 0
        scales_data = zeros_data = b""
        if scales is not None:
            flags |= FLAG_HAS_SCALES
            scales_data = np.ascontiguousarray(scales, dtype=np.float32).tobytes()
            scales_bytes = len(scales_data)
        if zeros is not None:
            flags |= FLAG_HAS_ZEROS
            zeros_data = np.ascontiguousarray(zeros, dtype=np.float32).tobytes()
            zeros_bytes = len(zeros_data)

        self._buf += _pack_header(name, dtype, group_size, flags, dims,
                                  len(data), scales_bytes, zeros_bytes)
        self._buf += data + scales_data + zeros_data

    def write(self, path):
        with open(path, "wb") as f:
            f.write(self._buf)


# --------------------------------------------------------------------------
# Quantization helpers (numpy)
# --------------------------------------------------------------------------
def quantize_int8_perrow(w: np.ndarray):
    """Symmetric per-row int8. Returns (int8 codes [R,C], scales [R])."""
    w = np.ascontiguousarray(w, dtype=np.float32)
    amax = np.max(np.abs(w), axis=1, keepdims=True)
    amax = np.where(amax == 0, 1.0, amax)
    scale = amax / 127.0
    codes = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
    return codes, scale.reshape(-1).astype(np.float32)


def quantize_int4_group(w: np.ndarray, group_size=128):
    """Asymmetric per-group int4 along the input dim.

    Returns (codes uint8 [R,C] in [0,15], scales [R*n_groups], zeros [R*n_groups]).
    """
    w = np.ascontiguousarray(w, dtype=np.float32)
    R, C = w.shape
    n_groups = (C + group_size - 1) // group_size
    codes = np.zeros((R, C), dtype=np.uint8)
    scales = np.zeros((R, n_groups), dtype=np.float32)
    zeros = np.zeros((R, n_groups), dtype=np.float32)
    for g in range(n_groups):
        lo, hi = g * group_size, min((g + 1) * group_size, C)
        block = w[:, lo:hi]
        wmin = block.min(axis=1)
        wmax = block.max(axis=1)
        scale = (wmax - wmin) / 15.0
        scale = np.where(scale == 0, 1.0, scale)
        zp = np.round(-wmin / scale)
        q = np.clip(np.round(block / scale[:, None] + zp[:, None]), 0, 15).astype(np.uint8)
        codes[:, lo:hi] = q
        scales[:, g] = scale
        zeros[:, g] = zp
    return codes, scales.reshape(-1), zeros.reshape(-1)

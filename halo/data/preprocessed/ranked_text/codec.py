"""Guarded C ABI for the immutable BPE graph. No text or output is stored in the graph."""

import ctypes as ct
import hashlib
import json
from pathlib import Path
from weakref import finalize

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from tokenizers.normalizers import NFC

_PTR = ct.c_void_p
_SIZE = ct.c_size_t
_NFC = ct.CFUNCTYPE(ct.c_int64, _PTR, _SIZE, _PTR, _SIZE)
_MAX_ID = (1 << 31) - 1


def _load_lib(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path.resolve()))
    lib.rt_open.argtypes = [ct.c_char_p, _SIZE]
    lib.rt_open.restype = _PTR
    lib.rt_close.argtypes = [_PTR]
    lib.rt_close.restype = None
    lib.rt_encode.argtypes = [_PTR, _PTR, _SIZE, _PTR, ct.c_uint32, ct.c_int, _PTR, _SIZE, _PTR, _NFC]
    lib.rt_encode.restype = ct.c_int64
    return lib


@_NFC
def _apply_nfc(source: int, length: int, dest: int, capacity: int) -> int:
    try:
        raw = ct.string_at(source, length).decode("utf-8")
        value = NFC().normalize_str(raw).encode("utf-8")
        if len(value) > capacity:
            return -1
        ct.memmove(dest, value, len(value))
        return len(value)
    except Exception:
        # A Python exception cannot unwind across the C callback.
        return -1


class Encoder:
    def __init__(self, lib: Path, directory: Path, spec: dict | None = None):
        spec = spec or json.loads((directory / "grammar.json").read_bytes())
        self.lib = _load_lib(lib)
        blob = (directory / "grammar.bin").read_bytes()
        if hashlib.sha256(blob).hexdigest() != spec["grammar"]:
            raise ValueError("Grammar digest differs from the compiled dictionary")
        self.handle = self.lib.rt_open(blob, len(blob))
        if not self.handle:
            raise ValueError("Invalid or inconsistent merge graph")
        self._cleanup = finalize(self, self.lib.rt_close, self.handle)
        self.eos = spec["eos"]
        self.vocab_size = spec["vocab_size"]

    def encode(self, texts: pa.Array, eos: int | None = None) -> pa.ListArray:
        if not (pa.types.is_string(texts.type) or pa.types.is_large_string(texts.type)):
            raise TypeError("Tokenization requires a UTF-8 string column")
        if texts.null_count:
            texts = pc.drop_null(texts)
        if not len(texts):
            return pa.array([], type=pa.list_(pa.int32()))
        _, index, values = texts.buffers()
        dtype = np.int64 if pa.types.is_large_string(texts.type) else np.int32
        offsets = np.frombuffer(
            index, dtype=dtype, count=len(texts) + 1, offset=texts.offset * np.dtype(dtype).itemsize
        )
        begin, end = int(offsets[0]), int(offsets[-1])
        if not 0 <= begin <= end <= values.size or end - begin > _MAX_ID:
            raise ValueError("Invalid UTF-8 offsets or batch larger than 2 GiB")
        if begin or dtype == np.int64:
            if np.any(offsets[1:] < offsets[:-1]):
                raise ValueError("Out-of-order Arrow offsets")
            offsets = (offsets - begin).astype(np.int32)
        return self.encode_buffer(values.slice(begin, end - begin), len(texts), eos, offsets)

    def encode_buffer(
        self, data: pa.Buffer, rows: int, eos: int | None, offsets: np.ndarray | None = None
    ) -> pa.ListArray:
        if not 0 <= rows < _MAX_ID or (eos is not None and not 0 <= eos <= _MAX_ID):
            raise ValueError("Invalid row count or EOS")
        if offsets is not None and (
            offsets.dtype != np.int32
            or offsets.shape != (rows + 1,)
            or not offsets.flags.c_contiguous
            or not offsets.flags.aligned
        ):
            raise ValueError("Expected contiguous int32 string offsets")
        if not data.is_cpu:
            raise ValueError("Expected a CPU buffer")
        bounds = np.empty(rows + 1, dtype=np.int32)
        cap = min(data.size + rows, _MAX_ID)
        for capacity in (cap, min(4 * cap + 32, _MAX_ID)):
            ids = np.empty(capacity, dtype=np.int32)
            count = self.lib.rt_encode(
                self.handle,
                data.address,
                data.size,
                offsets.ctypes.data if offsets is not None else None,
                rows,
                -1 if eos is None else eos,
                ids.ctypes.data,
                capacity,
                bounds.ctypes.data,
                _apply_nfc,
            )
            if count == -2:
                continue
            if count == -3:
                raise MemoryError("Native text buffer allocation failed")
            if not 0 <= count <= rows or not 0 <= bounds[count] <= capacity:
                raise ValueError("Malformed UTF-8 text or invalid document boundaries")
            ids.resize(int(bounds[count]), refcheck=False)
            return pa.ListArray.from_arrays(pa.array(bounds[: count + 1]), pa.array(ids))
        raise OverflowError("Encoded token batch exceeds the Arrow int32 limit")

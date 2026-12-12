"""Pack exact map windows in parallel while the decoder produces later pages."""

import ctypes as ct
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa


class _Slice(ct.Structure):
    _fields_ = [("offsets", ct.c_void_p), ("values", ct.c_void_p), ("size", ct.c_size_t), ("rows", ct.c_size_t)]


def _windows(batches, size):
    rows = 0
    pending = []
    for batch in batches:
        i = 0
        while i < len(batch):
            take = min(len(batch) - i, size - rows)
            pending.append(batch.slice(i, take))
            i += take
            rows += take
            if rows == size:
                yield pending
                pending, rows = [], 0
    if rows:
        yield pending


def setup(lib):
    lib.rt_pack.argtypes = [
        ct.POINTER(_Slice),
        ct.c_size_t,
        ct.c_uint32,
        ct.c_uint32,
        ct.c_void_p,
        ct.c_size_t,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
    ]
    lib.rt_pack.restype = ct.c_int64


def pack_window(lib, pieces, width):
    n = sum(map(len, pieces))
    spans = (_Slice * len(pieces))()
    cap = 0
    for i, ids in enumerate(pieces):
        if ids.type != pa.list_(pa.int32()) or ids.null_count or ids.values.null_count:
            raise ValueError("Expected dense lists of int32 token IDs")
        starts = ids.offsets.to_numpy()
        data = ids.values.to_numpy()
        if not starts.flags.aligned or not data.flags.aligned:
            raise ValueError("Expected aligned int32 buffers")
        spans[i] = _Slice(starts.ctypes.data, data.ctypes.data, len(data), len(ids))
        cap += int(starts[-1]) - int(starts[0])
    if not 0 < n <= 65536 or not 0 < width <= 65536 or not 0 <= cap <= 2**31 - 1:
        raise ValueError("Invalid packing window")
    values = np.empty(min(n * width, cap), dtype=np.int32)
    offsets = np.empty(n + 1, dtype=np.int32)
    parts = np.empty(n + 1, dtype=np.int32)
    lengths = np.empty(n, dtype=np.int32)
    bins = lib.rt_pack(
        spans,
        len(spans),
        n,
        width,
        values.ctypes.data,
        len(values),
        offsets.ctypes.data,
        lengths.ctypes.data,
        parts.ctypes.data,
    )
    if bins == -3:
        raise MemoryError("Unable to allocate packing buffers")
    if not 0 <= bins <= n:
        raise ValueError("Packing rejected an input range")
    values.resize(int(offsets[bins]), refcheck=False)
    tokens = pa.ListArray.from_arrays(pa.array(offsets[: bins + 1]), pa.array(values))
    boundaries = pa.ListArray.from_arrays(pa.array(parts[: bins + 1]), pa.array(lengths[: parts[bins]]))
    return pa.RecordBatch.from_arrays([tokens, boundaries], names=["input_ids", "seq_lengths"])


def pack_batches(lib, batches, width, window, workers):
    setup(lib)
    if workers < 2:
        for pieces in _windows(batches, window):
            yield pack_window(lib, pieces, width)
        return
    pending = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for pieces in _windows(batches, window):
            if len(pending) >= workers * 2:
                yield pending.popleft().result()
            pending.append(pool.submit(pack_window, lib, pieces, width))
        for work in pending:
            yield work.result()

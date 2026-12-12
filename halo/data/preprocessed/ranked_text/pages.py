"""Independent flat BYTE_ARRAY pages. Keep the dictionary prefix with Arrow's own reader."""

import struct
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import pyarrow as pa
import pyarrow.parquet as pq

from .codec import Encoder

_MAX_BUFFER = 256 << 20
_MAX_PAGE = 32 << 20


class UnsupportedLayout(Exception):
    """Use the Parquet reader for a column outside the narrow PLAIN layout."""


def _varint(src: memoryview, pos: int) -> tuple[int, int]:
    value = 0
    for shift in range(0, 64, 7):
        if pos >= len(src):
            raise UnsupportedLayout
        b = src[pos]
        pos += 1
        value |= (b & 127) << shift
        if b < 128:
            return value, pos
    raise UnsupportedLayout


def _fields(src: memoryview, pos=0, depth=0) -> tuple[dict, int]:
    """Read the scalar and nested struct subset of Thrift compact PageHeader."""
    if depth > 3:
        raise UnsupportedLayout
    tag = 0
    fields = {}
    while pos < len(src):
        h = src[pos]
        pos += 1
        if h == 0:
            return fields, pos
        if not h >> 4:
            raise UnsupportedLayout
        tag += h >> 4
        kind = h & 15
        if kind in (4, 5, 6):
            value, pos = _varint(src, pos)
            fields[tag] = (value >> 1) ^ -(value & 1)
        elif kind == 12:
            fields[tag], pos = _fields(src, pos, depth + 1)
        elif kind == 8:
            n, pos = _varint(src, pos)
            pos += n
        elif kind not in (1, 2):
            raise UnsupportedLayout
    raise UnsupportedLayout


@dataclass(frozen=True, slots=True)
class Page:
    payload: pa.Buffer
    nbytes: int
    rows: int
    optional: bool
    compressed: bool

    def decode(self, encoder: Encoder, eos: int | None) -> pa.Array:
        data = self.payload
        if self.compressed:
            data = pa.Codec("snappy").decompress(data, self.nbytes)
        if data.size != self.nbytes:
            raise ValueError("Parquet size mismatch")
        if self.optional:
            # An all-present definition stream must be exactly one run of ones.
            if data.size < 6:
                raise UnsupportedLayout
            size = struct.unpack_from("<I", data)[0]
            repeat, pos = _varint(memoryview(data).cast("B"), 4)
            if size + 4 != pos + 1 or pos >= data.size or repeat != self.rows * 2 or data[pos] != 1:
                raise UnsupportedLayout
            data = data.slice(pos + 1)
        return encoder.encode_buffer(data, self.rows, eos)


def _row_group(file: pq.ParquetFile, buf: pa.Buffer, group: int, column: str) -> tuple[int, list[Page]]:
    index = file.schema_arrow.get_field_index(column)
    if index < 0 or file.schema_arrow.field(index).type not in (pa.string(), pa.large_string()):
        raise UnsupportedLayout
    leaf = file.schema.column(index)
    meta = file.metadata.row_group(group)
    chunk = meta.column(index)
    if (
        leaf.path != column
        or leaf.max_repetition_level
        or leaf.max_definition_level > 1
        or chunk.num_values != meta.num_rows
        or chunk.file_path
        or chunk.physical_type != "BYTE_ARRAY"
        or chunk.compression not in ("SNAPPY", "UNCOMPRESSED")
        or (leaf.max_definition_level and (chunk.statistics is None or chunk.statistics.null_count != 0))
    ):
        raise UnsupportedLayout
    pos = chunk.data_page_offset
    first = chunk.dictionary_page_offset if chunk.has_dictionary_page else pos
    end = first + chunk.total_compressed_size
    if not 4 <= first <= pos < end <= buf.size:
        raise UnsupportedLayout
    pages = []
    prefix = 0
    nrows = 0
    src = memoryview(buf).cast("B")
    while pos < end:
        fields, pos = _fields(src, pos)
        if fields.get(1) != 0 or 4 in fields or 5 not in fields or not isinstance(fields[5], dict):
            raise UnsupportedLayout
        page = fields[5]
        size, compressed = fields.get(2), fields.get(3)
        rows = page.get(1)
        if not all(isinstance(n, int) and 0 < n <= _MAX_PAGE for n in (size, compressed, rows)):
            raise UnsupportedLayout
        if pos + compressed > end or rows > size // 4 and page.get(2) == 0:
            raise UnsupportedLayout
        if page.get(2) in (2, 8) and not pages and chunk.has_dictionary_page:
            prefix += rows
        elif page.get(2) == 0 and page.get(3) == 3:
            pages.append(
                Page(
                    buf.slice(pos, compressed),
                    size,
                    rows,
                    bool(leaf.max_definition_level),
                    chunk.compression == "SNAPPY",
                )
            )
        else:
            raise UnsupportedLayout
        pos += compressed
        nrows += rows
    if nrows != meta.num_rows or not pages or prefix > 8192:
        raise UnsupportedLayout
    return prefix, pages


def _chunks(file: pq.ParquetFile, buffer: pa.Buffer, field: str) -> Iterator[Page | pa.Array]:
    for group in range(file.num_row_groups):
        try:
            prefix, pages = _row_group(file, buffer, group, field)
        except UnsupportedLayout:
            for batch in file.iter_batches(batch_size=1024, row_groups=[group], columns=[field], use_threads=False):
                yield batch.column(0)
            continue
        if prefix:
            batch = next(file.iter_batches(batch_size=prefix, row_groups=[group], columns=[field], use_threads=False))
            if len(batch) != prefix:
                raise ValueError("Parquet dictionary prefix was truncated")
            yield batch.column(0)
        yield from pages


def token_batches(path, field: str, encoder: Encoder, eos: int | None, workers: int) -> Iterator[pa.ListArray]:
    """Bound in-flight uncompressed bytes. Order comes from the queue, not completion times."""

    def encode(chunk):
        return chunk.decode(encoder, eos) if isinstance(chunk, Page) else encoder.encode(chunk, eos)

    with pa.memory_map(str(path), "r") as mapping:
        buffer = mapping.read_buffer()
        with pq.ParquetFile(pa.BufferReader(buffer)) as file, ThreadPoolExecutor(max_workers=workers) as pool:
            pending = deque()
            held = 0
            for chunk in _chunks(file, buffer, field):
                size = chunk.nbytes
                while pending and (held + size > _MAX_BUFFER or len(pending) >= workers * 3):
                    length, future = pending.popleft()
                    held -= length
                    yield future.result()
                pending.append((size, pool.submit(encode, chunk)))
                held += size
            for _, future in pending:
                yield future.result()
